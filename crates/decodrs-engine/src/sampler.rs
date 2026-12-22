//! Token sampler compatible with llama.cpp's default chain for the
//! parameters we support.
//!
//! The fork's `common_params_sampling::samplers` default order is
//! `penalties, dry, top_n_sigma, top_k, typical_p, top_p, min_p, xtc,
//! temperature` followed by `dist` (`common/common.h`,
//! `common/sampling.cpp`). With penalties / dry / top-n-sigma / typical / xtc
//! at their disabled defaults this is
//!
//! ```text
//! top_k -> top_p -> min_p -> temperature -> dist (seeded categorical draw)
//! ```
//!
//! Semantics mirror `src/llama-sampler.cpp`:
//! * `top_k == 0` (or `>= n_vocab`) disables top-k;
//! * top-p normalises over the candidates left by top-k (temperature 1, since
//!   temperature comes later) and keeps the shortest sorted prefix whose
//!   cumulative probability is `>= top_p` (`top_p >= 1` disables);
//! * min-p keeps tokens with `logit >= max_logit + ln(min_p)` (`<= 0` disables);
//! * temperature `<= 0` keeps only the arg-max (greedy), otherwise divides
//!   the logits;
//! * `dist` draws `u ~ U[0,1)` and picks the first candidate (in sorted
//!   order) whose running probability mass reaches `u * total`.
//!
//! The RNG is xoshiro256** (not the mt19937 llama.cpp uses), so a given seed
//! does not reproduce llama.cpp's exact draws; the distribution is the same.
//!
//! Speed: the default path (top-k > 0) is one branch-light pass over the
//! logits keeping a k-element min-heap, then work on k elements only — no
//! full sort, no exp over the vocabulary.

use crate::grammar::{GrammarMatcher, GrammarVocab};

/// The sampling parameters used by [`Sampler::sample`] (subset of `GenParams`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
}

impl From<&decodrs_api::GenParams> for SamplingParams {
    fn from(p: &decodrs_api::GenParams) -> Self {
        Self {
            temperature: p.temperature,
            top_k: p.top_k,
            top_p: p.top_p,
            min_p: p.min_p,
        }
    }
}

/// xoshiro256** seeded with splitmix64.
#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut x = seed;
        let mut next = || {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Self {
            s: [next(), next(), next(), next()],
        }
    }

    /// A seed from the clock and a process-wide counter (for `seed: None`).
    pub fn entropy_seed() -> u64 {
        use std::sync::atomic::{AtomicU64, Ordering};
        static CTR: AtomicU64 = AtomicU64::new(0);
        let t = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let c = CTR.fetch_add(1, Ordering::Relaxed);
        let mut r = Rng::new(t ^ c.rotate_left(32) ^ (std::process::id() as u64) << 16);
        r.next_u64()
    }

    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.s;
        let result = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    /// Uniform in `[0, 1)` with 53 random bits.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

/// Candidate (logit, token id). Ordering for "better": higher logit, then lower id.
#[derive(Clone, Copy, Debug)]
struct Cand {
    logit: f32,
    id: u32,
}

#[inline]
fn better(a: Cand, b: Cand) -> bool {
    a.logit > b.logit || (a.logit == b.logit && a.id < b.id)
}

#[inline]
fn clean(x: f32) -> f32 {
    if x.is_nan() {
        f32::NEG_INFINITY
    } else {
        x
    }
}

/// Reusable sampler state (scratch buffers only; the RNG is passed in).
#[derive(Default, Debug)]
pub struct Sampler {
    cands: Vec<Cand>,
    probs: Vec<f32>,
}

/// Index of the arg-max (lowest id on ties; NaN never wins unless all are NaN).
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut bl = f32::NEG_INFINITY;
    for (i, &l) in logits.iter().enumerate() {
        if l > bl {
            bl = l;
            best = i;
        }
    }
    best as u32
}

impl Sampler {
    pub fn new() -> Self {
        Self::default()
    }

    /// Draw one token from `logits` (length = n_vocab).
    pub fn sample(&mut self, logits: &[f32], p: &SamplingParams, rng: &mut Rng) -> u32 {
        assert!(!logits.is_empty(), "empty logits");
        if !(p.temperature > 0.0) || !p.temperature.is_finite() {
            // temp_ext(t <= 0) keeps only the max; every earlier stage keeps the max too.
            // llama.cpp still draws once in `dist`; keep the RNG stream aligned likewise.
            let _ = rng.next_f64();
            return argmax(logits);
        }
        let n = logits.len();
        let k = if p.top_k == 0 || p.top_k >= n {
            n
        } else {
            p.top_k
        };
        if k < n {
            self.select_top_k(logits, k);
            self.apply_top_p_min_p(p, None);
        } else {
            self.full_vocab_candidates(logits, p);
        }
        self.draw(p.temperature, rng)
    }

    /// How many of the best logits [`sample`](Self::sample) looks at with
    /// these parameters: 1 for greedy, `top_k` when top-k is on, 0 when it
    /// needs every logit. This is the `k` to pass to
    /// [`decodrs_api::Forward::eval_k`].
    pub fn needs_top(p: &SamplingParams, n_vocab: usize) -> usize {
        if !(p.temperature > 0.0) || !p.temperature.is_finite() {
            1
        } else if p.top_k == 0 || p.top_k >= n_vocab {
            0
        } else {
            p.top_k
        }
    }

    /// Like [`needs_top`](Self::needs_top), returning `0` (dense logits) when a
    /// grammar constraint is present so valid tokens outside the unconstrained
    /// top-k remain reachable.
    pub fn needs_top_with_grammar(p: &SamplingParams, n_vocab: usize, has_grammar: bool) -> usize {
        if has_grammar {
            0
        } else {
            Self::needs_top(p, n_vocab)
        }
    }

    /// [`sample_logits`](Self::sample_logits) with an optional active grammar constraint.
    pub fn sample_logits_constrained(
        &mut self,
        logits: &decodrs_api::Logits,
        p: &SamplingParams,
        rng: &mut Rng,
        grammar: Option<(&GrammarMatcher, &GrammarVocab)>,
    ) -> u32 {
        let Some((g, v)) = grammar.filter(|(g, _)| g.is_active()) else {
            return self.sample_logits(logits, p, rng);
        };
        if !(p.temperature > 0.0) || !p.temperature.is_finite() {
            let _ = rng.next_f64();
            return self.argmax_constrained(logits, g, v);
        }
        self.fill_constrained_candidates(logits, p, g, v);
        self.draw(p.temperature, rng)
    }

    /// [`verify_draft_logits`](Self::verify_draft_logits) with an optional active grammar constraint.
    pub fn verify_draft_logits_constrained(
        &mut self,
        logits: &decodrs_api::Logits,
        draft: u32,
        p: &SamplingParams,
        rng: &mut Rng,
        grammar: Option<(&GrammarMatcher, &GrammarVocab)>,
    ) -> (bool, u32) {
        let Some((g, v)) = grammar.filter(|(g, _)| g.is_active()) else {
            return self.verify_draft_logits(logits, draft, p, rng);
        };
        if !(p.temperature > 0.0) || !p.temperature.is_finite() {
            let tok = self.sample_logits_constrained(logits, p, rng, Some((g, v)));
            return (tok == draft, tok);
        }
        self.fill_constrained_candidates(logits, p, g, v);
        self.verify_from_cands(draft, p.temperature, rng)
    }

    fn argmax_constrained(&self, logits: &decodrs_api::Logits, g: &GrammarMatcher, v: &GrammarVocab) -> u32 {
        let mut best: Option<(f32, u32)> = None;
        let mut fallback_eog: Option<(f32, u32)> = None;
        let limit = v.len();
        match logits {
            decodrs_api::Logits::Dense(l) => {
                assert!(!l.is_empty(), "empty logits");
                for (i, &raw) in l.iter().enumerate().take(limit) {
                    let x = clean(raw);
                    if best.is_none_or(|(bl, _)| x > bl) && g.accepts_token(v, i as u32) {
                        best = Some((x, i as u32));
                    }
                    if best.is_none() && v.is_eog(i as u32) && fallback_eog.is_none_or(|(bl, _)| x > bl) {
                        fallback_eog = Some((x, i as u32));
                    }
                }
                if let Some((_, id)) = best {
                    return id;
                }
                if let Some((_, id)) = fallback_eog {
                    return id;
                }
                argmax(l)
            }
            decodrs_api::Logits::Sparse(cands) => {
                assert!(!cands.is_empty(), "empty logits");
                for &(id, raw) in cands {
                    let x = clean(raw);
                    if best.is_none_or(|(bl, bi)| x > bl || (x == bl && id < bi)) && g.accepts_token(v, id) {
                        best = Some((x, id));
                    }
                }
                best.map(|(_, id)| id).unwrap_or(cands[0].0)
            }
        }
    }

    fn fill_constrained_candidates(
        &mut self,
        logits: &decodrs_api::Logits,
        p: &SamplingParams,
        g: &GrammarMatcher,
        v: &GrammarVocab,
    ) {
        match logits {
            decodrs_api::Logits::Dense(l) => {
                assert!(!l.is_empty(), "empty logits");
                let n = l.len().min(v.len());
                let k = if p.top_k == 0 || p.top_k >= n { n } else { p.top_k };
                if k < n {
                    self.select_top_k_constrained(&l[..n], k, g, v);
                    if !self.cands.is_empty() {
                        self.apply_top_p_min_p(p, None);
                    }
                } else {
                    self.full_vocab_candidates_constrained(&l[..n], p, g, v);
                }
                if self.cands.is_empty() {
                    // Dead-end grammar fallback: emit highest-logit EOG or global argmax.
                    let fb = self.argmax_constrained(logits, g, v);
                    self.cands.push(Cand { logit: clean(l[fb as usize]), id: fb });
                }
            }
            decodrs_api::Logits::Sparse(cands) => {
                assert!(!cands.is_empty(), "empty logits");
                self.cands.clear();
                for &(id, raw) in cands {
                    if g.accepts_token(v, id) {
                        self.cands.push(Cand { logit: clean(raw), id });
                    }
                }
                if self.cands.is_empty() {
                    self.cands.push(Cand { logit: clean(cands[0].1), id: cands[0].0 });
                } else {
                    self.cands.sort_unstable_by(|a, b| if better(*a, *b) { std::cmp::Ordering::Less } else { std::cmp::Ordering::Greater });
                    if p.top_k > 0 {
                        self.cands.truncate(p.top_k);
                    }
                    self.apply_top_p_min_p(p, None);
                }
            }
        }
    }

    fn select_top_k_constrained(&mut self, logits: &[f32], k: usize, g: &GrammarMatcher, v: &GrammarVocab) {
        let h = &mut self.cands;
        h.clear();
        h.reserve(k);
        let worse = |a: Cand, b: Cand| better(b, a);
        let sift_down = |h: &mut [Cand], mut i: usize| {
            let n = h.len();
            loop {
                let l = 2 * i + 1;
                if l >= n {
                    break;
                }
                let r = l + 1;
                let m = if r < n && worse(h[r], h[l]) { r } else { l };
                if worse(h[m], h[i]) {
                    h.swap(m, i);
                    i = m;
                } else {
                    break;
                }
            }
        };
        let mut thr = f32::NEG_INFINITY;
        for (i, &raw) in logits.iter().enumerate() {
            let l = clean(raw);
            if h.len() == k && !(l > thr) {
                continue;
            }
            if !g.accepts_token(v, i as u32) {
                continue;
            }
            let cand = Cand { logit: l, id: i as u32 };
            if h.len() < k {
                h.push(cand);
                let mut c = h.len() - 1;
                while c > 0 {
                    let par = (c - 1) / 2;
                    if worse(h[c], h[par]) {
                        h.swap(c, par);
                        c = par;
                    } else {
                        break;
                    }
                }
                if h.len() == k {
                    thr = h[0].logit;
                }
            } else {
                h[0] = cand;
                sift_down(h, 0);
                thr = h[0].logit;
            }
        }
        h.sort_unstable_by(|a, b| if better(*a, *b) { std::cmp::Ordering::Less } else { std::cmp::Ordering::Greater });
    }

    fn full_vocab_candidates_constrained(&mut self, logits: &[f32], p: &SamplingParams, g: &GrammarMatcher, v: &GrammarVocab) {
        let top_p = if p.top_p.is_finite() { p.top_p.clamp(0.0, 1.0) } else { 1.0 };
        let min_p = if p.min_p.is_finite() { p.min_p.clamp(0.0, 1.0) } else { 0.0 };
        let mut max_l = f32::NEG_INFINITY;
        for (i, &raw) in logits.iter().enumerate() {
            let l = clean(raw);
            if l > max_l && g.accepts_token(v, i as u32) {
                max_l = l;
            }
        }
        self.cands.clear();
        if !max_l.is_finite() {
            return;
        }
        let thr = if min_p > 0.0 { max_l + min_p.ln() } else { f32::NEG_INFINITY };
        for (i, &raw) in logits.iter().enumerate() {
            let l = clean(raw);
            if l >= thr && g.accepts_token(v, i as u32) {
                self.cands.push(Cand { logit: l, id: i as u32 });
            }
        }
        if top_p < 1.0 || min_p > 0.0 {
            self.cands.sort_unstable_by(|a, b| if better(*a, *b) { std::cmp::Ordering::Less } else { std::cmp::Ordering::Greater });
            self.apply_top_p_min_p(p, None);
        }
    }

    fn verify_from_cands(&mut self, draft: u32, temperature: f32, rng: &mut Rng) -> (bool, u32) {
        let c = &self.cands;
        if c.len() == 1 {
            let _ = rng.next_f64();
            let only = c[0].id;
            return (only == draft, only);
        }
        let inv_t = 1.0 / temperature;
        let max_l = c.iter().fold(f32::NEG_INFINITY, |m, x| m.max(x.logit)) * inv_t;
        self.probs.clear();
        let mut sum = 0.0f64;
        let mut draft_idx = None;
        for (i, x) in c.iter().enumerate() {
            let e = (x.logit * inv_t - max_l).exp();
            self.probs.push(e);
            sum += e as f64;
            if x.id == draft {
                draft_idx = Some(i);
            }
        }
        let p_draft = draft_idx.map_or(0.0f64, |i| self.probs[i] as f64);
        let u = sum * rng.next_f64();
        if u < p_draft {
            return (true, draft);
        }
        let target = u - p_draft;
        let mut run = 0.0f64;
        for (i, &e) in self.probs.iter().enumerate() {
            if Some(i) == draft_idx || e <= 0.0 {
                continue;
            }
            run += e as f64;
            if run >= target {
                return (false, c[i].id);
            }
        }
        if let Some(last) = self.probs.iter().enumerate().rev().find(|&(i, &e)| Some(i) != draft_idx && e > 0.0).map(|(i, _)| i) {
            (false, c[last].id)
        } else {
            (true, draft)
        }
    }

    /// [`sample`](Self::sample) from what a forward pass returned for
    /// [`needs_top`](Self::needs_top) best logits: the same token, from the
    /// same single draw of `rng`, as sampling the dense logits.
    pub fn sample_logits(&mut self, logits: &decodrs_api::Logits, p: &SamplingParams, rng: &mut Rng) -> u32 {
        let cands = match logits {
            decodrs_api::Logits::Dense(l) => return self.sample(l, p, rng),
            decodrs_api::Logits::Sparse(c) => c,
        };
        assert!(!cands.is_empty(), "empty logits");
        self.cands.clear();
        self.cands.extend(cands.iter().map(|&(id, l)| Cand { logit: clean(l), id }));
        if !(p.temperature > 0.0) || !p.temperature.is_finite() {
            let _ = rng.next_f64();
            let mut best = self.cands[0];
            for c in &self.cands[1..] {
                if better(*c, best) {
                    best = *c;
                }
            }
            return best.id;
        }
        // the candidates hold the top_k best: keep exactly those, best first
        // (what select_top_k leaves), then the rest of the chain
        self.cands.sort_unstable_by(|a, b| {
            if better(*a, *b) {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            }
        });
        if p.top_k > 0 {
            self.cands.truncate(p.top_k);
        }
        self.apply_top_p_min_p(p, None);
        self.draw(p.temperature, rng)
    }

    /// Exact speculative verification of a deterministic draft token `draft`
    /// against target `logits` under `p` (`top_k -> top_p -> min_p -> temperature`).
    ///
    /// For a deterministic draft (`q(x) = 1[x == draft]`):
    /// - Greedy (`p.temperature <= 0`): accepts iff `argmax(logits) == draft`.
    /// - Stochastic (`p.temperature > 0`): computes target probabilities `P` over
    ///   the filtered candidates and draws `u ~ U[0, 1)`. Accepts `draft` with
    ///   probability `P(draft)`; on rejection, draws from the exact residual
    ///   distribution `P'(x) = P(x) / (1 - P(draft))` for `x != draft` using the
    ///   same uniform draw, so the emitted token has exact marginal distribution `P`.
    ///
    /// Returns `(accepted, emitted_token)`.
    pub fn verify_draft_logits(&mut self, logits: &decodrs_api::Logits, draft: u32, p: &SamplingParams, rng: &mut Rng) -> (bool, u32) {
        if !(p.temperature > 0.0) || !p.temperature.is_finite() {
            let tok = self.sample_logits(logits, p, rng);
            return (tok == draft, tok);
        }
        match logits {
            decodrs_api::Logits::Dense(l) => {
                assert!(!l.is_empty(), "empty logits");
                let n = l.len();
                let k = if p.top_k == 0 || p.top_k >= n { n } else { p.top_k };
                if k < n {
                    self.select_top_k(l, k);
                    self.apply_top_p_min_p(p, None);
                } else {
                    self.full_vocab_candidates(l, p);
                }
            }
            decodrs_api::Logits::Sparse(cands) => {
                assert!(!cands.is_empty(), "empty logits");
                self.cands.clear();
                self.cands.extend(cands.iter().map(|&(id, l)| Cand { logit: clean(l), id }));
                self.cands.sort_unstable_by(|a, b| {
                    if better(*a, *b) {
                        std::cmp::Ordering::Less
                    } else {
                        std::cmp::Ordering::Greater
                    }
                });
                if p.top_k > 0 {
                    self.cands.truncate(p.top_k);
                }
                self.apply_top_p_min_p(p, None);
            }
        }
        let c = &self.cands;
        if c.len() == 1 {
            let _ = rng.next_f64();
            let only = c[0].id;
            return (only == draft, only);
        }
        let inv_t = 1.0 / p.temperature;
        let max_l = c.iter().fold(f32::NEG_INFINITY, |m, x| m.max(x.logit)) * inv_t;
        self.probs.clear();
        let mut sum = 0.0f64;
        let mut draft_idx = None;
        for (i, x) in c.iter().enumerate() {
            let e = (x.logit * inv_t - max_l).exp();
            self.probs.push(e);
            sum += e as f64;
            if x.id == draft {
                draft_idx = Some(i);
            }
        }
        let p_draft = draft_idx.map_or(0.0f64, |i| self.probs[i] as f64);
        let u = sum * rng.next_f64();
        if u < p_draft {
            return (true, draft);
        }
        // Rejected: sample from residual mass sum - p_draft over all candidates != draft.
        let target = u - p_draft;
        let mut run = 0.0f64;
        for (i, &e) in self.probs.iter().enumerate() {
            if Some(i) == draft_idx || e <= 0.0 {
                continue;
            }
            run += e as f64;
            if run >= target {
                return (false, c[i].id);
            }
        }
        if let Some(last) = self.probs.iter().enumerate().rev().find(|&(i, &e)| Some(i) != draft_idx && e > 0.0).map(|(i, _)| i) {
            (false, c[last].id)
        } else {
            (true, draft)
        }
    }

    /// Fill `self.cands` with the k best candidates, sorted best first.
    fn select_top_k(&mut self, logits: &[f32], k: usize) {
        let h = &mut self.cands;
        h.clear();
        h.reserve(k);
        // Min-heap on "better" (root = worst kept candidate).
        let worse = |a: Cand, b: Cand| better(b, a);
        let sift_down = |h: &mut [Cand], mut i: usize| {
            let n = h.len();
            loop {
                let l = 2 * i + 1;
                if l >= n {
                    break;
                }
                let r = l + 1;
                let m = if r < n && worse(h[r], h[l]) { r } else { l };
                if worse(h[m], h[i]) {
                    h.swap(m, i);
                    i = m;
                } else {
                    break;
                }
            }
        };
        for (i, &l) in logits[..k].iter().enumerate() {
            h.push(Cand {
                logit: clean(l),
                id: i as u32,
            });
            // sift up
            let mut c = h.len() - 1;
            while c > 0 {
                let par = (c - 1) / 2;
                if worse(h[c], h[par]) {
                    h.swap(c, par);
                    c = par;
                } else {
                    break;
                }
            }
        }
        let mut thr = h[0].logit;
        for (i, &l) in logits.iter().enumerate().skip(k) {
            // Strict `>`: on equal logits the earlier (lower) id stays.
            if l > thr {
                h[0] = Cand {
                    logit: l,
                    id: i as u32,
                };
                sift_down(h, 0);
                thr = h[0].logit;
            }
        }
        h.sort_unstable_by(|a, b| {
            if better(*a, *b) {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            }
        });
    }

    /// Top-k disabled: build the sorted candidate prefix that top-p / min-p
    /// can possibly keep, without sorting the whole vocabulary when avoidable.
    fn full_vocab_candidates(&mut self, logits: &[f32], p: &SamplingParams) {
        let max_l = logits
            .iter()
            .fold(f32::NEG_INFINITY, |m, &x| m.max(clean(x)));
        let top_p = if p.top_p.is_finite() { p.top_p.clamp(0.0, 1.0) } else { 1.0 };
        let min_p = if p.min_p.is_finite() { p.min_p.clamp(0.0, 1.0) } else { 0.0 };
        let top_p_on = top_p < 1.0;
        let min_p_on = min_p > 0.0;
        if !top_p_on && !min_p_on {
            // dist over the whole vocabulary; order does not change the distribution.
            self.cands.clear();
            self.cands
                .extend(logits.iter().enumerate().map(|(i, &l)| Cand {
                    logit: clean(l),
                    id: i as u32,
                }));
            return;
        }
        // top-p normalises over the full vocabulary.
        let total = if top_p_on {
            Some(
                logits
                    .iter()
                    .map(|&l| (clean(l) - max_l).exp())
                    .sum::<f32>(),
            )
        } else {
            None
        };
        // Both filters keep a prefix of the sorted order.
        if min_p_on {
            // The kept set is within {logit >= max + ln(min_p)}.
            self.collect_sorted(logits, max_l + min_p.ln());
            if self.cands.is_empty() {
                let best = argmax(logits);
                self.cands.push(Cand { logit: clean(logits[best as usize]), id: best });
            }
            self.apply_top_p_min_p(p, total);
            return;
        }
        // top-p only: like llama.cpp, look at the best 256 first and widen if
        // they do not hold `top_p` of the mass.
        let n = logits.len();
        let mut k = 256.min(n);
        loop {
            if k < n {
                self.select_top_k(logits, k);
            } else {
                self.collect_sorted(logits, f32::NEG_INFINITY);
            }
            if self.apply_top_p_min_p(p, total) || k >= n {
                return;
            }
            k = (k * 16).min(n);
        }
    }

    fn collect_sorted(&mut self, logits: &[f32], thr: f32) {
        self.cands.clear();
        for (i, &l) in logits.iter().enumerate() {
            let l = clean(l);
            if l >= thr {
                self.cands.push(Cand {
                    logit: l,
                    id: i as u32,
                });
            }
        }
        self.cands.sort_unstable_by(|a, b| {
            if better(*a, *b) {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            }
        });
    }

    /// top-p then min-p on sorted `self.cands`. `total` is the softmax
    /// denominator to normalise with (None = over `self.cands`). Returns
    /// whether top-p found its cut inside the candidates (true when disabled).
    fn apply_top_p_min_p(&mut self, p: &SamplingParams, total: Option<f32>) -> bool {
        let c = &mut self.cands;
        if c.is_empty() {
            return true;
        }
        let max_l = c[0].logit;
        let top_p = if p.top_p.is_finite() { p.top_p.clamp(0.0, 1.0) } else { 1.0 };
        let min_p = if p.min_p.is_finite() { p.min_p.clamp(0.0, 1.0) } else { 0.0 };
        let mut reached = true;
        if top_p < 1.0 {
            let sum = total.unwrap_or_else(|| c.iter().map(|x| (x.logit - max_l).exp()).sum());
            let mut cum = 0.0f32;
            reached = false;
            for i in 0..c.len() {
                cum += (c[i].logit - max_l).exp() / sum;
                if cum >= top_p {
                    c.truncate(i + 1);
                    reached = true;
                    break;
                }
            }
        }
        if min_p > 0.0 {
            let thr = max_l + min_p.ln();
            let keep = c.iter().skip(1).position(|x| x.logit < thr).map(|j| j + 1);
            if let Some(n) = keep {
                c.truncate(n);
            }
        }
        reached
    }

    /// temperature + dist over `self.cands`.
    fn draw(&mut self, temp: f32, rng: &mut Rng) -> u32 {
        let c = &self.cands;
        if c.len() == 1 {
            let _ = rng.next_f64();
            return c[0].id;
        }
        let inv_t = 1.0 / temp;
        let max_l = c.iter().fold(f32::NEG_INFINITY, |m, x| m.max(x.logit)) * inv_t;
        self.probs.clear();
        let mut sum = 0.0f64;
        for x in c {
            let e = (x.logit * inv_t - max_l).exp();
            self.probs.push(e);
            sum += e as f64;
        }
        let target = sum * rng.next_f64();
        let mut run = 0.0f64;
        for (i, &e) in self.probs.iter().enumerate() {
            run += e as f64;
            if run >= target && e > 0.0 {
                return c[i].id;
            }
        }
        // Rounding fallback: last candidate with non-zero mass.
        let last = self.probs.iter().rposition(|&e| e > 0.0).unwrap_or(0);
        c[last].id
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sp(temperature: f32, top_k: usize, top_p: f32, min_p: f32) -> SamplingParams {
        SamplingParams {
            temperature,
            top_k,
            top_p,
            min_p,
        }
    }

    /// Reference: the llama.cpp chain written naively (full sort).
    fn reference_probs(logits: &[f32], p: &SamplingParams) -> Vec<(u32, f64)> {
        let mut c: Vec<(f32, u32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| (l, i as u32))
            .collect();
        c.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
        if p.top_k > 0 && p.top_k < c.len() {
            c.truncate(p.top_k);
        }
        if p.top_p < 1.0 {
            let m = c[0].0;
            let s: f64 = c.iter().map(|x| ((x.0 - m) as f64).exp()).sum();
            let mut cum = 0.0;
            for i in 0..c.len() {
                cum += ((c[i].0 - m) as f64).exp() / s;
                if cum >= p.top_p as f64 - 1e-7 {
                    c.truncate(i + 1);
                    break;
                }
            }
        }
        if p.min_p > 0.0 {
            let thr = c[0].0 + p.min_p.ln();
            let n = 1 + c.iter().skip(1).take_while(|x| x.0 >= thr).count();
            c.truncate(n);
        }
        let m = c[0].0 / p.temperature;
        let w: Vec<f64> = c
            .iter()
            .map(|x| ((x.0 / p.temperature - m) as f64).exp())
            .collect();
        let s: f64 = w.iter().sum();
        c.iter().zip(w).map(|(x, w)| (x.1, w / s)).collect()
    }

    fn empirical(logits: &[f32], p: &SamplingParams, n: usize, seed: u64) -> Vec<f64> {
        let mut s = Sampler::new();
        let mut rng = Rng::new(seed);
        let mut counts = vec![0usize; logits.len()];
        for _ in 0..n {
            counts[s.sample(logits, p, &mut rng) as usize] += 1;
        }
        counts.iter().map(|&c| c as f64 / n as f64).collect()
    }

    fn test_logits() -> Vec<f32> {
        // 32 tokens, a smooth-ish distribution with a tie and a NaN-free tail.
        let mut r = Rng::new(7);
        (0..32)
            .map(|i| (r.next_f64() * 4.0) as f32 - i as f32 * 0.05)
            .collect()
    }

    fn check_matches_reference(p: SamplingParams) {
        let logits = test_logits();
        let reference = reference_probs(&logits, &p);
        let n = 200_000;
        let emp = empirical(&logits, &p, n, 42);
        let mut in_set = vec![false; logits.len()];
        for &(id, prob) in &reference {
            in_set[id as usize] = true;
            let tol = 4.0 * (prob * (1.0 - prob) / n as f64).sqrt() + 1e-3;
            assert!(
                (emp[id as usize] - prob).abs() < tol,
                "{p:?}: token {id} emp {} ref {prob}",
                emp[id as usize]
            );
        }
        for (i, &e) in emp.iter().enumerate() {
            if !in_set[i] {
                assert_eq!(e, 0.0, "{p:?}: token {i} sampled but filtered out");
            }
        }
    }

    #[test]
    fn distribution_plain_temperature() {
        check_matches_reference(sp(1.0, 0, 1.0, 0.0));
        check_matches_reference(sp(0.7, 0, 1.0, 0.0));
    }

    #[test]
    fn distribution_top_k() {
        check_matches_reference(sp(1.0, 5, 1.0, 0.0));
        check_matches_reference(sp(1.3, 1, 1.0, 0.0));
    }

    #[test]
    fn distribution_top_p() {
        check_matches_reference(sp(1.0, 0, 0.6, 0.0));
        check_matches_reference(sp(1.0, 10, 0.8, 0.0));
    }

    #[test]
    fn distribution_min_p() {
        check_matches_reference(sp(1.0, 0, 1.0, 0.3));
        check_matches_reference(sp(0.8, 20, 0.95, 0.05));
        check_matches_reference(sp(1.0, 0, 0.9, 0.2));
    }

    #[test]
    fn top_p_normalises_after_top_k_before_temperature() {
        // logits 2, 1, 0, -inf...: with k=2 the top-k probs are (0.731, 0.269);
        // top_p = 0.7 keeps only the first, regardless of temperature.
        let logits = [2.0f32, 1.0, 0.0, -5.0];
        let p = sp(5.0, 2, 0.7, 0.0);
        let emp = empirical(&logits, &p, 1000, 1);
        assert_eq!(emp[0], 1.0);
        // with top_p 0.75 both survive and the high temperature flattens them.
        let p = sp(5.0, 2, 0.75, 0.0);
        let emp = empirical(&logits, &p, 20000, 1);
        assert!(emp[1] > 0.4 && emp[2] == 0.0, "{emp:?}");
    }

    #[test]
    fn greedy() {
        let logits = [0.1f32, 3.0, 3.0, -1.0, f32::NAN];
        let mut s = Sampler::new();
        let mut rng = Rng::new(0);
        for _ in 0..10 {
            assert_eq!(s.sample(&logits, &sp(0.0, 20, 0.95, 0.05), &mut rng), 1);
            assert_eq!(s.sample(&logits, &sp(-1.0, 0, 1.0, 0.0), &mut rng), 1);
        }
    }

    #[test]
    fn deterministic_under_seed() {
        let logits = test_logits();
        let p = sp(1.0, 20, 0.95, 0.05);
        let run = |seed| {
            let mut s = Sampler::new();
            let mut rng = Rng::new(seed);
            (0..200)
                .map(|_| s.sample(&logits, &p, &mut rng))
                .collect::<Vec<_>>()
        };
        assert_eq!(run(123), run(123));
        assert_ne!(run(123), run(124));
    }

    #[test]
    fn top_k_heap_matches_sort_on_large_vocab() {
        let mut r = Rng::new(99);
        let logits: Vec<f32> = (0..248_320).map(|_| (r.next_f64() * 30.0) as f32).collect();
        let mut s = Sampler::new();
        s.select_top_k(&logits, 20);
        let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
        idx.sort_by(|&a, &b| {
            logits[b as usize]
                .partial_cmp(&logits[a as usize])
                .unwrap()
                .then(a.cmp(&b))
        });
        let got: Vec<u32> = s.cands.iter().map(|c| c.id).collect();
        assert_eq!(got, idx[..20].to_vec());
    }

    #[test]
    fn ties_prefer_lower_id() {
        let logits = vec![1.0f32; 100];
        let mut s = Sampler::new();
        s.select_top_k(&logits, 3);
        let got: Vec<u32> = s.cands.iter().map(|c| c.id).collect();
        assert_eq!(got, vec![0, 1, 2]);
    }

    #[test]
    fn full_vocab_top_p_fallback_window() {
        // Flat distribution: the max-20 window holds everything, top-p cuts in it.
        let logits = vec![0.0f32; 1000];
        let p = sp(1.0, 0, 0.5, 0.0);
        let emp = empirical(&logits, &p, 20000, 3);
        let nz = emp.iter().filter(|&&e| e > 0.0).count();
        assert!((480..=510).contains(&nz), "{nz}");
        assert!(emp[600..].iter().all(|&e| e == 0.0));
    }

    #[test]
    fn verify_draft_matches_exact_target_distribution() {
        let logits = [2.4f32, 1.9, 1.5, 0.8, -0.5];
        let p = sp(0.85, 4, 0.95, 0.0);
        let want = reference_probs(&logits, &p);
        let dense = decodrs_api::Logits::Dense(logits.to_vec());
        let mut s = Sampler::new();
        for &draft in &[0u32, 2, 4] {
            let mut rng = Rng::new(12345 + draft as u64);
            let n = 40_000usize;
            let mut counts = [0usize; 5];
            let mut accepted = 0usize;
            for _ in 0..n {
                let (acc, tok) = s.verify_draft_logits(&dense, draft, &p, &mut rng);
                if acc {
                    assert_eq!(tok, draft);
                    accepted += 1;
                }
                counts[tok as usize] += 1;
            }
            let want_draft = want.iter().find(|&&(id, _)| id == draft).map_or(0.0, |&(_, pr)| pr);
            let got_acc = accepted as f64 / n as f64;
            assert!((got_acc - want_draft).abs() < 0.012, "draft={draft}: accept={got_acc} want={want_draft}");
            for &(id, wp) in &want {
                let gp = counts[id as usize] as f64 / n as f64;
                assert!((gp - wp).abs() < 0.012, "draft={draft} id={id}: got={gp} want={wp}");
            }
            assert_eq!(counts[4], 0, "draft={draft}: filtered-out token 4 must never be emitted");
        }
    }

    #[test]
    fn hostile_sampling_params_never_panic() {
        let logits = [1.0f32, 3.0, 2.0, -5.0];
        let dense = decodrs_api::Logits::Dense(logits.to_vec());
        let mut s = Sampler::new();
        let mut rng = Rng::new(7);
        // min_p > 1.0 with top_k = 0 previously emptied self.cands and panicked in draw().
        let p_min_p = sp(1.0, 0, 1.0, 2.0);
        assert_eq!(s.sample(&logits, &p_min_p, &mut rng), 1);
        let (acc, tok) = s.verify_draft_logits(&dense, 3, &p_min_p, &mut rng);
        assert!(!acc && tok == 1);
        // Non-finite temperature / top_p / min_p must not panic or produce NaN traps.
        for p in [
            sp(f32::INFINITY, 0, 1.0, 0.0),
            sp(f32::NAN, 0, 1.0, 0.0),
            sp(1.0, 0, f32::NAN, f32::INFINITY),
        ] {
            let tok = s.sample(&logits, &p, &mut rng);
            assert!((tok as usize) < logits.len());
            let (_, vtok) = s.verify_draft_logits(&dense, 0, &p, &mut rng);
            assert!((vtok as usize) < logits.len());
        }
    }
}
