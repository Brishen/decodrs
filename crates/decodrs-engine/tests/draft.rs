//! Draft-and-verify decoding in the session loop, against a fake `Forward`
//! whose logits are a pure function of the token history and whose draft
//! head is right a configurable fraction of the time.
//!
//! The property under test: drafting never changes what is generated. For
//! any prompt, sampling parameters, seed, limits and callback behaviour the
//! drafted run emits the same tokens, stops for the same reason and leaves
//! the forward pass on the same history as the plain run.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use decodrs_api::{Forward, GenParams, GenStats, Logits, SnapshotId, StopReason};
use decodrs_engine::{CacheConfig, Resume, Session};

const EOG: u32 = 0;
const N_VOCAB: usize = 40;

fn fnv(h: &[u32], salt: u32) -> u64 {
    let mut x: u64 = 0xcbf29ce484222325;
    for &t in h.iter().chain(std::iter::once(&salt)) {
        x ^= t as u64;
        x = x.wrapping_mul(0x100000001b3);
    }
    x ^ (x >> 29)
}

/// Logits after `hist`. EOG becomes the arg-max after roughly one history in
/// `eog_every` (0 = never).
fn logits_for(hist: &[u32], eog_every: u64) -> Vec<f32> {
    let base = fnv(hist, 0);
    let mut l: Vec<f32> = (0..N_VOCAB as u32).map(|i| ((fnv(&[base as u32, (base >> 32) as u32], i) % 10_000) as f32) / 1500.0).collect();
    l[EOG as usize] = if eog_every > 0 && base % eog_every == 0 { 50.0 } else { -50.0 };
    l
}

fn argmax(l: &[f32]) -> u32 {
    let mut b = 0;
    for (i, v) in l.iter().enumerate() {
        if *v > l[b] {
            b = i;
        }
    }
    b as u32
}

#[derive(Default, Debug, Clone, PartialEq)]
struct Counts {
    evals: usize,
    drafts: usize,
    eval_drafts: usize,
    accepts: usize,
    rejects: usize,
    /// pending drafts dropped by a call other than accept / reject
    implicit_rejects: usize,
}

struct Fake {
    hist: Vec<u32>,
    n_ctx: usize,
    pending: Option<u32>,
    snaps: HashMap<SnapshotId, Vec<u32>>,
    next: SnapshotId,
    /// percent of drafts that are the greedy next token
    accuracy: u64,
    /// percent of draft requests answered with "no guess"
    no_guess: u64,
    eog_every: u64,
    /// answer `_k` calls with a shuffled superset of the k best
    sparse: bool,
    has_head: bool,
    counts: Arc<Mutex<Counts>>,
}

impl Fake {
    fn new(n_ctx: usize, accuracy: u64) -> (Self, Arc<Mutex<Counts>>) {
        let counts = Arc::new(Mutex::new(Counts::default()));
        (Fake { hist: Vec::new(), n_ctx, pending: None, snaps: HashMap::new(), next: 1, accuracy, no_guess: 0, eog_every: 0, sparse: false, has_head: true, counts: counts.clone() }, counts)
    }
    fn settle(&mut self) {
        if self.pending.take().is_some() {
            self.counts.lock().unwrap().implicit_rejects += 1;
        }
    }
    /// A superset of the k best, in a history-dependent order.
    fn shape(&self, l: Vec<f32>, k: usize) -> Logits {
        if !self.sparse || k == 0 || k >= N_VOCAB {
            return Logits::Dense(l);
        }
        let mut idx: Vec<u32> = (0..N_VOCAB as u32).collect();
        idx.sort_by(|a, b| l[*b as usize].total_cmp(&l[*a as usize]).then(a.cmp(b)));
        let extra = (fnv(&self.hist, 7) % 5) as usize;
        idx.truncate((k + extra).min(N_VOCAB));
        let rot = (fnv(&self.hist, 9) as usize) % idx.len();
        idx.rotate_left(rot);
        Logits::Sparse(idx.into_iter().map(|i| (i, l[i as usize])).collect())
    }
}

fn dense(l: Logits) -> Vec<f32> {
    match l {
        Logits::Dense(v) => v,
        Logits::Sparse(_) => panic!("k = 0 must return every logit"),
    }
}

impl Forward for Fake {
    fn n_ctx(&self) -> usize {
        self.n_ctx
    }
    fn n_vocab(&self) -> usize {
        N_VOCAB
    }
    fn n_past(&self) -> usize {
        self.hist.len()
    }
    fn eval(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        self.eval_k(tokens, 0).map(dense)
    }
    fn reset(&mut self) {
        self.settle();
        self.hist.clear();
    }
    fn snapshot(&mut self) -> Result<SnapshotId, String> {
        self.settle();
        let id = self.next;
        self.next += 1;
        self.snaps.insert(id, self.hist.clone());
        Ok(id)
    }
    fn restore(&mut self, id: SnapshotId) -> Result<(), String> {
        self.settle();
        self.hist = self.snaps.get(&id).ok_or("unknown snapshot")?.clone();
        Ok(())
    }
    fn drop_snapshot(&mut self, id: SnapshotId) {
        self.snaps.remove(&id);
    }

    fn draft(&mut self, token: u32) -> Result<Option<u32>, String> {
        self.settle();
        if !self.has_head {
            return Ok(None);
        }
        assert!(self.hist.len() + 2 <= self.n_ctx, "draft requested without room for the drafted token");
        self.counts.lock().unwrap().drafts += 1;
        let mut h = self.hist.clone();
        h.push(token);
        let roll = fnv(&h, 3) % 100;
        if roll < self.no_guess {
            return Ok(None);
        }
        let right = argmax(&logits_for(&h, self.eog_every));
        Ok(Some(if fnv(&h, 5) % 100 < self.accuracy { right } else { 1 + (right + 1 + (roll as u32 % 7)) % (N_VOCAB as u32 - 1) }))
    }
    fn eval_draft(&mut self, token: u32, draft: u32) -> Result<Vec<f32>, String> {
        self.eval_draft_k(token, draft, 0).map(dense)
    }
    fn accept_draft(&mut self) -> Result<Vec<f32>, String> {
        self.accept_draft_k(0).map(dense)
    }
    fn reject_draft(&mut self) {
        if self.pending.take().is_some() {
            self.counts.lock().unwrap().rejects += 1;
        }
    }
    fn eval_k(&mut self, tokens: &[u32], k: usize) -> Result<Logits, String> {
        self.settle();
        assert!(!tokens.is_empty());
        if self.hist.len() + tokens.len() > self.n_ctx {
            return Err("context overflow".into());
        }
        self.counts.lock().unwrap().evals += 1;
        self.hist.extend_from_slice(tokens);
        Ok(self.shape(logits_for(&self.hist, self.eog_every), k))
    }
    fn eval_draft_k(&mut self, token: u32, draft: u32, k: usize) -> Result<Logits, String> {
        self.settle();
        if self.hist.len() + 2 > self.n_ctx {
            return Err("context overflow".into());
        }
        self.counts.lock().unwrap().eval_drafts += 1;
        self.hist.push(token);
        self.pending = Some(draft);
        Ok(self.shape(logits_for(&self.hist, self.eog_every), k))
    }
    fn accept_draft_k(&mut self, k: usize) -> Result<Logits, String> {
        let d = self.pending.take().ok_or("no speculative token is pending")?;
        self.counts.lock().unwrap().accepts += 1;
        self.hist.push(d);
        Ok(self.shape(logits_for(&self.hist, self.eog_every), k))
    }
}

fn cfg() -> CacheConfig {
    CacheConfig { max_snapshots: 4, snapshot_interval: 64, prefill_chunk: 16, tail_window: 8, min_live_save: 4, verbose: false }
}

struct Run {
    tokens: Vec<u32>,
    reason: StopReason,
    stats: GenStats,
    seq: Vec<u32>,
    counts: Counts,
}

/// One generation on a fresh session. `cancel_at`: the callback returns
/// false on that (1-based) token.
fn run(mut fake: Fake, counts: &Arc<Mutex<Counts>>, prompt: &[u32], params: &GenParams, cancel_at: Option<usize>, tweak: impl FnOnce(&mut Fake)) -> (Run, Session) {
    tweak(&mut fake);
    let mut s = Session::new(Box::new(fake), cfg(), vec![EOG]);
    let mut tokens = Vec::new();
    let (stats, reason) = s
        .generate(prompt, params, &|t| t == EOG, &mut |t| {
            tokens.push(t);
            cancel_at != Some(tokens.len())
        })
        .unwrap();
    let r = Run { tokens, reason, stats, seq: s.seq().to_vec(), counts: counts.lock().unwrap().clone() };
    (r, s)
}

fn prompt(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| 1 + (fnv(&[seed, i], 11) % (N_VOCAB as u64 - 1)) as u32).collect()
}

/// The drafted run against the plain run of the same request.
fn check(what: &str, n_ctx: usize, accuracy: u64, p: &[u32], params: &GenParams, cancel_at: Option<usize>, tweak: impl Fn(&mut Fake) + Copy) -> (Run, Run) {
    let (f0, c0) = Fake::new(n_ctx, accuracy);
    let (plain, _) = run(f0, &c0, p, &GenParams { draft: false, ..params.clone() }, cancel_at, tweak);
    let (f1, c1) = Fake::new(n_ctx, accuracy);
    let (drafted, _) = run(f1, &c1, p, &GenParams { draft: true, ..params.clone() }, cancel_at, tweak);
    assert_eq!(drafted.tokens, plain.tokens, "{what}: tokens");
    assert_eq!(drafted.reason, plain.reason, "{what}: stop reason");
    assert_eq!(drafted.stats.completion_tokens, plain.stats.completion_tokens, "{what}: completion_tokens");
    assert_eq!(drafted.stats.completion_tokens, drafted.tokens.len(), "{what}: completion_tokens counts the emitted tokens");
    assert_eq!(drafted.seq, plain.seq, "{what}: tokens left in the forward state");
    assert_eq!(plain.counts.drafts + plain.counts.eval_drafts, 0, "{what}: the plain run must not draft");
    assert_eq!((plain.stats.draft_tokens, plain.stats.draft_accepted), (0, 0));
    // statistics agree with what the forward pass saw
    assert_eq!(drafted.stats.draft_tokens, drafted.counts.eval_drafts, "{what}: draft_tokens");
    assert_eq!(drafted.stats.draft_accepted, drafted.counts.accepts, "{what}: draft_accepted");
    assert_eq!(drafted.counts.implicit_rejects, 0, "{what}: every draft must be resolved explicitly");
    assert_eq!(drafted.counts.accepts + drafted.counts.rejects, drafted.counts.eval_drafts, "{what}: every draft is accepted or rejected");
    (plain, drafted)
}

#[test]
fn greedy_drafted_equals_plain() {
    let mut accepted_total = 0;
    for accuracy in [0u64, 35, 80, 100] {
        for seed in 0..12u32 {
            let p = prompt(3 + (seed as usize * 5) % 23, seed);
            for max_tokens in [1usize, 2, 3, 7, 40] {
                let params = GenParams { max_tokens, temperature: 0.0, ..Default::default() };
                let (_, d) = check(&format!("acc {accuracy} seed {seed} max {max_tokens}"), 256, accuracy, &p, &params, None, |_| {});
                accepted_total += d.stats.draft_accepted;
                if accuracy == 0 {
                    assert_eq!(d.stats.draft_accepted, 0);
                }
                if accuracy == 100 && max_tokens == 40 {
                    // every draft is right: two tokens per pass, with no wasted draft on the final token
                    assert_eq!(d.stats.draft_accepted, d.stats.draft_tokens, "every draft is accepted with no wasted final draft");
                    assert!(d.counts.eval_drafts <= max_tokens / 2);
                }
            }
        }
    }
    assert!(accepted_total > 500, "the test must exercise accepted drafts ({accepted_total})");
}

#[test]
fn sampled_drafted_equals_plain_for_the_same_seed() {
    for sparse in [false, true] {
        for seed in 0..10u64 {
            for (temperature, top_k, top_p, min_p) in [(1.0f32, 20usize, 0.95f32, 0.05f32), (0.7, 5, 1.0, 0.0), (1.3, 0, 0.9, 0.0), (1.0, 1, 1.0, 0.0), (0.9, 39, 0.8, 0.1)] {
                let p = prompt(9, seed as u32);
                let params = GenParams { max_tokens: 30, temperature, top_k, top_p, min_p, seed: Some(seed), ..Default::default() };
                let tweak = move |f: &mut Fake| f.sparse = sparse;
                check(&format!("sparse {sparse} seed {seed} t {temperature} k {top_k}"), 256, 60, &p, &params, None, tweak);
            }
        }
    }
}

/// Sparse logits from the forward pass give the same sampled tokens as the
/// dense ones (same seed), with and without drafting.
#[test]
fn sparse_logits_equal_dense_logits() {
    for seed in 0..10u64 {
        for (temperature, top_k) in [(0.0f32, 20usize), (1.0, 20), (0.8, 3)] {
            let p = prompt(6, 100 + seed as u32);
            let params = GenParams { max_tokens: 25, temperature, top_k, seed: Some(seed), ..Default::default() };
            let (dense_run, _) = check("dense", 256, 70, &p, &params, None, |_| {});
            let (sparse_run, _) = check("sparse", 256, 70, &p, &params, None, |f| f.sparse = true);
            assert_eq!(dense_run.tokens, sparse_run.tokens, "seed {seed} t {temperature} k {top_k}");
        }
    }
}

#[test]
fn eog_as_the_right_guess_is_not_committed() {
    let mut eos_runs = 0;
    for seed in 0..40u32 {
        let p = prompt(5, 200 + seed);
        let params = GenParams { max_tokens: 60, temperature: 0.0, ..Default::default() };
        let (plain, drafted) = check(&format!("seed {seed}"), 256, 100, &p, &params, None, |f| f.eog_every = 9);
        if plain.reason == StopReason::Eos {
            eos_runs += 1;
            // the EOG token is never evaluated: the state ends on the last real token
            assert!(!drafted.seq.contains(&EOG));
            assert!(!drafted.tokens.contains(&EOG));
        }
    }
    assert!(eos_runs > 20, "{eos_runs} runs ended on EOG");
}

#[test]
fn max_tokens_and_cancellation_at_the_draft_boundary() {
    for seed in 0..8u32 {
        let p = prompt(4, 300 + seed);
        for max_tokens in 1..=9usize {
            for cancel_at in (1..=max_tokens).map(Some).chain([None]) {
                let params = GenParams { max_tokens, temperature: 0.0, ..Default::default() };
                let (plain, drafted) = check(&format!("seed {seed} max {max_tokens} cancel {cancel_at:?}"), 256, 100, &p, &params, cancel_at, |_| {});
                match cancel_at {
                    Some(c) => {
                        assert_eq!(plain.reason, StopReason::Cancelled);
                        assert_eq!(drafted.tokens.len(), c);
                        // the token the callback refused was not evaluated
                        assert_eq!(drafted.seq.len(), p.len() + c - 1);
                    }
                    None => {
                        assert_eq!(plain.reason, StopReason::Length);
                        // the last token is emitted but not evaluated
                        assert_eq!(drafted.seq.len(), p.len() + max_tokens - 1);
                    }
                }
            }
        }
    }
}

#[test]
fn context_limit_at_the_two_token_boundary() {
    for seed in 0..6u32 {
        for n_prompt in [3usize, 4, 5] {
            for room in 0..6usize {
                let p = prompt(n_prompt, 400 + seed);
                let n_ctx = n_prompt + room;
                let params = GenParams { max_tokens: 50, temperature: 0.0, ..Default::default() };
                // the fake asserts that a draft is only requested with room for two more tokens
                let (plain, drafted) = check(&format!("seed {seed} prompt {n_prompt} room {room}"), n_ctx, 100, &p, &params, None, |_| {});
                assert_eq!(plain.reason, StopReason::Length);
                assert_eq!(drafted.seq.len(), n_ctx, "the context is filled exactly");
                assert_eq!(drafted.tokens.len(), room + 1);
            }
        }
    }
}

#[test]
fn no_guess_and_no_head_fall_back_to_plain_passes() {
    let p = prompt(7, 500);
    let params = GenParams { max_tokens: 30, temperature: 0.0, ..Default::default() };
    let (_, d) = check("half the requests unanswered", 256, 100, &p, &params, None, |f| f.no_guess = 50);
    assert!(d.counts.evals > 1 && d.counts.eval_drafts > 0, "{:?}", d.counts);
    let (_, d) = check("no draft head", 256, 100, &p, &params, None, |f| f.has_head = false);
    assert_eq!((d.counts.eval_drafts, d.stats.draft_tokens), (0, 0));
}

/// The live state after a drafted generation is as reusable as after a plain
/// one: the next turn of the conversation continues from it, whatever the
/// last draft's fate (accepted, rejected, never verified).
#[test]
fn live_state_resumes_after_a_drafted_generation() {
    for accuracy in [0u64, 60, 100] {
        for max_tokens in [1usize, 2, 5, 6, 12] {
            for seed in 0..5u32 {
                let p = prompt(10, 600 + seed);
                let params = GenParams { max_tokens, temperature: 0.0, ..Default::default() };
                let mut out = Vec::new();
                for draft in [false, true] {
                    let (f, c) = Fake::new(256, accuracy);
                    let (first, mut s) = run(f, &c, &p, &GenParams { draft, ..params.clone() }, None, |_| {});
                    // next turn: the prompt, what was generated, a new user message
                    let mut p2 = p.clone();
                    p2.extend_from_slice(&first.tokens);
                    p2.extend_from_slice(&[7, 8, 9]);
                    let mut t2 = Vec::new();
                    let (stats, reason) = s
                        .generate(&p2, &GenParams { draft, max_tokens: 8, temperature: 0.0, ..Default::default() }, &|t| t == EOG, &mut |t| {
                            t2.push(t);
                            true
                        })
                        .unwrap();
                    // everything evaluated in the first turn is reused
                    assert_eq!(*s.last_resume(), Resume::Live(p.len() + first.tokens.len() - 1), "accuracy {accuracy} max {max_tokens} draft {draft}");
                    assert_eq!(stats.prompt_eval_tokens, 4);
                    assert_eq!(c.lock().unwrap().implicit_rejects, 0);
                    out.push((first.tokens, t2, reason, s.seq().to_vec()));
                }
                assert_eq!(out[0], out[1], "accuracy {accuracy} max {max_tokens} seed {seed}");
            }
        }
    }
}
