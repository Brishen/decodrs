//! One generation sequence over a [`Forward`]: prompt cache with
//! recurrent-state snapshots, chunked prefill, and the sampling loop.
//!
//! # Prompt cache
//!
//! The model's recurrent layers can't be truncated, only rewound to a
//! snapshot. The session remembers the tokens currently in the forward state
//! (`seq`, always `== fwd.n_past()` long) and a bounded set of snapshots, each
//! tagged with the exact token prefix it was taken after. For a new prompt `P`
//! it resumes from the deepest usable point at or before `|P| - 1` (at least
//! one prompt token must be evaluated to get logits):
//!
//! * the live state, if `seq` is a prefix of `P` (no restore needed), or
//! * the snapshot with the greatest position whose token prefix is a prefix of `P`,
//! * else a full `reset`.
//!
//! Snapshot positions taken while evaluating a prompt (see [`Session::plan`]):
//!
//! * **End** — the end of the prompt. The next agent turn re-renders the
//!   previous assistant message from the parsed output; any difference from
//!   what was generated (reasoning trimmed differently, re-serialised tool-call
//!   arguments, non-canonical token splits) makes it diverge *after* this point.
//! * **Tail** — just after the last message boundary (EOG token such as
//!   `<|im_end|>`) within `tail_window` tokens of the end, i.e. before the
//!   generation prefix `\n<|im_start|>assistant\n<think>\n`; `|P| - 1` if
//!   there is none. Covers exact repeats (retries) and re-renders that diverge
//!   inside the generation prefix: e.g. history with empty/dropped reasoning
//!   renders `<think>\n\n</think>`, whose `"\n\n"` token differs from the
//!   prompt's last `"\n"` token, so it diverges one token before the end.
//! * **System** — just after the first message boundary: the system prompt +
//!   tool definitions that opencode resends verbatim in every request,
//!   including new sessions and subagents with the same prompt.
//! * **Chunk** — every `snapshot_interval` absolute positions, so long shared
//!   prefixes are reusable even without message structure.
//! * **Live** — when a request is about to abandon the live state for a
//!   different branch (it diverges *inside the previous prompt*, e.g. an
//!   interleaved title / subagent request), the live state (previous prompt +
//!   its generated tokens) is saved first if that saves at least
//!   `min_live_save` tokens over the best existing snapshot of that branch. If
//!   instead the new prompt shares the whole previous prompt, the branch is the
//!   same conversation and the generated tail is dead, so nothing is saved.
//!
//! In the common opencode case the re-rendered history matches the generated
//! tokens exactly and the next request simply continues the live state.
//!
//! Eviction (when `max_snapshots` is reached, or `snapshot()` fails): the
//! victim is the least recently used snapshot of the lowest class:
//! 0. End / Tail / Live snapshots superseded by a snapshot of a *later*
//!    request extending them (the conversation has moved past them);
//! 1. Chunk snapshots extended by another snapshot (a deeper one exists on the
//!    same branch);
//! 2. everything else (branch leaves, System snapshots).

use std::sync::Arc;
use std::time::Instant;

use decodrs_api::{Forward, GenParams, GenStats, Logits, SnapshotId, StopReason};

use crate::grammar::{GrammarMatcher, GrammarVocab};
use crate::sampler::{Rng, Sampler, SamplingParams};

/// Prompt-cache and prefill tuning.
#[derive(Clone, Debug)]
pub struct CacheConfig {
    /// Maximum number of live snapshots (0 disables snapshots; the live state
    /// is still reused). Each costs one recurrent state (~157 MB on the GPU).
    pub max_snapshots: usize,
    /// Snapshot every this many absolute positions during prefill (0 = off).
    pub snapshot_interval: usize,
    /// Tokens per `eval` call during prefill.
    pub prefill_chunk: usize,
    /// How far before the prompt end to look for the last message boundary.
    pub tail_window: usize,
    /// Minimum tokens a Live snapshot must save to be taken.
    pub min_live_save: usize,
    /// Log one line per request describing the cache decision.
    pub verbose: bool,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            max_snapshots: 8,
            snapshot_interval: 4096,
            prefill_chunk: 512,
            tail_window: 32,
            min_live_save: 64,
            verbose: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SnapKind {
    Chunk,
    Tail,
    End,
    Live,
    System,
}

#[derive(Debug)]
struct Snap {
    id: SnapshotId,
    tokens: Vec<u32>,
    kind: SnapKind,
    /// Request that created (or last re-took) it.
    req: u64,
    last_used: u64,
}

impl Snap {
    fn pos(&self) -> usize {
        self.tokens.len()
    }
}

/// Public view of a snapshot (tests / diagnostics).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapInfo {
    pub pos: usize,
    pub kind: SnapKind,
}

/// Where a request resumed from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Resume {
    Reset,
    Live(usize),
    Snapshot(usize, SnapKind),
    /// `cache_prompt = false`.
    Disabled,
}

pub struct Session {
    fwd: Box<dyn Forward>,
    cfg: CacheConfig,
    /// Token ids that end a message (sorted).
    boundary: Vec<u32>,
    seq: Vec<u32>,
    /// Prompt length / request id of the request that produced `seq`.
    live_prompt_len: usize,
    live_req: u64,
    snaps: Vec<Snap>,
    clock: u64,
    req: u64,
    sampler: Sampler,
    gvocab: Option<Arc<GrammarVocab>>,
    last_resume: Resume,
    in_prefill: bool,
}

fn is_prefix(prefix: &[u32], of: &[u32]) -> bool {
    prefix.len() <= of.len() && of[..prefix.len()] == *prefix
}

fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl Session {
    /// [`decodrs_api::Engine::add_media`]: the forward pass encodes the image.
    pub fn add_media(&mut self, data: &[u8]) -> Result<Vec<u32>, String> {
        self.fwd.add_media(data)
    }

    pub fn new(mut fwd: Box<dyn Forward>, cfg: CacheConfig, mut boundary: Vec<u32>) -> Self {
        fwd.reset();
        boundary.sort_unstable();
        boundary.dedup();
        Self {
            fwd,
            cfg,
            boundary,
            seq: Vec::new(),
            live_prompt_len: 0,
            live_req: 0,
            snaps: Vec::new(),
            clock: 0,
            req: 0,
            sampler: Sampler::new(),
            gvocab: None,
            last_resume: Resume::Reset,
            in_prefill: false,
        }
    }

    /// Attach a compact vocabulary byte table so `GenParams::grammar` can
    /// constrain token sampling.
    pub fn set_grammar_vocab(&mut self, vocab: Arc<GrammarVocab>) {
        self.gvocab = Some(vocab);
    }

    pub fn n_ctx(&self) -> usize {
        self.fwd.n_ctx()
    }

    pub fn config(&self) -> &CacheConfig {
        &self.cfg
    }

    /// Tokens currently in the forward state.
    pub fn seq(&self) -> &[u32] {
        &self.seq
    }

    /// Current snapshots, sorted by position.
    pub fn snapshots(&self) -> Vec<SnapInfo> {
        let mut v: Vec<SnapInfo> = self
            .snaps
            .iter()
            .map(|s| SnapInfo {
                pos: s.pos(),
                kind: s.kind,
            })
            .collect();
        v.sort_by_key(|s| (s.pos, s.kind));
        v
    }

    pub fn last_resume(&self) -> &Resume {
        &self.last_resume
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    fn is_boundary(&self, t: u32) -> bool {
        self.boundary.binary_search(&t).is_ok()
    }

    fn invalidate(&mut self) {
        self.fwd.reset();
        self.seq.clear();
        self.live_prompt_len = 0;
    }

    /// Snapshot positions (with kinds) for evaluating `prompt` from `start`.
    /// All positions are in `(start, prompt.len()]`, sorted, unique.
    pub fn plan(&self, prompt: &[u32], start: usize) -> Vec<(usize, SnapKind)> {
        let e = prompt.len();
        let mut v: Vec<(usize, SnapKind)> = Vec::new();
        if self.cfg.snapshot_interval > 0 {
            let iv = self.cfg.snapshot_interval;
            let mut p = (start / iv + 1) * iv;
            while p < e {
                v.push((p, SnapKind::Chunk));
                p += iv;
            }
        }
        if let Some(i) = prompt.iter().position(|&t| self.is_boundary(t)) {
            v.push((i + 1, SnapKind::System));
        }
        let lo = e.saturating_sub(self.cfg.tail_window + 1);
        let tail = (lo..e - 1)
            .rev()
            .find(|&i| self.is_boundary(prompt[i]))
            .map(|i| i + 1)
            .unwrap_or(e - 1);
        v.push((tail, SnapKind::Tail));
        v.push((e, SnapKind::End));
        v.retain(|&(p, _)| p > start && p <= e && p > 0);
        // One kind per position: End > System > Tail > Chunk.
        let rank = |k: SnapKind| match k {
            SnapKind::End => 3,
            SnapKind::System => 2,
            SnapKind::Tail => 1,
            _ => 0,
        };
        v.sort_by_key(|&(p, k)| (p, std::cmp::Reverse(rank(k))));
        v.dedup_by_key(|x| x.0);
        v
    }

    fn class(&self, s: &Snap) -> u8 {
        let extends = |t: &Snap| t.pos() > s.pos() && is_prefix(&s.tokens, &t.tokens);
        // While a request is prefilling, its partial sequence counts as a newer
        // snapshot extending everything it has passed through.
        let passed_by_current = self.in_prefill
            && s.req < self.req
            && self.seq.len() > s.pos()
            && is_prefix(&s.tokens, &self.seq);
        match s.kind {
            SnapKind::End | SnapKind::Tail | SnapKind::Live => {
                if passed_by_current || self.snaps.iter().any(|t| t.req > s.req && extends(t)) {
                    0
                } else {
                    2
                }
            }
            SnapKind::Chunk => {
                if self.snaps.iter().any(extends) {
                    1
                } else {
                    2
                }
            }
            SnapKind::System => 2,
        }
    }

    /// Drop the eviction victim. Returns false if there was nothing to drop.
    fn evict_one(&mut self) -> bool {
        let victim = (0..self.snaps.len()).min_by_key(|&i| {
            let s = &self.snaps[i];
            (self.class(s), s.last_used)
        });
        match victim {
            Some(i) => {
                let s = self.snaps.swap_remove(i);
                self.fwd.drop_snapshot(s.id);
                true
            }
            None => false,
        }
    }

    /// Snapshot the current state (`seq`) as `kind`, created by request `req`.
    fn take_snapshot(&mut self, kind: SnapKind, req: u64) {
        if self.cfg.max_snapshots == 0 {
            return;
        }
        let now = self.tick();
        if let Some(s) = self.snaps.iter_mut().find(|s| s.tokens == self.seq) {
            s.last_used = now;
            s.req = s.req.max(req);
            if kind == SnapKind::System {
                s.kind = kind;
            }
            return;
        }
        while self.snaps.len() >= self.cfg.max_snapshots {
            if !self.evict_one() {
                break;
            }
        }
        let id = match self.fwd.snapshot() {
            Ok(id) => id,
            Err(e) => {
                // Out of memory (most likely): make room once and retry.
                if !self.evict_one() {
                    self.log(&format!("snapshot at {} failed: {e}", self.seq.len()));
                    return;
                }
                match self.fwd.snapshot() {
                    Ok(id) => id,
                    Err(e) => {
                        self.log(&format!("snapshot at {} failed: {e}", self.seq.len()));
                        return;
                    }
                }
            }
        };
        self.snaps.push(Snap {
            id,
            tokens: self.seq.clone(),
            kind,
            req,
            last_used: now,
        });
    }

    fn log(&self, msg: &str) {
        if self.cfg.verbose {
            eprintln!("decodrs-engine: {msg}");
        }
    }

    /// Save the live state before abandoning it for a different branch.
    fn maybe_save_live(&mut self, prompt: &[u32]) {
        if self.cfg.max_snapshots == 0 || self.seq.is_empty() {
            return;
        }
        if lcp(&self.seq, prompt) >= self.live_prompt_len {
            return; // same conversation; the generated tail is dead
        }
        let covered = self
            .snaps
            .iter()
            .filter(|s| is_prefix(&s.tokens, &self.seq))
            .map(|s| s.pos())
            .max()
            .unwrap_or(0);
        if self.seq.len() >= covered + self.cfg.min_live_save {
            let req = self.live_req;
            self.take_snapshot(SnapKind::Live, req);
        }
    }

    /// Put the forward state on a prefix of `prompt` (len <= |prompt| - 1)
    /// and return that length.
    fn prepare(&mut self, prompt: &[u32], cache: bool) -> usize {
        if !cache {
            self.invalidate();
            self.last_resume = Resume::Disabled;
            return 0;
        }
        let target = prompt.len() - 1;
        let live_ok = self.seq.len() <= target && is_prefix(&self.seq, prompt);
        if !live_ok {
            self.maybe_save_live(prompt);
        }
        // Snapshots on this prompt's branch count as recently used (keeps e.g.
        // the System snapshot ahead of dead branch leaves in LRU order).
        let now = self.tick();
        for s in self.snaps.iter_mut() {
            if is_prefix(&s.tokens, prompt) {
                s.last_used = now;
            }
        }
        let best = (0..self.snaps.len())
            .filter(|&i| {
                let s = &self.snaps[i];
                s.pos() <= target && is_prefix(&s.tokens, prompt)
            })
            .max_by_key(|&i| (self.snaps[i].pos(), self.snaps[i].last_used));
        let best_pos = best.map(|i| self.snaps[i].pos()).unwrap_or(0);
        if live_ok && self.seq.len() >= best_pos {
            self.last_resume = if self.seq.is_empty() {
                Resume::Reset
            } else {
                Resume::Live(self.seq.len())
            };
            return self.seq.len();
        }
        let Some(i) = best else {
            self.invalidate();
            self.last_resume = Resume::Reset;
            return 0;
        };
        let id = self.snaps[i].id;
        match self.fwd.restore(id) {
            Ok(()) => {
                let now = self.tick();
                let s = &mut self.snaps[i];
                s.last_used = now;
                self.seq.clone_from(&s.tokens);
                self.last_resume = Resume::Snapshot(s.pos(), s.kind);
                self.seq.len()
            }
            Err(e) => {
                self.log(&format!(
                    "restore of snapshot {id} failed: {e}; dropping it"
                ));
                let s = self.snaps.swap_remove(i);
                self.fwd.drop_snapshot(s.id);
                // The forward state is unknown now.
                self.invalidate();
                // Retry the selection from the (now empty) state.
                self.prepare(prompt, true)
            }
        }
    }

    /// Evaluate `prompt[start..]`, snapshotting at the planned positions.
    fn prefill(
        &mut self,
        prompt: &[u32],
        start: usize,
        snapshots: bool,
    ) -> Result<Vec<f32>, String> {
        let plan = if snapshots && self.cfg.max_snapshots > 0 {
            self.plan(prompt, start)
        } else {
            Vec::new()
        };
        self.in_prefill = true;
        let r = self.prefill_inner(prompt, start, &plan);
        self.in_prefill = false;
        r
    }

    fn prefill_inner(
        &mut self,
        prompt: &[u32],
        start: usize,
        plan: &[(usize, SnapKind)],
    ) -> Result<Vec<f32>, String> {
        let chunk = self.cfg.prefill_chunk.max(1);
        let mut pos = start;
        let mut next = 0usize;
        let mut logits = Vec::new();
        while pos < prompt.len() {
            let mut stop = (pos + chunk).min(prompt.len());
            if let Some(&(p, _)) = plan.get(next) {
                stop = stop.min(p);
            }
            match self.fwd.eval(&prompt[pos..stop]) {
                Ok(l) => logits = l,
                Err(e) => {
                    self.invalidate();
                    return Err(format!("prompt eval failed: {e}"));
                }
            }
            self.seq.extend_from_slice(&prompt[pos..stop]);
            pos = stop;
            if let Some(&(p, kind)) = plan.get(next) {
                if p == pos {
                    let req = self.req;
                    self.take_snapshot(kind, req);
                    next += 1;
                }
            }
        }
        Ok(logits)
    }

    /// Evaluate `prompt`, then sample until a stop condition.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        is_eog: &dyn Fn(u32) -> bool,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(GenStats, StopReason), String> {
        let n_ctx = self.fwd.n_ctx();
        if prompt.is_empty() {
            return Err("empty prompt".into());
        }
        if prompt.len() > n_ctx {
            return Err(format!(
                "prompt ({} tokens) exceeds the context size ({n_ctx} tokens)",
                prompt.len()
            ));
        }
        let n_vocab = self.fwd.n_vocab();
        // ids past the vocabulary stand for image positions of a forward pass
        // with a vision encoder (it rejects the ones it did not hand out)
        let media = self.fwd.supports_images();
        if let Some(&t) = prompt.iter().find(|&&t| t as usize >= n_vocab && !media) {
            return Err(format!(
                "prompt token id {t} out of range (n_vocab {n_vocab})"
            ));
        }
        self.req += 1;
        let t0 = Instant::now();
        let start = self.prepare(prompt, params.cache_prompt);
        debug_assert_eq!(self.seq.len(), self.fwd.n_past());
        let mut logits = Logits::Dense(self.prefill(prompt, start, params.cache_prompt)?);
        self.live_prompt_len = prompt.len();
        self.live_req = self.req;
        let prompt_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.log(&format!(
            "prompt {} tokens, resume {:?}, evaluated {}, snapshots {:?}",
            prompt.len(),
            self.last_resume,
            prompt.len() - start,
            self.snapshots()
                .iter()
                .map(|s| (s.pos, s.kind))
                .collect::<Vec<_>>()
        ));

        let t1 = Instant::now();
        let sp = SamplingParams::from(params);
        let mut grammar = match (&params.grammar, &self.gvocab) {
            (Some(gbnf), Some(_)) => Some(GrammarMatcher::from_gbnf(gbnf, params.grammar_trigger.clone())?),
            (Some(_), None) => return Err("grammar requested but engine has no vocabulary attached".into()),
            (None, _) => None,
        };
        let gvocab = self.gvocab.as_deref();
        // how many of the best logits the sampler looks at (0 = all of them):
        // a forward pass may then skip copying the rest to the host
        let top = Sampler::needs_top_with_grammar(&sp, n_vocab, grammar.is_some());
        let mut rng = Rng::new(params.seed.unwrap_or_else(Rng::entropy_seed));
        let mut n_gen = 0usize;
        // Draft-and-verify: after each sampled token ask the forward pass for
        // guesses of the next ones and evaluate them all in one pass. The
        // token sampled from the logits before a guess decides: if it is the
        // guess, the logits after the guess are already there. Every position
        // is still sampled exactly once, in order, from the same logits as in
        // one-token decoding, so the output (and the RNG stream) is the same.
        let (mut n_draft, mut n_accepted) = (0usize, 0usize);
        // a token already sampled from `logits` (after a rejected draft)
        let mut sampled: Option<u32> = None;
        let reason = loop {
            if n_gen >= params.max_tokens {
                break StopReason::Length;
            }
            let tok = match sampled.take() {
                Some(t) => t,
                None => self.sampler.sample_logits_constrained(
                    &logits,
                    &sp,
                    &mut rng,
                    grammar.as_ref().zip(gvocab),
                ),
            };
            if let (Some(g), Some(v)) = (grammar.as_mut(), gvocab) {
                g.accept_token(v, tok);
            }
            if !params.ignore_eos && is_eog(tok) {
                break StopReason::Eos;
            }
            n_gen += 1;
            if !on_token(tok) {
                break StopReason::Cancelled;
            }
            if n_gen >= params.max_tokens || self.seq.len() >= n_ctx {
                break StopReason::Length;
            }
            // every drafted token needs a context position and a remaining max_tokens slot
            let room = n_ctx.saturating_sub(self.seq.len() + 1);
            let gen_room = params.max_tokens.saturating_sub(n_gen + 1);
            let want = if params.draft { self.fwd.max_drafts().min(params.draft_max).min(room).min(gen_room) } else { 0 };
            let drafts = if want == 0 {
                Vec::new()
            } else {
                match self.fwd.draft_n(tok, want) {
                    Ok(d) => d,
                    Err(e) => {
                        self.invalidate();
                        return Err(format!("draft failed: {e}"));
                    }
                }
            };
            if drafts.is_empty() {
                match self.fwd.eval_k(&[tok], top) {
                    Ok(l) => logits = l,
                    Err(e) => {
                        self.invalidate();
                        return Err(format!("eval failed: {e}"));
                    }
                }
                self.seq.push(tok);
                continue;
            }
            n_draft += drafts.len();
            match self.fwd.eval_drafts_k(tok, &drafts, top) {
                Ok(l) => logits = l,
                Err(e) => {
                    self.invalidate();
                    return Err(format!("eval failed: {e}"));
                }
            }
            self.seq.push(tok);
            // Each guess in turn: the token sampled from the logits before it
            // decides. A right guess goes through exactly the checks of the
            // top of the loop before it is committed: a token that would not
            // have been evaluated there is not committed here either.
            let mut stop = None;
            for &guess in &drafts {
                let next = self.sampler.sample_logits_constrained(
                    &logits,
                    &sp,
                    &mut rng,
                    grammar.as_ref().zip(gvocab),
                );
                if next != guess {
                    self.fwd.reject_draft();
                    sampled = Some(next);
                    break;
                }
                if let (Some(g), Some(v)) = (grammar.as_mut(), gvocab) {
                    g.accept_token(v, next);
                }
                stop = if !params.ignore_eos && is_eog(next) {
                    Some(StopReason::Eos)
                } else {
                    n_gen += 1;
                    if !on_token(next) {
                        Some(StopReason::Cancelled)
                    } else if n_gen >= params.max_tokens || self.seq.len() >= n_ctx {
                        Some(StopReason::Length)
                    } else {
                        None
                    }
                };
                if stop.is_some() {
                    self.fwd.reject_draft();
                    break;
                }
                match self.fwd.accept_draft_k(top) {
                    Ok(l) => logits = l,
                    Err(e) => {
                        self.invalidate();
                        return Err(format!("eval failed: {e}"));
                    }
                }
                n_accepted += 1;
                self.seq.push(next);
            }
            if let Some(reason) = stop {
                break reason;
            }
        };
        debug_assert_eq!(self.seq.len(), self.fwd.n_past());
        let stats = GenStats {
            prompt_tokens: prompt.len(),
            prompt_eval_tokens: prompt.len() - start,
            prompt_ms,
            completion_tokens: n_gen,
            completion_ms: t1.elapsed().as_secs_f64() * 1e3,
            draft_tokens: n_draft,
            draft_accepted: n_accepted,
        };
        Ok((stats, reason))
    }
}
