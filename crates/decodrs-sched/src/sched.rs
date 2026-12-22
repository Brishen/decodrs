//! The scheduler: one loop owning a [`BatchForward`], the page allocator and
//! the prefix tree. [`Scheduler::step`] runs one iteration:
//!
//! 1. **Cancellations** ([`TokenSink::cancelled`]) take effect.
//! 2. **Admission**, oldest request first: look up the deepest checkpoint;
//!    if another request is prefilling a longer shared prefix right now,
//!    *wait* for it (it gets a [`CkptKind::Branch`] point where the two
//!    diverge, and this request forks from that checkpoint later); else
//!    admit if a state slot and the pages it reserves fit in memory, evicting
//!    checkpoints if that makes them fit; else stop admitting (first come,
//!    first served: a big request is not overtaken forever).
//! 3. **The pass**: [`build_pass`] (pure) chooses the rows; pages are grown
//!    for them (evicting checkpoints, or preempting the youngest request when
//!    a sequence outgrows its reservation and nothing can be evicted).
//! 4. **Evaluation and sampling**: one [`BatchForward::eval_batch`]; then,
//!    per sequence, checkpoints at plan points and the sampling loop of
//!    `decodrs_engine::Session::generate`, token for token (same sampler, same
//!    RNG stream, same draft-and-verify and stop rules), so a request
//!    produces what it produces alone.

use std::collections::BTreeMap;
use std::sync::Arc;

use decodrs_api::{GenParams, GenStats, Logits, StopReason};
use decodrs_engine::grammar::{GrammarMatcher, GrammarVocab};
use decodrs_engine::sampler::{Rng, Sampler, SamplingParams};

use crate::alloc::{pages_for, Allocator, PageTable};
use crate::clock::Clock;
use crate::forward::{BatchCaps, BatchForward, RowKind, SeqId, SeqRows, SlotId};
use crate::pass::{build_pass, PassLimits, RowPlan, SeqPhase, SeqState};
use crate::tree::{normalize_plan, placement, Ckpt, CkptKind, NodeId, PrefixTree};

/// Scheduler tuning. Defaults follow `CacheConfig` of `decodrs-engine` where
/// the knob exists there, and the design document otherwise.
#[derive(Clone, Debug)]
pub struct SchedConfig {
    /// Prompt tokens of one sequence per pass (Session's `prefill_chunk`).
    pub prefill_chunk: usize,
    /// Rows per pass without decode rows (clamped to `BatchCaps::max_rows`).
    pub row_cap: usize,
    /// Rows per pass when some sequence decodes.
    pub mixed_row_cap: usize,
    /// Draft rows only while the pass has fewer rows than this.
    pub draft_below: usize,
    /// Live sequences at most (clamped to the row cap, so every decoder
    /// gets a row in every pass).
    pub max_live: usize,
    /// Chunk checkpoints every this many positions (0 = off).
    pub snapshot_interval: usize,
    /// How far before the prompt end to look for the last message boundary.
    pub tail_window: usize,
    /// A finished request leaves a Finish checkpoint only if it is this many
    /// tokens past the deepest checkpoint on its path.
    pub min_finish_save: usize,
    /// Wait for (or checkpoint) a shared prefix only if it saves this many
    /// tokens over the best existing checkpoint.
    pub branch_min_gain: usize,
    /// Checkpoints at most (the memory budget limits them too).
    pub max_checkpoints: usize,
    /// Generated tokens reserved at admission (pages beyond are taken as
    /// needed, preempting the youngest request if memory runs out).
    pub decode_reserve: usize,
    /// Token ids that end a message (for System and Tail placement).
    pub boundary: Vec<u32>,
    /// Check allocator, tree and sequence invariants after every step
    /// (tests; always on with debug assertions).
    pub check_invariants: bool,
    /// Fill `row_cap` with prefill rows first while a prompt backlog exists
    /// (`false` keeps decode-first scheduling).
    pub prefill_first: bool,
}

impl Default for SchedConfig {
    fn default() -> Self {
        Self {
            prefill_chunk: 256,
            row_cap: 256,
            mixed_row_cap: 64,
            draft_below: 4,
            max_live: 16,
            snapshot_interval: 4096,
            tail_window: 32,
            min_finish_save: 64,
            branch_min_gain: 256,
            max_checkpoints: 64,
            decode_reserve: 256,
            boundary: Vec::new(),
            check_invariants: false,
            prefill_first: false,
        }
    }
}

/// Where a request's tokens and its end go.
pub trait TokenSink: Send {
    /// One generated token (never an end-of-generation one); `false` cancels
    /// (like `on_token` of [`decodrs_api::Engine::generate`]).
    fn token(&mut self, t: u32) -> bool;
    /// The end of the request (exactly once).
    fn done(&mut self, result: Result<Finished, String>);
    /// Polled at pass boundaries: cancel the request (client gone).
    fn cancelled(&self) -> bool {
        false
    }
}

/// Per-request counters (design section 5).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ReqCounters {
    /// Arrival to admission (seconds).
    pub queue_s: f64,
    /// Prompt tokens taken from the cache at admission.
    pub cached_tokens: usize,
    /// Arrival to first generated token.
    pub ttft_s: Option<f64>,
    /// Generated tokens per second after the first.
    pub tokens_per_s: f64,
    /// The request waited for another request's in-flight prefix.
    pub waited_for_prefix: bool,
    /// Times the request was preempted (and its tokens recomputed).
    pub preemptions: usize,
}

#[derive(Clone, Debug)]
pub struct Finished {
    pub stats: GenStats,
    pub reason: StopReason,
    pub counters: ReqCounters,
}

/// Whole-run counters (for the simulator and tests).
#[derive(Clone, Debug, Default)]
pub struct SchedStats {
    pub passes: usize,
    /// `rows_hist[r]`: passes with `r` rows.
    pub rows_hist: Vec<usize>,
    pub prefill_rows: usize,
    pub decode_rows: usize,
    pub draft_rows: usize,
    pub drafts_accepted: usize,
    /// Prompt tokens of admitted requests, and those found in the cache.
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub checkpoints_made: usize,
    pub evictions: usize,
    /// Checkpoints not made because no room could be made for them.
    pub checkpoints_skipped: usize,
    pub preemptions: usize,
    pub prefix_waits: usize,
    pub peak_checkpoints: usize,
    pub peak_live: usize,
}

/// Wall time of a scheduler's steps by phase, accumulated (profiling):
/// `admit` (releases, cancellations, admission), `plan` (the row list and
/// its pages), `pass` (the model's calls and everything after them:
/// sampling, token delivery, the prefix tree).
#[derive(Clone, Copy, Debug, Default)]
pub struct StepTiming {
    pub admit: std::time::Duration,
    pub plan: std::time::Duration,
    pub pass: std::time::Duration,
}

/// What one [`Scheduler::step`] did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StepReport {
    /// The pass: `(request, kind, tokens, draft)` per entry.
    pub entries: Vec<RowPlan>,
    pub rows: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Queued,
    Prefill,
    /// The next token to evaluate (sampled and emitted already).
    Decode(u32),
}

#[derive(Debug)]
struct Live {
    seq: SeqId,
    slot: Option<SlotId>,
    pages: PageTable,
    /// Tokens evaluated (`== the device's position`).
    tokens: Vec<u32>,
    /// Checkpoint points ahead, sorted, all `> tokens.len()`.
    plan: Vec<(usize, CkptKind)>,
    /// Positions reserved at admission.
    reserve: usize,
}

struct Req {
    id: u64,
    /// Tokens to evaluate before sampling (grows on preemption by the
    /// tokens generated so far).
    prompt: Vec<u32>,
    prompt_len0: usize,
    params: GenParams,
    sp: SamplingParams,
    top: usize,
    rng: Rng,
    sampler: Sampler,
    grammar: Option<GrammarMatcher>,
    sink: Box<dyn TokenSink>,
    n_gen: usize,
    n_draft: usize,
    n_accepted: usize,
    prompt_eval: usize,
    t_arrival: f64,
    t_admit: Option<f64>,
    t_prefill: Option<f64>,
    t_first: Option<f64>,
    counters: ReqCounters,
    phase: Phase,
    live: Option<Live>,
    admitted_once: bool,
}

/// Where an admitted request starts from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    Empty,
    Ckpt(NodeId),
    /// A live sequence's pages (no recurrent state only).
    Live(u64),
}

fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

pub type IsEog = Arc<dyn Fn(u32) -> bool + Send + Sync>;

pub struct Scheduler {
    caps: BatchCaps,
    cfg: SchedConfig,
    lim: PassLimits,
    max_live: usize,
    is_eog: IsEog,
    gvocab: Option<Arc<GrammarVocab>>,
    clock: Arc<dyn Clock>,
    alloc: Allocator,
    tree: PrefixTree,
    reqs: BTreeMap<u64, Req>,
    next_req: u64,
    next_seq: u32,
    tick: u64,
    /// Skipped checkpoints not reported in the log yet.
    skipped_unreported: usize,
    stats: SchedStats,
    /// Wall time by phase (`DECODRS_SCHED_PROFILE`).
    pub timing: StepTiming,
    /// `DECODRS_SCHED_TRACE=1`: eviction and admission log.
    trace: crate::evict_trace::EvictTrace,
    /// prompts may hold image placeholders ([`BatchForward::takes_images`])
    images: bool,
}

impl Scheduler {
    pub fn new(caps: BatchCaps, cfg: SchedConfig, is_eog: IsEog, clock: Arc<dyn Clock>) -> Self {
        Self::with_vocab(caps, cfg, is_eog, clock, None)
    }

    pub fn with_vocab(
        caps: BatchCaps,
        cfg: SchedConfig,
        is_eog: IsEog,
        clock: Arc<dyn Clock>,
        gvocab: Option<Arc<GrammarVocab>>,
    ) -> Self {
        let row_cap = cfg.row_cap.min(caps.max_rows).max(1);
        let lim = PassLimits {
            row_cap,
            mixed_row_cap: cfg.mixed_row_cap.max(1),
            prefill_chunk: cfg.prefill_chunk.max(1),
            draft_below: cfg.draft_below,
            prefill_first: cfg.prefill_first,
        };
        let max_live = cfg.max_live.clamp(1, row_cap);
        let alloc = Allocator::new(caps.page_size, caps.page_bytes, caps.state_bytes, caps.budget_bytes);
        let mut cfg = cfg;
        cfg.boundary.sort_unstable();
        cfg.boundary.dedup();
        Self { caps, cfg, lim, max_live, is_eog, gvocab, clock, alloc, tree: PrefixTree::new(), reqs: BTreeMap::new(), next_req: 1, next_seq: 1, tick: 0, skipped_unreported: 0, stats: SchedStats::default(), timing: StepTiming::default(), trace: crate::evict_trace::EvictTrace::from_env(), images: false }
    }

    pub fn caps(&self) -> &BatchCaps {
        &self.caps
    }
    pub fn config(&self) -> &SchedConfig {
        &self.cfg
    }
    pub fn stats(&self) -> &SchedStats {
        &self.stats
    }
    pub fn allocator(&self) -> &Allocator {
        &self.alloc
    }
    pub fn tree(&self) -> &PrefixTree {
        &self.tree
    }
    /// No request queued or running.
    pub fn is_idle(&self) -> bool {
        self.reqs.is_empty()
    }
    pub fn n_live(&self) -> usize {
        self.reqs.values().filter(|r| r.live.is_some()).count()
    }
    pub fn n_queued(&self) -> usize {
        self.reqs.values().filter(|r| r.phase == Phase::Queued).count()
    }
    /// Checkpoints as (position, kind), sorted.
    pub fn checkpoints(&self) -> Vec<(usize, CkptKind)> {
        let mut v: Vec<(usize, CkptKind)> = self.tree.ids().into_iter().map(|id| (self.tree.depth(id), self.tree.get(id).kind)).collect();
        v.sort();
        v
    }

    fn now(&self) -> f64 {
        self.clock.now()
    }
    fn tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    /// Let prompts hold ids past the vocabulary: image placeholders the
    /// forward pass resolves ([`crate::forward::BatchForward::takes_images`]).
    pub fn set_images(&mut self, on: bool) {
        self.images = on;
    }

    /// Queue a request. Invalid prompts are answered at once (`sink.done`
    /// with the error, which is also returned).
    pub fn submit(&mut self, prompt: Vec<u32>, params: GenParams, mut sink: Box<dyn TokenSink>) -> Result<u64, String> {
        let err = if prompt.is_empty() {
            Some("empty prompt".to_string())
        } else if prompt.len() > self.caps.n_ctx {
            Some(format!("prompt ({} tokens) exceeds the context size ({} tokens)", prompt.len(), self.caps.n_ctx))
        } else {
            prompt.iter().find(|&&t| t as usize >= self.caps.n_vocab && !(self.images && t & 0x8000_0000 != 0)).map(|t| format!("prompt token id {t} out of range (n_vocab {})", self.caps.n_vocab))
        };
        if let Some(e) = err {
            sink.done(Err(e.clone()));
            return Err(e);
        }
        let grammar = if let Some(src) = &params.grammar {
            if self.gvocab.is_none() {
                let e = "grammar constraining requires a vocabulary on the scheduler".to_string();
                sink.done(Err(e.clone()));
                return Err(e);
            }
            match GrammarMatcher::from_gbnf(src, params.grammar_trigger.clone()) {
                Ok(m) => Some(m),
                Err(e) => {
                    sink.done(Err(e.clone()));
                    return Err(e);
                }
            }
        } else {
            None
        };
        let id = self.next_req;
        self.next_req += 1;
        let sp = SamplingParams::from(&params);
        let top = Sampler::needs_top_with_grammar(&sp, self.caps.n_vocab, grammar.is_some());
        let rng = Rng::new(params.seed.unwrap_or_else(Rng::entropy_seed));
        let n = prompt.len();
        self.reqs.insert(
            id,
            Req {
                id,
                prompt,
                prompt_len0: n,
                params,
                sp,
                top,
                rng,
                sampler: Sampler::new(),
                grammar,
                sink,
                n_gen: 0,
                n_draft: 0,
                n_accepted: 0,
                prompt_eval: 0,
                t_arrival: self.clock.now(),
                t_admit: None,
                t_prefill: None,
                t_first: None,
                counters: ReqCounters::default(),
                phase: Phase::Queued,
                live: None,
                admitted_once: false,
            },
        );
        Ok(id)
    }

    /// Run one iteration (see the module docs). Does nothing when idle.
    pub fn step(&mut self, fwd: &mut dyn BatchForward) -> StepReport {
        let r = self.step_inner(fwd);
        let rep = match r {
            Ok(rep) => rep,
            Err(e) => {
                self.device_failed(fwd, &e);
                StepReport::default()
            }
        };
        self.sync(fwd);
        if self.cfg.check_invariants || cfg!(debug_assertions) {
            if let Err(e) = self.check() {
                panic!("scheduler invariant: {e}");
            }
        }
        if self.skipped_unreported > 0 && self.is_idle() {
            eprintln!("sched: {} checkpoint(s) skipped since the last idle moment: no room could be made ({} in all)", self.skipped_unreported, self.stats.checkpoints_skipped);
            self.skipped_unreported = 0;
        }
        rep
    }

    fn step_inner(&mut self, fwd: &mut dyn BatchForward) -> Result<StepReport, String> {
        let t0 = std::time::Instant::now();
        self.sync(fwd);
        let cancelled: Vec<u64> = self.reqs.values().filter(|r| r.sink.cancelled()).map(|r| r.id).collect();
        for id in cancelled {
            self.finish(fwd, id, Ok(StopReason::Cancelled));
        }
        self.admit(fwd)?;
        let t1 = std::time::Instant::now();
        self.timing.admit += t1 - t0;
        let plan = loop {
            let views = self.views();
            let mut plan = build_pass(&views, &self.lim);
            if plan.is_empty() {
                return Ok(StepReport::default());
            }
            if self.grow_for(fwd, &mut plan) {
                break plan;
            }
        };
        let t2 = std::time::Instant::now();
        self.timing.plan += t2 - t1;
        let r = self.run_pass(fwd, plan);
        self.timing.pass += t2.elapsed();
        r
    }

    // ------------------------------------------------------------ memory

    fn sync(&mut self, fwd: &mut dyn BatchForward) {
        if self.alloc.has_unreported_frees() {
            let (p, s) = self.alloc.take_freed();
            fwd.release(&p, &s);
        }
    }

    /// Pages the live sequences have reserved but not taken yet.
    fn outstanding_pages(&self, except: Option<u64>) -> usize {
        let ps = self.caps.page_size;
        self.reqs
            .values()
            .filter(|r| Some(r.id) != except)
            .filter_map(|r| r.live.as_ref())
            .map(|l| pages_for(l.reserve, ps).saturating_sub(l.pages.len()))
            .sum()
    }

    /// Bytes free after every live sequence's reservation.
    fn available(&self) -> u64 {
        self.alloc.free_bytes().saturating_sub(self.outstanding_pages(None) as u64 * self.caps.page_bytes)
    }

    /// Evict checkpoints until `need` bytes are available, if that can work.
    /// Never evicts `pinned`.
    fn make_room(&mut self, fwd: &mut dyn BatchForward, need: u64, pinned: &[NodeId]) -> bool {
        if self.available() >= need {
            return true;
        }
        let order = self.tree.evict_order(pinned);
        let tables: Vec<&PageTable> = order.iter().map(|&id| &self.tree.get(id).pages).collect();
        let slots = order.iter().filter(|&&id| self.tree.get(id).slot.is_some()).count();
        if self.available() + self.alloc.reclaimable(&tables, slots) < need {
            return false;
        }
        for id in order {
            self.evict(id);
            if self.available() >= need {
                self.sync(fwd);
                return true;
            }
        }
        self.sync(fwd);
        self.available() >= need
    }

    fn evict(&mut self, id: NodeId) {
        if self.trace.on {
            let c = self.tree.get(id);
            let (kind, req, used) = (c.kind, c.req, c.last_used);
            self.trace.evict(self.tree.tokens(id), kind, req, used, self.tick, self.tree.saves(id));
        }
        let mut c = self.tree.remove(id);
        self.alloc.release_table(&mut c.pages);
        if let Some(s) = c.slot {
            self.alloc.free_slot(s);
        }
        self.stats.evictions += 1;
    }

    fn skipped(&mut self) {
        self.stats.checkpoints_skipped += 1;
        self.skipped_unreported += 1;
    }

    /// Evict the first checkpoint in eviction order; false if none.
    fn evict_one(&mut self) -> bool {
        match self.tree.evict_order(&[]).into_iter().next() {
            Some(id) => {
                self.evict(id);
                true
            }
            None => false,
        }
    }

    /// Drop every checkpoint (all memory then belongs to live sequences).
    pub fn clear_cache(&mut self, fwd: &mut dyn BatchForward) {
        for id in self.tree.ids() {
            self.evict(id);
        }
        self.sync(fwd);
    }

    // ------------------------------------------------------- checkpoints

    /// Checkpoint the live sequence of `id` at its current position.
    fn checkpoint(&mut self, fwd: &mut dyn BatchForward, id: u64, kind: CkptKind) -> Result<(), String> {
        let now = self.tick();
        let r = &self.reqs[&id];
        if !r.params.cache_prompt {
            return Ok(());
        }
        let live = r.live.as_ref().expect("live");
        if live.tokens.is_empty() {
            return Ok(());
        }
        if let Some(n) = self.tree.find(&live.tokens) {
            self.tree.touch(n, now);
            let c = self.tree.get_mut(n);
            c.req = c.req.max(id);
            if matches!(kind, CkptKind::System | CkptKind::Branch) && c.kind != CkptKind::System {
                c.kind = kind;
            }
            return Ok(());
        }
        self.trace.why = "a new checkpoint";
        if self.tree.len() >= self.cfg.max_checkpoints && !self.evict_one() {
            self.skipped();
            return Ok(());
        }
        let slot = if self.caps.has_state() {
            if !self.make_room(fwd, self.caps.state_bytes, &[]) {
                self.skipped();
                return Ok(());
            }
            self.sync(fwd);
            let s = self.alloc.alloc_slot().expect("room made");
            let seq = self.reqs[&id].live.as_ref().expect("live").seq;
            if let Err(e) = fwd.save_state(seq, s) {
                self.alloc.free_slot(s);
                return Err(e);
            }
            Some(s)
        } else {
            None
        };
        let live = self.reqs[&id].live.as_ref().expect("live");
        let pages = self.alloc.share(&live.pages, live.tokens.len());
        let tokens = live.tokens.clone();
        let ck = Ckpt { slot, pages, kind, req: id, last_used: now };
        if let Err(mut c) = self.tree.insert(&tokens, ck) {
            // cannot happen (find above), but keep the accounting right
            self.alloc.release_table(&mut c.pages);
            if let Some(s) = c.slot {
                self.alloc.free_slot(s);
            }
        }
        self.stats.checkpoints_made += 1;
        self.stats.peak_checkpoints = self.stats.peak_checkpoints.max(self.tree.len());
        Ok(())
    }

    // --------------------------------------------------------- admission

    fn admit(&mut self, fwd: &mut dyn BatchForward) -> Result<(), String> {
        let queued: Vec<u64> = self.reqs.values().filter(|r| r.phase == Phase::Queued).map(|r| r.id).collect();
        for id in queued {
            if self.n_live() >= self.max_live {
                break;
            }
            let r = &self.reqs[&id];
            let cache = r.params.cache_prompt;
            let max_pos = r.prompt.len() - 1;
            let prompt = r.prompt.clone();
            let (mut src, mut depth) = self.best_source(&prompt, max_pos, cache, id);
            if cache {
                // the wait-for-the-in-flight-prefix rule
                if let Some((a, l)) = self.inflight(&prompt[..max_pos], depth, id) {
                    self.add_plan_point(a, l, CkptKind::Branch);
                    let r = self.reqs.get_mut(&id).expect("queued");
                    if !r.counters.waited_for_prefix {
                        r.counters.waited_for_prefix = true;
                        self.stats.prefix_waits += 1;
                    }
                    continue;
                }
                // a live sequence sitting exactly at the divergence point:
                // checkpoint it now and fork from that
                if self.caps.has_state() {
                    if let Some(a) = self.at_divergence(&prompt[..max_pos], depth, id) {
                        self.checkpoint(fwd, a, CkptKind::Branch)?;
                        (src, depth) = self.best_source(&prompt, max_pos, cache, id);
                    }
                }
            }
            let need = self.admission_bytes(id, depth);
            self.trace.why = "an admission";
            let pinned: Vec<NodeId> = match src {
                Source::Ckpt(n) => vec![n],
                _ => Vec::new(),
            };
            if !self.make_room(fwd, need, &pinned) {
                if self.n_live() == 0 && src != Source::Empty {
                    // the checkpoint to fork from is itself what does not
                    // fit beside the request: start from scratch instead
                    (src, depth) = (Source::Empty, 0);
                    let need = self.admission_bytes(id, depth);
                    if self.make_room(fwd, need, &[]) {
                        self.start(fwd, id, src, depth)?;
                        continue;
                    }
                }
                if self.n_live() == 0 {
                    self.finish(fwd, id, Err(format!("request needs {need} bytes of cache, more than the {} byte pool holds", self.caps.budget_bytes)));
                    continue;
                }
                break;
            }
            self.start(fwd, id, src, depth)?;
        }
        Ok(())
    }

    fn best_source(&self, prompt: &[u32], max_pos: usize, cache: bool, me: u64) -> (Source, usize) {
        if !cache || max_pos == 0 {
            return (Source::Empty, 0);
        }
        let any = !self.caps.has_state();
        let (mut src, mut depth) = match self.tree.lookup(prompt, max_pos, any) {
            Some(h) => (Source::Ckpt(h.node), h.pos),
            None => (Source::Empty, 0),
        };
        if any {
            for r in self.reqs.values() {
                if r.id == me || !r.params.cache_prompt {
                    continue;
                }
                if let Some(l) = &r.live {
                    let n = lcp(&prompt[..max_pos], &l.tokens);
                    if n > depth {
                        (src, depth) = (Source::Live(r.id), n);
                    }
                }
            }
        }
        (src, depth)
    }

    /// A request prefilling a longer shared prefix right now: `(its id, the
    /// divergence point)`.
    fn inflight(&self, prompt: &[u32], depth: usize, me: u64) -> Option<(u64, usize)> {
        let mut best: Option<(u64, usize)> = None;
        for r in self.reqs.values() {
            if r.id == me || r.phase != Phase::Prefill || !r.params.cache_prompt {
                continue;
            }
            let l = lcp(prompt, &r.prompt);
            let at = r.live.as_ref().expect("live").tokens.len();
            if l > at && l >= depth + self.min_gain() && best.is_none_or(|(_, b)| l > b) {
                best = Some((r.id, l));
            }
        }
        best
    }

    /// A live sequence whose position is exactly the divergence point with
    /// `prompt`, worth checkpointing.
    fn at_divergence(&self, prompt: &[u32], depth: usize, me: u64) -> Option<u64> {
        self.reqs.values().find_map(|r| {
            let l = r.live.as_ref()?;
            let n = l.tokens.len();
            (r.id != me && r.params.cache_prompt && n > 0 && n >= depth + self.min_gain() && lcp(prompt, &l.tokens) == n).then_some(r.id)
        })
    }

    /// Tokens a shared prefix must save to be waited for or checkpointed:
    /// `branch_min_gain`, or 1 without recurrent state (a checkpoint is
    /// then only page references).
    fn min_gain(&self) -> usize {
        if self.caps.has_state() {
            self.cfg.branch_min_gain.max(1)
        } else {
            1
        }
    }

    fn add_plan_point(&mut self, id: u64, pos: usize, kind: CkptKind) {
        let r = self.reqs.get_mut(&id).expect("request");
        let end = r.prompt.len();
        let live = r.live.as_mut().expect("live");
        if pos <= live.tokens.len() {
            return;
        }
        live.plan.push((pos, kind));
        normalize_plan(&mut live.plan, live.tokens.len(), end);
    }

    /// Positions to reserve for a request: its prompt and up to
    /// `decode_reserve` generated tokens, plus one for a draft.
    fn reserve_for(&self, r: &Req) -> usize {
        let gen = r.params.max_tokens.saturating_sub(r.n_gen).min(self.cfg.decode_reserve);
        (r.prompt.len() + gen + 1).min(self.caps.n_ctx)
    }

    fn admission_bytes(&self, id: u64, depth: usize) -> u64 {
        let r = &self.reqs[&id];
        let ps = self.caps.page_size;
        let pages = pages_for(self.reserve_for(r), ps) - depth / ps;
        pages as u64 * self.caps.page_bytes + self.caps.state_bytes
    }

    fn start(&mut self, fwd: &mut dyn BatchForward, id: u64, src: Source, depth: usize) -> Result<(), String> {
        if self.trace.on {
            let prompt = self.reqs[&id].prompt.clone();
            self.trace.admit(id, &prompt, depth, self.tick);
        }
        self.sync(fwd);
        let now = self.now();
        let tick = self.tick();
        let seq = SeqId(self.next_seq);
        self.next_seq = self.next_seq.wrapping_add(1);
        let slot = if self.caps.has_state() { Some(self.alloc.alloc_slot().expect("room made")) } else { None };
        let (pages, copy, from) = match src {
            Source::Empty => (PageTable::default(), None, None),
            Source::Ckpt(n) => {
                let c = self.tree.get(n);
                let from = c.slot;
                let (pt, copy) = self.alloc.fork(&c.pages, depth).expect("room made");
                (pt, copy, from)
            }
            Source::Live(a) => {
                let l = self.reqs[&a].live.as_ref().expect("live");
                let (pt, copy) = self.alloc.fork(&l.pages, depth).expect("room made");
                (pt, copy, None)
            }
        };
        // Open the sequence on the backend before committing `r.live = Some(...)`,
        // so a device error here never leaves an unopened sequence in `r.live`
        // for `device_failed` to call `seq_close` on.
        let open_res = (|| -> Result<(), String> {
            if let Some(c) = copy {
                fwd.copy_page(c.src, c.dst, c.n)?;
            }
            fwd.seq_open(seq, slot, from, depth)
        })();
        if let Err(e) = open_res {
            let mut pages = pages;
            self.alloc.release_table(&mut pages);
            if let Some(s) = slot {
                self.alloc.free_slot(s);
            }
            return Err(e);
        }
        let r = self.reqs.get_mut(&id).expect("queued");
        let prompt = r.prompt.clone();
        let mut plan = if r.params.cache_prompt { placement(&prompt, depth, self.cfg.snapshot_interval, self.cfg.tail_window, &self.cfg.boundary) } else { Vec::new() };
        let live = Live { seq, slot, pages, tokens: prompt[..depth].to_vec(), plan: Vec::new(), reserve: 0 };
        r.live = Some(live);
        r.phase = Phase::Prefill;
        if !r.admitted_once {
            r.admitted_once = true;
            r.t_admit = Some(now);
            r.counters.queue_s = now - r.t_arrival;
            r.counters.cached_tokens = depth;
            self.stats.prompt_tokens += r.prompt_len0;
            self.stats.cached_tokens += depth.min(r.prompt_len0);
        }
        let reserve = self.reserve_for(&self.reqs[&id]);
        // the divergence rule for a prefix another live request already passed
        if self.caps.has_state() && self.reqs[&id].params.cache_prompt {
            let max_pos = prompt.len() - 1;
            let mut best = 0;
            for r in self.reqs.values() {
                if r.id == id || !r.params.cache_prompt {
                    continue;
                }
                if let Some(l) = &r.live {
                    let n = lcp(&prompt[..max_pos], &l.tokens);
                    if n <= l.tokens.len() && n >= depth + self.min_gain() {
                        best = best.max(n);
                    }
                }
            }
            if best > 0 {
                plan.push((best, CkptKind::Branch));
                normalize_plan(&mut plan, depth, prompt.len());
            }
        }
        {
            let live = self.reqs.get_mut(&id).expect("live").live.as_mut().expect("live");
            live.plan = plan;
            live.reserve = reserve;
        }
        if self.reqs[&id].params.cache_prompt {
            self.tree.touch_path(&prompt, tick);
        }
        self.stats.peak_live = self.stats.peak_live.max(self.n_live());
        Ok(())
    }

    // --------------------------------------------------------- the pass

    fn views(&self) -> Vec<SeqState> {
        self.reqs
            .values()
            .filter_map(|r| {
                let l = r.live.as_ref()?;
                let pos = l.tokens.len();
                let phase = match r.phase {
                    Phase::Prefill => {
                        let remaining = r.prompt.len() - pos;
                        let until = l.plan.first().map_or(remaining, |&(p, _)| p - pos);
                        SeqPhase::Prefill { remaining, until_ckpt: until }
                    }
                    Phase::Decode(_) => SeqPhase::Decode {
                        can_draft: r.params.draft && self.caps.draft && pos + 2 <= self.caps.n_ctx && r.n_gen + 1 < r.params.max_tokens,
                    },
                    Phase::Queued => unreachable!("live requests are not queued"),
                };
                Some(SeqState { req: r.id, phase })
            })
            .collect()
    }

    /// Would giving request `id` pages up to `positions` keep every
    /// reservation intact?
    fn can_grow(&self, id: u64, positions: usize) -> bool {
        let r = &self.reqs[&id];
        let l = r.live.as_ref().expect("live");
        let ps = self.caps.page_size;
        let new = pages_for(positions, ps).saturating_sub(l.pages.len());
        let own_left = pages_for(l.reserve, ps).saturating_sub(l.pages.len() + new);
        let committed = self.alloc.used_bytes() + (new + own_left + self.outstanding_pages(Some(id))) as u64 * self.caps.page_bytes;
        committed <= self.caps.budget_bytes
    }

    fn grow_pages(&mut self, fwd: &mut dyn BatchForward, id: u64, positions: usize) -> bool {
        self.sync(fwd);
        let r = self.reqs.get_mut(&id).expect("live");
        let l = r.live.as_mut().expect("live");
        self.alloc.grow(&mut l.pages, positions)
    }

    /// Give every planned entry the pages it needs. False when a request had
    /// to be preempted (the plan is stale then).
    fn grow_for(&mut self, fwd: &mut dyn BatchForward, plan: &mut [RowPlan]) -> bool {
        let ps = self.caps.page_size;
        // Phase 1: secure mandatory non-draft pages for all entries first so an
        // optional speculative draft on an earlier entry can never trigger preemption
        // of a live sequence.
        for row in plan.iter() {
            let pos = self.reqs[&row.req].live.as_ref().expect("live").tokens.len();
            let end = pos + row.n;
            let fits = self.can_grow(row.req, end) || {
                // beyond the reservation: make room by evicting
                let l = self.reqs[&row.req].live.as_ref().expect("live");
                let new = pages_for(end, ps).saturating_sub(l.pages.len());
                self.trace.why = "a sequence's growth";
                self.make_room(fwd, new as u64 * self.caps.page_bytes, &[]) && self.can_grow(row.req, end)
            };
            if !fits {
                // else preempt the youngest
                let victim = self.reqs.values().filter(|r| r.live.is_some()).map(|r| r.id).max().expect("a live request");
                if victim == row.req && self.n_live() == 1 {
                    // alone and still no room: the pool is the context limit
                    self.finish(fwd, row.req, Ok(StopReason::Length));
                } else {
                    self.preempt(fwd, victim);
                }
                return false;
            }
            let ok = self.grow_pages(fwd, row.req, end);
            debug_assert!(ok);
        }
        // Phase 2: allocate optional draft pages strictly from remaining free capacity.
        for row in plan.iter_mut() {
            if row.draft {
                let pos = self.reqs[&row.req].live.as_ref().expect("live").tokens.len();
                let end = pos + row.n;
                // a draft never evicts or preempts: only free memory
                if self.can_grow(row.req, end + 1) {
                    self.grow_pages(fwd, row.req, end + 1);
                } else {
                    row.draft = false;
                }
            }
        }
        true
    }

    fn preempt(&mut self, fwd: &mut dyn BatchForward, id: u64) {
        let r = self.reqs.get_mut(&id).expect("live");
        let mut l = r.live.take().expect("live");
        if let Phase::Decode(next) = r.phase {
            // recompute what was generated: it becomes part of the prompt
            let mut p = std::mem::take(&mut l.tokens);
            p.push(next);
            r.prompt = p;
        }
        r.phase = Phase::Queued;
        r.counters.preemptions += 1;
        self.stats.preemptions += 1;
        fwd.seq_close(l.seq);
        self.alloc.release_table(&mut l.pages);
        if let Some(s) = l.slot {
            self.alloc.free_slot(s);
        }
        self.sync(fwd);
    }

    fn run_pass(&mut self, fwd: &mut dyn BatchForward, plan: Vec<RowPlan>) -> Result<StepReport, String> {
        // owned inputs, so the entries can borrow them
        let inputs: Vec<(SeqId, usize, Vec<u32>)> = plan
            .iter()
            .map(|row| {
                let r = &self.reqs[&row.req];
                let l = r.live.as_ref().expect("live");
                let pos = l.tokens.len();
                let toks = match r.phase {
                    Phase::Prefill => r.prompt[pos..pos + row.n].to_vec(),
                    Phase::Decode(t) => vec![t],
                    Phase::Queued => unreachable!(),
                };
                (l.seq, pos, toks)
            })
            .collect();
        let entries: Vec<SeqRows<'_>> = plan
            .iter()
            .zip(&inputs)
            .map(|(row, (seq, pos, toks))| {
                let r = &self.reqs[&row.req];
                let last = row.kind == RowKind::Decode || pos + toks.len() == r.prompt.len();
                SeqRows {
                    seq: *seq,
                    pos: *pos,
                    tokens: toks,
                    pages: r.live.as_ref().expect("live").pages.pages(),
                    kind: row.kind,
                    draft: row.draft,
                    logits: last.then_some(r.top),
                }
            })
            .collect();
        let rows: usize = plan.iter().map(|r| r.rows()).sum();
        let outs = fwd.eval_batch(&entries)?;
        if outs.len() != plan.len() {
            return Err(format!("eval_batch returned {} results for {} entries", outs.len(), plan.len()));
        }
        drop(entries);
        self.stats.passes += 1;
        if self.stats.rows_hist.len() <= rows {
            self.stats.rows_hist.resize(rows + 1, 0);
        }
        self.stats.rows_hist[rows] += 1;
        // Track sequences whose eval_batch output carries an unresolved pending draft
        // so early errors resolve them before `device_failed` calls `seq_close`.
        let mut pending_drafts: Vec<SeqId> = inputs
            .iter()
            .zip(outs.iter())
            .filter_map(|((seq, _, _), out)| out.draft.as_ref().map(|_| *seq))
            .collect();
        let res = (|| -> Result<(), String> {
            for ((row, (seq, _, toks)), out) in plan.iter().zip(inputs).zip(outs) {
                let id = row.req;
                match row.kind {
                    RowKind::Prefill => {
                        self.stats.prefill_rows += toks.len();
                        let r = self.reqs.get_mut(&id).expect("live");
                        r.prompt_eval += toks.len();
                        let l = r.live.as_mut().expect("live");
                        l.tokens.extend_from_slice(&toks);
                        let pos = l.tokens.len();
                        let mut take = None;
                        while let Some(&(p, k)) = l.plan.first() {
                            if p > pos {
                                break;
                            }
                            l.plan.remove(0);
                            if p == pos {
                                take = Some(k);
                            }
                        }
                        let done = pos == r.prompt.len();
                        if let Some(k) = take {
                            self.checkpoint(fwd, id, k)?;
                        }
                        if done {
                            let now = self.now();
                            let r = self.reqs.get_mut(&id).expect("live");
                            r.t_prefill.get_or_insert(now);
                            let logits = out.logits.ok_or("eval_batch returned no logits for a prompt end")?;
                            self.sample(fwd, id, logits, None)?;
                        }
                    }
                    RowKind::Decode => {
                        self.stats.decode_rows += 1;
                        let r = self.reqs.get_mut(&id).expect("live");
                        r.live.as_mut().expect("live").tokens.extend_from_slice(&toks);
                        if out.draft.is_some() {
                            self.stats.draft_rows += 1;
                        }
                        let logits = out.logits.ok_or("eval_batch returned no logits for a decode row")?;
                        if out.draft.is_some() {
                            pending_drafts.retain(|&s| s != seq);
                        }
                        self.sample(fwd, id, logits, out.draft)?;
                    }
                }
            }
            Ok(())
        })();
        if let Err(e) = res {
            for seq in pending_drafts {
                fwd.draft_resolve(seq, false);
            }
            return Err(e);
        }
        Ok(StepReport { entries: plan, rows })
    }

    /// `Session::generate`'s loop from "logits after the last evaluated
    /// token" to "the next token to evaluate" (or the end).
    fn sample(&mut self, fwd: &mut dyn BatchForward, id: u64, logits: Logits, draft: Option<(u32, Logits)>) -> Result<(), String> {
        let n_ctx = self.caps.n_ctx;
        let is_eog = self.is_eog.clone();
        let gvocab = self.gvocab.as_deref();
        let now = self.now();
        let r = self.reqs.get_mut(&id).expect("live");
        let seq = r.live.as_ref().expect("live").seq;
        let stop = 'top: {
            let mut logits = logits;
            let mut sampled = None;
            if let Some((guess, after)) = draft {
                r.n_draft += 1;
                let g = r.grammar.as_ref().zip(gvocab);
                let next = r.sampler.sample_logits_constrained(&logits, &r.sp, &mut r.rng, g);
                if next != guess {
                    fwd.draft_resolve(seq, false);
                    sampled = Some(next);
                } else {
                    // the checks of the top of the loop, before committing
                    let stop = if is_eog(next) && !r.params.ignore_eos {
                        Some(StopReason::Eos)
                    } else {
                        if let (Some(gram), Some(gv)) = (&mut r.grammar, gvocab) {
                            gram.accept_token(gv, next);
                        }
                        r.n_gen += 1;
                        r.t_first.get_or_insert(now);
                        let pos = r.live.as_ref().expect("live").tokens.len();
                        if !r.sink.token(next) {
                            Some(StopReason::Cancelled)
                        } else if r.n_gen >= r.params.max_tokens || pos >= n_ctx {
                            Some(StopReason::Length)
                        } else {
                            None
                        }
                    };
                    if stop.is_some() {
                        fwd.draft_resolve(seq, false);
                        break 'top stop;
                    }
                    fwd.draft_resolve(seq, true);
                    r.n_accepted += 1;
                    self.stats.drafts_accepted += 1;
                    r.live.as_mut().expect("live").tokens.push(guess);
                    logits = after;
                }
            }
            if r.n_gen >= r.params.max_tokens {
                break 'top Some(StopReason::Length);
            }
            let tok = match sampled {
                Some(t) => t,
                None => {
                    let g = r.grammar.as_ref().zip(gvocab);
                    r.sampler.sample_logits_constrained(&logits, &r.sp, &mut r.rng, g)
                }
            };
            if is_eog(tok) && !r.params.ignore_eos {
                break 'top Some(StopReason::Eos);
            }
            if let (Some(gram), Some(gv)) = (&mut r.grammar, gvocab) {
                gram.accept_token(gv, tok);
            }
            r.n_gen += 1;
            r.t_first.get_or_insert(now);
            if !r.sink.token(tok) {
                break 'top Some(StopReason::Cancelled);
            }
            let pos = r.live.as_ref().expect("live").tokens.len();
            if r.n_gen >= r.params.max_tokens || pos >= n_ctx {
                break 'top Some(StopReason::Length);
            }
            r.phase = Phase::Decode(tok);
            None
        };
        if let Some(reason) = stop {
            self.finish(fwd, id, Ok(reason));
        }
        Ok(())
    }

    // ---------------------------------------------------------- the end

    /// End a request: close its sequence (keeping its state as a Finish
    /// checkpoint when its prompt was evaluated), then tell the sink.
    fn finish(&mut self, fwd: &mut dyn BatchForward, id: u64, result: Result<StopReason, String>) {
        let mut r = self.reqs.remove(&id).expect("request");
        let now = self.now();
        if let Some(l) = r.live.take() {
            let keep = result.is_ok() && r.params.cache_prompt && r.t_prefill.is_some() && l.tokens.len() >= r.prompt.len();
            self.retire(fwd, id, l, keep);
        }
        let out = result.map(|reason| {
            let t_admit = r.t_admit.unwrap_or(now);
            let t_prefill = r.t_prefill.unwrap_or(now);
            let mut counters = r.counters.clone();
            counters.ttft_s = r.t_first.map(|t| t - r.t_arrival);
            if let Some(t) = r.t_first {
                let dt = now - t;
                counters.tokens_per_s = if dt > 0.0 { (r.n_gen.saturating_sub(1)) as f64 / dt } else { 0.0 };
            }
            Finished {
                stats: GenStats {
                    prompt_tokens: r.prompt_len0,
                    prompt_eval_tokens: r.prompt_eval,
                    prompt_ms: (t_prefill - t_admit) * 1e3,
                    completion_tokens: r.n_gen,
                    completion_ms: (now - t_prefill).max(0.0) * 1e3,
                    draft_tokens: r.n_draft,
                    draft_accepted: r.n_accepted,
                },
                reason,
                counters,
            }
        });
        r.sink.done(out);
    }

    fn retire(&mut self, fwd: &mut dyn BatchForward, id: u64, mut l: Live, keep: bool) {
        fwd.seq_close(l.seq);
        let pos = l.tokens.len();
        if keep && pos > 0 && self.tree.find(&l.tokens).is_none() {
            let covered = self.tree.path(&l.tokens).last().map_or(0, |&n| self.tree.depth(n));
            self.trace.why = "a finished request's checkpoint";
            if pos >= covered + self.cfg.min_finish_save.max(1) && (self.tree.len() < self.cfg.max_checkpoints || self.evict_one()) {
                self.alloc.truncate(&mut l.pages, pos);
                let now = self.tick();
                let ck = Ckpt { slot: l.slot, pages: l.pages, kind: CkptKind::Finish, req: id, last_used: now };
                match self.tree.insert(&l.tokens, ck) {
                    Ok(_) => self.stats.checkpoints_made += 1,
                    Err(mut c) => {
                        self.alloc.release_table(&mut c.pages);
                        if let Some(s) = c.slot {
                            self.alloc.free_slot(s);
                        }
                    }
                }
                self.stats.peak_checkpoints = self.stats.peak_checkpoints.max(self.tree.len());
                self.sync(fwd);
                return;
            }
        }
        self.alloc.release_table(&mut l.pages);
        if let Some(s) = l.slot {
            self.alloc.free_slot(s);
        }
        self.sync(fwd);
    }

    /// The device failed a call: its state is unknown, so every live request
    /// fails and every checkpoint is dropped. Queued requests stay.
    fn device_failed(&mut self, fwd: &mut dyn BatchForward, e: &str) {
        let live: Vec<u64> = self.reqs.values().filter(|r| r.live.is_some()).map(|r| r.id).collect();
        for id in live {
            let mut r = self.reqs.remove(&id).expect("request");
            let mut l = r.live.take().expect("live");
            fwd.seq_close(l.seq);
            self.alloc.release_table(&mut l.pages);
            if let Some(s) = l.slot {
                self.alloc.free_slot(s);
            }
            r.sink.done(Err(format!("device error: {e}")));
        }
        self.clear_cache(fwd);
    }

    /// Fail every request (shutdown).
    pub fn fail_all(&mut self, fwd: &mut dyn BatchForward, e: &str) {
        let ids: Vec<u64> = self.reqs.keys().copied().collect();
        for id in ids {
            self.finish(fwd, id, Err(e.to_string()));
        }
    }

    // -------------------------------------------------------- invariants

    /// Allocator accounting against every holder, tree shape, sequence
    /// bookkeeping.
    pub fn check(&self) -> Result<(), String> {
        let mut tables: Vec<&PageTable> = Vec::new();
        let mut slots: Vec<SlotId> = Vec::new();
        let ps = self.caps.page_size;
        for r in self.reqs.values() {
            match (&r.live, r.phase) {
                (None, Phase::Queued) => {}
                (Some(l), Phase::Prefill | Phase::Decode(_)) => {
                    tables.push(&l.pages);
                    slots.extend(l.slot);
                    if l.pages.len() < pages_for(l.tokens.len(), ps) {
                        return Err(format!("request {}: pages do not cover its tokens", r.id));
                    }
                    if l.plan.windows(2).any(|w| w[0].0 >= w[1].0) || l.plan.first().is_some_and(|&(p, _)| p <= l.tokens.len()) {
                        return Err(format!("request {}: bad plan {:?}", r.id, l.plan));
                    }
                    if self.caps.has_state() != l.slot.is_some() {
                        return Err(format!("request {}: slot", r.id));
                    }
                }
                _ => return Err(format!("request {}: phase {:?} with live = {}", r.id, r.phase, r.live.is_some())),
            }
        }
        if self.n_live() > self.max_live {
            return Err("too many live sequences".into());
        }
        for id in self.tree.ids() {
            let c = self.tree.get(id);
            tables.push(&c.pages);
            slots.extend(c.slot);
            if c.pages.len() != pages_for(self.tree.depth(id), ps) {
                return Err(format!("checkpoint at {}: {} pages", self.tree.depth(id), c.pages.len()));
            }
            if self.caps.has_state() != c.slot.is_some() {
                return Err("checkpoint slot".into());
            }
        }
        self.alloc.check(&tables, &slots)?;
        if self.alloc.used_bytes() + self.outstanding_pages(None) as u64 * self.caps.page_bytes > self.caps.budget_bytes {
            return Err("reservations exceed the budget".into());
        }
        self.tree.check()
    }
}
