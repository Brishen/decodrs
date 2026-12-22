//! The recorded pass ("pass replay"): with it on, [`NvBackend::launch`]
//! does not call `cuLaunchKernel` but appends the launch to a list; the
//! list is flushed before any other stream-ordered driver call (a copy, a
//! memset, an event, a sync, a free: the `cu!` macro does it), so the
//! device sees the same operations in the same order. A flush replays the
//! list as one driver-API graph: the first time a sequence of kernels and
//! shapes is seen, it is built and instantiated; later flushes of the same
//! sequence update the arguments that changed
//! (`cuGraphExecKernelNodeSetParams`) and relaunch the instantiated graph.
//!
//! Determinism: a replay runs the same kernels, grids and argument values,
//! in the same stream order, as the direct launches would; the results are
//! the same bits (tests/pass_replay.rs). The models' op calls do not change.
//!
//! What a pass must guarantee:
//!
//! * For correctness: nothing outside the driver calls observes or feeds
//!   the device between a launch and the next driver call (no host memory
//!   mapped into kernels, no managed memory; decodrs has none), and every
//!   stream-ordered or synchronising driver call goes through `cu!` (the
//!   calls made outside it are the recorder's own, function lookups,
//!   attributes, `mem_get_info`, peer access and `Drop`, which flushes
//!   first). Argument values are copied when a launch is recorded, so a
//!   pointer or scalar may change after it. Under these, any pass is safe.
//! * For a pass to become ONE graph (the speed): no allocation or free of
//!   device memory in the middle (it is a stream-ordered call: the pending
//!   launches go out first and the pass is split in two) and the same
//!   kernels and shapes each time (else a different graph: up to
//!   [`CACHE_MAX`] are kept). Pointers may change between passes (the
//!   changed arguments are rewritten), but fixed ones cost nothing.
//!
//! [`ReplayStats::mem_splits`] counts the flushes an allocation or a free
//! forced; with [`NvBackend::set_pass_replay_strict`] a debug build panics
//! on one (turn it on after warm-up: a first pass may grow scratch).

use super::graph::{GraphChain, Launch};
use super::{Arg, NvBackend};
use crate::Result;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};

/// Shorter sequences are launched directly (a graph launch costs about as
/// much as a few kernel launches).
const MIN_GRAPH: usize = 4;
/// Instantiated graphs kept (by sequence of kernels and shapes); the least
/// recently replayed goes first.
const CACHE_MAX: usize = 64;
/// A sequence is instantiated only when it has been flushed this many
/// times (a prompt chunk of a size seen once never pays the instantiation).
const SEEN_BEFORE_GRAPH: u32 = 2;
/// Sequences counted but not yet instantiated (forgotten beyond this).
const SEEN_MAX: usize = 1024;

/// State of the recorded pass.
#[derive(Default)]
pub struct Replay {
    pending: Vec<Launch>,
    /// signature -> (graph, last flush number it served)
    cache: HashMap<u64, (GraphChain, u64)>,
    /// signature -> flushes seen without a graph
    seen: HashMap<u64, u32>,
    flushes: u64,
    /// debug builds: an allocation or free with launches pending panics
    strict: bool,
    /// `DECODRS_PASS_REPLAY_LOG=n`: the counts on stderr every `n` flushes
    log_every: u64,
    /// launches go out directly for now (`NvBackend::set_pass_replay_paused`)
    pub(crate) paused: bool,
    /// flushes of a sequence before it gets a graph (`DECODRS_PASS_REPLAY_SEEN`, else [`SEEN_BEFORE_GRAPH`])
    seen_before: u32,
    pub stats: ReplayStats,
}

/// What the recorder did (for measurements and tests).
#[derive(Clone, Copy, Debug, Default)]
pub struct ReplayStats {
    /// flushes replayed from an instantiated graph
    pub replays: u64,
    /// graphs built and instantiated
    pub builds: u64,
    /// kernel nodes whose arguments were updated before a replay
    pub updated_nodes: u64,
    /// launches issued directly (short flushes, sequences seen too few times)
    pub direct: u64,
    /// graphs dropped from the cache
    pub evictions: u64,
    /// flushes forced by an allocation or free of device memory with
    /// launches pending (a pass split in two)
    pub mem_splits: u64,
}

/// Whether a driver call must see the deferred launches first: everything
/// stream-ordered or synchronising, not the launch / graph / attribute /
/// context calls the recorder itself makes.
pub(crate) fn orders_stream(call: &str) -> bool {
    !(call.contains("launch_kernel") || call.contains("graph_") || call.contains("func_set_attribute") || call.contains("module_get_function") || call.contains("ctx_set_current") || call.contains("mem_get_info"))
}

impl Replay {
    /// A recorder with nothing pending (`DECODRS_PASS_REPLAY_LOG=n`: its
    /// counts on stderr every `n` flushes, for servers).
    pub fn new() -> Replay {
        let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<u64>().ok());
        Replay { log_every: env("DECODRS_PASS_REPLAY_LOG").unwrap_or(0), seen_before: env("DECODRS_PASS_REPLAY_SEEN").map_or(SEEN_BEFORE_GRAPH, |v| v.max(1) as u32), ..Replay::default() }
    }

    pub(crate) fn take_graphs(&mut self) -> Vec<GraphChain> {
        self.cache.drain().map(|(_, (g, _))| g).collect()
    }
}

fn signature(ls: &[Launch]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for l in ls {
        (l.name, l.grid, l.block, l.smem, l.args.len()).hash(&mut h);
    }
    ls.len().hash(&mut h);
    h.finish()
}

fn same_shapes(a: &[Launch], b: &[Launch]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.same_shape(y))
}

impl NvBackend {
    /// Turn the recorded pass on or off (off flushes what is pending and frees cached graphs).
    pub fn set_pass_replay(&mut self, on: bool) -> Result<()> {
        self.enter()?;
        self.flush_deferred()?;
        if let Some(mut old) = self.replay.take() {
            for g in old.take_graphs() {
                self.graph_free(g)?;
            }
        }
        self.replay = on.then(Replay::new);
        Ok(())
    }

    /// Debug builds: panic when an allocation or free of device memory
    /// splits a recorded pass (to verify that a steady pass allocates
    /// nothing). No effect in release builds or with the recorder off.
    pub fn set_pass_replay_strict(&mut self, on: bool) {
        if let Some(r) = self.replay.as_mut() {
            r.strict = on;
        }
    }

    /// Suspend or resume recording without dropping the graphs: while
    /// paused, launches go out directly (what is pending goes out first). A
    /// model pauses for the passes that gain nothing from a graph.
    pub fn set_pass_replay_paused(&mut self, paused: bool) -> Result<()> {
        if self.replay.as_ref().is_some_and(|r| r.paused != paused) {
            self.enter()?;
            self.flush_deferred()?;
            self.replay.as_mut().unwrap().paused = paused;
        }
        Ok(())
    }

    /// The `cu!` macro's flush before a stream-ordered driver call `call`.
    pub(crate) fn flush_before(&mut self, call: &str) -> Result<()> {
        if let Some(r) = self.replay.as_mut() {
            if !r.pending.is_empty() && (call.contains("mem_alloc") || call.contains("mem_free")) {
                r.stats.mem_splits += 1;
                debug_assert!(!r.strict, "pass replay: `{}` with {} launches pending splits the pass (first pending: {})", call.split('(').next().unwrap_or(call), r.pending.len(), r.pending[0].name);
            }
        }
        self.flush_deferred()
    }

    /// What the recorder did so far (`None`: off).
    pub fn replay_stats(&self) -> Option<ReplayStats> {
        self.replay.as_ref().map(|r| r.stats)
    }

    /// Record a launch instead of issuing it (`true`), when on.
    pub(crate) fn defer_launch(&mut self, name: &'static str, grid: (u32, u32), block: u32, smem: u32, args: &[Arg]) -> Result<bool> {
        if self.replay.as_ref().is_none_or(|r| r.paused) {
            return Ok(false);
        }
        self.func(name)?;
        let l = Launch::new(name, grid, block, smem, args);
        self.replay.as_mut().unwrap().pending.push(l);
        Ok(true)
    }

    /// Issue the deferred launches (a replayed graph, or directly).
    pub(crate) fn flush_deferred(&mut self) -> Result<()> {
        let Some(rep) = self.replay.as_mut() else { return Ok(()) };
        if rep.pending.is_empty() {
            return Ok(());
        }
        self.enter()?;
        let pending = std::mem::take(&mut self.replay.as_mut().unwrap().pending);
        // the launches go out with the recorder off (no recursion); each
        // was counted when it was recorded
        let mut rep = self.replay.take().unwrap();
        let counted = self.launches;
        let r = self.issue(&mut rep, pending);
        self.launches = counted;
        self.replay = Some(rep);
        r
    }

    fn issue(&mut self, rep: &mut Replay, pending: Vec<Launch>) -> Result<()> {
        rep.flushes += 1;
        if rep.log_every > 0 && rep.flushes % rep.log_every == 0 {
            eprintln!("pass replay: {} flushes, {} graphs cached, {:?}", rep.flushes, rep.cache.len(), rep.stats);
        }
        let key = signature(&pending);
        if pending.len() >= MIN_GRAPH {
            if let Some((mut g, used)) = rep.cache.remove(&key) {
                if same_shapes(&g.launches, &pending) {
                    let res = (|| -> Result<()> {
                        for (i, l) in pending.into_iter().enumerate() {
                            if g.launches[i].args != l.args {
                                self.graph_set_args(&mut g, i, l)?;
                                rep.stats.updated_nodes += 1;
                            }
                        }
                        self.graph_replay(&g)?;
                        Ok(())
                    })();
                    if let Err(e) = res {
                        let _ = self.graph_free(g);
                        return Err(e);
                    }
                    rep.stats.replays += 1;
                    rep.cache.insert(key, (g, rep.flushes));
                    return Ok(());
                }
                // Hash collision with a different launch sequence: put back the cached graph
                // and run this sequence directly without panicking or mis-replaying.
                rep.cache.insert(key, (g, used));
                rep.stats.direct += pending.len() as u64;
                for l in &pending {
                    let args: Vec<Arg> = l.args.iter().map(|v| Arg::Ptr(*v)).collect();
                    self.launch(l.name, l.grid, l.block, l.smem, &args)?;
                }
                return Ok(());
            }
            let n = rep.seen.entry(key).or_insert(0);
            *n += 1;
            if *n >= rep.seen_before {
                rep.seen.remove(&key);
                let g = self.graph_chain(pending)?;
                if let Err(e) = self.graph_replay(&g) {
                    let _ = self.graph_free(g);
                    return Err(e);
                }
                rep.stats.builds += 1;
                if rep.cache.len() >= CACHE_MAX {
                    let old = *rep.cache.iter().min_by_key(|(_, (_, used))| *used).map(|(k, _)| k).unwrap();
                    let (g_old, _) = rep.cache.remove(&old).unwrap();
                    if let Err(e) = self.graph_free(g_old) {
                        let _ = self.graph_free(g);
                        return Err(e);
                    }
                    rep.stats.evictions += 1;
                }
                rep.cache.insert(key, (g, rep.flushes));
                return Ok(());
            }
            if rep.seen.len() > SEEN_MAX {
                rep.seen.clear();
            }
        }
        rep.stats.direct += pending.len() as u64;
        for l in &pending {
            let args: Vec<Arg> = l.args.iter().map(|v| Arg::Ptr(*v)).collect();
            self.launch(l.name, l.grid, l.block, l.smem, &args)?;
        }
        Ok(())
    }
}
