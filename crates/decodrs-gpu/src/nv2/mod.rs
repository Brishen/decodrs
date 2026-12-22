//! Two-device NVIDIA backend: two [`NvBackend`]s (one per card) behind the
//! one [`Backend`](crate::Backend) trait. Tuned on a pair of RTX 3090s.
//!
//! # How the work is split
//!
//! * **Weights live on one card each.** The model announces which part
//!   (layer) it is loading with `place_hint`; the first
//!   [`Nv2Options::split`] of the parts go to device 0, the rest (with the
//!   head) to device 1. A linear runs where its matrix is.
//! * **Every other buffer exists on both cards, lazily**, and a
//!   [`valid::RangeMap`] per buffer records which card holds the current
//!   bytes of each range. An op without a matrix runs where its main input
//!   is current; an input that is current on the other card only is copied
//!   over first (`cuMemcpyPeer`, after both cards drained).
//! * So a pass crosses PCIe where the layer split is (the residual stream
//!   and a few gate rows, ~100 KiB for decode, ~5 MiB for a 256-token
//!   prefill chunk) and nowhere else, without the model code knowing.
//!
//! # What that buys
//!
//! * **Prefill** (compute bound): ops are queued, so while device 1 runs the
//!   upper layers of chunk `i` the host has already queued the lower layers
//!   of chunk `i + 1` on device 0. Two chunks are in flight: about twice
//!   the single-card rate once a prompt is several chunks long.
//! * **Decode** (memory bound, sequential): a pass is the same work as on
//!   one card, half on each, plus the hand-off. It is not faster; see the
//!   measurements in `docs/dual-3090.md` for why splitting a matrix's rows
//!   across the cards does not pay either.
//!
//! The arithmetic of every op is the single-card backend's, so results are
//! bit-identical to [`NvBackend`] whatever the split.

mod ops;
mod ops_fused;
mod ops_q;
mod ops_q4;
mod args_q4;
mod replica;
mod route;
mod rows;
pub(crate) mod valid;

use std::collections::HashMap;

use crate::nv::{DeviceInfo, NvBackend, NvOptions};
use crate::{Buf, Error, Result};
use valid::RangeMap;

/// Tunables of the two-device backend.
#[derive(Clone, Debug)]
pub struct Nv2Options {
    /// Device ordinals (`DECODRS_NV2_DEVICES=a,b`, default `0,1`).
    pub devices: [i32; 2],
    /// Fraction of the model's parts placed on the first device
    /// (`DECODRS_NV2_SPLIT`, default 0.5).
    pub split: f32,
    /// Options of each single-device backend (`device` is overridden).
    pub nv: NvOptions,
    /// Load every PTQ1_0 matrix on both devices (`DECODRS_NV2_REPLICATE=1`):
    /// twice the weight memory, and [`crate::Backend::on_replica`] can then
    /// run any op on either device.
    pub replicate: bool,
}

impl Default for Nv2Options {
    fn default() -> Self {
        let devices = std::env::var("DECODRS_NV2_DEVICES")
            .ok()
            .and_then(|s| {
                let v: Vec<i32> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                (v.len() == 2 && v[0] != v[1]).then(|| [v[0], v[1]])
            })
            .unwrap_or([0, 1]);
        let split = std::env::var("DECODRS_NV2_SPLIT").ok().and_then(|s| s.parse().ok()).unwrap_or(0.5);
        let replicate = std::env::var("DECODRS_NV2_REPLICATE").is_ok_and(|v| v == "1");
        Nv2Options { devices, split, replicate, nv: NvOptions::default() }
    }
}

/// Cross-device traffic since the backend was created (or the last
/// [`Nv2Backend::take_stats`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct Nv2Stats {
    /// device -> device copies and their bytes
    pub peer_copies: u64,
    pub peer_bytes: u64,
    /// host time spent issuing them, in nanoseconds
    pub peer_host_ns: u64,
}

/// A buffer as the model sees it.
pub(crate) struct Entry {
    pub size: usize,
    /// the buffer on each device (allocated on first use there)
    pub inner: [Option<Buf>; 2],
    pub valid: RangeMap,
    /// a weight matrix: on this device only, never mirrored
    pub home: Option<usize>,
    /// never written by an op (uploaded parameters): mirrored whole on demand
    pub param: bool,
}

/// A range holding an upload, or a value an op derived from one.
pub(crate) struct Upload {
    pub buf: u32,
    pub off: usize,
    pub len: usize,
    /// the device it is on
    pub dev: usize,
    /// `(buffer, offset)` of the upload it descends from
    pub key: (u32, usize),
    pub hops: u8,
}

/// The two-device implementation of [`crate::Backend`].
pub struct Nv2Backend {
    pub(crate) nv: [NvBackend; 2],
    pub(crate) bufs: Vec<Option<Entry>>,
    pub(crate) opts: Nv2Options,
    /// device of the op issued last (ties go here)
    pub(crate) cur: usize,
    /// device the model asked for (`on_replica`)
    pub(crate) hint: Option<usize>,
    /// device for the weights being loaded (`place_hint`)
    pub(crate) place: usize,
    /// `(buffer, offset)` of an upload -> device that read it first last time
    pub(crate) affinity: HashMap<(u32, usize), usize>,
    /// uploads (and values computed from them on the same device) that no
    /// op has needed on the other device yet
    pub(crate) unread: Vec<Upload>,
    /// the op being issued reads an upload: `(its key, hops so far)`
    pub(crate) taint: Option<((u32, usize), u8)>,
    pub(crate) last_was_wr: bool,
    pub(crate) stats: Nv2Stats,
    pub(crate) segs: Vec<(usize, usize, valid::Mask)>,
    /// print every cross-device copy and what it waited for (`DECODRS_NV2_TRACE=1`)
    pub(crate) trace: bool,
    /// queue cross-device copies behind events instead of draining both
    /// devices for each (`DECODRS_NV2_SYNC_COPY=1` turns it off)
    pub(crate) async_copy: bool,
    /// ranges a queued copy still reads on its source device:
    /// `(device, buffer, lo, hi, event that fires after the copy)` (the
    /// event handle as an integer, so the backend stays `Send`)
    pub(crate) busy: Vec<(usize, u32, usize, usize, usize)>,
    /// trace only: time and target of the previous output declaration
    pub(crate) last: (std::time::Instant, u32, usize, usize, usize),
    /// use explicit portable pinned-host full-duplex staging in `all_reduce_add`
    /// (`DECODRS_NV2_AR_HOST=0/1`, defaults to `!direct_peer`)
    pub(crate) ar_host_mode: bool,
    /// per-device receive scratch for `all_reduce_add`: `(buf, cap_bytes)`
    pub(crate) ar_dev: [Option<(Buf, usize)>; 2],
    /// per-device f16 send scratch for pipelined large-payload `all_reduce_add`
    pub(crate) ar_send: [Option<(Buf, usize)>; 2],
    /// use 4-chunk pipelined f16 host-staged exchange for large payloads (`> 512 KiB`)
    /// (`DECODRS_NV2_AR_F16=0/1`, default `1`)
    pub(crate) ar_f16_mode: bool,
    /// portable pinned host staging buffers for `all_reduce_add` (raw ptrs as `usize` to stay `Send`)
    pub(crate) ar_host: [usize; 2],
    pub(crate) ar_host_cap: usize,
    /// event handles (`CUevent` as `usize`, `0` = none) firing when the peer's
    /// HtoD finishes reading `ar_host[d]`
    pub(crate) ar_host_free: [usize; 2],
    /// use zero-copy mapped pinned-host single-kernel all-reduce for small payloads
    /// (`DECODRS_NV2_AR_MAPPED=0/1`, default `1`)
    pub(crate) ar_mapped_mode: bool,
    /// portable device-mapped pinned host buffer for `all_reduce_add_mapped`
    pub(crate) ar_mapped_host: usize,
    pub(crate) ar_mapped_dev: [u64; 2],
    pub(crate) ar_mapped_seq: u32,
    /// true while paired `all_reduce_add_mapped` launches are sitting in deferred
    /// pass-replay queues and MUST be flushed on both GPUs together before any sync/copy
    pub(crate) pending_mapped_ar: bool,
}

impl Nv2Backend {
    /// Open two devices with default options.
    pub fn new() -> Result<Nv2Backend> {
        Self::with_options(Nv2Options::default())
    }

    /// `Some(backend)`, or `None` (reason on stderr) when two usable NVIDIA
    /// devices are not present. Tests use this to skip.
    pub fn try_new() -> Option<Nv2Backend> {
        Self::try_with_options(Nv2Options::default())
    }

    /// [`Self::with_options`], or `None` (reason on stderr) for a test to
    /// skip; under `DECODRS_REQUIRE_GPU=2` a failure panics instead
    /// ([`crate::require`]).
    pub fn try_with_options(opts: Nv2Options) -> Option<Nv2Backend> {
        match Self::with_options(opts) {
            Ok(b) => Some(b),
            Err(e) => {
                crate::require::unavailable("two-device NVIDIA backend", 2, &e);
                None
            }
        }
    }

    pub fn with_options(opts: Nv2Options) -> Result<Nv2Backend> {
        let open = |device: i32| NvBackend::with_options(NvOptions { device, ..opts.nv.clone() });
        let mut a = open(opts.devices[0])?;
        let mut b = open(opts.devices[1])?;
        let direct_peer = if !std::env::var("DECODRS_NV2_NO_P2P").is_ok_and(|v| v == "1") {
            let direct = a.enable_peer(b.raw_ctx())? & b.enable_peer(a.raw_ctx())?;
            if std::env::var("DECODRS_NV2_TRACE").is_ok_and(|v| v == "1") {
                eprintln!("nv2: direct device-to-device copies: {direct}");
            }
            direct
        } else {
            false
        };
        let ar_host_mode = match std::env::var("DECODRS_NV2_AR_HOST").as_deref() {
            Ok("1") => true,
            Ok("0") => false,
            _ => !direct_peer,
        };
        let ar_mapped_mode = !std::env::var("DECODRS_NV2_AR_MAPPED").is_ok_and(|v| v == "0");
        let ar_f16_mode = !std::env::var("DECODRS_NV2_AR_F16").is_ok_and(|v| v == "0");
        if !(0.0..=1.0).contains(&opts.split) {
            return Err(Error::Shape(format!("nv2: split {} is not a fraction", opts.split)));
        }
        Ok(Nv2Backend {
            nv: [a, b],
            bufs: Vec::new(),
            opts,
            cur: 0,
            hint: None,
            place: 0,
            affinity: HashMap::new(),
            unread: Vec::new(),
            taint: None,
            last_was_wr: false,
            stats: Nv2Stats::default(),
            segs: Vec::new(),
            trace: std::env::var("DECODRS_NV2_TRACE").is_ok_and(|v| v == "1"),
            async_copy: !std::env::var("DECODRS_NV2_SYNC_COPY").is_ok_and(|v| v == "1"),
            busy: Vec::new(),
            last: (std::time::Instant::now(), 0, 0, 0, 0),
            ar_host_mode,
            ar_dev: [None, None],
            ar_send: [None, None],
            ar_f16_mode,
            ar_host: [0, 0],
            ar_host_cap: 0,
            ar_host_free: [0, 0],
            ar_mapped_mode,
            ar_mapped_host: 0,
            ar_mapped_dev: [0, 0],
            ar_mapped_seq: 0,
            pending_mapped_ar: false,
        })
    }

    /// Static facts about device `d` (0 or 1).
    pub fn info(&self, d: usize) -> &DeviceInfo {
        self.nv[d].info()
    }
    pub fn options(&self) -> &Nv2Options {
        &self.opts
    }
    /// The single-device backend of device `d` (statistics, tuning knobs).
    pub fn device(&self, d: usize) -> &NvBackend {
        &self.nv[d]
    }
    pub fn device_mut(&mut self, d: usize) -> &mut NvBackend {
        &mut self.nv[d]
    }
    /// The recorded pass on both cards (`NvBackend::set_pass_replay`):
    /// each card defers its own launches; a cross-card copy drains both
    /// cards first, which flushes both recorders in stream order.
    pub fn set_pass_replay(&mut self, on: bool) -> crate::Result<()> {
        if self.pending_mapped_ar {
            self.flush_both()?;
        }
        for nv in self.nv.iter_mut() {
            nv.set_pass_replay(on)?;
        }
        Ok(())
    }

    /// `NvBackend::set_pass_replay_strict` on both cards.
    pub fn set_pass_replay_strict(&mut self, on: bool) {
        for nv in self.nv.iter_mut() {
            nv.set_pass_replay_strict(on);
        }
    }

    /// The two recorders' statistics (`None`: off).
    pub fn replay_stats(&self) -> [Option<crate::nv::replay::ReplayStats>; 2] {
        [self.nv[0].replay_stats(), self.nv[1].replay_stats()]
    }

    /// Cross-device traffic since the last call.
    pub fn take_stats(&mut self) -> Nv2Stats {
        std::mem::take(&mut self.stats)
    }
    /// Kernel launches issued so far on both devices.
    pub fn launch_count(&self) -> u64 {
        self.nv[0].launch_count() + self.nv[1].launch_count()
    }
    /// Bytes requested from each driver and not freed.
    pub fn allocated_bytes(&self) -> [usize; 2] {
        [self.nv[0].allocated_bytes(), self.nv[1].allocated_bytes()]
    }
    /// The device a weight matrix was loaded on (its home), or `None` for a
    /// buffer that is not a weight matrix of this backend. Small matrices
    /// share a slab, so [`Self::allocated_bytes`] does not show placement.
    pub fn weight_device(&self, b: Buf) -> Option<usize> {
        self.entry(b).ok().and_then(|e| e.home)
    }

    pub(crate) fn entry(&self, b: Buf) -> Result<&Entry> {
        self.bufs.get(b.0 as usize).and_then(|o| o.as_ref()).ok_or_else(|| Error::Shape(format!("unknown buffer {:?}", b)))
    }
    pub(crate) fn entry_mut(&mut self, b: Buf) -> Result<&mut Entry> {
        self.bufs.get_mut(b.0 as usize).and_then(|o| o.as_mut()).ok_or_else(|| Error::Shape(format!("unknown buffer {:?}", b)))
    }

    pub(crate) fn register(&mut self, e: Entry) -> Buf {
        match self.bufs.iter().position(|b| b.is_none()) {
            Some(i) => {
                self.bufs[i] = Some(e);
                Buf(i as u32)
            }
            None => {
                self.bufs.push(Some(e));
                Buf(self.bufs.len() as u32 - 1)
            }
        }
    }
    pub(crate) fn free_ar_host(&mut self) {
        for p in &mut self.ar_host {
            if *p != 0 {
                self.nv[0].free_host(*p as *mut std::ffi::c_void);
                *p = 0;
            }
        }
        self.ar_host_cap = 0;
        if self.ar_mapped_host != 0 {
            self.nv[0].free_host(self.ar_mapped_host as *mut std::ffi::c_void);
            self.ar_mapped_host = 0;
            self.ar_mapped_dev = [0, 0];
            self.ar_mapped_seq = 0;
        }
    }
}

impl Drop for Nv2Backend {
    fn drop(&mut self) {
        // Drain both devices before `nv[0]` and `nv[1]` drop sequentially so
        // async cross-device peer copies cannot read freed memory/contexts.
        let _ = self.drain();
        self.free_ar_host();
    }
}
