//! NVIDIA backend: driver-level `libcuda.so.1` only, kernels hand-written in
//! PTX (`kernels/*.ptx`), assembled by `build.rs` with `ptxas -arch=sm_86`.
//!
//! Nothing from the CUDA toolkit is linked or loaded at run time: no
//! libcudart, no cuBLAS/cuDNN, no wrapper crates. See [`ffi`] for the exact
//! symbols.
//!
//! Tuned for a single RTX 3080 (GA102, 68 SMs, sm_86, 10 GB).
//!
//! # Kernels (`kernels/*.ptx`, one module each)
//!
//! | op | kernel(s) | notes |
//! |----|-----------|-------|
//! | `linear_ptq1_0[_split]`, `n_tok < mma_min_tokens` | `ptq_matvec` + `ptq_reduce` | exact f32; per k-block 26 x 256-entry tables of 5-activation sums in shared memory, 26 lookups per 128 weights |
//! | `linear_ptq1_0[_split]`, batches | `act_s4_p4` + `ptq_s4_p4` | integer tensor cores (`mma.sync m16n8k64`, 4-bit): ternary weights x 4 nibble planes of 16-bit fixed-point activations, exact integer products; see `kernels/ptq_s4.ptx` |
//! | `linear_ptq1_0_add` | as `linear_ptq1_0`; the residual is added in `ptq_reduce` / at the store of `ptq_s4` | no extra launch in either regime |
//! | `linear_dense` | `linear_dense`, `linear_dense_b`, `linear_dense_t` | F32/F16/BF16; one CTA per output, per (output row, 8 tokens) for small batches, or 16 rows x 8 tokens with the activations staged in shared memory from `glue_batch_min_tokens` tokens |
//! | `embed_ptq1_0` | `embed_ptq1_0` | row-major table |
//! | `hadamard` | `hadamard` | shared-memory FWHT, one CTA per block |
//! | `norm` | `group_norm` | RMS / L2, strided input |
//! | `norm_hadamard` | `norm_hadamard` | layer norm + fold in one launch (rows up to 8192 wide; wider rows take two) |
//! | `gated_fold` | `gated_fold` | per-head RMS norm, SiLU gate, head regroup and fold in one launch |
//! | `add`, `silu_mul`, `sigmoid_mul`, `rope`, `store_f16`, `regroup_heads` | same names (`elem.ptx`) | one thread per element |
//! | `attention`, `n_tok >= attn_mma_min_tokens`, head dim 256 | `attn_mma` | tensor cores, flash-attention style: 96 query rows of a KV head per CTA, K/V blocks streamed through a shared-memory ring by copier warps, online softmax in registers; f16 queries and weights |
//! | `attention`, otherwise | `attention_g` (or `attention`) + `attn_merge` | online softmax in chunks of 8 keys, key range split across CTAs; `attention_g` serves the (up to 6) query heads of one KV head from one CTA so K/V rows are read once per KV head |
//! | `conv_silu` | `conv_silu`; `conv_silu_b` + `conv_carry` | one thread per channel; batches: one thread per (channel, 16 tokens) |
//! | `norm_hadamard`, `gated_fold`, batches with block 1024 | `norm_hadamard_b`, `gated_fold_b` | the transform in registers, one warp per block (5 + 5 butterfly stages around a transpose through shared memory), no barrier per stage |
//! | `gdn_delta` | `gdn_delta` | head state resident in shared memory for the whole call |
//! | `gdn_delta`, `n_tok >= gdn_rows_min_tokens`, head dim 128 | `gdn_prep` + `gdn_rows` | one warp per state row, the row in registers; q/k normalised and gates computed once per token |
//! | fixed-point linear, 1..16 rows (multi-sequence serving) | `act_s4_p4` + `ptq_fx_f1` / `ptq_fx_f2` | `ptq_s4_p4`'s arithmetic bit for bit per row, self-contained warps; see `kernels/ptq_fx.ptx`, [`fx`] |
//! | `conv_silu_rows`, `gdn_delta_rows`, `store_f16_rows` (multi-sequence serving) | same names (`rows_rec.ptx`) | one token of each of R sequences in one launch, a state (or cache row) per row |
//! | `sigmoid_fold`, `linear_gated_fold`, `gdn_in` (decode, not on 68-SM cards) | `sigmoid_fold`, `reduce_gated_fold`, `gdn_in` | decode glue fused across launch boundaries (`fuse.rs`): the consumer of a mat-vec sums its partial sums itself, or CTAs of one launch take the roles of several kernels; bit-identical to the launches replaced |
//!
//! # What instructions cost on this card
//!
//! Measured with `examples/prefill_tune.rs` (`ins-cost`, `mma-ceiling`,
//! `mma-overhead`, `mma-latency`), in SM-cycles of throughput per warp
//! instruction with the SM full of warps. The batch kernels are designed
//! from this table; re-measure before porting to another architecture.
//!
//! | instruction | cost | notes |
//! |---|---|---|
//! | `mma.sync` (any shape: f16 m16n8k16, s8 m16n8k32, s4 m16n8k64) | 4 | 29 G/s on the card; a dependent mma can issue 24 cycles after the one it reads (16 is a quadrant's issue interval), so two interleaved accumulators run at full rate |
//! | shared store | 2 | 32 lanes x 4 bytes; the dominant cost of staging data in shared memory |
//! | `shfl.sync` | 2 | 30 cycles of latency; a 32-lane reduction is 5 of them |
//! | shared load, 128 bit | 1 | 0.5 when lanes share addresses |
//! | shared load, 64 bit | 0.5 | |
//! | shared load, 32 bit | 0.27 | one address for all lanes costs the same |
//! | FMA / FP add, mul | 0.28 | |
//! | integer (mul, shift, logic) | 0.04 | |
//! | global load | ~7 | and ~1000 cycles of latency unless it hits L1: issue them together, never one per loop iteration |
//!
//! Three things that are easy to get wrong:
//!
//! * **Bank conflicts.** A shared-memory pass serves one lane per bank
//!   (word address mod 32). Lanes 16 words apart, or a table indexed by data,
//!   turn a 0.5-cycle load into 4..16 cycles. Lay shared data out in the
//!   order the lanes read it (fragment order for mma operands).
//! * **`ptxas` sinks loads to their first use**, so `load; mma; load; mma`
//!   is what runs even when the source issues the loads ahead; with few
//!   warps per SM that exposes the load latency on every mma.
//! * **CTA-wide barriers are slow** (hundreds of cycles each, and the warps
//!   of a CTA then run in lockstep). The batch kernels stream their operands
//!   through a ring in shared memory filled by dedicated copier warps:
//!   readers check a counter and `bar.arrive`, only the copiers `bar.sync`.
//!
//! # Things a caller should know
//!
//! * **Announce the weights.** The driver rounds every allocation up to a
//!   2 MiB page; a model is ~290 matrices, i.e. ~270 MiB lost. Call
//!   `reserve_weights(total bytes)` before the `load_ptq1_0` calls and they
//!   are carved from one allocation instead.
//! * **Weight layout.** `load_ptq1_0` stores the on-disk 28-byte blocks
//!   unmodified and at the on-disk size, but by default *reorders whole
//!   blocks* to [`PtqLayout::BlockMajor`], which the mat-vec streams ~1.5x
//!   faster. `DECODRS_PTQ_LAYOUT=row` / [`NvOptions::ptq_layout`] keeps the
//!   exact GGUF byte stream; both layouts run through the same kernels and
//!   tests. Embedding tables (`embed_ptq1_0`) are always row-major.
//! * **Two accuracy regimes.** Below [`NvOptions::mma_min_tokens`] tokens a
//!   linear is the exact f32 product (up to summation order); at and above
//!   it activations are clamped to +-65504 and rounded to 16-bit fixed point
//!   per (token, 128-column block), step `max|x| / 32767`: ~2.5e-5 relative
//!   noise per output for Gaussian-like blocks (the f16 kernel this
//!   replaced: 1.4e-4). [`NvOptions::act_planes`] `= 3` trades that for
//!   12 bits (~4e-4) and 4/3 of the tensor-core throughput.
//! * **Stack projections that share an input** (`ffn_up ++ ffn_gate`, ...)
//!   and use `linear_ptq1_0_split`: one launch instead of two or three.
//! * **Prefer the fused ops in decode.** A one-token pass is launch-bound
//!   outside the mat-vecs: a kernel costs 1.7 us merely to exist and the
//!   small ones 2-5 us. `norm_hadamard`, `gated_fold` and
//!   `linear_ptq1_0_add` bring a gated-delta-net layer from 24 launches to
//!   15 (227 -> 207 us).
//! * **A third regime, opt-in.** With [`NvOptions::fixed_point`]
//!   (`Backend::set_fixed_point`, `DECODRS_FIXED_POINT=1`) the ternary
//!   linears use the fixed-point arithmetic at every row count, one row
//!   included. A row's result then does not depend on the rows it shares a
//!   pass with (as in the exact regime), which is what lets one pass serve
//!   decode rows of many sequences at ~0.6 ms of linears per extra row
//!   instead of ~4.9 (docs/agentic-serving.md, section 4).
//! * Ops are queued on the default stream and return immediately;
//!   `download` / `sync` wait. Internal scratch buffers (mat-vec partial
//!   sums, f16 activations, attention partials) grow on demand and are
//!   reused, so calls on one backend must not be issued from two threads at
//!   once (`&mut self` enforces this).
//! * `KV cache`: plain f16 buffers owned by the caller, `[pos][n_head_kv][hd]`,
//!   appended with `store_f16`; snapshots of any state are `copy`.

pub mod cubin;
pub mod ffi;
mod attn;
pub mod batch;
pub mod fuse;
pub mod linear;
mod ops;
mod spec;
// multi-sequence serving
pub mod rows;
mod rows_glue;
pub mod fx;
mod rows_rec;
mod paged;
pub mod qmat;
mod qmma;
mod qmany;
mod qsitu;
mod qglu;
mod qride;
mod resident;
mod qmv;
mod qnames;
pub mod graph;
pub mod replay;
mod stage;
mod tuned;
mod ink_stub;
pub(crate) mod q4_stub;
mod q4_glue;
mod q4_glue_dense;
mod q4_glue_dump;
mod q4_glue_tc;
mod q4_glue_ple;
mod q4_glue_router;
mod q4_hc;
mod q4_hc_epi;
mod q4_gdn;
mod ink_glue;
mod ink_glue_conv;
mod ink_glue_mix;
pub mod ink_attn;
mod ink_prep;
mod q3;
mod q3_attn_pf;
pub mod q3_attn_dm;
mod q3_carry;
mod q3_linear;
mod q4_attn;
mod q4_attn_prep;
mod q4_select;
pub mod q4_attention;
mod dflash;

use std::collections::HashMap;
use std::ffi::{c_void, CString};

use crate::{Buf, Error, Result, View};
use ffi::*;

include!(concat!(env!("OUT_DIR"), "/kernels_gen.rs"));

/// Order of the 28-byte PTQ1_0 blocks of a weight matrix on the device.
///
/// Both layouts hold the on-disk blocks byte for byte and have exactly the
/// on-disk size; only the order of whole blocks differs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PtqLayout {
    /// `[row][kblock]`, exactly the GGUF byte stream.
    RowMajor,
    /// `[kblock][row]`: all rows of one 128-column block are contiguous.
    /// This is what the table-lookup mat-vec kernel streams best (a CTA owns
    /// one k-block and reads `rows * 28` contiguous bytes).
    BlockMajor,
}

/// Tunables of the NVIDIA backend.
#[derive(Clone, Debug)]
pub struct NvOptions {
    /// Device ordinal (`DECODRS_GPU_DEVICE`, default 0).
    pub device: i32,
    /// Device layout for matrices loaded with `load_ptq1_0`.
    pub ptq_layout: PtqLayout,
    /// `n_tok` at and above which `linear_ptq1_0` switches from the exact
    /// table-lookup mat-vec to the tensor-core (f16 activation) kernel.
    pub mma_min_tokens: usize,
    /// Spin instead of yielding while waiting in `sync`/`download`.
    pub spin: bool,
    /// Use the one-launch `attn_prep` kernel (`DECODRS_FUSED_PREP=0` keeps
    /// the six launches; for measurements).
    pub fused_attn_prep: bool,
    /// Which of the other fused decode kernels are used (`fuse::Fused`).
    pub fused: fuse::Fused,
    /// Activation precision of the batched linear: 4 (16-bit fixed point per
    /// token and 128-column block, the default) or 3 (12-bit, 4/3 faster)
    /// nibble planes on the integer tensor cores; 0 selects the older f16
    /// kernel `ptq_mma`. `DECODRS_ACT_PLANES`.
    pub act_planes: u32,
    /// `n_tok` at and above which `attention` with head dim 256 runs on the
    /// tensor cores (`attn_mma`: queries and softmax weights rounded to
    /// f16). `DECODRS_ATTN_MMA_MIN_TOKENS`.
    pub attn_mma_min_tokens: usize,
    /// `n_tok` at and above which `gdn_delta` with head dim 128 runs as one
    /// warp per state row (`gdn_prep` + `gdn_rows`). `DECODRS_GDN_ROWS_MIN_TOKENS`.
    pub gdn_rows_min_tokens: usize,
    /// `n_tok` at and above which the glue ops (`conv_silu`, `linear_dense`,
    /// the Hadamard folds) use their batch kernels (`kernels/glue_b.ptx`).
    /// `DECODRS_GLUE_BATCH_MIN_TOKENS`.
    pub glue_batch_min_tokens: usize,
    /// Below `mma_min_tokens`, take activation columns two at a time with
    /// the two-column mat-vec (same results bit for bit, weights read once).
    /// `DECODRS_MATVEC2=0` turns it off (one launch per column).
    pub matvec2: bool,
    // ---- multi-sequence serving -------------------------------------------
    /// `n_tok` at and above which the exact regime (`n_tok <
    /// mma_min_tokens`) evaluates all its rows in one pass over the weights
    /// with the multi-row kernel (`ptq_rows*`, bit-identical per row to the
    /// one- and two-column kernels). `DECODRS_ROWS_MIN_TOKENS`.
    pub rows_min_tokens: usize,
    /// The **fixed-point regime**: the ternary linears round their input
    /// activations to 16-bit fixed point (`act_planes` nibble planes on the
    /// integer tensor cores) at EVERY row count, one row included, instead of
    /// only from `mma_min_tokens` rows. A row's result then never depends on
    /// how many rows share the pass, as in the exact regime, but with the
    /// prefill arithmetic. Off by default. `DECODRS_FIXED_POINT=1`,
    /// [`crate::Backend::set_fixed_point`].
    pub fixed_point: bool,
    /// Row count up to which the fixed-point linear runs the small-row
    /// kernel (`ptq_fx*`, bit-identical per row to `ptq_s4_p4`, see
    /// `nv::fx`); 0 = never, at most 16 (the default). It serves the
    /// fixed-point regime's decode rows and, in either regime, prefill
    /// chunks of 4..16 tokens. `DECODRS_FX_MAX_ROWS`.
    pub fx_max_rows: usize,
}

impl Default for NvOptions {
    fn default() -> Self {
        let device = std::env::var("DECODRS_GPU_DEVICE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let ptq_layout = match std::env::var("DECODRS_PTQ_LAYOUT").as_deref() {
            Ok("row") => PtqLayout::RowMajor,
            _ => PtqLayout::BlockMajor,
        };
        let mma_min_tokens = std::env::var("DECODRS_MMA_MIN_TOKENS").ok().and_then(|s| s.parse().ok()).unwrap_or(4);
        let act_planes = std::env::var("DECODRS_ACT_PLANES").ok().and_then(|s| s.parse().ok()).unwrap_or(4);
        let attn_mma_min_tokens = std::env::var("DECODRS_ATTN_MMA_MIN_TOKENS").ok().and_then(|s| s.parse().ok()).unwrap_or(16);
        let gdn_rows_min_tokens = std::env::var("DECODRS_GDN_ROWS_MIN_TOKENS").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
        let glue_batch_min_tokens = std::env::var("DECODRS_GLUE_BATCH_MIN_TOKENS").ok().and_then(|s| s.parse().ok()).unwrap_or(16);
        let matvec2 = std::env::var("DECODRS_MATVEC2").map(|v| v != "0").unwrap_or(true);
        // multi-sequence serving
        let rows_min_tokens = std::env::var("DECODRS_ROWS_MIN_TOKENS").ok().and_then(|s| s.parse().ok()).unwrap_or(3);
        let fixed_point = std::env::var("DECODRS_FIXED_POINT").is_ok_and(|v| v != "0");
        let fx_max_rows = std::env::var("DECODRS_FX_MAX_ROWS").ok().and_then(|s| s.parse().ok()).unwrap_or(16);
        NvOptions { device, ptq_layout, mma_min_tokens, spin: true, fused_attn_prep: !std::env::var("DECODRS_FUSED_PREP").is_ok_and(|v| v == "0"), fused: fuse::Fused::default(), act_planes, attn_mma_min_tokens, gdn_rows_min_tokens, glue_batch_min_tokens, matvec2, rows_min_tokens, fixed_point, fx_max_rows }
    }
}

/// Static facts about the device in use.
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub name: String,
    pub total_mem: usize,
    pub sm_count: u32,
    pub cc_major: u32,
    pub cc_minor: u32,
    pub max_smem_optin: u32,
    pub driver_version: i32,
    /// true when the embedded kernels are ptxas-built SASS, false when the
    /// driver JIT-compiled embedded PTX text.
    pub precompiled: bool,
}

/// One kernel argument (`cuLaunchKernel` takes an array of pointers to these).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Arg {
    Ptr(u64),
    U32(u32),
    F32(f32),
}

pub(crate) struct DevBuf {
    pub ptr: CUdeviceptr,
    pub size: usize,
    /// carved out of `pools[i]` instead of being its own driver allocation
    pub pool: Option<usize>,
}

/// One driver allocation that weight matrices are carved from (see
/// `Backend::reserve_weights`): the driver rounds every allocation up to
/// its 2 MiB page, which costs ~1 MiB per matrix when each has its own.
pub(crate) struct Pool {
    ptr: CUdeviceptr,
    size: usize,
    used: usize,
    /// buffers still alive in this pool; the memory is freed with the last
    live: usize,
}

/// The NVIDIA implementation of [`crate::Backend`].
pub struct NvBackend {
    pub(crate) cu: Cuda,
    ctx: CUcontext,
    modules: Vec<CUmodule>,
    funcs: HashMap<&'static str, CUfunction>,
    pub(crate) bufs: Vec<Option<DevBuf>>,
    pub(crate) pools: Vec<Pool>,
    pub(crate) ptq_layouts: HashMap<u32, PtqLayout>,
    pub(crate) scratch: HashMap<&'static str, Buf>,
    pub(crate) opts: NvOptions,
    pub(crate) info: DeviceInfo,
    owner: std::thread::ThreadId,
    /// pinned staging area for small host->device uploads (ids, tables)
    pub(crate) launches: u64,
    /// the recorded pass, when on (nv/replay.rs)
    pub(crate) replay: Option<replay::Replay>,
    pub(crate) mv_tune: linear::MatvecTune,
    pub(crate) gdn_smem_set: bool,
    pub(crate) attn_ungrouped: bool,
    pub(crate) s4_tune_warps: usize,
    pub(crate) attn_tune_warps: usize,
    pub(crate) attn_mma_smem_set: bool,
    pub(crate) s4_smem_set: [bool; 2],
    pub(crate) mv2_tune: linear::MatvecTune,
    pub(crate) mv2_smem_set: bool,
    pub(crate) gdn_spec_smem_set: bool,
    pub(crate) q6_kc: u32,
    pub(crate) q_kernels: qmat::QKernels,
    pub(crate) q_mv_smem_set: bool,
    pub(crate) verify_uploads: bool,
    pub(crate) upload_label: String,
    /// weights noted for `verify_resident` (`DECODRS_VERIFY_RESIDENT=1`)
    pub(crate) resident: Vec<crate::resident::Resident>,
    pub(crate) q_mv_many_smem_set: bool,
    /// `moe_sort` may use more than 48 KiB of dynamic shared memory (512
    /// experts)
    pub(crate) q_sort_smem_set: bool,
    pub(crate) attn_pair_off: bool,
    /// current threshold distance below the maximum of `top_candidates`
    pub(crate) top_delta: f32,
    // ---- multi-sequence serving
    pub(crate) rows_tune: linear::MatvecTune,
    pub(crate) rows_smem_set: u32,
    /// set while `linear_ptq1_0_rows` runs: every row takes the exact path
    pub(crate) rows_exact: bool,
    /// bench only (`set_fx_tune`): probes of the fixed-point linear
    pub(crate) fx_tune: batch::FxTune,
    pub(crate) fx_smem_set: u32,
    /// state offsets of the rows of the last batched recurrent op (`rows_rec`:
    /// 0 = conv state, 1 = KV store_f16, 2 = GDN state)
    pub(crate) rows_rel_host: [Vec<u64>; 3],
    pub(crate) gdn_rows_rec_smem_set: bool,
    pub(crate) attn_mma_pg_smem_set: bool,
    /// Prompt rows of `q3_attention` on the tensor cores (`q3_attn_pf`):
    /// `None` = the default (`DECODRS_Q3_ATTN_PF`, on unless `0`).
    pub(crate) q3_attn_pf: Option<bool>,
    /// Decode rows of `q3_attention` on the tensor cores (`q3_attn_dm`):
    /// `None` = the default (on unless `DECODRS_Q3_ATTN_DEC=old`: the f32 kernel).
    pub(crate) q3_attn_dm: Option<bool>,
    /// Few decode rows on `q3_attn_dmf` (`None` = launches of at most one CTA per SM unless `DECODRS_Q3_ATTN_FEW=0`).
    pub(crate) q3_attn_few: Option<bool>,
    /// Key chunk of the tensor-core decode kernel (`None` = `DECODRS_Q3_DM_CHUNK`, else 512).
    pub(crate) q3_dm_chunk: Option<q3_attn_dm::DmChunk>,
    pub(crate) q3_dm_span1: Option<usize>,
    /// A product handed to the next `q3_linear` already rounded (nv/q3_linear.rs).
    pub(crate) q3_carry: Option<q3_carry::Q3Carry>,
    pub(crate) q3_dmf_smem_set: u8,
    pub(crate) q3_dmf_calls: u64,
    pub(crate) q4g_p1_smem_set: bool,
    pub(crate) attn_mma_ck_smem_set: bool,
    /// Per-context dynamic shared memory limit configured via `cuFuncSetAttribute`
    /// (keyed by kernel name, never process-global raw `CUfunction` pointers).
    pub(crate) smem_configured: HashMap<&'static str, u32>,
    /// Whether `ink_attn_r1` preferred shared-memory carveout was set in this context.
    pub(crate) ink_r1_carveout_set: bool,
    /// pinned staging ring of `upload_staged` (multi-device backend only)
    pub(crate) stage: stage::Stage,
    /// superseded scratch buffers kept alive until `sync()` / `Drop` so growing
    /// internal scratch never forces a mid-pass graph flush
    pub(crate) retired_scratch: Vec<DevBuf>,
}

// The context is made current on whichever thread calls in (see `enter`).
unsafe impl Send for NvBackend {}

macro_rules! cu {
    ($self:expr, $call:expr) => {{
        // the recorded pass: deferred launches go out before any other
        // stream-ordered call (nv/replay.rs)
        if $crate::nv::replay::orders_stream(stringify!($call)) {
            $self.flush_before(stringify!($call))?;
        }
        let r = unsafe { $call };
        if r != $crate::nv::ffi::CUDA_SUCCESS {
            return Err($crate::Error::Device(format!("{}: {}", stringify!($call).split('(').next().unwrap_or(""), $self.cu.describe(r))));
        }
    }};
}
pub(crate) use cu;

impl NvBackend {
    /// Open the default device with default options.
    pub fn new() -> Result<NvBackend> {
        Self::with_options(NvOptions::default())
    }

    /// `Ok(backend)` or `None` when no usable NVIDIA device/driver exists
    /// (prints the reason to stderr). Tests use this to skip gracefully.
    pub fn try_new() -> Option<NvBackend> {
        Self::try_with_options(NvOptions::default())
    }

    /// [`Self::with_options`], or `None` (reason on stderr) for a test to
    /// skip; under `DECODRS_REQUIRE_GPU=1` a failure panics instead
    /// ([`crate::require`]).
    pub fn try_with_options(opts: NvOptions) -> Option<NvBackend> {
        match Self::with_options(opts) {
            Ok(b) => Some(b),
            Err(e) => {
                crate::require::unavailable("NVIDIA backend", 1, &e);
                None
            }
        }
    }

    pub fn with_options(opts: NvOptions) -> Result<NvBackend> {
        let cuda = Cuda::load().map_err(Error::Unavailable)?;
        let una = |cuda: &Cuda, what: &str, r: CUresult| Error::Unavailable(format!("{}: {}", what, cuda.describe(r)));
        unsafe {
            let r = (cuda.init)(0);
            if r != CUDA_SUCCESS {
                return Err(una(&cuda, "cuInit", r));
            }
            let mut n = 0;
            let r = (cuda.device_get_count)(&mut n);
            if r != CUDA_SUCCESS || n <= opts.device {
                return Err(Error::Unavailable(format!("no CUDA device {} ({} present)", opts.device, n)));
            }
            let mut dev = 0;
            let r = (cuda.device_get)(&mut dev, opts.device);
            if r != CUDA_SUCCESS {
                return Err(una(&cuda, "cuDeviceGet", r));
            }
            let mut name = [0i8; 128];
            (cuda.device_get_name)(name.as_mut_ptr() as *mut _, 127, dev);
            let name = std::ffi::CStr::from_ptr(name.as_ptr() as *const _).to_string_lossy().into_owned();
            let mut total = 0usize;
            (cuda.device_total_mem)(&mut total, dev);
            let attr = |a| {
                let mut v = 0;
                (cuda.device_get_attribute)(&mut v, a, dev);
                v as u32
            };
            let mut drv = 0;
            (cuda.driver_get_version)(&mut drv);
            let mut info = DeviceInfo {
                name,
                total_mem: total,
                sm_count: attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT),
                cc_major: attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR),
                cc_minor: attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR),
                max_smem_optin: attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN),
                driver_version: drv,
                precompiled: true,
            };
            if (info.cc_major, info.cc_minor) < (8, 0) {
                return Err(Error::Unavailable(format!(
                    "{} is sm_{}{}; the kernels need sm_80+ (built for sm_86)",
                    info.name, info.cc_major, info.cc_minor
                )));
            }
            let mut ctx = std::ptr::null_mut();
            let flags = if opts.spin { CU_CTX_SCHED_SPIN } else { CU_CTX_SCHED_YIELD };
            let r = (cuda.ctx_create)(&mut ctx, flags, dev);
            if r != CUDA_SUCCESS {
                return Err(una(&cuda, "cuCtxCreate_v2", r));
            }
            let mut modules = Vec::new();
            for m in MODULES {
                let mut h = std::ptr::null_mut();
                if m.is_ptx {
                    info.precompiled = false;
                }
                let r = (cuda.module_load_data)(&mut h, m.image.as_ptr() as *const c_void);
                if r != CUDA_SUCCESS {
                    let e = una(&cuda, &format!("cuModuleLoadData({})", m.name), r);
                    (cuda.ctx_destroy)(ctx);
                    return Err(e);
                }
                modules.push(h);
            }
            Ok(NvBackend {
                cu: cuda,
                ctx,
                modules,
                funcs: HashMap::new(),
                bufs: Vec::new(),
                pools: Vec::new(),
                ptq_layouts: HashMap::new(),
                scratch: HashMap::new(),
                opts,
                info,
                owner: std::thread::current().id(),
                launches: 0,
                replay: std::env::var("DECODRS_PASS_REPLAY").is_ok_and(|v| v == "1").then(replay::Replay::new),
                mv_tune: Default::default(),
                gdn_smem_set: false,
                attn_ungrouped: false,
                s4_tune_warps: 0,
                attn_tune_warps: 0,
                attn_mma_smem_set: false,
                s4_smem_set: [false; 2],
                mv2_tune: Default::default(),
                mv2_smem_set: false,
                gdn_spec_smem_set: false,
                q6_kc: 0,
                q_kernels: Default::default(),
                q_mv_smem_set: false,
                verify_uploads: false,
                upload_label: String::new(),
                resident: Vec::new(),
                q_mv_many_smem_set: false,
                q_sort_smem_set: false,
                attn_pair_off: std::env::var("DECODRS_ATTN_PAIR").is_ok_and(|v| v == "0"),
                top_delta: 8.0,
                // multi-sequence serving
                rows_tune: Default::default(),
                rows_smem_set: 0,
                rows_exact: false,
                fx_tune: Default::default(),
                fx_smem_set: 0,
                rows_rel_host: [Vec::new(), Vec::new(), Vec::new()],
                gdn_rows_rec_smem_set: false,
                attn_mma_pg_smem_set: false,
                q3_attn_pf: None,
                q3_attn_dm: None,
                q3_attn_few: None,
                q3_dm_chunk: None,
                q3_dm_span1: None,
                q3_carry: None,
                q3_dmf_smem_set: 0,
                q3_dmf_calls: 0,
                q4g_p1_smem_set: false,
                attn_mma_ck_smem_set: false,
                smem_configured: HashMap::new(),
                ink_r1_carveout_set: false,
                stage: Default::default(),
                retired_scratch: Vec::new(),
            })
        }
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }
    pub fn options(&self) -> &NvOptions {
        &self.opts
    }
    pub fn options_mut(&mut self) -> &mut NvOptions {
        &mut self.opts
    }
    /// Bytes this backend has requested from the driver and not freed
    /// (buffers, weight pools, internal scratch), before the driver's own
    /// rounding. Unlike `mem_info` it is not affected by other processes.
    pub fn allocated_bytes(&self) -> usize {
        let own: usize = self.bufs.iter().flatten().filter(|b| b.pool.is_none()).map(|b| b.size).sum();
        own + self.pools.iter().map(|p| p.size).sum::<usize>()
    }
    /// Number of kernel launches issued so far (for launch-overhead studies).
    pub fn launch_count(&self) -> u64 {
        self.launches
    }

    /// Make the context current on the calling thread unless it already is
    /// (another thread used this backend last, or this thread used another
    /// backend's context in between).
    pub(crate) fn enter(&mut self) -> Result<()> {
        let me = std::thread::current().id();
        let ctx = self.ctx as usize;
        if me != self.owner || CURRENT_CTX.with(|c| c.get()) != ctx {
            cu!(self, (self.cu.ctx_set_current)(self.ctx));
            self.owner = me;
            CURRENT_CTX.with(|c| c.set(ctx));
        }
        Ok(())
    }

    /// Make the context current from a shared `&self` reference (for non-stream
    /// queries like `mem_info`).
    pub(crate) fn enter_ref(&self) -> Result<()> {
        let ctx = self.ctx as usize;
        if CURRENT_CTX.with(|c| c.get()) != ctx {
            let r = unsafe { (self.cu.ctx_set_current)(self.ctx) };
            if r != ffi::CUDA_SUCCESS {
                return Err(Error::Device(format!("cuCtxSetCurrent: {}", self.cu.describe(r))));
            }
            CURRENT_CTX.with(|c| c.set(ctx));
        }
        Ok(())
    }

    pub(crate) fn dev(&self, b: Buf) -> Result<&DevBuf> {
        self.bufs.get(b.0 as usize).and_then(|o| o.as_ref()).ok_or_else(|| Error::Shape(format!("unknown buffer {:?}", b)))
    }

    /// Device pointer of a view after checking `bytes` fit.
    pub(crate) fn ptr(&self, v: View, bytes: usize) -> Result<u64> {
        let d = self.dev(v.buf)?;
        let end = v.off.checked_add(bytes).ok_or_else(|| {
            Error::Shape(format!("{} bytes at offset {} overflow buffer bounds", bytes, v.off))
        })?;
        if end > d.size {
            return Err(Error::Shape(format!("{} bytes at offset {} exceed buffer of {} bytes", bytes, v.off, d.size)));
        }
        Ok(d.ptr + v.off as u64)
    }

    /// Pointer to `n` f32 (checks 4-byte alignment of the offset).
    pub(crate) fn ptr_f32(&self, v: View, n: usize) -> Result<u64> {
        if v.off % 4 != 0 {
            return Err(Error::Shape(format!("f32 view at unaligned byte offset {}", v.off)));
        }
        let bytes = n.checked_mul(4).ok_or_else(|| Error::Shape(format!("f32 view length {} overflows usize", n)))?;
        self.ptr(v, bytes)
    }

    pub(crate) fn alloc_raw(&mut self, bytes: usize, zero: bool) -> Result<Buf> {
        self.enter()?;
        let size = bytes.max(4);
        // keep every buffer 16-byte padded so vector loads at the tail stay in bounds
        let padded = (size + 15) & !15;
        let mut p: CUdeviceptr = 0;
        cu!(self, (self.cu.mem_alloc)(&mut p, padded));
        if zero {
            cu!(self, (self.cu.memset_d8_async)(p, 0, padded, std::ptr::null_mut()));
        }
        Ok(self.register(DevBuf { ptr: p, size, pool: None }))
    }

    fn register(&mut self, d: DevBuf) -> Buf {
        let slot = self.bufs.iter().position(|b| b.is_none());
        let id = match slot {
            Some(i) => {
                self.bufs[i] = Some(d);
                i
            }
            None => {
                self.bufs.push(Some(d));
                self.bufs.len() - 1
            }
        };
        Buf(id as u32)
    }

    /// Reserve one allocation for about `bytes` bytes of weights to come.
    pub(crate) fn reserve_pool(&mut self, bytes: usize) -> Result<()> {
        self.enter()?;
        if bytes == 0 {
            return Ok(());
        }
        // room for the 256-byte alignment of each matrix
        let size = bytes + bytes / 1024 + (1 << 20);
        let mut p: CUdeviceptr = 0;
        cu!(self, (self.cu.mem_alloc)(&mut p, size));
        self.pools.push(Pool { ptr: p, size, used: 0, live: 0 });
        Ok(())
    }

    /// Uninitialised buffer for a weight matrix: from an existing weight pool
    /// while one has room, else auto-carved from a 32 MiB slab for small/medium
    /// weights (<= 16 MiB) to avoid CUDA's 2 MiB per-allocation rounding waste.
    pub(crate) fn alloc_weights(&mut self, bytes: usize) -> Result<Buf> {
        let size = bytes.max(4);
        let padded = (size + 255) & !255;
        if let Some((i, pool)) = self.pools.iter_mut().enumerate().rev().find(|(_, p)| p.ptr != 0 && p.used + padded <= p.size) {
            let d = DevBuf { ptr: pool.ptr + pool.used as u64, size, pool: Some(i) };
            pool.used += padded;
            pool.live += 1;
            return Ok(self.register(d));
        }
        const SLAB_LIMIT: usize = 16 << 20;
        const SLAB_BYTES: usize = 32 << 20;
        if padded <= SLAB_LIMIT {
            self.enter()?;
            let mut p: CUdeviceptr = 0;
            if unsafe { (self.cu.mem_alloc)(&mut p, SLAB_BYTES) } == ffi::CUDA_SUCCESS {
                let i = self.pools.len();
                self.pools.push(Pool { ptr: p, size: SLAB_BYTES, used: padded, live: 1 });
                let d = DevBuf { ptr: p, size, pool: Some(i) };
                return Ok(self.register(d));
            }
        }
        self.alloc_raw(bytes, false)
    }

    /// Give a buffer's memory back (after the caller synchronised).
    pub(crate) fn release(&mut self, d: DevBuf) -> Result<()> {
        match d.pool {
            None => cu!(self, (self.cu.mem_free)(d.ptr)),
            Some(i) => {
                let pool = &mut self.pools[i];
                pool.live -= 1;
                if pool.live == 0 {
                    let p = std::mem::replace(&mut pool.ptr, 0);
                    pool.size = 0;
                    cu!(self, (self.cu.mem_free)(p));
                }
            }
        }
        Ok(())
    }

    /// True when pass replay is active and unpaused (launches are being deferred).
    pub(crate) fn replay_deferring(&self) -> bool {
        self.replay.as_ref().is_some_and(|r| !r.paused)
    }

    /// Free scratch buffers retired during a recorded pass (caller synced).
    pub(crate) fn free_retired_scratch(&mut self) {
        if self.retired_scratch.is_empty() {
            return;
        }
        let _ = self.enter();
        for d in self.retired_scratch.drain(..) {
            if d.pool.is_none() {
                unsafe { (self.cu.mem_free)(d.ptr) };
            }
        }
    }

    /// Internal scratch buffer `name`, grown to at least `bytes`.
    pub(crate) fn scratch(&mut self, name: &'static str, bytes: usize) -> Result<Buf> {
        if let Some(b) = self.scratch.get(name).copied() {
            if self.dev(b)?.size >= bytes {
                return Ok(b);
            }
            // Remove handle before freeing so a subsequent alloc_raw failure
            // cannot leave a dangling scratch slot that aliases a future user buffer.
            self.scratch.remove(name);
            let d = self.bufs[b.0 as usize].take().unwrap();
            if self.replay_deferring() {
                self.retired_scratch.push(d);
            } else {
                // queued kernels may still use the old one
                cu!(self, (self.cu.ctx_synchronize)());
                self.release(d)?;
            }
        }
        let b = if self.replay_deferring() {
            // Allocate brand-new scratch directly without flushing pending
            // launches (no pending kernel can reference this new pointer yet).
            self.enter()?;
            let size = bytes.max(4);
            let padded = (size + 15) & !15;
            let mut p: CUdeviceptr = 0;
            let r = unsafe { (self.cu.mem_alloc)(&mut p, padded) };
            if r != CUDA_SUCCESS {
                return Err(Error::Device(format!("mem_alloc: {}", self.cu.describe(r))));
            }
            self.register(DevBuf { ptr: p, size, pool: None })
        } else {
            self.alloc_raw(bytes, false)?
        };
        self.scratch.insert(name, b);
        Ok(b)
    }

    pub(crate) fn func(&mut self, name: &'static str) -> Result<CUfunction> {
        if let Some(f) = self.funcs.get(name) {
            return Ok(*f);
        }
        let c = CString::new(name).unwrap();
        for m in &self.modules {
            let mut f = std::ptr::null_mut();
            let r = unsafe { (self.cu.module_get_function)(&mut f, *m, c.as_ptr()) };
            if r == CUDA_SUCCESS {
                self.funcs.insert(name, f);
                return Ok(f);
            }
        }
        Err(Error::Device(format!("kernel `{}` not found in any embedded module", name)))
    }

    /// Allow a kernel to request more than the default 48 KiB of dynamic
    /// shared memory (needed once per function).
    pub(crate) fn set_max_smem(&mut self, name: &'static str, bytes: u32) -> Result<()> {
        let f = self.func(name)?;
        cu!(self, (self.cu.func_set_attribute)(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes as i32));
        Ok(())
    }

    /// Opt `name` in to at least `bytes` of dynamic shared memory once per context,
    /// avoiding repeated `cuFuncSetAttribute` stream stalls and raw-pointer reuse bugs.
    pub(crate) fn ensure_max_smem(&mut self, name: &'static str, bytes: u32) -> Result<()> {
        if bytes <= 48 * 1024 {
            return Ok(());
        }
        if self.smem_configured.get(name).copied().unwrap_or(0) >= bytes {
            return Ok(());
        }
        self.set_max_smem(name, bytes)?;
        self.smem_configured.insert(name, bytes);
        Ok(())
    }

    /// Queue one kernel launch on the default stream (asynchronous).
    pub(crate) fn launch(&mut self, name: &'static str, grid: (u32, u32), block: u32, smem: u32, args: &[Arg]) -> Result<()> {
        if grid.0 == 0 || grid.1 == 0 {
            return Ok(());
        }
        if self.defer_launch(name, grid, block, smem, args)? {
            self.launches += 1;
            return Ok(());
        }
        self.enter()?;
        let f = self.func(name)?;
        // storage for the argument values; cuLaunchKernel wants void*[] to them
        let mut store = [0u64; 48];
        let mut ptrs = [std::ptr::null_mut::<c_void>(); 48];
        assert!(args.len() <= 48);
        for (i, a) in args.iter().enumerate() {
            match a {
                Arg::Ptr(p) => store[i] = *p,
                Arg::U32(v) => store[i] = *v as u64,
                Arg::F32(v) => store[i] = v.to_bits() as u64,
            }
        }
        for i in 0..args.len() {
            ptrs[i] = &mut store[i] as *mut u64 as *mut c_void;
        }
        self.launches += 1;
        cu!(
            self,
            (self.cu.launch_kernel)(f, grid.0, grid.1, 1, block, 1, 1, smem, std::ptr::null_mut(), ptrs.as_mut_ptr(), std::ptr::null_mut())
        );
        Ok(())
    }

    /// 1D launch covering `n` elements with `block` threads per CTA.
    pub(crate) fn launch_1d(&mut self, name: &'static str, n: usize, block: u32, args: &[Arg]) -> Result<()> {
        let grid = n.div_ceil(block as usize) as u32;
        self.launch(name, (grid, 1), block, 0, args)
    }
}

thread_local! {
    /// The CUDA context this thread made current last (`0` = none / invalidated).
    static CURRENT_CTX: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl Drop for NvBackend {
    fn drop(&mut self) {
        // launches still recorded go out before the context goes
        let cached_graphs = if self.replay.is_some() {
            let _ = self.enter();
            let _ = self.flush_deferred();
            self.replay.take().map(|mut r| r.take_graphs()).unwrap_or_default()
        } else {
            Vec::new()
        };
        unsafe {
            (self.cu.ctx_set_current)(self.ctx);
            (self.cu.ctx_synchronize)();
            for g in cached_graphs {
                g.destroy_raw(&self.cu);
            }
            for b in self.bufs.iter().flatten().filter(|b| b.pool.is_none()) {
                (self.cu.mem_free)(b.ptr);
            }
            for d in self.retired_scratch.drain(..) {
                if d.pool.is_none() {
                    (self.cu.mem_free)(d.ptr);
                }
            }
            for p in self.pools.iter().filter(|p| p.ptr != 0) {
                (self.cu.mem_free)(p.ptr);
            }
            if !self.stage.side.is_null() {
                (self.cu.stream_destroy)(self.stage.side);
            }
            if !self.stage.side_in.is_null() {
                (self.cu.stream_destroy)(self.stage.side_in);
            }
            for &e in &self.stage.events {
                (self.cu.event_destroy)(e);
            }
            if !self.stage.ptr.is_null() {
                (self.cu.mem_free_host)(self.stage.ptr);
            }
            for m in &self.modules {
                (self.cu.module_unload)(*m);
            }
            (self.cu.ctx_destroy)(self.ctx);
        }
        // ctx_set_current + ctx_destroy leaves this thread with no current context;
        // clear the thread-local cache so other live NvBackends re-bind cleanly.
        CURRENT_CTX.with(|c| c.set(0));
    }
}
