//! The device forward pass: [`GpuModel`], the qwen35 trunk composed from
//! [`decodrs_gpu::Backend`] ops.
//!
//! The math is the one specified in the crate docs ([`crate`]) and
//! implemented by [`crate::CpuModel`]; this file only sequences backend ops
//! and owns the device buffers. Nothing here knows which backend it runs on:
//! `GpuModel<NvBackend>` is the RTX 3080 path, `GpuModel<CpuBackend>` runs the
//! very same code on the scalar oracle backend (that is what the synthetic
//! tests do, and where another vendor's backend plugs in).
//!
//! ```no_run
//! use decodrs_api::Forward;
//! use decodrs_gpu::nv::NvBackend;
//! use decodrs_model::GpuModel;
//! let mut m = GpuModel::load("model.gguf", NvBackend::new().unwrap(), 8192).unwrap();
//! let logits = m.eval(&[9419]).unwrap();
//! let snap = m.snapshot().unwrap();
//! m.eval(&[11, 1814]).unwrap();
//! m.restore(snap).unwrap();            // back to position 1
//! # let _ = logits;
//! ```
//!
//! # Device memory
//!
//! | what | size (real model) | notes |
//! |---|---|---|
//! | weights | 5.94 GB | PTQ1_0 kept packed at the on-disk size (5.66 GB with the draft head: the embedding table then stays on the host) |
//! | draft head | 364 MB | `blk.64` (MTP), see [`draft`]: six matrices kept 6-bit, `attn_k`/`attn_v` f16; with [`GpuOptions::mtp`] |
//! | recurrent state | 156.9 MB | per GDN layer: conv `[10240][3]` + delta memory `[48][128][128]`, f32 |
//! | KV cache + RoPE table | 65 792 B per context token | 16 layers x (K + V) x 1024 f16, plus 256 B of cos/sin; + 4096 B for the draft head's own K + V |
//! | activation arena | ~0.39 MB per chunk token | sized for [`GpuOptions::chunk`] tokens |
//! | one snapshot | 156.9 MB | a device copy of the recurrent state |
//!
//! [`mem_plan`] computes these from the GGUF before anything is loaded;
//! [`GpuModel::load`] refuses with [`ModelError::Device`] when the plan does
//! not fit in the backend's free memory minus [`GpuOptions::reserve`]. On
//! the RTX 3080 the plan matches what the driver reports to about 1 MiB
//! (the matrices are announced with `reserve_weights`, so they share one
//! allocation instead of each being rounded up to a 2 MiB page): with
//! 8557 MiB free and 300 MiB reserved the largest context is 36 730 tokens,
//! or 27 191 with four snapshots (without the draft head; with it, at
//! 9012 MiB free: 40 018, or 31 037 with four snapshots).
//!
//! # Stacked projections
//!
//! Projections that read the same activation are loaded as one row-stacked
//! matrix and run as one split linear: `attn_qkv ++ attn_gate`,
//! `attn_q ++ attn_k ++ attn_v`, `ffn_gate ++ ffn_up`. `ffn_gate`/`ffn_up`
//! are adjacent in the file, so their stack is a zero-copy slice of the mmap;
//! the other two are concatenated on the host first.
//!
//! # Fused ops and tracing
//!
//! A plain `eval` runs the glue between the linears as the backend's fused
//! ops (`norm_hadamard`, `gated_fold`, `linear_ptq1_0_add`): on a GPU a
//! one-token pass is bound by the number of kernel launches outside the
//! mat-vecs. [`GpuModel::eval_traced`] needs the intermediate values those
//! skip (`ffn_swiglu`, `final_output`, the mixer outputs before the
//! residual add), so it runs the primitive sequences the fused ops are
//! defined as. The two paths agree to float rounding (tested).
//!
//! # Snapshots and the KV cache
//!
//! A snapshot copies only the recurrent state (and remembers the position
//! and the token prefix). The KV cache needs no copy: rows are append-only
//! in position order, a row at position `p` is a function of tokens `0..=p`
//! only, and `eval` writes rows `n_past..`. So after `restore` to position
//! `P` rows `0..P` are still the snapshot's, and whatever is evaluated next
//! overwrites rows `>= P` only. The one way to break a snapshot is to
//! evaluate *different* tokens at positions below its own (after `reset` or
//! after restoring an older snapshot). `eval` checks exactly that against
//! the snapshot's token prefix and marks the snapshot stale; `restore` of a
//! stale snapshot is an error rather than silently wrong.
//!
//! # Numerics
//!
//! Chunks of fewer tokens than the backend's batch threshold (4 on the
//! NVIDIA backend) run exact f32 linears; larger chunks round the linear's
//! input activations to 16-bit fixed point per 128-column block (integer
//! tensor cores). The KV cache is f16 in both regimes. See the
//! `gpu_reference` test for measured differences against `CpuModel`.

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use decodrs_api::{Forward, Logits, SnapshotId};
use decodrs_gguf::{ggml_type, GgufFile, TensorInfo};
use decodrs_gpu::qmat::QFmt;
use decodrs_gpu::{AttnArgs, AttnPrep, Backend, Buf, DType, GdnArgs, NormKind, PtqMat, QLinear, QMat, View};

use crate::cpu::TraceItem;
use crate::hparams::{Hparams, ModelError};

pub mod batch;
mod batch_pass;
mod batch_seq;
mod draft;
// multi-sequence serving: the batched decode pass experiment
pub mod multi;
mod tp2;
mod wide;
mod wide_ctl;
mod wide_pass;

type DevResult<T> = decodrs_gpu::Result<T>;

fn dev(e: decodrs_gpu::Error) -> ModelError {
    ModelError::Device(e.to_string())
}

const MIB: usize = 1 << 20;

// ------------------------------------------------------------------ options

/// How to size a [`GpuModel`].
#[derive(Clone, Debug)]
pub struct GpuOptions {
    /// Context window: KV cache rows allocated per attention layer.
    pub n_ctx: usize,
    /// Most tokens run through the trunk in one pass; longer `eval` inputs
    /// are split. Bounds the activation arena (see [`MemPlan::arena`]).
    pub chunk: usize,
    /// Device memory to leave free for everyone else (desktop, other
    /// processes) when deciding whether the model fits and whether a
    /// snapshot may be taken.
    pub reserve: usize,
    /// Load the MTP draft head when the model has one (see [`draft`]). With
    /// it the trunk's embedding table stays on the host (rows are uploaded
    /// per pass), which pays for most of the head's device memory.
    pub mtp: bool,
    /// Allocate the buffers of the wide pass (up to three chained drafts per
    /// pass, see `gpu/wide.rs`). Pays off on a backend with two replicas.
    pub wide: bool,
    /// Positions of the RoPE table when more than `n_ctx` (multi-sequence
    /// serving keeps its own caches and needs only the table).
    pub rope_ctx: usize,
}

impl GpuOptions {
    pub fn new(n_ctx: usize) -> Self {
        GpuOptions { n_ctx, chunk: 256, reserve: 300 * MIB, mtp: true, wide: false, rope_ctx: 0 }
    }
}

/// Device memory needed by a model, in bytes. See [`mem_plan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemPlan {
    /// All trunk weights (PTQ1_0 at the on-disk size, BF16/F32 as stored).
    pub weights: usize,
    /// Recurrent state of all gated-delta-net layers. Also the size of one
    /// snapshot.
    pub state: usize,
    /// KV cache rows of all attention layers plus the RoPE table entry for
    /// one context position.
    pub per_ctx_token: usize,
    /// Activation arena for one chunk, the logits buffer and an allowance
    /// for the backend's own scratch (f16 activations, partial sums).
    pub arena: usize,
    /// The MTP draft head: its matrices and norms (0 without one). Its KV
    /// cache is part of `per_ctx_token`.
    pub mtp: usize,
}

impl MemPlan {
    /// Bytes one [`Forward::snapshot`] takes.
    pub fn per_snapshot(&self) -> usize {
        self.state
    }
    /// Everything needed for a context of `n_ctx` tokens, without snapshots.
    pub fn total(&self, n_ctx: usize) -> usize {
        self.weights + self.state + self.arena + self.mtp + n_ctx * self.per_ctx_token
    }
    /// Largest context that fits in `free` bytes of device memory while
    /// keeping `reserve` bytes free and room for `snapshots` snapshots.
    pub fn max_ctx(&self, free: usize, reserve: usize, snapshots: usize) -> usize {
        let fixed = self.total(0) + reserve + snapshots * self.per_snapshot();
        free.saturating_sub(fixed) / self.per_ctx_token
    }
}

/// What [`GpuModel::load`] measured.
#[derive(Clone, Debug)]
pub struct LoadReport {
    /// Wall time of the whole load (open, upload, allocate).
    pub seconds: f64,
    /// Free device memory before and after (`usize::MAX` on backends that do
    /// not report it).
    pub free_before: usize,
    pub free_after: usize,
    /// Bytes of weights uploaded.
    pub weights: usize,
}

impl LoadReport {
    /// Device memory taken by the load as the device reports it (includes
    /// allocator rounding; 0 when the backend does not report memory).
    pub fn device_bytes(&self) -> usize {
        if self.free_before == usize::MAX {
            0
        } else {
            self.free_before.saturating_sub(self.free_after)
        }
    }
}

/// Per-token widths (in f32) of the activation arena slots.
struct SlotWidths {
    w: [usize; 12],
}

impl SlotWidths {
    fn new(hp: &Hparams) -> Self {
        let (conv, value, attn, kv) = (hp.gdn_conv_dim(), hp.gdn_value_dim(), hp.n_embd_attn(), hp.n_embd_kv());
        SlotWidths {
            w: [
                hp.n_embd,               // x   residual stream
                hp.n_embd,               // h   normed
                hp.n_embd,               // xh  normed + folded
                hp.n_embd,               // t   mixer / FFN output
                conv.max(2 * attn),      // a0  gdn qkv | attention Q|gate
                value.max(kv),           // a1  gdn z | attention K
                conv.max(attn),          // a2  gdn conv output | normed Q
                value.max(attn),         // a3  gdn output | attention output
                value.max(kv),           // a4  regrouped gdn output | normed K
                kv.max(2 * hp.gdn_v_heads()), // a5  attention V | gdn alpha, beta
                hp.n_ff,                 // up
                hp.n_ff,                 // gate
            ],
        }
    }
    fn per_token(&self) -> usize {
        self.w.iter().sum()
    }
}

/// `blk.N.*` with `N >= n_layer`: the MTP draft head (loaded by [`draft`], not part of the trunk).
fn is_extra_block(name: &str, n_layer: usize) -> bool {
    name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|n| n.parse::<usize>().ok()).is_some_and(|il| il >= n_layer)
}

/// Device memory plan for the model in `gguf`, for passes of at most `chunk`
/// tokens, with the draft head if the model has one. Nothing is loaded.
pub fn mem_plan(gguf: &GgufFile, hp: &Hparams, chunk: usize) -> MemPlan {
    mem_plan_with(gguf, hp, chunk, true)
}

/// [`mem_plan`], with (`mtp`, if the model has one) or without the draft head.
pub fn mem_plan_with(gguf: &GgufFile, hp: &Hparams, chunk: usize, mtp: bool) -> MemPlan {
    let head = if mtp { draft::mtp_bytes(gguf, hp) } else { None };
    // with a draft head the embedding table is served from the host
    let on_device = |t: &&TensorInfo| !is_extra_block(&t.name, hp.n_layer) && !(head.is_some() && t.name == "token_embd.weight");
    let weights = gguf.tensors().iter().filter(on_device).map(|t| t.nbytes as usize).sum();
    let n_gdn = hp.recurrent.iter().filter(|r| **r).count();
    let n_attn = hp.n_layer - n_gdn;
    // with a draft head the state carries the last hidden state as well
    let state = n_gdn * (hp.conv_state_len() + hp.gdn_state_len()) * 4 + if head.is_some() { hp.n_embd * 4 } else { 0 };
    let per_ctx_token = n_attn * 2 * hp.n_embd_kv() * 2 + hp.n_rot * 4 + head.map(|h| h.1).unwrap_or(0);
    // backend scratch: f16 copy of the widest linear input, attention
    // partials (one record of head_dim + 2 per query head), mat-vec partial sums
    // (and the device allocator rounding each of the few large buffers up to its page)
    let backend = chunk * (hp.n_ff * 2 + hp.n_head * (hp.n_embd_head_k + 2) * 4) + 32 * MIB;
    let arena = chunk * SlotWidths::new(hp).per_token() * 4 + MAX_LOGIT_ROWS * hp.n_vocab * 4 + backend + draft::decode_bytes(hp);
    MemPlan { weights, state, per_ctx_token, arena, mtp: head.map(|h| h.0).unwrap_or(0) }
}

// ------------------------------------------------------------------ weights

/// Activation-side transform of a Hadamard-folded weight: `H (s ⊙ x)`.
#[derive(Clone, Copy)]
struct Fold {
    block: usize,
    signs: Option<View>,
}

/// The weights of a [`Stack`].
enum StackW {
    /// PTQ1_0, the projections row-stacked into one matrix
    Ptq(PtqMat),
    /// block-quantised (K-quants, Q8_0, ...): one matrix per projection, in
    /// output order (the formats of a stack may differ)
    Q(Vec<QMat>),
    /// `ffn_gate ; ffn_up` of one block-quantised format as one stacked
    /// matrix, for [`Backend::linear_q_glu`] (gate, up and SiLU in one launch)
    Glu(QMat),
    /// A single block-quantised output-head matrix row-split across two devices:
    /// `wa` (`rows_a` rows) on the head's device and `wb` (`rows_b` rows) on the
    /// other device. `apply(be, x, y, n)` writes `[n][rows_a]` at `y` and
    /// `[n][rows_b]` at `y.add_f32(n * rows_a)` concurrently on both cards.
    Split([QMat; 2]),
}

/// The projections that read one activation (possibly several stacked).
struct Stack {
    mat: StackW,
    fold: Option<Fold>,
}

impl Stack {
    /// The PTQ1_0 matrix. Only the PTQ1_0-specific passes (decode, drafts,
    /// wide, multi-sequence) call this, and they are not built for other
    /// weights ([`GpuModel::is_ptq`]).
    fn w(&self) -> &PtqMat {
        match &self.mat {
            StackW::Ptq(w) => w,
            StackW::Q(_) | StackW::Glu(_) | StackW::Split(_) => unreachable!("a PTQ1_0-only pass on block-quantised weights"),
        }
    }

    fn is_ptq(&self) -> bool {
        matches!(self.mat, StackW::Ptq(_))
    }

    /// `outs[i].1 = W_i x`, `outs[i].0` rows each, one entry per projection.
    fn split<B: Backend + ?Sized>(&self, be: &mut B, x: View, outs: &[(usize, View)], n: usize) -> DevResult<()> {
        match &self.mat {
            StackW::Ptq(w) => be.linear_ptq1_0_split(w, x, outs, n),
            StackW::Q(ms) => {
                debug_assert_eq!(ms.len(), outs.len());
                let ops: Vec<QLinear> = ms.iter().zip(outs).map(|(w, &(rows, y))| {
                    debug_assert_eq!(w.rows, rows);
                    QLinear { w: *w, x, y }
                }).collect();
                be.linear_q_many(&ops, n)
            }
            StackW::Glu(_) | StackW::Split(_) => unreachable!("a GLU or split stack is not used with Stack::split"),
        }
    }

    /// `y = W x` (a single projection, or the whole stack for PTQ1_0).
    fn apply<B: Backend + ?Sized>(&self, be: &mut B, x: View, y: View, n: usize) -> DevResult<()> {
        match &self.mat {
            StackW::Ptq(w) => be.linear_ptq1_0(w, x, y, n),
            StackW::Q(ms) => be.linear_q(&ms[0], x, y, n),
            StackW::Split([wa, wb]) => {
                let ops = [QLinear { w: *wb, x, y: y.add_f32(n * wa.rows) }, QLinear { w: *wa, x, y }];
                be.linear_q_many(&ops, n)
            }
            StackW::Glu(_) => unreachable!("a GLU stack is applied with linear_q_glu"),
        }
    }

    /// `y = res + W x`; `t` is scratch of the output width (unused by PTQ1_0).
    fn apply_add<B: Backend + ?Sized>(&self, be: &mut B, x: View, res: View, y: View, t: View, n: usize) -> DevResult<()> {
        match &self.mat {
            StackW::Ptq(w) => be.linear_ptq1_0_add(w, x, res, y, n),
            StackW::Q(ms) => {
                be.linear_q(&ms[0], x, t, n)?;
                // product first: a two-device backend adds where its first
                // input is, so the residual follows the matrix's device
                // instead of the product crossing back every layer
                be.add(t, res, y, n * ms[0].rows)
            }
            StackW::Glu(_) | StackW::Split(_) => unreachable!("a GLU or split stack is not used with Stack::apply_add"),
        }
    }
}

/// A small dense matrix (`ssm_alpha`, `ssm_beta`), row-major `[rows][cols]`.
#[derive(Clone, Copy)]
struct Dense {
    w: View,
    dtype: DType,
}

struct GdnLayer {
    /// `attn_qkv ++ attn_gate`
    qkvz: Stack,
    alpha: Dense,
    beta: Dense,
    /// `[ssm_alpha, ssm_beta]` when they are block-quantised (then `alpha`
    /// and `beta` are unused)
    gates_q: Option<Stack>,
    conv: View,
    dt_bias: View,
    a: View,
    norm: View,
    out: Stack,
    /// `ssm_out` reads heads in grouped order
    grouped: bool,
    /// alpha's rows are directly followed by beta's in one buffer, same
    /// dtype: a single dense launch of `2 * nv` rows computes both
    alpha_beta_stacked: bool,
    conv_state: View,
    s_state: View,
}

struct AttnLayer {
    /// `attn_q ++ attn_k ++ attn_v`
    qkv: Stack,
    out: Stack,
    q_norm: View,
    k_norm: View,
    k_cache: View,
    v_cache: View,
}

enum Mixer {
    Gdn(Box<GdnLayer>),
    Attn(Box<AttnLayer>),
}

struct Layer {
    attn_norm: View,
    post_norm: View,
    mixer: Mixer,
    /// `ffn_gate ++ ffn_up`
    gate_up: Stack,
    down: Stack,
    /// with the hidden width split: the second half (`gate_up`, `down`: the first)
    half: Option<Box<FfnHalf>>,
}

/// The second part of a feed-forward block whose hidden width is split in
/// two (block-quantised weights on a backend with two devices): the layer's
/// `gate_up` / `down` hold the first part ([`FFN_SPLIT_FRAC`] of the width). `glu` / `down` are on the layer's
/// device, `glu2` / `down2` the same bytes on the other one.
pub(super) struct FfnHalf {
    pub(super) glu: QMat,
    pub(super) down: QMat,
    pub(super) glu2: QMat,
    pub(super) down2: QMat,
}

/// Passes of at most this many tokens run the second FFN half on the other
/// device, concurrently with the first (two hand-offs of `n` activation rows
/// per layer); longer ones keep the layer on its device, where pipelining
/// chunks already keeps both devices busy. Same arithmetic either way.
const FFN_SPLIT_ROWS: usize = 16;

/// [`FFN_SPLIT_ROWS`], or `DECODRS_FFN_SPLIT_ROWS`.
fn ffn_split_rows() -> usize {
    static R: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *R.get_or_init(|| std::env::var("DECODRS_FFN_SPLIT_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(FFN_SPLIT_ROWS))
}

/// `x += W_a act_a + W_b act_b` of a feed-forward block in two parts
/// ([`FfnHalf`]), as `x = (t_a + x) + t_b`; `act` / `t` are scratch
/// (`[n][n_ff]`, `[n][e]` each).
#[allow(clippy::too_many_arguments)]
pub(super) fn ffn_parts<B: Backend + ?Sized>(be: &mut B, hf: &FfnHalf, glu_a: &QMat, down_a: &QMat, xin: View, x: View, act: [View; 2], t: [View; 2], n: usize, e: usize) -> DevResult<()> {
    let (glu_b, down_b) = if n <= ffn_split_rows() { (&hf.glu2, &hf.down2) } else { (&hf.glu, &hf.down) };
    // the other device's part first: it starts once xin is there
    be.linear_q_glu(glu_b, xin, act[1], n)?;
    be.linear_q(down_b, act[1], t[1], n)?;
    be.linear_q_glu(glu_a, xin, act[0], n)?;
    be.linear_q(down_a, act[0], t[0], n)?;
    be.add(t[0], x, x, n * e)?;
    be.add(x, t[1], x, n * e)
}

/// Share of the hidden width on the layer's own device
/// (`DECODRS_FFN_SPLIT` overrides it; rounded to whole 256-column blocks).
const FFN_SPLIT_FRAC: f64 = 0.56;

/// Split a block-quantised FFN (`gate`, `up`, `down`) across two devices,
/// placing the second half on both the current device and the other device.
/// Returns `Ok(None)` when the formats or env knob do not allow splitting.
#[allow(clippy::too_many_arguments)]
pub(super) fn load_ffn_split_raw<B: Backend>(
    be: &mut B,
    g: &GgufFile,
    gate: &str,
    up: &str,
    down: &str,
    e: usize,
    n_ff: usize,
    restore_place: impl FnOnce(&mut B) -> DevResult<()>,
) -> Result<Option<(QMat, QMat, Box<FfnHalf>, usize)>, ModelError> {
    let (tg, tu, td) = (tensor(g, gate)?, tensor(g, up)?, tensor(g, down)?);
    let (Some(fmt), Some(dfmt)) = (QFmt::from_ggml(tg.ggml_type), QFmt::from_ggml(td.ggml_type)) else { return Ok(None) };
    let unit = dfmt.col_multiple().max(256);
    let frac = std::env::var("DECODRS_FFN_SPLIT").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(FFN_SPLIT_FRAC);
    if frac <= 0.0 {
        return Ok(None);
    }
    let h = ((n_ff as f64 * frac / unit as f64).round() as usize * unit).clamp(unit, n_ff.saturating_sub(unit));
    let hb = n_ff - h;
    let ok = tu.ggml_type == tg.ggml_type
        && tg.dims == [e as u64, n_ff as u64]
        && tu.dims == [e as u64, n_ff as u64]
        && td.dims == [n_ff as u64, e as u64]
        && n_ff.is_multiple_of(unit)
        && n_ff > unit
        && e.is_multiple_of(fmt.col_multiple());
    if !ok {
        return Ok(None);
    }
    let (bg, bu, bd) = (g.tensor_bytes(tg), g.tensor_bytes(tu), g.tensor_bytes(td));
    let grow = fmt.mat_bytes(1, e, 1);
    let drow = dfmt.mat_bytes(1, n_ff, 1);
    let down_cols = |c0: usize, w: usize| -> Vec<u8> {
        let (skip, len) = (dfmt.mat_bytes(1, c0, 1), dfmt.mat_bytes(1, w, 1));
        bd.chunks_exact(drow).flat_map(|r| r[skip..skip + len].iter().copied()).collect()
    };
    let (da, db) = (down_cols(0, h), down_cols(h, hb));
    let (ga, gb) = (&bg[..h * grow], &bg[h * grow..]);
    let (ua, ub) = (&bu[..h * grow], &bu[h * grow..]);
    let glu_a = be.load_qmat_glu(fmt, ga, ua, h, e, 1).map_err(dev)?;
    let down_a = be.load_qmat(dfmt, &da, e, h, 1, None).map_err(dev)?;
    let glu = be.load_qmat_glu(fmt, gb, ub, hb, e, 1).map_err(dev)?;
    let down_b = be.load_qmat(dfmt, &db, e, hb, 1, None).map_err(dev)?;
    be.place_other().map_err(dev)?;
    let glu2 = be.load_qmat_glu(fmt, gb, ub, hb, e, 1).map_err(dev)?;
    let down2 = be.load_qmat(dfmt, &db, e, hb, 1, None).map_err(dev)?;
    restore_place(be).map_err(dev)?;
    let bytes = (tg.nbytes + tu.nbytes + td.nbytes) as usize + gb.len() + ub.len() + db.len();
    let half = Box::new(FfnHalf { glu, down: down_b, glu2, down2 });
    Ok(Some((glu_a, down_a, half, bytes)))
}

impl Layer {
    fn is_ptq(&self) -> bool {
        let mixer = match &self.mixer {
            Mixer::Gdn(g) => g.qkvz.is_ptq() && g.out.is_ptq() && g.gates_q.is_none(),
            Mixer::Attn(a) => a.qkv.is_ptq() && a.out.is_ptq(),
        };
        mixer && self.gate_up.is_ptq() && self.down.is_ptq() && self.half.is_none()
    }
}

/// Views of the activation arena (each holds `chunk` rows).
struct Slots {
    x: View,
    h: View,
    xh: View,
    t: View,
    a0: View,
    a1: View,
    a2: View,
    a3: View,
    a4: View,
    a5: View,
    up: View,
    gate: View,
    logits: View,
}

struct Snapshot {
    buf: Buf,
    /// [`GpuModel`]'s `rope_off` at the snapshot
    rope_off: i64,
    /// The tokens at positions `0..pos`; `pos == tokens.len()`.
    tokens: Vec<u32>,
    /// Cleared when different tokens were evaluated below `pos`.
    valid: bool,
}

/// Accumulated per-op wall time (each op synchronised), see
/// [`GpuModel::set_profiling`].
#[derive(Clone, Debug, Default)]
pub struct Profile {
    /// `(op name, calls, seconds)` in first-use order.
    pub ops: Vec<(&'static str, u64, f64)>,
    last: Option<Instant>,
}

impl Profile {
    fn add(&mut self, name: &'static str) {
        let now = Instant::now();
        let dt = self.last.map(|l| (now - l).as_secs_f64()).unwrap_or(0.0);
        match self.ops.iter_mut().find(|o| o.0 == name) {
            Some(o) => {
                o.1 += 1;
                o.2 += dt;
            }
            None => self.ops.push((name, 1, dt)),
        }
        self.last = Some(Instant::now());
    }
    /// Total seconds over all ops.
    pub fn total(&self) -> f64 {
        self.ops.iter().map(|o| o.2).sum()
    }
}

// -------------------------------------------------------------------- model

/// The qwen35 trunk on a [`Backend`], one sequence. Implements
/// [`decodrs_api::Forward`].
pub struct GpuModel<B: Backend> {
    be: B,
    hp: Hparams,
    opts: GpuOptions,
    plan: MemPlan,
    report: LoadReport,
    /// the open GGUF: host-side embedding tables are read from its mmap
    gguf: GgufFile,
    // weights
    /// the trunk's embedding table on the device (without a draft head) ...
    embd: Option<Buf>,
    /// ... or served from the host
    host_embd: Option<TensorInfo>,
    embd_fold: Option<Fold>,
    layers: Vec<Layer>,
    out_norm: View,
    output: Stack,
    /// `[rope_ctx][n_rot/2][2]` cos/sin
    rope: Buf,
    rope_ctx: usize,
    // state
    state: Buf,
    slots: Slots,
    n_past: usize,
    /// Tokens at positions `0..n_past`.
    history: Vec<u32>,
    snapshots: HashMap<SnapshotId, Snapshot>,
    next_snapshot: SnapshotId,
    /// A device error interrupted a pass: the recurrent state is undefined
    /// until `reset` or `restore`.
    poisoned: bool,
    prof: Option<Profile>,
    /// tokens per pass the arena was allocated for
    chunk_capacity: usize,
    /// decode pass buffers and draft bookkeeping
    dec: draft::Decode,
    /// the MTP draft head
    mtp: Option<draft::Mtp>,
    /// the wide pass's buffers and bookkeeping (`GpuOptions::wide`)
    wide: Option<wide::Wide>,
    /// every matrix is PTQ1_0 (else block-quantised, and only the general
    /// pass runs)
    ptq: bool,
    /// speculative decoding state for block-quantised models with an MTP head
    kspec: Option<draft::KSpec>,
    /// symmetric 2-GPU tensor-parallel trunk (`devices == 2 && !ptq`)
    tp2: Option<tp2::Tp2>,
    /// rope position minus KV position of the tokens to come: an image of
    /// `nx x ny` tokens takes `nx * ny` positions of the cache but advances
    /// the rope position by `max(nx, ny)` (M-RoPE)
    rope_off: i64,
    /// the next pass: rope table of its rows instead of the text table, and
    /// whether its input rows are already in `slots.x` (an image)
    cs_override: Option<View>,
    embd_ready: bool,
}

/// Most logit rows one pass returns ([`GpuModel::eval_spec`]: the token and
/// up to `MAX_LOGIT_ROWS - 1` drafts).
pub const MAX_LOGIT_ROWS: usize = 9;

/// Rows past the positions of the RoPE table: the image tokens of one
/// multi-sequence pass get their M-RoPE rows there.
pub(crate) const IMAGE_ROPE_ROWS: usize = 4096;

fn tensor<'a>(g: &'a GgufFile, name: &str) -> Result<&'a TensorInfo, ModelError> {
    g.tensor(name).ok_or_else(|| ModelError::MissingTensor(name.into()))
}

fn unsupported<T>(msg: String) -> Result<T, ModelError> {
    Err(ModelError::Unsupported(msg))
}

/// The on-disk bytes of several tensors as one slice: borrowed straight from
/// the mmap when they are adjacent in the file, concatenated otherwise.
fn joined<'a>(g: &'a GgufFile, ts: &[&TensorInfo]) -> Cow<'a, [u8]> {
    let first = g.tensor_bytes(ts[0]);
    if ts.len() == 1 {
        return Cow::Borrowed(first);
    }
    let adjacent = ts.windows(2).all(|w| w[0].offset + w[0].nbytes == w[1].offset);
    let total: usize = ts.iter().map(|t| t.nbytes as usize).sum();
    if adjacent {
        // SAFETY: every tensor is a sub-slice of the one file mapping owned
        // by `g`; the offsets just checked say they follow each other
        // without a gap, so `first.as_ptr() .. + total` is that same mapping.
        debug_assert_eq!(first.as_ptr_range().end, g.tensor_bytes(ts[1]).as_ptr());
        Cow::Borrowed(unsafe { std::slice::from_raw_parts(first.as_ptr(), total) })
    } else {
        let mut v = Vec::with_capacity(total);
        for t in ts {
            v.extend_from_slice(g.tensor_bytes(t));
        }
        Cow::Owned(v)
    }
}

/// Collects the small f32 tensors into one device buffer.
#[derive(Default)]
struct Params {
    data: Vec<f32>,
}

impl Params {
    /// Returns the offset in f32 elements.
    fn push(&mut self, v: &[f32]) -> usize {
        let off = self.data.len();
        self.data.extend_from_slice(v);
        off
    }

    /// Append the small f32 tensor `name` (`len` elements).
    fn tensor(&mut self, g: &GgufFile, name: &str, len: usize) -> Result<usize, ModelError> {
        let t = tensor(g, name)?;
        if t.n_elements() as usize != len {
            return unsupported(format!("{name}: {} elements, expected {len}", t.n_elements()));
        }
        Ok(self.push(&g.dequantize_f32(t)?))
    }
}

struct Loader<'a, B: Backend> {
    be: &'a mut B,
    g: &'a GgufFile,
    hp: &'a Hparams,
    /// sign vector per input width
    signs: HashMap<usize, View>,
    weights: usize,
}

impl<B: Backend> Loader<'_, B> {

    fn fold_of(&self, name: &str, n_in: usize) -> Result<Option<Fold>, ModelError> {
        let Some(h) = &self.hp.hadamard else { return Ok(None) };
        if !h.weight_names.contains(name) && !h.inverse_weight_names.contains(name) {
            return Ok(None);
        }
        if !n_in.is_multiple_of(h.block_size) || h.block_size > 1024 {
            return unsupported(format!("{name}: input width {n_in} with Hadamard block {}", h.block_size));
        }
        let signs = if h.signs.is_empty() {
            None
        } else {
            match self.signs.get(&n_in) {
                Some(v) => Some(*v),
                None => return unsupported(format!("{name}: no Hadamard sign vector for width {n_in}")),
            }
        };
        Ok(Some(Fold { block: h.block_size, signs }))
    }

    /// Load the PTQ1_0 projections `names` (all `n_in` wide, `n_outs[i]`
    /// rows) as one row-stacked matrix.
    fn stack(&mut self, names: &[String], n_in: usize, n_outs: &[usize]) -> Result<Stack, ModelError> {
        let mut ts = Vec::new();
        for (name, &n_out) in names.iter().zip(n_outs) {
            let t = tensor(self.g, name)?;
            if t.dims != [n_in as u64, n_out as u64] {
                return unsupported(format!("{name}: dims {:?}, expected [{n_in}, {n_out}]", t.dims));
            }
            ts.push(t);
        }
        if ts.iter().any(|t| t.ggml_type != ggml_type::PTQ1_0) {
            return self.stack_q(names, &ts, n_in);
        }
        let fold = self.fold_of(&names[0], n_in)?;
        for name in &names[1..] {
            if self.fold_of(name, n_in)?.is_some() != fold.is_some() {
                return unsupported(format!("{} and {name} read the same activation but only one is Hadamard-folded", names[0]));
            }
        }
        let bytes = joined(self.g, &ts);
        let rows = n_outs.iter().sum();
        let w = self.be.load_ptq1_0(&bytes, rows, n_in).map_err(dev)?;
        self.weights += bytes.len();
        Ok(Stack { mat: StackW::Ptq(w), fold })
    }

    /// [`Loader::stack`] of block-quantised projections: one device matrix each.
    fn stack_q(&mut self, names: &[String], ts: &[&TensorInfo], n_in: usize) -> Result<Stack, ModelError> {
        let mut ms = Vec::with_capacity(ts.len());
        for (name, t) in names.iter().zip(ts) {
            let tn = decodrs_gguf::type_name(t.ggml_type);
            let Some(fmt) = QFmt::from_ggml(t.ggml_type) else {
                return unsupported(format!("{name}: weight type {tn} (the device forward pass takes PTQ1_0 or a block-quantised format)"));
            };
            if self.fold_of(name, n_in)?.is_some() {
                return unsupported(format!("{name}: Hadamard-folded {tn} weight"));
            }
            if !n_in.is_multiple_of(fmt.col_multiple()) {
                return unsupported(format!("{name}: input width {n_in} is not a multiple of {} for {tn}", fmt.col_multiple()));
            }
            let rows = t.dims[1] as usize;
            ms.push(self.be.load_qmat(fmt, self.g.tensor_bytes(t), rows, n_in, 1, None).map_err(dev)?);
            self.weights += t.nbytes as usize;
        }
        Ok(Stack { mat: StackW::Q(ms), fold: None })
    }

    /// The feed-forward block with its hidden width split in two halves
    /// (`gate`/`up` rows, `down` columns), for a backend with two devices:
    /// `(first half as gate_up, down; the second half)`, the second half also
    /// loaded on the other device. `None` when the formats do not allow it.
    fn ffn_split(&mut self, il: usize, gate: &str, up: &str, down: &str, e: usize, n_ff: usize) -> Result<Option<(Stack, Stack, Box<FfnHalf>)>, ModelError> {
        let (tg, tu, td) = (tensor(self.g, gate)?, tensor(self.g, up)?, tensor(self.g, down)?);
        let (Some(fmt), Some(dfmt)) = (QFmt::from_ggml(tg.ggml_type), QFmt::from_ggml(td.ggml_type)) else { return Ok(None) };
        // the layer's device takes the larger part: the other one starts
        // after a hand-off and ends with another
        let unit = dfmt.col_multiple().max(256);
        let frac = std::env::var("DECODRS_FFN_SPLIT").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(FFN_SPLIT_FRAC);
        if frac <= 0.0 {
            return Ok(None);
        }
        let h = ((n_ff as f64 * frac / unit as f64).round() as usize * unit).clamp(unit, n_ff.saturating_sub(unit));
        let hb = n_ff - h;
        let ok = tu.ggml_type == tg.ggml_type
            && tg.dims == [e as u64, n_ff as u64]
            && tu.dims == [e as u64, n_ff as u64]
            && td.dims == [n_ff as u64, e as u64]
            && n_ff.is_multiple_of(unit)
            && n_ff > unit
            && e.is_multiple_of(fmt.col_multiple())
            && self.fold_of(gate, e)?.is_none()
            && self.fold_of(down, n_ff)?.is_none();
        if !ok {
            return Ok(None);
        }
        let (bg, bu, bd) = (self.g.tensor_bytes(tg), self.g.tensor_bytes(tu), self.g.tensor_bytes(td));
        let grow = fmt.mat_bytes(1, e, 1);
        let drow = dfmt.mat_bytes(1, n_ff, 1);
        // columns [c0, c0 + w) of every down row
        let down_cols = |c0: usize, w: usize| -> Vec<u8> {
            let (skip, len) = (dfmt.mat_bytes(1, c0, 1), dfmt.mat_bytes(1, w, 1));
            bd.chunks_exact(drow).flat_map(|r| r[skip..skip + len].iter().copied()).collect()
        };
        let (da, db) = (down_cols(0, h), down_cols(h, hb));
        let (ga, gb) = (&bg[..h * grow], &bg[h * grow..]);
        let (ua, ub) = (&bu[..h * grow], &bu[h * grow..]);
        let be = &mut *self.be;
        let glu_a = be.load_qmat_glu(fmt, ga, ua, h, e, 1).map_err(dev)?;
        let down_a = be.load_qmat(dfmt, &da, e, h, 1, None).map_err(dev)?;
        let glu = be.load_qmat_glu(fmt, gb, ub, hb, e, 1).map_err(dev)?;
        let down_b = be.load_qmat(dfmt, &db, e, hb, 1, None).map_err(dev)?;
        be.place_other().map_err(dev)?;
        let glu2 = be.load_qmat_glu(fmt, gb, ub, hb, e, 1).map_err(dev)?;
        let down2 = be.load_qmat(dfmt, &db, e, hb, 1, None).map_err(dev)?;
        be.place_hint(il, self.hp.n_layer + 1).map_err(dev)?;
        self.weights += (tg.nbytes + tu.nbytes + td.nbytes) as usize + gb.len() + ub.len() + db.len();
        let half = Box::new(FfnHalf { glu, down: down_b, glu2, down2 });
        Ok(Some((Stack { mat: StackW::Glu(glu_a), fold: None }, Stack { mat: StackW::Q(vec![down_a]), fold: None }, half)))
    }

    /// `ffn_gate` and `ffn_up` as one GLU matrix when both have the same
    /// block-quantised format, else as [`Loader::stack`] does.
    fn gate_up(&mut self, gate: String, up: String, n_in: usize, n_ff: usize) -> Result<Stack, ModelError> {
        let (tg, tu) = (tensor(self.g, &gate)?, tensor(self.g, &up)?);
        let fmt = QFmt::from_ggml(tg.ggml_type);
        let dims = [n_in as u64, n_ff as u64];
        match fmt {
            Some(fmt) if tu.ggml_type == tg.ggml_type && tg.dims == dims && tu.dims == dims && n_in.is_multiple_of(fmt.col_multiple()) && self.fold_of(&gate, n_in)?.is_none() => {
                let w = self.be.load_qmat_glu(fmt, self.g.tensor_bytes(tg), self.g.tensor_bytes(tu), n_ff, n_in, 1).map_err(dev)?;
                self.weights += (tg.nbytes + tu.nbytes) as usize;
                Ok(Stack { mat: StackW::Glu(w), fold: None })
            }
            _ => self.stack(&[gate, up], n_in, &[n_ff, n_ff]),
        }
    }
}

impl<B: Backend> GpuModel<B> {
    /// Load `path` onto `backend` with a context of `n_ctx` tokens and the
    /// default [`GpuOptions`].
    pub fn load(path: impl AsRef<Path>, backend: B, n_ctx: usize) -> Result<Self, ModelError> {
        Self::load_with(path, backend, GpuOptions::new(n_ctx))
    }

    pub fn load_with(path: impl AsRef<Path>, mut be: B, opts: GpuOptions) -> Result<Self, ModelError> {
        let t0 = Instant::now();
        let g = GgufFile::open(path.as_ref())?;
        let hp = Hparams::from_gguf(&g)?;
        if opts.n_ctx == 0 || opts.chunk == 0 {
            return unsupported("n_ctx and chunk must be at least 1".into());
        }
        // the draft head, if wanted and present (an unsupported one is an error:
        // load with `mtp: false` to run without)
        let mtp_il = if opts.mtp { crate::mtp::mtp_block(&g, &hp)? } else { None };
        let te = tensor(&g, "token_embd.weight")?;
        // PTQ1_0 weights throughout, or block-quantised ones (no PTQ1_0 at all)
        let ptq = te.ggml_type == ggml_type::PTQ1_0;
        if !ptq && QFmt::from_ggml(te.ggml_type).is_none() {
            return unsupported(format!("token_embd.weight: type {} (the device forward pass takes PTQ1_0 or a block-quantised format)", decodrs_gguf::type_name(te.ggml_type)));
        }
        let use_tp2 = tp2::can_tp2(&g, &hp, ptq, be.devices(), be.replicas());
        let plan = mem_plan_with(&g, &hp, opts.chunk, mtp_il.is_some());
        let chunk_capacity = opts.chunk;
        let (free_before, _) = be.mem_info().map_err(dev)?;
        let need = if use_tp2 {
            plan.weights / 2 + plan.state / 2 + plan.arena + plan.mtp + opts.n_ctx * plan.per_ctx_token / 2
        } else {
            plan.total(opts.n_ctx)
        };
        if free_before != usize::MAX && need.saturating_add(opts.reserve) > free_before {
            let mib = |b: usize| b / MIB;
            return Err(ModelError::Device(format!(
                "model does not fit: n_ctx {} needs {} MiB ({} weights + {} recurrent state + {} scratch + {} KV cache at {} bytes per context token), \
                 the device has {} MiB free and {} MiB must stay free; the largest n_ctx that fits is {} (each snapshot needs another {} MiB)",
                opts.n_ctx,
                mib(need),
                mib(plan.weights),
                mib(plan.state),
                mib(plan.arena),
                mib(opts.n_ctx * plan.per_ctx_token),
                plan.per_ctx_token,
                mib(free_before),
                mib(opts.reserve),
                plan.max_ctx(free_before, opts.reserve, 0),
                mib(plan.per_snapshot()),
            )));
        }

        let e = hp.n_embd;
        let n_ff = hp.n_ff;
        let (conv_dim, value_dim, attn_w, kv_w) = (hp.gdn_conv_dim(), hp.gdn_value_dim(), hp.n_embd_attn(), hp.n_embd_kv());
        let (hd, d, nv) = (hp.n_embd_head_k, hp.gdn_head_dim(), hp.gdn_v_heads());
        if hp.n_rot == 0 {
            return unsupported("rope.dimension_count 0".into());
        }

        // ---- state, arena, RoPE first: fail before the long upload
        let n_gdn = hp.recurrent.iter().filter(|r| **r).count();
        let n_attn = hp.n_layer - n_gdn;
        let (conv_len, s_len) = (hp.conv_state_len(), hp.gdn_state_len());
        let state = be.alloc(plan.state.max(4)).map_err(dev)?;
        let kv_row = kv_w * 2; // bytes of one position's K (or V) row
        let widths = SlotWidths::new(&hp);
        let arena = be.alloc(opts.chunk * widths.per_token() * 4 + MAX_LOGIT_ROWS * hp.n_vocab * 4).map_err(dev)?;
        let mut off = 0usize;
        let mut slot = |w: usize| {
            let v = arena.at_f32(off);
            off += w * opts.chunk;
            v
        };
        let sw = &widths.w;
        let slots = Slots {
            x: slot(sw[0]),
            h: slot(sw[1]),
            xh: slot(sw[2]),
            t: slot(sw[3]),
            a0: slot(sw[4]),
            a1: slot(sw[5]),
            a2: slot(sw[6]),
            a3: slot(sw[7]),
            a4: slot(sw[8]),
            a5: slot(sw[9]),
            up: slot(sw[10]),
            gate: slot(sw[11]),
            logits: slot(0),
        };

        // ---- RoPE table for every position (same arithmetic as ops::rope_table)
        let rope_ctx = opts.n_ctx.max(opts.rope_ctx);
        let mut cs = Vec::with_capacity(rope_ctx * hp.n_rot);
        for p in 0..rope_ctx {
            for (c, s) in crate::ops::rope_table(p, hp.n_rot, hp.rope_freq_base) {
                cs.push(c);
                cs.push(s);
            }
        }
        // spare rows past the positions: per-pass M-RoPE rows of image tokens
        cs.resize((rope_ctx + IMAGE_ROPE_ROWS) * hp.n_rot, 0.0);
        let rope = be.alloc_f32(&cs).map_err(dev)?;
        drop(cs);

        // ---- Announce total matrix bytes before loading so GPU allocations share slabs.
        let matrices: usize = g
            .tensors()
            .iter()
            .filter(|t| (t.ggml_type == ggml_type::PTQ1_0 || QFmt::from_ggml(t.ggml_type).is_some()) && t.name != "token_embd.weight")
            .filter(|t| !is_extra_block(&t.name, hp.n_layer))
            .map(|t| t.nbytes as usize)
            .sum();
        let matrices = matrices + if mtp_il.is_some() { draft::mtp_matrix_bytes(&g, &hp) + (64 << 10) } else { 0 };
        // Non-TP2 multi-GPU duplicates the second FFN half on the peer card; TP2 splits 50/50 with no duplicate.
        let matrices = if be.devices() > 1 && !use_tp2 { matrices + matrices / 4 } else { matrices };
        be.reserve_weights(matrices).ok(); // only a hint: without it each matrix is its own allocation

        let (tp2_state, layers, out_norm_view, embd, host_embd, embd_fold, signs, trunk_weights) = if use_tp2 {
            let (tp2_s, out_n, w) = tp2::load_tp2(&mut be, &g, &hp, &opts, state)?;
            (Some(tp2_s), Vec::new(), out_n, None, Some(te.clone()), None, HashMap::new(), w)
        } else {
            let kv = be.alloc((n_attn * 2 * opts.n_ctx * kv_row).max(4)).map_err(dev)?;

            // ---- small f32 tensors: one buffer. Two passes over the directory:
            // collect on the host, then upload once and hand out views.
            let mut p = Params::default();
            let mut signs = HashMap::new();
            if let Some(h) = &hp.hadamard {
                for (w, s) in &h.signs {
                    signs.insert(*w, p.push(s));
                }
            }
            struct Small {
                attn_norm: usize,
                post_norm: usize,
                /// gdn: conv, dt_bias, a, norm; attention: q_norm, k_norm
                mixer: [usize; 4],
            }
            let mut small = Vec::with_capacity(hp.n_layer);
            for il in 0..hp.n_layer {
                let n = |s: &str| format!("blk.{il}.{s}");
                let mixer = if hp.is_recurrent(il) {
                    [
                        p.tensor(&g, &n("ssm_conv1d.weight"), hp.ssm_d_conv * conv_dim)?,
                        p.tensor(&g, &n("ssm_dt.bias"), nv)?,
                        p.tensor(&g, &n("ssm_a"), nv)?,
                        p.tensor(&g, &n("ssm_norm.weight"), d)?,
                    ]
                } else {
                    [p.tensor(&g, &n("attn_q_norm.weight"), hd)?, p.tensor(&g, &n("attn_k_norm.weight"), hd)?, 0, 0]
                };
                small.push(Small { attn_norm: p.tensor(&g, &n("attn_norm.weight"), e)?, post_norm: p.tensor(&g, &n("post_attention_norm.weight"), e)?, mixer });
            }
            let out_norm = p.tensor(&g, "output_norm.weight", e)?;
            let params = be.alloc_f32(&p.data).map_err(dev)?;
            let pv = |off: usize| params.at_f32(off);
            let signs: HashMap<usize, View> = signs.into_iter().map(|(w, off)| (w, pv(off))).collect();
            let mut ld = Loader { be: &mut be, g: &g, hp: &hp, signs: signs.clone(), weights: p.data.len() * 4 };
            drop(p);

            // a block-quantised table is read on the host: a few rows per pass
            let (embd, host_embd) = if mtp_il.is_some() || !ptq {
                (None, Some(te.clone()))
            } else {
                let embd = ld.be.alloc(te.nbytes as usize).map_err(dev)?;
                ld.be.upload(embd.into(), g.tensor_bytes(te)).map_err(dev)?;
                ld.weights += te.nbytes as usize;
                (Some(embd), None)
            };
            let embd_fold = match &hp.hadamard {
                Some(h) if h.inverse_weight_names.contains("token_embd.weight") => ld.fold_of("token_embd.weight", e)?,
                _ => None,
            };
            if let Some(other) = hp.hadamard.as_ref().and_then(|h| h.inverse_weight_names.iter().find(|n| *n != "token_embd.weight")) {
                return unsupported(format!("prism.hadamard inverse weight '{other}'"));
            }

            // ---- dense alpha / beta: one buffer
            let dense_type = |t: &TensorInfo| -> Result<DType, ModelError> {
                match t.ggml_type {
                    ggml_type::F32 => Ok(DType::F32),
                    ggml_type::F16 => Ok(DType::F16),
                    ggml_type::BF16 => Ok(DType::BF16),
                    other => unsupported(format!("{}: weight type {}", t.name, decodrs_gguf::type_name(other))),
                }
            };
            let mut dense_bytes = 0usize;
            let mut dense_at = Vec::new();
            for il in (0..hp.n_layer).filter(|il| hp.is_recurrent(*il)) {
                for s in ["ssm_alpha.weight", "ssm_beta.weight"] {
                    let name = format!("blk.{il}.{s}");
                    let t = tensor(&g, &name)?;
                    if t.dims != [e as u64, nv as u64] {
                        return unsupported(format!("{name}: dims {:?}, expected [{e}, {nv}]", t.dims));
                    }
                    if QFmt::from_ggml(t.ggml_type).is_some() {
                        continue; // loaded with the layer's matrices (`gates_q`)
                    }
                    if ld.fold_of(&name, e)?.is_some() {
                        return unsupported(format!("{name}: Hadamard-folded dense weight"));
                    }
                    dense_at.push((t, dense_type(t)?, dense_bytes));
                    dense_bytes += (t.nbytes as usize).next_multiple_of(4);
                }
            }
            let dense = ld.be.alloc(dense_bytes.max(4)).map_err(dev)?;
            for (t, _, at) in &dense_at {
                ld.be.upload(dense.at(*at), g.tensor_bytes(t)).map_err(dev)?;
            }
            ld.weights += dense_bytes;
            let mut dense_iter = dense_at.iter().map(|(_, dt, at)| Dense { w: dense.at(*at), dtype: *dt });

            let mut layers = Vec::with_capacity(hp.n_layer);
            let (mut ig, mut ia) = (0usize, 0usize);
            for (il, sm) in small.iter().enumerate() {
                // a backend spanning several devices keeps a layer on one of them
                ld.be.place_hint(il, hp.n_layer + 1).map_err(dev)?;
                let n = |s: &str| format!("blk.{il}.{s}.weight");
                let mixer = if hp.is_recurrent(il) {
                    let base = ig * (conv_len + s_len);
                    ig += 1;
                    let out = ld.stack(&[n("ssm_out")], value_dim, &[e])?;
                    let grouped = out.fold.is_some() && hp.hadamard.as_ref().is_some_and(|h| h.gdn_v_grouped);
                    let gates_q = match QFmt::from_ggml(tensor(&g, &n("ssm_alpha"))?.ggml_type) {
                        Some(_) => Some(ld.stack(&[n("ssm_alpha"), n("ssm_beta")], e, &[nv, nv])?),
                        None => None,
                    };
                    let (alpha, beta) = match gates_q {
                        // placeholders: nothing reads them
                        Some(_) => (Dense { w: dense.at(0), dtype: DType::F32 }, Dense { w: dense.at(0), dtype: DType::F32 }),
                        None => (dense_iter.next().expect("one per gdn layer"), dense_iter.next().expect("one per gdn layer")),
                    };
                    let alpha_beta_stacked = gates_q.is_none() && alpha.dtype == beta.dtype && alpha.w.buf == beta.w.buf && beta.w.off == alpha.w.off + nv * e * alpha.dtype.size();
                    Mixer::Gdn(Box::new(GdnLayer {
                        qkvz: ld.stack(&[n("attn_qkv"), n("attn_gate")], e, &[conv_dim, value_dim])?,
                        alpha,
                        beta,
                        gates_q,
                        alpha_beta_stacked,
                        conv: pv(sm.mixer[0]),
                        dt_bias: pv(sm.mixer[1]),
                        a: pv(sm.mixer[2]),
                        norm: pv(sm.mixer[3]),
                        out,
                        grouped,
                        conv_state: state.at_f32(base),
                        s_state: state.at_f32(base + conv_len),
                    }))
                } else {
                    let base = ia * 2 * opts.n_ctx * kv_row;
                    ia += 1;
                    Mixer::Attn(Box::new(AttnLayer {
                        qkv: ld.stack(&[n("attn_q"), n("attn_k"), n("attn_v")], e, &[2 * attn_w, kv_w, kv_w])?,
                        out: ld.stack(&[n("attn_output")], attn_w, &[e])?,
                        q_norm: pv(sm.mixer[0]),
                        k_norm: pv(sm.mixer[1]),
                        k_cache: kv.at(base),
                        v_cache: kv.at(base + opts.n_ctx * kv_row),
                    }))
                };
                let split = if ld.be.devices() > 1 { ld.ffn_split(il, &n("ffn_gate"), &n("ffn_up"), &n("ffn_down"), e, n_ff)? } else { None };
                let (gate_up, down, half) = match split {
                    Some((gu, dn, half)) => (gu, dn, Some(half)),
                    None => (ld.gate_up(n("ffn_gate"), n("ffn_up"), e, n_ff)?, ld.stack(&[n("ffn_down")], n_ff, &[e])?, None),
                };
                layers.push(Layer { attn_norm: pv(sm.attn_norm), post_norm: pv(sm.post_norm), mixer, gate_up, down, half });
            }
            let w = ld.weights;
            (None, layers, pv(out_norm), embd, host_embd, embd_fold, signs, w)
        };

        let mut ld = Loader { be: &mut be, g: &g, hp: &hp, signs, weights: trunk_weights };
        // llama.cpp ties the head to the embedding table when output.weight
        // is absent; that table is latent here, so refuse rather than guess.
        if use_tp2 {
            ld.be.place_device(1).map_err(dev)?;
        } else {
            ld.be.place_hint(hp.n_layer, hp.n_layer + 1).map_err(dev)?;
        }
        // no output.weight: llama.cpp ties the head to the embedding table.
        // A block-quantised table is plain rows and serves as is; a PTQ1_0
        // one is latent (Hadamard-folded the other way), so that is refused.
        let out_t = match (g.tensor("output.weight"), QFmt::from_ggml(te.ggml_type)) {
            (None, Some(_)) if te.dims == [e as u64, hp.n_vocab as u64] => te,
            _ => tensor(&g, "output.weight")?,
        };
        let split_lm = ld.be.devices() > 1
            && ld.be.replicas() == 1
            && !ptq
            && hp.n_vocab >= 64
            && !std::env::var("DECODRS_LM_HEAD_SPLIT").is_ok_and(|v| v == "0")
            && out_t.dims == [e as u64, hp.n_vocab as u64]
            && ld.fold_of(&out_t.name, e)?.is_none();
        let output = if let (true, Some(fmt)) = (split_lm, QFmt::from_ggml(out_t.ggml_type)) {
            if e.is_multiple_of(fmt.col_multiple()) {
                let rows_a = (hp.n_vocab / 2) & !31;
                let rows_b = hp.n_vocab - rows_a;
                let row_bytes = fmt.mat_bytes(1, e, 1);
                let raw = g.tensor_bytes(out_t);
                let wa = ld.be.load_qmat(fmt, &raw[..rows_a * row_bytes], rows_a, e, 1, None).map_err(dev)?;
                if use_tp2 {
                    ld.be.place_device(0).map_err(dev)?;
                } else {
                    ld.be.place_other().map_err(dev)?;
                }
                let wb = ld.be.load_qmat(fmt, &raw[rows_a * row_bytes..], rows_b, e, 1, None).map_err(dev)?;
                if use_tp2 {
                    ld.be.place_device(1).map_err(dev)?;
                } else {
                    ld.be.place_hint(hp.n_layer, hp.n_layer + 1).map_err(dev)?;
                }
                ld.weights += out_t.nbytes as usize;
                Stack { mat: StackW::Split([wa, wb]), fold: None }
            } else {
                ld.stack(&[out_t.name.clone()], e, &[hp.n_vocab])?
            }
        } else if out_t.name == "token_embd.weight" {
            ld.stack_q(&["token_embd.weight".to_string()], &[te], e)?
        } else {
            ld.stack(&["output.weight".to_string()], e, &[hp.n_vocab])?
        };
        let mut weights = ld.weights;
        // the legacy decode and wide passes are written for PTQ1_0 weights;
        // block-quantised trunks with an MTP head use the general pass (`KSpec`).
        let ptq = ptq && tp2_state.is_none() && output.is_ptq() && layers.iter().all(|l| l.is_ptq());
        let mtp = match mtp_il {
            Some(il) => {
                let (m, w) = draft::Mtp::load(&mut be, &g, &hp, il, opts.n_ctx, ptq, use_tp2)?;
                weights += w;
                Some(m)
            }
            None => None,
        };
        let mut dec = draft::Decode::new(&mut be, &hp).map_err(dev)?;
        dec.enabled = ptq;
        let kspec = if !ptq && mtp.is_some() { Some(draft::KSpec::new(&mut be, &hp).map_err(dev)?) } else { None };
        // the wide pass writes both gates of a token with one launch
        let stacked = layers.iter().all(|l| match &l.mixer {
            Mixer::Gdn(g) => g.alpha_beta_stacked,
            Mixer::Attn(_) => true,
        });
        let wide = if opts.wide && mtp.is_some() && stacked && ptq { Some(wide::Wide::new(&mut be, &hp, plan.state).map_err(dev)?) } else { None };

        be.sync().map_err(dev)?;
        let (free_after, _) = be.mem_info().map_err(dev)?;
        let report = LoadReport { seconds: t0.elapsed().as_secs_f64(), free_before, free_after, weights };
        Ok(GpuModel {
            be,
            hp,
            opts,
            plan,
            report,
            gguf: g,
            embd,
            host_embd,
            embd_fold,
            layers,
            out_norm: out_norm_view,
            output,
            rope,
            rope_ctx,
            state,
            slots,
            n_past: 0,
            history: Vec::new(),
            snapshots: HashMap::new(),
            next_snapshot: 1,
            poisoned: false,
            prof: None,
            chunk_capacity,
            dec,
            mtp,
            wide,
            ptq,
            kspec,
            tp2: tp2_state,
            rope_off: 0,
            cs_override: None,
            embd_ready: false,
        })
    }

    pub fn hparams(&self) -> &Hparams {
        &self.hp
    }

    /// Most tokens one pass takes ([`GpuOptions::chunk`] at load).
    pub fn chunk_capacity(&self) -> usize {
        self.chunk_capacity
    }

    /// Every matrix is PTQ1_0. Otherwise (block-quantised weights) only the
    /// general pass is built: no decode pass, drafts, wide or batched passes.
    pub fn is_ptq(&self) -> bool {
        self.ptq
    }
    pub fn options(&self) -> &GpuOptions {
        &self.opts
    }
    /// The memory plan this model was sized with.
    pub fn mem_plan(&self) -> &MemPlan {
        &self.plan
    }
    /// Device bytes per context token (KV rows + RoPE table entry).
    pub fn bytes_per_ctx_token(&self) -> usize {
        self.plan.per_ctx_token
    }
    /// Device bytes one snapshot takes.
    pub fn bytes_per_snapshot(&self) -> usize {
        self.plan.per_snapshot()
    }
    pub fn load_report(&self) -> &LoadReport {
        &self.report
    }
    /// The backend (for `mem_info`, backend-specific statistics, ...).
    pub fn backend(&self) -> &B {
        &self.be
    }
    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.be
    }
    /// Change the number of tokens per pass (at most the `chunk` the model
    /// was loaded with, which sized the activation arena).
    pub fn set_chunk(&mut self, chunk: usize) -> Result<(), String> {
        if chunk == 0 || chunk > self.chunk_capacity {
            return Err(format!("chunk must be in 1..={}", self.chunk_capacity));
        }
        self.opts.chunk = chunk;
        Ok(())
    }
    /// Number of live snapshots.
    pub fn n_snapshots(&self) -> usize {
        self.snapshots.len()
    }

    /// Start (`true`) or stop per-op timing. While on, every backend op is
    /// followed by a `sync`, so passes run slower; the times are per op in
    /// isolation. Starting clears earlier measurements.
    pub fn set_profiling(&mut self, on: bool) {
        self.prof = on.then(Profile::default);
    }
    /// Per-op times accumulated since [`set_profiling`](Self::set_profiling).
    pub fn profile(&self) -> Option<&Profile> {
        self.prof.as_ref()
    }

    /// [`Forward::eval`], reporting intermediate activations to `trace` with
    /// the names of [`crate::CpuModel::eval_traced`] (see the crate docs,
    /// "Trace points"). Differences: `conv_output_raw` is not reported (the
    /// device op fuses conv and SiLU), `q_conv_predelta`/`k_conv_predelta`
    /// are computed by a separate L2-norm op for the trace (the recurrence
    /// kernel normalises internally), and the callback runs once per
    /// internal chunk, so `n_tokens` is at most [`GpuOptions::chunk`].
    pub fn eval_traced(&mut self, tokens: &[u32], trace: &mut dyn FnMut(TraceItem<'_>)) -> Result<Vec<f32>, String> {
        self.eval_impl(tokens, Some(trace))
    }

    fn eval_impl(&mut self, tokens: &[u32], trace: Option<&mut (dyn FnMut(TraceItem<'_>) + '_)>) -> Result<Vec<f32>, String> {
        match self.eval_impl_k(tokens, trace, 0)? {
            Logits::Dense(l) => Ok(l),
            Logits::Sparse(_) => unreachable!("k = 0 asks for every logit"),
        }
    }

    /// `k`: the caller needs the `k` best logits only (0 = all); honoured by
    /// the decode pass, a general pass returns them all.
    fn eval_impl_k(&mut self, tokens: &[u32], mut trace: Option<&mut (dyn FnMut(TraceItem<'_>) + '_)>, k: usize) -> Result<Logits, String> {
        if tokens.is_empty() {
            return Err("eval needs at least one token".into());
        }
        if self.poisoned {
            return Err("a device error interrupted an earlier eval; reset() or restore() first".into());
        }
        if self.logical_n_past() + tokens.len() > self.opts.n_ctx {
            return Err(format!("context overflow: {} tokens at position {} exceed n_ctx {}", tokens.len(), self.logical_n_past(), self.opts.n_ctx));
        }
        if let Some(bad) = tokens.iter().find(|t| **t as usize >= self.hp.n_vocab) {
            return Err(format!("token id {bad} out of range (n_vocab {})", self.hp.n_vocab));
        }
        // Decode: one or two tokens take the decode pass (same results; it is
        // the pass draft-and-verify decoding is built on, see `draft`).
        if self.dec.enabled && tokens.len() <= 2 && trace.is_none() {
            return self.eval_decode(tokens, k);
        }
        // A general pass starts from a state at rest (no pending or unfolded draft).
        if let Err(e) = self.flush() {
            self.poisoned = true;
            return Err(e.to_string());
        }
        // Rows n_past.. of the KV cache are about to be rewritten: snapshots
        // above n_past survive only if they were taken with these very tokens.
        self.check_snapshots(tokens);
        let n_chunks = tokens.len().div_ceil(self.opts.chunk);
        for (i, chunk) in tokens.chunks(self.opts.chunk).enumerate() {
            let last = i + 1 == n_chunks;
            let r = self.forward(chunk, last as usize, 0, trace.as_deref_mut()).and_then(|_| self.mtp_after_chunk(chunk, self.n_past));
            if let Err(e) = r {
                self.poisoned = true;
                return Err(e.to_string());
            }
            self.n_past += chunk.len();
            self.history.extend_from_slice(chunk);
        }
        if let Some(tr) = trace {
            let logits = match self.download_logits_row(self.slots.logits, 1, 0, 0)? {
                Logits::Dense(v) => v,
                Logits::Sparse(_) => unreachable!("k = 0 asks for every logit"),
            };
            tr(TraceItem { layer: None, name: "result_output", n_tokens: 1, data: &logits });
            return Ok(Logits::Dense(logits));
        }
        self.download_logits_row(self.slots.logits, 1, 0, k)
    }

    /// One pass of `tokens.len() <= chunk` tokens at positions `n_past..`.
    /// Queues everything; with `want_logits` the last token's logits end up
    /// in `slots.logits`.
    /// `logit_rows`: the logits of that many last tokens end up in
    /// `slots.logits` (at most [`MAX_LOGIT_ROWS`]). `spec`: the last `spec`
    /// tokens are speculative: they are evaluated (and their keys and values
    /// stored) but the recurrent state is left as it is after the others
    /// (their recurrence runs on `spec_state`, which must then be allocated).
    fn forward(&mut self, tokens: &[u32], logit_rows: usize, spec: usize, trace: Option<&mut (dyn FnMut(TraceItem<'_>) + '_)>) -> DevResult<()> {
        if self.tp2.is_some() {
            return self.forward_tp2(tokens, logit_rows, spec, trace);
        }
        self.touch_state();
        self.be.set_pass_replay_paused(tokens.len() > 16)?;
        debug_assert!(logit_rows <= MAX_LOGIT_ROWS.min(tokens.len()) && spec < tokens.len());
        let GpuModel { be, hp, layers, slots: s, prof, embd, host_embd, gguf, embd_fold, rope, out_norm, output, n_past, mtp, rope_off, cs_override, embd_ready, .. } = self;
        let embd_ready = std::mem::take(embd_ready);
        let nc = tokens.len() - spec;
        let n = tokens.len();
        let p0 = *n_past;
        let e = hp.n_embd;
        let n_ff = hp.n_ff;
        let eps = hp.f_norm_rms_eps;
        let (conv_dim, key_dim, value_dim) = (hp.gdn_conv_dim(), hp.gdn_key_dim(), hp.gdn_value_dim());
        let (d, nk, nv) = (hp.gdn_head_dim(), hp.gdn_k_heads(), hp.gdn_v_heads());
        let (attn_w, kv_w, hd, nh, nkv) = (hp.n_embd_attn(), hp.n_embd_kv(), hp.n_embd_head_k, hp.n_head, hp.n_head_kv);
        // text continues at the rope position (n_past + rope_off); an image pass brings its own table
        let cs = match cs_override.take() {
            Some(v) => v,
            None => rope.at_f32((p0 as i64 + *rope_off) as usize * hp.n_rot),
        };
        let mut r = Run { be, prof: prof.as_mut(), trace, n };
        if let Some(p) = r.prof.as_deref_mut() {
            r.be.sync()?;
            p.last = Some(Instant::now());
        }
        macro_rules! op {
            ($name:literal, $call:ident ( $($arg:expr),* $(,)? )) => {{
                r.be.$call($($arg),*)?;
                r.tick($name)?;
            }};
        }

        if !embd_ready {
            Self::embed_tokens(r.be, *embd, host_embd.as_ref(), gguf, e, tokens, s.x)?;
        }
        r.tick("embed")?;
        if let Some(f) = embd_fold {
            // latent row z -> signs * (H z)
            op!("hadamard", hadamard(s.x, s.x, n, e, f.block, f.signs, true));
        }
        r.emit(None, "input_embed", s.x, e)?;

        // Without a trace sink the glue between the linears runs as fused
        // backend ops (same math, fewer launches). A trace needs the
        // intermediate values those skip, so it runs the primitive sequence.
        let fused = r.trace.is_none();

        for (il, layer) in layers.iter().enumerate() {
            let l = Some(il);

            // ---- token mixer
            match &layer.mixer {
                Mixer::Gdn(g) => {
                    let (qkv, z, cv, go, rg) = (s.a0, s.a1, s.a2, s.a3, s.a4);
                    let (al, be_) = (s.a5, s.a5.add_f32(n * nv));
                    // alpha / beta read the plain normed activation
                    let xin = r.norm_fold(s.x, s.h, s.xh, true, e, layer.attn_norm, eps, g.qkvz.fold)?;
                    r.emit(l, "attn_norm", s.h, e)?;
                    if let (None, StackW::Q(qkvz), Some(StackW::Q(gq))) = (g.qkvz.fold, &g.qkvz.mat, g.gates_q.as_ref().map(|s| &s.mat)) {
                        // All four projections read plain `s.h`: one `linear_q_many` shares
                        // a single `q8_act` (and fuses alpha/beta into the qkv+gate wave when Mv).
                        let ops = [
                            QLinear { w: qkvz[0], x: xin, y: qkv },
                            QLinear { w: qkvz[1], x: xin, y: z },
                            QLinear { w: gq[0], x: xin, y: al },
                            QLinear { w: gq[1], x: xin, y: be_ },
                        ];
                        r.be.linear_q_many(&ops, n)?;
                        r.tick("linear gdn qkv+gate+ab")?;
                        r.emit(l, "linear_attn_qkv_mixed", qkv, conv_dim)?;
                        r.emit(l, "z", z, value_dim)?;
                    } else {
                        g.qkvz.split(r.be, xin, &[(conv_dim, qkv), (value_dim, z)], n)?;
                        r.tick("linear gdn qkv+gate")?;
                        r.emit(l, "linear_attn_qkv_mixed", qkv, conv_dim)?;
                        r.emit(l, "z", z, value_dim)?;
                        if let Some(gq) = &g.gates_q {
                            gq.split(r.be, s.h, &[(nv, al), (nv, be_)], n)?;
                            r.tick("linear alpha+beta")?;
                        } else if n == 1 && g.alpha_beta_stacked {
                            // one launch: rows [alpha | beta] -> [al | be_]
                            op!("linear_dense", linear_dense(g.alpha.w, g.alpha.dtype, 2 * nv, e, s.h, al, 1));
                        } else {
                            op!("linear_dense", linear_dense(g.beta.w, g.beta.dtype, nv, e, s.h, be_, n));
                            op!("linear_dense", linear_dense(g.alpha.w, g.alpha.dtype, nv, e, s.h, al, n));
                        }
                    }
                    r.emit(l, "beta", be_, nv)?;
                    r.emit(l, "alpha", al, nv)?;
                    if spec > 0 {
                        op!("conv_silu", conv_silu_spec(None, qkv, g.conv_state, g.conv, cv, n, conv_dim, hp.ssm_d_conv, nc));
                    } else {
                        op!("conv_silu", conv_silu(qkv, g.conv_state, g.conv, cv, nc, conv_dim, hp.ssm_d_conv));
                    }
                    if r.trace.is_some() {
                        let y = r.be.download_f32(cv, n * conv_dim)?;
                        r.emit_host(l, "conv_output_silu", &y);
                        // trace only: the recurrence kernel L2-normalises q and k itself
                        for (name, off) in [("q_conv_predelta", 0), ("k_conv_predelta", key_dim)] {
                            for t in 0..n {
                                r.be.norm(NormKind::L2, cv.add_f32(t * conv_dim + off), d, rg.add_f32(t * key_dim), nk, d, None, eps)?;
                            }
                            r.emit(l, name, rg, key_dim)?;
                        }
                        let v: Vec<f32> = y.chunks_exact(conv_dim).flat_map(|row| row[2 * key_dim..].iter().copied()).collect();
                        r.emit_host(l, "v_conv_predelta", &v);
                    }
                    if spec > 0 {
                        op!(
                            "gdn_delta",
                            gdn_delta_keep(&GdnArgs { qkv: cv, alpha: al, beta: be_, dt_bias: g.dt_bias, a: g.a, state: g.s_state, out: go, n_tok: n, hk: nk, hv: nv, s: d, eps }, nc)
                        );
                    } else {
                        op!(
                            "gdn_delta",
                            gdn_delta(&GdnArgs { qkv: cv, alpha: al, beta: be_, dt_bias: g.dt_bias, a: g.a, state: g.s_state, out: go, n_tok: nc, hk: nk, hv: nv, s: d, eps })
                        );
                    }
                    r.emit(l, "gdn_output", go, value_dim)?;
                    let regroup = g.grouped.then_some((d, nk, nv / nk));
                    let xin = match g.out.fold {
                        Some(f) if fused => {
                            // gated RMS norm, regroup and fold in one launch
                            op!("gated_fold", gated_fold(go, Some(z), rg, n, value_dim, f.block, f.signs, Some((g.norm, d, eps)), regroup));
                            rg
                        }
                        fold => {
                            op!("norm heads", norm(NormKind::Rms, go, d, go, n * nv, d, Some(g.norm), eps));
                            op!("silu_mul", silu_mul(z, go, go, n * value_dim));
                            r.emit(l, "final_output", go, value_dim)?;
                            let mut xin = go;
                            if let Some((hd, k, rep)) = regroup {
                                op!("regroup_heads", regroup_heads(go, rg, n, hd, k, rep));
                                xin = rg;
                            }
                            r.fold(fold, xin, rg, value_dim)?
                        }
                    };
                    r.residual(&g.out, xin, s.x, s.t, fused, "linear ssm_out", l, "linear_attn_out", e)?;
                }
                Mixer::Attn(a) => {
                    let (qf, k, qn, ao, kn, v) = (s.a0, s.a1, s.a2, s.a3, s.a4, s.a5);
                    let xin = r.norm_fold(s.x, s.h, s.xh, false, e, layer.attn_norm, eps, a.qkv.fold)?;
                    r.emit(l, "attn_norm", s.h, e)?;
                    a.qkv.split(r.be, xin, &[(2 * attn_w, qf), (kv_w, k), (kv_w, v)], n)?;
                    r.tick("linear attn q+k+v")?;
                    r.emit(l, "Qcur_full", qf, 2 * attn_w)?;
                    let row = p0 * kv_w * 2;
                    let (k_row, v_row) = (View { buf: a.k_cache.buf, off: a.k_cache.off + row }, View { buf: a.v_cache.buf, off: a.v_cache.off + row });
                    if fused {
                        let prep = AttnPrep { qf, k, v, qn, kn, k_row, v_row, q_norm: a.q_norm, k_norm: a.k_norm, cs, n_tok: n, n_head: nh, n_head_kv: nkv, hd, n_rot: hp.n_rot, eps };
                        op!("attn prep", attn_prep(&prep));
                    } else {
                        // attn_q emits, per head, [query(hd) | gate(hd)]
                        op!("norm heads", norm(NormKind::Rms, qf, 2 * hd, qn, n * nh, hd, Some(a.q_norm), eps));
                        r.emit(l, "Qcur_normed", qn, attn_w)?;
                        op!("norm heads", norm(NormKind::Rms, k, hd, kn, n * nkv, hd, Some(a.k_norm), eps));
                        r.emit(l, "Kcur_normed", kn, kv_w)?;
                        op!("rope", rope(qn, cs, n, nh, hd, hp.n_rot));
                        op!("rope", rope(kn, cs, n, nkv, hd, hp.n_rot));
                        r.emit(l, "Qcur", qn, attn_w)?;
                        r.emit(l, "Kcur", kn, kv_w)?;
                        r.emit(l, "Vcur", v, kv_w)?;
                        // append to the cache at rows p0..p0+n
                        op!("store_f16", store_f16(kn, k_row, n * kv_w));
                        op!("store_f16", store_f16(v, v_row, n * kv_w));
                    }
                    op!(
                        "attention",
                        attention(&AttnArgs { q: qn, k_cache: a.k_cache, v_cache: a.v_cache, out: ao, n_tok: n, n_kv: p0 + n, n_head: nh, n_head_kv: nkv, hd, scale: 1.0 / (hd as f32).sqrt() })
                    );
                    r.emit(l, "attn_pregate", ao, attn_w)?;
                    op!("sigmoid_mul", sigmoid_mul(qf.add_f32(hd), 2 * hd, ao, ao, n * nh, hd));
                    r.emit(l, "attn_gated", ao, attn_w)?;
                    let xin = r.fold(a.out.fold, ao, ao, attn_w)?;
                    r.residual(&a.out, xin, s.x, s.t, fused, "linear attn_out", l, "attn_output", e)?;
                }
            }
            r.emit(l, "attn_residual", s.x, e)?;

            // ---- feed-forward: down(silu(gate(h)) * up(h))
            let xin = r.norm_fold(s.x, s.h, s.xh, false, e, layer.post_norm, eps, layer.gate_up.fold)?;
            r.emit(l, "attn_post_norm", s.h, e)?;
            if let (Some(hf), StackW::Glu(wa), StackW::Q(da)) = (&layer.half, &layer.gate_up.mat, &layer.down.mat) {
                // hidden width in two halves: x = (W_a act_a + x) + W_b act_b,
                // the second half on the other device for short passes
                ffn_parts(r.be, hf, wa, &da[0], xin, s.x, [s.up, s.gate], [s.t, s.xh], n, e)?;
                r.tick("linear ffn (two parts)")?;
                r.emit(l, "l_out", s.x, e)?;
                continue;
            }
            if let StackW::Glu(w) = &layer.gate_up.mat {
                // silu(gate) * up straight out of the product
                r.be.linear_q_glu(w, xin, s.up, n)?;
                r.tick("linear ffn gate+up+silu")?;
                r.emit(l, "ffn_swiglu", s.up, n_ff)?;
                r.residual(&layer.down, s.up, s.x, s.t, fused, "linear ffn_down", l, "ffn_out", e)?;
                r.emit(l, "l_out", s.x, e)?;
                continue;
            }
            layer.gate_up.split(r.be, xin, &[(n_ff, s.gate), (n_ff, s.up)], n)?;
            r.tick("linear ffn gate+up")?;
            let xin = match layer.down.fold {
                Some(f) if fused => {
                    op!("gated_fold", gated_fold(s.up, Some(s.gate), s.up, n, n_ff, f.block, f.signs, None, None));
                    s.up
                }
                fold => {
                    op!("silu_mul", silu_mul(s.gate, s.up, s.up, n * n_ff));
                    r.emit(l, "ffn_swiglu", s.up, n_ff)?;
                    r.fold(fold, s.up, s.up, n_ff)?
                }
            };
            r.residual(&layer.down, xin, s.x, s.t, fused, "linear ffn_down", l, "ffn_out", e)?;
            r.emit(l, "l_out", s.x, e)?;
        }

        // ---- head: only the last token's logits are needed
        if r.trace.is_some() {
            op!("norm", norm(NormKind::Rms, s.x, e, s.h, n, e, Some(*out_norm), eps));
            r.emit(None, "result_norm", s.h, e)?;
        }
        if logit_rows > 0 {
            let r_n = r.n;
            r.n = logit_rows;
            let last = (n - logit_rows) * e;
            let xin = if r.trace.is_some() {
                r.fold(output.fold, s.h.add_f32(last), s.xh, e)?
            } else {
                r.norm_fold(s.x.add_f32(last), s.h, s.xh, mtp.is_some(), e, *out_norm, eps, output.fold)?
            };
            r.n = r_n;
            output.apply(r.be, xin, s.logits, logit_rows)?;
            r.tick("linear lm_head")?;
        }
        Ok(())
    }

    /// One general pass of `tokens` (at most a chunk) with the checks and
    /// bookkeeping of `eval`: `spec` trailing speculative tokens (not
    /// committed: `n_past` advances by the others), the logits of the last
    /// `logit_rows` tokens left in `slots.logits`.
    fn pass(&mut self, tokens: &[u32], logit_rows: usize, spec: usize) -> Result<(), String> {
        if tokens.is_empty() || tokens.len() > self.chunk_capacity {
            return Err(format!("a pass takes 1..={} tokens, not {}", self.chunk_capacity, tokens.len()));
        }
        if self.poisoned {
            return Err("a device error interrupted an earlier eval; reset() or restore() first".into());
        }
        if self.logical_n_past() + tokens.len() > self.opts.n_ctx {
            return Err(format!("context overflow: {} tokens at position {} exceed n_ctx {}", tokens.len(), self.logical_n_past(), self.opts.n_ctx));
        }
        if let Some(bad) = tokens.iter().find(|t| **t as usize >= self.hp.n_vocab).filter(|_| !self.embd_ready) {
            return Err(format!("token id {bad} out of range (n_vocab {})", self.hp.n_vocab));
        }
        let r = self.flush().and_then(|_| {
            self.check_snapshots(&tokens[..tokens.len() - spec]);
            self.forward(tokens, logit_rows, spec, None)
        });
        if let Err(e) = r {
            self.poisoned = true;
            return Err(e.to_string());
        }
        let nc = tokens.len() - spec;
        self.n_past += nc;
        self.history.extend_from_slice(&tokens[..nc]);
        Ok(())
    }

    /// Draft verification: evaluate `pre` (tokens already accepted whose
    /// recurrent update is still owed), `token`, and speculatively `drafts`
    /// after it, in one pass. Commits `pre` and `token` (`n_past` advances by
    /// `pre.len() + 1`); the drafts leave the recurrent state alone, so an
    /// accepted draft is passed as `pre` of the next call. Returns the logits
    /// after `token` and after each draft (the `k` best, 0 = all), exactly as
    /// evaluating them one by one would give them.
    pub fn eval_spec(&mut self, pre: &[u32], token: u32, drafts: &[u32], k: usize) -> Result<Vec<Logits>, String> {
        let rows = 1 + drafts.len();
        if rows > MAX_LOGIT_ROWS {
            return Err(format!("at most {} drafts per pass", MAX_LOGIT_ROWS - 1));
        }
        let tokens: Vec<u32> = pre.iter().copied().chain(std::iter::once(token)).chain(drafts.iter().copied()).collect();
        self.pass(&tokens, rows, drafts.len())?;
        let ks = vec![k; rows];
        self.download_logits_rows(self.slots.logits, rows, &ks)
    }

    /// Evaluate an encoded image ([`crate::vision`]) at positions `n_past..`:
    /// its embeddings take the place of token embeddings, image token `i`
    /// gets the M-RoPE position `(p0, p0 + i / nx, p0 + i % nx)` (`p0` the
    /// rope position of the first one) and the text after it continues at
    /// `p0 + max(nx, ny)`. `ids` (one per image token, any values, e.g.
    /// placeholders outside the vocabulary) stand for the image in the
    /// history the snapshots are checked against. With `want_logits`,
    /// returns the logits after the last image token.
    pub fn eval_image(&mut self, img: &crate::vision::ImageEmbd, ids: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>, String> {
        self.eval_image_rows(img, 0, ids, want_logits)
    }

    /// [`GpuModel::eval_image`] of image tokens `i0 .. i0 + ids.len()` only
    /// (an image split over passes): tokens `0 .. i0` must be the last ones
    /// evaluated; the rope position moves on after the last token.
    pub fn eval_image_rows(&mut self, img: &crate::vision::ImageEmbd, i0: usize, ids: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>, String> {
        let n_all = img.n_tokens();
        if i0 + ids.len() > n_all || img.data.len() != n_all * img.n_embd || i0 > self.n_past {
            return Err(format!("eval_image: rows {i0}..{} of an image of {n_all} tokens ({} values)", i0 + ids.len(), img.data.len()));
        }
        let n = ids.len();
        if img.n_embd != self.hp.n_embd {
            return Err(format!("image embeddings of width {} for a model of width {} (wrong mmproj?)", img.n_embd, self.hp.n_embd));
        }
        if n == 0 {
            return Ok(None);
        }
        let (e, n_rot) = (self.hp.n_embd, self.hp.n_rot);
        // rope position of image token 0 (tokens 0..i0 are already in)
        let p0 = (self.n_past as i64 - i0 as i64 + self.rope_off) as usize;
        let cap = self.chunk_capacity;
        let cs_buf = self.be.alloc(cap * n_rot * 4).map_err(|e| e.to_string())?;
        let mut r = Ok(());
        for c0 in (0..n).step_by(cap) {
            let c1 = (c0 + cap).min(n);
            let mut cs = Vec::with_capacity((c1 - c0) * n_rot);
            for i in i0 + c0..i0 + c1 {
                for (c, s) in crate::ops::mrope_table(p0, p0 + i / img.nx, p0 + i % img.nx, n_rot, self.hp.rope_freq_base, self.hp.rope_sections) {
                    cs.push(c);
                    cs.push(s);
                }
            }
            r = self.be.upload_f32(self.slots.x, &img.data[(i0 + c0) * e..(i0 + c1) * e]).and_then(|_| self.be.upload_f32(cs_buf.into(), &cs)).map_err(|e| e.to_string());
            if r.is_err() {
                self.poisoned = true;
                break;
            }
            self.cs_override = Some(cs_buf.into());
            self.embd_ready = true;
            r = self.pass(&ids[c0..c1], (c1 == n && want_logits) as usize, 0);
            self.cs_override = None;
            self.embd_ready = false;
            if r.is_err() {
                break;
            }
        }
        self.be.free(cs_buf).ok();
        r?;
        if i0 + n == n_all {
            self.rope_off += img.nx.max(img.ny) as i64 - n_all as i64;
        }
        if !want_logits {
            return Ok(None);
        }
        let mut logits = vec![0f32; self.hp.n_vocab];
        self.be.download(self.slots.logits, decodrs_gpu::host::f32_bytes_mut(&mut logits)).map_err(|e| e.to_string())?;
        Ok(Some(logits))
    }

    /// Evaluate `tokens` (at most a chunk) and return the most likely next
    /// token, without copying the logits to the host (a draft model's step).
    pub fn eval_argmax(&mut self, tokens: &[u32]) -> Result<u32, String> {
        self.pass(tokens, 1, 0)?;
        self.argmax_logits(self.slots.logits).map_err(|e| {
            self.poisoned = true;
            e.to_string()
        })
    }

    /// `(rows_a, rows_b)` when the LM head is row-split across two devices.
    pub(super) fn output_split_rows(&self) -> Option<(usize, usize)> {
        match &self.output.mat {
            StackW::Split([wa, wb]) => Some((wa.rows, wb.rows)),
            _ => None,
        }
    }

    /// Argmax of a 1-row logits buffer produced by `output.apply(..., 1)`.
    /// When `output` is split across two GPUs, runs `top_candidates(..., 1)` on
    /// each half locally (zero cross-device logits copy) and picks the winner.
    pub(super) fn argmax_logits(&mut self, base: View) -> DevResult<u32> {
        let Some((ra, rb)) = self.output_split_rows() else {
            return self.be.argmax(base, self.hp.n_vocab);
        };
        let ca = self.be.top_candidates(base, ra, 1)?;
        let cb = self.be.top_candidates(base.add_f32(ra), rb, 1)?;
        let (ia, va) = ca[0];
        let (ib, vb) = cb[0];
        if vb > va || (va.is_nan() && !vb.is_nan()) {
            Ok(ib + ra as u32)
        } else {
            Ok(ia)
        }
    }

    /// Download row `row` (of `n_rows` written by `output.apply(..., n_rows)`):
    /// all logits (`k == 0`) or a superset of the `k` best picked on the device.
    pub(super) fn download_logits_row(&mut self, base: View, n_rows: usize, row: usize, k: usize) -> Result<Logits, String> {
        let Some((ra, rb)) = self.output_split_rows() else {
            return self.download_logits_at(base.add_f32(row * self.hp.n_vocab), k);
        };
        let n = self.hp.n_vocab;
        let va = base.add_f32(row * ra);
        let vb = base.add_f32(n_rows * ra + row * rb);
        let r = if k == 0 || k >= n {
            let mut logits = vec![0f32; n];
            self.be
                .download(va, decodrs_gpu::host::f32_bytes_mut(&mut logits[..ra]))
                .and_then(|_| self.be.download(vb, decodrs_gpu::host::f32_bytes_mut(&mut logits[ra..])))
                .map(|_| Logits::Dense(logits))
        } else {
            self.be.top_candidates(va, ra, k).and_then(|mut ca| {
                let cb = self.be.top_candidates(vb, rb, k)?;
                ca.extend(cb.into_iter().map(|(id, val)| (id + ra as u32, val)));
                Ok(Logits::Sparse(ca))
            })
        };
        if let Some(p) = self.prof.as_mut() {
            p.add("download logits");
        }
        r.map_err(|e| {
            self.poisoned = true;
            e.to_string()
        })
    }

    /// Download `ks.len()` rows written by `output.apply(..., n_rows)`.
    pub(super) fn download_logits_rows(&mut self, base: View, n_rows: usize, ks: &[usize]) -> Result<Vec<Logits>, String> {
        if ks.is_empty() {
            return Ok(Vec::new());
        }
        let n_vocab = self.hp.n_vocab;
        if let Some((ra, rb)) = self.output_split_rows() {
            let vb_base = base.add_f32(n_rows * ra);
            if ks.iter().all(|k| *k > 0 && *k < n_vocab) {
                let k = *ks.iter().max().unwrap();
                let a = self.be.top_candidates_rows(base, ra, k, ks.len()).map_err(|e| e.to_string())?;
                let b = self.be.top_candidates_rows(vb_base, rb, k, ks.len()).map_err(|e| e.to_string())?;
                return Ok(a
                    .into_iter()
                    .zip(b)
                    .map(|(mut ca, cb)| {
                        ca.extend(cb.into_iter().map(|(id, val)| (id + ra as u32, val)));
                        Logits::Sparse(ca)
                    })
                    .collect());
            }
            return (0..ks.len()).map(|j| self.download_logits_row(base, n_rows, j, ks[j])).collect();
        }
        if ks.iter().all(|k| *k > 0 && *k < n_vocab) {
            let k = *ks.iter().max().unwrap();
            return self
                .be
                .top_candidates_rows(base, n_vocab, k, ks.len())
                .map(|v| v.into_iter().map(Logits::Sparse).collect())
                .map_err(|e| e.to_string());
        }
        (0..ks.len()).map(|j| self.download_logits_at(base.add_f32(j * n_vocab), ks[j])).collect()
    }

    /// The recurrent state is about to change outside the wide pass.
    fn touch_state(&mut self) {
        if let Some(w) = self.wide.as_mut() {
            w.stale1 = true;
        }
    }

    fn zero_state(&mut self) -> DevResult<()> {
        self.be.zero(self.state.into(), self.plan.state)
    }
}

/// One pass: the backend plus the optional profiler and trace sink.
struct Run<'a, 't, B: Backend> {
    be: &'a mut B,
    prof: Option<&'a mut Profile>,
    trace: Option<&'a mut (dyn FnMut(TraceItem<'_>) + 't)>,
    n: usize,
}

impl<B: Backend> Run<'_, '_, B> {
    #[inline]
    fn tick(&mut self, name: &'static str) -> DevResult<()> {
        if let Some(p) = self.prof.as_deref_mut() {
            self.be.sync()?;
            p.add(name);
        }
        Ok(())
    }

    /// Hand `[n][width]` at `v` to the trace sink, if any.
    fn emit(&mut self, layer: Option<usize>, name: &'static str, v: View, width: usize) -> DevResult<()> {
        if self.trace.is_some() {
            let data = self.be.download_f32(v, self.n * width)?;
            self.emit_host(layer, name, &data);
        }
        Ok(())
    }

    fn emit_host(&mut self, layer: Option<usize>, name: &'static str, data: &[f32]) {
        if let Some(tr) = self.trace.as_deref_mut() {
            tr(TraceItem { layer, name, n_tokens: self.n, data });
        }
        if let Some(p) = self.prof.as_deref_mut() {
            p.last = Some(Instant::now());
        }
    }

    /// RMS layer norm of `x` (weight `w`) and the fold of the consumer:
    /// returns the view the folded linears should read. The plain normed
    /// activation is in `h` afterwards if `need_h`, the fold is absent, or
    /// a trace is being taken.
    #[allow(clippy::too_many_arguments)]
    fn norm_fold(&mut self, x: View, h: View, xh: View, need_h: bool, width: usize, w: View, eps: f32, fold: Option<Fold>) -> DevResult<View> {
        match fold {
            Some(f) => {
                let yn = (need_h || self.trace.is_some()).then_some(h);
                self.be.norm_hadamard(x, yn, xh, self.n, width, Some(w), eps, f.block, f.signs)?;
                self.tick("norm+fold")?;
                Ok(xh)
            }
            None => {
                self.be.norm(NormKind::Rms, x, width, h, self.n, width, Some(w), eps)?;
                self.tick("norm")?;
                Ok(h)
            }
        }
    }

    /// `x += W xin`. Unfused (for a trace) the product goes through `t` and
    /// is reported as `trace_name`.
    #[allow(clippy::too_many_arguments)]
    fn residual(&mut self, w: &Stack, xin: View, x: View, t: View, fused: bool, prof_name: &'static str, layer: Option<usize>, trace_name: &'static str, width: usize) -> DevResult<()> {
        if fused {
            w.apply_add(self.be, xin, x, x, t, self.n)?;
            return self.tick(prof_name);
        }
        w.apply(self.be, xin, t, self.n)?;
        self.tick(prof_name)?;
        self.emit(layer, trace_name, t, width)?;
        self.be.add(x, t, x, self.n * width)?;
        self.tick("add")
    }

    /// Activation-side fold `H (s ⊙ src)` into `dst` (may equal `src`);
    /// returns the view the linear should read.
    fn fold(&mut self, f: Option<Fold>, src: View, dst: View, width: usize) -> DevResult<View> {
        match f {
            None => Ok(src),
            Some(f) => {
                self.be.hadamard(src, dst, self.n, width, f.block, f.signs, false)?;
                self.tick("hadamard")?;
                Ok(dst)
            }
        }
    }
}

/// The values of logits that were asked for in full.
fn dense(l: Logits) -> Vec<f32> {
    match l {
        Logits::Dense(v) => v,
        Logits::Sparse(_) => unreachable!("k = 0 asks for every logit"),
    }
}

impl<B: Backend + Send> Forward for GpuModel<B> {
    fn n_ctx(&self) -> usize {
        self.opts.n_ctx
    }
    fn n_vocab(&self) -> usize {
        self.hp.n_vocab
    }
    fn n_past(&self) -> usize {
        self.logical_n_past()
    }

    fn eval(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        self.eval_impl(tokens, None)
    }

    fn reset(&mut self) {
        self.kspec_reject();
        if let Some(k) = self.kspec.as_mut() {
            k.clear();
        }
        self.reject_pending();
        self.dec.clear();
        if let Some(w) = self.wide.as_mut() {
            w.clear();
        }
        if let Some(m) = self.mtp.as_mut() {
            m.rows = 0;
            m.ahead = None;
        }
        self.n_past = 0;
        self.rope_off = 0;
        self.history.clear();
        self.poisoned = self.zero_state().is_err();
    }

    fn snapshot(&mut self) -> Result<SnapshotId, String> {
        if self.poisoned {
            return Err("a device error interrupted an earlier eval; nothing to snapshot".into());
        }
        // a snapshot is a state at rest (an accepted draft folded in)
        if let Err(e) = self.flush() {
            self.poisoned = true;
            return Err(format!("snapshot: {e}"));
        }
        let bytes = self.plan.state;
        let (free, _) = self.be.mem_info().map_err(|e| e.to_string())?;
        if free != usize::MAX && free < bytes.saturating_add(self.opts.reserve) {
            return Err(format!(
                "out of device memory for a snapshot: needs {} MiB, {} MiB free of which {} MiB are reserved ({} snapshots held)",
                bytes / MIB,
                free / MIB,
                self.opts.reserve / MIB,
                self.snapshots.len()
            ));
        }
        let buf = self.be.alloc(bytes.max(4)).map_err(|e| format!("snapshot: {e}"))?;
        if let Err(e) = self.be.copy(self.state.into(), buf.into(), bytes) {
            self.be.free(buf).ok();
            return Err(format!("snapshot: {e}"));
        }
        let id = self.next_snapshot;
        self.next_snapshot += 1;
        self.snapshots.insert(id, Snapshot { buf, rope_off: self.rope_off, tokens: self.history.clone(), valid: true });
        Ok(id)
    }

    fn restore(&mut self, id: SnapshotId) -> Result<(), String> {
        self.kspec_reject();
        self.reject_pending();
        let s = self.snapshots.get(&id).ok_or_else(|| format!("unknown snapshot {id}"))?;
        if !s.valid {
            return Err(format!("snapshot {id} is stale: other tokens were evaluated below its position {} since it was taken", s.tokens.len()));
        }
        if let Some(r) = self.dec.dirty_rows.iter().copied().find(|r| *r < s.tokens.len()) {
            return Err(format!("snapshot {id} is stale: the KV row of position {r} holds a rejected draft until that position is evaluated again"));
        }
        self.be.copy(s.buf.into(), self.state.into(), self.plan.state).map_err(|e| format!("restore: {e}"))?;
        self.dec.clear();
        if let Some(k) = self.kspec.as_mut() {
            k.clear();
        }
        if let Some(w) = self.wide.as_mut() {
            w.clear();
        }
        if let Some(m) = self.mtp.as_mut() {
            m.rows = s.tokens.len();
            m.ahead = None;
        }
        self.n_past = s.tokens.len();
        self.rope_off = s.rope_off;
        self.history.clear();
        self.history.extend_from_slice(&s.tokens);
        self.poisoned = false;
        Ok(())
    }

    fn drop_snapshot(&mut self, id: SnapshotId) {
        if let Some(s) = self.snapshots.remove(&id) {
            self.be.free(s.buf).ok();
        }
    }

    fn draft(&mut self, token: u32) -> Result<Option<u32>, String> {
        self.draft_impl(token)
    }

    fn eval_draft(&mut self, token: u32, draft: u32) -> Result<Vec<f32>, String> {
        self.eval_draft_impl(token, draft, 0).map(dense)
    }

    fn accept_draft(&mut self) -> Result<Vec<f32>, String> {
        if self.kspec_pending() {
            return self.kspec_accept(0).map(dense);
        }
        if self.wide_pending() {
            return self.wide_accept(0).map(dense);
        }
        self.accept_draft_impl(0).map(dense)
    }

    fn eval_k(&mut self, tokens: &[u32], k: usize) -> Result<Logits, String> {
        self.eval_impl_k(tokens, None, k)
    }

    fn eval_draft_k(&mut self, token: u32, draft: u32, k: usize) -> Result<Logits, String> {
        self.eval_draft_impl(token, draft, k)
    }

    fn accept_draft_k(&mut self, k: usize) -> Result<Logits, String> {
        if self.kspec_pending() {
            return self.kspec_accept(k);
        }
        if self.wide_pending() {
            return self.wide_accept(k);
        }
        self.accept_draft_impl(k)
    }

    fn reject_draft(&mut self) {
        self.kspec_reject();
        self.wide_reject();
        self.reject_pending();
    }

    fn max_drafts(&self) -> usize {
        if self.kspec.is_some() {
            MAX_LOGIT_ROWS - 1
        } else {
            self.wide_drafts().max(self.has_draft_head() as usize)
        }
    }

    fn draft_n(&mut self, token: u32, n: usize) -> Result<Vec<u32>, String> {
        if self.kspec.is_some() {
            return self.kspec_draft_step(token, n, false).map(|(d, _)| d);
        }
        if n > 1 && self.wide_drafts() > 0 {
            return self.wide_draft(token, n);
        }
        Ok(self.draft_impl(token)?.into_iter().collect())
    }

    fn eval_drafts_k(&mut self, token: u32, drafts: &[u32], k: usize) -> Result<Logits, String> {
        if self.kspec.is_some() {
            return self.kspec_eval(token, drafts, k);
        }
        if self.wide.as_ref().is_some_and(|w| w.active) {
            return self.wide_eval(token, drafts, k);
        }
        match drafts {
            [d] => self.eval_draft_impl(token, *d, k),
            _ => Err("this model evaluates one drafted token per pass".into()),
        }
    }
}
