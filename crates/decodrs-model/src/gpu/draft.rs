//! Draft-and-verify decoding on the device: the one/two-token decode pass
//! with a speculative second token, and the MTP draft head.
//!
//! # The decode pass
//!
//! [`GpuModel::forward_decode`] evaluates one token, or `[token, draft]`
//! with the second one *speculative*. It runs the same ops as the general
//! pass ([`GpuModel::forward`]) on the exact (table-lookup) linears, with
//! these differences:
//!
//! * the recurrent ops are the `_spec` variants: a speculative token
//!   produces its outputs but is not folded into the conv window or the
//!   delta-net memory, so **rejecting a draft costs nothing** — the state
//!   already is the state after the first token;
//! * an *accepted* draft is folded in by the next pass, which replays it as
//!   a pre-roll token in front of its own (`lag`): the recurrent ops then
//!   run 3 tokens for 2, on inputs kept from the previous pass in per-layer
//!   flip-flop buffers. [`GpuModel::flush`] does the same fold on its own
//!   when something other than a decode pass comes next (snapshot, prefill);
//! * attention of the two queries is `Backend::attention_pair`: one read of
//!   the KV cache for both, each over exactly the keys (and with exactly
//!   the key split) of a one-token pass at its position.
//!
//! Every op in the pass gives, per token, bit-identical results to
//! evaluating the tokens one pass at a time (the backend contract of the
//! `_spec` ops, the two-column linear and the dense linear), so drafted and
//! plain decoding produce the same logits and the same state, bit for bit.
//!
//! KV rows of a rejected draft stay in the caches until the next token
//! overwrites them (`dirty_rows`); a snapshot that lies beyond such a row
//! cannot be restored until then.
//!
//! # The draft head
//!
//! See [`crate::mtp`] for the math. Device layout: the six big matrices stay
//! 6-bit (`Backend::load_q6k`; 343 MB instead of 828 MB as f16), `attn_k` /
//! `attn_v` are f16, the head's embedding table (715 MB of Q4_K) stays in
//! the mmap and rows are dequantised on the host. The head has its own KV
//! cache (4 KiB per context position); a row is written for every position:
//! by [`GpuModel::mtp_after_chunk`] for prefill passes, by the draft step
//! for the token being drafted from, and (deferred, batched with the next
//! draft step) for an accepted draft.

use std::time::Instant;

use decodrs_api::Logits;
use decodrs_gguf::{ggml_type, GgufFile, TensorInfo};
use decodrs_gpu::qmat::QFmt;
use decodrs_gpu::{AttnArgs, AttnPrep, Backend, Buf, DType, DenseOut, GdnArgs, GdnIn, GdnSpecArgs, NormKind, Q6Mat, QLinear, QMat, View};

use super::{dev, tensor, unsupported, DevResult, GpuModel, Mixer, Run, StackW, MAX_LOGIT_ROWS};
use crate::hparams::{Hparams, ModelError};
use crate::mtp::{mtp_block, mtp_name};

/// Where the trunk's final hidden state of position `n_past - 1` is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HSrc {
    /// In the state buffer (after a general pass, restore, reset).
    State,
    /// Row `r` of the decode arena's `hfin`.
    Fin(usize),
}

/// Buffers and bookkeeping of the decode pass.
pub(super) struct Decode {
    #[allow(dead_code)]
    arena: Buf,
    x: View,
    pub(super) h: View,
    xh: View,
    /// final-normed hidden states of the last decode pass, `[2][n_embd]`
    hfin: View,
    cv: View,
    z: View,
    go: View,
    rg: View,
    qf: View,
    k: View,
    qn: View,
    ao: View,
    kn: View,
    v: View,
    up: View,
    gate: View,
    /// `[2][n_vocab]`
    pub(super) logits: View,
    /// draft head scratch, `[2][n_embd]` each
    me: View,
    mhn: View,
    mx: View,
    /// per gdn layer and set: raw qkv `[2][conv_dim]` + gates `[2][2 * nv]`
    pend: Buf,
    pend_layer: usize,
    conv_dim: usize,
    /// the set the last decode pass wrote
    cur: usize,
    /// the recurrent state excludes the token at `n_past - 1` (an accepted
    /// draft); its inputs are row 1 of set `cur`
    pub(super) lag: bool,
    /// the speculative token of the last pass, not yet accepted or rejected
    pub(super) pending: Option<u32>,
    /// trunk KV rows that hold a rejected draft (until evaluated again)
    pub(super) dirty_rows: Vec<usize>,
    pub(super) h_src: HSrc,
    /// route passes of <= 2 tokens through the decode pass
    pub(super) enabled: bool,
}

/// f32 elements of the decode arena per model.
fn decode_arena_len(hp: &Hparams) -> usize {
    let (e, conv, value, attn, kv, ff) = (hp.n_embd, hp.gdn_conv_dim(), hp.gdn_value_dim(), hp.n_embd_attn(), hp.n_embd_kv(), hp.n_ff);
    // x h xh hfin me mhn mx (2 rows each) | cv go (3) | z rg (2) | qf (2 x 2 attn) | k kn v (2) | qn ao (2) | up gate (2) | logits (2)
    7 * 2 * e + 3 * conv + 3 * value + 2 * 2 * value + 2 * 2 * attn + 3 * 2 * kv + 2 * 2 * attn + 2 * 2 * ff + 2 * hp.n_vocab
}

fn pend_layer_len(hp: &Hparams) -> usize {
    2 * (2 * hp.gdn_conv_dim() + 2 * 2 * hp.gdn_v_heads())
}

/// Device bytes of the decode pass's own buffers.
pub(super) fn decode_bytes(hp: &Hparams) -> usize {
    let n_gdn = hp.recurrent.iter().filter(|r| **r).count();
    (decode_arena_len(hp) + n_gdn * pend_layer_len(hp)) * 4
}

impl Decode {
    pub(super) fn new<B: Backend>(be: &mut B, hp: &Hparams) -> DevResult<Decode> {
        let (e, conv, value, attn, kv, ff) = (hp.n_embd, hp.gdn_conv_dim(), hp.gdn_value_dim(), hp.n_embd_attn(), hp.n_embd_kv(), hp.n_ff);
        let arena = be.alloc(decode_arena_len(hp) * 4)?;
        let mut off = 0usize;
        let mut slot = |n: usize| {
            let v = arena.at_f32(off);
            off += n;
            v
        };
        let n_gdn = hp.recurrent.iter().filter(|r| **r).count();
        let pend_layer = pend_layer_len(hp);
        let d = Decode {
            arena,
            x: slot(2 * e),
            h: slot(2 * e),
            xh: slot(2 * e),
            hfin: slot(2 * e),
            me: slot(2 * e),
            mhn: slot(2 * e),
            mx: slot(2 * e),
            cv: slot(3 * conv),
            go: slot(3 * value),
            z: slot(2 * value),
            rg: slot(2 * value),
            qf: slot(2 * 2 * attn),
            k: slot(2 * kv),
            kn: slot(2 * kv),
            v: slot(2 * kv),
            qn: slot(2 * attn),
            ao: slot(2 * attn),
            up: slot(2 * ff),
            gate: slot(2 * ff),
            logits: slot(2 * hp.n_vocab),
            pend: be.alloc((n_gdn * pend_layer * 4).max(4))?,
            pend_layer,
            conv_dim: conv,
            cur: 0,
            lag: false,
            pending: None,
            dirty_rows: Vec::new(),
            h_src: HSrc::State,
            enabled: true,
        };
        debug_assert_eq!(off, decode_arena_len(hp));
        Ok(d)
    }

    /// `(raw qkv [2][conv_dim], gates [2][2 * nv])` of gdn layer `ig`, set `set`.
    fn pend(&self, ig: usize, set: usize) -> (View, View) {
        let base = ig * self.pend_layer + set * (self.pend_layer / 2);
        (self.pend.at_f32(base), self.pend.at_f32(base + 2 * self.conv_dim))
    }

    /// Forget everything speculative (reset / restore).
    pub(super) fn clear(&mut self) {
        self.lag = false;
        self.pending = None;
        self.h_src = HSrc::State;
    }
}

// ------------------------------------------------------------- draft head

/// A single projection matrix of the MTP draft head: 6-bit packed (for PTQ1_0
/// trunks, matching the legacy decode pass bit-for-bit) or block-quantised
/// (`QFmt`, for K-quant trunks).
enum MtpMat {
    Q6(Q6Mat),
    Q(QMat),
}

impl MtpMat {
    fn apply<B: Backend>(&self, be: &mut B, x: View, y: View, n: usize) -> DevResult<()> {
        match self {
            MtpMat::Q6(w) => be.linear_q6k(w, x, &[(w.rows, y)], n, None),
            MtpMat::Q(w) => be.linear_q(w, x, y, n),
        }
    }

    /// `y = res + W x`; `tmp` is scratch of `[n][rows]` (unused by `Q6`).
    fn apply_add<B: Backend>(&self, be: &mut B, x: View, res: View, y: View, tmp: View, n: usize) -> DevResult<()> {
        match self {
            MtpMat::Q6(w) => be.linear_q6k(w, x, &[(w.rows, y)], n, Some(res)),
            MtpMat::Q(w) => {
                be.linear_q(w, x, tmp, n)?;
                // product first: on a two-device backend the add runs on the
                // matrix's device instead of pulling the product back
                be.add(tmp, res, y, n * w.rows)
            }
        }
    }
}

/// `ffn_gate` and `ffn_up` of the MTP draft head.
enum MtpGateUp {
    /// row-stacked Q6_K (`gate ++ up`), followed by `silu_mul`
    Q6(Q6Mat),
    /// same block-quantised format packed for fused `linear_q_glu`
    Glu(QMat),
    /// separate projections (e.g. mixed K-quant formats), followed by `silu_mul`
    Split(MtpMat, MtpMat),
}

/// Symmetric 2-GPU TP=2 weights & per-GPU KV caches for the MTP draft head
/// (`blk.64`): `eh_e` on device 0, `eh_h` on device 1, and attention + FFN
/// split 50/50 across both cards with zero weight duplication.
struct MtpTp2 {
    eh_e: QMat,
    eh_h: QMat,
    q: [QMat; 2],
    o: [QMat; 2],
    glu: [QMat; 2],
    down: [QMat; 2],
    k: [View; 2],
    v: [View; 2],
    k_cache: [View; 2],
    v_cache: [View; 2],
    #[allow(dead_code)]
    kv_bufs: [Buf; 2],
}

/// The MTP draft head on the device.
pub(super) struct Mtp {
    /// the head's embedding table (host side, in the mmap)
    embed: TensorInfo,
    enorm: View,
    hnorm: View,
    attn_norm: View,
    post_norm: View,
    head_norm: View,
    q_norm: View,
    k_norm: View,
    /// `eh_proj` split by input half: embedding half, hidden half
    eh_e: MtpMat,
    eh_h: MtpMat,
    q: MtpMat,
    o: MtpMat,
    /// `ffn_gate` + `ffn_up`
    gate_up: MtpGateUp,
    down: MtpMat,
    /// second FFN half when split across two devices (`!ptq && be.devices() > 1`)
    half: Option<Box<super::FfnHalf>>,
    /// symmetric TP=2 draft head (when trunk uses TP=2)
    tp2: Option<Box<MtpTp2>>,
    /// `attn_k`, `attn_v`: f16 `[n_embd_kv][n_embd]` each
    k: View,
    v: View,
    k_cache: View,
    v_cache: View,
    /// KV rows `0..rows` are valid
    pub(super) rows: usize,
    /// row `rows - 1` was written ahead of the trunk by a draft step, with this token
    pub(super) ahead: Option<u32>,
}

const MTP_MATS: [(&str, bool); 6] =
    [("nextn.eh_proj.weight", true), ("attn_q.weight", false), ("attn_output.weight", false), ("ffn_gate.weight", false), ("ffn_up.weight", false), ("ffn_down.weight", false)];

/// Device bytes of the draft head for a context of `n_ctx` tokens:
/// `(fixed, per context token)`. `None`: the model has no head this
/// implementation can load.
pub(super) fn mtp_bytes(g: &GgufFile, hp: &Hparams) -> Option<(usize, usize)> {
    let il = mtp_block(g, hp).ok()??;
    let ptq = g.tensor("token_embd.weight").is_some_and(|t| t.ggml_type == ggml_type::PTQ1_0);
    let mut fixed = 0usize;
    for (name, split) in MTP_MATS {
        let t = g.tensor(&mtp_name(il, name))?;
        let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
        if ptq {
            if t.ggml_type != ggml_type::Q6_K {
                return None;
            }
            fixed += if split { 2 * decodrs_gpu::q6::device_bytes(rows, cols / 2) } else { decodrs_gpu::q6::device_bytes(rows, cols) };
        } else {
            QFmt::from_ggml(t.ggml_type)?;
            fixed += t.nbytes as usize;
        }
    }
    fixed += 2 * hp.n_embd_kv() * hp.n_embd * 2; // attn_k, attn_v as f16
    fixed += (5 * hp.n_embd + 2 * hp.n_embd_head_k) * 4; // norms
    Some((fixed, 2 * hp.n_embd_kv() * 2))
}

/// Bytes of the draft head's projection matrices alone (announced with the trunk's matrices).
pub(super) fn mtp_matrix_bytes(g: &GgufFile, hp: &Hparams) -> usize {
    mtp_bytes(g, hp).map(|(f, _)| f - 2 * hp.n_embd_kv() * hp.n_embd * 2 - (5 * hp.n_embd + 2 * hp.n_embd_head_k) * 4).unwrap_or(0)
}

impl Mtp {
    /// Load block `il`. `n_ctx` sizes the head's KV cache.
    pub(super) fn load<B: Backend>(be: &mut B, g: &GgufFile, hp: &Hparams, il: usize, n_ctx: usize, ptq: bool, use_tp2: bool) -> Result<(Mtp, usize), ModelError> {
        let e = hp.n_embd;
        let (attn_w, kv_w, hd) = (hp.n_embd_attn(), hp.n_embd_kv(), hp.n_embd_head_k);
        let n = |s: &str| mtp_name(il, s);
        let mut weights = 0usize;

        // small f32 tensors: one buffer
        let mut params: Vec<f32> = Vec::new();
        let mut small = |name: &str, len: usize| -> Result<usize, ModelError> {
            let t = tensor(g, name)?;
            if t.n_elements() as usize != len {
                return unsupported(format!("{name}: {} elements, expected {len}", t.n_elements()));
            }
            let off = params.len();
            params.extend(g.dequantize_f32(t)?);
            Ok(off)
        };
        let head_norm_name = if g.tensor(&n("nextn.shared_head_norm.weight")).is_some() { n("nextn.shared_head_norm.weight") } else { "output_norm.weight".to_string() };
        let offs = [
            small(&n("nextn.enorm.weight"), e)?,
            small(&n("nextn.hnorm.weight"), e)?,
            small(&n("attn_norm.weight"), e)?,
            small(&n("post_attention_norm.weight"), e)?,
            small(&head_norm_name, e)?,
            small(&n("attn_q_norm.weight"), hd)?,
            small(&n("attn_k_norm.weight"), hd)?,
        ];
        let pbuf = be.alloc_f32(&params).map_err(dev)?;
        weights += params.len() * 4;
        let pv = |i: usize| pbuf.at_f32(offs[i]);

        // projection matrices: Q6_K packed for PTQ1_0 trunks, or QMat for block-quantised trunks
        let mut tp2_mtp: Option<Box<MtpTp2>> = None;
        let (eh_e, eh_h, q, o, gate_up, down, half) = if ptq {
            let q6_bytes = |name: &str, n_in: usize, n_out: usize| -> Result<&[u8], ModelError> {
                let t = tensor(g, name)?;
                if t.dims != [n_in as u64, n_out as u64] {
                    return unsupported(format!("{name}: dims {:?}, expected [{n_in}, {n_out}]", t.dims));
                }
                if t.ggml_type != ggml_type::Q6_K {
                    return unsupported(format!("{name}: weight type {} (the device draft head needs Q6_K)", decodrs_gguf::type_name(t.ggml_type)));
                }
                if n_in % 256 != 0 {
                    return unsupported(format!("{name}: input width {n_in} is not a multiple of 256"));
                }
                Ok(g.tensor_bytes(t))
            };
            let mut q6 = |data: &[u8], rows: usize, cols: usize| -> Result<Q6Mat, ModelError> {
                weights += decodrs_gpu::q6::device_bytes(rows, cols);
                be.load_q6k(data, rows, cols).map_err(dev)
            };
            // eh_proj reads [embedding | hidden]: split its columns so that the two
            // halves multiply separate activations (no concatenated copy needed)
            let eh = q6_bytes(&n("nextn.eh_proj.weight"), 2 * e, e)?;
            if e % 256 != 0 {
                return unsupported(format!("n_embd {e} is not a multiple of 256 (Q6_K block)"));
            }
            let row_bytes = eh.len() / e;
            let (mut eh_e, mut eh_h) = (Vec::with_capacity(eh.len() / 2), Vec::with_capacity(eh.len() / 2));
            for row in eh.chunks_exact(row_bytes) {
                eh_e.extend_from_slice(&row[..row_bytes / 2]);
                eh_h.extend_from_slice(&row[row_bytes / 2..]);
            }
            let eh_e = MtpMat::Q6(q6(&eh_e, e, e)?);
            let eh_h = MtpMat::Q6(q6(&eh_h, e, e)?);
            let q = MtpMat::Q6(q6(q6_bytes(&n("attn_q.weight"), e, 2 * attn_w)?, 2 * attn_w, e)?);
            let o = MtpMat::Q6(q6(q6_bytes(&n("attn_output.weight"), attn_w, e)?, e, attn_w)?);
            let mut gu = q6_bytes(&n("ffn_gate.weight"), e, hp.n_ff)?.to_vec();
            gu.extend_from_slice(q6_bytes(&n("ffn_up.weight"), e, hp.n_ff)?);
            let gate_up = MtpGateUp::Q6(q6(&gu, 2 * hp.n_ff, e)?);
            drop(gu);
            let down = MtpMat::Q6(q6(q6_bytes(&n("ffn_down.weight"), hp.n_ff, e)?, e, hp.n_ff)?);
            (eh_e, eh_h, q, o, gate_up, down, None)
        } else {
            let q_tensor = |name: &str, n_in: usize, n_out: usize| -> Result<(&TensorInfo, QFmt), ModelError> {
                let t = tensor(g, name)?;
                if t.dims != [n_in as u64, n_out as u64] {
                    return unsupported(format!("{name}: dims {:?}, expected [{n_in}, {n_out}]", t.dims));
                }
                let Some(fmt) = QFmt::from_ggml(t.ggml_type) else {
                    return unsupported(format!("{name}: weight type {} is not a supported block-quantised format", decodrs_gguf::type_name(t.ggml_type)));
                };
                if !n_in.is_multiple_of(fmt.col_multiple()) {
                    return unsupported(format!("{name}: input width {n_in} is not a multiple of {}", fmt.col_multiple()));
                }
                Ok((t, fmt))
            };
            let load_q = |be: &mut B, weights: &mut usize, name: &str, n_in: usize, n_out: usize| -> Result<MtpMat, ModelError> {
                let (t, fmt) = q_tensor(name, n_in, n_out)?;
                *weights += t.nbytes as usize;
                Ok(MtpMat::Q(be.load_qmat(fmt, g.tensor_bytes(t), n_out, n_in, 1, None).map_err(dev)?))
            };
            // eh_proj reads [embedding | hidden]: split its columns in half
            let (eh_t, eh_fmt) = q_tensor(&n("nextn.eh_proj.weight"), 2 * e, e)?;
            if !e.is_multiple_of(eh_fmt.col_multiple()) {
                return unsupported(format!("{}: n_embd {e} is not a multiple of {}", eh_t.name, eh_fmt.col_multiple()));
            }
            let eh_raw = g.tensor_bytes(eh_t);
            let row_bytes = eh_fmt.mat_bytes(1, 2 * e, 1);
            let half_bytes = eh_fmt.mat_bytes(1, e, 1);
            debug_assert_eq!(row_bytes, 2 * half_bytes);
            debug_assert_eq!(eh_raw.len(), e * row_bytes);
            let (mut buf_e, mut buf_h) = (Vec::with_capacity(e * half_bytes), Vec::with_capacity(e * half_bytes));
            for row in eh_raw.chunks_exact(row_bytes) {
                buf_e.extend_from_slice(&row[..half_bytes]);
                buf_h.extend_from_slice(&row[half_bytes..]);
            }
            weights += eh_t.nbytes as usize;
            let (qt, qfmt) = q_tensor(&n("attn_q.weight"), e, 2 * attn_w)?;
            let (ot, ofmt) = q_tensor(&n("attn_output.weight"), attn_w, e)?;
            let (tg, gfmt) = q_tensor(&n("ffn_gate.weight"), e, hp.n_ff)?;
            let (tu, ufmt) = q_tensor(&n("ffn_up.weight"), e, hp.n_ff)?;
            let (td, dfmt) = q_tensor(&n("ffn_down.weight"), hp.n_ff, e)?;
            let unit = dfmt.col_multiple().max(256);
            let can_mtp_tp2 = use_tp2
                && hp.n_head >= 2
                && hp.n_head.is_multiple_of(2)
                && hp.n_head_kv >= 2
                && hp.n_head_kv.is_multiple_of(2)
                && hp.gdn_conv_dim().max(2 * attn_w) >= e
                && (attn_w / 2).is_multiple_of(ofmt.col_multiple())
                && gfmt == ufmt
                && hp.n_ff.is_multiple_of(unit)
                && hp.n_ff >= 2 * unit;
            if can_mtp_tp2 {
                let attn_h = attn_w / 2;
                let h0 = ((hp.n_ff / 2) / unit) * unit;
                let h1 = hp.n_ff - h0;
                let bq = g.tensor_bytes(qt);
                let bo = g.tensor_bytes(ot);
                let (bg, bu, bd) = (g.tensor_bytes(tg), g.tensor_bytes(tu), g.tensor_bytes(td));
                let qrb = qfmt.mat_bytes(1, e, 1);
                let grb = gfmt.mat_bytes(1, e, 1);
                let o0_raw = super::tp2::slice_cols(bo, ofmt, attn_w, &[(0, attn_h)]);
                let o1_raw = super::tp2::slice_cols(bo, ofmt, attn_w, &[(attn_h, attn_w)]);
                let d0_raw = super::tp2::slice_cols(bd, dfmt, hp.n_ff, &[(0, h0)]);
                let d1_raw = super::tp2::slice_cols(bd, dfmt, hp.n_ff, &[(h0, hp.n_ff)]);
                be.place_device(0).map_err(dev)?;
                let eh_e_q = be.load_qmat(eh_fmt, &buf_e, e, e, 1, None).map_err(dev)?;
                let q0 = be.load_qmat(qfmt, &bq[..2 * attn_h * qrb], 2 * attn_h, e, 1, None).map_err(dev)?;
                let o0 = be.load_qmat(ofmt, &o0_raw, e, attn_h, 1, None).map_err(dev)?;
                let glu0 = be.load_qmat_glu(gfmt, &bg[..h0 * grb], &bu[..h0 * grb], h0, e, 1).map_err(dev)?;
                let down0 = be.load_qmat(dfmt, &d0_raw, e, h0, 1, None).map_err(dev)?;
                be.place_device(1).map_err(dev)?;
                let eh_h_q = be.load_qmat(eh_fmt, &buf_h, e, e, 1, None).map_err(dev)?;
                let q1 = be.load_qmat(qfmt, &bq[2 * attn_h * qrb..], 2 * attn_h, e, 1, None).map_err(dev)?;
                let o1 = be.load_qmat(ofmt, &o1_raw, e, attn_h, 1, None).map_err(dev)?;
                let glu1 = be.load_qmat_glu(gfmt, &bg[h0 * grb..], &bu[h0 * grb..], h1, e, 1).map_err(dev)?;
                let down1 = be.load_qmat(dfmt, &d1_raw, e, h1, 1, None).map_err(dev)?;
                weights += (qt.nbytes + ot.nbytes + tg.nbytes + tu.nbytes + td.nbytes) as usize;
                let kv_h = kv_w / 2;
                let kv_half_bytes = (2 * n_ctx * kv_h * 2).max(4);
                let kv_bufs = [be.alloc(kv_half_bytes).map_err(dev)?, be.alloc(kv_half_bytes).map_err(dev)?];
                let k_cache = [kv_bufs[0].into(), kv_bufs[1].into()];
                let v_cache = [kv_bufs[0].at(n_ctx * kv_h * 2), kv_bufs[1].at(n_ctx * kv_h * 2)];
                // Placeholder views for `k`/`v`; populated below after uploading `kvb`.
                tp2_mtp = Some(Box::new(MtpTp2 {
                    eh_e: eh_e_q,
                    eh_h: eh_h_q,
                    q: [q0, q1],
                    o: [o0, o1],
                    glu: [glu0, glu1],
                    down: [down0, down1],
                    k: [k_cache[0], k_cache[1]],
                    v: [v_cache[0], v_cache[1]],
                    k_cache,
                    v_cache,
                    kv_bufs,
                }));
                (MtpMat::Q(eh_e_q), MtpMat::Q(eh_h_q), MtpMat::Q(q0), MtpMat::Q(o0), MtpGateUp::Glu(glu0), MtpMat::Q(down0), None)
            } else {
                let eh_e = MtpMat::Q(be.load_qmat(eh_fmt, &buf_e, e, e, 1, None).map_err(dev)?);
                let eh_h = MtpMat::Q(be.load_qmat(eh_fmt, &buf_h, e, e, 1, None).map_err(dev)?);
                let q = load_q(be, &mut weights, &n("attn_q.weight"), e, 2 * attn_w)?;
                let o = load_q(be, &mut weights, &n("attn_output.weight"), attn_w, e)?;
                let split = if be.devices() > 1 {
                    super::load_ffn_split_raw(be, g, &n("ffn_gate.weight"), &n("ffn_up.weight"), &n("ffn_down.weight"), e, hp.n_ff, |be| {
                        be.place_hint(hp.n_layer, hp.n_layer + 1)
                    })?
                } else {
                    None
                };
                let (gate_up, down, half) = match split {
                    Some((glu_a, down_a, hf, bytes)) => {
                        weights += bytes;
                        (MtpGateUp::Glu(glu_a), MtpMat::Q(down_a), Some(hf))
                    }
                    None => {
                        let gate_up = if gfmt == ufmt {
                            weights += (tg.nbytes + tu.nbytes) as usize;
                            MtpGateUp::Glu(be.load_qmat_glu(gfmt, g.tensor_bytes(tg), g.tensor_bytes(tu), hp.n_ff, e, 1).map_err(dev)?)
                        } else {
                            let wg = load_q(be, &mut weights, &n("ffn_gate.weight"), e, hp.n_ff)?;
                            let wu = load_q(be, &mut weights, &n("ffn_up.weight"), e, hp.n_ff)?;
                            MtpGateUp::Split(wg, wu)
                        };
                        let down = load_q(be, &mut weights, &n("ffn_down.weight"), hp.n_ff, e)?;
                        (gate_up, down, None)
                    }
                };
                (eh_e, eh_h, q, o, gate_up, down, half)
            }
        };

        // attn_k / attn_v: small, any dequantisable type, kept as f16
        let kvb = be.alloc(2 * kv_w * e * 2).map_err(dev)?;
        for (i, name) in ["attn_k.weight", "attn_v.weight"].into_iter().enumerate() {
            let t = tensor(g, &n(name))?;
            if t.dims != [e as u64, kv_w as u64] {
                return unsupported(format!("{}: dims {:?}, expected [{e}, {kv_w}]", t.name, t.dims));
            }
            let w = g.dequantize_f32(t)?;
            let h: Vec<u16> = w.iter().map(|v| decodrs_gpu::host::f32_to_f16(*v)).collect();
            be.upload(kvb.at(i * kv_w * e * 2), decodrs_gpu::host::u16_bytes(&h)).map_err(dev)?;
        }
        weights += 2 * kv_w * e * 2;
        if let Some(mt) = tp2_mtp.as_mut() {
            let kv_h = kv_w / 2;
            mt.k = [kvb.into(), kvb.at(kv_h * e * 2)];
            mt.v = [kvb.at(kv_w * e * 2), kvb.at((kv_w + kv_h) * e * 2)];
        }

        let embed = match g.tensor(&n("nextn.embed_tokens.weight")) {
            Some(t) => t.clone(),
            None => {
                if hp.hadamard.as_ref().is_some_and(|h| h.inverse_weight_names.contains("token_embd.weight")) {
                    return unsupported(format!("missing tensor {}", n("nextn.embed_tokens.weight")));
                }
                tensor(g, "token_embd.weight")?.clone()
            }
        };
        if embed.dims != [e as u64, hp.n_vocab as u64] {
            return unsupported(format!("{}: dims {:?}", embed.name, embed.dims));
        }
        let cache = if tp2_mtp.is_some() {
            be.alloc(4).map_err(dev)?
        } else {
            be.alloc((2 * n_ctx * kv_w * 2).max(4)).map_err(dev)?
        };
        let v_cache_view = if tp2_mtp.is_some() { cache.into() } else { cache.at(n_ctx * kv_w * 2) };
        Ok((
            Mtp {
                embed,
                enorm: pv(0),
                hnorm: pv(1),
                attn_norm: pv(2),
                post_norm: pv(3),
                head_norm: pv(4),
                q_norm: pv(5),
                k_norm: pv(6),
                eh_e,
                eh_h,
                q,
                o,
                gate_up,
                down,
                half,
                tp2: tp2_mtp,
                k: kvb.into(),
                v: kvb.at(kv_w * e * 2),
                k_cache: cache.into(),
                v_cache: v_cache_view,
                rows: 0,
                ahead: None,
            },
            weights,
        ))
    }
}

/// Speculative decoding state for block-quantised models with an MTP draft head:
/// verifies `[pre..., token, drafts...]` in one general pass (`forward`) and
/// defers the recurrent update of accepted drafts into `pre` until the next
/// verification pass or `flush`.
pub(super) struct KSpec {
    /// accepted drafts whose recurrent update is deferred to the next pass
    pub(super) pre: Vec<u32>,
    /// drafts from the last verification pass, awaiting accept or reject
    pub(super) pending: Vec<u32>,
    /// next row in `slots.logits` to hand out on `accept_draft`
    pub(super) next_row: usize,
    /// total logit rows written in `slots.logits` by the last verification pass
    pub(super) logit_rows: usize,
    /// trunk position of the committed `token` of the last verification pass
    /// (row 0 of `hfin`); rows `0..=pre.len()` hold the trunk hidden states
    /// needed to write MTP KV rows for `pre` and the next token
    pub(super) pass_p0: Option<usize>,
    /// `[MAX_LOGIT_ROWS][n_embd]` final-normed hidden states of the last verification pass
    pub(super) hfin: Buf,
}

impl KSpec {
    pub(super) fn new<B: Backend>(be: &mut B, hp: &Hparams) -> DevResult<Self> {
        let hfin = be.alloc((MAX_LOGIT_ROWS * hp.n_embd * 4).max(4))?;
        Ok(KSpec { pre: Vec::new(), pending: Vec::new(), next_row: 0, logit_rows: 0, pass_p0: None, hfin })
    }

    pub(super) fn clear(&mut self) {
        self.pre.clear();
        self.pending.clear();
        self.next_row = 0;
        self.logit_rows = 0;
        self.pass_p0 = None;
    }
}

/// Scratch views of one draft-head evaluation of `n` rows.
#[derive(Clone, Copy)]
pub(super) struct MtpScratch {
    /// `[n][n_embd]`: embeddings in, their norm in place
    pub(super) e: View,
    /// `[n][n_embd]` normed hidden states
    pub(super) hn: View,
    /// `[n][n_embd]` block input (the residual stream)
    pub(super) x: View,
    /// `[n][n_embd]` attn-normed
    pub(super) a: View,
    /// `[n][n_embd_kv]` each
    pub(super) k: View,
    pub(super) kn: View,
    pub(super) v: View,
}

/// Dequantise table rows on the host: `[tokens.len()][n_in]`. A prefill
/// chunk's rows are decoded in parallel (256 rows of the two tables cost
/// ~4 ms on one core).
pub(super) fn host_rows(g: &GgufFile, t: &TensorInfo, tokens: &[u32]) -> Result<Vec<f32>, decodrs_gpu::Error> {
    use rayon::prelude::*;
    let n_in = t.dims[0] as usize;
    let row = |tok: &u32| g.dequantize_rows_f32(t, *tok as usize, 1).map_err(|e| decodrs_gpu::Error::Shape(e.to_string()));
    if tokens.len() < 8 {
        let mut out = Vec::with_capacity(tokens.len() * n_in);
        for tok in tokens {
            out.extend(row(tok)?);
        }
        return Ok(out);
    }
    let mut out = vec![0f32; tokens.len() * n_in];
    out.par_chunks_mut(n_in).zip(tokens.par_iter()).try_for_each(|(o, tok)| {
        o.copy_from_slice(&row(tok)?);
        Ok::<(), decodrs_gpu::Error>(())
    })?;
    Ok(out)
}

impl<B: Backend> GpuModel<B> {
    /// Route passes of at most two tokens through the decode pass (default)
    /// or through the general pass. Both give the same results bit for bit;
    /// this exists for tests and measurements.
    pub fn set_decode_pass(&mut self, on: bool) -> Result<(), String> {
        if on && !self.ptq {
            return Err("the decode pass is written for PTQ1_0 weights".into());
        }
        self.flush().map_err(|e| e.to_string())?;
        self.dec.enabled = on;
        Ok(())
    }

    /// True when the model has a draft head loaded.
    pub fn has_draft_head(&self) -> bool {
        self.mtp.is_some()
    }

    /// Embedding lookup of `tokens` into `x` (`[n][n_embd]`, latent rows:
    /// the caller applies the fold).
    pub(super) fn embed_tokens(be: &mut B, embd: Option<Buf>, host: Option<&TensorInfo>, g: &GgufFile, e: usize, tokens: &[u32], x: View) -> DevResult<()> {
        match (embd, host) {
            (Some(b), _) => be.embed_ptq1_0(b.into(), e, tokens, x),
            (None, Some(t)) => {
                let rows = host_rows(g, t, tokens)?;
                be.upload_f32(x, &rows)
            }
            (None, None) => Err(decodrs_gpu::Error::Shape("no embedding table".into())),
        }
    }

    /// One decode pass: `tokens` (1 or 2) at positions `n_past..`; with
    /// `spec` the last token is speculative. Queues everything: the logits
    /// of all tokens end up in `dec.logits`, the final hidden states in
    /// `dec.hfin`. The caller updates `n_past` / `history` / `lag`.
    pub(super) fn forward_decode(&mut self, tokens: &[u32], spec: bool) -> DevResult<()> {
        self.leave_wide()?;
        self.touch_state();
        let GpuModel { be, hp, layers, prof, embd, host_embd, gguf, embd_fold, rope, out_norm, output, n_past, dec: d, .. } = self;
        let n = tokens.len();
        debug_assert!((1..=2).contains(&n) && (!spec || n == 2));
        let p0 = *n_past;
        let e = hp.n_embd;
        let n_ff = hp.n_ff;
        let eps = hp.f_norm_rms_eps;
        let (conv_dim, value_dim) = (hp.gdn_conv_dim(), hp.gdn_value_dim());
        let (dd, nk, nv) = (hp.gdn_head_dim(), hp.gdn_k_heads(), hp.gdn_v_heads());
        let (attn_w, kv_w, hd, nh, nkv) = (hp.n_embd_attn(), hp.n_embd_kv(), hp.n_embd_head_k, hp.n_head, hp.n_head_kv);
        let cs = rope.at_f32(p0 * hp.n_rot);
        // rows of the recurrent ops: an accepted draft is replayed in front
        let npre = d.lag as usize;
        let rows = npre + n;
        let (old, new) = (d.cur, d.cur ^ 1);
        let mut r = Run { be, prof: prof.as_mut(), trace: None, n };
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

        Self::embed_tokens(r.be, *embd, host_embd.as_ref(), gguf, e, tokens, d.x)?;
        r.tick("embed")?;
        if let Some(f) = embd_fold {
            op!("hadamard", hadamard(d.x, d.x, n, e, f.block, f.signs, true));
        }

        let mut ig = 0usize;
        for layer in layers.iter() {
            match &layer.mixer {
                Mixer::Gdn(g) => {
                    let (new_q, new_g) = d.pend(ig, new);
                    let (old_q, old_g) = d.pend(ig, old);
                    ig += 1;
                    let xin = r.norm_fold(d.x, d.h, d.xh, true, e, layer.attn_norm, eps, g.qkvz.fold)?;
                    // gates: [alpha | beta] per token when the weights are stacked,
                    // else alpha rows then beta rows
                    let ab = [
                        DenseOut { w: g.alpha.w, dtype: g.alpha.dtype, rows: if g.alpha_beta_stacked { 2 * nv } else { nv }, y: new_g },
                        DenseOut { w: g.beta.w, dtype: g.beta.dtype, rows: nv, y: new_g.add_f32(2 * nv) },
                    ];
                    let (alpha, beta, stride, pre) = if g.alpha_beta_stacked {
                        (new_g, new_g.add_f32(nv), 2 * nv, (old_g.add_f32(2 * nv), old_g.add_f32(3 * nv)))
                    } else {
                        (new_g, new_g.add_f32(2 * nv), nv, (old_g.add_f32(nv), old_g.add_f32(3 * nv)))
                    };
                    // the q k v + gate product, the dense gates and the convolution
                    // (one launch where the backend has it)
                    let gin = GdnIn {
                        w: &g.qkvz.w(),
                        x: xin,
                        q: new_q,
                        z: d.z,
                        conv_dim,
                        h: d.h,
                        e,
                        dense: if g.alpha_beta_stacked { &ab[..1] } else { &ab[..] },
                        conv_x: new_q,
                        conv_rows: n,
                        pre: d.lag.then_some(old_q.add_f32(conv_dim)),
                        state: g.conv_state,
                        kernel: g.conv,
                        cv: d.cv,
                        ks: hp.ssm_d_conv,
                        n_keep: rows - spec as usize,
                        n_tok: n,
                    };
                    op!("gdn inputs", gdn_in(&gin));
                    op!(
                        "gdn_delta",
                        gdn_delta_spec(&GdnSpecArgs {
                            gdn: GdnArgs { qkv: d.cv, alpha, beta, dt_bias: g.dt_bias, a: g.a, state: g.s_state, out: d.go, n_tok: rows, hk: nk, hv: nv, s: dd, eps },
                            gate_stride: stride,
                            pre: d.lag.then_some(pre),
                            spec,
                        })
                    );
                    let go = d.go.add_f32(npre * value_dim);
                    let regroup = g.grouped.then_some((dd, nk, nv / nk));
                    let xin = match g.out.fold {
                        Some(f) => {
                            op!("gated_fold", gated_fold(go, Some(d.z), d.rg, n, value_dim, f.block, f.signs, Some((g.norm, dd, eps)), regroup));
                            d.rg
                        }
                        None => {
                            op!("norm heads", norm(NormKind::Rms, go, dd, go, n * nv, dd, Some(g.norm), eps));
                            op!("silu_mul", silu_mul(d.z, go, go, n * value_dim));
                            match regroup {
                                Some((hd, k, rep)) => {
                                    op!("regroup_heads", regroup_heads(go, d.rg, n, hd, k, rep));
                                    d.rg
                                }
                                None => go,
                            }
                        }
                    };
                    op!("linear ssm_out", linear_ptq1_0_add(&g.out.w(), xin, d.x, d.x, n));
                }
                Mixer::Attn(a) => {
                    let xin = r.norm_fold(d.x, d.h, d.xh, false, e, layer.attn_norm, eps, a.qkv.fold)?;
                    op!("linear attn q+k+v", linear_ptq1_0_split(&a.qkv.w(), xin, &[(2 * attn_w, d.qf), (kv_w, d.k), (kv_w, d.v)], n));
                    // head norms, RoPE and the K/V append (one launch where the backend has it)
                    let row = p0 * kv_w * 2;
                    let (k_row, v_row) = (View { buf: a.k_cache.buf, off: a.k_cache.off + row }, View { buf: a.v_cache.buf, off: a.v_cache.off + row });
                    let prep = AttnPrep { qf: d.qf, k: d.k, v: d.v, qn: d.qn, kn: d.kn, k_row, v_row, q_norm: a.q_norm, k_norm: a.k_norm, cs, n_tok: n, n_head: nh, n_head_kv: nkv, hd, n_rot: hp.n_rot, eps };
                    op!("attn prep", attn_prep(&prep));
                    // each query over exactly the keys a one-token pass at its
                    // position sees (same key split, same bits); the pair shares
                    // one read of the cache
                    let at = AttnArgs { q: d.qn, k_cache: a.k_cache, v_cache: a.v_cache, out: d.ao, n_tok: n, n_kv: p0 + n, n_head: nh, n_head_kv: nkv, hd, scale: 1.0 / (hd as f32).sqrt() };
                    op!("attention", attention_pair(&at));
                    // the gate and the fold of the output projection (one launch
                    // where the backend has it)
                    match a.out.fold {
                        Some(f) => op!("sigmoid_mul", sigmoid_fold(d.qf.add_f32(hd), 2 * hd, d.ao, d.ao, n, nh, hd, f.block, f.signs)),
                        None => op!("sigmoid_mul", sigmoid_mul(d.qf.add_f32(hd), 2 * hd, d.ao, d.ao, n * nh, hd)),
                    }
                    let xin = d.ao;
                    op!("linear attn_out", linear_ptq1_0_add(&a.out.w(), xin, d.x, d.x, n));
                }
            }

            // ---- feed-forward
            let xin = r.norm_fold(d.x, d.h, d.xh, false, e, layer.post_norm, eps, layer.gate_up.fold)?;
            match layer.down.fold {
                // product, gate and fold (one launch where the backend has it)
                Some(f) => op!("linear ffn gate+up", linear_gated_fold(&layer.gate_up.w(), xin, d.gate, d.up, d.up, n, f.block, f.signs)),
                None => {
                    op!("linear ffn gate+up", linear_ptq1_0_split(&layer.gate_up.w(), xin, &[(n_ff, d.gate), (n_ff, d.up)], n));
                    op!("silu_mul", silu_mul(d.gate, d.up, d.up, n * n_ff));
                }
            }
            op!("linear ffn_down", linear_ptq1_0_add(&layer.down.w(), d.up, d.x, d.x, n));
        }

        // ---- head: every token's hidden state and logits
        let xin = r.norm_fold(d.x, d.hfin, d.xh, true, e, *out_norm, eps, output.fold)?;
        op!("linear lm_head", linear_ptq1_0(&output.w(), xin, d.logits, n));
        d.cur = new;
        Ok(())
    }

    /// Fold an accepted draft into the recurrent state on its own (what the
    /// next decode pass would do as a pre-roll).
    fn fold_lag(&mut self) -> DevResult<()> {
        if self.dec.lag {
            self.touch_state();
        }
        let GpuModel { be, hp, layers, dec: d, .. } = self;
        if !d.lag {
            return Ok(());
        }
        let (conv_dim, nv, nk, dd) = (hp.gdn_conv_dim(), hp.gdn_v_heads(), hp.gdn_k_heads(), hp.gdn_head_dim());
        let mut ig = 0usize;
        for layer in layers.iter() {
            let Mixer::Gdn(g) = &layer.mixer else { continue };
            let (old_q, old_g) = d.pend(ig, d.cur);
            ig += 1;
            let pre = if g.alpha_beta_stacked { (old_g.add_f32(2 * nv), old_g.add_f32(3 * nv)) } else { (old_g.add_f32(nv), old_g.add_f32(3 * nv)) };
            be.conv_silu_spec(Some(old_q.add_f32(conv_dim)), d.cv, g.conv_state, g.conv, d.cv, 0, conv_dim, hp.ssm_d_conv, 1)?;
            be.gdn_delta_spec(&GdnSpecArgs {
                gdn: GdnArgs { qkv: d.cv, alpha: old_g, beta: old_g, dt_bias: g.dt_bias, a: g.a, state: g.s_state, out: d.go, n_tok: 1, hk: nk, hv: nv, s: dd, eps: hp.f_norm_rms_eps },
                gate_stride: 2 * nv,
                pre: Some(pre),
                spec: false,
            })?;
        }
        d.lag = false;
        Ok(())
    }

    /// View of the trunk's final hidden state of position `n_past - 1`.
    fn h_last(&self) -> View {
        match self.dec.h_src {
            HSrc::State => self.h_last_state(),
            HSrc::Fin(r) => self.dec.hfin.add_f32(r * self.hp.n_embd),
        }
    }

    /// Where the snapshot-able copy of the last hidden state lives: the tail
    /// of the state buffer (only present with a draft head).
    pub(super) fn h_last_state(&self) -> View {
        self.state.at(self.plan.state - self.hp.n_embd * 4)
    }

    /// Bring everything to rest at `n_past`: reject a pending draft, fold an
    /// accepted one into the recurrent state, write its draft-head KV row,
    /// and put the last hidden state where snapshots copy it. After this the
    /// model is in exactly the state of plain token-by-token evaluation.
    pub(super) fn flush(&mut self) -> DevResult<()> {
        self.leave_wide()?;
        self.kspec_flush()?;
        self.reject_pending();
        self.fold_lag()?;
        if self.mtp.is_some() && self.kspec.is_none() {
            self.mtp_catch_up(None)?;
            if let HSrc::Fin(_) = self.dec.h_src {
                let (src, dst) = (self.h_last(), self.h_last_state());
                self.be.copy(src, dst, self.hp.n_embd * 4)?;
                self.dec.h_src = HSrc::State;
            }
        }
        Ok(())
    }

    pub(super) fn reject_pending(&mut self) {
        if self.dec.pending.take().is_some() {
            // the trunk KV rows at n_past hold the rejected token until the
            // next token overwrites them
            if !self.dec.dirty_rows.contains(&self.n_past) {
                self.dec.dirty_rows.push(self.n_past);
            }
        }
    }

    // ------------------------------------------------------- draft head

    /// The draft head on `n` rows: tokens at head positions `p0..p0 + n`
    /// with `h` (`[n][n_embd]`) the trunk hidden states of the positions
    /// before them. Writes the head's KV rows; with `draft` also runs the
    /// rest of the block for the last row and leaves its logits in
    /// `dec.logits` row 0, and with `keep_h` the head's final-normed hidden
    /// state in `dec.h` (what a chained draft step is fed).
    pub(super) fn mtp_rows(&mut self, tokens: &[u32], p0: usize, h: View, s: &MtpScratch, draft: bool, keep_h: bool) -> DevResult<()> {
        if self.mtp.as_ref().is_some_and(|m| m.tp2.is_some()) && self.tp2.is_some() {
            return self.mtp_rows_tp2(tokens, p0, Some(h), None, draft);
        }
        let GpuModel { be, hp, gguf, rope, output, dec: d, mtp, prof, .. } = self;
        let m = mtp.as_ref().expect("caller checked");
        let n = tokens.len();
        let e = hp.n_embd;
        let eps = hp.f_norm_rms_eps;
        let (kv_w, hd, nh, nkv) = (hp.n_embd_kv(), hp.n_embd_head_k, hp.n_head, hp.n_head_kv);
        let mut r = Run { be, prof: prof.as_mut(), trace: None, n };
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
        let emb = host_rows(gguf, &m.embed, tokens)?;
        op!("mtp embed", upload_f32(s.e, &emb));
        op!("mtp norm", norm(NormKind::Rms, s.e, e, s.e, n, e, Some(m.enorm), eps));
        op!("mtp norm", norm(NormKind::Rms, h, e, s.hn, n, e, Some(m.hnorm), eps));
        m.eh_e.apply(r.be, s.e, s.x, n)?;
        r.tick("mtp eh_proj")?;
        m.eh_h.apply_add(r.be, s.hn, s.x, s.x, s.e, n)?;
        r.tick("mtp eh_proj")?;
        op!("mtp norm", norm(NormKind::Rms, s.x, e, s.a, n, e, Some(m.attn_norm), eps));
        op!("mtp k, v", linear_dense(m.k, DType::F16, kv_w, e, s.a, s.k, n));
        op!("mtp k, v", linear_dense(m.v, DType::F16, kv_w, e, s.a, s.v, n));
        op!("mtp norm", norm(NormKind::Rms, s.k, hd, s.kn, n * nkv, hd, Some(m.k_norm), eps));
        op!("mtp rope/store", rope(s.kn, rope.at_f32(p0 * hp.n_rot), n, nkv, hd, hp.n_rot));
        let row = p0 * kv_w * 2;
        op!("mtp rope/store", store_f16(s.kn, View { buf: m.k_cache.buf, off: m.k_cache.off + row }, n * kv_w));
        op!("mtp rope/store", store_f16(s.v, View { buf: m.v_cache.buf, off: m.v_cache.off + row }, n * kv_w));
        if !draft {
            return Ok(());
        }
        // ---- the rest of the block, last row only
        let p = p0 + n - 1;
        let x = s.x.add_f32((n - 1) * e);
        let a = s.a.add_f32((n - 1) * e);
        m.q.apply(r.be, a, d.qf, 1)?;
        r.tick("mtp attn_q")?;
        op!("mtp norm", norm(NormKind::Rms, d.qf, 2 * hd, d.qn, nh, hd, Some(m.q_norm), eps));
        op!("mtp rope/store", rope(d.qn, rope.at_f32(p * hp.n_rot), 1, nh, hd, hp.n_rot));
        // (the decode pass's attention kernel: same result, faster on a deep cache)
        op!(
            "mtp attention",
            attention_pair(&AttnArgs { q: d.qn, k_cache: m.k_cache, v_cache: m.v_cache, out: d.ao, n_tok: 1, n_kv: p + 1, n_head: nh, n_head_kv: nkv, hd, scale: 1.0 / (hd as f32).sqrt() })
        );
        op!("mtp gate", sigmoid_mul(d.qf.add_f32(hd), 2 * hd, d.ao, d.ao, nh, hd));
        m.o.apply_add(r.be, d.ao, x, x, d.h, 1)?;
        r.tick("mtp attn_out")?;
        op!("mtp norm", norm(NormKind::Rms, x, e, d.h, 1, e, Some(m.post_norm), eps));
        if let (Some(hf), MtpGateUp::Glu(wa), MtpMat::Q(da)) = (&m.half, &m.gate_up, &m.down) {
            super::ffn_parts(r.be, hf, wa, da, d.h, x, [d.up, d.gate], [d.x, d.xh], 1, e)?;
            r.tick("mtp ffn (two parts)")?;
        } else {
            match &m.gate_up {
                MtpGateUp::Q6(w) => {
                    op!("mtp ffn gate+up", linear_q6k(w, d.h, &[(hp.n_ff, d.gate), (hp.n_ff, d.up)], 1, None));
                    op!("mtp gate", silu_mul(d.gate, d.up, d.up, hp.n_ff));
                }
                MtpGateUp::Glu(w) => {
                    op!("mtp ffn gate+up", linear_q_glu(w, d.h, d.up, 1));
                }
                MtpGateUp::Split(wg, wu) => {
                    wg.apply(r.be, d.h, d.gate, 1)?;
                    wu.apply(r.be, d.h, d.up, 1)?;
                    r.tick("mtp ffn gate+up")?;
                    op!("mtp gate", silu_mul(d.gate, d.up, d.up, hp.n_ff));
                }
            }
            m.down.apply_add(r.be, d.up, x, x, d.h, 1)?;
            r.tick("mtp ffn_down")?;
        }
        r.n = 1;
        let xin = r.norm_fold(x, d.h, d.xh, keep_h, e, m.head_norm, eps, output.fold)?;
        output.apply(r.be, xin, d.logits, 1)?;
        r.tick("mtp lm_head")?;
        Ok(())
    }

    fn mtp_scratch(&self) -> MtpScratch {
        let d = &self.dec;
        MtpScratch { e: d.me, hn: d.mhn, x: d.mx, a: d.xh, k: d.k, kn: d.kn, v: d.v }
    }

    /// Write the draft-head KV rows that are missing below `n_past` (the
    /// deferred row of an accepted draft) and, with `Some(token)`, the row
    /// of `token` at `n_past`; in that case the head also drafts and its
    /// logits are left in `dec.logits` row 0.
    fn mtp_catch_up(&mut self, token: Option<u32>) -> DevResult<()> {
        let p = self.n_past;
        let (rows, ahead) = {
            let m = self.mtp.as_ref().expect("caller checked");
            (m.rows, m.ahead)
        };
        // a row written ahead for another token than the one that came is void
        let rows = if rows == p + 1 && token.is_some() && ahead != token { p } else { rows.min(p + 1) };
        let s = self.mtp_scratch();
        let mut toks = Vec::with_capacity(2);
        let mut h = None;
        let mut p0 = p;
        if rows < p {
            // only ever one row behind: an accepted draft at p - 1, whose
            // previous hidden state is still in hfin row 0
            if rows + 1 != p || self.dec.h_src != HSrc::Fin(1) {
                return Err(decodrs_gpu::Error::Shape(format!("draft head KV cache is {} rows behind position {p}", p - rows)));
            }
            toks.push(self.history[p - 1]);
            h = Some(self.dec.hfin);
            p0 = p - 1;
        }
        match token {
            Some(t) if rows <= p => {
                toks.push(t);
                if h.is_none() {
                    h = Some(self.h_last());
                }
            }
            Some(_) => {
                // the row of this token exists; redo it to get the draft
                // (cannot happen in the engine's loop: one draft per token)
                toks.push(token.unwrap());
                h = Some(self.h_last());
            }
            None => {}
        }
        if toks.is_empty() {
            return Ok(());
        }
        self.mtp_rows(&toks, p0, h.unwrap(), &s, token.is_some(), false)?;
        let m = self.mtp.as_mut().unwrap();
        m.rows = p0 + toks.len();
        m.ahead = token;
        Ok(())
    }

    /// After a general pass of `tokens` at positions `p0..`: the draft
    /// head's KV rows for them, and the last hidden state into the state
    /// buffer. Uses the (now idle) activation arena.
    pub(super) fn mtp_after_chunk(&mut self, tokens: &[u32], p0: usize) -> DevResult<()> {
        if self.mtp.is_none() {
            return Ok(());
        }
        let n = tokens.len();
        let e = self.hp.n_embd;
        let eps = self.hp.f_norm_rms_eps;
        let s = &self.slots;
        let (sx, sh, sxh, st, sa1, sa4, sa5) = (s.x, s.h, s.xh, s.t, s.a1, s.a4, s.a5);
        let h_last = self.h_last_state();
        // hidden states of the previous positions: [h_last, h_0 .. h_{n-2}],
        // normed here (hnorm) straight into the scratch the head reads
        self.be.norm(NormKind::Rms, sx, e, sh, n, e, Some(self.out_norm), eps)?;
        let m = self.mtp.as_ref().unwrap();
        let hnorm = m.hnorm;
        // rows 1.. of the head's normed hidden input; row 0 comes from h_last
        // (mtp_rows norms `h` into `hn`; here the two pieces are normed by hand)
        self.be.norm(NormKind::Rms, h_last, e, sxh, 1, e, Some(hnorm), eps)?;
        if n > 1 {
            self.be.norm(NormKind::Rms, sh, e, sxh.add_f32(e), n - 1, e, Some(hnorm), eps)?;
        }
        self.mtp_rows_prenormed(tokens, p0, &MtpScratch { e: st, hn: sxh, x: sx, a: sxh, k: sa1, kn: sa4, v: sa5 })?;
        self.be.copy(sh.add_f32((n - 1) * e), h_last, e * 4)?;
        let m = self.mtp.as_mut().unwrap();
        m.rows = p0 + n;
        m.ahead = None;
        Ok(())
    }

    /// [`mtp_rows`](Self::mtp_rows) without the draft, for a chunk whose
    /// normed hidden input is already in `s.hn`. `s.a` may alias `s.hn`.
    fn mtp_rows_prenormed(&mut self, tokens: &[u32], p0: usize, s: &MtpScratch) -> DevResult<()> {
        if self.mtp.as_ref().is_some_and(|m| m.tp2.is_some()) && self.tp2.is_some() {
            return self.mtp_rows_tp2(tokens, p0, None, Some(s.hn), false);
        }
        let GpuModel { be, hp, gguf, rope, mtp, prof, .. } = self;
        let m = mtp.as_ref().expect("caller checked");
        let n = tokens.len();
        let e = hp.n_embd;
        let eps = hp.f_norm_rms_eps;
        let (kv_w, hd, nkv) = (hp.n_embd_kv(), hp.n_embd_head_k, hp.n_head_kv);
        let emb = host_rows(gguf, &m.embed, tokens)?;
        be.upload_f32(s.e, &emb)?;
        be.norm(NormKind::Rms, s.e, e, s.e, n, e, Some(m.enorm), eps)?;
        m.eh_e.apply(be, s.e, s.x, n)?;
        m.eh_h.apply_add(be, s.hn, s.x, s.x, s.e, n)?;
        be.norm(NormKind::Rms, s.x, e, s.a, n, e, Some(m.attn_norm), eps)?;
        be.linear_dense(m.k, DType::F16, kv_w, e, s.a, s.k, n)?;
        be.linear_dense(m.v, DType::F16, kv_w, e, s.a, s.v, n)?;
        be.norm(NormKind::Rms, s.k, hd, s.kn, n * nkv, hd, Some(m.k_norm), eps)?;
        be.rope(s.kn, rope.at_f32(p0 * hp.n_rot), n, nkv, hd, hp.n_rot)?;
        let row = p0 * kv_w * 2;
        be.store_f16(s.kn, View { buf: m.k_cache.buf, off: m.k_cache.off + row }, n * kv_w)?;
        be.store_f16(s.v, View { buf: m.v_cache.buf, off: m.v_cache.off + row }, n * kv_w)?;
        if let Some(p) = prof.as_mut() {
            be.sync()?;
            p.add("mtp kv rows (prefill)");
        }
        Ok(())
    }

    /// Symmetric 2-GPU TP=2 execution of the MTP draft head (`blk.64`):
    /// runs `eh_e` (dev 0) || `eh_h` (dev 1), 50/50 split attention, 50/50
    /// split FFN, and split LM head with zero cross-GPU copies of `d.h`.
    /// When `prenormed_hn` is `Some`, reads it directly on device 1 without
    /// touching `slots.h` (used by `mtp_after_chunk`).
    fn mtp_rows_tp2(&mut self, tokens: &[u32], p0: usize, h_raw: Option<View>, prenormed_hn: Option<View>, draft: bool) -> DevResult<()> {
        let GpuModel { be, hp, gguf, rope, output, dec: d, mtp, prof, slots: s0, tp2, .. } = self;
        let m = mtp.as_ref().expect("caller checked");
        let mt = m.tp2.as_ref().expect("caller checked");
        let s1 = &tp2.as_ref().expect("caller checked").slots1;
        let n = tokens.len();
        let e = hp.n_embd;
        let eps = hp.f_norm_rms_eps;
        let (kv_h, hd, nh_h, nkv_h) = (hp.n_embd_kv() / 2, hp.n_embd_head_k, hp.n_head / 2, hp.n_head_kv / 2);
        let mut r = Run { be, prof: prof.as_mut(), trace: None, n };
        if let Some(p) = r.prof.as_deref_mut() {
            r.be.sync()?;
            p.last = Some(Instant::now());
        }

        // ---- eh_proj: `eh_e @ enorm(emb)` on dev 0 || `eh_h @ hnorm(h)` on dev 1
        let emb = host_rows(gguf, &m.embed, tokens)?;
        r.be.zero(s0.x, n * e * 4)?;
        r.be.on_device(Some(0))?;
        r.be.upload_f32(s0.t, &emb)?;
        r.be.norm(NormKind::Rms, s0.t, e, s0.t, n, e, Some(m.enorm), eps)?;
        r.be.linear_q(&mt.eh_e, s0.t, s0.a0, n)?;
        r.be.on_device(Some(1))?;
        let hn_v = match prenormed_hn {
            Some(hn) => hn,
            None => {
                r.be.norm(NormKind::Rms, h_raw.unwrap(), e, s1.h, n, e, Some(m.hnorm), eps)?;
                s1.h
            }
        };
        r.be.linear_q(&mt.eh_h, hn_v, s1.t, n)?;
        r.be.on_device(None)?;
        r.be.all_reduce_add(s0.a0, s1.t, s0.x, n * e)?;
        r.tick("mtp tp2 eh_proj")?;

        // ---- KV rows (both GPUs concurrently, `n` rows)
        let row = p0 * kv_h * 2;
        let cs = rope.at_f32(p0 * hp.n_rot);
        let kv_views = [(s0.t, s0.a1, s0.a4, s0.a5), (s1.h, s1.a1, s1.a4, s1.a5)];
        for (dev_idx, &(a_v, k_v, kn_v, v_v)) in kv_views.iter().enumerate() {
            r.be.on_device(Some(dev_idx))?;
            r.be.norm(NormKind::Rms, s0.x, e, a_v, n, e, Some(m.attn_norm), eps)?;
            r.be.linear_dense(mt.k[dev_idx], DType::F16, kv_h, e, a_v, k_v, n)?;
            r.be.linear_dense(mt.v[dev_idx], DType::F16, kv_h, e, a_v, v_v, n)?;
            r.be.norm(NormKind::Rms, k_v, hd, kn_v, n * nkv_h, hd, Some(m.k_norm), eps)?;
            r.be.rope(kn_v, cs, n, nkv_h, hd, hp.n_rot)?;
            r.be.store_f16(kn_v, View { buf: mt.k_cache[dev_idx].buf, off: mt.k_cache[dev_idx].off + row }, n * kv_h)?;
            r.be.store_f16(v_v, View { buf: mt.v_cache[dev_idx].buf, off: mt.v_cache[dev_idx].off + row }, n * kv_h)?;
        }
        r.be.on_device(None)?;
        r.tick("mtp tp2 kv")?;
        if !draft {
            return Ok(());
        }

        // ---- attention Q + O (last row only, both GPUs concurrently)
        let p = p0 + n - 1;
        let x_last = s0.x.add_f32((n - 1) * e);
        let a_last = [s0.t.add_f32((n - 1) * e), s1.h.add_f32((n - 1) * e)];
        let qo_views = [(s0.a0, s0.a2, s0.a3, s0.t), (s1.a0, s1.a2, s1.a3, s1.t)];
        let cs_p = rope.at_f32(p * hp.n_rot);
        for (dev_idx, &(qf_v, qn_v, ao_v, t_v)) in qo_views.iter().enumerate() {
            r.be.on_device(Some(dev_idx))?;
            r.be.linear_q(&mt.q[dev_idx], a_last[dev_idx], qf_v, 1)?;
            r.be.norm(NormKind::Rms, qf_v, 2 * hd, qn_v, nh_h, hd, Some(m.q_norm), eps)?;
            r.be.rope(qn_v, cs_p, 1, nh_h, hd, hp.n_rot)?;
            r.be.attention_pair(&AttnArgs {
                q: qn_v,
                k_cache: mt.k_cache[dev_idx],
                v_cache: mt.v_cache[dev_idx],
                out: ao_v,
                n_tok: 1,
                n_kv: p + 1,
                n_head: nh_h,
                n_head_kv: nkv_h,
                hd,
                scale: 1.0 / (hd as f32).sqrt(),
            })?;
            r.be.sigmoid_mul(qf_v.add_f32(hd), 2 * hd, ao_v, ao_v, nh_h, hd)?;
            r.be.linear_q(&mt.o[dev_idx], ao_v, t_v, 1)?;
        }
        r.be.on_device(None)?;
        r.be.all_reduce_add(s0.t, s1.t, x_last, e)?;
        r.tick("mtp tp2 attn")?;

        // ---- FFN (both GPUs concurrently, exact 50/50)
        let ffn_views = [(s0.xh, s0.up, s0.t), (s1.h, s1.up, s1.t)];
        for (dev_idx, &(h_v, up_v, t_v)) in ffn_views.iter().enumerate() {
            r.be.on_device(Some(dev_idx))?;
            r.be.norm(NormKind::Rms, x_last, e, h_v, 1, e, Some(m.post_norm), eps)?;
            r.be.linear_q_glu(&mt.glu[dev_idx], h_v, up_v, 1)?;
            r.be.linear_q(&mt.down[dev_idx], up_v, t_v, 1)?;
        }
        r.be.on_device(None)?;
        r.be.all_reduce_add(s0.t, s1.t, x_last, e)?;
        r.tick("mtp tp2 ffn")?;

        // ---- head_norm + LM head (`d.h` stays on dev 1 for `keep_h`)
        r.be.on_device(Some(1))?;
        r.be.norm(NormKind::Rms, x_last, e, d.h, 1, e, Some(m.head_norm), eps)?;
        match &output.mat {
            StackW::Split([wa, wb]) => {
                r.be.on_device(Some(0))?;
                r.be.norm(NormKind::Rms, x_last, e, s0.t, 1, e, Some(m.head_norm), eps)?;
                r.be.on_device(None)?;
                let ops = [QLinear { w: *wb, x: s0.t, y: d.logits.add_f32(wa.rows) }, QLinear { w: *wa, x: d.h, y: d.logits }];
                r.be.linear_q_many(&ops, 1)?;
            }
            _ => {
                r.be.on_device(None)?;
                output.apply(r.be, d.h, d.logits, 1)?;
            }
        }
        r.tick("mtp tp2 lm_head")?;
        Ok(())
    }

    // ------------------------------------------------ Forward's draft API

    /// Logical position including accepted K-quant drafts whose recurrent
    /// update is deferred to the next verification pass or `flush`.
    pub(super) fn logical_n_past(&self) -> usize {
        self.n_past + self.kspec.as_ref().map_or(0, |k| k.pre.len())
    }

    /// Snapshots above `p0` survive tokens evaluated at `p0..` only if they
    /// were taken with those tokens there.
    pub(super) fn check_snapshots_at(&mut self, p0: usize, tokens: &[u32]) {
        for s in self.snapshots.values_mut().filter(|s| s.valid && s.tokens.len() > p0) {
            let n = (s.tokens.len() - p0).min(tokens.len());
            if s.tokens[p0..p0 + n] != tokens[..n] {
                s.valid = false;
            }
        }
        self.dec.dirty_rows.retain(|r| !(p0..p0 + tokens.len()).contains(r));
    }

    /// Snapshots above `n_past` survive a token evaluated at `n_past` only
    /// if they were taken with that token there.
    pub(super) fn check_snapshots(&mut self, tokens: &[u32]) {
        self.check_snapshots_at(self.n_past, tokens);
    }

    pub(super) fn check_token(&self, t: u32) -> Result<(), String> {
        if t as usize >= self.hp.n_vocab {
            return Err(format!("token id {t} out of range (n_vocab {})", self.hp.n_vocab));
        }
        Ok(())
    }

    /// Row `row` of the decode pass's logits: all of them (`k == 0`), or a
    /// superset of the `k` best picked on the device.
    fn download_logits(&mut self, row: usize, k: usize) -> Result<Logits, String> {
        self.download_logits_at(self.dec.logits.add_f32(row * self.hp.n_vocab), k)
    }

    /// [`download_logits`](Self::download_logits) of the row at `v`.
    pub(super) fn download_logits_at(&mut self, v: View, k: usize) -> Result<Logits, String> {
        let n = self.hp.n_vocab;
        let r = if k == 0 || k >= n {
            let mut logits = vec![0f32; n];
            self.be.download(v, decodrs_gpu::host::f32_bytes_mut(&mut logits)).map(|_| Logits::Dense(logits))
        } else {
            self.be.top_candidates(v, n, k).map(Logits::Sparse)
        };
        if let Some(p) = self.prof.as_mut() {
            p.add("download logits");
        }
        r.map_err(|e| {
            self.poisoned = true;
            e.to_string()
        })
    }

    /// One or two tokens through the decode pass (no speculation): what
    /// `eval` does for short inputs. Returns the last token's logits.
    pub(super) fn eval_decode(&mut self, tokens: &[u32], k: usize) -> Result<Logits, String> {
        self.reject_pending();
        self.check_snapshots(tokens);
        let run = |m: &mut Self| -> DevResult<()> {
            m.leave_wide()?;
            if m.mtp.is_some() {
                // the head's row of the first token (its previous hidden state
                // is overwritten by this pass); nothing to do after a draft
                // step for the same token
                let (rows, ahead) = (m.mtp.as_ref().unwrap().rows, m.mtp.as_ref().unwrap().ahead);
                if !(rows == m.n_past + 1 && ahead == Some(tokens[0])) {
                    m.mtp_catch_up(None)?;
                    let (s, h) = (m.mtp_scratch(), m.h_last());
                    m.mtp_rows(&tokens[..1], m.n_past, h, &s, false, false)?;
                    m.mtp.as_mut().unwrap().rows = m.n_past + 1;
                } else {
                    m.mtp_catch_up(None)?;
                }
                m.mtp.as_mut().unwrap().ahead = None;
            }
            m.forward_decode(tokens, false)?;
            if m.mtp.is_some() && tokens.len() == 2 {
                // second token: previous hidden state is hfin row 0
                let (s, h) = (m.mtp_scratch(), m.dec.hfin);
                m.mtp_rows(&tokens[1..], m.n_past + 1, h, &s, false, false)?;
                m.mtp.as_mut().unwrap().rows = m.n_past + 2;
            }
            Ok(())
        };
        if let Err(e) = run(self) {
            self.poisoned = true;
            return Err(e.to_string());
        }
        self.dec.lag = false;
        self.dec.h_src = HSrc::Fin(tokens.len() - 1);
        self.n_past += tokens.len();
        self.history.extend_from_slice(tokens);
        self.download_logits(tokens.len() - 1, k)
    }

    pub(super) fn draft_impl(&mut self, token: u32) -> Result<Option<u32>, String> {
        self.draft_step(token, false).map(|d| d.map(|d| d.0))
    }

    /// [`Forward::draft`](decodrs_api::Forward::draft), also returning the
    /// draft head's logits (`n_vocab`; the draft is their arg-max). For
    /// tests and diagnostics: it reads the whole row back.
    pub fn draft_with_logits(&mut self, token: u32) -> Result<Option<(u32, Vec<f32>)>, String> {
        self.draft_step(token, true)
    }

    fn draft_step(&mut self, token: u32, want_logits: bool) -> Result<Option<(u32, Vec<f32>)>, String> {
        if self.kspec.is_some() {
            let (drafts, logits) = self.kspec_draft_step(token, 1, want_logits)?;
            return Ok(drafts.into_iter().next().map(|d| (d, logits)));
        }
        if self.mtp.is_none() || !self.dec.enabled {
            return Ok(None);
        }
        if self.poisoned {
            return Err("a device error interrupted an earlier eval; reset() or restore() first".into());
        }
        self.check_token(token)?;
        // the drafted token needs a position of its own
        if self.n_past + 2 > self.opts.n_ctx {
            return Ok(None);
        }
        self.reject_pending();
        // the head's KV row at n_past is about to be (re)written for `token`
        self.check_snapshots(&[token]);
        let run = |m: &mut Self| -> DevResult<(u32, Vec<f32>)> {
            m.leave_wide()?;
            m.mtp_catch_up(Some(token))?;
            let (v, n) = (m.dec.logits, m.hp.n_vocab);
            let d = m.be.argmax(v, n)?;
            if let Some(p) = m.prof.as_mut() {
                p.add("mtp argmax");
            }
            let logits = if want_logits { m.be.download_f32(v, n)? } else { Vec::new() };
            Ok((d, logits))
        };
        match run(self) {
            Ok(d) => Ok(Some(d)),
            Err(e) => {
                self.poisoned = true;
                Err(e.to_string())
            }
        }
    }

    pub(super) fn eval_draft_impl(&mut self, token: u32, draft: u32, k: usize) -> Result<Logits, String> {
        if self.kspec.is_some() {
            return self.kspec_eval(token, &[draft], k);
        }
        if !self.dec.enabled {
            return self.eval_impl(&[token], None).map(Logits::Dense);
        }
        if self.poisoned {
            return Err("a device error interrupted an earlier eval; reset() or restore() first".into());
        }
        self.check_token(token)?;
        self.check_token(draft)?;
        if self.n_past + 2 > self.opts.n_ctx {
            return Err(format!("context overflow: 2 tokens at position {} exceed n_ctx {}", self.n_past, self.opts.n_ctx));
        }
        self.reject_pending();
        // only `token` is committed; the draft's rows are dirt until accepted
        self.check_snapshots(&[token]);
        let run = |m: &mut Self| -> DevResult<()> {
            m.leave_wide()?;
            if m.mtp.is_some() {
                let (rows, ahead) = (m.mtp.as_ref().unwrap().rows, m.mtp.as_ref().unwrap().ahead);
                if !(rows == m.n_past + 1 && ahead == Some(token)) {
                    // no draft step ran for this token: write its row now
                    m.mtp_catch_up(None)?;
                    let (s, h) = (m.mtp_scratch(), m.h_last());
                    m.mtp_rows(&[token], m.n_past, h, &s, false, false)?;
                    m.mtp.as_mut().unwrap().rows = m.n_past + 1;
                }
                m.mtp.as_mut().unwrap().ahead = None;
            }
            m.forward_decode(&[token, draft], true)
        };
        if let Err(e) = run(self) {
            self.poisoned = true;
            return Err(e.to_string());
        }
        self.dec.lag = false;
        self.dec.h_src = HSrc::Fin(0);
        self.n_past += 1;
        self.history.push(token);
        self.dec.pending = Some(draft);
        self.download_logits(0, k)
    }

    pub(super) fn accept_draft_impl(&mut self, k: usize) -> Result<Logits, String> {
        let Some(draft) = self.dec.pending.take() else {
            return Err("no speculative token is pending".into());
        };
        if self.poisoned {
            return Err("a device error interrupted an earlier eval; reset() or restore() first".into());
        }
        // now it is a committed token at n_past
        self.check_snapshots(&[draft]);
        self.dec.lag = true;
        self.dec.h_src = HSrc::Fin(1);
        self.n_past += 1;
        self.history.push(draft);
        self.download_logits(1, k)
    }

    // ----------------------------------------- block-quantised MTP (KSpec)

    /// Scratch views for K-quant MTP passes (up to `chunk_capacity` rows;
    /// completely disjoint from `slots.logits` and `kspec.hfin`).
    fn kspec_mtp_scratch(&self) -> MtpScratch {
        let s = &self.slots;
        MtpScratch { e: s.t, hn: s.xh, x: s.x, a: s.h, k: s.a1, kn: s.a4, v: s.a5 }
    }

    /// True while drafts of a K-quant speculative pass await accept or reject.
    pub(super) fn kspec_pending(&self) -> bool {
        self.kspec.as_ref().is_some_and(|k| !k.pending.is_empty())
    }

    /// Drop pending K-quant drafts: their KV rows stay dirty until overwritten.
    pub(super) fn kspec_reject(&mut self) {
        let Some(k) = self.kspec.as_mut() else { return };
        let base = self.n_past + k.pre.len();
        for i in 0..k.pending.len() {
            let r = base + i;
            if !self.dec.dirty_rows.contains(&r) {
                self.dec.dirty_rows.push(r);
            }
        }
        k.pending.clear();
    }

    /// Bring K-quant speculative state to rest: reject pending drafts, write
    /// any deferred MTP KV rows for accepted drafts, park the last trunk hidden
    /// state in `h_last_state()`, and fold `pre` through the trunk.
    pub(super) fn kspec_flush(&mut self) -> DevResult<()> {
        self.kspec_reject();
        let Some(k) = self.kspec.as_mut() else { return Ok(()) };
        let pass_p0 = k.pass_p0.take();
        let pre = std::mem::take(&mut k.pre);
        let hfin = k.hfin;
        k.next_row = 0;
        let Some(p0) = pass_p0 else {
            return Ok(());
        };
        let e = self.hp.n_embd;
        let target_rows = p0 + 1 + pre.len();
        if let Some(m) = self.mtp.as_ref() {
            if !pre.is_empty() && m.rows < target_rows {
                let ms = self.kspec_mtp_scratch();
                self.mtp_rows(&pre, p0 + 1, hfin.into(), &ms, false, false)?;
            }
            let m = self.mtp.as_mut().unwrap();
            m.rows = target_rows;
            m.ahead = None;
        }
        let dst = self.h_last_state();
        self.be.copy(hfin.at_f32(pre.len() * e), dst, e * 4)?;
        if !pre.is_empty() {
            self.check_snapshots(&pre);
            self.forward(&pre, 0, 0, None)?;
            self.n_past += pre.len();
            self.history.extend_from_slice(&pre);
        }
        Ok(())
    }

    /// Up to `n` chained drafts for the tokens after `token` on a block-quantised
    /// model with an MTP draft head.
    pub(super) fn kspec_draft_step(&mut self, token: u32, n: usize, want_logits: bool) -> Result<(Vec<u32>, Vec<f32>), String> {
        if self.kspec.is_none() || self.mtp.is_none() {
            return Ok((Vec::new(), Vec::new()));
        }
        if self.poisoned {
            return Err("a device error interrupted an earlier eval; reset() or restore() first".into());
        }
        self.check_token(token)?;
        self.kspec_reject();
        let mut logical_p = self.logical_n_past();
        let n = n.min(MAX_LOGIT_ROWS - 1).min(self.opts.n_ctx.saturating_sub(logical_p + 1));
        if n == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let pre_len = self.kspec.as_ref().unwrap().pre.len();
        if pre_len + 1 + n > self.chunk_capacity {
            if let Err(e) = self.kspec_flush() {
                self.poisoned = true;
                return Err(e.to_string());
            }
            logical_p = self.logical_n_past();
        }
        if 1 + n > self.chunk_capacity {
            return Ok((Vec::new(), Vec::new()));
        }
        self.check_snapshots_at(logical_p, &[token]);
        let run = |m: &mut Self| -> DevResult<(Vec<u32>, Vec<f32>)> {
            m.be.set_pass_replay_paused(false)?;
            let (toks, p_first, h) = {
                let k = m.kspec.as_ref().unwrap();
                match k.pass_p0 {
                    Some(p0) => {
                        let mut toks = Vec::with_capacity(k.pre.len() + 1);
                        toks.extend_from_slice(&k.pre);
                        toks.push(token);
                        (toks, p0 + 1, k.hfin.into())
                    }
                    None => (vec![token], m.n_past, m.h_last_state()),
                }
            };
            let ms = m.kspec_mtp_scratch();
            m.mtp_rows(&toks, p_first, h, &ms, true, n > 1)?;
            {
                let head = m.mtp.as_mut().unwrap();
                head.rows = logical_p + 1;
                head.ahead = Some(token);
            }
            let v = m.dec.logits;
            let first = m.argmax_logits(v)?;
            if let Some(p) = m.prof.as_mut() {
                p.add("mtp argmax");
            }
            let logits = if want_logits {
                let mut l = vec![0f32; m.hp.n_vocab];
                match m.output_split_rows() {
                    Some((ra, _rb)) => {
                        m.be.download(v, decodrs_gpu::host::f32_bytes_mut(&mut l[..ra]))?;
                        m.be.download(v.add_f32(ra), decodrs_gpu::host::f32_bytes_mut(&mut l[ra..]))?;
                    }
                    None => m.be.download(v, decodrs_gpu::host::f32_bytes_mut(&mut l))?,
                }
                l
            } else {
                Vec::new()
            };
            let mut drafts = Vec::with_capacity(n);
            drafts.push(first);
            while drafts.len() < n {
                let pos = logical_p + drafts.len();
                if !m.dec.dirty_rows.contains(&pos) {
                    m.dec.dirty_rows.push(pos);
                }
                let (g, h) = (*drafts.last().unwrap(), m.dec.h);
                m.mtp_rows(&[g], pos, h, &ms, true, drafts.len() + 1 < n)?;
                drafts.push(m.argmax_logits(v)?);
                if let Some(p) = m.prof.as_mut() {
                    p.add("mtp argmax");
                }
            }
            Ok((drafts, logits))
        };
        run(self).map_err(|e| {
            self.poisoned = true;
            e.to_string()
        })
    }

    /// Evaluate `[pre..., token, drafts...]` in one general pass, committing
    /// `pre` and `token` and leaving `drafts` pending for `kspec_accept` / `kspec_reject`.
    pub(super) fn kspec_eval(&mut self, token: u32, drafts: &[u32], k: usize) -> Result<Logits, String> {
        if self.poisoned {
            return Err("a device error interrupted an earlier eval; reset() or restore() first".into());
        }
        self.check_token(token)?;
        for &d in drafts {
            self.check_token(d)?;
        }
        let logit_rows = 1 + drafts.len();
        if logit_rows > MAX_LOGIT_ROWS {
            return Err(format!("at most {} drafts per pass", MAX_LOGIT_ROWS - 1));
        }
        self.kspec_reject();
        let logical_p = self.logical_n_past();
        if logical_p + logit_rows > self.opts.n_ctx {
            return Err(format!("context overflow: {logit_rows} tokens at position {logical_p} exceed n_ctx {}", self.opts.n_ctx));
        }
        if self.kspec.as_ref().unwrap().pre.len() + logit_rows > self.chunk_capacity {
            if let Err(e) = self.kspec_flush() {
                self.poisoned = true;
                return Err(e.to_string());
            }
        }
        if logit_rows > self.chunk_capacity {
            return Err(format!("a pass takes 1..={} tokens, not {logit_rows}", self.chunk_capacity));
        }
        let logical_p = self.logical_n_past();
        let pre = self.kspec.as_ref().unwrap().pre.clone();
        let nc = pre.len() + 1;
        let mut tokens = Vec::with_capacity(nc + drafts.len());
        tokens.extend_from_slice(&pre);
        tokens.push(token);
        tokens.extend_from_slice(drafts);
        let run = |m: &mut Self| -> DevResult<()> {
            if let Some(head) = m.mtp.as_ref() {
                if !(head.rows == logical_p + 1 && head.ahead == Some(token)) {
                    let (toks, p_first, h) = {
                        let ks = m.kspec.as_ref().unwrap();
                        match ks.pass_p0 {
                            Some(p0) => (tokens[..nc].to_vec(), p0 + 1, ks.hfin.into()),
                            None => (vec![token], m.n_past, m.h_last_state()),
                        }
                    };
                    let ms = m.kspec_mtp_scratch();
                    m.mtp_rows(&toks, p_first, h, &ms, false, false)?;
                    m.mtp.as_mut().unwrap().rows = logical_p + 1;
                }
                m.mtp.as_mut().unwrap().ahead = None;
            }
            m.check_snapshots(&tokens[..nc]);
            m.forward(&tokens, logit_rows, drafts.len(), None)?;
            let hfin = m.kspec.as_ref().unwrap().hfin;
            let bytes = logit_rows * m.hp.n_embd * 4;
            m.be.copy(m.slots.h, hfin.into(), bytes)
        };
        if let Err(e) = run(self) {
            self.poisoned = true;
            return Err(e.to_string());
        }
        self.n_past += nc;
        self.history.extend_from_slice(&tokens[..nc]);
        let ks = self.kspec.as_mut().unwrap();
        ks.pre.clear();
        ks.pending = drafts.to_vec();
        ks.next_row = 1;
        ks.logit_rows = logit_rows;
        ks.pass_p0 = Some(self.n_past - 1);
        self.download_logits_row(self.slots.logits, logit_rows, 0, k)
    }

    /// Commit the next pending K-quant draft and return the logits after it.
    pub(super) fn kspec_accept(&mut self, k: usize) -> Result<Logits, String> {
        if self.poisoned {
            return Err("a device error interrupted an earlier eval; reset() or restore() first".into());
        }
        let (draft, row, logit_rows) = {
            let ks = self.kspec.as_mut().expect("caller checked");
            if ks.pending.is_empty() {
                return Err("no speculative token is pending".into());
            }
            let d = ks.pending.remove(0);
            let r = ks.next_row;
            ks.next_row += 1;
            (d, r, ks.logit_rows)
        };
        let pos = self.logical_n_past();
        self.check_snapshots_at(pos, &[draft]);
        self.kspec.as_mut().unwrap().pre.push(draft);
        self.download_logits_row(self.slots.logits, logit_rows, row, k)
    }
}

