//! Symmetric 2-GPU tensor parallelism (`TP=2`) for block-quantised `qwen35`.
//!
//! Every layer — all GDN mixers, all Attention mixers, and all FFNs — is split
//! 50/50 across devices 0 and 1 with zero weight duplication:
//!
//! * **GDN mixer**: Q/K heads `0..hk/2` and V heads `{r*hk + j | 0 <= j < hk/2}`
//!   live on device 0; the complementary heads live on device 1. Because every
//!   GDN kernel pairs V-head `h` with Q/K-head `h % hk`, the local modulo
//!   `h_local % (hk/2)` preserves the exact original head pairing, and each
//!   contiguous chunk of `(hk/2) * d` columns of `ssm_out.weight` slices whole
//!   quantisation superblocks without dequant/requant.
//! * **Attention mixer**: Q heads `0..nh/2` and KV heads `0..nkv/2` live on
//!   device 0 (with half of the KV cache); the upper half lives on device 1.
//! * **FFN**: `ffn_gate`/`ffn_up` rows and `ffn_down` columns split 50/50 at a
//!   256-column boundary with no duplicate copy.
//!
//! Both cards hold a bit-identical mirrored residual stream `x`; after each
//! mixer and each FFN, [`Backend::all_reduce_add`] exchanges the partial
//! outputs in full-duplex and updates `x = (t0 + t1) + x` in identical operand
//! order on both cards.

use std::time::Instant;

use decodrs_gguf::{ggml_type, GgufFile, TensorInfo};
use decodrs_gpu::qmat::QFmt;
use decodrs_gpu::{AttnArgs, AttnPrep, Backend, Buf, DType, GdnArgs, NormKind, QLinear, QMat, View};

use super::{dev, tensor, unsupported, Dense, DevResult, GpuModel, GpuOptions, Params, Run, StackW, MAX_LOGIT_ROWS};
use crate::cpu::TraceItem;
use crate::hparams::{Hparams, ModelError};

/// Half-width activation scratch views for device 1 (device 0 uses `slots`).
pub(super) struct Tp2Slots {
    #[allow(dead_code)]
    arena: Buf,
    pub(super) h: View,
    pub(super) t: View,
    pub(super) a0: View,
    pub(super) a1: View,
    pub(super) a2: View,
    pub(super) a3: View,
    pub(super) a4: View,
    pub(super) a5: View,
    pub(super) up: View,
}

/// One device's half of a GDN mixer.
struct GdnHalf {
    qkv: QMat,
    gate: QMat,
    /// `[ssm_alpha, ssm_beta]` when block-quantised.
    gates_q: Option<[QMat; 2]>,
    alpha: Dense,
    beta: Dense,
    alpha_beta_stacked: bool,
    conv: View,
    dt_bias: View,
    a: View,
    norm: View,
    out: QMat,
    conv_state: View,
    s_state: View,
}

/// One device's half of an Attention mixer.
struct AttnHalf {
    q: QMat,
    k: QMat,
    v: QMat,
    out: QMat,
    q_norm: View,
    k_norm: View,
    k_cache: View,
    v_cache: View,
}

enum MixerTp2 {
    Gdn(Box<[GdnHalf; 2]>),
    Attn(Box<[AttnHalf; 2]>),
}

struct FfnTp2 {
    glu: [QMat; 2],
    down: [QMat; 2],
}

struct LayerTp2 {
    attn_norm: View,
    post_norm: View,
    mixer: MixerTp2,
    ffn: FfnTp2,
}

/// All symmetric TP=2 state owned by [`GpuModel`].
pub(super) struct Tp2 {
    layers: Vec<LayerTp2>,
    pub(super) slots1: Tp2Slots,
    #[allow(dead_code)]
    kv: [Buf; 2],
}

fn dense_type(t: &TensorInfo) -> Option<DType> {
    match t.ggml_type {
        ggml_type::F32 => Some(DType::F32),
        ggml_type::F16 => Some(DType::F16),
        ggml_type::BF16 => Some(DType::BF16),
        _ => None,
    }
}

/// Whether this block-quantised model can run in symmetric 2-GPU TP=2 mode.
pub(super) fn can_tp2(g: &GgufFile, hp: &Hparams, ptq: bool, devices: usize, replicas: usize) -> bool {
    if devices != 2 || replicas != 1 || ptq || hp.hadamard.is_some() {
        return false;
    }
    if std::env::var("DECODRS_TP2").is_ok_and(|v| v == "0") {
        return false;
    }
    let e = hp.n_embd;
    let n_ff = hp.n_ff;
    let (conv_dim, value_dim, attn_w, kv_w) = (hp.gdn_conv_dim(), hp.gdn_value_dim(), hp.n_embd_attn(), hp.n_embd_kv());
    let (nk, nv, d) = (hp.gdn_k_heads(), hp.gdn_v_heads(), hp.gdn_head_dim());
    let (nh, nkv, hd) = (hp.n_head, hp.n_head_kv, hp.n_embd_head_k);
    let q_ok = |name: &str, cols: usize, rows: usize| -> Option<QFmt> {
        let t = g.tensor(name)?;
        let fmt = QFmt::from_ggml(t.ggml_type)?;
        (t.dims == [cols as u64, rows as u64] && cols.is_multiple_of(fmt.col_multiple())).then_some(fmt)
    };
    for il in 0..hp.n_layer {
        let n = |s: &str| format!("blk.{il}.{s}.weight");
        if hp.is_recurrent(il) {
            if nk < 2 || !nk.is_multiple_of(2) || nv < 2 || !nv.is_multiple_of(2) || !nv.is_multiple_of(nk) {
                return false;
            }
            let nk_h = nk / 2;
            if q_ok(&n("attn_qkv"), e, conv_dim).is_none() || q_ok(&n("attn_gate"), e, value_dim).is_none() {
                return false;
            }
            let Some(out_fmt) = q_ok(&n("ssm_out"), value_dim, e) else { return false };
            if !(nk_h * d).is_multiple_of(out_fmt.col_multiple()) {
                return false;
            }
            let (Some(ta), Some(tb)) = (g.tensor(&n("ssm_alpha")), g.tensor(&n("ssm_beta"))) else { return false };
            if ta.dims != [e as u64, nv as u64] || tb.dims != [e as u64, nv as u64] {
                return false;
            }
            let both_q = match (QFmt::from_ggml(ta.ggml_type), QFmt::from_ggml(tb.ggml_type)) {
                (Some(fa), Some(fb)) => e.is_multiple_of(fa.col_multiple()) && e.is_multiple_of(fb.col_multiple()),
                _ => false,
            };
            let both_dense = dense_type(ta).is_some() && dense_type(tb).is_some();
            if !both_q && !both_dense {
                return false;
            }
        } else {
            if nh < 2 || !nh.is_multiple_of(2) || nkv < 2 || !nkv.is_multiple_of(2) || !nh.is_multiple_of(nkv) {
                return false;
            }
            let nh_h = nh / 2;
            if q_ok(&n("attn_q"), e, 2 * attn_w).is_none() || q_ok(&n("attn_k"), e, kv_w).is_none() || q_ok(&n("attn_v"), e, kv_w).is_none() {
                return false;
            }
            let Some(out_fmt) = q_ok(&n("attn_output"), attn_w, e) else { return false };
            if !(nh_h * hd).is_multiple_of(out_fmt.col_multiple()) {
                return false;
            }
        }
        let Some(g_fmt) = q_ok(&n("ffn_gate"), e, n_ff) else { return false };
        let Some(u_fmt) = q_ok(&n("ffn_up"), e, n_ff) else { return false };
        let Some(d_fmt) = q_ok(&n("ffn_down"), n_ff, e) else { return false };
        let unit = d_fmt.col_multiple().max(256);
        if g_fmt != u_fmt || !n_ff.is_multiple_of(unit) || n_ff < 2 * unit {
            return false;
        }
    }
    true
}

/// V-head index ranges `[a..b)` assigned to `half` (`0` or `1`) so that
/// `h_local % (nk / 2)` matches the original `h % nk` Q/K pairing.
fn v_head_ranges(nk: usize, nv: usize, half: usize) -> Vec<(usize, usize)> {
    let nk_h = nk / 2;
    let rep = nv / nk;
    (0..rep)
        .map(|r| {
            let s = r * nk + half * nk_h;
            (s, s + nk_h)
        })
        .collect()
}

fn qkv_row_ranges(nk: usize, nv: usize, d: usize, half: usize) -> Vec<(usize, usize)> {
    let nk_h = nk / 2;
    let rep = nv / nk;
    let mut out = Vec::with_capacity(2 + rep);
    out.push((half * nk_h * d, (half + 1) * nk_h * d));
    out.push(((nk + half * nk_h) * d, (nk + (half + 1) * nk_h) * d));
    for r in 0..rep {
        let s = (2 * nk + r * nk + half * nk_h) * d;
        out.push((s, s + nk_h * d));
    }
    out
}

fn slice_rows(raw: &[u8], row_bytes: usize, ranges: &[(usize, usize)]) -> Vec<u8> {
    let total: usize = ranges.iter().map(|(a, b)| (b - a) * row_bytes).sum();
    let mut out = Vec::with_capacity(total);
    for &(a, b) in ranges {
        out.extend_from_slice(&raw[a * row_bytes..b * row_bytes]);
    }
    out
}

pub(super) fn slice_cols(raw: &[u8], fmt: QFmt, total_cols: usize, col_ranges: &[(usize, usize)]) -> Vec<u8> {
    let row_bytes = fmt.mat_bytes(1, total_cols, 1);
    let spans: Vec<(usize, usize)> = col_ranges.iter().map(|&(a, b)| (fmt.mat_bytes(1, a, 1), fmt.mat_bytes(1, b - a, 1))).collect();
    let out_row: usize = spans.iter().map(|&(_, l)| l).sum();
    let n_rows = raw.len() / row_bytes;
    let mut out = Vec::with_capacity(n_rows * out_row);
    for row in raw.chunks_exact(row_bytes) {
        for &(skip, len) in &spans {
            out.extend_from_slice(&row[skip..skip + len]);
        }
    }
    out
}

fn slice_f32_ranges(src: &[f32], stride: usize, ranges: &[(usize, usize)]) -> Vec<f32> {
    let total: usize = ranges.iter().map(|(a, b)| (b - a) * stride).sum();
    let mut out = Vec::with_capacity(total);
    for &(a, b) in ranges {
        out.extend_from_slice(&src[a * stride..b * stride]);
    }
    out
}

/// Load all trunk layers, per-device KV caches, small params, and GPU 1's
/// activation arena for symmetric TP=2. Returns `(tp2, out_norm, weights_bytes)`.
pub(super) fn load_tp2<B: Backend>(
    be: &mut B,
    g: &GgufFile,
    hp: &Hparams,
    opts: &GpuOptions,
    state: Buf,
) -> Result<(Tp2, View, usize), ModelError> {
    let e = hp.n_embd;
    let n_ff = hp.n_ff;
    let (conv_dim, value_dim, attn_w, kv_w) = (hp.gdn_conv_dim(), hp.gdn_value_dim(), hp.n_embd_attn(), hp.n_embd_kv());
    let (nk, nv, d) = (hp.gdn_k_heads(), hp.gdn_v_heads(), hp.gdn_head_dim());
    let hd = hp.n_embd_head_k;
    let (conv_h, value_h, attn_h, kv_h) = (conv_dim / 2, value_dim / 2, attn_w / 2, kv_w / 2);
    let nv_h = nv / 2;

    let n_gdn = hp.recurrent.iter().filter(|r| **r).count();
    let n_attn = hp.n_layer - n_gdn;
    let (conv_len_h, s_len_h) = (hp.conv_state_len() / 2, hp.gdn_state_len() / 2);
    let kv_row_h = kv_h * 2;

    // Two independent KV buffers: GPU 0 only touches kv[0], GPU 1 only touches kv[1].
    let kv_bytes = (n_attn * 2 * opts.n_ctx * kv_row_h).max(4);
    let kv = [be.alloc(kv_bytes).map_err(dev)?, be.alloc(kv_bytes).map_err(dev)?];

    // GPU 1's half-width activation arena (only ever touched on device 1).
    let w1 = [
        e,                       // h
        e,                       // t
        conv_h.max(2 * attn_h),  // a0
        value_h.max(kv_h),       // a1
        conv_h.max(attn_h),      // a2
        value_h.max(attn_h),     // a3
        value_h.max(kv_h),       // a4
        kv_h.max(2 * nv_h),      // a5
        n_ff,                    // up (safe upper bound >= h1)
    ];
    let arena1 = be.alloc(opts.chunk * w1.iter().sum::<usize>() * 4).map_err(dev)?;
    let mut off1 = 0usize;
    let mut s1 = |w: usize| {
        let v = arena1.at_f32(off1);
        off1 += w * opts.chunk;
        v
    };
    let slots1 = Tp2Slots {
        arena: arena1,
        h: s1(w1[0]),
        t: s1(w1[1]),
        a0: s1(w1[2]),
        a1: s1(w1[3]),
        a2: s1(w1[4]),
        a3: s1(w1[5]),
        a4: s1(w1[6]),
        a5: s1(w1[7]),
        up: s1(w1[8]),
    };

    // Collect small f32 tensors (split per-head tensors into half 0 and half 1).
    let mut p = Params::default();
    struct SmallTp2 {
        attn_norm: usize,
        post_norm: usize,
        /// GDN: per half [conv, dt_bias, a] + shared norm; Attn: [q_norm, k_norm]
        gdn: [[usize; 3]; 2],
        shared: [usize; 2],
    }
    let mut small = Vec::with_capacity(hp.n_layer);
    let qkv_ranges = [qkv_row_ranges(nk, nv, d, 0), qkv_row_ranges(nk, nv, d, 1)];
    let vh_ranges = [v_head_ranges(nk, nv, 0), v_head_ranges(nk, nv, 1)];
    let vd_ranges: [Vec<(usize, usize)>; 2] = [
        vh_ranges[0].iter().map(|&(a, b)| (a * d, b * d)).collect(),
        vh_ranges[1].iter().map(|&(a, b)| (a * d, b * d)).collect(),
    ];

    for il in 0..hp.n_layer {
        let n = |s: &str| format!("blk.{il}.{s}");
        let attn_norm = p.tensor(g, &n("attn_norm.weight"), e)?;
        let post_norm = p.tensor(g, &n("post_attention_norm.weight"), e)?;
        if hp.is_recurrent(il) {
            let conv_full = g.dequantize_f32(tensor(g, &n("ssm_conv1d.weight"))?)?;
            let dt_full = g.dequantize_f32(tensor(g, &n("ssm_dt.bias"))?)?;
            let a_full = g.dequantize_f32(tensor(g, &n("ssm_a"))?)?;
            if conv_full.len() != hp.ssm_d_conv * conv_dim || dt_full.len() != nv || a_full.len() != nv {
                return unsupported(format!("blk.{il}: unexpected GDN param lengths"));
            }
            let g0 = [
                p.push(&slice_f32_ranges(&conv_full, hp.ssm_d_conv, &qkv_ranges[0])),
                p.push(&slice_f32_ranges(&dt_full, 1, &vh_ranges[0])),
                p.push(&slice_f32_ranges(&a_full, 1, &vh_ranges[0])),
            ];
            let g1 = [
                p.push(&slice_f32_ranges(&conv_full, hp.ssm_d_conv, &qkv_ranges[1])),
                p.push(&slice_f32_ranges(&dt_full, 1, &vh_ranges[1])),
                p.push(&slice_f32_ranges(&a_full, 1, &vh_ranges[1])),
            ];
            let norm = p.tensor(g, &n("ssm_norm.weight"), d)?;
            small.push(SmallTp2 { attn_norm, post_norm, gdn: [g0, g1], shared: [norm, 0] });
        } else {
            let qn = p.tensor(g, &n("attn_q_norm.weight"), hd)?;
            let kn = p.tensor(g, &n("attn_k_norm.weight"), hd)?;
            small.push(SmallTp2 { attn_norm, post_norm, gdn: [[0; 3]; 2], shared: [qn, kn] });
        }
    }
    let out_norm_off = p.tensor(g, "output_norm.weight", e)?;
    let params = be.alloc_f32(&p.data).map_err(dev)?;
    let pv = |off: usize| params.at_f32(off);
    let mut weights = p.data.len() * 4;
    drop(p);

    // Dense alpha/beta weights (if not block-quantised), split per half.
    let mut dense_bytes = 0usize;
    let mut dense_chunks: Vec<(Vec<u8>, DType, usize)> = Vec::new();
    for il in (0..hp.n_layer).filter(|il| hp.is_recurrent(*il)) {
        let ta = tensor(g, &format!("blk.{il}.ssm_alpha.weight"))?;
        let tb = tensor(g, &format!("blk.{il}.ssm_beta.weight"))?;
        if QFmt::from_ggml(ta.ggml_type).is_some() {
            continue;
        }
        let dta = dense_type(ta).ok_or_else(|| ModelError::Unsupported(format!("{}: unexpected dtype", ta.name)))?;
        let dtb = dense_type(tb).ok_or_else(|| ModelError::Unsupported(format!("{}: unexpected dtype", tb.name)))?;
        let ba = g.tensor_bytes(ta);
        let bb = g.tensor_bytes(tb);
        let row_a = e * dta.size();
        let row_b = e * dtb.size();
        for ranges in &vh_ranges {
            let ca = slice_rows(ba, row_a, ranges);
            let at_a = dense_bytes;
            dense_bytes += ca.len().next_multiple_of(4);
            dense_chunks.push((ca, dta, at_a));
            let cb = slice_rows(bb, row_b, ranges);
            let at_b = dense_bytes;
            dense_bytes += cb.len().next_multiple_of(4);
            dense_chunks.push((cb, dtb, at_b));
        }
    }
    let dense = be.alloc(dense_bytes.max(4)).map_err(dev)?;
    for (bytes, _, at) in &dense_chunks {
        be.upload(dense.at(*at), bytes).map_err(dev)?;
    }
    weights += dense_bytes;
    let mut dense_iter = dense_chunks.iter().map(|(_, dt, at)| Dense { w: dense.at(*at), dtype: *dt });

    let mut layers = Vec::with_capacity(hp.n_layer);
    let (mut ig, mut ia) = (0usize, 0usize);
    for (il, sm) in small.iter().enumerate() {
        let n = |s: &str| format!("blk.{il}.{s}.weight");
        let mixer = if hp.is_recurrent(il) {
            let base = ig * (2 * (conv_len_h + s_len_h));
            ig += 1;
            let t_qkv = tensor(g, &n("attn_qkv"))?;
            let t_gate = tensor(g, &n("attn_gate"))?;
            let t_out = tensor(g, &n("ssm_out"))?;
            let t_alpha = tensor(g, &n("ssm_alpha"))?;
            let t_beta = tensor(g, &n("ssm_beta"))?;
            let f_qkv = QFmt::from_ggml(t_qkv.ggml_type).unwrap();
            let f_gate = QFmt::from_ggml(t_gate.ggml_type).unwrap();
            let f_out = QFmt::from_ggml(t_out.ggml_type).unwrap();
            let b_qkv = g.tensor_bytes(t_qkv);
            let b_gate = g.tensor_bytes(t_gate);
            let b_out = g.tensor_bytes(t_out);
            let qkv_rb = f_qkv.mat_bytes(1, e, 1);
            let gate_rb = f_gate.mat_bytes(1, e, 1);
            let gates_is_q = QFmt::from_ggml(t_alpha.ggml_type).is_some();
            weights += (t_qkv.nbytes + t_gate.nbytes + t_out.nbytes) as usize;
            if gates_is_q {
                weights += (t_alpha.nbytes + t_beta.nbytes) as usize;
            }

            let mut load_half = |half: usize| -> Result<GdnHalf, ModelError> {
                be.place_device(half).map_err(dev)?;
                let qkv_raw = slice_rows(b_qkv, qkv_rb, &qkv_ranges[half]);
                let gate_raw = slice_rows(b_gate, gate_rb, &vd_ranges[half]);
                let out_raw = slice_cols(b_out, f_out, value_dim, &vd_ranges[half]);
                let qkv = be.load_qmat(f_qkv, &qkv_raw, conv_h, e, 1, None).map_err(dev)?;
                let gate = be.load_qmat(f_gate, &gate_raw, value_h, e, 1, None).map_err(dev)?;
                let out = be.load_qmat(f_out, &out_raw, e, value_h, 1, None).map_err(dev)?;
                let (gates_q, alpha, beta, alpha_beta_stacked) = if gates_is_q {
                    let fa = QFmt::from_ggml(t_alpha.ggml_type).unwrap();
                    let fb = QFmt::from_ggml(t_beta.ggml_type).unwrap();
                    let ar = slice_rows(g.tensor_bytes(t_alpha), fa.mat_bytes(1, e, 1), &vh_ranges[half]);
                    let br = slice_rows(g.tensor_bytes(t_beta), fb.mat_bytes(1, e, 1), &vh_ranges[half]);
                    let qa = be.load_qmat(fa, &ar, nv_h, e, 1, None).map_err(dev)?;
                    let qb = be.load_qmat(fb, &br, nv_h, e, 1, None).map_err(dev)?;
                    let dummy = Dense { w: dense.at(0), dtype: DType::F32 };
                    (Some([qa, qb]), dummy, dummy, false)
                } else {
                    let alpha = dense_iter.next().expect("dense alpha");
                    let beta = dense_iter.next().expect("dense beta");
                    let stacked = alpha.dtype == beta.dtype && alpha.w.buf == beta.w.buf && beta.w.off == alpha.w.off + nv_h * e * alpha.dtype.size();
                    (None, alpha, beta, stacked)
                };
                let st_base = base + half * (conv_len_h + s_len_h);
                Ok(GdnHalf {
                    qkv,
                    gate,
                    gates_q,
                    alpha,
                    beta,
                    alpha_beta_stacked,
                    conv: pv(sm.gdn[half][0]),
                    dt_bias: pv(sm.gdn[half][1]),
                    a: pv(sm.gdn[half][2]),
                    norm: pv(sm.shared[0]),
                    out,
                    conv_state: state.at_f32(st_base),
                    s_state: state.at_f32(st_base + conv_len_h),
                })
            };
            let h0 = load_half(0)?;
            let h1 = load_half(1)?;
            MixerTp2::Gdn(Box::new([h0, h1]))
        } else {
            let base = ia * 2 * opts.n_ctx * kv_row_h;
            ia += 1;
            let t_q = tensor(g, &n("attn_q"))?;
            let t_k = tensor(g, &n("attn_k"))?;
            let t_v = tensor(g, &n("attn_v"))?;
            let t_o = tensor(g, &n("attn_output"))?;
            let fq = QFmt::from_ggml(t_q.ggml_type).unwrap();
            let fk = QFmt::from_ggml(t_k.ggml_type).unwrap();
            let fv = QFmt::from_ggml(t_v.ggml_type).unwrap();
            let fo = QFmt::from_ggml(t_o.ggml_type).unwrap();
            let (bq, bk, bv, bo) = (g.tensor_bytes(t_q), g.tensor_bytes(t_k), g.tensor_bytes(t_v), g.tensor_bytes(t_o));
            let (qrb, krb, vrb) = (fq.mat_bytes(1, e, 1), fk.mat_bytes(1, e, 1), fv.mat_bytes(1, e, 1));
            weights += (t_q.nbytes + t_k.nbytes + t_v.nbytes + t_o.nbytes) as usize;

            let mut load_half = |half: usize| -> Result<AttnHalf, ModelError> {
                be.place_device(half).map_err(dev)?;
                let q_raw = &bq[half * 2 * attn_h * qrb..(half + 1) * 2 * attn_h * qrb];
                let k_raw = &bk[half * kv_h * krb..(half + 1) * kv_h * krb];
                let v_raw = &bv[half * kv_h * vrb..(half + 1) * kv_h * vrb];
                let o_raw = slice_cols(bo, fo, attn_w, &[(half * attn_h, (half + 1) * attn_h)]);
                let q = be.load_qmat(fq, q_raw, 2 * attn_h, e, 1, None).map_err(dev)?;
                let k = be.load_qmat(fk, k_raw, kv_h, e, 1, None).map_err(dev)?;
                let v = be.load_qmat(fv, v_raw, kv_h, e, 1, None).map_err(dev)?;
                let out = be.load_qmat(fo, &o_raw, e, attn_h, 1, None).map_err(dev)?;
                Ok(AttnHalf {
                    q,
                    k,
                    v,
                    out,
                    q_norm: pv(sm.shared[0]),
                    k_norm: pv(sm.shared[1]),
                    k_cache: kv[half].at(base),
                    v_cache: kv[half].at(base + opts.n_ctx * kv_row_h),
                })
            };
            let h0 = load_half(0)?;
            let h1 = load_half(1)?;
            MixerTp2::Attn(Box::new([h0, h1]))
        };

        // FFN: exact 50/50 split (rounded to `unit = 256`) with zero duplicate weights.
        let (tg, tu, td) = (tensor(g, &n("ffn_gate"))?, tensor(g, &n("ffn_up"))?, tensor(g, &n("ffn_down"))?);
        let fmt = QFmt::from_ggml(tg.ggml_type).unwrap();
        let dfmt = QFmt::from_ggml(td.ggml_type).unwrap();
        let unit = dfmt.col_multiple().max(256);
        let h0 = ((n_ff / 2) / unit) * unit;
        let h1 = n_ff - h0;
        let (bg, bu, bd) = (g.tensor_bytes(tg), g.tensor_bytes(tu), g.tensor_bytes(td));
        let grow = fmt.mat_bytes(1, e, 1);
        let d0_raw = slice_cols(bd, dfmt, n_ff, &[(0, h0)]);
        let d1_raw = slice_cols(bd, dfmt, n_ff, &[(h0, n_ff)]);
        be.place_device(0).map_err(dev)?;
        let glu0 = be.load_qmat_glu(fmt, &bg[..h0 * grow], &bu[..h0 * grow], h0, e, 1).map_err(dev)?;
        let down0 = be.load_qmat(dfmt, &d0_raw, e, h0, 1, None).map_err(dev)?;
        be.place_device(1).map_err(dev)?;
        let glu1 = be.load_qmat_glu(fmt, &bg[h0 * grow..], &bu[h0 * grow..], h1, e, 1).map_err(dev)?;
        let down1 = be.load_qmat(dfmt, &d1_raw, e, h1, 1, None).map_err(dev)?;
        weights += (tg.nbytes + tu.nbytes + td.nbytes) as usize;

        layers.push(LayerTp2 {
            attn_norm: pv(sm.attn_norm),
            post_norm: pv(sm.post_norm),
            mixer,
            ffn: FfnTp2 { glu: [glu0, glu1], down: [down0, down1] },
        });
    }

    // Leave placement on device 1 for the output head / MTP head.
    be.place_device(1).map_err(dev)?;
    Ok((Tp2 { layers, slots1, kv }, pv(out_norm_off), weights))
}

impl<B: Backend> GpuModel<B> {
    /// Symmetric 2-GPU tensor-parallel forward pass for block-quantised models.
    pub(super) fn forward_tp2(
        &mut self,
        tokens: &[u32],
        logit_rows: usize,
        spec: usize,
        trace: Option<&mut (dyn FnMut(TraceItem<'_>) + '_)>,
    ) -> DevResult<()> {
        self.touch_state();
        self.be.set_pass_replay_paused(tokens.len() > 16)?;
        debug_assert!(logit_rows <= MAX_LOGIT_ROWS.min(tokens.len()) && spec < tokens.len());
        let GpuModel { be, hp, tp2, slots: s0, prof, embd, host_embd, gguf, rope, out_norm, output, n_past, rope_off, cs_override, embd_ready, .. } = self;
        let embd_ready = std::mem::take(embd_ready);
        let tp2 = tp2.as_ref().expect("forward_tp2 called without tp2");
        let s1 = &tp2.slots1;
        let nc = tokens.len() - spec;
        let n = tokens.len();
        let p0 = *n_past;
        let e = hp.n_embd;
        let eps = hp.f_norm_rms_eps;
        let (conv_h, value_h) = (hp.gdn_conv_dim() / 2, hp.gdn_value_dim() / 2);
        let (d, nk_h, nv_h) = (hp.gdn_head_dim(), hp.gdn_k_heads() / 2, hp.gdn_v_heads() / 2);
        let (kv_h, hd, nh_h, nkv_h) = (hp.n_embd_kv() / 2, hp.n_embd_head_k, hp.n_head / 2, hp.n_head_kv / 2);
        let custom_cs = cs_override.take();
        let cs = match custom_cs {
            Some(v) => v,
            None => rope.at_f32((p0 as i64 + *rope_off) as usize * hp.n_rot),
        };
        let mut r = Run { be, prof: prof.as_mut(), trace, n };
        if let Some(p) = r.prof.as_deref_mut() {
            r.be.sync()?;
            p.last = Some(Instant::now());
        }
        if let Some(v) = custom_cs {
            r.be.mirror(v, n * hp.n_rot * 4)?;
        }

        if !embd_ready {
            Self::embed_tokens(r.be, *embd, host_embd.as_ref(), gguf, e, tokens, s0.x)?;
        }
        r.be.mirror(s0.x, n * e * 4)?;
        r.tick("embed+mirror")?;
        r.emit(None, "input_embed", s0.x, e)?;

        let half_views = [
            (s0.h, s0.t, s0.a0, s0.a1, s0.a2, s0.a3, s0.a4, s0.a5, s0.up),
            (s1.h, s1.t, s1.a0, s1.a1, s1.a2, s1.a3, s1.a4, s1.a5, s1.up),
        ];

        for (il, layer) in tp2.layers.iter().enumerate() {
            let l = Some(il);

            // ---- token mixer (both GPUs concurrently)
            match &layer.mixer {
                MixerTp2::Gdn(halves) => {
                    for (dev_idx, g) in halves.iter().enumerate() {
                        let (h, t, qkv, z, cv, go, _rg, a5, _up) = half_views[dev_idx];
                        let (al, be_) = (a5, a5.add_f32(n * nv_h));
                        r.be.on_device(Some(dev_idx))?;
                        r.be.norm(NormKind::Rms, s0.x, e, h, n, e, Some(layer.attn_norm), eps)?;
                        if let Some(gq) = &g.gates_q {
                            let ops = [
                                QLinear { w: g.qkv, x: h, y: qkv },
                                QLinear { w: g.gate, x: h, y: z },
                                QLinear { w: gq[0], x: h, y: al },
                                QLinear { w: gq[1], x: h, y: be_ },
                            ];
                            r.be.linear_q_many(&ops, n)?;
                        } else {
                            let ops = [QLinear { w: g.qkv, x: h, y: qkv }, QLinear { w: g.gate, x: h, y: z }];
                            r.be.linear_q_many(&ops, n)?;
                            if n == 1 && g.alpha_beta_stacked {
                                r.be.linear_dense(g.alpha.w, g.alpha.dtype, 2 * nv_h, e, h, al, 1)?;
                            } else {
                                r.be.linear_dense(g.beta.w, g.beta.dtype, nv_h, e, h, be_, n)?;
                                r.be.linear_dense(g.alpha.w, g.alpha.dtype, nv_h, e, h, al, n)?;
                            }
                        }
                        if spec > 0 {
                            r.be.conv_silu_spec(None, qkv, g.conv_state, g.conv, cv, n, conv_h, hp.ssm_d_conv, nc)?;
                            r.be.gdn_delta_keep(
                                &GdnArgs { qkv: cv, alpha: al, beta: be_, dt_bias: g.dt_bias, a: g.a, state: g.s_state, out: go, n_tok: n, hk: nk_h, hv: nv_h, s: d, eps },
                                nc,
                            )?;
                        } else {
                            r.be.conv_silu(qkv, g.conv_state, g.conv, cv, nc, conv_h, hp.ssm_d_conv)?;
                            r.be.gdn_delta(&GdnArgs { qkv: cv, alpha: al, beta: be_, dt_bias: g.dt_bias, a: g.a, state: g.s_state, out: go, n_tok: nc, hk: nk_h, hv: nv_h, s: d, eps })?;
                        }
                        r.be.norm(NormKind::Rms, go, d, go, n * nv_h, d, Some(g.norm), eps)?;
                        r.be.silu_mul(z, go, go, n * value_h)?;
                        r.be.linear_q(&g.out, go, t, n)?;
                    }
                    r.be.on_device(None)?;
                    r.tick("tp2 gdn")?;
                    r.be.all_reduce_add(s0.t, s1.t, s0.x, n * e)?;
                    r.tick("tp2 all_reduce (gdn)")?;
                }
                MixerTp2::Attn(halves) => {
                    let row = p0 * kv_h * 2;
                    for (dev_idx, a) in halves.iter().enumerate() {
                        let (h, t, qf, k, qn, ao, kn, v, _up) = half_views[dev_idx];
                        r.be.on_device(Some(dev_idx))?;
                        r.be.norm(NormKind::Rms, s0.x, e, h, n, e, Some(layer.attn_norm), eps)?;
                        let ops = [QLinear { w: a.q, x: h, y: qf }, QLinear { w: a.k, x: h, y: k }, QLinear { w: a.v, x: h, y: v }];
                        r.be.linear_q_many(&ops, n)?;
                        let k_row = View { buf: a.k_cache.buf, off: a.k_cache.off + row };
                        let v_row = View { buf: a.v_cache.buf, off: a.v_cache.off + row };
                        let prep = AttnPrep { qf, k, v, qn, kn, k_row, v_row, q_norm: a.q_norm, k_norm: a.k_norm, cs, n_tok: n, n_head: nh_h, n_head_kv: nkv_h, hd, n_rot: hp.n_rot, eps };
                        r.be.attn_prep(&prep)?;
                        r.be.attention(&AttnArgs { q: qn, k_cache: a.k_cache, v_cache: a.v_cache, out: ao, n_tok: n, n_kv: p0 + n, n_head: nh_h, n_head_kv: nkv_h, hd, scale: 1.0 / (hd as f32).sqrt() })?;
                        r.be.sigmoid_mul(qf.add_f32(hd), 2 * hd, ao, ao, n * nh_h, hd)?;
                        r.be.linear_q(&a.out, ao, t, n)?;
                    }
                    r.be.on_device(None)?;
                    r.tick("tp2 attn")?;
                    r.be.all_reduce_add(s0.t, s1.t, s0.x, n * e)?;
                    r.tick("tp2 all_reduce (attn)")?;
                }
            }
            r.emit(l, "attn_residual", s0.x, e)?;

            // ---- feed-forward (both GPUs concurrently)
            for dev_idx in 0..2 {
                let (h, t, _, _, _, _, _, _, up) = half_views[dev_idx];
                r.be.on_device(Some(dev_idx))?;
                r.be.norm(NormKind::Rms, s0.x, e, h, n, e, Some(layer.post_norm), eps)?;
                r.be.linear_q_glu(&layer.ffn.glu[dev_idx], h, up, n)?;
                r.be.linear_q(&layer.ffn.down[dev_idx], up, t, n)?;
            }
            r.be.on_device(None)?;
            r.tick("tp2 ffn")?;
            r.be.all_reduce_add(s0.t, s1.t, s0.x, n * e)?;
            r.tick("tp2 all_reduce (ffn)")?;
            r.emit(l, "l_out", s0.x, e)?;
        }

        // ---- final norm & LM head
        if r.trace.is_some() {
            r.be.on_device(Some(1))?;
            r.be.norm(NormKind::Rms, s0.x, e, s0.h, n, e, Some(*out_norm), eps)?;
            r.be.on_device(None)?;
            r.emit(None, "result_norm", s0.h, e)?;
        }
        if logit_rows > 0 {
            let last = (n - logit_rows) * e;
            match (&output.mat, r.trace.is_some()) {
                (StackW::Split([wa, wb]), false) => {
                    // `wa` lives on device 1 (reads `s0.h`, also used by KSpec's `hfin`),
                    // `wb` lives on device 0 (reads `s1.h`): zero cross-GPU copy!
                    r.be.on_device(Some(1))?;
                    r.be.norm(NormKind::Rms, s0.x.add_f32(last), e, s0.h, logit_rows, e, Some(*out_norm), eps)?;
                    r.be.on_device(Some(0))?;
                    r.be.norm(NormKind::Rms, s0.x.add_f32(last), e, s1.h, logit_rows, e, Some(*out_norm), eps)?;
                    r.be.on_device(None)?;
                    let ops = [QLinear { w: *wb, x: s1.h, y: s0.logits.add_f32(logit_rows * wa.rows) }, QLinear { w: *wa, x: s0.h, y: s0.logits }];
                    r.be.linear_q_many(&ops, logit_rows)?;
                }
                (_, false) => {
                    r.be.on_device(Some(1))?;
                    r.be.norm(NormKind::Rms, s0.x.add_f32(last), e, s0.h, logit_rows, e, Some(*out_norm), eps)?;
                    r.be.on_device(None)?;
                    output.apply(r.be, s0.h, s0.logits, logit_rows)?;
                }
                (_, true) => {
                    output.apply(r.be, s0.h.add_f32(last), s0.logits, logit_rows)?;
                }
            }
            r.tick("linear lm_head")?;
        }
        Ok(())
    }
}
