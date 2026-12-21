//! The vision encoder's device operations ([`Backend::layer_norm`],
//! [`Backend::add_bias`], [`Backend::gelu`], [`Backend::attention_full`]),
//! defined here on the host: the trait's default bodies run these on
//! downloaded data (correct on any backend, the [`crate::cpu::CpuBackend`]
//! reference) and a GPU backend overrides them with kernels.

use crate::{Backend, Result, View};

/// `y = (x - mean) / sqrt(var + eps) * w + b` per row of `dim` (ggml `norm`,
/// `mul`, `add`; mean and variance over the row, variance of the deviations).
pub fn layer_norm_rows(x: &mut [f32], dim: usize, w: &[f32], b: &[f32], eps: f32) {
    for row in x.chunks_exact_mut(dim) {
        let mean = row.iter().sum::<f32>() / dim as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
        let scale = 1.0 / (var + eps).sqrt();
        for ((v, w), b) in row.iter_mut().zip(w).zip(b) {
            *v = (*v - mean) * scale * w + b;
        }
    }
}

/// ggml's `gelu` (tanh form).
pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
}

/// Non-causal attention, `q, k, v, out: [n][n_head][hd]`.
pub fn attention_full_rows(q: &[f32], k: &[f32], v: &[f32], out: &mut [f32], n: usize, n_head: usize, hd: usize, scale: f32) {
    let w = n_head * hd;
    let mut s = vec![0f32; n];
    for t in 0..n {
        for h in 0..n_head {
            let qv = &q[t * w + h * hd..][..hd];
            let mut m = f32::NEG_INFINITY;
            for (j, sj) in s.iter_mut().enumerate() {
                let kv = &k[j * w + h * hd..][..hd];
                *sj = qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * scale;
                m = m.max(*sj);
            }
            let mut l = 0f32;
            for sj in s.iter_mut() {
                *sj = (*sj - m).exp();
                l += *sj;
            }
            let o = &mut out[t * w + h * hd..][..hd];
            o.fill(0.0);
            for (j, sj) in s.iter().enumerate() {
                let vv = &v[j * w + h * hd..][..hd];
                for (o, v) in o.iter_mut().zip(vv) {
                    *o += sj * v;
                }
            }
            o.iter_mut().for_each(|o| *o /= l);
        }
    }
}

pub(crate) fn layer_norm_host<B: Backend + ?Sized>(be: &mut B, x: View, y: View, rows: usize, dim: usize, w: View, b: View, eps: f32) -> Result<()> {
    let mut d = be.download_f32(x, rows * dim)?;
    let (w, b) = (be.download_f32(w, dim)?, be.download_f32(b, dim)?);
    layer_norm_rows(&mut d, dim, &w, &b, eps);
    be.upload_f32(y, &d)
}

pub(crate) fn add_bias_host<B: Backend + ?Sized>(be: &mut B, x: View, b: View, y: View, rows: usize, width: usize) -> Result<()> {
    let mut d = be.download_f32(x, rows * width)?;
    let b = be.download_f32(b, width)?;
    for row in d.chunks_exact_mut(width) {
        row.iter_mut().zip(&b).for_each(|(v, b)| *v += b);
    }
    be.upload_f32(y, &d)
}

pub(crate) fn gelu_host<B: Backend + ?Sized>(be: &mut B, x: View, y: View, n: usize) -> Result<()> {
    let mut d = be.download_f32(x, n)?;
    d.iter_mut().for_each(|v| *v = gelu(*v));
    be.upload_f32(y, &d)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_full_host<B: Backend + ?Sized>(be: &mut B, q: View, k: View, v: View, out: View, n: usize, n_head: usize, hd: usize, scale: f32) -> Result<()> {
    let w = n * n_head * hd;
    let (q, k, v) = (be.download_f32(q, w)?, be.download_f32(k, w)?, be.download_f32(v, w)?);
    let mut o = vec![0f32; w];
    attention_full_rows(&q, &k, &v, &mut o, n, n_head, hd, scale);
    be.upload_f32(out, &o)
}
