//! Plain-Rust CPU reference forward pass for Gemma 4 26B A4B QAT (`gemma4` MoE).
//!
//! Direct transcription of `llama.cpp/src/models/gemma4.cpp`, serving as the
//! correctness oracle for `Gemma4Gpu` and verified against `llama-server`.

use std::path::Path;

use decodrs_gguf::{ggml_type, quant, quant_small, GgufFile, TensorInfo};
use decodrs_gpu::gemma4::geglu;
use rayon::prelude::*;

use super::cpu_moe::{dot_q40_q8, quantize_q8_blocks};
use super::hparams::Gemma4Hparams;
use crate::hparams::ModelError;

struct Linear {
    info: TensorInfo,
    n_in: usize,
    n_out: usize,
    row_bytes: usize,
}

impl Linear {
    fn new(g: &GgufFile, name: &str, n_in: usize, n_out: usize) -> Result<Self, ModelError> {
        let t = g.tensor(name).ok_or_else(|| ModelError::MissingTensor(name.into()))?;
        if t.dims != [n_in as u64, n_out as u64] {
            return Err(ModelError::Unsupported(format!("{name}: dims {:?}, expected [{n_in}, {n_out}]", t.dims)));
        }
        let row_bytes = match t.ggml_type {
            ggml_type::Q4_0 => (n_in / 32) * 18,
            ggml_type::F32 => n_in * 4,
            ggml_type::F16 | ggml_type::BF16 => n_in * 2,
            other => return Err(ModelError::Unsupported(format!("{name}: unsupported type {other}"))),
        };
        Ok(Self { info: t.clone(), n_in, n_out, row_bytes })
    }

    fn apply(&self, g: &GgufFile, x: &[f32], n_tok: usize, q8_act: bool) -> Vec<f32> {
        let raw = g.tensor_bytes(&self.info);
        let ty = self.info.ggml_type;
        let mut out = vec![0.0f32; n_tok * self.n_out];
        for t in 0..n_tok {
            let xt = &x[t * self.n_in..(t + 1) * self.n_in];
            let yt = &mut out[t * self.n_out..(t + 1) * self.n_out];
            if ty == ggml_type::Q4_0 && q8_act {
                let xq = quantize_q8_blocks(xt);
                yt.par_iter_mut().enumerate().for_each(|(r, dst)| {
                    *dst = dot_q40_q8(&raw[r * self.row_bytes..(r + 1) * self.row_bytes], &xq);
                });
            } else {
                yt.par_iter_mut().enumerate().for_each(|(r, dst)| {
                    let row = &raw[r * self.row_bytes..(r + 1) * self.row_bytes];
                    *dst = match ty {
                        ggml_type::Q4_0 => {
                            let mut w = vec![0.0f32; self.n_in];
                            quant_small::dequantize_q4_0(row, &mut w);
                            w.iter().zip(xt).map(|(&a, &b)| a * b).sum()
                        }
                        ggml_type::F32 => row
                            .chunks_exact(4)
                            .zip(xt)
                            .map(|(c, &b)| f32::from_le_bytes(c.try_into().unwrap()) * b)
                            .sum(),
                        ggml_type::F16 => row
                            .chunks_exact(2)
                            .zip(xt)
                            .map(|(c, &b)| quant::f16_to_f32(u16::from_le_bytes([c[0], c[1]])) * b)
                            .sum(),
                        ggml_type::BF16 => row
                            .chunks_exact(2)
                            .zip(xt)
                            .map(|(c, &b)| quant::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])) * b)
                            .sum(),
                        _ => unreachable!(),
                    };
                });
            }
        }
        out
    }
}

struct MoeTensors {
    gate_inp: Linear,
    gate_inp_s: Vec<f32>,
    pre_ffw_norm_2: Vec<f32>,
    post_ffw_norm_1: Vec<f32>,
    post_ffw_norm_2: Vec<f32>,
    gate_up_info: TensorInfo,
    down_info: TensorInfo,
    down_scale: Vec<f32>,
    gu_row_bytes: usize,
    gu_mat_bytes: usize,
    dn_row_bytes: usize,
    dn_mat_bytes: usize,
}

struct Layer {
    attn_norm: Vec<f32>,
    wq: Linear,
    wk: Linear,
    wv: Option<Linear>,
    wo: Linear,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_gate: Linear,
    ffn_up: Linear,
    ffn_down: Linear,
    post_ffw_norm: Vec<f32>,
    moe: Option<MoeTensors>,
    layer_output_scale: f32,
}

fn load_f32_vec(g: &GgufFile, name: &str, len: usize) -> Result<Vec<f32>, ModelError> {
    let t = g.tensor(name).ok_or_else(|| ModelError::MissingTensor(name.into()))?;
    let bytes = g.tensor_bytes(t);
    let out: Vec<f32> = match t.ggml_type {
        ggml_type::F32 => bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        ggml_type::F16 => bytes.chunks_exact(2).map(|c| quant::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        ggml_type::BF16 => bytes.chunks_exact(2).map(|c| quant::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        other => return Err(ModelError::Unsupported(format!("{name}: unsupported vec type {other}"))),
    };
    if out.len() != len {
        return Err(ModelError::Unsupported(format!("{name}: len {} != {len}", out.len())));
    }
    Ok(out)
}

fn rms_norm(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let sc = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    match w {
        Some(wt) => x.iter().zip(wt).map(|(&a, &g)| a * sc * g).collect(),
        None => x.iter().map(|&a| a * sc).collect(),
    }
}

/// Precompute RoPE `(cos, sin)` for one token at `pos`: `[n_rot]` interleaved.
pub fn rope_cs(pos: usize, n_rot: usize, base: f32, rope_freqs: Option<&[f32]>) -> Vec<f32> {
    let half = n_rot / 2;
    let mut cs = Vec::with_capacity(n_rot);
    for i in 0..half {
        let inv_freq = base.powf(-2.0 * i as f32 / n_rot as f32);
        let freq = match rope_freqs {
            Some(rf) => inv_freq / rf[i],
            None => inv_freq,
        };
        let theta = pos as f32 * freq;
        cs.push(theta.cos());
        cs.push(theta.sin());
    }
    cs
}

fn apply_rope(v: &mut [f32], cs: &[f32]) {
    let half = cs.len() / 2;
    for i in 0..half {
        let c = cs[2 * i];
        let s = cs[2 * i + 1];
        let x0 = v[i];
        let x1 = v[i + half];
        v[i] = x0 * c - x1 * s;
        v[i + half] = x0 * s + x1 * c;
    }
}

pub struct Gemma4CpuState {
    pub n_past: usize,
    /// Per layer: K/V cache `[pos][n_head_kv * hd]`.
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
}

pub struct Gemma4Cpu {
    gguf: GgufFile,
    pub hp: Gemma4Hparams,
    token_embd: Linear,
    output_norm: Vec<f32>,
    rope_freqs: Option<Vec<f32>>,
    layers: Vec<Layer>,
}

impl Gemma4Cpu {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ModelError> {
        let gguf = GgufFile::open(path.as_ref())?;
        let hp = Gemma4Hparams::from_gguf(&gguf)?;
        let ne = hp.n_embd;
        let token_embd = Linear::new(&gguf, "token_embd.weight", ne, hp.n_vocab)?;
        let output_norm = load_f32_vec(&gguf, "output_norm.weight", ne)?;
        let rope_freqs = if gguf.tensor("rope_freqs.weight").is_some() {
            Some(load_f32_vec(&gguf, "rope_freqs.weight", hp.head_dim_full / 2)?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let b = |s: &str| format!("blk.{il}.{s}");
            let nh = hp.n_head[il];
            let nkv = hp.n_head_kv[il];
            let hd = hp.head_dim(il);
            let nff = hp.n_ff[il];
            let wv = if gguf.tensor(&b("attn_v.weight")).is_some() {
                Some(Linear::new(&gguf, &b("attn_v.weight"), ne, nkv * hd)?)
            } else {
                None
            };
            let moe = if hp.is_moe() && gguf.tensor(&b("ffn_gate_inp.weight")).is_some() {
                let gu = gguf.tensor(&b("ffn_gate_up_exps.weight")).ok_or_else(|| ModelError::MissingTensor(b("ffn_gate_up_exps.weight")))?.clone();
                let dn = gguf.tensor(&b("ffn_down_exps.weight")).ok_or_else(|| ModelError::MissingTensor(b("ffn_down_exps.weight")))?.clone();
                let gu_row_bytes = (ne / 32) * 18;
                let dn_row_bytes = (hp.n_ff_exp / 32) * 18;
                Some(MoeTensors {
                    gate_inp: Linear::new(&gguf, &b("ffn_gate_inp.weight"), ne, hp.n_expert)?,
                    gate_inp_s: load_f32_vec(&gguf, &b("ffn_gate_inp.scale"), ne)?,
                    pre_ffw_norm_2: load_f32_vec(&gguf, &b("pre_ffw_norm_2.weight"), ne)?,
                    post_ffw_norm_1: load_f32_vec(&gguf, &b("post_ffw_norm_1.weight"), ne)?,
                    post_ffw_norm_2: load_f32_vec(&gguf, &b("post_ffw_norm_2.weight"), ne)?,
                    gate_up_info: gu,
                    down_info: dn,
                    down_scale: load_f32_vec(&gguf, &b("ffn_down_exps.scale"), hp.n_expert)?,
                    gu_row_bytes,
                    gu_mat_bytes: 2 * hp.n_ff_exp * gu_row_bytes,
                    dn_row_bytes,
                    dn_mat_bytes: ne * dn_row_bytes,
                })
            } else {
                None
            };
            let layer_output_scale = if gguf.tensor(&b("layer_output_scale.weight")).is_some() {
                load_f32_vec(&gguf, &b("layer_output_scale.weight"), 1)?[0]
            } else {
                1.0
            };
            layers.push(Layer {
                attn_norm: load_f32_vec(&gguf, &b("attn_norm.weight"), ne)?,
                wq: Linear::new(&gguf, &b("attn_q.weight"), ne, nh * hd)?,
                wk: Linear::new(&gguf, &b("attn_k.weight"), ne, nkv * hd)?,
                wv,
                wo: Linear::new(&gguf, &b("attn_output.weight"), nh * hd, ne)?,
                q_norm: load_f32_vec(&gguf, &b("attn_q_norm.weight"), hd)?,
                k_norm: load_f32_vec(&gguf, &b("attn_k_norm.weight"), hd)?,
                post_attn_norm: load_f32_vec(&gguf, &b("post_attention_norm.weight"), ne)?,
                ffn_norm: load_f32_vec(&gguf, &b("ffn_norm.weight"), ne)?,
                ffn_gate: Linear::new(&gguf, &b("ffn_gate.weight"), ne, nff)?,
                ffn_up: Linear::new(&gguf, &b("ffn_up.weight"), ne, nff)?,
                ffn_down: Linear::new(&gguf, &b("ffn_down.weight"), nff, ne)?,
                post_ffw_norm: load_f32_vec(&gguf, &b("post_ffw_norm.weight"), ne)?,
                moe,
                layer_output_scale,
            });
        }
        Ok(Self { gguf, hp, token_embd, output_norm, rope_freqs, layers })
    }

    pub fn new_state(&self) -> Gemma4CpuState {
        Gemma4CpuState {
            n_past: 0,
            k_cache: vec![Vec::new(); self.hp.n_layer],
            v_cache: vec![Vec::new(); self.hp.n_layer],
        }
    }

    /// Evaluate `tokens` and return logits for the last token (`q8_act = true` matches GPU Q8_0 activation rounding).
    pub fn eval(&self, st: &mut Gemma4CpuState, tokens: &[u32], q8_act: bool) -> Vec<f32> {
        let nt = tokens.len();
        let ne = self.hp.n_embd;
        let eps = self.hp.f_norm_rms_eps;
        let emb_scale = (ne as f32).sqrt();

        // Embedding lookup
        let raw_emb = self.gguf.tensor_bytes(&self.token_embd.info);
        let mut x = vec![0.0f32; nt * ne];
        for (t, &tok) in tokens.iter().enumerate() {
            let r = tok as usize;
            let row = &raw_emb[r * self.token_embd.row_bytes..(r + 1) * self.token_embd.row_bytes];
            quant_small::dequantize_q4_0(row, &mut x[t * ne..(t + 1) * ne]);
            for v in &mut x[t * ne..(t + 1) * ne] {
                *v *= emb_scale;
            }
        }

        for il in 0..self.hp.n_layer {
            let l = &self.layers[il];
            let nh = self.hp.n_head[il];
            let nkv = self.hp.n_head_kv[il];
            let hd = self.hp.head_dim(il);
            let nrot = self.hp.n_rot(il);
            let base = self.hp.rope_base(il);
            let rf = if self.hp.is_swa[il] { None } else { self.rope_freqs.as_deref() };

            // Attention norm
            let mut h = vec![0.0f32; nt * ne];
            for t in 0..nt {
                h[t * ne..(t + 1) * ne].copy_from_slice(&rms_norm(&x[t * ne..(t + 1) * ne], Some(&l.attn_norm), eps));
            }
            let mut q = l.wq.apply(&self.gguf, &h, nt, q8_act);
            let mut k = l.wk.apply(&self.gguf, &h, nt, q8_act);
            let mut v = match &l.wv {
                Some(wv) => wv.apply(&self.gguf, &h, nt, q8_act),
                None => k.clone(),
            };

            // Q/K/V norms, RoPE, KV append
            for t in 0..nt {
                let cs = rope_cs(st.n_past + t, nrot, base, rf);
                for head in 0..nh {
                    let sl = &mut q[(t * nh + head) * hd..][..hd];
                    let n = rms_norm(sl, Some(&l.q_norm), eps);
                    sl.copy_from_slice(&n);
                    apply_rope(sl, &cs);
                }
                for head in 0..nkv {
                    let ks = &mut k[(t * nkv + head) * hd..][..hd];
                    let kn = rms_norm(ks, Some(&l.k_norm), eps);
                    ks.copy_from_slice(&kn);
                    apply_rope(ks, &cs);
                    let vs = &mut v[(t * nkv + head) * hd..][..hd];
                    let vn = rms_norm(vs, None, eps);
                    vs.copy_from_slice(&vn);
                }
                st.k_cache[il].extend_from_slice(&k[t * nkv * hd..(t + 1) * nkv * hd]);
                st.v_cache[il].extend_from_slice(&v[t * nkv * hd..(t + 1) * nkv * hd]);
            }

            // Attention
            let n_kv = st.n_past + nt;
            let group = nh / nkv;
            let win = if self.hp.is_swa[il] { self.hp.n_swa } else { 0 };
            let mut attn_out = vec![0.0f32; nt * nh * hd];
            for t in 0..nt {
                let last = st.n_past + t;
                let first = if win == 0 { 0 } else { (last + 1).saturating_sub(win) };
                for head in 0..nh {
                    let kvh = head / group;
                    let qh = &q[(t * nh + head) * hd..][..hd];
                    let mut scores = Vec::with_capacity(last + 1 - first);
                    let mut m = f32::NEG_INFINITY;
                    for j in first..=last {
                        let kh = &st.k_cache[il][(j * nkv + kvh) * hd..][..hd];
                        let s: f32 = qh.iter().zip(kh).map(|(&a, &b)| a * b).sum();
                        if s > m { m = s; }
                        scores.push(s);
                    }
                    let exps: Vec<f32> = scores.iter().map(|&s| (s - m).exp()).collect();
                    let inv = 1.0 / exps.iter().sum::<f32>();
                    let oh = &mut attn_out[(t * nh + head) * hd..][..hd];
                    for (idx, &e) in exps.iter().enumerate() {
                        let p = e * inv;
                        let vh = &st.v_cache[il][((first + idx) * nkv + kvh) * hd..][..hd];
                        for d in 0..hd {
                            oh[d] += p * vh[d];
                        }
                    }
                }
            }
            let _ = n_kv;
            let o = l.wo.apply(&self.gguf, &attn_out, nt, q8_act);
            for t in 0..nt {
                let on = rms_norm(&o[t * ne..(t + 1) * ne], Some(&l.post_attn_norm), eps);
                for i in 0..ne {
                    x[t * ne + i] += on[i];
                }
            }

            // Parallel Shared MLP + MoE
            let mut x_sh = vec![0.0f32; nt * ne];
            for t in 0..nt {
                x_sh[t * ne..(t + 1) * ne].copy_from_slice(&rms_norm(&x[t * ne..(t + 1) * ne], Some(&l.ffn_norm), eps));
            }
            let g_sh = l.ffn_gate.apply(&self.gguf, &x_sh, nt, q8_act);
            let u_sh = l.ffn_up.apply(&self.gguf, &x_sh, nt, q8_act);
            let act_sh: Vec<f32> = g_sh.iter().zip(&u_sh).map(|(&g, &u)| geglu(g, u)).collect();
            let y_sh = l.ffn_down.apply(&self.gguf, &act_sh, nt, q8_act);

            if let Some(moe) = &l.moe {
                let inv_sqrt = 1.0 / (ne as f32).sqrt();
                let raw_gu = self.gguf.tensor_bytes(&moe.gate_up_info);
                let raw_dn = self.gguf.tensor_bytes(&moe.down_info);
                let nff_e = self.hp.n_ff_exp;
                for t in 0..nt {
                    let xt = &x[t * ne..(t + 1) * ne];
                    let x_moe = rms_norm(xt, Some(&moe.pre_ffw_norm_2), eps);
                    // Router on attn_out (`xt`)
                    let tmp: Vec<f32> = rms_norm(xt, None, eps).iter().zip(&moe.gate_inp_s).map(|(&a, &s)| a * inv_sqrt * s).collect();
                    let logits = moe.gate_inp.apply(&self.gguf, &tmp, 1, false);
                    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = logits.iter().map(|&v| (v - m).exp()).collect();
                    let inv = 1.0 / exps.iter().sum::<f32>();
                    let probs: Vec<f32> = exps.iter().map(|&e| e * inv).collect();
                    let mut idx: Vec<usize> = (0..self.hp.n_expert).collect();
                    idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
                    idx.truncate(self.hp.n_expert_used);
                    let sum = idx.iter().map(|&i| probs[i]).sum::<f32>().max(6.103_515_6e-5);
                    let pairs: Vec<(usize, f32)> = idx.iter().map(|&i| (i, probs[i] / sum)).collect();

                    let mut moe_sum = vec![0.0f32; ne];
                    let xq = if q8_act { Some(quantize_q8_blocks(&x_moe)) } else { None };
                    for &(e, wt) in &pairs {
                        let gu_base = e * moe.gu_mat_bytes;
                        let mut act_e = vec![0.0f32; nff_e];
                        act_e.par_iter_mut().enumerate().for_each(|(r, dst)| {
                            let gr = &raw_gu[gu_base + r * moe.gu_row_bytes..][..moe.gu_row_bytes];
                            let ur = &raw_gu[gu_base + (nff_e + r) * moe.gu_row_bytes..][..moe.gu_row_bytes];
                            let (g, u) = if let Some(ref xq) = xq {
                                (dot_q40_q8(gr, xq), dot_q40_q8(ur, xq))
                            } else {
                                let mut wg = vec![0.0f32; ne];
                                let mut wu = vec![0.0f32; ne];
                                quant_small::dequantize_q4_0(gr, &mut wg);
                                quant_small::dequantize_q4_0(ur, &mut wu);
                                (wg.iter().zip(&x_moe).map(|(&a, &b)| a * b).sum(), wu.iter().zip(&x_moe).map(|(&a, &b)| a * b).sum())
                            };
                            *dst = geglu(g, u);
                        });
                        let aq = if q8_act { Some(quantize_q8_blocks(&act_e)) } else { None };
                        let dn_base = e * moe.dn_mat_bytes;
                        let sc = moe.down_scale[e];
                        moe_sum.par_iter_mut().enumerate().for_each(|(r, dst)| {
                            let dr = &raw_dn[dn_base + r * moe.dn_row_bytes..][..moe.dn_row_bytes];
                            let v = if let Some(ref aq) = aq {
                                dot_q40_q8(dr, aq)
                            } else {
                                let mut wd = vec![0.0f32; nff_e];
                                quant_small::dequantize_q4_0(dr, &mut wd);
                                wd.iter().zip(&act_e).map(|(&a, &b)| a * b).sum()
                            };
                            *dst += wt * sc * v;
                        });
                    }
                    let c1 = rms_norm(&y_sh[t * ne..(t + 1) * ne], Some(&moe.post_ffw_norm_1), eps);
                    let c2 = rms_norm(&moe_sum, Some(&moe.post_ffw_norm_2), eps);
                    let sum_c: Vec<f32> = c1.iter().zip(&c2).map(|(&a, &b)| a + b).collect();
                    let comb = rms_norm(&sum_c, Some(&l.post_ffw_norm), eps);
                    for i in 0..ne {
                        x[t * ne + i] = (x[t * ne + i] + comb[i]) * l.layer_output_scale;
                    }
                }
            } else {
                for t in 0..nt {
                    let comb = rms_norm(&y_sh[t * ne..(t + 1) * ne], Some(&l.post_ffw_norm), eps);
                    for i in 0..ne {
                        x[t * ne + i] = (x[t * ne + i] + comb[i]) * l.layer_output_scale;
                    }
                }
            }
        }

        st.n_past += nt;
        let last = rms_norm(&x[(nt - 1) * ne..nt * ne], Some(&self.output_norm), eps);
        let mut logits = self.token_embd.apply(&self.gguf, &last, 1, q8_act);
        if let Some(cap) = self.hp.final_logit_softcapping {
            for v in &mut logits {
                *v = cap * (*v / cap).tanh();
            }
        }
        logits
    }
}
