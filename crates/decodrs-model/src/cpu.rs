//! The CPU reference forward pass. The math is specified in the crate docs
//! ([`crate`]); this file is a direct transcription of it.

use std::borrow::Cow;
use std::path::Path;
use std::sync::Arc;

use decodrs_gguf::{ggml_type, GgufFile, TensorInfo};
use rayon::prelude::*;

use crate::hparams::{Hparams, ModelError};
use crate::ops::{self, sigmoid, silu, softplus};

/// Which arithmetic the forward pass uses where the reference llama.cpp CPU
/// backend is lossy. See the crate docs, "Numerics".
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Numerics {
    /// Plain f32 everywhere. This is the specification / oracle mode.
    #[default]
    Exact,
    /// Reproduce the reference CPU backend's lossy steps: Q8_0 activations in
    /// front of every ternary mat-vec, bf16 activations in front of the BF16
    /// `ssm_alpha` / `ssm_beta` mat-vecs, f16 K/V cache.
    GgmlCpu,
}

/// One intermediate activation handed to a trace callback.
pub struct TraceItem<'a> {
    /// Trunk layer index, or `None` for model-level tensors.
    pub layer: Option<usize>,
    /// Checkpoint name; see the crate docs, "Trace points".
    pub name: &'static str,
    /// Number of tokens in this call; `data.len() / n_tokens` is the row width.
    pub n_tokens: usize,
    /// `[n_tokens][width]`, token-major.
    pub data: &'a [f32],
}

type Trace<'a> = &'a mut dyn FnMut(TraceItem<'_>);

/// Head regrouping applied to the `ssm_out` input (tiled -> grouped order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Grouped {
    /// head dim (128)
    hd: usize,
    /// key heads (16)
    nk: usize,
    /// value heads per key head (3)
    rep: usize,
}

/// Activation-side transform of a Hadamard-folded weight.
#[derive(Clone, Debug)]
struct Fold {
    block: usize,
    signs: Option<Arc<Vec<f32>>>,
    grouped: Option<Grouped>,
}

enum Weight {
    /// Packed PTQ1_0, read straight from the mmap on every use.
    Ternary(TensorInfo),
    /// `[n_out][n_in]` f32. `bf16` records that the file stores BF16.
    Dense { w: Vec<f32>, bf16: bool },
    /// Any other block-quantised type (Q5_K, Q6_K, ...), read from the mmap
    /// and dequantised a slab of rows at a time on every use.
    Quant(TensorInfo),
}

/// A bias-free linear layer `y = W x`, `W: [n_out][n_in]`.
struct Linear {
    name: String,
    n_in: usize,
    n_out: usize,
    weight: Weight,
    fold: Option<Fold>,
}

struct AttnLayer {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

struct GdnLayer {
    qkv: Linear,
    gate: Linear,
    alpha: Linear,
    beta: Linear,
    /// `[conv_dim][d_conv]`
    conv: Vec<f32>,
    dt_bias: Vec<f32>,
    a: Vec<f32>,
    norm: Vec<f32>,
    out: Linear,
}

enum Mixer {
    Attn(Box<AttnLayer>),
    Gdn(Box<GdnLayer>),
}

struct Layer {
    attn_norm: Vec<f32>,
    post_norm: Vec<f32>,
    mixer: Mixer,
    ffn_gate: Linear,
    ffn_up: Linear,
    ffn_down: Linear,
}

/// Per-layer mutable state.
#[derive(Clone, Debug)]
pub enum LayerState {
    /// Full-attention layer: the KV cache.
    Attn {
        /// Post-norm, post-RoPE keys: `[n_past][n_head_kv][head_dim]`.
        k: Vec<f32>,
        /// Values: `[n_past][n_head_kv][head_dim]`.
        v: Vec<f32>,
    },
    /// Gated-delta-net layer.
    Gdn {
        /// Last `d_conv - 1` conv inputs (the raw `attn_qkv` outputs), oldest
        /// first: `conv[c * (d_conv - 1) + i]` for channel `c`. Zero initially.
        conv: Vec<f32>,
        /// Delta-rule memory, `s[(h * D + j) * D + i]` for value head `h`,
        /// value index `j`, key index `i` (`D = head_dim`). Zero initially.
        s: Vec<f32>,
    },
}

/// Everything that persists between `eval` calls of one sequence.
#[derive(Clone, Debug)]
pub struct CpuState {
    /// Number of tokens evaluated so far = position of the next token.
    pub n_past: usize,
    /// One entry per trunk layer.
    pub layers: Vec<LayerState>,
}

/// The model: weights (borrowed lazily from the mmapped GGUF) + hparams.
pub struct CpuModel {
    gguf: GgufFile,
    hp: Hparams,
    numerics: Numerics,
    tok_embd: TensorInfo,
    /// Inverse fold of the embedding table, if it stores latent rows.
    tok_embd_fold: Option<Fold>,
    layers: Vec<Layer>,
    output_norm: Vec<f32>,
    output: Linear,
}

impl CpuModel {
    /// Load with [`Numerics::Exact`].
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ModelError> {
        Self::load_with(path, Numerics::Exact)
    }

    pub fn load_with(path: impl AsRef<Path>, numerics: Numerics) -> Result<Self, ModelError> {
        let gguf = GgufFile::open(path.as_ref())?;
        let hp = Hparams::from_gguf(&gguf)?;
        let n_embd = hp.n_embd;
        let hd = hp.n_embd_head_k;

        let vec_f32 = |name: &str, len: usize| -> Result<Vec<f32>, ModelError> {
            let t = gguf
                .tensor(name)
                .ok_or_else(|| ModelError::MissingTensor(name.into()))?;
            if t.n_elements() as usize != len {
                return Err(ModelError::Unsupported(format!(
                    "{name}: {} elements, expected {len}",
                    t.n_elements()
                )));
            }
            Ok(gguf.dequantize_f32(t)?)
        };
        let linear = |name: &str, n_in: usize, n_out: usize| -> Result<Linear, ModelError> {
            let t = gguf
                .tensor(name)
                .ok_or_else(|| ModelError::MissingTensor(name.into()))?;
            if t.dims != [n_in as u64, n_out as u64] {
                return Err(ModelError::Unsupported(format!(
                    "{name}: dims {:?}, expected [{n_in}, {n_out}]",
                    t.dims
                )));
            }
            let weight = match t.ggml_type {
                ggml_type::PTQ1_0 => Weight::Ternary(t.clone()),
                ggml_type::F32 | ggml_type::F16 | ggml_type::BF16 => Weight::Dense {
                    w: gguf.dequantize_f32(t)?,
                    bf16: t.ggml_type == ggml_type::BF16,
                },
                _ => Weight::Quant(t.clone()),
            };
            let fold = match &hp.hadamard {
                Some(h) if h.weight_names.contains(name) => {
                    Some(make_fold(&hp, name, n_in, name.contains(".ssm_out."))?)
                }
                _ => None,
            };
            Ok(Linear {
                name: name.into(),
                n_in,
                n_out,
                weight,
                fold,
            })
        };

        let tok_embd = gguf
            .tensor("token_embd.weight")
            .ok_or_else(|| ModelError::MissingTensor("token_embd.weight".into()))?
            .clone();
        let tok_embd_fold = match &hp.hadamard {
            Some(h) if h.inverse_weight_names.contains("token_embd.weight") => {
                Some(make_fold(&hp, "token_embd.weight", n_embd, false)?)
            }
            _ => None,
        };
        if let Some(h) = &hp.hadamard {
            if let Some(other) = h
                .inverse_weight_names
                .iter()
                .find(|n| *n != "token_embd.weight")
            {
                return Err(ModelError::Unsupported(format!(
                    "prism.hadamard inverse weight '{other}'"
                )));
            }
        }

        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let n = |suffix: &str| format!("blk.{il}.{suffix}");
            let mixer = if hp.is_recurrent(il) {
                let conv_dim = hp.gdn_conv_dim();
                let value_dim = hp.gdn_value_dim();
                let nv = hp.gdn_v_heads();
                Mixer::Gdn(Box::new(GdnLayer {
                    qkv: linear(&n("attn_qkv.weight"), n_embd, conv_dim)?,
                    gate: linear(&n("attn_gate.weight"), n_embd, value_dim)?,
                    alpha: linear(&n("ssm_alpha.weight"), n_embd, nv)?,
                    beta: linear(&n("ssm_beta.weight"), n_embd, nv)?,
                    conv: vec_f32(&n("ssm_conv1d.weight"), hp.ssm_d_conv * conv_dim)?,
                    dt_bias: vec_f32(&n("ssm_dt.bias"), nv)?,
                    a: vec_f32(&n("ssm_a"), nv)?,
                    norm: vec_f32(&n("ssm_norm.weight"), hp.gdn_head_dim())?,
                    out: linear(&n("ssm_out.weight"), value_dim, n_embd)?,
                }))
            } else {
                Mixer::Attn(Box::new(AttnLayer {
                    q: linear(&n("attn_q.weight"), n_embd, 2 * hp.n_embd_attn())?,
                    k: linear(&n("attn_k.weight"), n_embd, hp.n_embd_kv())?,
                    v: linear(&n("attn_v.weight"), n_embd, hp.n_embd_kv())?,
                    o: linear(&n("attn_output.weight"), hp.n_embd_attn(), n_embd)?,
                    q_norm: vec_f32(&n("attn_q_norm.weight"), hd)?,
                    k_norm: vec_f32(&n("attn_k_norm.weight"), hd)?,
                }))
            };
            layers.push(Layer {
                attn_norm: vec_f32(&n("attn_norm.weight"), n_embd)?,
                post_norm: vec_f32(&n("post_attention_norm.weight"), n_embd)?,
                mixer,
                ffn_gate: linear(&n("ffn_gate.weight"), n_embd, hp.n_ff)?,
                ffn_up: linear(&n("ffn_up.weight"), n_embd, hp.n_ff)?,
                ffn_down: linear(&n("ffn_down.weight"), hp.n_ff, n_embd)?,
            });
        }

        let output_norm = vec_f32("output_norm.weight", n_embd)?;
        // llama.cpp ties the head to the embedding table when output.weight is
        // absent; that table is latent here, so refuse rather than guess.
        // (a block-quantised table is plain rows: tied to it, as llama.cpp does)
        let tied = gguf.tensor("output.weight").is_none() && !matches!(tok_embd.ggml_type, ggml_type::PTQ1_0 | ggml_type::F32 | ggml_type::F16 | ggml_type::BF16);
        let output = linear(if tied { "token_embd.weight" } else { "output.weight" }, n_embd, hp.n_vocab)?;

        Ok(Self {
            gguf,
            hp,
            numerics,
            tok_embd,
            tok_embd_fold,
            layers,
            output_norm,
            output,
        })
    }

    pub fn hparams(&self) -> &Hparams {
        &self.hp
    }

    /// The underlying GGUF (metadata, raw tensors).
    pub fn gguf(&self) -> &GgufFile {
        &self.gguf
    }

    pub fn numerics(&self) -> Numerics {
        self.numerics
    }

    pub fn set_numerics(&mut self, numerics: Numerics) {
        self.numerics = numerics;
    }

    /// A fresh sequence state: empty KV cache, zero recurrent state.
    pub fn new_state(&self) -> CpuState {
        let layers = (0..self.hp.n_layer)
            .map(|il| {
                if self.hp.is_recurrent(il) {
                    LayerState::Gdn {
                        conv: vec![0.0; self.hp.conv_state_len()],
                        s: vec![0.0; self.hp.gdn_state_len()],
                    }
                } else {
                    LayerState::Attn {
                        k: Vec::new(),
                        v: Vec::new(),
                    }
                }
            })
            .collect();
        CpuState { n_past: 0, layers }
    }

    /// Feed `tokens` at positions `state.n_past..`, return the logits
    /// (`n_vocab`) of the last token.
    ///
    /// Panics if `tokens` is empty or contains an id `>= n_vocab`.
    pub fn eval(&self, state: &mut CpuState, tokens: &[u32]) -> Vec<f32> {
        self.eval_traced(state, tokens, &mut |_| {})
    }

    /// [`eval`](Self::eval), reporting every intermediate activation to `trace`.
    pub fn eval_traced(
        &self,
        state: &mut CpuState,
        tokens: &[u32],
        trace: &mut dyn FnMut(TraceItem<'_>),
    ) -> Vec<f32> {
        let hidden = self.eval_hidden_traced(state, tokens, trace);
        let last = &hidden[hidden.len() - self.hp.n_embd..];
        let logits = self.logits(last);
        trace(TraceItem {
            layer: None,
            name: "result_output",
            n_tokens: 1,
            data: &logits,
        });
        logits
    }

    /// Run the trunk only: returns the final-normed hidden states of all
    /// `tokens`, `[n_tokens][n_embd]` (llama.cpp's `result_norm`).
    pub fn eval_hidden(&self, state: &mut CpuState, tokens: &[u32]) -> Vec<f32> {
        self.eval_hidden_traced(state, tokens, &mut |_| {})
    }

    /// LM head: `[n][n_embd]` final-normed hidden states -> `[n][n_vocab]` logits.
    pub fn logits(&self, hidden: &[f32]) -> Vec<f32> {
        let n = hidden.len() / self.hp.n_embd;
        self.linears(&[&self.output], hidden, n).pop().unwrap()
    }

    /// Embedding lookup: `[n_tokens][n_embd]`.
    pub fn embed(&self, tokens: &[u32]) -> Vec<f32> {
        let n_embd = self.hp.n_embd;
        let mut x = Vec::with_capacity(tokens.len() * n_embd);
        for &tok in tokens {
            assert!(
                (tok as usize) < self.hp.n_vocab,
                "token id {tok} out of range (n_vocab {})",
                self.hp.n_vocab
            );
            let mut row = self
                .gguf
                .dequantize_rows_f32(&self.tok_embd, tok as usize, 1)
                .expect("token_embd.weight type was validated at load");
            if let Some(f) = &self.tok_embd_fold {
                // latent row z -> h = signs * (H z)
                ops::hadamard_inplace(&mut row, f.block);
                if let Some(s) = &f.signs {
                    row.iter_mut().zip(s.iter()).for_each(|(v, s)| *v *= s);
                }
            }
            x.extend_from_slice(&row);
        }
        x
    }

    pub fn eval_hidden_traced(
        &self,
        state: &mut CpuState,
        tokens: &[u32],
        trace: &mut dyn FnMut(TraceItem<'_>),
    ) -> Vec<f32> {
        assert!(!tokens.is_empty(), "eval needs at least one token");
        assert_eq!(
            state.layers.len(),
            self.hp.n_layer,
            "state from another model"
        );
        let n_tok = tokens.len();
        let eps = self.hp.f_norm_rms_eps;
        let n_past = state.n_past;

        let mut x = self.embed(tokens);
        emit(trace, None, "input_embed", n_tok, &x);

        for (il, layer) in self.layers.iter().enumerate() {
            let l = Some(il);

            // ---- token mixer (attention or gated delta net) ----
            let h = ops::rms_norm(&x, &layer.attn_norm, eps);
            emit(trace, l, "attn_norm", n_tok, &h);
            let a = match (&layer.mixer, &mut state.layers[il]) {
                (Mixer::Attn(al), LayerState::Attn { k, v }) => {
                    self.attn_block(il, al, &h, n_tok, n_past, k, v, trace)
                }
                (Mixer::Gdn(gl), LayerState::Gdn { conv, s }) => {
                    self.gdn_block(il, gl, &h, n_tok, conv, s, trace)
                }
                _ => panic!("state layer {il} does not match the model's layer type"),
            };
            x.iter_mut().zip(&a).for_each(|(x, a)| *x += a);
            emit(trace, l, "attn_residual", n_tok, &x);

            // ---- feed-forward: down(silu(gate(h)) * up(h)) ----
            let h = ops::rms_norm(&x, &layer.post_norm, eps);
            emit(trace, l, "attn_post_norm", n_tok, &h);
            let mut gu = self.linears(&[&layer.ffn_gate, &layer.ffn_up], &h, n_tok);
            let up = gu.pop().unwrap();
            let mut act = gu.pop().unwrap();
            act.iter_mut().zip(&up).for_each(|(g, u)| *g = silu(*g) * u);
            emit(trace, l, "ffn_swiglu", n_tok, &act);
            let f = self.linears(&[&layer.ffn_down], &act, n_tok).pop().unwrap();
            emit(trace, l, "ffn_out", n_tok, &f);
            x.iter_mut().zip(&f).for_each(|(x, f)| *x += f);
            emit(trace, l, "l_out", n_tok, &x);
        }

        state.n_past += n_tok;

        let out = ops::rms_norm(&x, &self.output_norm, eps);
        emit(trace, None, "result_norm", n_tok, &out);
        out
    }

    /// Full-attention mixer. `h`: `[n_tok][n_embd]`; returns `[n_tok][n_embd]`.
    #[allow(clippy::too_many_arguments)]
    fn attn_block(
        &self,
        il: usize,
        al: &AttnLayer,
        h: &[f32],
        n_tok: usize,
        n_past: usize,
        k_cache: &mut Vec<f32>,
        v_cache: &mut Vec<f32>,
        trace: Trace<'_>,
    ) -> Vec<f32> {
        let hp = &self.hp;
        let l = Some(il);
        let hd = hp.n_embd_head_k;
        let nh = hp.n_head;
        let nkv = hp.n_head_kv;
        let eps = hp.f_norm_rms_eps;
        assert_eq!(
            k_cache.len(),
            n_past * nkv * hd,
            "KV cache out of sync with n_past"
        );

        let mut qkv = self.linears(&[&al.q, &al.k, &al.v], h, n_tok);
        let mut v = qkv.pop().unwrap();
        let k = qkv.pop().unwrap();
        let q_full = qkv.pop().unwrap();
        emit(trace, l, "Qcur_full", n_tok, &q_full);

        // attn_q emits, per head, [query(hd) | gate(hd)]
        let mut q = Vec::with_capacity(n_tok * nh * hd);
        let mut gate = Vec::with_capacity(n_tok * nh * hd);
        for head in q_full.chunks_exact(2 * hd) {
            q.extend_from_slice(&head[..hd]);
            gate.extend_from_slice(&head[hd..]);
        }

        let mut q = ops::rms_norm(&q, &al.q_norm, eps);
        emit(trace, l, "Qcur_normed", n_tok, &q);
        let mut k = ops::rms_norm(&k, &al.k_norm, eps);
        emit(trace, l, "Kcur_normed", n_tok, &k);

        for t in 0..n_tok {
            let table = ops::rope_table(n_past + t, hp.n_rot, hp.rope_freq_base);
            for head in q[t * nh * hd..(t + 1) * nh * hd].chunks_exact_mut(hd) {
                ops::rope_inplace(head, &table);
            }
            for head in k[t * nkv * hd..(t + 1) * nkv * hd].chunks_exact_mut(hd) {
                ops::rope_inplace(head, &table);
            }
        }
        emit(trace, l, "Qcur", n_tok, &q);
        emit(trace, l, "Kcur", n_tok, &k);
        emit(trace, l, "Vcur", n_tok, &v);

        if self.numerics == Numerics::GgmlCpu {
            // llama.cpp's default KV cache type is F16
            ops::round_f16_inplace(&mut k);
            ops::round_f16_inplace(&mut v);
        }
        k_cache.extend_from_slice(&k);
        v_cache.extend_from_slice(&v);
        let (k_cache, v_cache) = (&*k_cache, &*v_cache);

        // causal scaled-dot-product attention, grouped-query
        let scale = 1.0 / (hd as f32).sqrt();
        let group = nh / nkv;
        let mut o = vec![0.0f32; n_tok * nh * hd];
        o.par_chunks_mut(hd).enumerate().for_each(|(idx, o)| {
            let (t, head) = (idx / nh, idx % nh);
            let kvh = head / group;
            let n_kv = n_past + t + 1; // token at position p sees positions 0..=p
            let qv = &q[idx * hd..(idx + 1) * hd];
            let scores: Vec<f32> = (0..n_kv)
                .map(|j| ops::dot(qv, &k_cache[(j * nkv + kvh) * hd..][..hd]) * scale)
                .collect();
            let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = scores.iter().map(|&s| (s - max).exp()).collect();
            let inv_sum = 1.0 / weights.iter().sum::<f32>();
            for (j, &w) in weights.iter().enumerate() {
                let p = w * inv_sum;
                let vv = &v_cache[(j * nkv + kvh) * hd..][..hd];
                o.iter_mut().zip(vv).for_each(|(o, &v)| *o += p * v);
            }
        });
        emit(trace, l, "attn_pregate", n_tok, &o);

        o.iter_mut().zip(&gate).for_each(|(o, &g)| *o *= sigmoid(g));
        emit(trace, l, "attn_gated", n_tok, &o);

        let a = self.linears(&[&al.o], &o, n_tok).pop().unwrap();
        emit(trace, l, "attn_output", n_tok, &a);
        a
    }

    /// Gated-delta-net mixer. `h`: `[n_tok][n_embd]`; returns `[n_tok][n_embd]`.
    #[allow(clippy::too_many_arguments)]
    fn gdn_block(
        &self,
        il: usize,
        gl: &GdnLayer,
        h: &[f32],
        n_tok: usize,
        conv_state: &mut [f32],
        s: &mut [f32],
        trace: Trace<'_>,
    ) -> Vec<f32> {
        let hp = &self.hp;
        let l = Some(il);
        let d = hp.gdn_head_dim();
        let nk = hp.gdn_k_heads();
        let nv = hp.gdn_v_heads();
        let key_dim = hp.gdn_key_dim();
        let c = hp.gdn_conv_dim();
        let kc = hp.ssm_d_conv;
        let km1 = kc - 1;
        let eps = hp.f_norm_rms_eps;

        // ---- input projections ----
        let mut pz = self.linears(&[&gl.qkv, &gl.gate], h, n_tok);
        let z = pz.pop().unwrap();
        let qkv = pz.pop().unwrap();
        emit(trace, l, "linear_attn_qkv_mixed", n_tok, &qkv);
        emit(trace, l, "z", n_tok, &z);
        let mut ba = self.linears(&[&gl.beta, &gl.alpha], h, n_tok);
        let alpha = ba.pop().unwrap();
        let beta = ba.pop().unwrap();
        emit(trace, l, "beta", n_tok, &beta);
        emit(trace, l, "alpha", n_tok, &alpha);

        // ---- causal depthwise conv over time, then SiLU ----
        // window[i] for channel ch: the km1 stored inputs, then this call's inputs
        let window = |ch: usize, i: usize| -> f32 {
            if i < km1 {
                conv_state[ch * km1 + i]
            } else {
                qkv[(i - km1) * c + ch]
            }
        };
        let mut y = vec![0.0f32; n_tok * c];
        y.par_chunks_mut(c).enumerate().for_each(|(t, y)| {
            for (ch, y) in y.iter_mut().enumerate() {
                let mut sum = 0.0f32;
                for i in 0..kc {
                    sum += window(ch, t + i) * gl.conv[ch * kc + i];
                }
                *y = sum;
            }
        });
        emit(trace, l, "conv_output_raw", n_tok, &y);
        // new conv state = the last km1 entries of the window
        let new_state: Vec<f32> = (0..c)
            .flat_map(|ch| (0..km1).map(move |i| (ch, i)))
            .map(|(ch, i)| window(ch, n_tok + i))
            .collect();
        conv_state.copy_from_slice(&new_state);
        y.iter_mut().for_each(|v| *v = silu(*v));
        emit(trace, l, "conv_output_silu", n_tok, &y);

        // ---- split [q | k | v], L2-normalise q and k per head ----
        let mut q = Vec::with_capacity(n_tok * key_dim);
        let mut k = Vec::with_capacity(n_tok * key_dim);
        let mut v = Vec::with_capacity(n_tok * nv * d);
        for row in y.chunks_exact(c) {
            q.extend_from_slice(&row[..key_dim]);
            k.extend_from_slice(&row[key_dim..2 * key_dim]);
            v.extend_from_slice(&row[2 * key_dim..]);
        }
        ops::l2_norm_inplace(&mut q, d, eps);
        ops::l2_norm_inplace(&mut k, d, eps);
        emit(trace, l, "q_conv_predelta", n_tok, &q);
        emit(trace, l, "k_conv_predelta", n_tok, &k);
        emit(trace, l, "v_conv_predelta", n_tok, &v);

        // ---- gated delta rule, one independent recurrence per value head ----
        let scale = 1.0 / (d as f32).sqrt();
        let per_head: Vec<Vec<f32>> = s
            .par_chunks_mut(d * d)
            .enumerate()
            .map(|(hv, m)| {
                let hk = hv % nk; // value head hv reads key/query head hv mod nk
                let mut out = vec![0.0f32; n_tok * d];
                let mut delta = vec![0.0f32; d];
                for t in 0..n_tok {
                    let b = sigmoid(beta[t * nv + hv]);
                    let g = gl.a[hv] * softplus(alpha[t * nv + hv] + gl.dt_bias[hv]);
                    let kt = &k[(t * nk + hk) * d..][..d];
                    let qt = &q[(t * nk + hk) * d..][..d];
                    let vt = &v[(t * nv + hv) * d..][..d];

                    // decay
                    let decay = g.exp();
                    m.iter_mut().for_each(|x| *x *= decay);
                    // delta[j] = (v[j] - sum_i S[j][i] k[i]) * beta
                    for j in 0..d {
                        delta[j] = (vt[j] - ops::dot(&m[j * d..(j + 1) * d], kt)) * b;
                    }
                    // S[j][i] += delta[j] * k[i]
                    for j in 0..d {
                        let dj = delta[j];
                        m[j * d..(j + 1) * d]
                            .iter_mut()
                            .zip(kt)
                            .for_each(|(m, &k)| *m += dj * k);
                    }
                    // out[j] = sum_i S[j][i] q[i] / sqrt(D)
                    for j in 0..d {
                        out[t * d + j] = ops::dot(&m[j * d..(j + 1) * d], qt) * scale;
                    }
                }
                out
            })
            .collect();
        let mut o = vec![0.0f32; n_tok * nv * d];
        for (hv, out) in per_head.iter().enumerate() {
            for t in 0..n_tok {
                o[(t * nv + hv) * d..][..d].copy_from_slice(&out[t * d..(t + 1) * d]);
            }
        }
        emit(trace, l, "gdn_output", n_tok, &o);

        // ---- gated RMS norm: silu(z) * rms_norm(o) ----
        let mut o = ops::rms_norm(&o, &gl.norm, eps);
        o.iter_mut().zip(&z).for_each(|(o, &z)| *o *= silu(z));
        emit(trace, l, "final_output", n_tok, &o);

        let a = self.linears(&[&gl.out], &o, n_tok).pop().unwrap();
        emit(trace, l, "linear_attn_out", n_tok, &a);
        a
    }

    /// `y = W x` for a block-quantised `W` (`[n_out][n_in]` on disk), exact
    /// f32 arithmetic on the dequantised weights. Rows are dequantised a slab
    /// at a time, in parallel; the result is `[n_tok][n_out]`.
    fn quant_matmul(&self, info: &TensorInfo, n_in: usize, n_out: usize, x: &[f32], n_tok: usize) -> Vec<f32> {
        use rayon::prelude::*;
        const SLAB: usize = 64;
        let mut yt = vec![0.0f32; n_out * n_tok];
        yt.par_chunks_mut(SLAB * n_tok).enumerate().for_each(|(i, y)| {
            let r0 = i * SLAB;
            let nr = y.len() / n_tok;
            let w = self.gguf.dequantize_rows_f32(info, r0, nr).expect("dequantise rows of a checked tensor");
            for (r, wrow) in w.chunks_exact(n_in).enumerate() {
                for (t, xt) in x.chunks_exact(n_in).enumerate() {
                    y[r * n_tok + t] = ops::dot(wrow, xt);
                }
            }
        });
        let mut y = vec![0.0f32; n_out * n_tok];
        for r in 0..n_out {
            for t in 0..n_tok {
                y[t * n_out + r] = yt[r * n_tok + t];
            }
        }
        y
    }

    /// Apply several linear layers to the *same* activation `x`
    /// (`[n_tok][n_in]`). They must share the same input fold, which is then
    /// computed once (as is the Q8_0 quantisation in [`Numerics::GgmlCpu`]).
    fn linears(&self, lins: &[&Linear], x: &[f32], n_tok: usize) -> Vec<Vec<f32>> {
        let first = lins[0];
        assert_eq!(x.len(), n_tok * first.n_in, "{}: input width", first.name);
        for l in lins {
            assert_eq!(l.n_in, first.n_in);
            assert_eq!(
                l.fold.as_ref().map(|f| f.grouped),
                first.fold.as_ref().map(|f| f.grouped),
                "{} and {} do not share an input transform",
                l.name,
                first.name
            );
        }
        let xr: Cow<'_, [f32]> = match &first.fold {
            Some(f) => Cow::Owned(fold_input(f, x, first.n_in)),
            None => Cow::Borrowed(x),
        };
        let emulate = self.numerics == Numerics::GgmlCpu;
        let any_ternary = lins.iter().any(|l| matches!(l.weight, Weight::Ternary(_)));
        let q8 = (emulate && any_ternary).then(|| ops::quantize_q8_0(&xr));

        lins.iter()
            .map(|l| match &l.weight {
                Weight::Ternary(info) => {
                    let w = self.gguf.tensor_bytes(info);
                    match &q8 {
                        Some(act) => ops::ternary_matmul_q8(w, l.n_in, l.n_out, act, n_tok),
                        None => ops::ternary_matmul(w, l.n_in, l.n_out, &xr, n_tok),
                    }
                }
                Weight::Dense { w, bf16 } => {
                    if emulate && *bf16 {
                        ops::dense_matmul(w, l.n_in, l.n_out, &ops::round_bf16(&xr), n_tok)
                    } else {
                        ops::dense_matmul(w, l.n_in, l.n_out, &xr, n_tok)
                    }
                }
                Weight::Quant(info) => self.quant_matmul(info, l.n_in, l.n_out, &xr, n_tok),
            })
            .collect()
    }
}

fn emit(trace: Trace<'_>, layer: Option<usize>, name: &'static str, n_tokens: usize, data: &[f32]) {
    trace(TraceItem {
        layer,
        name,
        n_tokens,
        data,
    });
}

fn make_fold(hp: &Hparams, name: &str, n_in: usize, is_ssm_out: bool) -> Result<Fold, ModelError> {
    let h = hp.hadamard.as_ref().expect("caller checked");
    if !n_in.is_multiple_of(h.block_size) {
        return Err(ModelError::Unsupported(format!(
            "{name}: input width {n_in} is not a multiple of the Hadamard block {}",
            h.block_size
        )));
    }
    let signs = if h.signs.is_empty() {
        None
    } else {
        Some(Arc::new(h.signs.get(&n_in).cloned().ok_or_else(|| {
            ModelError::Unsupported(format!("{name}: no Hadamard sign vector for width {n_in}"))
        })?))
    };
    let grouped = (h.gdn_v_grouped && is_ssm_out).then(|| Grouped {
        hd: n_in / hp.gdn_v_heads(),
        nk: hp.gdn_k_heads(),
        rep: hp.gdn_v_heads() / hp.gdn_k_heads(),
    });
    Ok(Fold {
        block: h.block_size,
        signs,
        grouped,
    })
}

/// Activation-side transform of a folded weight: `H (signs * P x)` per token.
fn fold_input(f: &Fold, x: &[f32], n_in: usize) -> Vec<f32> {
    let mut y = match f.grouped {
        Some(g) => regroup_heads(x, n_in, g),
        None => x.to_vec(),
    };
    if let Some(signs) = &f.signs {
        for row in y.chunks_exact_mut(n_in) {
            row.iter_mut().zip(signs.iter()).for_each(|(v, s)| *v *= s);
        }
    }
    ops::hadamard_inplace(&mut y, f.block);
    y
}

/// Tiled -> grouped head order: the head at tiled index `k + nk * r`
/// (key head `k`, repeat `r`) moves to grouped index `r + rep * k`.
fn regroup_heads(x: &[f32], n_in: usize, g: Grouped) -> Vec<f32> {
    assert_eq!(n_in, g.hd * g.nk * g.rep);
    let mut y = vec![0.0f32; x.len()];
    for (xs, ys) in x.chunks_exact(n_in).zip(y.chunks_exact_mut(n_in)) {
        for k in 0..g.nk {
            for r in 0..g.rep {
                let src = (k + g.nk * r) * g.hd;
                let dst = (r + g.rep * k) * g.hd;
                ys[dst..dst + g.hd].copy_from_slice(&xs[src..src + g.hd]);
            }
        }
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One model is shared by many threads; states move between them.
    #[test]
    fn model_and_state_are_send_sync() {
        fn check<T: Send + Sync>() {}
        check::<CpuModel>();
        check::<CpuState>();
    }

    #[test]
    fn regroup_moves_whole_heads() {
        // hd = 2, nk = 2, rep = 3 -> 6 heads; head value = its tiled index
        let g = Grouped {
            hd: 2,
            nk: 2,
            rep: 3,
        };
        let x: Vec<f32> = (0..6).flat_map(|h| [h as f32, h as f32 + 0.5]).collect();
        let y = regroup_heads(&x, 12, g);
        let heads: Vec<f32> = y.chunks_exact(2).map(|h| h[0]).collect();
        // grouped order lists key head 0's repeats (tiled 0, 2, 4), then key head 1's (1, 3, 5)
        assert_eq!(heads, vec![0.0, 2.0, 4.0, 1.0, 3.0, 5.0]);
        assert_eq!(y[1], 0.5);
    }

    #[test]
    fn fold_applies_signs_then_hadamard() {
        let f = Fold {
            block: 2,
            signs: Some(Arc::new(vec![1.0, -1.0, 1.0, 1.0])),
            grouped: None,
        };
        let y = fold_input(&f, &[1.0, 2.0, 3.0, 4.0], 4);
        let r = std::f32::consts::FRAC_1_SQRT_2;
        // block 0: H [1, -2] = [-1, 3]/sqrt2 ; block 1: H [3, 4] = [7, -1]/sqrt2
        let want = [-r, 3.0 * r, 7.0 * r, -r];
        for (a, b) in y.iter().zip(want) {
            assert!((a - b).abs() < 1e-6);
        }
    }
}
