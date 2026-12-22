//! The MTP / NextN draft head (`blk.<n_layer>`), CPU reference.
//!
//! The draft head is one extra full-attention decoder block that guesses the
//! token *after* the one about to be evaluated. It is what the fork's
//! `--spec-type draft-mtp` runs (`llama_model_qwen35::graph_mtp`,
//! `common_speculative_impl_draft_mtp`); this file is a transcription of
//! those two.
//!
//! # What it computes
//!
//! The head has its own sequence: MTP position `p` is fed
//!
//! * `tok_p`, the token at position `p`, embedded with the head's own table
//!   (`nextn.embed_tokens`, plain rows — it is not Hadamard-latent), and
//! * `h_{p-1}`, the trunk's final-normed hidden state of the *previous*
//!   position (llama.cpp's `h_nextn` = `result_norm`; zeros for `p = 0`),
//!
//! and its output at `p` is a distribution for the token at `p + 1`: the
//! trunk at `p - 1` predicts `tok_p`; the head, told which `tok_p` was
//! actually sampled, predicts `tok_{p+1}` without running the trunk on
//! `tok_p`.
//!
//! ```text
//! e   = rms_norm(embed_tokens[tok_p]; nextn.enorm)
//! h   = rms_norm(h_{p-1};             nextn.hnorm)
//! x   = eh_proj([e | h])                               [10240] -> [5120]
//! a   = rms_norm(x; attn_norm)
//! qg  = attn_q(a)       per head [query(256) | gate(256)]
//! q   = rope(rms_norm_256(query; attn_q_norm), p)
//! k   = rope(rms_norm_256(attn_k(a); attn_k_norm), p)
//! v   = attn_v(a)
//! append k, v to the head's own KV cache (row p)
//! o   = causal attention of q over rows 0..=p, times sigmoid(gate)
//! x   = x + attn_output(o)
//! x   = x + ffn_down(silu(ffn_gate(n)) * ffn_up(n)),   n = rms_norm(x; post_attention_norm)
//! logits = output( rms_norm(x; nextn.shared_head_norm) )   the trunk's LM head
//! ```
//!
//! This is the trunk's full-attention layer with a different input and the
//! trunk's own (Hadamard-folded) LM head. The head therefore needs a KV row
//! for **every** context position, prompt included: the fork feeds every
//! decoded batch through the draft context too (`process()`), shifted by one
//! hidden state. Only the row is needed for those positions (`k`, `v`); the
//! attention, FFN and LM head run just for the position being drafted from.
//!
//! The draft is the arg-max of the logits (the fork samples top-k 10 and
//! takes the most probable candidate; `p_min` is 0, so it always drafts).

use decodrs_gguf::{ggml_type, GgufFile, TensorInfo};
use rayon::prelude::*;

use crate::cpu::CpuModel;
use crate::hparams::{Hparams, ModelError};
use crate::ops::{self, sigmoid, silu};

/// Names of the draft-head tensors of block `il`.
pub(crate) fn mtp_name(il: usize, suffix: &str) -> String {
    format!("blk.{il}.{suffix}")
}

/// The draft head's weights, dequantised to f32 (1.7 GB for the 27B model).
pub struct CpuMtp {
    embed: TensorInfo,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    /// `[n_embd][2 * n_embd]`
    eh_proj: Vec<f32>,
    attn_norm: Vec<f32>,
    post_norm: Vec<f32>,
    head_norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    o: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    ffn_gate: Vec<f32>,
    ffn_up: Vec<f32>,
    ffn_down: Vec<f32>,
}

/// The draft head's sequence state: its KV cache (f32, exact).
#[derive(Clone, Debug, Default)]
pub struct MtpState {
    /// `[rows][n_head_kv][head_dim]`, post-norm, post-RoPE.
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

impl MtpState {
    /// Number of positions in the cache.
    pub fn rows(&self, hp: &Hparams) -> usize {
        self.k.len() / hp.n_embd_kv()
    }
    /// Forget positions `>= rows`.
    pub fn truncate(&mut self, hp: &Hparams, rows: usize) {
        self.k.truncate(rows * hp.n_embd_kv());
        self.v.truncate(rows * hp.n_embd_kv());
    }
}

/// Check that the model has a draft head this implementation understands
/// and return its block index.
pub(crate) fn mtp_block(g: &GgufFile, hp: &Hparams) -> Result<Option<usize>, ModelError> {
    if hp.n_layer_nextn == 0 {
        return Ok(None);
    }
    if hp.n_layer_nextn != 1 {
        return Err(ModelError::Unsupported(format!("{} MTP blocks (only one is supported)", hp.n_layer_nextn)));
    }
    let il = hp.n_layer;
    if g.tensor(&mtp_name(il, "nextn.eh_proj.weight")).is_none() {
        return Ok(None);
    }
    if g.tensor(&mtp_name(il, "nextn.shared_head_head.weight")).is_some() {
        return Err(ModelError::Unsupported("MTP block with its own LM head (nextn.shared_head_head)".into()));
    }
    if let Some(h) = &hp.hadamard {
        let prefix = format!("blk.{il}.");
        if let Some(n) = h.weight_names.iter().chain(h.inverse_weight_names.iter()).find(|n| n.starts_with(&prefix)) {
            return Err(ModelError::Unsupported(format!("Hadamard-folded MTP weight '{n}'")));
        }
    }
    Ok(Some(il))
}

impl CpuMtp {
    /// Load the draft head of `model`'s GGUF; `None` when it has none.
    pub fn load(model: &CpuModel) -> Result<Option<Self>, ModelError> {
        let g = model.gguf();
        let hp = model.hparams();
        let Some(il) = mtp_block(g, hp)? else { return Ok(None) };
        let e = hp.n_embd;
        let n = |s: &str| mtp_name(il, s);
        let vec_f32 = |name: &str, len: usize| -> Result<Vec<f32>, ModelError> {
            let t = g.tensor(name).ok_or_else(|| ModelError::MissingTensor(name.into()))?;
            if t.n_elements() as usize != len {
                return Err(ModelError::Unsupported(format!("{name}: {} elements, expected {len}", t.n_elements())));
            }
            Ok(g.dequantize_f32(t)?)
        };
        let dense = |name: &str, n_in: usize, n_out: usize| -> Result<Vec<f32>, ModelError> {
            let t = g.tensor(name).ok_or_else(|| ModelError::MissingTensor(name.into()))?;
            if t.dims != [n_in as u64, n_out as u64] {
                return Err(ModelError::Unsupported(format!("{name}: dims {:?}, expected [{n_in}, {n_out}]", t.dims)));
            }
            if t.ggml_type == ggml_type::PTQ1_0 {
                return Err(ModelError::Unsupported(format!("{name}: ternary MTP weight")));
            }
            Ok(g.dequantize_f32(t)?)
        };
        // the head's own table, or (llama.cpp's fallback) the trunk's when plain
        let embed = match g.tensor(&n("nextn.embed_tokens.weight")) {
            Some(t) => {
                if t.dims != [e as u64, hp.n_vocab as u64] {
                    return Err(ModelError::Unsupported(format!("{}: dims {:?}", t.name, t.dims)));
                }
                t.clone()
            }
            None => {
                if hp.hadamard.as_ref().is_some_and(|h| h.inverse_weight_names.contains("token_embd.weight")) {
                    return Err(ModelError::Unsupported("MTP block without nextn.embed_tokens (shared latent table)".into()));
                }
                let t = g.tensor("token_embd.weight").ok_or_else(|| ModelError::MissingTensor("token_embd.weight".into()))?;
                if t.dims != [e as u64, hp.n_vocab as u64] {
                    return Err(ModelError::Unsupported(format!("{}: dims {:?}", t.name, t.dims)));
                }
                t.clone()
            }
        };
        let head_norm = match g.tensor(&n("nextn.shared_head_norm.weight")) {
            Some(_) => vec_f32(&n("nextn.shared_head_norm.weight"), e)?,
            None => vec_f32("output_norm.weight", e)?,
        };
        let hd = hp.n_embd_head_k;
        Ok(Some(CpuMtp {
            embed,
            enorm: vec_f32(&n("nextn.enorm.weight"), e)?,
            hnorm: vec_f32(&n("nextn.hnorm.weight"), e)?,
            eh_proj: dense(&n("nextn.eh_proj.weight"), 2 * e, e)?,
            attn_norm: vec_f32(&n("attn_norm.weight"), e)?,
            post_norm: vec_f32(&n("post_attention_norm.weight"), e)?,
            head_norm,
            q: dense(&n("attn_q.weight"), e, 2 * hp.n_embd_attn())?,
            k: dense(&n("attn_k.weight"), e, hp.n_embd_kv())?,
            v: dense(&n("attn_v.weight"), e, hp.n_embd_kv())?,
            o: dense(&n("attn_output.weight"), hp.n_embd_attn(), e)?,
            q_norm: vec_f32(&n("attn_q_norm.weight"), hd)?,
            k_norm: vec_f32(&n("attn_k_norm.weight"), hd)?,
            ffn_gate: dense(&n("ffn_gate.weight"), e, hp.n_ff)?,
            ffn_up: dense(&n("ffn_up.weight"), e, hp.n_ff)?,
            ffn_down: dense(&n("ffn_down.weight"), hp.n_ff, e)?,
        }))
    }

    /// The head's embedding of `tokens`: `[n][n_embd]`.
    pub fn embed(&self, model: &CpuModel, tokens: &[u32]) -> Vec<f32> {
        let mut x = Vec::with_capacity(tokens.len() * model.hparams().n_embd);
        for &t in tokens {
            x.extend(model.gguf().dequantize_rows_f32(&self.embed, t as usize, 1).expect("embed_tokens type was validated at load"));
        }
        x
    }

    /// Feed `tokens` at MTP positions `st.rows()..`.
    ///
    /// `h_prev` is `[n][n_embd]`: row `i` is the trunk's final-normed hidden
    /// state of the position *before* `tokens[i]` (zeros for position 0).
    /// Appends one KV row per token. With `want_logits`, also runs the rest
    /// of the block for the last token and returns its logits (`n_vocab`):
    /// the draft distribution for the token after `tokens[n - 1]`.
    pub fn eval(&self, model: &CpuModel, st: &mut MtpState, tokens: &[u32], h_prev: &[f32], want_logits: bool) -> Option<Vec<f32>> {
        let hp = model.hparams();
        let (e, hd, nh, nkv) = (hp.n_embd, hp.n_embd_head_k, hp.n_head, hp.n_head_kv);
        let n = tokens.len();
        assert!(n > 0, "mtp eval needs at least one token");
        assert_eq!(h_prev.len(), n * e, "h_prev: one hidden state per token");
        let eps = hp.f_norm_rms_eps;
        let p0 = st.rows(hp);

        let en = ops::rms_norm(&self.embed(model, tokens), &self.enorm, eps);
        let hn = ops::rms_norm(h_prev, &self.hnorm, eps);
        let mut cat = Vec::with_capacity(n * 2 * e);
        for t in 0..n {
            cat.extend_from_slice(&en[t * e..(t + 1) * e]);
            cat.extend_from_slice(&hn[t * e..(t + 1) * e]);
        }
        let x = ops::dense_matmul(&self.eh_proj, 2 * e, e, &cat, n);
        let a = ops::rms_norm(&x, &self.attn_norm, eps);

        let mut k = ops::rms_norm(&ops::dense_matmul(&self.k, e, nkv * hd, &a, n), &self.k_norm, eps);
        let v = ops::dense_matmul(&self.v, e, nkv * hd, &a, n);
        for t in 0..n {
            let table = ops::rope_table(p0 + t, hp.n_rot, hp.rope_freq_base);
            for head in k[t * nkv * hd..(t + 1) * nkv * hd].chunks_exact_mut(hd) {
                ops::rope_inplace(head, &table);
            }
        }
        st.k.extend_from_slice(&k);
        st.v.extend_from_slice(&v);
        if !want_logits {
            return None;
        }

        // ---- the rest of the block, last token only
        let p = p0 + n - 1;
        let x = &x[(n - 1) * e..];
        let a = &a[(n - 1) * e..];
        let q_full = ops::dense_matmul(&self.q, e, 2 * nh * hd, a, 1);
        let mut q = Vec::with_capacity(nh * hd);
        let mut gate = Vec::with_capacity(nh * hd);
        for head in q_full.chunks_exact(2 * hd) {
            q.extend_from_slice(&head[..hd]);
            gate.extend_from_slice(&head[hd..]);
        }
        let mut q = ops::rms_norm(&q, &self.q_norm, eps);
        let table = ops::rope_table(p, hp.n_rot, hp.rope_freq_base);
        for head in q.chunks_exact_mut(hd) {
            ops::rope_inplace(head, &table);
        }
        let scale = 1.0 / (hd as f32).sqrt();
        let group = nh / nkv;
        let n_kv = p + 1;
        let mut o = vec![0.0f32; nh * hd];
        o.par_chunks_mut(hd).enumerate().for_each(|(head, o)| {
            let kvh = head / group;
            let qv = &q[head * hd..(head + 1) * hd];
            let scores: Vec<f32> = (0..n_kv).map(|j| ops::dot(qv, &st.k[(j * nkv + kvh) * hd..][..hd]) * scale).collect();
            let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = scores.iter().map(|&s| (s - max).exp()).collect();
            let inv_sum = 1.0 / weights.iter().sum::<f32>();
            for (j, &w) in weights.iter().enumerate() {
                let pw = w * inv_sum;
                let vv = &st.v[(j * nkv + kvh) * hd..][..hd];
                o.iter_mut().zip(vv).for_each(|(o, &v)| *o += pw * v);
            }
        });
        o.iter_mut().zip(&gate).for_each(|(o, &g)| *o *= sigmoid(g));
        let att = ops::dense_matmul(&self.o, nh * hd, e, &o, 1);
        let mut x: Vec<f32> = x.iter().zip(&att).map(|(x, a)| x + a).collect();

        let nrm = ops::rms_norm(&x, &self.post_norm, eps);
        let mut act = ops::dense_matmul(&self.ffn_gate, e, hp.n_ff, &nrm, 1);
        let up = ops::dense_matmul(&self.ffn_up, e, hp.n_ff, &nrm, 1);
        act.iter_mut().zip(&up).for_each(|(g, u)| *g = silu(*g) * u);
        let f = ops::dense_matmul(&self.ffn_down, hp.n_ff, e, &act, 1);
        x.iter_mut().zip(&f).for_each(|(x, f)| *x += f);

        let hn = ops::rms_norm(&x, &self.head_norm, eps);
        Some(model.logits(&hn))
    }
}

/// Index of the largest value (first one on ties): the draft token.
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best as u32
}
