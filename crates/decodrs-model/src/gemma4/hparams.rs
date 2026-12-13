//! Hyper-parameters of a `gemma4` GGUF (including MoE 26B-A4B), read the way
//! llama.cpp reads them (`src/models/gemma4.cpp`).

use decodrs_gguf::{GgufFile, MetaArray, MetaValue};

use crate::hparams::ModelError;

pub const ARCH: &str = "gemma4";

#[derive(Clone, Debug, PartialEq)]
pub struct Gemma4Hparams {
    pub arch: String,
    pub n_vocab: usize,
    pub n_ctx_train: usize,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_ff: Vec<usize>,
    pub n_ff_exp: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_head: Vec<usize>,
    pub n_head_kv: Vec<usize>,
    pub head_dim_full: usize,
    pub head_dim_swa: usize,
    pub n_rot_full: usize,
    pub n_rot_swa: usize,
    pub rope_freq_base: f32,
    pub rope_freq_base_swa: f32,
    pub n_swa: usize,
    pub is_swa: Vec<bool>,
    pub f_norm_rms_eps: f32,
    pub f_attention_scale: f32,
    pub final_logit_softcapping: Option<f32>,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub add_bos_token: bool,
}

fn key_or_arr(g: &GgufFile, key: &str, n: usize) -> Result<Option<Vec<i64>>, ModelError> {
    let Some(v) = g.meta(key) else { return Ok(None) };
    if let MetaValue::Array(a) = v {
        let vals = a.to_i64_vec().ok_or_else(|| ModelError::MissingKey(key.into()))?;
        if vals.len() < n {
            return Err(ModelError::Unsupported(format!("{key}: {} entries for {n} layers", vals.len())));
        }
        Ok(Some(vals[..n].to_vec()))
    } else {
        let x = v.as_i64().ok_or_else(|| ModelError::MissingKey(key.into()))?;
        Ok(Some(vec![x; n]))
    }
}

fn key_or_arr_bool(g: &GgufFile, key: &str, n: usize) -> Result<Option<Vec<bool>>, ModelError> {
    let Some(v) = g.meta(key) else { return Ok(None) };
    if let MetaValue::Array(a) = v {
        if let MetaArray::Bool(bv) = a {
            if bv.len() < n {
                return Err(ModelError::Unsupported(format!("{key}: {} entries for {n} layers", bv.len())));
            }
            return Ok(Some(bv[..n].to_vec()));
        }
        if let Some(iv) = a.to_i64_vec() {
            if iv.len() < n {
                return Err(ModelError::Unsupported(format!("{key}: {} entries for {n} layers", iv.len())));
            }
            return Ok(Some(iv[..n].iter().map(|&x| x != 0).collect()));
        }
        return Err(ModelError::MissingKey(key.into()));
    }
    if let Some(b) = v.as_bool() {
        return Ok(Some(vec![b; n]));
    }
    if let Some(i) = v.as_i64() {
        return Ok(Some(vec![i != 0; n]));
    }
    Err(ModelError::MissingKey(key.into()))
}

impl Gemma4Hparams {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, ModelError> {
        let arch = g.meta_str("general.architecture").ok_or_else(|| ModelError::MissingKey("general.architecture".into()))?.to_string();
        if arch != ARCH {
            return Err(ModelError::Unsupported(format!("architecture '{arch}' is not gemma4")));
        }
        let key = |s: &str| format!("{arch}.{s}");
        let req_u = |s: &str| -> Result<usize, ModelError> {
            let k = key(s);
            g.meta_u64(&k).map(|v| v as usize).ok_or(ModelError::MissingKey(k))
        };
        let n_layer = req_u("block_count")?;
        let n_embd = req_u("embedding_length")?;
        let n_ctx_train = req_u("context_length")?;
        let n_vocab = g
            .tensor("token_embd.weight")
            .ok_or_else(|| ModelError::MissingTensor("token_embd.weight".into()))?
            .dims[1] as usize;

        let n_ff: Vec<usize> = key_or_arr(g, &key("feed_forward_length"), n_layer)?
            .ok_or_else(|| ModelError::MissingKey(key("feed_forward_length")))?
            .into_iter()
            .map(|x| x as usize)
            .collect();
        let n_head: Vec<usize> = key_or_arr(g, &key("attention.head_count"), n_layer)?
            .ok_or_else(|| ModelError::MissingKey(key("attention.head_count")))?
            .into_iter()
            .map(|x| x as usize)
            .collect();
        let n_head_kv: Vec<usize> = match key_or_arr(g, &key("attention.head_count_kv"), n_layer)? {
            Some(v) => v.into_iter().map(|x| x as usize).collect(),
            None => n_head.clone(),
        };

        let n_expert = g.meta_u64(&key("expert_count")).unwrap_or(0) as usize;
        let n_expert_used = g.meta_u64(&key("expert_used_count")).unwrap_or(0) as usize;
        let n_ff_exp = g.meta_u64(&key("expert_feed_forward_length")).unwrap_or(0) as usize;

        let head_dim_full = g.meta_u64(&key("attention.key_length")).map(|v| v as usize).unwrap_or(n_embd / n_head[0]);
        let head_dim_swa = req_u("attention.key_length_swa")?;
        let n_rot_full = g.meta_u64(&key("rope.dimension_count")).map(|v| v as usize).unwrap_or(head_dim_full);
        let n_rot_swa = g.meta_u64(&key("rope.dimension_count_swa")).map(|v| v as usize).unwrap_or(n_rot_full);
        let rope_freq_base = g.meta_f32(&key("rope.freq_base")).unwrap_or(10_000.0);
        let rope_freq_base_swa = g.meta_f32(&key("rope.freq_base_swa")).unwrap_or(10_000.0);
        let n_swa = req_u("attention.sliding_window")?;
        let is_swa = key_or_arr_bool(g, &key("attention.sliding_window_pattern"), n_layer)?
            .ok_or_else(|| ModelError::MissingKey(key("attention.sliding_window_pattern")))?;

        let f_norm_rms_eps = g.meta_f32(&key("attention.layer_norm_rms_epsilon")).ok_or_else(|| ModelError::MissingKey(key("attention.layer_norm_rms_epsilon")))?;
        let softcap = g.meta_f32(&key("final_logit_softcapping")).unwrap_or(30.0);

        let n_embd_per_layer = g.meta_u64(&key("embedding_length_per_layer_input")).unwrap_or(0);
        if n_embd_per_layer != 0 {
            return Err(ModelError::Unsupported(format!("gemma4 per-layer embeddings ({n_embd_per_layer}) not implemented")));
        }
        let shared_kv = g.meta_u64(&key("attention.shared_kv_layers")).unwrap_or(0);
        if shared_kv != 0 {
            return Err(ModelError::Unsupported(format!("gemma4 shared KV layers ({shared_kv}) not implemented")));
        }

        let bos_token_id = g.meta_u64("tokenizer.ggml.bos_token_id").map(|v| v as u32);
        let eos_token_id = g.meta_u64("tokenizer.ggml.eos_token_id").map(|v| v as u32);
        let add_bos_token = g.meta_bool("tokenizer.ggml.add_bos_token").unwrap_or(true);

        Ok(Gemma4Hparams {
            arch,
            n_vocab,
            n_ctx_train,
            n_embd,
            n_layer,
            n_ff,
            n_ff_exp,
            n_expert,
            n_expert_used,
            n_head,
            n_head_kv,
            head_dim_full,
            head_dim_swa,
            n_rot_full,
            n_rot_swa,
            rope_freq_base,
            rope_freq_base_swa,
            n_swa,
            is_swa,
            f_norm_rms_eps,
            f_attention_scale: 1.0,
            final_logit_softcapping: (softcap != 0.0).then_some(softcap),
            bos_token_id,
            eos_token_id,
            add_bos_token,
        })
    }

    pub fn head_dim(&self, il: usize) -> usize {
        if self.is_swa[il] { self.head_dim_swa } else { self.head_dim_full }
    }
    pub fn n_rot(&self, il: usize) -> usize {
        if self.is_swa[il] { self.n_rot_swa } else { self.n_rot_full }
    }
    pub fn rope_base(&self, il: usize) -> f32 {
        if self.is_swa[il] { self.rope_freq_base_swa } else { self.rope_freq_base }
    }
    pub fn is_moe(&self) -> bool {
        self.n_expert > 0 && self.n_expert_used > 0
    }
}
