//! The prompt rows of [`Qwen3Ops::q3_attention`](crate::q3::Qwen3Ops) on
//! the tensor cores (`kernels/q3_attn_pf.ptx`): one CTA per 32 absolute
//! positions of a sequence and KV head, keys in blocks of 64 absolute
//! positions, q and the probabilities each carried as two f16 parts (high +
//! low, ~2^-22 relative). On by default; `DECODRS_Q3_ATTN_PF=0` (process) or
//! [`NvBackend::set_q3_attn_pf`] (one backend) selects the CUDA-core tile
//! kernel (`q3_attn`) instead. A first version with single f16 q and P moved
//! the Q8_0 fixture p700_chat to mean |d| 0.174 (gate 0.16) and was split.

use super::{Arg, NvBackend};
use crate::Result;

/// Positions per CTA of `q3_attn_pf`.
pub(crate) const PF_ROWS: usize = 32;

/// The process-wide default: on unless `DECODRS_Q3_ATTN_PF=0`.
fn pf_default() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DECODRS_Q3_ATTN_PF").map_or(true, |v| v != "0"))
}

/// Pointers and sizes of one launch.
pub(crate) struct PfArgs {
    pub q: u64,
    pub out: u64,
    pub pos: u64,
    /// The prompt sequences' spans (after the decode ones).
    pub span: u64,
    pub n_seqs: usize,
    /// Prompt rows (an upper bound for the grid).
    pub n_rows: usize,
    pub kbase: u64,
    pub vbase: u64,
    /// The prompt sequences' page tables.
    pub table: u64,
    pub stride: u32,
    pub page_rows: u32,
    pub block_bytes: u64,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub scale: f32,
}

impl NvBackend {
    /// Prompt rows of `q3_attention` on the tensor cores (`Some(true)`), on
    /// the CUDA-core tile kernel (`Some(false)`), or the default (`None`:
    /// `DECODRS_Q3_ATTN_PF`, on unless `0`). Per backend, for tests and
    /// comparisons (an environment variable would leak between tests).
    pub fn set_q3_attn_pf(&mut self, on: Option<bool>) {
        self.q3_attn_pf = on;
    }

    pub(crate) fn pf_enabled(&self) -> bool {
        self.q3_attn_pf.unwrap_or_else(pf_default)
    }

    pub(crate) fn q3_attn_pf(&mut self, a: &PfArgs) -> Result<()> {
        // a span of n rows covers at most n / 32 + 2 groups of 32 positions
        let tiles = a.n_rows / PF_ROWS + 2 * a.n_seqs;
        self.launch(
            "q3_attn_pf",
            (tiles as u32, a.n_head_kv as u32),
            128,
            0,
            &[
                Arg::Ptr(a.q),
                Arg::Ptr(a.out),
                Arg::Ptr(a.pos),
                Arg::Ptr(a.span),
                Arg::U32(a.n_seqs as u32),
                Arg::Ptr(a.kbase),
                Arg::Ptr(a.vbase),
                Arg::Ptr(a.table),
                Arg::U32(a.stride),
                Arg::U32(a.page_rows),
                Arg::Ptr(a.block_bytes),
                Arg::U32(a.n_head as u32),
                Arg::U32(a.n_head_kv as u32),
                Arg::F32(a.scale),
            ],
        )
    }
}
