//! The decode rows of [`Qwen3Ops::q3_attention`](crate::q3::Qwen3Ops) on
//! the tensor cores (`kernels/q3_attn_dm.ptx`): keys in chunks of 512
//! absolute positions (or 256 / 128: [`DmChunk`], another arithmetic for
//! every decode row alike), q and the probabilities as two f16 parts each; a key
//! chunk that every decode row holds in the same pages (below
//! `Q3Attn::shared_keys`) is read once for groups of 8 rows. The default;
//! the f32 kernel `q3_attn_dec` is selected per backend with
//! [`NvBackend::set_q3_attn_dec`] or for the process with
//! `DECODRS_Q3_ATTN_DEC=old`.

use super::{Arg, NvBackend};
use crate::Result;

/// Keys per chunk of `q3_attn_dm`: the unit of a decode row's arithmetic
/// (one record per chunk, merged in chunk order by `q3_attn_dec_merge`). A
/// row's chunks depend on its own position only, so its bits never depend
/// on the pass; a smaller chunk is a shorter serial chain of 64-key blocks
/// (what a call of few rows waits for) and more records per row. Which CTA
/// computes a chunk is about loads only: a CTA walks up to 512 keys' worth
/// of consecutive chunks when the call has many rows ([`span1_max`]; a
/// separate entry with the chunk's code once per chunk walked).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DmChunk {
    K512,
    K256,
    K128,
}

impl DmChunk {
    pub fn keys(self) -> usize {
        match self {
            DmChunk::K512 => 512,
            DmChunk::K256 => 256,
            DmChunk::K128 => 128,
        }
    }
    /// The kernel, its few-row variant, and the one whose CTAs walk several
    /// chunks (none for 512: its CTAs already hold 512 keys).
    fn entries(self) -> [&'static str; 3] {
        match self {
            DmChunk::K512 => ["q3_attn_dm", "q3_attn_dmf", ""],
            DmChunk::K256 => ["q3_attn_dm_k256", "q3_attn_dmf_k256", "q3_attn_dm_k256s"],
            DmChunk::K128 => ["q3_attn_dm_k128", "q3_attn_dmf_k128", "q3_attn_dm_k128s"],
        }
    }
}

/// The process-wide default chunk: 512 keys unless `DECODRS_Q3_DM_CHUNK=256|128`.
fn chunk_default() -> DmChunk {
    static V: std::sync::OnceLock<DmChunk> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("DECODRS_Q3_DM_CHUNK").as_deref() {
        Ok("256") => DmChunk::K256,
        Ok("128") => DmChunk::K128,
        _ => DmChunk::K512,
    })
}

/// CTAs up to which every chunk gets a CTA of its own (span 1: the shortest
/// chain); beyond, a CTA walks 512 keys of chunks. `DECODRS_Q3_DM_SPAN1`,
/// default 16 CTAs per SM: measured with 256-key chunks (RTX 3090, 2026-12-04),
/// 64 rows at ~300 positions (1,024 CTAs) took 6.56 ms per pass with a CTA
/// per chunk and 6.78 ms spanning, 256 rows (4,096 CTAs) 20.4 against 19.7.
fn span1_max(sms: usize) -> usize {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    V.get_or_init(|| std::env::var("DECODRS_Q3_DM_SPAN1").ok().and_then(|v| v.parse().ok())).unwrap_or(16 * sms)
}
/// Decode rows per CTA on shared chunks (16 query vectors: one mma tile).
const DM_GROUP: usize = 8;

/// The process-wide default: the tensor-core kernel unless `DECODRS_Q3_ATTN_DEC=old`.
fn dm_default() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("DECODRS_Q3_ATTN_DEC").is_ok_and(|v| v == "old"))
}

/// Calls of at most this many decode rows may take the few-row variant
/// `q3_attn_dmf` (`kernels/q3_attn_dm_body.inc`, FEW).
const FEW_ROWS: usize = 16;
/// Its shared memory per CTA: two K | V buffers, the chunk state, 512 key offsets.
const FEW_SMEM: u32 = 2 * 33280 + 512 * 8;

/// The process-wide default of the few-row variant: on unless `DECODRS_Q3_ATTN_FEW=0`.
fn few_default() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("DECODRS_Q3_ATTN_FEW").is_ok_and(|v| v == "0"))
}

/// By default the variant serves only launches of
/// at most one CTA per SM: its 70 KB of shared memory let one CTA run on an
/// SM at a time, so a larger grid queues (measured: 16 rows, or 8 rows past
/// a 1000-token prefix, were 2% slower on it; 1-8 rows 4-7% faster).
fn few_fits(ctas: usize, sms: usize) -> bool {
    ctas <= sms
}

/// Pointers and sizes of one launch.
pub(crate) struct DmArgs {
    pub q: u64,
    pub out: u64,
    pub pos: u64,
    pub seq: u64,
    pub kbase: u64,
    pub vbase: u64,
    pub table: u64,
    pub stride: u32,
    pub page_rows: u32,
    pub block_bytes: u64,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub scale: f32,
    /// Decode rows (the first rows of the call, one per sequence).
    pub n_dec: usize,
    /// Largest `pos + 1` of the call.
    pub max_kv: usize,
    /// Leading positions every sequence holds in the same pages.
    pub shared_keys: usize,
    /// The output rounded to 16 bits instead (`out` then is `[n_dec][n_head * 128]`
    /// 16-bit): 0 = no, 1 = f16, 2 = bf16 (`Q3Attn::carry`).
    pub half: u32,
}

impl NvBackend {
    /// Decode rows on the tensor cores (`Some(true)`), on the f32 kernel
    /// `q3_attn_dec` (`Some(false)`), or the default (`None`: the tensor
    /// cores unless `DECODRS_Q3_ATTN_DEC=old`). Per backend, for
    /// tests and comparisons.
    pub fn set_q3_attn_dec(&mut self, mma: Option<bool>) {
        self.q3_attn_dm = mma;
    }

    /// Calls of at most 16 decode rows on the variant kernel `q3_attn_dmf`
    /// whatever their grid (`Some(true)`: tests), never (`Some(false)`), or
    /// the default (`None`: the launches of at most one CTA per SM, unless
    /// `DECODRS_Q3_ATTN_FEW=0`). The same bits either way: the
    /// variant reads the page table once per chunk and overlaps the next
    /// block's K | V copies with the current block's arithmetic.
    pub fn set_q3_attn_few(&mut self, on: Option<bool>) {
        self.q3_attn_few = on;
    }

    /// Key chunks of 512, 256 or 128 positions for this backend's decode
    /// rows (`None`: `DECODRS_Q3_DM_CHUNK`, else 512). Not a load choice: the
    /// chunk is part of a row's arithmetic.
    pub fn set_q3_dm_chunk(&mut self, chunk: Option<DmChunk>) {
        self.q3_dm_chunk = chunk;
    }

    /// CTAs up to which every chunk gets its own CTA (`None`: [`span1_max`]);
    /// 0 = CTAs always walk 512 keys of chunks, `usize::MAX` = never. Loads
    /// only (tests, timing).
    pub fn set_q3_dm_span1(&mut self, max_ctas: Option<usize>) {
        self.q3_dm_span1 = max_ctas;
    }

    /// The kernel for a call of `nd` decode rows in `ctas` CTAs of `span` chunks.
    fn dm_entry(&mut self, chunk: DmChunk, nd: usize, ctas: usize, span: usize) -> Result<(&'static str, u32)> {
        let [normal, few, looped] = chunk.entries();
        if span > 1 {
            return Ok((looped, 0));
        }
        let on = match self.q3_attn_few {
            Some(force) => force,
            None => few_default() && few_fits(ctas, self.info.sm_count as usize),
        };
        if nd > FEW_ROWS || !on || FEW_SMEM > self.info.max_smem_optin {
            return Ok((normal, 0));
        }
        let bit = 1u8 << chunk as u8;
        if self.q3_dmf_smem_set & bit == 0 {
            self.set_max_smem(few, FEW_SMEM)?;
            self.q3_dmf_smem_set |= bit;
        }
        self.q3_dmf_calls += 1;
        Ok((few, FEW_SMEM))
    }

    /// Calls that took the few-row variant so far (tests).
    pub fn q3_attn_few_calls(&self) -> u64 {
        self.q3_dmf_calls
    }

    pub(crate) fn dm_enabled(&self) -> bool {
        self.q3_attn_dm.unwrap_or_else(dm_default)
    }

    pub(crate) fn q3_attn_dm(&mut self, a: &DmArgs) -> Result<()> {
        let nd = a.n_dec;
        let chunk = self.q3_dm_chunk.unwrap_or_else(chunk_default);
        let maxch = a.max_kv.div_ceil(chunk.keys()).max(1);
        let nsc = (a.shared_keys / chunk.keys()).min(maxch);
        let ngroups = nd.div_ceil(DM_GROUP);
        // CTAs: per (group, span of shared chunks) and per (row, span of its other chunks)
        let items_at = |s: usize| nsc.div_ceil(s) * ngroups + nd * (maxch - nsc).div_ceil(s);
        let wide = 512 / chunk.keys();
        let span1 = self.q3_dm_span1.unwrap_or_else(|| span1_max(self.info.sm_count as usize));
        let span = if wide == 1 || items_at(1) * a.n_head_kv <= span1 { 1 } else { wide };
        let items = items_at(span);
        let rec = (super::q3::Q3_HD + 4) * 4;
        let part = self.scratch("q3_attn_dec_part", nd * a.n_head * maxch * rec)?;
        let pp = self.ptr(part.into(), nd * a.n_head * maxch * rec)?;
        let (entry, smem) = self.dm_entry(chunk, nd, items * a.n_head_kv, span)?;
        self.launch(
            entry,
            (items as u32, a.n_head_kv as u32),
            128,
            smem,
            &[
                Arg::Ptr(a.q),
                Arg::Ptr(a.out),
                Arg::Ptr(a.pos),
                Arg::Ptr(a.seq),
                Arg::Ptr(a.kbase),
                Arg::Ptr(a.vbase),
                Arg::Ptr(a.table),
                Arg::U32(a.stride),
                Arg::U32(a.page_rows),
                Arg::Ptr(a.block_bytes),
                Arg::U32(a.n_head as u32),
                Arg::U32(a.n_head_kv as u32),
                Arg::F32(a.scale),
                Arg::Ptr(pp),
                Arg::U32(maxch as u32),
                Arg::U32(nd as u32),
                Arg::U32(nsc as u32),
                Arg::U32(ngroups as u32),
                Arg::U32(span as u32),
                Arg::U32(a.half),
            ],
        )?;
        // rows of two chunks are merged inside a spanning CTA when nothing is shared
        let done = if span > 1 && nsc == 0 { 2 } else { 1 };
        if maxch > done {
            // the chunk in the merge kernel's terms: steps of 32 keys
            let ck = (chunk.keys() / 32) as u32;
            self.launch("q3_attn_dec_merge", (nd as u32, a.n_head as u32), 64, 0, &[Arg::Ptr(a.out), Arg::Ptr(pp), Arg::Ptr(a.pos), Arg::U32(a.n_head as u32), Arg::U32(ck), Arg::U32(maxch as u32), Arg::U32(a.half), Arg::U32(done as u32)])?;
        }
        Ok(())
    }
}
