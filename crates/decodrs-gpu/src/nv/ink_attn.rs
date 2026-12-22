//! [`InklingOps::ink_attention`](crate::ink::InklingOps) on the NVIDIA
//! backend, one launch (`kernels/ink_attn.ptx`): one CTA per (key chunk,
//! tile of up to [`INK_TILE`] rows of one sequence, KV head) writes a
//! partial-softmax record per row and query head; the last CTA of a tile
//! merges them in chunk order with the zero sink logit and applies the gate.
//! Chunks are fixed blocks of absolute positions ([`INK_CHUNK_SLIDE`] or
//! [`INK_CHUNK_FULL`] keys), so a row's output depends on its own query,
//! position and window only: bitwise independent of the other rows.
//!
//! Measured choices (ledger: `kloop-ink-attn/ledger.tsv`, RTX 3090):
//! * The relative bias `<r, rel_bias[d]>` is computed in the chunk's CTA,
//!   once per (row, head, key); removing it entirely saves <= 2.4% on decode
//!   and ~6% on prompts, the ceiling of what a precomputed table could gain.
//! * Larger prompt tiles (8 rows, 8 or 16 warps) were slower than 4: the
//!   per-sub-block phases, not key/value bytes, bound prompts.
//! * Shared prefixes on full slots ([`InkAttn::shared_keys`]): the whole
//!   chunks below it are read by extra tiles of 4 consecutive rows of the
//!   call, of any sequences; a row's records do not change, so neither do
//!   its bits. Merging is per row: the CTA completing a row's chunks merges it.
//! * `ptxas` sinks global loads to their first use; a `fence.cta` after a
//!   batch of loads keeps them one round trip (the K rows).

use super::{cu, Arg, NvBackend};
use crate::ink::{InkAttn, KvPages};
use crate::{Error, Result};

/// Keys per chunk on sliding-window slots and on full-attention slots.
pub const INK_CHUNK_SLIDE: usize = 128;
pub const INK_CHUNK_FULL: usize = 512;
/// Rows of one sequence that share a CTA's key and value reads (`RT`):
/// `ink_attn`; calls whose sequences all have one row take `ink_attn_r1`
/// (tiles of one row, the same instructions per row).
pub const INK_TILE: usize = 4;
/// `ink_attn_r1`'s shared-memory carveout, percent of the SM's 100 KiB:
/// 32 KiB hold 5 CTAs and leave the rest to L1, which merges the K rows'
/// 16-byte reads (6 CTAs, or a small L1, measured 3-12% slower).
const INK_R1_CARVEOUT: i32 = 32;
const CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: i32 = 9;
/// Counters kept zeroed between calls (one per row and KV head).
const INK_COUNTERS: usize = 1 << 16;
/// The shapes the kernels are written for (`G`, `HD`, `NREL` in the kernels).
pub(crate) const INK_GROUP: usize = 3;
pub(crate) const INK_HD: usize = 128;
pub(crate) const INK_NREL: usize = 16;

/// A [`KvPages`] as kernel arguments.
pub(crate) struct KvDev {
    pub kbase: u64,
    pub vbase: u64,
    pub table: u64,
    pub stride: u32,
    pub wrap: u32,
    pub page_rows: u32,
    pub block_bytes: u64,
}

impl KvDev {
    /// `table, table_stride, wrap, page_rows, block_bytes` in kernel order.
    pub fn args(&self) -> [Arg; 5] {
        [Arg::Ptr(self.table), Arg::U32(self.stride), Arg::U32(self.wrap), Arg::U32(self.page_rows), Arg::Ptr(self.block_bytes)]
    }
}

impl NvBackend {
    /// Check `kv` and resolve its pointers (`n_seqs` table rows).
    pub(crate) fn kv_dev(&self, kv: &KvPages, n_seqs: usize) -> Result<KvDev> {
        if kv.page_rows == 0 || kv.table_stride == 0 || (kv.wrap > 0 && kv.wrap > kv.table_stride) {
            return Err(Error::Shape("ink kv pages: page_rows, table_stride and wrap".into()));
        }
        if kv.block_bytes % 16 != 0 || kv.k_off % 16 != 0 || kv.v_off % 16 != 0 || kv.page_rows > u32::MAX as usize {
            return Err(Error::Shape("ink kv pages: block_bytes, k_off and v_off are multiples of 16".into()));
        }
        let pool = self.ptr(kv.pool, 0)?;
        if pool % 16 != 0 {
            return Err(Error::Shape("ink kv pages: the pool is 16-byte aligned".into()));
        }
        Ok(KvDev {
            kbase: pool + kv.k_off as u64,
            vbase: pool + kv.v_off as u64,
            table: self.ptr(kv.table, n_seqs * kv.table_stride * 4)?,
            stride: kv.table_stride as u32,
            wrap: kv.wrap as u32,
            page_rows: kv.page_rows as u32,
            block_bytes: kv.block_bytes as u64,
        })
    }

    /// Shapes the Inkling attention kernels serve.
    pub(crate) fn ink_attn_shape(n_head: usize, n_head_kv: usize, hd: usize, n_rel: usize) -> Result<()> {
        if hd != INK_HD || n_rel != INK_NREL || n_head_kv == 0 || n_head != INK_GROUP * n_head_kv {
            return Err(Error::Shape(format!(
                "ink attention kernels serve head dim {INK_HD}, {INK_NREL} relative dims and {INK_GROUP} query heads per KV head (got {hd}, {n_rel}, {n_head} / {n_head_kv})"
            )));
        }
        Ok(())
    }

    pub(crate) fn ink_attention_nv(&mut self, a: &InkAttn) -> Result<()> {
        let (nr, nh, nkv) = (a.rows.n_rows, a.n_head, a.n_head_kv);
        Self::ink_attn_shape(nh, nkv, a.hd, a.n_rel)?;
        if nr == 0 {
            return Ok(());
        }
        let kv = &a.kv;
        if kv.wrap > 0 && a.window > 0 && a.rows.max_seq_rows + a.window > kv.wrap * kv.page_rows + 1 {
            return Err(Error::Shape(format!("ink_attention: {} rows of one sequence overflow a ring of {} blocks", a.rows.max_seq_rows, kv.wrap)));
        }
        let qw = nh * INK_HD;
        let kd = self.kv_dev(kv, a.rows.n_seqs)?;
        let q = self.ptr_f32(a.q, nr * qw)?;
        let r = self.ptr_f32(a.r, nr * nh * INK_NREL)?;
        let sink = self.ptr_f32(a.sink, nr * nh)?;
        let relb = self.ptr_f32(a.rel_bias, a.extent * INK_NREL)?;
        let out = self.ptr_f32(a.out, nr * qw)?;
        let gate = match a.gate {
            Some(g) => self.ptr_f32(g, nr * qw)?,
            None => 0,
        };
        if (relb | out | gate) % 16 != 0 {
            return Err(Error::Shape("ink_attention: rel_bias, out and gate are 16-byte aligned".into()));
        }
        let pos = self.ptr(a.rows.pos, nr * 4)?;
        let span = self.ptr(a.rows.span, a.rows.n_seqs * 8)?;
        // whole chunks of the shared prefix (full slots): one group of rows of
        // any sequences reads them (`ink_attn_shared.inc`)
        if a.shared_keys % kv.page_rows != 0 || a.shared_keys > a.rows.max_kv {
            return Err(Error::Shape(format!("ink_attention: shared_keys {} is not a multiple of {} rows within max_kv", a.shared_keys, kv.page_rows)));
        }
        let sc = if a.window == 0 { a.shared_keys / INK_CHUNK_FULL } else { 0 };
        // tiles of one row unless rows of a sequence or of the shared prefix can share reads
        let (entry, rt) = if a.rows.max_seq_rows <= 1 && sc == 0 { ("ink_attn_r1", 1) } else { ("ink_attn", INK_TILE) };
        let ck = if a.window > 0 { INK_CHUNK_SLIDE } else { INK_CHUNK_FULL };
        // chunks a tile may touch (and a row may have), from the host hint
        let maxch = if a.window > 0 { (a.window.min(a.rows.max_kv) + rt) / ck + 2 } else { a.rows.max_kv.div_ceil(ck).max(1) };
        let normal = nr.div_ceil(rt) + a.rows.n_seqs;
        let tiles = normal + if sc > 0 { nr.div_ceil(rt) } else { 0 };
        if nr * nkv > INK_COUNTERS || tiles * nkv > u16::MAX as usize {
            return Err(Error::Shape(format!("ink_attention: {nr} rows of {} sequences is too many", a.rows.n_seqs)));
        }
        let seq = self.ptr(a.rows.seq, nr * 4)?;
        let rec = (INK_HD + 4) * 4;
        let part = self.scratch("ink_attn_part", nr * nh * maxch * rec)?;
        let pp = self.ptr(part.into(), nr * nh * maxch * rec)?;
        let fresh = self.scratch.get("ink_attn_cnt").is_none();
        let cnt = self.scratch("ink_attn_cnt", INK_COUNTERS * 4)?;
        if fresh {
            crate::Backend::zero(self, cnt.into(), INK_COUNTERS * 4)?;
        }
        let pc = self.ptr(cnt.into(), INK_COUNTERS * 4)?;
        if rt == 1 {
            self.ink_r1_carveout()?;
        }
        let [tbl, stride, wrap, prows, bb] = kd.args();
        self.launch(
            entry,
            (maxch.max(sc) as u32, (tiles * nkv) as u32),
            128,
            0,
            &[
                Arg::Ptr(q),
                Arg::Ptr(r),
                Arg::Ptr(sink),
                Arg::Ptr(relb),
                Arg::U32(a.extent as u32),
                Arg::U32(a.window as u32),
                Arg::Ptr(kd.kbase),
                Arg::Ptr(kd.vbase),
                tbl,
                stride,
                wrap,
                prows,
                bb,
                Arg::Ptr(pos),
                Arg::Ptr(span),
                Arg::U32(a.rows.n_seqs as u32),
                Arg::Ptr(pp),
                Arg::Ptr(pc),
                Arg::Ptr(gate),
                Arg::Ptr(out),
                Arg::U32(nh as u32),
                Arg::U32(nkv as u32),
                Arg::F32(a.scale),
                Arg::U32(maxch as u32),
                Arg::U32(ck as u32),
                Arg::Ptr(seq),
                Arg::U32(nr as u32),
                Arg::U32(normal as u32),
                Arg::U32(sc as u32),
            ],
        )
    }

    /// Set `ink_attn_r1`'s carveout once per context.
    fn ink_r1_carveout(&mut self) -> Result<()> {
        if !self.ink_r1_carveout_set {
            let f = self.func("ink_attn_r1")?;
            let pct = std::env::var("DECODRS_INK_CARVEOUT").ok().and_then(|v| v.parse().ok()).unwrap_or(INK_R1_CARVEOUT);
            cu!(self, (self.cu.func_set_attribute)(f, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, pct));
            self.ink_r1_carveout_set = true;
        }
        Ok(())
    }
}
