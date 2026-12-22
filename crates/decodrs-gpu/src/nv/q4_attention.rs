//! [`Qwen4Ops::q4_attention`](crate::q4::Qwen4Ops) on the NVIDIA backend:
//! `kernels/q4_attn.ptx` (one CTA per (chunk of a row's key list, row, KV
//! head) writes partial-softmax records for the 12 query heads of the KV
//! head) and `kernels/q4_attn_merge.ptx` (per row and head, the records in
//! chunk order, then the gate).
//!
//! A row's list is dense (`0..=p`) or gathered (the selected pools' positions
//! and the tail); a record covers a fixed block of [`Q4_CHUNK`] entries of
//! that list (its softmax restarted), so a row's bits depend on its query,
//! its list and the cache only. How many consecutive records one CTA
//! computes (`span`) is a choice per call that changes no bits.

use super::q4_attn::{shape, Q4_GROUPS, Q4_HD, Q4_Q4_GROUPS};
use super::{Arg, NvBackend};
use crate::q4::Q4Attn;
use crate::Result;

/// Key-list entries per record (the kernel's `SUB`).
pub const Q4_CHUNK: usize = 128;

/// Records per CTA: `DECODRS_Q4_SPAN`, else 1 (measured: the time of a CTA
/// grows with its records at every tested row count).
fn span() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DECODRS_Q4_SPAN").ok().and_then(|v| v.parse().ok()).unwrap_or(1))
}

fn heads_override() -> Option<usize> {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DECODRS_Q4_HEADS").ok().and_then(|v| v.parse::<usize>().ok()))
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum AttnTcMode {
    Off,
    Always,
    Auto,
}

/// Opt-in Tensor-Core QSA kernel (`q4_attn_tc.ptx`, G <= 16):
/// - `DECODRS_Q4_ATTN_TC=1`: always use `q4_attn_tc` (1.37-1.50x faster in prefill and 1.20-1.25x
///   at R=4..16 decode; two-part f16 arithmetic, ~1e-6 from f32 CUDA-core).
/// - `DECODRS_Q4_ATTN_TC=auto`: use `q4_attn_tc` only where it wins (`rows >= 4 || max_kv >= 8192`),
///   keeping scalar `q4_attn_h4`/`h6` for short R=1 decode.
/// Default stays CUDA-core (`Off`) to keep recorded Qwen4 logit fingerprints bit-identical.
fn attn_tc_mode() -> AttnTcMode {
    static MODE: std::sync::OnceLock<AttnTcMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("DECODRS_Q4_ATTN_TC").as_deref() {
        Ok("1") => AttnTcMode::Always,
        Ok("auto") => AttnTcMode::Auto,
        _ => AttnTcMode::Off,
    })
}

/// f32 per record: m, l, padding, acc[256].
const Q4_REC: usize = Q4_HD + 4;

impl NvBackend {
    pub(crate) fn q4_attention_nv(&mut self, a: &Q4Attn) -> Result<()> {
        const W: &str = "q4_attention";
        let (nr, nh, nkv) = (a.rows.n_rows, a.n_head, a.n_head_kv);
        let group = if nkv > 0 && nh % nkv == 0 { nh / nkv } else { 0 };
        // the heads per CTA: a kernel's G dividing the group; half the group
        // when a kernel has it (6 of 12 measured faster than 12 at 1-16 decode
        // rows: half the serial work and registers per CTA; 4 of 8 by
        // analogy, not measured), else the whole group; DECODRS_Q4_HEADS overrides
        let groups: &[(usize, &'static str)] = if a.cache.kv_q4 { &Q4_Q4_GROUPS } else { &Q4_GROUPS };
        let fits: Vec<(usize, &'static str)> = groups.iter().copied().filter(|g| group > 0 && group % g.0 == 0).collect();
        if fits.is_empty() || a.hd != Q4_HD {
            return Err(shape(W, format!("the kernels serve head dim {Q4_HD} and query heads per KV head in multiples of {:?} (got {}, {nh} / {nkv})", groups.iter().map(|g| g.0).collect::<Vec<_>>(), a.hd)));
        }
        if a.sel.is_some() && (a.ratio == 0 || a.n_top == 0) {
            return Err(shape(W, "a selection needs ratio > 0 and n_top > 0".into()));
        }
        if nr == 0 {
            return Ok(());
        }
        let c = self.q4_dev(W, &a.cache, a.rows.n_seqs, a.ratio)?;
        if a.shared_keys % a.cache.kv.page_rows != 0 {
            return Err(shape(W, format!("shared_keys {} is not a multiple of {} rows", a.shared_keys, a.cache.kv.page_rows)));
        }
        let hd = Q4_HD;
        let q = self.ptr_f32(a.q, nr * nh * hd)?;
        let gate_len = (nr * nh - 1) * a.gate_stride + hd;
        let gate = self.ptr_f32(a.gate, gate_len)?;
        let out = self.ptr_f32(a.out, nr * nh * hd)?;
        if q % 16 != 0 || out % 16 != 0 {
            return Err(shape(W, "q and out are 16-byte aligned".into()));
        }
        let (sel, ratio, ntop) = match a.sel {
            Some(s) => (self.ptr(s, nr * a.n_top * 4)?, a.ratio, a.n_top),
            None => (0, 0, 0),
        };
        let want = heads_override();
        let tc_want = match attn_tc_mode() {
            AttnTcMode::Off => false,
            AttnTcMode::Always => true,
            AttnTcMode::Auto => nr >= 4 || a.rows.max_kv >= 8192,
        };
        let use_tc = !a.cache.kv_q4 && want.is_none() && tc_want && group > 0 && group <= 16;
        let chunk = Q4_CHUNK;
        // the longest list a row of the call can have
        let max_keys = if sel != 0 { a.rows.max_kv.min(ntop * ratio + ratio - 1) } else { a.rows.max_kv };
        let maxch = max_keys.div_ceil(chunk).max(1);
        let pos = self.ptr(a.rows.pos, nr * 4)?;
        let seq = self.ptr(a.rows.seq, nr * 4)?;
        let part_bytes = nr * nh * maxch * Q4_REC * 4;
        let part = self.scratch("q4_attn_part", part_bytes)?;
        let pp = self.ptr(part.into(), part_bytes)?;
        let [tbl, stride, prows, bb] = c.args();
        let sp = span().max(1);
        if use_tc {
            self.launch(
                "q4_attn_tc",
                (maxch.div_ceil(sp) as u32, (nr * nkv) as u32),
                128,
                0,
                &[
                    Arg::Ptr(q),
                    Arg::Ptr(c.kbase),
                    Arg::Ptr(c.vbase),
                    tbl,
                    stride,
                    prows,
                    bb,
                    Arg::Ptr(pos),
                    Arg::Ptr(seq),
                    Arg::Ptr(sel),
                    Arg::U32(ratio as u32),
                    Arg::U32(ntop as u32),
                    Arg::Ptr(pp),
                    Arg::U32(nh as u32),
                    Arg::U32(nkv as u32),
                    Arg::F32(a.scale),
                    Arg::U32(maxch as u32),
                    Arg::U32(sp as u32),
                    Arg::U32(group as u32),
                ],
            )?;
        } else {
            let (g, entry) = match want {
                Some(w) => *fits.iter().find(|f| f.0 == w).unwrap_or(&fits[0]),
                None => *fits.iter().find(|f| 2 * f.0 == group).or_else(|| fits.iter().find(|f| f.0 == group)).unwrap_or(&fits[0]),
            };
            let hs = group / g;
            self.launch(
                entry,
                (maxch.div_ceil(sp) as u32, (nr * nkv * hs) as u32),
                128,
                0,
                &[
                    Arg::Ptr(q),
                    Arg::Ptr(c.kbase),
                    Arg::Ptr(c.vbase),
                    tbl,
                    stride,
                    prows,
                    bb,
                    Arg::Ptr(pos),
                    Arg::Ptr(seq),
                    Arg::Ptr(sel),
                    Arg::U32(ratio as u32),
                    Arg::U32(ntop as u32),
                    Arg::Ptr(pp),
                    Arg::U32(nh as u32),
                    Arg::U32(nkv as u32),
                    Arg::F32(a.scale),
                    Arg::U32(maxch as u32),
                    Arg::U32(sp as u32),
                    Arg::U32(hs as u32),
                ],
            )?;
        }
        self.launch(
            "q4_attn_merge",
            (nh as u32, nr as u32),
            64,
            0,
            &[
                Arg::Ptr(pos),
                Arg::Ptr(sel),
                Arg::U32(ratio as u32),
                Arg::U32(ntop as u32),
                Arg::Ptr(pp),
                Arg::U32(nh as u32),
                Arg::U32(maxch as u32),
                Arg::U32(chunk as u32),
                Arg::Ptr(gate),
                Arg::U32(a.gate_stride as u32),
                Arg::Ptr(out),
            ],
        )
    }
}
