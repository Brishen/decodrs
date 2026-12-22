//! Attention and gated-delta-net launch logic.
use super::{Arg, NvBackend};
use crate::{AttnArgs, Error, GdnArgs, Result};

/// Most query heads per KV head the K/V-sharing kernel `attention_g` is
/// unrolled for (`GMAX` in `kernels/attn.ptx`); wider groups use `attention`.
const ATTN_GMAX: usize = 6;

impl NvBackend {
    /// Bench / test only: force the one-CTA-per-head `attention` kernel even
    /// where `attention_g` applies.
    pub fn set_attention_ungrouped(&mut self, on: bool) {
        self.attn_ungrouped = on;
    }

    /// Kernel and key split of an attention launch: `(kernel, CTAs per
    /// split, nsplit, klen)`. The split decides the order in which a query's
    /// keys are summed, so two launches agree bit for bit only if it is the
    /// same (the two-query kernel of the decode pass relies on this).
    pub(crate) fn attn_geometry(&self, nt: usize, n_kv: usize, nh: usize, nkv: usize) -> (&'static str, usize, usize, usize) {
        let group = nh / nkv;
        let grouped = group <= ATTN_GMAX && !self.attn_ungrouped;
        let (kernel, units, resident, min_keys) = if grouped { ("attention_g", nkv, 4, 32) } else { ("attention", nh, 6, 64) };
        let want = (resident * self.info.sm_count as usize).div_ceil(units * nt);
        let raw = want.clamp(1, (n_kv / min_keys).max(1));
        // Power-of-two nsplit below `want` avoids changing grid geometry every
        // 32 keys (which otherwise invalidates CUDA graph pass replay).
        let nsplit = if raw < want { 1usize << (usize::BITS - 1 - raw.leading_zeros()) } else { raw };
        let klen = n_kv.div_ceil(nsplit).div_ceil(8) * 8;
        (kernel, units, nsplit, klen)
    }

    /// The decode pass's attention: one query, or two (`a.n_tok <= 2`), each
    /// bit-identical to a one-query `attention` launch at its position. One
    /// launch of `attention_g2` (same arithmetic as `attention_g` without
    /// its shared-memory bank conflict; for two queries the K/V rows are read
    /// once) when the one-query key split is the same for both positions,
    /// which it is except where it changes (every 32 keys below 2176, every
    /// 544 above); one-query launches of `attention` otherwise.
    pub(crate) fn attention_pair_impl(&mut self, a: &AttnArgs) -> Result<()> {
        let (nt, nh, nkv, hd) = (a.n_tok, a.n_head, a.n_head_kv, a.hd);
        if !(1..=2).contains(&nt) || a.n_kv < nt {
            return Err(Error::Shape("attention_pair: one or two query tokens".into()));
        }
        if nkv == 0 || nh % nkv != 0 || hd > 256 || hd == 0 {
            return Err(Error::Shape("attention: need n_head % n_head_kv == 0, hd <= 256".into()));
        }
        let g0 = self.attn_geometry(1, a.n_kv + 1 - nt, nh, nkv);
        let g1 = self.attn_geometry(1, a.n_kv, nh, nkv);
        if g0 != g1 || g1.0 != "attention_g" || self.attn_pair_off {
            for t in 0..nt {
                let one = AttnArgs { q: a.q.add_f32(t * nh * hd), out: a.out.add_f32(t * nh * hd), n_tok: 1, n_kv: a.n_kv + 1 - nt + t, ..*a };
                self.attention_impl(&one)?;
            }
            return Ok(());
        }
        let (_, units, nsplit, klen) = g1;
        if a.k_cache.off % 2 != 0 || a.v_cache.off % 2 != 0 {
            return Err(Error::Shape("attention: unaligned f16 cache view".into()));
        }
        let pq = self.ptr_f32(a.q, nt * nh * hd)?;
        let pk = self.ptr(a.k_cache, a.n_kv * nkv * hd * 2)?;
        let pv = self.ptr(a.v_cache, a.n_kv * nkv * hd * 2)?;
        let po = self.ptr_f32(a.out, nt * nh * hd)?;
        let rec = hd + 2;
        let part = self.scratch("attn_part", nt * nh * nsplit * rec * 4)?;
        let pp = self.ptr(part.into(), nt * nh * nsplit * rec * 4)?;
        self.launch(
            "attention_g2",
            ((units * nsplit) as u32, 1),
            256,
            0,
            &[
                Arg::Ptr(pq),
                Arg::Ptr(pk),
                Arg::Ptr(pv),
                Arg::Ptr(pp),
                Arg::U32(nt as u32),
                Arg::U32(a.n_kv as u32),
                Arg::U32(nh as u32),
                Arg::U32(nkv as u32),
                Arg::U32(hd as u32),
                Arg::F32(a.scale),
                Arg::U32(nsplit as u32),
                Arg::U32(klen as u32),
            ],
        )?;
        self.launch("attn_merge", (nh as u32, nt as u32), 256, 0, &[Arg::Ptr(pp), Arg::Ptr(po), Arg::U32(nh as u32), Arg::U32(hd as u32), Arg::U32(nsplit as u32)])
    }

    /// Bench / test only: always run the two queries of `attention_pair` as
    /// two one-query launches.
    pub fn set_attention_pair_off(&mut self, off: bool) {
        self.attn_pair_off = off;
    }

    pub(crate) fn attention_impl(&mut self, a: &AttnArgs) -> Result<()> {
        let (nt, nh, nkv, hd) = (a.n_tok, a.n_head, a.n_head_kv, a.hd);
        if nt == 0 {
            return Ok(());
        }
        if nkv == 0 || nh % nkv != 0 || a.n_kv < nt || hd > 256 || hd == 0 {
            return Err(Error::Shape("attention: need n_head % n_head_kv == 0, n_kv >= n_tok, hd <= 256".into()));
        }
        if a.k_cache.off % 2 != 0 || a.v_cache.off % 2 != 0 {
            return Err(Error::Shape("attention: unaligned f16 cache view".into()));
        }
        if self.attention_mma(a)? {
            return Ok(());
        }
        // Few-token causal attention at longer contexts (where the KV cache
        // exceeds L2 and is VRAM-bandwidth-bound): pair consecutive queries
        // through `attention_g2` so each K/V row is read once per pair (2x less
        // KV bandwidth) without `attention_g`'s shared-memory bank conflict.
        // At short contexts (< 1024 keys, L2-resident) one `attention_g` launch
        // is faster than nt/2 paired launches.
        if nt >= 2 && a.n_kv >= 1024 && nh / nkv <= ATTN_GMAX && !self.attn_ungrouped && !self.attn_pair_off {
            let mut t = 0;
            while t < nt {
                let k = (nt - t).min(2);
                let sub = AttnArgs {
                    q: a.q.add_f32(t * nh * hd),
                    out: a.out.add_f32(t * nh * hd),
                    n_tok: k,
                    n_kv: a.n_kv - nt + t + k,
                    ..*a
                };
                self.attention_pair_impl(&sub)?;
                t += k;
            }
            return Ok(());
        }
        let pq = self.ptr_f32(a.q, nt * nh * hd)?;
        let pk = self.ptr(a.k_cache, a.n_kv * nkv * hd * 2)?;
        let pv = self.ptr(a.v_cache, a.n_kv * nkv * hd * 2)?;
        let po = self.ptr_f32(a.out, nt * nh * hd)?;
        // One CTA per (query, head, key split), or per (query, KV head, key
        // split) when the kernel that shares K/V loads between the query
        // heads of a KV head applies. Split the key range so that a single
        // decode token still fills the card, but never below `min_keys`
        // keys per split (each split costs a merge record per head).
        let (kernel, units, nsplit, klen) = self.attn_geometry(nt, a.n_kv, nh, nkv);
        let rec = hd + 2;
        let part = self.scratch("attn_part", nt * nh * nsplit * rec * 4)?;
        let pp = self.ptr(part.into(), nt * nh * nsplit * rec * 4)?;
        self.launch(
            kernel,
            ((units * nsplit) as u32, nt as u32),
            256,
            0,
            &[
                Arg::Ptr(pq),
                Arg::Ptr(pk),
                Arg::Ptr(pv),
                Arg::Ptr(pp),
                Arg::U32(nt as u32),
                Arg::U32(a.n_kv as u32),
                Arg::U32(nh as u32),
                Arg::U32(nkv as u32),
                Arg::U32(hd as u32),
                Arg::F32(a.scale),
                Arg::U32(nsplit as u32),
                Arg::U32(klen as u32),
            ],
        )?;
        self.launch(
            "attn_merge",
            (nh as u32, nt as u32),
            256,
            0,
            &[Arg::Ptr(pp), Arg::Ptr(po), Arg::U32(nh as u32), Arg::U32(hd as u32), Arg::U32(nsplit as u32)],
        )
    }

    pub(crate) fn gdn_delta_impl(&mut self, a: &GdnArgs) -> Result<()> {
        let (nt, hk, hv, s) = (a.n_tok, a.hk, a.hv, a.s);
        if nt == 0 {
            return Ok(());
        }
        if !s.is_power_of_two() || !(32..=128).contains(&s) || hk == 0 || hv == 0 {
            return Err(Error::Shape("gdn_delta: head dim must be 32, 64 or 128".into()));
        }
        if self.gdn_rows(a)? {
            return Ok(());
        }
        let w = 2 * hk * s + hv * s;
        let args = [
            Arg::Ptr(self.ptr_f32(a.qkv, nt * w)?),
            Arg::Ptr(self.ptr_f32(a.alpha, nt * hv)?),
            Arg::Ptr(self.ptr_f32(a.beta, nt * hv)?),
            Arg::Ptr(self.ptr_f32(a.dt_bias, hv)?),
            Arg::Ptr(self.ptr_f32(a.a, hv)?),
            Arg::Ptr(self.ptr_f32(a.state, hv * s * s)?),
            Arg::Ptr(self.ptr_f32(a.out, nt * hv * s)?),
            Arg::U32(nt as u32),
            Arg::U32(hk as u32),
            Arg::U32(hv as u32),
            Arg::U32(s as u32),
            Arg::F32(a.eps),
            Arg::F32(1.0 / (s as f32).sqrt()),
        ];
        // state [s][s+1] (padded rows) + raw k [s] + raw q [s] + 4 warps x 3 partial sums
        let smem = (s * (s + 1) * 4 + 8 * s + 48) as u32;
        if !self.gdn_smem_set {
            // 66 KiB for s = 128: above the 48 KiB default, needs the opt-in
            self.set_max_smem("gdn_delta", (128 * 129 * 4 + 8 * 128 + 48) as u32)?;
            self.gdn_smem_set = true;
        }
        self.launch("gdn_delta", (hv as u32, 1), s as u32, smem, &args)
    }
}
