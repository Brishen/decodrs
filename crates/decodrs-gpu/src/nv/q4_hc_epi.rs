//! [`crate::q4::Qwen4Ops::q4_mix_q`] on the NVIDIA backend: at a few rows
//! the glue of the quantized mixer rides in its products' epilogues
//! (`kernels/qhc_mv.ptx`): `q4g_mix_pre`, then the down and inject products
//! ending with `q4_hc_lo`'s arithmetic, then the up product ending with
//! `q4_hc_post`'s (a CTA takes the same 32 channels of all four streams).
//! Five launches become three; every output has the bits of
//! [`crate::q4::mix_q_composed`]. A part whose shape, format or row count
//! the epilogue kernels do not take runs as composed.

use super::qmat::{Epi, Pairs, QKernels, MV_CHUNK, MV_FUSED_MAX, MV_GROUPS_PER_WARP};
use super::qmv::{mv_args, mv_chunk_fit, mv_split_k, MvShape};
use super::qnames::{hc_kernel, hc_lo_sk_kernel};
use super::{Arg, NvBackend};
use crate::q4::{Q4HcLo, Q4HcPost, Q4HcPre, Q4MixQ};
use crate::qmat::{GROUP, TILE};
use crate::{QLinear, QMat, Result, View};

impl NvBackend {
    pub(crate) fn q4_mix_q_nv(&mut self, a: &Q4MixQ) -> Result<()> {
        let (nr, n, hc) = (a.n_rows, a.n, a.hc);
        self.q4_hc_pre_nv(&Q4HcPre { n_rows: nr, n, hc, res: a.res, add: a.add, norm: a.norm, xn: a.xn, eps: a.eps })?;
        let mut ops = vec![QLinear { w: a.down, x: a.xn, y: a.lo }];
        if let Some(w) = a.inject {
            ops.push(QLinear { w, x: a.xn, y: a.inj });
        }
        let inv = 1.0 / hc as f32;
        if self.hc_lo_fits(&ops, nr) {
            self.hc_lo_launch(&ops, nr, inv)?;
        } else {
            self.linear_q_many_impl(&ops, nr)?;
            self.q4_hc_lo_nv(&Q4HcLo { n_rows: nr, rank: a.down.rows, hc, lo: a.lo, inj: a.inject.map(|_| a.inj) })?;
        }
        if self.hc_post_fits(&a.up, nr, n, hc) {
            return self.hc_post_launch(&a.up, a.lo, a.xn, a.cur, nr, inv);
        }
        self.linear_q_impl(&a.up, a.lo, a.g, nr)?;
        self.q4_hc_post_nv(&Q4HcPost { n_rows: nr, n, hc, xn: a.xn, g: a.g, cur: a.cur })
    }

    /// A single matrix of a format with an epilogue entry, on the few-row kernel.
    fn hc_single(&self, w: &QMat, nr: usize, lo: bool) -> bool {
        nr >= 1 && w.n_mat == 1 && w.scale.is_none() && w.cols % GROUP == 0 && hc_kernel(w.fmt, lo).is_some() && self.q_kind(w.fmt, w.rows, w.cols, false, nr) == QKernels::Mv
    }

    fn hc_lo_fits(&self, ops: &[QLinear], nr: usize) -> bool {
        let f = ops[0].w.fmt;
        ops.iter().all(|o| o.w.fmt == f && o.w.cols == ops[0].w.cols && self.hc_single(&o.w, nr, true))
    }

    fn hc_post_fits(&self, up: &QMat, nr: usize, n: usize, hc: usize) -> bool {
        hc == 4 && up.rows == 4 * n && n % TILE == 0 && self.hc_single(up, nr, false)
    }

    /// `linear_q_many`'s launch of the products (the same shape and chunk)
    /// on the `*_mv_many_hclo` entry: product 0 `silu(y / hc)`, 1 `y / hc`.
    fn hc_lo_launch(&mut self, ops: &[QLinear], nr: usize, inv: f32) -> Result<()> {
        let cols = ops[0].w.cols;
        let x = if nr <= MV_FUSED_MAX { (0, self.ptr_f32(ops[0].x, nr * cols)?) } else { self.q_act(ops[0].x, nr, cols)? };
        let ng = cols / GROUP;
        let total_tiles: usize = ops.iter().map(|o| o.w.rows.div_ceil(TILE)).sum();
        if let Some(sk_name) = hc_lo_sk_kernel(ops[0].w.fmt) {
            let ks = mv_split_k(total_tiles, ng, nr, self.info.sm_count as usize);
            if ks > 1 {
                let gpk = ng.div_ceil(ks);
                let warps = gpk.clamp(1, 16);
                let nt = nr;
                let smem = warps * (256 + nt * 144) + 16;
                let (pp, pc) = self.mv_split_scratch(total_tiles, nt, ng)?;
                let mut args = vec![Arg::U32(cols as u32), Arg::U32(nr as u32), Arg::U32(nt as u32)];
                let tiles = self.many_product_args(ops, &[ops[0].x], &[x], nr, &mut args)?;
                args.extend([Arg::Ptr(1 | 2 << 8), Arg::F32(inv), Arg::U32(ks as u32), Arg::Ptr(pp), Arg::Ptr(pc)]);
                self.mv_smem_once()?;
                return self.launch(sk_name, (tiles as u32, ks as u32), (warps * 32) as u32, smem as u32, &args);
            }
        }
        let warps = ng.div_ceil(MV_GROUPS_PER_WARP).clamp(1, 16);
        let nt = nr.min(MV_CHUNK).min(mv_chunk_fit(warps, ng, 0));
        let sh = MvShape { warps, ngl: ng, nt, tbl: 0, tiles: 0 };
        let mut args = vec![Arg::U32(cols as u32), Arg::U32(nr as u32), Arg::U32(nt as u32)];
        let tiles = self.many_product_args(ops, &[ops[0].x], &[x], nr, &mut args)?;
        args.extend([Arg::Ptr(1 | 2 << 8), Arg::F32(inv)]);
        self.mv_smem_once()?;
        let name = hc_kernel(ops[0].w.fmt, true).expect("hc_lo_fits");
        self.launch(name, (tiles as u32, 1), (warps * 32) as u32, sh.smem() as u32, &args)
    }

    /// The up product of `lo` with `q4_hc_post` in the epilogue: a CTA per
    /// 32 channels of `cur`, its four stream tiles.
    fn hc_post_launch(&mut self, up: &QMat, lo: View, xn: View, cur: View, nr: usize, inv: f32) -> Result<()> {
        let (rows, cols) = (up.rows, up.cols);
        let (xq, xd) = if nr <= MV_FUSED_MAX { (0, self.ptr_f32(lo, nr * cols)?) } else { self.q_act(lo, nr, cols)? };
        let ngl = 4 * (cols / GROUP);
        let warps = ngl.div_ceil(MV_GROUPS_PER_WARP).clamp(1, 16);
        let nt = nr.min(MV_CHUNK).min(mv_chunk_fit(warps, ngl, 0));
        let sh = MvShape { warps, ngl, nt, tbl: 0, tiles: rows / 4 / TILE };
        let mb = up.fmt.device_mat_bytes(rows, cols);
        let pw = self.ptr(up.buf.into(), mb)?;
        let pcur = self.ptr_f32(cur, nr * rows / 4)?;
        let pxn = self.ptr_f32(xn, nr * rows)?;
        let pairs = Pairs { ids: 0, n: nr, xdiv: 1, rows: nr, epi: Epi::None, gin: false, act: None };
        let mut args = mv_args(up, pw, mb, 0, xq, xd, &pairs, pcur);
        args.extend([Arg::U32(nt as u32), Arg::Ptr(pxn), Arg::F32(inv)]);
        self.mv_smem_once()?;
        let name = hc_kernel(up.fmt, false).expect("hc_post_fits");
        self.launch(name, (sh.tiles as u32, 1), (warps * 32) as u32, sh.smem() as u32, &args)
    }
}
