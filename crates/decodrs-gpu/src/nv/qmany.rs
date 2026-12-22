//! [`NvBackend::linear_q_many`]: several single-matrix Q8_0 / NVFP4
//! products of the same few rows in one launch of the few-row kernel
//! (`q8_mv_many` / `fp4_mv_many`): the CTAs of product j are the tiles
//! `[end_{j-1}, end_j)` of the grid, its pointers are launch parameters (no
//! upload per call). Each result is the bits `linear_q` gives. With
//! dense products (`ink_linear_q_many_small`): `*_many_d`, whose CTAs past
//! the tiles compute them with `ink_linear_small`'s arithmetic.

use super::qmat::{QKernels, MV_CHUNK, MV_FUSED_MAX, MV_GROUPS_PER_WARP};
use super::qmv::mv_chunk_fit;
use super::qnames::{kernel, mv_entries, table_bytes, QVar};
use super::{Arg, NvBackend};
use crate::qmat::{GROUP, TILE};
use crate::ink::InkDense;
use crate::{DType, QLinear, Result, View};

/// Products per launch.
const MANY_MAX: usize = 5;
/// Dense (F32 / BF16) products a `*_many_d` launch adds.
const DENSE_MAX: usize = 3;

impl NvBackend {
    pub(crate) fn linear_q_many_impl(&mut self, ops: &[QLinear], n_rows: usize) -> Result<()> {
        if n_rows == 0 || ops.is_empty() {
            return Ok(());
        }
        if !self.many_fits(ops, n_rows) {
            if ops.len() > 1 && self.mix_fits(ops, n_rows) {
                return self.q_many_launch(ops, &[], n_rows, true);
            }
            // When every op shares the same input activation `x` and width `cols`
            // (e.g. QKV+gate+alpha+beta or Q+K+V at n_rows >= 8 / prefill), round
            // `x` to int8 once instead of launching `q8_act` per matrix.
            let shared_x = ops.len() > 1
                && n_rows > super::qmat::MV_FUSED_MAX
                && ops.iter().all(|o| o.w.n_mat == 1 && o.x == ops[0].x && o.w.cols == ops[0].w.cols);
            let act = if shared_x { Some(self.q_act(ops[0].x, n_rows, ops[0].w.cols)?) } else { None };
            for o in ops {
                if let Some(a) = act {
                    let py = self.ptr_f32(o.y, n_rows * o.w.rows)?;
                    let pairs = super::qmat::Pairs { ids: 0, n: n_rows, xdiv: 1, rows: n_rows, epi: super::qmat::Epi::None, gin: false, act: Some(a) };
                    self.q_run(&o.w, o.x, n_rows, &pairs, py)?;
                } else {
                    self.linear_q_impl(&o.w, o.x, o.y, n_rows)?;
                }
            }
            return Ok(());
        }
        for chunk in ops.chunks(MANY_MAX) {
            self.q_many_launch(chunk, &[], n_rows, false)?;
        }
        Ok(())
    }

    /// Products of different formats that can share one mixed launch
    /// (`qmix_mv_many_d`): the formats it holds, one matrix each, same cols,
    /// few-row kernels.
    fn mix_fits(&self, ops: &[QLinear], n_rows: usize) -> bool {
        let cols = ops[0].w.cols;
        ops.len() <= MANY_MAX
            && ops.iter().all(|o| o.w.n_mat == 1 && o.w.scale.is_none() && o.w.cols == cols && mix_code(o.w.fmt).is_some())
            && ops.iter().all(|o| self.q_kind(o.w.fmt, o.w.rows, o.w.cols, false, n_rows) == QKernels::Mv)
    }

    /// The products can share one few-row launch.
    fn many_fits(&self, ops: &[QLinear], n_rows: usize) -> bool {
        let first = &ops[0].w;
        kernel(first.fmt, QVar::MvMany).is_some()
            && ops.iter().all(|o| o.w.n_mat == 1 && o.w.scale.is_none() && o.w.fmt.image() == first.fmt.image() && o.w.cols == first.cols)
            && ops.iter().all(|o| self.q_kind(o.w.fmt, o.w.rows, o.w.cols, false, n_rows) == QKernels::Mv)
    }

    /// `linear_q_many` + `ink_linear_small` in one launch when both fit
    /// (`*_many_d`: the dense products run `inkg_dot.inc`'s arithmetic in
    /// CTAs after the quantized products' tiles), else the two calls.
    pub(crate) fn linear_q_many_small_impl(&mut self, ops: &[QLinear], small: &[InkDense], n_rows: usize) -> Result<()> {
        let dense_ok = |o: &InkDense| o.cols % 4 == 0 && matches!(o.dtype, DType::F32 | DType::BF16);
        if n_rows == 0 {
            return Ok(());
        }
        let small_ok = !small.is_empty() && small.len() <= DENSE_MAX && small.iter().all(dense_ok);
        if !ops.is_empty() && small_ok && ops.len() <= MANY_MAX && kernel(ops[0].w.fmt, QVar::MvManyD).is_some() && self.many_fits(ops, n_rows) {
            return self.q_many_launch(ops, small, n_rows, false);
        }
        // the new formats: one mixed launch for the products and the dense ones
        if !ops.is_empty() && small_ok && self.mix_fits(ops, n_rows) {
            return self.q_many_launch(ops, small, n_rows, true);
        }
        self.linear_q_many_impl(ops, n_rows)?;
        self.ink_linear_small_impl(small, n_rows)
    }

    fn q_many_launch(&mut self, ops: &[QLinear], small: &[InkDense], n_rows: usize, mix: bool) -> Result<()> {
        let (fmt, cols) = (ops[0].w.fmt, ops[0].w.cols);
        // activations: f32 rows (rounded in the kernel) or int8 per distinct input
        let fused = n_rows <= MV_FUSED_MAX;
        let mut xs: Vec<View> = Vec::new();
        for o in ops {
            if !xs.contains(&o.x) {
                xs.push(o.x);
            }
        }
        let mut xp = Vec::new();
        for (i, x) in xs.iter().enumerate() {
            xp.push(if fused { (0, self.ptr_f32(*x, n_rows * cols)?) } else { self.q_act_at(*x, n_rows, cols, i * n_rows, xs.len() * n_rows)? });
        }
        let ng = cols / GROUP;
        let warps = ng.div_ceil(MV_GROUPS_PER_WARP).clamp(1, 16);
        let tbl = table_bytes(fmt);
        let nt = n_rows.min(MV_CHUNK).min(mv_chunk_fit(warps, ng, tbl));
        let mut args = vec![Arg::U32(cols as u32), Arg::U32(n_rows as u32), Arg::U32(nt as u32)];
        let end = self.many_product_args(ops, &xs, &xp, n_rows, &mut args)?;
        let mut dend = 0usize;
        // dense products: one warp per output, the grid's first CTAs
        for j in 0..if small.is_empty() && !mix { 0 } else { DENSE_MAX } {
            match small.get(j) {
                Some(o) => {
                    let (pw, bf) = match o.dtype {
                        DType::BF16 => (self.ptr(o.w, o.rows * o.cols * 2)?, true),
                        _ => (self.ptr_f32(o.w, o.rows * o.cols)?, false),
                    };
                    let px = self.ptr_f32(o.x, n_rows * o.cols)?;
                    if pw % if bf { 8 } else { 16 } != 0 || px % 16 != 0 {
                        return Err(crate::Error::Shape("ink_linear_q_many_small: dense weights 16-byte (F32) / 8-byte (BF16) and inputs 16-byte aligned".into()));
                    }
                    let py = self.ptr_f32(o.y, n_rows * o.rows)?;
                    dend += o.rows.div_ceil(warps);
                    args.extend([Arg::Ptr(dend as u64 | (o.rows as u64) << 32), Arg::Ptr(pw), Arg::Ptr(px), Arg::Ptr(py), Arg::Ptr(o.cols as u64 | (bf as u64) << 32)]);
                }
                None => args.extend([Arg::Ptr(dend as u64), Arg::Ptr(0), Arg::Ptr(0), Arg::Ptr(0), Arg::Ptr(0)]),
            }
        }
        let smem = warps * (256 + nt * 144) + ng * nt * 128 + tbl;
        let var = if small.is_empty() { QVar::MvMany } else { QVar::MvManyD };
        let name = if mix { "qmix_mv_many_d" } else { kernel(fmt, var).expect("checked by the callers") };
        if mix {
            let codes = ops.iter().enumerate().fold(0u64, |a, (j, o)| a | (mix_code(o.w.fmt).unwrap() as u64) << (8 * j));
            args.push(Arg::Ptr(codes));
        }
        if !self.q_mv_many_smem_set {
            for n in mv_entries() {
                self.set_max_smem(n, 96 * 1024)?;
            }
            self.q_mv_many_smem_set = true;
        }
        self.launch(name, ((dend + end) as u32, 1), (warps * 32) as u32, smem as u32, &args)
    }
}

impl NvBackend {
    /// The [`MANY_MAX`] products' parameters (q_mv.inc's MV_MANY_PARAMS
    /// after `p_nt`: tile end | rows << 32, weights, activations, output),
    /// product j's input `xp[i]` for `xs[i] == x`; returns the tile count.
    pub(crate) fn many_product_args(&mut self, ops: &[QLinear], xs: &[View], xp: &[(u64, u64)], n_rows: usize, args: &mut Vec<Arg>) -> Result<usize> {
        let mut end = 0usize;
        for j in 0..MANY_MAX {
            match ops.get(j) {
                Some(o) => {
                    end += o.w.rows.div_ceil(TILE);
                    let (xq, xd) = xp[xs.iter().position(|x| *x == o.x).unwrap()];
                    let pw = self.ptr(o.w.buf.into(), o.w.fmt.device_mat_bytes(o.w.rows, o.w.cols))?;
                    let py = self.ptr_f32(o.y, n_rows * o.w.rows)?;
                    args.extend([Arg::Ptr(end as u64 | (o.w.rows as u64) << 32), Arg::Ptr(pw), Arg::Ptr(xq), Arg::Ptr(xd), Arg::Ptr(py)]);
                }
                None => args.extend([Arg::Ptr(end as u64), Arg::Ptr(0), Arg::Ptr(0), Arg::Ptr(0), Arg::Ptr(0)]),
            }
        }
        Ok(end)
    }
}

/// Format code of a product in the mixed launch (kernels/qmix_mv.ptx).
pub(crate) fn mix_code(fmt: crate::qmat::QFmt) -> Option<u8> {
    use crate::qmat::QFmt::*;
    Some(match fmt {
        Q2_0 => 0,
        Q3K => 1,
        Q4K => 2,
        Q5K => 3,
        Q6K => 4,
        Iq4Xs => 5,
        Q4_0 => 6,
        Q5_0 => 7,
        Iq4Nl => 8,
        _ => return None,
    })
}
