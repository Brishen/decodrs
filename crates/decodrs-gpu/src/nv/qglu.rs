//! [`NvBackend`]'s gate/up products with ggml's SiLU GLU
//! (`Backend::linear_q_experts_glu`, `Backend::linear_q_glu`): few rows run
//! the `*_mv_glu` kernels (gate tile and up tile in one CTA, `silu_mul`'s
//! instructions on the two sums, the product never written); many rows
//! the product into a scratch buffer, then `glu_split`. Either way the
//! bits of `linear_q_experts` / `linear_q` then `silu_mul` per row.

use super::qmat::{Epi, Pairs, QKernels};
use super::qnames::{kernel, QVar};
use super::{Arg, NvBackend};
use crate::{QMat, Result, View};

impl NvBackend {
    /// The fused few-row kernel serves this call.
    pub(crate) fn glu_fused(&self, w: &QMat, experts: bool, n_rows: usize) -> bool {
        self.q_kind(w.fmt, w.rows, w.cols, experts, n_rows) == QKernels::Mv && w.rows % 64 == 0 && kernel(w.fmt, QVar::MvGlu).is_some()
    }

    pub(crate) fn linear_q_experts_glu_impl(&mut self, w: &QMat, x: View, ids: View, k: usize, act: View, n_rows: usize) -> Result<()> {
        let n = n_rows * k;
        if n == 0 {
            return Ok(());
        }
        let nff = w.rows / 2;
        if !self.glu_fused(w, true, n_rows) {
            let gu = self.scratch("q_glu_gu", n * w.rows * 4)?;
            self.linear_q_experts_impl(w, x, false, ids, k, gu.into(), n_rows)?;
            return self.glu_split(gu.into(), act, n, nff);
        }
        let pid = self.ptr(ids, n * 4)?;
        let py = self.ptr_f32(act, n * nff)?;
        let pairs = Pairs { ids: pid, n, xdiv: k, rows: n_rows, epi: Epi::Glu, gin: false, act: None };
        self.q_run(w, x, n_rows, &pairs, py)
    }

    pub(crate) fn linear_q_glu_impl(&mut self, w: &QMat, x: View, act: View, n_rows: usize) -> Result<()> {
        if n_rows == 0 {
            return Ok(());
        }
        let nff = w.rows / 2;
        if w.n_mat != 1 || !self.glu_fused(w, false, n_rows) {
            let gu = self.scratch("q_glu_gu", n_rows * w.rows * 4)?;
            self.linear_q_impl(w, x, gu.into(), n_rows)?;
            return self.glu_split(gu.into(), act, n_rows, nff);
        }
        let py = self.ptr_f32(act, n_rows * nff)?;
        let pairs = Pairs { ids: 0, n: n_rows, xdiv: 1, rows: n_rows, epi: Epi::Glu, gin: false, act: None };
        self.q_run(w, x, n_rows, &pairs, py)
    }

    /// `act[p][i] = silu_mul(gu[p][i], gu[p][nff + i])`, `p < n`.
    fn glu_split(&mut self, gu: View, act: View, n: usize, nff: usize) -> Result<()> {
        let pg = self.ptr_f32(gu, n * 2 * nff)?;
        let pa = self.ptr_f32(act, n * nff)?;
        self.launch_1d("glu_split", n * nff, 256, &[Arg::Ptr(pg), Arg::Ptr(pa), Arg::U32(nff as u32), Arg::U32((n * nff) as u32)])
    }
}

impl NvBackend {
    /// `Backend::linear_q_glu_down`: gate and up in one launch (one
    /// matrix's or the mixed kernel), then the down product reading the
    /// pair through `silu_mul`'s instructions (`*_mv_gin` for a few rows,
    /// `q8_act_glu` before the usual kernels otherwise); formats without a
    /// `*_mv_gin` take the unfused body. Bits of the default body.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear_q_glu_down_impl(&mut self, gate: &QMat, up: &QMat, down: &QMat, x: View, gu: View, y: View, n_rows: usize) -> Result<()> {
        if n_rows == 0 {
            return Ok(());
        }
        let nff = gate.rows;
        let u = gu.add_f32(n_rows * nff);
        let few = self.q_kind(gate.fmt, gate.rows, gate.cols, false, n_rows) == QKernels::Mv && self.q_kind(up.fmt, up.rows, up.cols, false, n_rows) == QKernels::Mv;
        if few || n_rows <= super::qmat::MV_FUSED_MAX {
            self.linear_q_many_impl(&[crate::QLinear { w: *gate, x, y: gu }, crate::QLinear { w: *up, x, y: u }], n_rows)?;
        } else {
            // many rows: x rounded once for both products
            let act = Some(self.q_act(x, n_rows, gate.cols)?);
            let (pg, pu) = (self.ptr_f32(gu, n_rows * nff)?, self.ptr_f32(u, n_rows * nff)?);
            self.q_run(gate, x, n_rows, &Pairs { ids: 0, n: n_rows, xdiv: 1, rows: n_rows, epi: Epi::None, gin: false, act }, pg)?;
            self.q_run(up, x, n_rows, &Pairs { ids: 0, n: n_rows, xdiv: 1, rows: n_rows, epi: Epi::None, gin: false, act }, pu)?;
        }
        if down.n_mat != 1 || kernel(down.fmt, QVar::MvGin).is_none() {
            crate::Backend::silu_mul(self, gu, u, gu, n_rows * nff)?;
            return self.linear_q_impl(down, gu, y, n_rows);
        }
        let py = self.ptr_f32(y, n_rows * down.rows)?;
        let pairs = Pairs { ids: 0, n: n_rows, xdiv: 1, rows: n_rows, epi: Epi::None, gin: true, act: None };
        self.q_run(down, gu, n_rows, &pairs, py)
    }
}
