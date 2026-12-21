//! [`NvBackend`]'s fused expert gate+up product with SITU
//! (`InklingOps::ink_experts_situ`): for the few-row kernel, `q8_mv_situ` /
//! `fp4_mv_situ` compute a gate tile and its up tile in one CTA and apply
//! `inkg_situ`'s instructions to the two sums, so the gate/up product is
//! never written. Many rows: the unfused pair through a scratch buffer.
//! Either way the bits of `linear_q_experts` then `ink_situ`.

use super::qmat::{Epi, Pairs, QKernels};
use super::qnames::{kernel, QVar};
use super::NvBackend;
use crate::{QMat, Result, View};

impl NvBackend {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ink_experts_situ_impl(&mut self, w: &QMat, x: View, ids: View, k: usize, act: View, n_rows: usize, beta: f32, lbeta: f32) -> Result<()> {
        let n = n_rows * k;
        if n == 0 {
            return Ok(());
        }
        self.enter()?;
        let nff = w.rows / 2;
        let few = self.q_kind(w.fmt, w.rows, w.cols, true, n_rows) == QKernels::Mv && w.rows % 64 == 0 && kernel(w.fmt, QVar::MvSitu).is_some();
        if !few {
            let gu = self.scratch("q_situ_gu", n * w.rows * 4)?;
            self.linear_q_experts_impl(w, x, false, ids, k, gu.into(), n_rows)?;
            return self.ink_situ_impl(gu.into(), act, n, nff, beta, lbeta);
        }
        let pid = self.ptr(ids, n * 4)?;
        let py = self.ptr_f32(act, n * nff)?;
        let pairs = Pairs { ids: pid, n, xdiv: k, rows: n_rows, epi: Epi::Situ(beta, lbeta), gin: false, act: None };
        self.q_run(w, x, n_rows, &pairs, py)
    }
}
