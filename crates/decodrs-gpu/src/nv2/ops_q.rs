//! [`Nv2Backend`] for the int8-activation weight matrices (every `QFmt`): a matrix (and its scales)
//! lives on the device it was placed on, its products run there, the
//! activations and the expert ids are made current there first. The
//! arithmetic is the single-card backend's.

use super::Nv2Backend;
use crate::qmat::QFmt;
use crate::{Backend, QLinear, QMat, Result, View};

impl Nv2Backend {
    pub(crate) fn load_qmat_impl(&mut self, fmt: QFmt, data: &[u8], rows: usize, cols: usize, n_mat: usize, scale: Option<&[f32]>) -> Result<QMat> {
        let d = self.place;
        let m = self.nv[d].load_qmat(fmt, data, rows, cols, n_mat, scale)?;
        let buf = self.register_weights(d, m.buf)?;
        let scale = match m.scale {
            Some(s) => Some(self.register_weights(d, s)?),
            None => None,
        };
        Ok(QMat { buf, scale, ..m })
    }

    /// Device and single-device handle of a Q8_0 / NVFP4 matrix.
    pub(crate) fn qmat_on(&self, w: &QMat) -> Result<(usize, QMat)> {
        let (d, buf) = self.home(w.buf)?;
        let scale = match w.scale {
            Some(s) => Some(self.home(s)?.1),
            None => None,
        };
        Ok((d, QMat { buf, scale, ..*w }))
    }

    pub(crate) fn linear_q_impl(&mut self, w: &QMat, x: View, y: View, n_rows: usize) -> Result<()> {
        let (d, wi) = self.qmat_on(w)?;
        let x = self.rd(d, x, n_rows * w.cols * 4)?;
        let y = self.wr(d, y, n_rows * w.rows * 4)?;
        self.cur = d;
        self.nv[d].linear_q(&wi, x, y, n_rows)
    }

    pub(crate) fn linear_q_many_impl(&mut self, ops: &[QLinear], n_rows: usize) -> Result<()> {
        // the products of one device in one call, in the order given
        let mut on: [Vec<QLinear>; 2] = [Vec::new(), Vec::new()];
        for o in ops {
            let (d, wi) = self.qmat_on(&o.w)?;
            let x = self.rd(d, o.x, n_rows * o.w.cols * 4)?;
            let y = self.wr(d, o.y, n_rows * o.w.rows * 4)?;
            on[d].push(QLinear { w: wi, x, y });
        }
        let both = !on[0].is_empty() && !on[1].is_empty();
        for d in 0..2 {
            if !on[d].is_empty() {
                self.cur = d;
                self.nv[d].linear_q_many(&on[d], n_rows)?;
            }
        }
        // When work was queued on both devices (e.g. a row-split LM head),
        // flush any deferred pass-replay queues now so both GPUs execute
        // concurrently instead of the second waiting until the first syncs.
        if both {
            self.nv[0].flush_deferred()?;
            self.nv[1].flush_deferred()?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear_q_experts_impl(&mut self, w: &QMat, x: View, x_per_slot: bool, ids: View, k: usize, y: View, n_rows: usize) -> Result<()> {
        let (d, wi) = self.qmat_on(w)?;
        let n_x = if x_per_slot { n_rows * k } else { n_rows };
        let x = self.rd(d, x, n_x * w.cols * 4)?;
        let ids = self.rd(d, ids, n_rows * k * 4)?;
        let y = self.wr(d, y, n_rows * k * w.rows * 4)?;
        self.cur = d;
        self.nv[d].linear_q_experts(&wi, x, x_per_slot, ids, k, y, n_rows)
    }

    pub(crate) fn linear_q_experts_glu_impl(&mut self, w: &QMat, x: View, ids: View, k: usize, act: View, n_rows: usize) -> Result<()> {
        let (d, wi) = self.qmat_on(w)?;
        let x = self.rd(d, x, n_rows * w.cols * 4)?;
        let ids = self.rd(d, ids, n_rows * k * 4)?;
        let act = self.wr(d, act, n_rows * k * (w.rows / 2) * 4)?;
        self.cur = d;
        self.nv[d].linear_q_experts_glu(&wi, x, ids, k, act, n_rows)
    }

    pub(crate) fn linear_q_glu_impl(&mut self, w: &QMat, x: View, act: View, n_rows: usize) -> Result<()> {
        let (d, wi) = self.qmat_on(w)?;
        let x = self.rd(d, x, n_rows * w.cols * 4)?;
        let act = self.wr(d, act, n_rows * (w.rows / 2) * 4)?;
        self.cur = d;
        self.nv[d].linear_q_glu(&wi, x, act, n_rows)
    }

    /// All three matrices of a shared expert live on one card (one part).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear_q_glu_down_impl(&mut self, gate: &QMat, up: &QMat, down: &QMat, x: View, gu: View, y: View, n_rows: usize) -> Result<()> {
        let (d, gi) = self.qmat_on(gate)?;
        let (du, ui) = self.qmat_on(up)?;
        let (dd, di) = self.qmat_on(down)?;
        if du != d || dd != d {
            return Err(crate::Error::Shape("linear_q_glu_down: gate, up and down on different cards".into()));
        }
        let x = self.rd(d, x, n_rows * gate.cols * 4)?;
        let gu = self.wr(d, gu, 2 * n_rows * gate.rows * 4)?;
        let y = self.wr(d, y, n_rows * down.rows * 4)?;
        self.cur = d;
        self.nv[d].linear_q_glu_down(&gi, &ui, &di, x, gu, y, n_rows)
    }

    /// A MoE layer's five matrices live on one card (one part).
    pub(crate) fn linear_q_moe_impl(&mut self, m: &crate::QMoe) -> Result<()> {
        let (d, glu) = self.qmat_on(&m.glu)?;
        let mut on = [glu; 5];
        for (i, w) in [m.down, m.sh_gate, m.sh_up, m.sh_down].iter().enumerate() {
            let (dw, wi) = self.qmat_on(w)?;
            if dw != d {
                return Err(crate::Error::Shape("linear_q_moe: the routed and shared experts on different cards".into()));
            }
            on[i + 1] = wi;
        }
        let (n, np, nsh) = (m.n_rows, m.n_rows * m.k, m.sh_gate.rows);
        let x = self.rd(d, m.x, n * m.glu.cols * 4)?;
        let ids = self.rd(d, m.ids, np * 4)?;
        let act = self.wr(d, m.act, np * (m.glu.rows / 2) * 4)?;
        let y = self.wr(d, m.y, np * m.down.rows * 4)?;
        let sh_gu = self.wr(d, m.sh_gu, 2 * n * nsh * 4)?;
        let sh_y = self.wr(d, m.sh_y, n * m.sh_down.rows * 4)?;
        self.cur = d;
        let [glu, down, sh_gate, sh_up, sh_down] = on;
        self.nv[d].linear_q_moe(&crate::QMoe { glu, down, sh_gate, sh_up, sh_down, x, ids, act, y, sh_gu, sh_y, ..*m })
    }

    pub(crate) fn embed_q_impl(&mut self, w: &QMat, ids: &[u32], y: View) -> Result<()> {
        let (d, wi) = self.qmat_on(w)?;
        let y = self.wr(d, y, ids.len() * w.cols * 4)?;
        self.cur = d;
        self.nv[d].embed_q(&wi, ids, y)
    }
}
