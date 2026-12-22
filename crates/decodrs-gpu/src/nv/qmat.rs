//! [`NvBackend`] for `Q8_0` / `NVFP4` matrices and expert stacks
//! (`kernels/qmat.ptx` and the tuned kernels): loading into the device
//! layout of [`crate::qmat`], the int8 activation rounding, and the choice
//! of kernel for a call. Every kernel computes the arithmetic of
//! [`crate::qmat::arith`] bit for bit.

use super::qmma::sort_max;
use super::qnames::{kernel, QVar};
use super::{Arg, NvBackend};
use crate::cpu::check_qmat_load;
use crate::qmat::{self, QFmt};
use crate::{Error, QMat, Result, View};

/// Which kernels serve the Q8_0 / NVFP4 products (tests and benches pin
/// one; the results are the same bits whichever runs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QKernels {
    /// by the call's row count: few rows `q_mv`, many rows `q_mma`
    #[default]
    Auto,
    /// one thread per output (`q8_plain`, `fp4_plain`)
    Plain,
    /// the few-row kernel at every row count
    Mv,
    /// the tensor-core kernel at every row count
    Mma,
}

/// Groups (128 columns) per warp of the few-row kernel.
pub(crate) const MV_GROUPS_PER_WARP: usize = 2;
/// Calls of up to this many rows round their activations inside the
/// few-row kernel instead of launching `q8_act`.
pub(crate) const MV_FUSED_MAX: usize = 2;
/// Pairs per pass over a dense matrix's weights in the few-row kernel (at
/// most 18: the staging covers 6 passes of 3 pairs).
pub(crate) const MV_CHUNK: usize = 16;
/// From this many rows a dense call takes the tensor-core kernel.
const MMA_MIN_ROWS: usize = 24;
/// Matrix rows from which a dense call of 8+ rows takes the tensor cores.
const MMA_MANY_MATRIX_ROWS: usize = 32768;
/// From this many rows an expert call takes the (grouped) tensor-core
/// kernel: below it an expert gets too few rows for a tile to pay.
const MMA_MIN_ROWS_EXPERTS: usize = 32;

/// A call's (activation row, matrix) pairs, as the kernels read them.
pub(crate) struct Pairs {
    /// device u32 matrix index per pair, 0 = every pair uses matrix 0
    pub ids: u64,
    pub n: usize,
    /// activation row of pair p = p / xdiv
    pub xdiv: usize,
    /// rows of the call (tokens)
    pub rows: usize,
    /// epilogue of a gate/up product (few-row kernel only)
    pub epi: Epi,
    /// the input is a `[gate rows ; up rows]` pair, `x = silu_mul(g, u)`
    /// (`linear_q_glu_down`; u at `+ n_x * cols`)
    pub gin: bool,
    /// the activations already rounded (`q8_act` codes and scales): one
    /// rounding shared by several products of the same input
    pub act: Option<(u64, u64)>,
}

/// The epilogue of a stacked `[gate ; up]` product: the output is
/// `act[p][rows / 2]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Epi {
    /// the products themselves
    None,
    /// Inkling's SITU (beta, lbeta)
    Situ(f32, f32),
    /// ggml's SiLU GLU (`silu_mul`)
    Glu,
}

impl NvBackend {
    pub fn set_q_kernels(&mut self, k: QKernels) {
        self.q_kernels = k;
    }

    pub(crate) fn load_qmat_impl(&mut self, fmt: QFmt, data: &[u8], rows: usize, cols: usize, n_mat: usize, scale: Option<&[f32]>) -> Result<QMat> {
        check_qmat_load(fmt, data, rows, cols, n_mat, scale)?;
        if kernel(fmt, QVar::Mv).is_none() {
            return Err(Error::Unavailable(format!("{fmt:?} matrices have no device kernels yet")));
        }
        let dev = qmat::to_device(fmt, data, rows, cols, n_mat);
        let buf = self.alloc_weights(dev.len())?;
        let what = format!("{} ({:?} {} x {} x {}, device image)", self.upload_label, fmt, rows, cols, n_mat);
        self.upload_weights(buf.into(), &dev, &what)?;
        let scale = match scale {
            Some(s) => {
                let b = self.alloc_weights(s.len() * 4)?;
                self.upload_weights(b.into(), crate::host::f32_bytes(s), &format!("{} (scales)", self.upload_label))?;
                Some(b)
            }
            None => None,
        };
        Ok(QMat { fmt, buf, rows, cols, n_mat, scale })
    }

    /// A weight upload, verified when [`crate::Backend::set_verify_uploads`] is on.
    fn upload_weights(&mut self, dst: View, data: &[u8], what: &str) -> Result<()> {
        if self.verify_uploads {
            crate::verify::upload_verified(self, dst, data, what)
        } else {
            self.upload_impl(dst, data)
        }
    }

    /// The kernel family for a call of `rows` rows on a matrix of `m_rows`
    /// x `m_cols` in format `fmt`.
    pub(crate) fn q_kind(&self, fmt: QFmt, m_rows: usize, m_cols: usize, experts: bool, rows: usize) -> QKernels {
        let min_rows = match (experts, fmt) {
            (true, _) => MMA_MIN_ROWS_EXPERTS,
            (false, QFmt::Q8_0 | QFmt::Nvfp4) => MMA_MIN_ROWS,
            // the qwen4exp formats: the few-row kernel's per-pair cost grows
            // with the decode, so a matrix with enough 64-row blocks to fill
            // the card takes the tensor cores from fewer rows (bench -- qw)
            (false, _) if m_rows >= 8192 => 8,
            // a large square-ish matrix (Qwen3.5-27B's 5120-row products with
            // 5120+ columns): the few-row kernel's time doubles from 4 to 8
            // rows, the tensor cores' barely moves (bench -- qw --only 27b/)
            (false, _) if m_rows >= 4096 && m_cols >= 4096 => 8,
            (false, _) if m_rows >= 6144 => 12,
            (false, _) => MMA_MIN_ROWS,
        };
        match self.q_kernels {
            QKernels::Auto if rows >= min_rows => QKernels::Mma,
            // a matrix with enough 64-row blocks to fill the card several
            // times over (the output head) pays from 8 rows
            QKernels::Auto if !experts && rows >= 8 && m_rows >= MMA_MANY_MATRIX_ROWS => QKernels::Mma,
            QKernels::Auto => QKernels::Mv,
            k => k,
        }
    }

    /// Round `n` rows of `cols` f32 at `x` to int8 (scratch): (codes, scales).
    pub(crate) fn q_act(&mut self, x: View, n: usize, cols: usize) -> Result<(u64, u64)> {
        self.q_act_at(x, n, cols, 0, n)
    }

    /// [`Self::q_act`] into rows `r0..r0 + n` of a scratch of `total` rows.
    pub(crate) fn q_act_at(&mut self, x: View, n: usize, cols: usize, r0: usize, total: usize) -> Result<(u64, u64)> {
        let px = self.ptr_f32(x, n * cols)?;
        let bq = self.scratch("q_act_q", total * cols)?;
        let bd = self.scratch("q_act_d", total * cols / 8)?;
        let (pq, pd) = (self.ptr(bq.into(), total * cols)? + (r0 * cols) as u64, self.ptr(bd.into(), total * cols / 8)? + (r0 * cols / 8) as u64);
        let nblk = n * cols / 32;
        self.launch_1d("q8_act", nblk * 32, 256, &[Arg::Ptr(px), Arg::Ptr(pq), Arg::Ptr(pd), Arg::U32(nblk as u32)])?;
        Ok((pq, pd))
    }

    /// [`Self::q_act`] of `x = silu_mul(g, u)`, `g` the `n` rows at `x`, `u`
    /// the `n` rows after them (`q8_act_glu`).
    pub(crate) fn q_act_glu(&mut self, x: View, n: usize, cols: usize) -> Result<(u64, u64)> {
        self.q_act_glu_in(x, n, cols, ["q_act_q", "q_act_d"])
    }

    /// [`Self::q_act_glu`] into the scratch buffers named `bufs` (codes,
    /// scales).
    pub(crate) fn q_act_glu_in(&mut self, x: View, n: usize, cols: usize, bufs: [&'static str; 2]) -> Result<(u64, u64)> {
        let px = self.ptr_f32(x, 2 * n * cols)?;
        let bq = self.scratch(bufs[0], n * cols)?;
        let bd = self.scratch(bufs[1], n * cols / 8)?;
        let (pq, pd) = (self.ptr(bq.into(), n * cols)?, self.ptr(bd.into(), n * cols / 8)?);
        let nblk = n * cols / 32;
        self.launch_1d("q8_act_glu", nblk * 32, 256, &[Arg::Ptr(px), Arg::Ptr(pq), Arg::Ptr(pd), Arg::U32(nblk as u32), Arg::U32((n * cols) as u32)])?;
        Ok((pq, pd))
    }

    /// `y[p] = scale[m_p] * W[m_p] x[p / xdiv]` for the pairs; `x` holds
    /// `n_x` rows.
    pub(crate) fn q_run(&mut self, w: &QMat, x: View, n_x: usize, pairs: &Pairs, py: u64) -> Result<()> {
        let kind = match self.q_kind(w.fmt, w.rows, w.cols, pairs.ids != 0, pairs.rows) {
            _ if pairs.epi != Epi::None => QKernels::Mv,
            QKernels::Plain if kernel(w.fmt, QVar::Plain).is_none() => QKernels::Mv,
            // more rows than the few-row kernel stages at once (wide inputs:
            // ffn_down's 17408 columns fit 4) would read the weights twice;
            // the tensor cores read them once (bench -- qw --only 27b/: 5 rows
            // of a Q5_K ffn_down 158 us few-row, 91 us tensor cores)
            QKernels::Mv if self.q_kernels == QKernels::Auto && pairs.ids == 0 && !pairs.gin && pairs.act.is_none() && pairs.n > super::qmv::mv_shape(w, pairs).nt => QKernels::Mma,
            k => k,
        };
        // few rows: the kernel rounds the activations itself (no launch)
        let fused = kind == QKernels::Mv && pairs.rows <= MV_FUSED_MAX;
        let fused = fused && pairs.act.is_none();
        let (xq, xd) = match (fused, pairs.gin) {
            _ if pairs.act.is_some() => pairs.act.unwrap(),
            (true, gin) => (0, self.ptr_f32(x, if gin { 2 } else { 1 } * n_x * w.cols)?),
            (false, false) => self.q_act(x, n_x, w.cols)?,
            (false, true) => self.q_act_glu(x, n_x, w.cols)?,
        };
        let mb = w.fmt.device_mat_bytes(w.rows, w.cols);
        let pw = self.ptr(w.buf.into(), w.n_mat * mb)?;
        let psc = match w.scale {
            Some(b) => self.ptr(b.into(), w.n_mat * 4)?,
            None => 0,
        };
        match kind {
            QKernels::Mv => return self.q_mv(w, pw, mb, psc, xq, xd, pairs, py),
            QKernels::Mma => {
                // an expert call sorts at most sort_max pairs at a time: slices of rows
                let k = pairs.n / pairs.rows;
                let per = if pairs.ids == 0 { pairs.rows } else { (sort_max(w.fmt, w.n_mat) / k).max(1) };
                let mut r0 = 0;
                while r0 < pairs.rows {
                    let r = per.min(pairs.rows - r0);
                    let x_row0 = r0 * k / pairs.xdiv;
                    let sl = Pairs { ids: if pairs.ids == 0 { 0 } else { pairs.ids + (r0 * k * 4) as u64 }, n: r * k, xdiv: pairs.xdiv, rows: r, epi: Epi::None, gin: false, act: None };
                    let (q0, d0) = ((x_row0 * w.cols) as u64, (x_row0 * w.cols / 8) as u64);
                    self.q_mma(w, pw, mb, psc, xq + q0, xd + d0, &sl, py + (r0 * k * w.rows * 4) as u64)?;
                    r0 += r;
                }
                return Ok(());
            }
            _ => {}
        }
        let name = kernel(w.fmt, QVar::Plain).expect("plain kernel");
        self.launch(
            name,
            (w.rows.div_ceil(128) as u32, pairs.n as u32),
            128,
            0,
            &[
                Arg::Ptr(pw),
                Arg::Ptr(mb as u64),
                Arg::Ptr(pairs.ids),
                Arg::U32(w.n_mat as u32),
                Arg::Ptr(xq),
                Arg::Ptr(xd),
                Arg::U32(pairs.xdiv as u32),
                Arg::Ptr(psc),
                Arg::Ptr(py),
                Arg::U32(w.rows as u32),
                Arg::U32(w.cols as u32),
            ],
        )
    }

    pub(crate) fn linear_q_impl(&mut self, w: &QMat, x: View, y: View, n_rows: usize) -> Result<()> {
        if w.n_mat != 1 {
            return Err(Error::Shape("linear_q: an expert stack needs linear_q_experts".into()));
        }
        if n_rows == 0 {
            return Ok(());
        }
        let py = self.ptr_f32(y, n_rows * w.rows)?;
        self.q_run(w, x, n_rows, &Pairs { ids: 0, n: n_rows, xdiv: 1, rows: n_rows, epi: Epi::None, gin: false, act: None }, py)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn linear_q_experts_impl(&mut self, w: &QMat, x: View, x_per_slot: bool, ids: View, k: usize, y: View, n_rows: usize) -> Result<()> {
        if n_rows == 0 || k == 0 {
            return Ok(());
        }
        let n = n_rows * k;
        let pid = self.ptr(ids, n * 4)?;
        let py = self.ptr_f32(y, n * w.rows)?;
        let n_x = if x_per_slot { n } else { n_rows };
        let pairs = Pairs { ids: pid, n, xdiv: if x_per_slot { 1 } else { k }, rows: n_rows, epi: Epi::None, gin: false, act: None };
        self.q_run(w, x, n_x, &pairs, py)
    }

    pub(crate) fn embed_q_impl(&mut self, w: &QMat, ids: &[u32], y: View) -> Result<()> {
        if w.n_mat != 1 || w.fmt.image() != QFmt::Q8_0 {
            return Err(Error::Shape("embed_q: a single Q8_0 table".into()));
        }
        if let Some(id) = ids.iter().find(|&&i| i as usize >= w.rows) {
            return Err(Error::Shape(format!("embed_q: id {} of {} rows", id, w.rows)));
        }
        if ids.is_empty() {
            return Ok(());
        }
        let py = self.ptr_f32(y, ids.len() * w.cols)?;
        let b = self.scratch("q_embed_ids", ids.len() * 4)?;
        let bytes: Vec<u8> = ids.iter().flat_map(|i| i.to_le_bytes()).collect();
        self.upload_impl(b.into(), &bytes)?;
        let pid = self.ptr(b.into(), ids.len() * 4)?;
        let pw = self.ptr(w.buf.into(), w.fmt.device_mat_bytes(w.rows, w.cols))?;
        let psc = match w.scale {
            Some(s) => self.ptr(s.into(), 4)?,
            None => 0,
        };
        self.launch(
            "q8_embed",
            (w.cols.div_ceil(256) as u32, ids.len() as u32),
            256,
            0,
            &[Arg::Ptr(pw), Arg::Ptr(pid), Arg::Ptr(psc), Arg::Ptr(py), Arg::U32(w.cols as u32)],
        )
    }
}
