//! [`NvBackend`]'s `Backend::linear_q_moe`: at a few rows the shared expert
//! rides in the routed experts' two launches (`kernels/ride_mv.ptx`): the
//! gate/up launch is the routed `*_mv_glu` grid plus rows of CTAs for the
//! shared gate and up products, the down launch the routed `*_mv` grid plus
//! rows for the shared down product reading the gate/up pair through
//! `silu_mul`. Each CTA runs the body of the kernel it replaces, so every
//! output has the bits of [`crate::linear_q_moe_unfused`]; four launches
//! become two. Other shapes, formats or row counts take the three calls.

use super::qmat::{Epi, Pairs, QKernels, MV_CHUNK, MV_FUSED_MAX};
use super::qmv::{mv_args, mv_chunk_fit, mv_shape, MvShape};
use super::qnames::{ride_code, ride_kernel};
use super::{Arg, NvBackend};
use crate::qmat::{QFmt, GROUP};
use crate::{QLinear, QMat, QMoe, Result};

/// One ride launch: the routed call (`w`, its pairs, rounded or f32 input,
/// output) and the shared products with their input.
struct Ride<'a> {
    name: &'static str,
    w: &'a QMat,
    pairs: Pairs,
    x: (u64, u64),
    py: u64,
    shared: &'a [QLinear],
    sx: (u64, u64),
}

impl NvBackend {
    pub(crate) fn linear_q_moe_impl(&mut self, m: &QMoe) -> Result<()> {
        if !self.ride_fits(m) {
            return crate::linear_q_moe_unfused(self, m);
        }
        let (n, k, cols) = (m.n_rows, m.k, m.glu.cols);
        let (np, nff, nsh) = (n * k, m.glu.rows / 2, m.sh_gate.rows);
        // few rows: the kernels round their inputs (f32 rows); else one
        // rounding of x serves the routed and the shared gate/up products
        let fused = n <= MV_FUSED_MAX;
        let pid = self.ptr(m.ids, np * 4)?;
        let x = if fused { (0, self.ptr_f32(m.x, n * cols)?) } else { self.q_act(m.x, n, cols)? };
        let pa = self.ptr_f32(m.act, np * nff)?;
        let u = m.sh_gu.add_f32(n * nsh);
        let sh = [QLinear { w: m.sh_gate, x: m.x, y: m.sh_gu }, QLinear { w: m.sh_up, x: m.x, y: u }];
        let r1_fp4 = n == 1
            && !std::env::var("DECODRS_QMV_R1").is_ok_and(|v| v == "0")
            && m.sh_gate.fmt == QFmt::Q8_0
            && m.sh_up.fmt == QFmt::Q8_0
            && m.sh_down.fmt == QFmt::Q8_0;
        let pairs = Pairs { ids: pid, n: np, xdiv: k, rows: n, epi: Epi::Glu, gin: false, act: None };
        let name = if r1_fp4 && m.glu.fmt == QFmt::Nvfp4 { "ride_fp4_glu_r1" } else { ride_kernel(m.glu.fmt, true).expect("ride_fits") };
        self.ride_launch(&Ride { name, w: &m.glu, pairs, x, py: pa, shared: &sh, sx: x })?;
        // down: the routed products of act, the shared one of the pair
        let xa = if fused { (0, pa) } else { self.q_act(m.act, np, nff)? };
        let sx = if fused { (0, self.ptr_f32(m.sh_gu, 2 * n * nsh)?) } else { self.q_act_glu_in(m.sh_gu, n, nsh, ["ride_act_q", "ride_act_d"])? };
        let py = self.ptr_f32(m.y, np * m.down.rows)?;
        let shd = [QLinear { w: m.sh_down, x: m.sh_gu, y: m.sh_y }];
        let pairs = Pairs { ids: pid, n: np, xdiv: 1, rows: n, epi: Epi::None, gin: false, act: None };
        let name = if r1_fp4 && m.down.fmt == QFmt::Nvfp4 { "ride_fp4_down_r1" } else { ride_kernel(m.down.fmt, false).expect("ride_fits") };
        self.ride_launch(&Ride { name, w: &m.down, pairs, x: xa, py, shared: &shd, sx })
    }

    /// Every call of `m` takes the few-row kernels and the formats have
    /// ride entries (else the three calls run as they are).
    fn ride_fits(&self, m: &QMoe) -> bool {
        let n = m.n_rows;
        let single = |w: &QMat| w.n_mat == 1 && w.scale.is_none() && ride_code(w.fmt).is_some() && self.q_kind(w.fmt, w.rows, w.cols, false, n) == QKernels::Mv;
        let (cols, nsh) = (m.glu.cols, m.sh_gate.rows);
        n >= 1
            && m.k >= 1
            && ride_kernel(m.glu.fmt, true).is_some()
            && ride_kernel(m.down.fmt, false).is_some()
            && self.glu_fused(&m.glu, true, n)
            && self.q_kind(m.down.fmt, m.down.rows, m.down.cols, true, n) == QKernels::Mv
            && m.down.cols == m.glu.rows / 2
            && [m.sh_gate, m.sh_up, m.sh_down].iter().all(single)
            && m.sh_gate.cols == cols
            && m.sh_up.cols == cols
            && m.sh_up.rows == nsh
            && m.sh_down.cols == nsh
            && cols % GROUP == 0
            && nsh % GROUP == 0
    }

    /// The routed grid (tiles x pairs) plus the rows of CTAs the shared
    /// products' tiles take; one CTA shape (the routed call's warps; a
    /// result does not depend on them), the larger of the two shared
    /// memory layouts.
    fn ride_launch(&mut self, r: &Ride) -> Result<()> {
        let w = r.w;
        let rs = mv_shape(w, &r.pairs);
        let (n, scols) = (r.pairs.rows, r.shared[0].w.cols);
        let sng = scols / GROUP;
        let snt = n.min(MV_CHUNK).min(mv_chunk_fit(rs.warps, sng, 0));
        let ss = MvShape { warps: rs.warps, ngl: sng, nt: snt, tbl: 0, tiles: 0 };
        let mb = w.fmt.device_mat_bytes(w.rows, w.cols);
        let pw = self.ptr(w.buf.into(), w.n_mat * mb)?;
        let psc = match w.scale {
            Some(b) => self.ptr(b.into(), w.n_mat * 4)?,
            None => 0,
        };
        let mut args = mv_args(w, pw, mb, psc, r.x.0, r.x.1, &r.pairs, r.py);
        args.extend([Arg::U32(rs.nt as u32), Arg::U32(scols as u32), Arg::U32(n as u32), Arg::U32(snt as u32)]);
        let xs = [r.shared[0].x];
        let tiles = self.many_product_args(r.shared, &xs, &[r.sx], n, &mut args)?;
        let codes = r.shared.iter().enumerate().fold(0u64, |a, (j, o)| a | (ride_code(o.w.fmt).unwrap() as u64) << (8 * j));
        args.push(Arg::Ptr(codes));
        self.mv_smem_once()?;
        let grid_y = r.pairs.n + tiles.div_ceil(rs.tiles);
        self.launch(r.name, (rs.tiles as u32, grid_y as u32), (rs.warps * 32) as u32, rs.smem().max(ss.smem()) as u32, &args)
    }
}
