//! [`NvBackend`]'s launch of the few-row kernels (`kernels/q_mv.ptx`,
//! `q2_mv.ptx`, `kq_mv.ptx`, `kg_mv.ptx`): CTA shape, chunk of pairs and
//! shared memory per call. The kernels compute [`crate::qmat::arith`].

use super::qmat::{Epi, Pairs, MV_CHUNK, MV_GROUPS_PER_WARP};
use super::qnames::{kernel, mv_entries, mv_r1_kernel, mv_sk_kernel, table_bytes, QVar};
use super::{Arg, NvBackend};
use crate::qmat::{self, QFmt};
use crate::{Error, QMat, Result};

/// Maximum tiles supported by the self-resetting split-K counter buffer.
pub(crate) const QMV_SPLIT_COUNTERS: usize = 1024;

fn qmv_sk_override() -> Option<usize> {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DECODRS_QMV_SK").ok().and_then(|v| v.parse::<usize>().ok()))
}

pub(crate) fn qmv_r1_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("DECODRS_QMV_R1").is_ok_and(|v| v == "0"))
}

/// Choose the K-split factor `ks` for a skinny dense single-chunk call.
pub(crate) fn mv_split_k(tiles: usize, ng: usize, nr: usize, sm_count: usize) -> usize {
    if tiles == 0 || tiles > QMV_SPLIT_COUNTERS || nr == 0 || nr > MV_CHUNK || ng < 8 {
        return 1;
    }
    if let Some(forced) = qmv_sk_override() {
        if forced <= 1 {
            return 1;
        }
        let want = forced.min(ng / 2).min(16);
        if want <= 1 {
            return 1;
        }
        let gpk = ng.div_ceil(want);
        return ng.div_ceil(gpk);
    }
    // Only split genuinely SM-starved dense shapes (<= 24 tiles, ng >= 16).
    if tiles > 24 || ng < 16 {
        return 1;
    }
    let target_ctas = sm_count.max(64);
    let max_ks = (ng / 4).min(8);
    let want = target_ctas.div_ceil(tiles).min(max_ks);
    if want <= 1 {
        return 1;
    }
    let gpk = ng.div_ceil(want);
    ng.div_ceil(gpk)
}

/// Pairs per pass of an expert call (more pairs on one expert: more passes).
const MV_CHUNK_EXPERT: usize = 4;

/// Dynamic shared memory a few-row CTA may use.
pub(crate) const MV_SMEM_MAX: usize = 96 * 1024;

/// The largest chunk of pairs whose staging and group sums fit
/// [`MV_SMEM_MAX`] for a CTA of `warps` warps over `ngl` groups with a grid
/// table of `table` bytes (the chunk size does not change any result: pairs
/// are independent).
pub(crate) fn mv_chunk_fit(warps: usize, ngl: usize, table: usize) -> usize {
    ((MV_SMEM_MAX - table - 256 * warps) / (144 * warps + 128 * ngl)).max(1)
}

/// The shape of a few-row call: warps per CTA, groups per CTA (gate/up:
/// both tiles'), pairs per pass, grid table bytes, tiles (grid x).
pub(crate) struct MvShape {
    pub warps: usize,
    pub ngl: usize,
    pub nt: usize,
    pub tbl: usize,
    pub tiles: usize,
}

impl MvShape {
    /// Dynamic shared memory of a CTA (q_mv.ptx's layout).
    pub(crate) fn smem(&self) -> usize {
        self.warps * (256 + self.nt * 144) + self.ngl * self.nt * 128 + self.tbl
    }
}

/// The CTA shape and chunk of pairs of `w`'s few-row call for `pairs`.
pub(crate) fn mv_shape(w: &QMat, pairs: &Pairs) -> MvShape {
    let ng = w.cols / qmat::GROUP;
    // SITU / GLU: a CTA computes the gate tile and the up tile (2 ng groups)
    let gated = pairs.epi != Epi::None;
    let ngl = if gated { 2 * ng } else { ng };
    // (SITU: three groups per warp, so that two 12-warp CTAs fit an SM)
    let per_warp = if gated { gated_groups_per_warp(w.fmt) } else { MV_GROUPS_PER_WARP };
    let warps = ngl.div_ceil(per_warp).clamp(1, 16);
    // an expert rarely gets more than a few of the rows: a small chunk
    // keeps the shared memory (and so the CTAs per SM) of expert calls
    let nt = if pairs.ids == 0 { pairs.n.min(MV_CHUNK) } else { pairs.rows.clamp(1, MV_CHUNK_EXPERT) };
    let tbl = table_bytes(w.fmt);
    let nt = nt.min(mv_chunk_fit(warps, ngl, tbl));
    let tiles = if gated { w.rows / 2 / qmat::TILE } else { w.rows.div_ceil(qmat::TILE) };
    MvShape { warps, ngl, nt, tbl, tiles }
}

/// The few-row kernel's parameters before `p_nt` (q_mv.inc's MV_PARAMS).
#[allow(clippy::too_many_arguments)]
pub(crate) fn mv_args(w: &QMat, pw: u64, mb: usize, psc: u64, xq: u64, xd: u64, pairs: &Pairs, py: u64) -> Vec<Arg> {
    vec![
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
        Arg::U32(pairs.n as u32),
    ]
}

impl NvBackend {
    /// The few-row kernel (`kernels/q_mv.ptx`): a CTA per (tile, matrix),
    /// the groups split over its warps, up to [`MV_CHUNK`] pairs per pass
    /// over the weights.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn q_mv(&mut self, w: &QMat, pw: u64, mb: usize, psc: u64, xq: u64, xd: u64, pairs: &Pairs, py: u64) -> Result<()> {
        let sh = mv_shape(w, pairs);
        let var = match pairs.epi {
            Epi::None if pairs.gin => QVar::MvGin,
            Epi::None => QVar::Mv,
            Epi::Situ(..) => QVar::MvSitu,
            Epi::Glu => QVar::MvGlu,
        };
        if pairs.ids == 0 && var == QVar::Mv {
            if let Some(sk_name) = mv_sk_kernel(w.fmt) {
                let ng = w.cols / qmat::GROUP;
                let ks = mv_split_k(sh.tiles, ng, pairs.n, self.info.sm_count as usize);
                if ks > 1 {
                    let gpk = ng.div_ceil(ks);
                    let warps = gpk.clamp(1, 16);
                    let nt = pairs.n;
                    let smem = warps * (256 + nt * 144) + 16;
                    let (pp, pc) = self.mv_split_scratch(sh.tiles, nt, ng)?;
                    self.mv_smem_once()?;
                    let mut args = mv_args(w, pw, mb, psc, xq, xd, pairs, py);
                    args.extend([Arg::U32(nt as u32), Arg::U32(ks as u32), Arg::Ptr(pp), Arg::Ptr(pc)]);
                    return self.launch(sk_name, (sh.tiles as u32, ks as u32), (warps * 32) as u32, smem as u32, &args);
                }
            }
        }
        let r1_on = pairs.rows == 1
            && qmv_r1_enabled()
            && (w.fmt.image() == QFmt::Nvfp4 || pairs.ids != 0 || sh.tiles >= 160);
        let name = if r1_on {
            mv_r1_kernel(w.fmt, var).or_else(|| kernel(w.fmt, var))
        } else {
            kernel(w.fmt, var)
        }
        .ok_or_else(|| Error::Unavailable(format!("{:?}: no few-row kernel {:?}", w.fmt, var)))?;
        self.mv_smem_once()?;
        let grid_y = if pairs.ids == 0 { 1 } else { pairs.n };
        let mut args = mv_args(w, pw, mb, psc, xq, xd, pairs, py);
        args.push(Arg::U32(sh.nt as u32));
        if let Epi::Situ(beta, lbeta) = pairs.epi {
            // the parameters inkg_situ gets
            args.extend([Arg::F32(beta), Arg::F32(1.0 / beta), Arg::F32(lbeta), Arg::F32(if lbeta > 0.0 { 1.0 / lbeta } else { 0.0 })]);
        }
        self.launch(name, (sh.tiles as u32, grid_y as u32), (sh.warps * 32) as u32, sh.smem() as u32, &args)
    }

    /// Scratch buffers `(part, cnt)` for single-launch split-K few-row calls.
    pub(crate) fn mv_split_scratch(&mut self, tiles: usize, nt: usize, ng: usize) -> Result<(u64, u64)> {
        let bytes = tiles * nt * ng * 32 * 4;
        let part = self.scratch("qmv_split_part", bytes)?;
        let pp = self.ptr(part.into(), bytes)?;
        let fresh = self.scratch.get("qmv_split_cnt").is_none();
        let cnt = self.scratch("qmv_split_cnt", QMV_SPLIT_COUNTERS * 4)?;
        if fresh {
            crate::Backend::zero(self, cnt.into(), QMV_SPLIT_COUNTERS * 4)?;
        }
        Ok((pp, self.ptr(cnt.into(), QMV_SPLIT_COUNTERS * 4)?))
    }

    /// The few-row entries' dynamic shared memory limit, raised once.
    pub(crate) fn mv_smem_once(&mut self) -> Result<()> {
        if !self.q_mv_smem_set {
            for n in mv_entries() {
                self.set_max_smem(n, MV_SMEM_MAX as u32)?;
            }
            self.q_mv_smem_set = true;
        }
        Ok(())
    }
}

/// Groups per warp of the gate/up (SITU, GLU) few-row kernels: fewer warps
/// per CTA let more CTAs share an SM, so that a one-row expert call (10
/// experts x 20 tiles) runs in one wave.
fn gated_groups_per_warp(fmt: QFmt) -> usize {
    match fmt {
        QFmt::Q2_0 | QFmt::Iq3Xxs | QFmt::Iq2S | QFmt::Iq3S => 5,
        _ => 3,
    }
}
