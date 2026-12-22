//! [`Qwen3Ops::q3_linear`](crate::q3::Qwen3Ops) on the NVIDIA backend.
//!
//! 16-bit matrices ([`Q3Mat::Half`]) run on the tensor cores
//! (`kernels/q3_gemm.ptx`): `q3_xprep` writes the (normed) input rounded to
//! the matrix's type into a scratch, then one `q3_gemm_*` launch computes the
//! product with its epilogue (GLU, residual add). Up to [`FUSE_MAX_ROWS`]
//! rows the small variants skip `q3_xprep`: they read the f32 input and norm
//! and round it while staging, in exactly `q3_xprep`'s order (one launch,
//! the same bits). Every output element is one
//! accumulator chain over K in increasing order, so the variant (tile size,
//! chosen by the row count) never changes a bit. A GLU product whose only
//! reader is the next linear (`Q3Linear::y_carried`) is stored by its own
//! epilogue rounded to that type, so the reader needs no `q3_xprep`: the
//! same rounding of the same f32 values. Q8_0 matrices stay on the
//! composition of the existing ops ([`q3_linear_composed`]).

use super::{Arg, NvBackend};
use crate::q3::ops::q3_linear_composed;
use crate::q3::{HMat, Q3Linear, Q3Mat};
use crate::{DType, Error, Result};

/// One tile geometry of `q3_gemm` (`kernels/q3_gemm.ptx`): rows and
/// columns per CTA (columns of a GLU product), warp groups over K segments
/// (`wk > 1`: K must be `1024 wk`, plain products only), threads, pipeline
/// stages, and the kernels by `[glu][bf16]`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GemmTile {
    pub v: &'static str,
    pub mt: usize,
    pub nt: usize,
    pub nt_glu: usize,
    pub wk: usize,
    pub threads: u32,
    pub stages: usize,
    /// Has the fused input path (the input normed / rounded while staging).
    pub fuse: bool,
    pub names: [[&'static str; 2]; 2],
}

impl GemmTile {
    fn nt(&self, glu: bool) -> usize {
        if glu {
            self.nt_glu
        } else {
            self.nt
        }
    }
    /// Can serve a product of `k` columns (GLU or not).
    fn serves(&self, k: usize, glu: bool) -> bool {
        self.wk == 1 || (!glu && k == 1024 * self.wk)
    }
    /// Dynamic shared memory: the stages, each `wk` segments' A and W tiles.
    fn smem(&self, glu: bool) -> usize {
        self.stages * self.wk * (self.mt + self.nt(glu) * (1 + glu as usize)) * 128
    }
}

/// Rows up to which a variant with the fused input path uses it (one launch
/// instead of `q3_xprep` + GEMM: each CTA reads its rows of the input, twice
/// with a norm, so the saving holds for few rows). `DECODRS_Q3_FUSE=0|1`:
/// never / whenever the variant can (tests). Measured off (2026-12-04,
/// GPU 1 idle, `bench -- q3 --rs 1,4,8,16,32`): the fused path was slower
/// than prep + GEMM at every shape and row count, by 3-26% at 1 row and up
/// to 128% at 32 (each CTA re-reads and re-norms its rows), so it is off by
/// default; the bits are the same either way.
pub const FUSE_MAX_ROWS: usize = 0;

/// Use the fused input path for `m` rows of `k` columns on tile `t`?
#[allow(clippy::absurd_extreme_comparisons)]
fn fused(t: &GemmTile, m: usize, k: usize) -> bool {
    static MODE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let can = t.fuse && k <= 3072;
    let ov = *MODE.get_or_init(|| match std::env::var("DECODRS_Q3_FUSE").as_deref() {
        Ok("0") => Some(false),
        Ok("1") => Some(true),
        _ => None,
    });
    match ov {
        Some(false) => false,
        Some(true) => can,
        None => can && FUSE_MAX_ROWS > 0 && m <= FUSE_MAX_ROWS,
    }
}

/// The variants, as `kernels/q3_gemm.ptx` instantiates them.
pub(crate) const TILES: [GemmTile; 10] = [
    GemmTile { v: "t", mt: 16, nt: 8, nt_glu: 8, wk: 1, threads: 32, stages: 8, fuse: true, names: [["q3_gemm_t_h", "q3_gemm_t_bf"], ["q3_gemm_t_h_glu", "q3_gemm_t_bf_glu"]] },
    GemmTile { v: "s", mt: 16, nt: 32, nt_glu: 32, wk: 1, threads: 128, stages: 6, fuse: true, names: [["q3_gemm_s_h", "q3_gemm_s_bf"], ["q3_gemm_s_h_glu", "q3_gemm_s_bf_glu"]] },
    GemmTile { v: "n", mt: 32, nt: 32, nt_glu: 32, wk: 1, threads: 128, stages: 4, fuse: true, names: [["q3_gemm_n_h", "q3_gemm_n_bf"], ["q3_gemm_n_h_glu", "q3_gemm_n_bf_glu"]] },
    GemmTile { v: "w", mt: 64, nt: 32, nt_glu: 32, wk: 1, threads: 128, stages: 4, fuse: false, names: [["q3_gemm_w_h", "q3_gemm_w_bf"], ["q3_gemm_w_h_glu", "q3_gemm_w_bf_glu"]] },
    GemmTile { v: "m", mt: 64, nt: 64, nt_glu: 64, wk: 1, threads: 128, stages: 2, fuse: false, names: [["q3_gemm_m_h", "q3_gemm_m_bf"], ["q3_gemm_m_h_glu", "q3_gemm_m_bf_glu"]] },
    GemmTile { v: "l", mt: 128, nt: 128, nt_glu: 64, wk: 1, threads: 256, stages: 3, fuse: false, names: [["q3_gemm_l_h", "q3_gemm_l_bf"], ["q3_gemm_l_h_glu", "q3_gemm_l_bf_glu"]] },
    GemmTile { v: "t2", mt: 16, nt: 8, nt_glu: 8, wk: 2, threads: 64, stages: 6, fuse: true, names: [["q3_gemm_t2_h", "q3_gemm_t2_bf"], ["", ""]] },
    GemmTile { v: "t3", mt: 16, nt: 8, nt_glu: 8, wk: 3, threads: 96, stages: 5, fuse: true, names: [["q3_gemm_t3_h", "q3_gemm_t3_bf"], ["", ""]] },
    GemmTile { v: "n2", mt: 32, nt: 32, nt_glu: 32, wk: 2, threads: 256, stages: 3, fuse: true, names: [["q3_gemm_n2_h", "q3_gemm_n2_bf"], ["", ""]] },
    GemmTile { v: "n3", mt: 32, nt: 32, nt_glu: 32, wk: 3, threads: 384, stages: 3, fuse: true, names: [["q3_gemm_n3_h", "q3_gemm_n3_bf"], ["", ""]] },
];

fn tile(v: &str) -> usize {
    TILES.iter().position(|t| t.v == v).expect("variant")
}

/// The variant for `m` rows of `k` columns and `n` output columns.
/// `DECODRS_Q3_GEMM=<name>` forces one where it can serve (tests, tuning).
/// Otherwise a table from the sweep of every variant on the model's shapes
/// (RTX 3090, `bench -- q3`, ledger `/data/cache/bonsai/kloop-q06/`):
///
/// * the output head (`n` >= 16384): `s` to 16 rows, `m` to 64, `l` beyond;
/// * plain products of 2048 / 3072 columns into few outputs (`attn_out`,
///   `down`): one warp group per K segment, `t2`/`t3` to 16 rows, `n2`/`n3`
///   to 128; beyond, `m` with its K segments split over CTAs ([`split`]);
/// * the rest (`qkv`, `gate_up`): `n` to 32 rows, then `m` (`n` for GLU to
///   64 rows, `w` for GLU to 128 rows).
pub(crate) fn choose(m: usize, n: usize, k: usize, glu: bool, _sms: usize) -> usize {
    static FORCED: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    if let Some(v) = FORCED.get_or_init(|| std::env::var("DECODRS_Q3_GEMM").ok()).as_deref() {
        if let Some(i) = TILES.iter().position(|t| t.v == v && t.serves(k, glu)) {
            return i;
        }
    }
    let wk = if !glu && (k == 2048 || k == 3072) { k / 1024 } else { 1 };
    let v = if n >= 16384 {
        match m {
            0..=16 => "s",
            17..=64 => "m",
            _ => "l",
        }
    } else if wk > 1 {
        match (m, wk) {
            (0..=16, 2) => "t2",
            (0..=16, _) => "t3",
            (17..=128, 2) => "n2",
            (17..=128, _) => "n3",
            // 129..=256 rows into <= 1024 outputs: w (64x32, 128 CTAs) fills all 82 SMs
            // whereas m (64x64) only launches 64 CTAs (-7.3% attn_out, -4.8% down at m=256).
            (129..=256, _) if n <= 1024 => "w",
            _ => "m",
        }
    } else {
        match (m, glu) {
            (0..=32, _) => "n",
            (33..=64, true) => "n",
            (65..=128, true) => "w",
            _ => "m",
        }
    };
    tile(v)
}

/// K segments (1024 columns each) split over CTAs, or 1: each CTA of a
/// tile computes one segment's total and the last to finish adds them in
/// segment order, the same arithmetic as one CTA doing all of K. For plain
/// products of 2048 / 3072 columns into at most 1024 outputs (`attn_out`,
/// `down`: too few tiles to fill the card) on a one-group variant, beyond
/// 128 rows, when asked: `DECODRS_Q3_SPLIT=1` (whenever it can; tests and
/// timing). Off by default: measured 2026-12-04 (GPU 1 exclusive,
/// `bench -- q3`), the split m tile was 0-15% slower than the unsplit one
/// for attn_out and down at 128-1024 rows (and the l / n tiles slower still).
pub(crate) fn split(t: &GemmTile, m: usize, n: usize, k: usize, glu: bool) -> usize {
    static FORCE_SPLIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let s = k / 1024;
    let can = t.wk == 1 && !glu && k % 1024 == 0 && (2..=3).contains(&s);
    let on = can && *FORCE_SPLIT.get_or_init(|| std::env::var("DECODRS_Q3_SPLIT").as_deref() == Ok("1"));
    let _ = (m, n);
    if on {
        s
    } else {
        1
    }
}

/// Split counters kept zeroed between calls (one per output tile).
const SPLIT_COUNTERS: usize = 1 << 16;

impl NvBackend {
    pub(crate) fn q3_linear_nv(&mut self, a: &Q3Linear) -> Result<()> {
        match a.w {
            Q3Mat::Half(h) => self.q3_linear_half(a, h),
            _ if self.q3_carry.take().is_some() => Err(Error::Shape("q3_linear: a carried product meets a matrix that is not 16-bit".into())),
            _ => q3_linear_composed(self, a),
        }
    }

    fn q3_linear_half(&mut self, a: &Q3Linear, h: &HMat) -> Result<()> {
        let (m, k) = (a.n_rows, h.cols);
        let n = if h.glu { h.rows / 2 } else { h.rows };
        if m == 0 {
            return Ok(());
        }
        if k % 64 != 0 || k % 4 != 0 {
            return Err(Error::Shape(format!("q3_linear: K = {k} is not a multiple of 64")));
        }
        let bf = match h.dtype {
            DType::BF16 => true,
            DType::F16 => false,
            DType::F32 => return Err(Error::Shape("q3_linear: a 16-bit matrix".into())),
        };
        let px = self.ptr_f32(a.x, m * k)?;
        let pn = match a.norm {
            Some(v) => self.ptr_f32(v, k)?,
            None => 0,
        };
        let py = self.ptr_f32(a.y, m * n)?;
        let pw = self.ptr(h.buf.into(), h.rows * k * 2)?;
        if (px | pn | py) % 16 != 0 || pw % 16 != 0 {
            return Err(Error::Shape("q3_linear: x, norm, y and the matrix are 16-byte aligned".into()));
        }
        let eps = a.eps;
        let t = TILES[choose(m, n, k, h.glu, self.info.sm_count as usize)];
        // the input the previous product handed on rounded: no prep launch
        let carried = self.q3_take_carry(a, px, m, k, bf)?;
        let fuse = carried.is_none() && fused(&t, m, k);
        // this product handed on rounded (GLU products: their epilogue has the store)
        let carry_out = a.y_carried && h.glu && !a.add && super::q3_carry::enabled();
        let py = if carry_out {
            let yh = self.scratch("q3_yh", m * n * 2)?;
            self.ptr(yh.into(), m * n * 2)?
        } else {
            py
        };
        let pxh = if let Some(half) = carried {
            half
        } else if fuse {
            px
        } else {
            let xh = self.scratch("q3_xh", m * k * 2)?;
            let pxh = self.ptr(xh.into(), m * k * 2)?;
            self.launch("q3_xprep", (m as u32, 1), 256, 32, &[Arg::Ptr(px), Arg::Ptr(pn), Arg::Ptr(pxh), Arg::U32(k as u32), Arg::F32(eps), Arg::U32(bf as u32)])?;
            pxh
        };
        let name = t.names[h.glu as usize][bf as usize];
        let nt = t.nt(h.glu);
        let smem = t.smem(h.glu);
        self.q3_gemm_smem(name, smem as u32)?;
        let sk = if fuse { 1 } else { split(&t, m, n, k, h.glu) };
        let tiles = n.div_ceil(nt) * m.div_ceil(t.mt);
        let (pp, pc) = if sk > 1 {
            if tiles > SPLIT_COUNTERS {
                return Err(Error::Shape(format!("q3_linear: {tiles} tiles exceed the split counters")));
            }
            let bytes = tiles * sk * t.mt * nt * 4;
            let part = self.scratch("q3_split_part", bytes)?;
            let pp = self.ptr(part.into(), bytes)?;
            let fresh = self.scratch.get("q3_split_cnt").is_none();
            let cnt = self.scratch("q3_split_cnt", SPLIT_COUNTERS * 4)?;
            if fresh {
                crate::Backend::zero(self, cnt.into(), SPLIT_COUNTERS * 4)?;
            }
            (pp, self.ptr(cnt.into(), SPLIT_COUNTERS * 4)?)
        } else {
            (0, 0)
        };
        self.launch(
            name,
            ((n.div_ceil(nt) * sk) as u32, m.div_ceil(t.mt) as u32),
            t.threads,
            smem as u32,
            &[
                Arg::Ptr(pxh),
                Arg::Ptr(pw),
                Arg::Ptr(py),
                Arg::U32(m as u32),
                Arg::U32(n as u32),
                Arg::U32(k as u32),
                Arg::U32(if carry_out { 2 } else { a.add as u32 }),
                Arg::Ptr(px),
                Arg::Ptr(pn),
                Arg::F32(eps),
                Arg::U32(fuse as u32),
                Arg::U32(sk as u32),
                Arg::Ptr(pp),
                Arg::Ptr(pc),
            ],
        )?;
        if carry_out {
            let y = self.ptr_f32(a.y, m * n)?;
            self.q3_carry = Some(super::q3_carry::Q3Carry { y, rows: m, cols: n, bf, half: py, launches: self.launches });
        }
        Ok(())
    }

    /// Opt `name` in to `bytes` of dynamic shared memory once per context.
    fn q3_gemm_smem(&mut self, name: &'static str, bytes: u32) -> Result<()> {
        self.ensure_max_smem(name, bytes)
    }
}
