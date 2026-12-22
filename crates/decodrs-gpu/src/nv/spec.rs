//! Launch logic of the draft-and-verify decode ops and the MTP draft head's
//! dense 6-bit linear (`kernels/spec.ptx`, `kernels/q6.ptx`).
use super::{cu, Arg, NvBackend};
use crate::q6;
use crate::{AttnPrep, Error, GdnSpecArgs, Q6Mat, Result, View};

impl NvBackend {
    /// [`crate::Backend::attn_prep`] in one launch where the fused kernel's
    /// shape assumptions hold (one warp per head). Cards tuned before the
    /// kernel existed (68 SMs) keep the six launches.
    pub(crate) fn attn_prep_impl(&mut self, a: &AttnPrep) -> Result<()> {
        let (n, hd, half) = (a.n_tok, a.hd, a.n_rot / 2);
        let fits = hd % 32 == 0 && hd <= 512 && half > 0 && half % 32 == 0 && a.n_rot <= hd;
        if !fits || self.info.sm_count == 68 || n == 0 || !self.opts.fused_attn_prep {
            return crate::attn_prep_unfused(self, a);
        }
        self.enter()?;
        let (nh, nkv) = (a.n_head, a.n_head_kv);
        let args = [
            Arg::Ptr(self.ptr_f32(a.qf, n * nh * 2 * hd)?),
            Arg::Ptr(self.ptr_f32(a.k, n * nkv * hd)?),
            Arg::Ptr(self.ptr_f32(a.v, n * nkv * hd)?),
            Arg::Ptr(self.ptr_f32(a.qn, n * nh * hd)?),
            Arg::Ptr(self.ptr(a.k_row, n * nkv * hd * 2)?),
            Arg::Ptr(self.ptr(a.v_row, n * nkv * hd * 2)?),
            Arg::Ptr(self.ptr_f32(a.q_norm, hd)?),
            Arg::Ptr(self.ptr_f32(a.k_norm, hd)?),
            Arg::Ptr(self.ptr_f32(a.cs, n * a.n_rot)?),
            Arg::U32(nh as u32),
            Arg::U32(nkv as u32),
            Arg::U32(hd as u32),
            Arg::U32(a.n_rot as u32),
            Arg::F32(a.eps),
        ];
        self.launch("attn_prep", ((nh + 2 * nkv) as u32, n as u32), 32, 0, &args)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn conv_silu_spec_impl(&mut self, pre: Option<View>, x: View, state: View, kernel: View, y: View, n_tok: usize, ch: usize, ks: usize, n_keep: usize) -> Result<()> {
        if !(2..=8).contains(&ks) {
            return Err(Error::Shape("conv_silu_spec: kernel size must be 2..=8".into()));
        }
        let rows = n_tok + pre.is_some() as usize;
        if n_keep > rows {
            return Err(Error::Shape("conv_silu_spec: n_keep exceeds the number of rows".into()));
        }
        if rows == 0 {
            return Ok(());
        }
        let ppre = match pre {
            Some(p) => self.ptr_f32(p, ch)?,
            None => 0,
        };
        let args = [
            Arg::Ptr(self.ptr_f32(x, n_tok * ch)?),
            Arg::Ptr(self.ptr_f32(state, ch * (ks - 1))?),
            Arg::Ptr(self.ptr_f32(kernel, ch * ks)?),
            Arg::Ptr(self.ptr_f32(y, rows * ch)?),
            Arg::U32(n_tok as u32),
            Arg::U32(ch as u32),
            Arg::U32(ks as u32),
            Arg::Ptr(ppre),
            Arg::U32(n_keep as u32),
        ];
        self.launch_1d("conv_silu_spec", ch, 128, &args)
    }

    pub(crate) fn gdn_delta_spec_impl(&mut self, a: &GdnSpecArgs) -> Result<()> {
        let g = &a.gdn;
        let (nt, hk, hv, s) = (g.n_tok, g.hk, g.hv, g.s);
        let npre = a.pre.is_some() as usize;
        if nt < npre + a.spec as usize || a.gate_stride < hv {
            return Err(Error::Shape("gdn_delta_spec: n_tok must cover the pre-roll and speculative tokens".into()));
        }
        if nt == 0 {
            return Ok(());
        }
        if !s.is_power_of_two() || !(32..=128).contains(&s) || hk == 0 || hv == 0 {
            return Err(Error::Shape("gdn_delta_spec: head dim must be 32, 64 or 128".into()));
        }
        let w = 2 * hk * s + hv * s;
        let n_gate = nt - npre;
        let gate_len = if n_gate == 0 { 0 } else { (n_gate - 1) * a.gate_stride + hv };
        let (ppa, ppb) = match a.pre {
            Some((pa, pb)) => (self.ptr_f32(pa, hv)?, self.ptr_f32(pb, hv)?),
            None => (0, 0),
        };
        let args = [
            Arg::Ptr(self.ptr_f32(g.qkv, nt * w)?),
            Arg::Ptr(self.ptr_f32(g.alpha, gate_len)?),
            Arg::Ptr(self.ptr_f32(g.beta, gate_len)?),
            Arg::Ptr(self.ptr_f32(g.dt_bias, hv)?),
            Arg::Ptr(self.ptr_f32(g.a, hv)?),
            Arg::Ptr(self.ptr_f32(g.state, hv * s * s)?),
            Arg::Ptr(self.ptr_f32(g.out, nt * hv * s)?),
            Arg::U32(nt as u32),
            Arg::U32(hk as u32),
            Arg::U32(hv as u32),
            Arg::U32(s as u32),
            Arg::F32(g.eps),
            Arg::F32(1.0 / (s as f32).sqrt()),
            Arg::Ptr(ppa),
            Arg::Ptr(ppb),
            Arg::U32(a.gate_stride as u32),
            Arg::U32(a.spec as u32),
        ];
        let smem = (s * (s + 1) * 4 + 8 * s + 48) as u32;
        if !self.gdn_spec_smem_set {
            self.set_max_smem("gdn_delta_spec", (128 * 129 * 4 + 8 * 128 + 48) as u32)?;
            self.gdn_spec_smem_set = true;
        }
        self.launch("gdn_delta_spec", (hv as u32, 1), s as u32, smem, &args)
    }

    /// Multi-spec `gdn_delta_keep`: runs all `a.n_tok` rows in a single
    /// `gdn_delta_spec` launch, checkpointing state after `n_keep` rows with
    /// zero device copies or scratch state buffers.
    pub(crate) fn gdn_delta_keep_impl(&mut self, a: &crate::GdnArgs, n_keep: usize) -> Result<()> {
        let (nt, hk, hv, s) = (a.n_tok, a.hk, a.hv, a.s);
        if n_keep > nt {
            return Err(Error::Shape("gdn_delta_keep: n_keep exceeds n_tok".into()));
        }
        if nt == 0 {
            return Ok(());
        }
        if n_keep == nt {
            return self.gdn_delta_impl(a);
        }
        if !s.is_power_of_two() || !(32..=128).contains(&s) || hk == 0 || hv == 0 {
            return Err(Error::Shape("gdn_delta_keep: head dim must be 32, 64 or 128".into()));
        }
        let w = 2 * hk * s + hv * s;
        let spec = nt - n_keep;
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
            Arg::Ptr(0),
            Arg::Ptr(0),
            Arg::U32(hv as u32),
            Arg::U32(spec as u32),
        ];
        let smem = (s * (s + 1) * 4 + 8 * s + 48) as u32;
        if !self.gdn_spec_smem_set {
            self.set_max_smem("gdn_delta_spec", (128 * 129 * 4 + 8 * 128 + 48) as u32)?;
            self.gdn_spec_smem_set = true;
        }
        self.launch("gdn_delta_spec", (hv as u32, 1), s as u32, smem, &args)
    }

    pub(crate) fn load_q6k_impl(&mut self, data: &[u8], rows: usize, cols: usize) -> Result<Q6Mat> {
        if cols % q6::QK != 0 || rows == 0 || data.len() != q6::mat_bytes(rows, cols) {
            return Err(Error::Shape(format!("q6_k {}x{}: {} bytes", rows, cols, data.len())));
        }
        let dev = q6::to_device(data, rows, cols);
        let buf = self.alloc_weights(dev.len() * 4)?;
        self.upload_impl(buf.into(), crate::host::u32_bytes(&dev))?;
        Ok(Q6Mat { buf, rows, cols })
    }

    /// k-blocks per CTA of the 6-bit mat-vec for a `rows x (256*nb)` matrix:
    /// about three 256-thread CTAs per SM.
    pub fn plan_q6(&self, rows: usize, nb: usize) -> u32 {
        if self.q6_kc != 0 {
            return self.q6_kc.min(nb as u32);
        }
        let n_rcta = rows.div_ceil(32).div_ceil(Q6_WARPS);
        let target = self.info.sm_count as usize * 3;
        ((n_rcta * nb + target / 2) / target).clamp(1, nb) as u32
    }

    /// Override the 6-bit mat-vec's k-blocks per CTA (bench only; 0 = automatic).
    pub fn set_q6_kc(&mut self, kc: u32) {
        self.q6_kc = kc;
    }

    pub(crate) fn linear_q6k_impl(&mut self, w: &Q6Mat, x: View, outs: &[(usize, View)], n_tok: usize, add: Option<View>) -> Result<()> {
        if n_tok == 0 {
            return Ok(());
        }
        let (rows, cols) = (w.rows, w.cols);
        if outs.is_empty() || outs.len() > 3 || outs.iter().map(|o| o.0).sum::<usize>() != rows || outs.iter().any(|o| o.0 == 0) || (add.is_some() && outs.len() != 1) {
            return Err(Error::Shape("linear_q6k: 1..=3 non-empty output segments must cover the rows (one with an addend)".into()));
        }
        let nb = cols / q6::QK;
        let nrc = rows.div_ceil(32);
        let pw = self.ptr(w.buf.into(), q6::device_bytes(rows, cols))?;
        let px = self.ptr_f32(x, n_tok * cols)?;
        let pa = match add {
            Some(a) => self.ptr_f32(a, n_tok * rows)?,
            None => 0,
        };
        let mut py = [0u64; 3];
        let mut seg = [0usize; 3];
        for i in 0..3 {
            let (r, v) = outs[i.min(outs.len() - 1)];
            py[i] = self.ptr_f32(v, n_tok * r)?;
            seg[i] = if i < outs.len() { r } else { 0 };
        }
        let r0 = if outs.len() == 1 { rows } else { seg[0] };
        let r1 = if outs.len() >= 2 { seg[0] + seg[1] } else { rows };
        let seg_rows = [r0, r1 - r0, rows - r1];
        let kc = self.plan_q6(rows, nb) as usize;
        let n_kc = nb.div_ceil(kc);
        let pstride = n_kc * rows * 4;
        let part = self.scratch("ptq_part", 8 * pstride)?;
        let pp = self.ptr(part.into(), 8 * pstride)?;
        let grid_y = nrc.div_ceil(Q6_WARPS) as u32;
        let mut t = 0;
        while t < n_tok {
            let (kernel, nt) = match n_tok - t {
                r if r >= 8 => ("q6_matvec8", 8usize),
                r if r >= 2 => ("q6_matvec2", 2),
                _ => ("q6_matvec1", 1),
            };
            self.launch(
                kernel,
                (n_kc as u32, grid_y),
                (Q6_WARPS * 32) as u32,
                (2 * 256 * nt * 4) as u32,
                &[
                    Arg::Ptr(pw),
                    Arg::Ptr(px + (t * cols * 4) as u64),
                    Arg::Ptr(pp),
                    Arg::U32(rows as u32),
                    Arg::U32(nb as u32),
                    Arg::U32(nrc as u32),
                    Arg::U32(kc as u32),
                    Arg::Ptr((cols * 4) as u64),
                    Arg::Ptr(pstride as u64),
                ],
            )?;
            self.launch(
                "ptq_reduce_n",
                (rows.div_ceil(256) as u32, nt as u32),
                256,
                0,
                &[
                    Arg::Ptr(pp),
                    Arg::Ptr(py[0] + (t * seg_rows[0] * 4) as u64),
                    Arg::Ptr(py[1] + (t * seg_rows[1] * 4) as u64),
                    Arg::Ptr(py[2] + (t * seg_rows[2] * 4) as u64),
                    Arg::U32(rows as u32),
                    Arg::U32(n_kc as u32),
                    Arg::U32(r0 as u32),
                    Arg::U32(r1 as u32),
                    Arg::Ptr(if pa == 0 { 0 } else { pa + (t * rows * 4) as u64 }),
                    Arg::Ptr(pstride as u64),
                ],
            )?;
            t += nt;
        }
        Ok(())
    }

    /// Queue the two argmax launches; the record `{ index u32, value f32 }`
    /// ends up at the returned view.
    fn argmax_launch(&mut self, x: View, n: usize) -> Result<View> {
        if n == 0 {
            return Err(Error::Shape("argmax of nothing".into()));
        }
        let px = self.ptr_f32(x, n)?;
        // 256 threads x 32 elements per CTA
        let n_part = n.div_ceil(256 * 32);
        let part = self.scratch("argmax", n_part * 8 + 8)?;
        let pp = self.ptr(part.into(), n_part * 8 + 8)?;
        self.launch("argmax_part", (n_part as u32, 1), 256, 0, &[Arg::Ptr(px), Arg::U32(n as u32), Arg::Ptr(pp)])?;
        let out = pp + (n_part * 8) as u64;
        self.launch("argmax_final", (1, 1), 256, 0, &[Arg::Ptr(pp), Arg::U32(n_part as u32), Arg::Ptr(out)])?;
        Ok(View { buf: part, off: n_part * 8 })
    }

    pub(crate) fn argmax_impl(&mut self, x: View, n: usize) -> Result<u32> {
        let rec = self.argmax_launch(x, n)?;
        let mut idx = [0u8; 4];
        self.download_impl(rec, &mut idx)?;
        Ok(u32::from_le_bytes(idx))
    }

    /// A superset of the `k` best of `n` f32 at `x` (see
    /// `Backend::top_candidates`): everything within `delta` of the maximum,
    /// `delta` adapted from call to call so that the list holds a few times
    /// `k` entries (and bisected within the call when it holds fewer than
    /// `k` or more than [`TOP_CAP`]). `None`: no list of `k..=TOP_CAP`
    /// entries exists or was found (the caller reads all the values instead).
    pub(crate) fn top_candidates_impl(&mut self, x: View, n: usize, k: usize) -> Result<Option<Vec<(u32, f32)>>> {
        if k == 0 || k > TOP_CAP / 2 || n == 0 {
            return Ok(None);
        }
        if k == 1 {
            let top = self.argmax_launch(x, n)?;
            let mut b = [0u8; 8];
            self.download_impl(top, &mut b)?;
            let id = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            let val = f32::from_le_bytes([b[4], b[5], b[6], b[7]]);
            return Ok(Some(vec![(id, val)]));
        }
        let px = self.ptr_f32(x, n)?;
        let top = self.argmax_launch(x, n)?;
        let ptop = self.ptr(top, 8)?;
        let out = self.scratch("top_out", 8 + TOP_CAP * 8)?;
        let pout = self.ptr(out.into(), 8 + TOP_CAP * 8)?;
        let mut bytes = vec![0u8; 8 + TOP_CAP * 8];
        // bracket the threshold distance: `lo` gave fewer than k, `hi` more
        // than TOP_CAP; bisect once both are known
        let (mut lo, mut hi) = (0.0f32, f32::INFINITY);
        let mut delta = self.top_delta;
        for _try in 0..8 {
            cu!(self, (self.cu.memset_d8_async)(pout, 0, 8, std::ptr::null_mut()));
            self.launch_1d("select_ge", n.div_ceil(32), 256, &[Arg::Ptr(px), Arg::U32(n as u32), Arg::Ptr(ptop), Arg::F32(delta), Arg::Ptr(pout), Arg::U32(TOP_CAP as u32)])?;
            // most calls find a few dozen: read the head of the list first
            let head = (8 + (8 * k).clamp(64, TOP_CAP) * 8).min(bytes.len());
            self.download_impl(out.into(), &mut bytes[..head])?;
            let count = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
            if count < k.min(n) {
                lo = delta;
                delta = if hi.is_finite() { 0.5 * (lo + hi) } else { (delta * 2.0).min(1e30) };
                continue;
            }
            if count > TOP_CAP {
                hi = delta;
                delta = 0.5 * (lo + hi);
                continue;
            }
            if 8 + count * 8 > head {
                self.download_impl(View { buf: out, off: head }, &mut bytes[head..8 + count * 8])?;
            }
            // steer towards a few times k entries for the next call
            self.top_delta = if count > 8 * k {
                delta * 0.9
            } else if count < 3 * k {
                delta * 1.1
            } else {
                delta
            };
            let v = bytes[8..8 + count * 8]
                .chunks_exact(8)
                .map(|c| (u32::from_le_bytes([c[0], c[1], c[2], c[3]]), f32::from_le_bytes([c[4], c[5], c[6], c[7]])))
                .collect();
            return Ok(Some(v));
        }
        Ok(None)
    }
}

/// Most candidates `top_candidates` returns.
const TOP_CAP: usize = 4096;

/// Warps (32-row chunks) per CTA of the 6-bit mat-vec.
const Q6_WARPS: usize = 8;
