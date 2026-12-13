//! `impl Gemma4Ops for NvBackend`: launch logic for custom native-32x64 Q4_0
//! kernels (`q40_gemma.ptx`), fused Gemma 4 MoE glue (`gemma4_moe.ptx`,
//! `gemma_fused.ptx`), and 512-dim / sliding-window attention
//! (`attn_g512.ptx`, `attn_mma512.ptx`).

use super::{Arg, NvBackend};
use crate::gemma4::{pack_q40_32x64, Gemma4AttnPrep, Gemma4Combine, Gemma4Ops, Q40Mat, Q40_GROUP, Q40_TILE};
use crate::host::{f32_bytes, u32_bytes};
use crate::{AttnArgs, Backend, Error, Result, View};

const ATTN_G512_SMEM: u32 = 67648;
const ATTN_G512_MIN_KEYS: usize = 16;
const Q40_SK_COUNTERS: usize = 1024;

impl NvBackend {
    fn q40_act_scratch(&mut self, x: View, n_rows: usize, cols: usize) -> Result<(u64, u64, u64)> {
        let px = self.ptr_f32(x, n_rows * cols)?;
        let nblk = n_rows * cols / 32;
        let bq = self.scratch("q40_act_q", n_rows * cols)?;
        let bd = self.scratch("q40_act_d", nblk * 4)?;
        let bs = self.scratch("q40_act_s8", nblk * 4)?;
        let pq = self.ptr(bq.into(), n_rows * cols)?;
        let pd = self.ptr(bd.into(), nblk * 4)?;
        let ps = self.ptr(bs.into(), nblk * 4)?;
        self.launch_1d(
            "q40_act_q8",
            n_rows * cols,
            256,
            &[Arg::Ptr(px), Arg::Ptr(pq), Arg::Ptr(pd), Arg::Ptr(ps), Arg::U32(nblk as u32)],
        )?;
        Ok((pq, pd, ps))
    }

    fn q40_sk_scratch(&mut self, tiles: usize, ks: usize) -> Result<(u64, u64)> {
        let pbytes = tiles * ks * 32 * 4;
        let part = self.scratch("q40_sk_part", pbytes)?;
        let pp = self.ptr(part.into(), pbytes)?;
        let fresh = self.scratch.get("q40_sk_cnt").is_none();
        let cnt = self.scratch("q40_sk_cnt", Q40_SK_COUNTERS * 4)?;
        if fresh {
            Backend::zero(self, cnt.into(), Q40_SK_COUNTERS * 4)?;
        }
        Ok((pp, self.ptr(cnt.into(), Q40_SK_COUNTERS * 4)?))
    }

    fn attention_mma512(&mut self, a: &AttnArgs, window: usize) -> Result<bool> {
        const SMEM: u32 = 32768 + 3 * 16896 + 16 + 8192;
        const NCOP: usize = 4;
        let (nt, nh, nkv, hd) = (a.n_tok, a.n_head, a.n_head_kv, a.hd);
        if hd != 512 || nt < self.opts.attn_mma_min_tokens || self.attn_ungrouped || SMEM > self.info.max_smem_optin {
            return Ok(false);
        }
        let pq = self.ptr_f32(a.q, nt * nh * hd)?;
        let pk = self.ptr(a.k_cache, a.n_kv * nkv * hd * 2)?;
        let pv = self.ptr(a.v_cache, a.n_kv * nkv * hd * 2)?;
        let po = self.ptr_f32(a.out, nt * nh * hd)?;
        if pk % 16 != 0 || pv % 16 != 0 {
            return Ok(false);
        }
        if !self.funcs.contains_key("attn_mma512") {
            self.set_max_smem("attn_mma512", SMEM)?;
        }
        let rows = nt * (nh / nkv);
        let pairs = match self.attn_tune_warps {
            0 => 1 + usize::from(rows.div_ceil(16) * nkv > self.info.sm_count as usize),
            w => (w / 2).clamp(1, 2),
        };
        let tiles = rows.div_ceil(16 * pairs);
        self.launch(
            "attn_mma512",
            (tiles as u32, nkv as u32),
            32 * (2 * pairs + NCOP) as u32,
            SMEM,
            &[
                Arg::Ptr(pq),
                Arg::Ptr(pk),
                Arg::Ptr(pv),
                Arg::Ptr(po),
                Arg::U32(nt as u32),
                Arg::U32(a.n_kv as u32),
                Arg::U32(nh as u32),
                Arg::U32(nkv as u32),
                Arg::F32(a.scale),
                Arg::U32(if window == 0 { u32::MAX } else { window.min(u32::MAX as usize) as u32 }),
            ],
        )?;
        Ok(true)
    }
}

impl Gemma4Ops for NvBackend {
    fn load_q40(&mut self, raw: &[u8], rows: usize, cols: usize, n_mat: usize, scale: Option<&[f32]>) -> Result<Q40Mat> {
        let packed = pack_q40_32x64(raw, rows, cols, n_mat);
        self.load_q40_packed(&packed, rows, cols, n_mat, scale)
    }

    fn load_q40_packed(&mut self, packed: &[u8], rows: usize, cols: usize, n_mat: usize, scale: Option<&[f32]>) -> Result<Q40Mat> {
        let want = n_mat * Q40Mat::mat_bytes(rows, cols);
        if packed.len() != want {
            return Err(Error::Shape(format!("load_q40_packed: got {} bytes, want {want}", packed.len())));
        }
        let buf = self.alloc(packed.len())?;
        self.upload(buf.into(), packed)?;
        let scale = match scale {
            Some(s) => {
                if s.len() != n_mat {
                    return Err(Error::Shape("load_q40_packed: scale len != n_mat".into()));
                }
                let sb = self.alloc(s.len() * 4)?;
                self.upload(sb.into(), f32_bytes(s))?;
                Some(sb)
            }
            None => None,
        };
        Ok(Q40Mat { buf, off: 0, rows, cols, n_mat, scale })
    }

    fn upload_q40_slot(&mut self, w: &Q40Mat, slot: usize, packed: &[u8], scale: Option<f32>) -> Result<()> {
        let dm = Q40Mat::mat_bytes(w.rows, w.cols);
        if slot >= w.n_mat || packed.len() != dm {
            return Err(Error::Shape("upload_q40_slot: bad slot or byte len".into()));
        }
        self.upload_staged(w.buf.at(slot * dm), packed)?;
        if let (Some(sb), Some(sc)) = (w.scale, scale) {
            self.upload_staged(sb.at(slot * 4), &sc.to_le_bytes())?;
        }
        Ok(())
    }

    fn upload_async(&mut self, dst: View, data: &[u8]) -> Result<()> {
        self.upload_staged(dst, data)
    }

    fn pin_host_buf(&mut self, ptr: *mut u8, len: usize) -> bool {
        if len == 0 || self.enter().is_err() {
            return false;
        }
        unsafe { (self.cu.mem_host_register)(ptr as *mut std::ffi::c_void, len, 0) == super::ffi::CUDA_SUCCESS }
    }

    fn unpin_host_buf(&mut self, ptr: *mut u8) {
        if !ptr.is_null() && self.enter().is_ok() {
            unsafe {
                let _ = (self.cu.mem_host_unregister)(ptr as *mut std::ffi::c_void);
            }
        }
    }

    fn upload_q40_slot_pinned(&mut self, w: &Q40Mat, slot: usize, packed: &[u8], scale: Option<f32>, pinned: bool) -> Result<()> {
        let dm = Q40Mat::mat_bytes(w.rows, w.cols);
        if slot >= w.n_mat || packed.len() != dm {
            return Err(Error::Shape("upload_q40_slot_pinned: bad slot or byte len".into()));
        }
        if pinned {
            self.enter()?;
            let p = self.ptr(w.buf.at(slot * dm), dm)?;
            super::cu!(self, (self.cu.memcpy_htod_async)(p, packed.as_ptr() as *const std::ffi::c_void, dm, std::ptr::null_mut()));
        } else {
            self.upload_staged(w.buf.at(slot * dm), packed)?;
        }
        if let (Some(sb), Some(sc)) = (w.scale, scale) {
            self.upload_staged(sb.at(slot * 4), &sc.to_le_bytes())?;
        }
        Ok(())
    }

    fn upload_q40_slot_side(&mut self, w: &Q40Mat, slot: usize, packed: &[u8], scale: Option<f32>, pinned: bool) -> Result<()> {
        let dm = Q40Mat::mat_bytes(w.rows, w.cols);
        if slot >= w.n_mat || packed.len() != dm {
            return Err(Error::Shape("upload_q40_slot_side: bad slot or byte len".into()));
        }
        self.enter()?;
        if self.stage.side.is_null() {
            let mut st = std::ptr::null_mut();
            super::cu!(self, (self.cu.stream_create)(&mut st, 1));
            self.stage.side = st;
        }
        let side = self.stage.side;
        if pinned {
            let p = self.ptr(w.buf.at(w.off + slot * dm), dm)?;
            super::cu!(self, (self.cu.memcpy_htod_async)(p, packed.as_ptr() as *const std::ffi::c_void, dm, side));
        } else {
            self.upload_staged_on_stream(w.buf.at(w.off + slot * dm), packed, side)?;
        }
        if let (Some(sb), Some(sc)) = (w.scale, scale) {
            self.upload_staged_on_stream(sb.at(slot * 4), &sc.to_le_bytes(), side)?;
        }
        Ok(())
    }

    fn wait_side_uploads(&mut self) -> Result<()> {
        if self.stage.side.is_null() {
            return Ok(());
        }
        self.enter()?;
        if self.stage.side_ev.is_null() {
            let mut ev = std::ptr::null_mut();
            // 2 = CU_EVENT_DISABLE_TIMING
            super::cu!(self, (self.cu.event_create)(&mut ev, 2));
            self.stage.side_ev = ev;
        }
        let ev = self.stage.side_ev;
        let side = self.stage.side;
        super::cu!(self, (self.cu.event_record)(ev, side));
        super::cu!(self, (self.cu.stream_wait_event)(std::ptr::null_mut(), ev, 0));
        Ok(())
    }

    fn linear_q40_grouped(
        &mut self,
        w: &Q40Mat,
        x: View,
        n_x_rows: usize,
        groups: &[u32],
        pair_xrow: &[u32],
        pair_yrow: &[u32],
        y: View,
        n_y_rows: usize,
    ) -> Result<()> {
        let n_groups = groups.len() / 3;
        if n_groups == 0 || n_x_rows == 0 || n_y_rows == 0 {
            return Ok(());
        }
        let dm = Q40Mat::mat_bytes(w.rows, w.cols);
        let pw = self.ptr(w.buf.at(w.off), w.n_mat * dm)?;
        let py = self.ptr_f32(y, n_y_rows * w.rows)?;
        let psc = match w.scale {
            Some(sb) => self.ptr_f32(sb.into(), w.n_mat)?,
            None => 0,
        };
        let (pq, pd, ps) = self.q40_act_scratch(x, n_x_rows, w.cols)?;
        let bg = self.scratch("q40_eb_grp", groups.len() * 4)?;
        let bxr = self.scratch("q40_eb_xr", pair_xrow.len() * 4)?;
        let byr = self.scratch("q40_eb_yr", pair_yrow.len() * 4)?;
        self.upload_staged(bg.into(), u32_bytes(groups))?;
        self.upload_staged(bxr.into(), u32_bytes(pair_xrow))?;
        self.upload_staged(byr.into(), u32_bytes(pair_yrow))?;
        let pg = self.ptr(bg.into(), groups.len() * 4)?;
        let pxr = self.ptr(bxr.into(), pair_xrow.len() * 4)?;
        let pyr = self.ptr(byr.into(), pair_yrow.len() * 4)?;

        let tiles = w.rows.div_ceil(Q40_TILE);
        let ng = w.cols / Q40_GROUP;
        let warps = ng.min(4).max(1);
        self.launch(
            "q40_mv_exp_batch",
            (tiles as u32, n_groups as u32),
            (warps * 32) as u32,
            0,
            &[
                Arg::Ptr(pw),
                Arg::Ptr(dm as u64),
                Arg::U32(w.n_mat as u32),
                Arg::Ptr(pg),
                Arg::Ptr(pxr),
                Arg::Ptr(pyr),
                Arg::Ptr(pq),
                Arg::Ptr(pd),
                Arg::Ptr(ps),
                Arg::Ptr(psc),
                Arg::Ptr(py),
                Arg::U32(w.rows as u32),
                Arg::U32(w.cols as u32),
            ],
        )
    }

    fn linear_q40_geglu_grouped(
        &mut self,
        w: &Q40Mat,
        x: View,
        n_x_rows: usize,
        groups: &[u32],
        pair_xrow: &[u32],
        pair_yrow: &[u32],
        y: View,
        n_y_rows: usize,
    ) -> Result<()> {
        let n_groups = groups.len() / 3;
        if n_groups == 0 || n_x_rows == 0 || n_y_rows == 0 {
            return Ok(());
        }
        let nff = w.rows / 2;
        let dm = Q40Mat::mat_bytes(w.rows, w.cols);
        let pw = self.ptr(w.buf.at(w.off), w.n_mat * dm)?;
        let py = self.ptr_f32(y, n_y_rows * nff)?;
        let (pq, pd, ps) = self.q40_act_scratch(x, n_x_rows, w.cols)?;
        let bg = self.scratch("q40_eb_grp", groups.len() * 4)?;
        let bxr = self.scratch("q40_eb_xr", pair_xrow.len() * 4)?;
        let byr = self.scratch("q40_eb_yr", pair_yrow.len() * 4)?;
        self.upload_staged(bg.into(), u32_bytes(groups))?;
        self.upload_staged(bxr.into(), u32_bytes(pair_xrow))?;
        self.upload_staged(byr.into(), u32_bytes(pair_yrow))?;
        let pg = self.ptr(bg.into(), groups.len() * 4)?;
        let pxr = self.ptr(bxr.into(), pair_xrow.len() * 4)?;
        let pyr = self.ptr(byr.into(), pair_yrow.len() * 4)?;

        let tiles = nff / Q40_TILE;
        let ng = w.cols / Q40_GROUP;
        let warps = ng.min(4).max(1);
        self.launch(
            "q40_mv_geglu_exp_batch",
            (tiles as u32, n_groups as u32),
            (warps * 32) as u32,
            0,
            &[
                Arg::Ptr(pw),
                Arg::Ptr(dm as u64),
                Arg::U32(w.n_mat as u32),
                Arg::Ptr(pg),
                Arg::Ptr(pxr),
                Arg::Ptr(pyr),
                Arg::Ptr(pq),
                Arg::Ptr(pd),
                Arg::Ptr(ps),
                Arg::Ptr(py),
                Arg::U32(nff as u32),
                Arg::U32(w.cols as u32),
            ],
        )
    }

    fn linear_q40(&mut self, w: &Q40Mat, x: View, ids: Option<View>, y: View, n_tok: usize, np: usize, xdiv: usize) -> Result<()> {
        if np == 0 || n_tok == 0 {
            return Ok(());
        }
        if w.cols % Q40_GROUP != 0 {
            return Err(Error::Shape(format!("linear_q40: cols {} not a multiple of 64", w.cols)));
        }
        let dm = Q40Mat::mat_bytes(w.rows, w.cols);
        let pw = self.ptr(w.buf.at(w.off), w.n_mat * dm)?;
        let py = self.ptr_f32(y, np * w.rows)?;
        let tiles = w.rows.div_ceil(Q40_TILE);
        let ng = w.cols / Q40_GROUP;

        // Multi-token dense path: q40_mv_batch reads each 32x64 weight cell ONCE per 12 tokens!
        if ids.is_none() && n_tok > 1 && w.scale.is_none() {
            let (pq, pd, ps) = self.q40_act_scratch(x, n_tok, w.cols)?;
            let grid_y = n_tok.div_ceil(12);
            let warps = if tiles * grid_y < 256 { ng.min(8).max(1) } else { ng.min(4).max(1) };
            return self.launch(
                "q40_mv_batch",
                (tiles as u32, grid_y as u32),
                (warps * 32) as u32,
                0,
                &[
                    Arg::Ptr(pw),
                    Arg::Ptr(pq),
                    Arg::Ptr(pd),
                    Arg::Ptr(ps),
                    Arg::Ptr(py),
                    Arg::U32(w.rows as u32),
                    Arg::U32(w.cols as u32),
                    Arg::U32(n_tok as u32),
                ],
            );
        }

        let px = self.ptr_f32(x, n_tok * w.cols)?;

        // Single-token skinny dense Split-K path: fills all SMs when tiles <= 64 and ng >= 16.
        let sk_enabled = !std::env::var("DECODRS_Q40_SK").is_ok_and(|v| v == "0");
        if ids.is_none() && n_tok == 1 && w.scale.is_none() && sk_enabled && tiles <= 64 && ng >= 16 {
            let sm = self.info.sm_count as usize;
            let ks = (sm.div_ceil(tiles)).clamp(1, (ng / 4).min(8));
            if ks > 1 {
                let gpk = ng.div_ceil(ks);
                let ks = ng.div_ceil(gpk);
                let warps = gpk.clamp(1, 8);
                let (pp, pc) = self.q40_sk_scratch(tiles, ks)?;
                return self.launch(
                    "q40_mv_sk",
                    (tiles as u32, ks as u32),
                    (warps * 32) as u32,
                    0,
                    &[
                        Arg::Ptr(pw),
                        Arg::Ptr(px),
                        Arg::Ptr(py),
                        Arg::U32(w.rows as u32),
                        Arg::U32(w.cols as u32),
                        Arg::U32(ks as u32),
                        Arg::Ptr(pp),
                        Arg::Ptr(pc),
                    ],
                );
            }
        }

        let pids = match ids {
            Some(iv) => self.ptr(iv, np * 4)?,
            None => 0,
        };
        let psc = match w.scale {
            Some(sb) => self.ptr_f32(sb.into(), w.n_mat)?,
            None => 0,
        };
        let warps = if tiles * np >= 136 { ng.div_ceil(4).clamp(2, 8) } else { ng.div_ceil(2).clamp(2, 8) };
        self.launch(
            "q40_mv_r1",
            (tiles as u32, np as u32),
            (warps * 32) as u32,
            0,
            &[
                Arg::Ptr(pw),
                Arg::Ptr(dm as u64),
                Arg::Ptr(pids),
                Arg::U32(w.n_mat as u32),
                Arg::Ptr(px),
                Arg::Ptr(psc),
                Arg::Ptr(py),
                Arg::U32(w.rows as u32),
                Arg::U32(w.cols as u32),
                Arg::U32(np as u32),
                Arg::U32(xdiv as u32),
            ],
        )
    }

    fn linear_q40_geglu(&mut self, w: &Q40Mat, x: View, ids: Option<View>, y: View, n_tok: usize, np: usize, xdiv: usize) -> Result<()> {
        if np == 0 || n_tok == 0 {
            return Ok(());
        }
        if w.rows % 64 != 0 || w.cols % Q40_GROUP != 0 {
            return Err(Error::Shape(format!("linear_q40_geglu: bad shape {}x{}", w.rows, w.cols)));
        }
        let nff = w.rows / 2;
        // Multi-token dense: use q40_mv_batch + g4_geglu_rows so weights are read once per 8 tokens!
        if ids.is_none() && n_tok > 1 {
            let tmp = self.scratch("q40_geglu_tmp", n_tok * w.rows * 4)?;
            self.linear_q40(w, x, None, tmp.into(), n_tok, n_tok, 1)?;
            let pgu = self.ptr_f32(tmp.into(), n_tok * w.rows)?;
            let py = self.ptr_f32(y, n_tok * nff)?;
            return self.launch_1d(
                "g4_geglu_rows",
                n_tok * nff,
                256,
                &[Arg::Ptr(pgu), Arg::Ptr(py), Arg::U32(n_tok as u32), Arg::U32(nff as u32)],
            );
        }

        let dm = Q40Mat::mat_bytes(w.rows, w.cols);
        let pw = self.ptr(w.buf.at(w.off), w.n_mat * dm)?;
        let px = self.ptr_f32(x, n_tok * w.cols)?;
        let py = self.ptr_f32(y, np * nff)?;
        let pids = match ids {
            Some(iv) => self.ptr(iv, np * 4)?,
            None => 0,
        };
        let tiles = nff / Q40_TILE;
        let ng = w.cols / Q40_GROUP;
        let warps = if tiles * np >= 136 { ng.div_ceil(4).clamp(2, 8) } else { ng.div_ceil(2).clamp(2, 8) };
        self.launch(
            "q40_mv_geglu_r1",
            (tiles as u32, np as u32),
            (warps * 32) as u32,
            0,
            &[
                Arg::Ptr(pw),
                Arg::Ptr(dm as u64),
                Arg::Ptr(pids),
                Arg::U32(w.n_mat as u32),
                Arg::Ptr(px),
                Arg::Ptr(py),
                Arg::U32(nff as u32),
                Arg::U32(w.cols as u32),
                Arg::U32(np as u32),
                Arg::U32(xdiv as u32),
            ],
        )
    }

    fn embed_q40(&mut self, w: &Q40Mat, tok_ids: View, y: View, n_tok: usize, scale: f32) -> Result<()> {
        if n_tok == 0 {
            return Ok(());
        }
        let dm = Q40Mat::mat_bytes(w.rows, w.cols);
        let pw = self.ptr(w.buf.into(), dm)?;
        let pids = self.ptr(tok_ids, n_tok * 4)?;
        let py = self.ptr_f32(y, n_tok * w.cols)?;
        let ng = w.cols / Q40_GROUP;
        self.launch(
            "q40_embed_rows",
            (ng as u32, n_tok as u32),
            64,
            0,
            &[Arg::Ptr(pw), Arg::Ptr(pids), Arg::Ptr(py), Arg::U32(n_tok as u32), Arg::U32(w.cols as u32), Arg::F32(scale)],
        )
    }

    fn g4_attn_prep(&mut self, a: &Gemma4AttnPrep) -> Result<()> {
        let (n, nh, nkv, hd) = (a.n_tok, a.n_head, a.n_head_kv, a.hd);
        if n == 0 {
            return Ok(());
        }
        let pq = self.ptr_f32(a.q, n * nh * hd)?;
        let pk = self.ptr_f32(a.k, n * nkv * hd)?;
        let pv = if a.v_from_k { pk } else { self.ptr_f32(a.v, n * nkv * hd)? };
        let (pqw, pkw) = (self.ptr_f32(a.q_norm, hd)?, self.ptr_f32(a.k_norm, hd)?);
        let pcs = self.ptr_f32(a.cs, n * a.n_rot)?;
        let pkd = self.ptr(a.k_dst, n * nkv * hd * 2)?;
        let pvd = self.ptr(a.v_dst, n * nkv * hd * 2)?;
        self.launch(
            "g4_attn_prep",
            ((nh + 2 * nkv) as u32, n as u32),
            32,
            0,
            &[
                Arg::Ptr(pq),
                Arg::Ptr(pk),
                Arg::Ptr(pv),
                Arg::Ptr(pqw),
                Arg::Ptr(pkw),
                Arg::Ptr(pcs),
                Arg::Ptr(pkd),
                Arg::Ptr(pvd),
                Arg::U32(nh as u32),
                Arg::U32(nkv as u32),
                Arg::U32(hd as u32),
                Arg::U32(a.n_rot as u32),
                Arg::F32(a.eps),
            ],
        )
    }

    fn g4_attention(&mut self, a: &AttnArgs, window: usize) -> Result<()> {
        let (nt, nh, nkv, hd) = (a.n_tok, a.n_head, a.n_head_kv, a.hd);
        if nt == 0 {
            return Ok(());
        }
        let windowed = window != 0 && a.n_kv > window;
        // hd <= 256 without active window (or decode n_tok == 1 with shifted cache slice!)
        if hd <= 256 {
            if !windowed {
                return self.attention_impl(a);
            }
            if nt == 1 {
                let start = a.n_kv - window;
                let stride = nkv * hd * 2;
                let sub = AttnArgs {
                    k_cache: View { buf: a.k_cache.buf, off: a.k_cache.off + start * stride },
                    v_cache: View { buf: a.v_cache.buf, off: a.v_cache.off + start * stride },
                    n_kv: window,
                    ..*a
                };
                return self.attention_impl(&sub);
            }
        }
        // hd == 512 tensor-core flash attention for prefill batches
        if hd == 512 && self.attention_mma512(a, window)? {
            return Ok(());
        }
        // General exact path for hd <= 512 (both full 512-dim decode AND windowed multi-token 256-dim)
        let pq = self.ptr_f32(a.q, nt * nh * hd)?;
        let pk = self.ptr(a.k_cache, a.n_kv * nkv * hd * 2)?;
        let pv = self.ptr(a.v_cache, a.n_kv * nkv * hd * 2)?;
        let po = self.ptr_f32(a.out, nt * nh * hd)?;
        let n_keys = if windowed { window } else { a.n_kv };
        if !self.funcs.contains_key("attention_g512") {
            self.set_max_smem("attention_g512", ATTN_G512_SMEM)?;
        }
        let want = (self.info.sm_count as usize).div_ceil(nkv * nt);
        let nsplit = want.clamp(1, (n_keys / ATTN_G512_MIN_KEYS).max(1));
        let klen = n_keys.div_ceil(nsplit).div_ceil(16) * 16;
        let rec = hd + 2;
        let part = self.scratch("attn_part", nt * nh * nsplit * rec * 4)?;
        let pp = self.ptr(part.into(), nt * nh * nsplit * rec * 4)?;
        self.launch(
            "attention_g512",
            ((nkv * nsplit) as u32, nt as u32),
            512,
            ATTN_G512_SMEM,
            &[
                Arg::Ptr(pq),
                Arg::Ptr(pk),
                Arg::Ptr(pv),
                Arg::Ptr(pp),
                Arg::U32(nt as u32),
                Arg::U32(a.n_kv as u32),
                Arg::U32(nh as u32),
                Arg::U32(nkv as u32),
                Arg::U32(hd as u32),
                Arg::F32(a.scale),
                Arg::U32(nsplit as u32),
                Arg::U32(klen as u32),
                Arg::U32(if windowed { window as u32 } else { u32::MAX }),
            ],
        )?;
        self.launch(
            "attn_merge",
            (nh as u32, nt as u32),
            512,
            0,
            &[Arg::Ptr(pp), Arg::Ptr(po), Arg::U32(nh as u32), Arg::U32(hd as u32), Arg::U32(nsplit as u32)],
        )
    }

    fn g4_post_attn_dual_norm(
        &mut self,
        o: View,
        x: View,
        post_w: View,
        ffn1_w: View,
        ffn2_w: View,
        x_sh: View,
        x_moe: View,
        n_tok: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        if n_tok == 0 {
            return Ok(());
        }
        let n = n_tok * dim;
        let args = [
            Arg::Ptr(self.ptr_f32(o, n)?),
            Arg::Ptr(self.ptr_f32(x, n)?),
            Arg::Ptr(self.ptr_f32(post_w, dim)?),
            Arg::Ptr(self.ptr_f32(ffn1_w, dim)?),
            Arg::Ptr(self.ptr_f32(ffn2_w, dim)?),
            Arg::Ptr(self.ptr_f32(x_sh, n)?),
            Arg::Ptr(self.ptr_f32(x_moe, n)?),
            Arg::U32(dim as u32),
            Arg::F32(eps),
        ];
        self.launch("gemma4_post_attn_dual_norm", (n_tok as u32, 1), 256, 0, &args)
    }

    fn g4_router(
        &mut self,
        x: View,
        gate_inp_s: View,
        gate_inp_w: View,
        out_ids: View,
        out_w: View,
        n_tok: usize,
        n_embd: usize,
        n_expert: usize,
        k: usize,
        eps: f32,
    ) -> Result<()> {
        if n_tok == 0 {
            return Ok(());
        }
        if n_expert > 128 || n_embd > 3008 {
            return Err(Error::Shape(format!("g4_router: unsupported shape ne={n_embd} nexp={n_expert}")));
        }
        let args = [
            Arg::Ptr(self.ptr_f32(x, n_tok * n_embd)?),
            Arg::Ptr(self.ptr_f32(gate_inp_s, n_embd)?),
            Arg::Ptr(self.ptr_f32(gate_inp_w, n_expert * n_embd)?),
            Arg::Ptr(self.ptr(out_ids, n_tok * k * 4)?),
            Arg::Ptr(self.ptr_f32(out_w, n_tok * k)?),
            Arg::U32(n_embd as u32),
            Arg::U32(n_expert as u32),
            Arg::U32(k as u32),
            Arg::F32(eps),
        ];
        self.launch("gemma4_router", (n_tok as u32, 1), 128, 0, &args)
    }

    fn g4_moe_combine(&mut self, c: &Gemma4Combine) -> Result<()> {
        if c.n_tok == 0 {
            return Ok(());
        }
        let (nt, dim, kg) = (c.n_tok, c.dim, c.k_gpu);
        let px = self.ptr_f32(c.x, nt * dim)?;
        let pysh = self.ptr_f32(c.y_sh, nt * dim)?;
        let pymoe = if kg > 0 { self.ptr_f32(c.y_moe, nt * kg * dim)? } else { 0 };
        let pycpu = match c.y_cpu {
            Some(vc) => self.ptr_f32(vc, nt * dim)?,
            None => 0,
        };
        let pw = if kg > 0 { self.ptr_f32(c.weights, nt * kg)? } else { 0 };
        let pp1 = self.ptr_f32(c.post_ffw_norm_1, dim)?;
        let pp2 = self.ptr_f32(c.post_ffw_norm_2, dim)?;
        let ppw = self.ptr_f32(c.post_ffw_norm, dim)?;
        let (pnw, ph) = match c.next_norm {
            Some((w, h)) => (self.ptr_f32(w, dim)?, self.ptr_f32(h, nt * dim)?),
            None => (0, 0),
        };
        self.launch(
            "gemma4_moe_combine",
            (nt as u32, 1),
            256,
            0,
            &[
                Arg::Ptr(px),
                Arg::Ptr(pysh),
                Arg::Ptr(pymoe),
                Arg::Ptr(pycpu),
                Arg::Ptr(pw),
                Arg::Ptr(pp1),
                Arg::Ptr(pp2),
                Arg::Ptr(ppw),
                Arg::Ptr(pnw),
                Arg::Ptr(ph),
                Arg::U32(dim as u32),
                Arg::U32(kg as u32),
                Arg::F32(c.layer_scale),
                Arg::F32(c.eps),
            ],
        )
    }

    fn g4_softcap(&mut self, x: View, n: usize, cap: f32) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let px = self.ptr_f32(x, n)?;
        self.launch_1d("gemma4_softcap", n, 256, &[Arg::Ptr(px), Arg::U32(n as u32), Arg::F32(cap)])
    }
}
