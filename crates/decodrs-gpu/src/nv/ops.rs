//! `impl Backend for NvBackend`: host-side argument checking and kernel
//! launches. The kernels themselves are in `kernels/*.ptx`.

use std::ffi::c_void;

use super::{cu, Arg, NvBackend, PtqLayout};
use crate::ptq::{self, BLOCK_BYTES, QK};
use crate::{AttnArgs, Backend, Buf, DType, Error, GdnArgs, GdnSpecArgs, NormKind, PtqMat, Q6Mat, QMat, Result, View};

fn shape(msg: impl Into<String>) -> Error {
    Error::Shape(msg.into())
}

impl NvBackend {
    pub(crate) fn upload_impl(&mut self, dst: View, data: &[u8]) -> Result<()> {
        self.enter()?;
        if data.is_empty() {
            return Ok(());
        }
        let p = self.ptr(dst, data.len())?;
        // Synchronous copy from pageable memory: ordered after everything
        // already queued on the default stream.
        cu!(self, (self.cu.memcpy_htod)(p, data.as_ptr() as *const c_void, data.len()));
        Ok(())
    }

    pub(crate) fn download_impl(&mut self, src: View, out: &mut [u8]) -> Result<()> {
        self.enter()?;
        if out.is_empty() {
            return Ok(());
        }
        let p = self.ptr(src, out.len())?;
        cu!(self, (self.cu.memcpy_dtoh)(out.as_mut_ptr() as *mut c_void, p, out.len()));
        Ok(())
    }
}

impl NvBackend {
    /// `y[i] = (a[i] + b[i]) + c[i]` in one launch.
    pub(crate) fn add3(&mut self, a: View, b: View, c: View, y: View, n: usize) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        self.enter()?;
        let args = [
            Arg::Ptr(self.ptr_f32(a, n)?),
            Arg::Ptr(self.ptr_f32(b, n)?),
            Arg::Ptr(self.ptr_f32(c, n)?),
            Arg::Ptr(self.ptr_f32(y, n)?),
            Arg::U32(n as u32),
        ];
        self.launch_1d("add3_f32", n, 256, &args)
    }

    /// `x[i] = ((f32)a_f16[i] + (f32)b_f16[i]) + x[i]` in one launch.
    pub(crate) fn add3_f16_f32(&mut self, a_f16: View, b_f16: View, x: View, n: usize) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        self.enter()?;
        let args = [
            Arg::Ptr(self.ptr(a_f16, n * 2)?),
            Arg::Ptr(self.ptr(b_f16, n * 2)?),
            Arg::Ptr(self.ptr_f32(x, n)?),
            Arg::U32(n as u32),
        ];
        self.launch_1d("add3_f16_f32", n, 256, &args)
    }

    /// Single-CTA (1024 threads) zero-copy PCIe all-reduce + residual add
    /// (`x = (t_local + peer) + x`) through device-mapped pinned host memory.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn all_reduce_add_mapped(
        &mut self,
        t_local: u64,
        x: u64,
        my_buf: u64,
        peer_buf: u64,
        my_flag: u64,
        peer_flag: u64,
        seq: u32,
        n4: usize,
        f16: bool,
    ) -> Result<()> {
        self.enter()?;
        let args = [
            Arg::Ptr(t_local),
            Arg::Ptr(x),
            Arg::Ptr(my_buf),
            Arg::Ptr(peer_buf),
            Arg::Ptr(my_flag),
            Arg::Ptr(peer_flag),
            Arg::U32(seq),
            Arg::U32(n4 as u32),
        ];
        let name = if f16 { "all_reduce_add_mapped_f16" } else { "all_reduce_add_mapped" };
        self.launch(name, (1, 1), 1024, 0, &args)
    }
}

impl Backend for NvBackend {
    fn name(&self) -> &'static str {
        "nv"
    }

    // ------------------------------------------------------------ memory

    fn alloc(&mut self, bytes: usize) -> Result<Buf> {
        self.alloc_raw(bytes, true)
    }

    fn free(&mut self, buf: Buf) -> Result<()> {
        self.enter()?;
        self.dev(buf)?;
        // kernels already queued may still reference the buffer
        cu!(self, (self.cu.ctx_synchronize)());
        let d = self.bufs[buf.0 as usize].take().unwrap();
        self.ptq_layouts.remove(&buf.0);
        self.resident.retain(|r| r.view.buf != buf);
        self.release(d)
    }

    fn size_of(&self, buf: Buf) -> Result<usize> {
        Ok(self.dev(buf)?.size)
    }

    fn upload(&mut self, dst: View, data: &[u8]) -> Result<()> {
        self.upload_impl(dst, data)
    }

    fn download(&mut self, src: View, out: &mut [u8]) -> Result<()> {
        self.download_impl(src, out)
    }

    fn copy(&mut self, src: View, dst: View, bytes: usize) -> Result<()> {
        self.enter()?;
        if bytes == 0 {
            return Ok(());
        }
        let s = self.ptr(src, bytes)?;
        let d = self.ptr(dst, bytes)?;
        if src.buf == dst.buf && src.off < dst.off + bytes && dst.off < src.off + bytes {
            return Err(shape("copy: overlapping regions"));
        }
        cu!(self, (self.cu.memcpy_dtod_async)(d, s, bytes, std::ptr::null_mut()));
        Ok(())
    }

    fn zero(&mut self, dst: View, bytes: usize) -> Result<()> {
        self.enter()?;
        if bytes == 0 {
            return Ok(());
        }
        let p = self.ptr(dst, bytes)?;
        cu!(self, (self.cu.memset_d8_async)(p, 0, bytes, std::ptr::null_mut()));
        Ok(())
    }

    fn sync(&mut self) -> Result<()> {
        self.enter()?;
        cu!(self, (self.cu.ctx_synchronize)());
        // nothing queued reads the staging ring or retired scratch any more
        self.stage.reset();
        self.free_retired_scratch();
        Ok(())
    }

    fn mem_info(&self) -> Result<(usize, usize)> {
        self.enter_ref()?;
        let (mut free, mut total) = (0usize, 0usize);
        // (not stream-ordered: no flush of the recorded pass, see nv/replay.rs)
        let r = unsafe { (self.cu.mem_get_info)(&mut free, &mut total) };
        if r != super::ffi::CUDA_SUCCESS {
            return Err(crate::Error::Device(format!("cuMemGetInfo: {}", self.cu.describe(r))));
        }
        Ok((free, total))
    }

    // ----------------------------------------------------------- weights

    fn reserve_weights(&mut self, bytes: usize) -> Result<()> {
        self.reserve_pool(bytes)
    }

    fn load_ptq1_0(&mut self, data: &[u8], rows: usize, cols: usize) -> Result<PtqMat> {
        if cols % QK != 0 || rows == 0 || data.len() != ptq::mat_bytes(rows, cols) {
            return Err(shape(format!("ptq1_0 {}x{}: {} bytes", rows, cols, data.len())));
        }
        let layout = self.opts.ptq_layout;
        let buf = self.alloc_weights(data.len())?;
        match layout {
            PtqLayout::RowMajor => self.upload(buf.into(), data)?,
            PtqLayout::BlockMajor => {
                let t = ptq::to_block_major(data, rows, cols);
                self.upload(buf.into(), &t)?
            }
        }
        self.ptq_layouts.insert(buf.0, layout);
        Ok(PtqMat { buf, rows, cols })
    }

    // ------------------------------------------------------------ linear

    fn linear_ptq1_0(&mut self, w: &PtqMat, x: View, y: View, n_tok: usize) -> Result<()> {
        self.enter()?;
        self.linear_ptq1_0_impl(w, x, &[(w.rows, y)], n_tok, None)
    }

    fn linear_ptq1_0_split(&mut self, w: &PtqMat, x: View, outs: &[(usize, View)], n_tok: usize) -> Result<()> {
        self.enter()?;
        self.linear_ptq1_0_impl(w, x, outs, n_tok, None)
    }

    fn linear_ptq1_0_add(&mut self, w: &PtqMat, x: View, res: View, y: View, n_tok: usize) -> Result<()> {
        self.enter()?;
        self.linear_ptq1_0_impl(w, x, &[(w.rows, y)], n_tok, Some(res))
    }

    fn linear_dense(&mut self, w: View, dtype: DType, rows: usize, cols: usize, x: View, y: View, n_tok: usize) -> Result<()> {
        self.enter()?;
        if w.off % dtype.size() != 0 {
            return Err(shape("linear_dense: unaligned weight view"));
        }
        let pw = self.ptr(w, rows * cols * dtype.size())?;
        let px = self.ptr_f32(x, n_tok * cols)?;
        let py = self.ptr_f32(y, n_tok * rows)?;
        let kind = match dtype {
            DType::F32 => 0,
            DType::F16 => 1,
            DType::BF16 => 2,
        };
        // one CTA per output element. Each thread strides the row, and a warp
        // cannot issue iteration i+1 before the load of iteration i returned,
        // so wide CTAs (few iterations each) beat narrow ones on latency.
        // Below the batch threshold every token is its own grid row of the
        // one-token kernel at the one-token CTA width: the result for a token
        // is then bit-identical to evaluating it alone (draft-and-verify
        // decoding relies on that), at one launch for all of them.
        let exact = self.rows_exact || n_tok < self.opts.mma_min_tokens; // rows_exact: multi-sequence serving
        let block = if cols < 4096 { 128 } else if exact { 1024 } else { 256 };
        if !self.rows_exact && n_tok >= self.opts.glue_batch_min_tokens && cols % 32 == 0 && px % 16 == 0 {
            // 16 rows x 8 tokens per CTA, x chunks through shared memory
            return self.launch(
                "linear_dense_t",
                (rows.div_ceil(16) as u32, n_tok.div_ceil(8) as u32),
                512,
                0,
                &[Arg::Ptr(pw), Arg::Ptr(px), Arg::Ptr(py), Arg::U32(rows as u32), Arg::U32(cols as u32), Arg::U32(kind), Arg::U32(n_tok as u32)],
            );
        }
        if !exact {
            // batches: one CTA per (row, 8 tokens), each weight read once for the 8
            return self.launch(
                "linear_dense_b",
                (rows as u32, n_tok.div_ceil(8) as u32),
                block,
                0,
                &[Arg::Ptr(pw), Arg::Ptr(px), Arg::Ptr(py), Arg::U32(rows as u32), Arg::U32(cols as u32), Arg::U32(kind), Arg::U32(n_tok as u32)],
            );
        }
        self.launch(
            "linear_dense",
            (rows as u32, n_tok as u32),
            block,
            0,
            &[Arg::Ptr(pw), Arg::Ptr(px), Arg::Ptr(py), Arg::U32(rows as u32), Arg::U32(cols as u32), Arg::U32(kind)],
        )
    }

    fn embed_ptq1_0(&mut self, table: View, cols: usize, ids: &[u32], y: View) -> Result<()> {
        self.enter()?;
        if cols % QK != 0 || table.off % 4 != 0 {
            return Err(shape("embed_ptq1_0: cols must be a multiple of 128 and the table 4-byte aligned"));
        }
        if ids.is_empty() {
            return Ok(());
        }
        let bpr = cols / QK;
        let row_bytes = bpr * BLOCK_BYTES;
        let max_id = *ids.iter().max().unwrap() as usize;
        let pt = self.ptr(table, (max_id + 1) * row_bytes)?;
        let py = self.ptr_f32(y, ids.len() * cols)?;
        let idb = self.scratch("embed_ids", ids.len() * 4)?;
        self.upload(idb.into(), crate::host::u32_bytes(ids))?;
        let pi = self.ptr(idb.into(), ids.len() * 4)?;
        // one thread per (token, block, data byte): 26 threads of work per block,
        // laid out as 32 threads per block (lanes 26..31 idle)
        self.launch(
            "embed_ptq1_0",
            ((bpr as u32).div_ceil(8), ids.len() as u32),
            256,
            0,
            &[Arg::Ptr(pt), Arg::Ptr(pi), Arg::Ptr(py), Arg::U32(bpr as u32)],
        )
    }

    // -------------------------------------------------------------- glue

    fn hadamard(&mut self, x: View, y: View, n_tok: usize, width: usize, block: usize, signs: Option<View>, sign_after: bool) -> Result<()> {
        self.enter()?;
        if !block.is_power_of_two() || !(2..=1024).contains(&block) || width % block != 0 {
            return Err(shape("hadamard: block must be a power of two in 2..=1024 dividing width"));
        }
        let px = self.ptr_f32(x, n_tok * width)?;
        let py = self.ptr_f32(y, n_tok * width)?;
        let ps = match signs {
            Some(s) => self.ptr_f32(s, width)?,
            None => 0,
        };
        let nblk = width / block;
        self.launch(
            "hadamard",
            (nblk as u32, n_tok as u32),
            (block / 2) as u32,
            0,
            &[
                Arg::Ptr(px),
                Arg::Ptr(py),
                Arg::Ptr(ps),
                Arg::U32(width as u32),
                Arg::U32(block as u32),
                Arg::U32(sign_after as u32),
                Arg::F32(1.0 / (block as f32).sqrt()),
            ],
        )
    }

    fn norm_hadamard(&mut self, x: View, y_norm: Option<View>, y: View, n_tok: usize, width: usize, weight: Option<View>, eps: f32, block: usize, signs: Option<View>) -> Result<()> {
        self.enter()?;
        if !block.is_power_of_two() || !(2..=1024).contains(&block) || width % block != 0 {
            return Err(shape("norm_hadamard: block must be a power of two in 2..=1024 dividing width"));
        }
        // threads per CTA: block/2 for the transform, and enough that 8
        // strided loads per thread cover the row for the sum of squares
        let threads = (block / 2).max(width.div_ceil(8)).next_multiple_of(32);
        if threads > 1024 {
            // too wide for the fused kernel's unrolled sum: two launches
            let h = y_norm.unwrap_or(y);
            self.norm(NormKind::Rms, x, width, h, n_tok, width, weight, eps)?;
            return self.hadamard(h, y, n_tok, width, block, signs, false);
        }
        let n = n_tok * width;
        let px = self.ptr_f32(x, n)?;
        let py = self.ptr_f32(y, n)?;
        let pyn = match y_norm {
            Some(v) => self.ptr_f32(v, n)?,
            None => 0,
        };
        let pw = match weight {
            Some(v) => self.ptr_f32(v, width)?,
            None => 0,
        };
        let ps = match signs {
            Some(v) => self.ptr_f32(v, width)?,
            None => 0,
        };
        // batches: the transform in registers, one warp per 1024-wide block
        let al = |p: u64| p % 16 == 0;
        if !self.rows_exact && n_tok >= self.opts.glue_batch_min_tokens && block == 1024 && width <= 8192 && al(px) && al(py) && al(pyn) && al(pw) && al(ps) {
            return self.launch(
                "norm_hadamard_b",
                (n_tok as u32, 1),
                (32 * width / 1024) as u32,
                0,
                &[Arg::Ptr(px), Arg::Ptr(pyn), Arg::Ptr(py), Arg::Ptr(pw), Arg::Ptr(ps), Arg::U32(width as u32), Arg::F32(eps), Arg::F32(1.0 / (block as f32).sqrt())],
            );
        }
        self.launch(
            "norm_hadamard",
            ((width / block) as u32, n_tok as u32),
            threads as u32,
            0,
            &[
                Arg::Ptr(px),
                Arg::Ptr(pyn),
                Arg::Ptr(py),
                Arg::Ptr(pw),
                Arg::Ptr(ps),
                Arg::U32(width as u32),
                Arg::U32(block as u32),
                Arg::F32(eps),
                Arg::F32(1.0 / (block as f32).sqrt()),
            ],
        )
    }

    fn gated_fold(
        &mut self,
        x: View,
        gate: Option<View>,
        y: View,
        n_tok: usize,
        width: usize,
        block: usize,
        signs: Option<View>,
        head_norm: Option<(View, usize, f32)>,
        regroup: Option<(usize, usize, usize)>,
    ) -> Result<()> {
        self.enter()?;
        if !block.is_power_of_two() || !(2..=1024).contains(&block) || width % block != 0 {
            return Err(shape("gated_fold: block must be a power of two in 2..=1024 dividing width"));
        }
        if let Some((hd, nk, rep)) = regroup {
            if hd == 0 || hd * nk * rep != width {
                return Err(shape("gated_fold: regroup geometry does not match the width"));
            }
        }
        let mut hd = regroup.map(|r| r.0).unwrap_or(0);
        if let Some((_, nhd, _)) = head_norm {
            // the fused norm needs whole heads per block and whole warps per head
            let fits = nhd != 0 && nhd % 32 == 0 && block % nhd == 0 && block >= 64 && width % nhd == 0;
            if !fits || (hd != 0 && hd != nhd) {
                let (weight, nhd, eps) = head_norm.unwrap();
                if nhd == 0 || width % nhd != 0 {
                    return Err(shape("gated_fold: head dim must divide the width"));
                }
                self.norm(NormKind::Rms, x, nhd, x, n_tok * (width / nhd), nhd, Some(weight), eps)?;
                return self.gated_fold(x, gate, y, n_tok, width, block, signs, None, regroup);
            }
            hd = nhd;
        }
        let n = n_tok * width;
        let px = self.ptr_f32(x, n)?;
        let py = self.ptr_f32(y, n)?;
        let pg = match gate {
            Some(v) => self.ptr_f32(v, n)?,
            None => 0,
        };
        let ps = match signs {
            Some(v) => self.ptr_f32(v, width)?,
            None => 0,
        };
        let (pnw, eps) = match head_norm {
            Some((v, nhd, eps)) => (self.ptr_f32(v, nhd)?, eps),
            None => (0, 0.0),
        };
        let (nk, rep) = regroup.map(|r| (r.1, r.2)).unwrap_or((0, 0));
        // batches: the transform in registers, one warp per 1024-wide block
        let al = |p: u64| p % 16 == 0;
        // Only with a head norm: there it saves the one-token kernel's
        // barriers (43.8 -> 38.5 us for the gdn tail at 256 tokens). The plain
        // gate + fold of the FFN streams 53 MB through DRAM either way and
        // measured slower in this form (80.5 -> 87.9 us).
        let heads_ok = hd != 0 && hd % 32 == 0 && 1024 % hd == 0;
        if !self.rows_exact && n_tok >= self.opts.glue_batch_min_tokens && block == 1024 && pnw != 0 && heads_ok && al(px) && al(py) && al(pg) && al(ps) && al(pnw) {
            return self.launch(
                "gated_fold_b",
                ((n_tok * (width / 1024)).div_ceil(4) as u32, 1),
                128,
                0,
                &[
                    Arg::Ptr(px),
                    Arg::Ptr(pg),
                    Arg::Ptr(py),
                    Arg::Ptr(ps),
                    Arg::Ptr(pnw),
                    Arg::U32(n_tok as u32),
                    Arg::U32(width as u32),
                    Arg::F32(1.0 / (block as f32).sqrt()),
                    Arg::U32(hd as u32),
                    Arg::U32(nk as u32),
                    Arg::U32(rep as u32),
                    Arg::F32(eps),
                ],
            );
        }
        self.launch(
            "gated_fold",
            ((width / block) as u32, n_tok as u32),
            (block / 2) as u32,
            0,
            &[
                Arg::Ptr(px),
                Arg::Ptr(pg),
                Arg::Ptr(py),
                Arg::Ptr(ps),
                Arg::Ptr(pnw),
                Arg::U32(width as u32),
                Arg::U32(block as u32),
                Arg::F32(1.0 / (block as f32).sqrt()),
                Arg::U32(hd as u32),
                Arg::U32(nk as u32),
                Arg::U32(rep as u32),
                Arg::F32(eps),
            ],
        )
    }

    fn norm(&mut self, kind: NormKind, x: View, x_stride: usize, y: View, n_groups: usize, dim: usize, weight: Option<View>, eps: f32) -> Result<()> {
        self.enter()?;
        if n_groups == 0 {
            return Ok(());
        }
        let px = self.ptr_f32(x, (n_groups - 1) * x_stride + dim)?;
        let py = self.ptr_f32(y, n_groups * dim)?;
        let pw = match weight {
            Some(w) => self.ptr_f32(w, dim)?,
            None => 0,
        };
        // one CTA per group; threads stride the group, so wide CTAs keep the
        // (latency-bound) load loop short: 5 iterations for the 5120 norms
        let block = if dim <= 512 { 32 } else if dim <= 2048 { 256 } else { 1024 };
        self.launch(
            "group_norm",
            (n_groups as u32, 1),
            block,
            0,
            &[
                Arg::Ptr(px),
                Arg::Ptr(py),
                Arg::Ptr(pw),
                Arg::U32(dim as u32),
                Arg::U32(x_stride as u32),
                Arg::U32(matches!(kind, NormKind::L2) as u32),
                Arg::F32(eps),
            ],
        )
    }

    fn add(&mut self, a: View, b: View, y: View, n: usize) -> Result<()> {
        self.enter()?;
        let args = [Arg::Ptr(self.ptr_f32(a, n)?), Arg::Ptr(self.ptr_f32(b, n)?), Arg::Ptr(self.ptr_f32(y, n)?), Arg::U32(n as u32)];
        self.launch_1d("add_f32", n, 256, &args)
    }

    fn all_reduce_add(&mut self, t0: View, t1: View, x: View, n: usize) -> Result<()> {
        self.add3(t0, t1, x, x, n)
    }

    fn layer_norm(&mut self, x: View, y: View, rows: usize, dim: usize, w: View, b: View, eps: f32) -> Result<()> {
        self.enter()?;
        if rows == 0 {
            return Ok(());
        }
        let args = [Arg::Ptr(self.ptr_f32(x, rows * dim)?), Arg::Ptr(self.ptr_f32(y, rows * dim)?), Arg::Ptr(self.ptr_f32(w, dim)?), Arg::Ptr(self.ptr_f32(b, dim)?), Arg::U32(dim as u32), Arg::F32(eps)];
        self.launch("layer_norm", (rows as u32, 1), if dim <= 512 { 64 } else { 256 }, 0, &args)
    }

    fn add_bias(&mut self, x: View, b: View, y: View, rows: usize, width: usize) -> Result<()> {
        self.enter()?;
        let n = rows * width;
        let args = [Arg::Ptr(self.ptr_f32(x, n)?), Arg::Ptr(self.ptr_f32(b, width)?), Arg::Ptr(self.ptr_f32(y, n)?), Arg::U32(n as u32), Arg::U32(width as u32)];
        self.launch_1d("add_bias", n, 256, &args)
    }

    fn gelu(&mut self, x: View, y: View, n: usize) -> Result<()> {
        self.enter()?;
        let args = [Arg::Ptr(self.ptr_f32(x, n)?), Arg::Ptr(self.ptr_f32(y, n)?), Arg::U32(n as u32)];
        self.launch_1d("gelu", n, 256, &args)
    }

    fn attention_full(&mut self, q: View, k: View, v: View, out: View, n: usize, n_head: usize, hd: usize, scale: f32) -> Result<()> {
        if hd != 72 {
            return crate::vision::attention_full_host(self, q, k, v, out, n, n_head, hd, scale);
        }
        self.enter()?;
        let w = n * n_head * hd;
        let args = [Arg::Ptr(self.ptr_f32(q, w)?), Arg::Ptr(self.ptr_f32(k, w)?), Arg::Ptr(self.ptr_f32(v, w)?), Arg::Ptr(self.ptr_f32(out, w)?), Arg::U32(n as u32), Arg::U32((n_head * hd) as u32), Arg::F32(scale)];
        // the tensor cores (two-part f16 Q, K, V and P, f32 sums),
        // or DECODRS_VISION_ATTN=f32 for the all-f32 kernel
        static F32: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *F32.get_or_init(|| std::env::var("DECODRS_VISION_ATTN").is_ok_and(|v| v == "f32")) {
            return self.launch("attn_full_d72", (n.div_ceil(16) as u32, n_head as u32), 512, 0, &args);
        }
        self.launch("attn_full_tc72", (n.div_ceil(64) as u32, n_head as u32), 128, 0, &args)
    }

    fn silu_mul(&mut self, gate: View, x: View, y: View, n: usize) -> Result<()> {
        self.enter()?;
        let args = [Arg::Ptr(self.ptr_f32(gate, n)?), Arg::Ptr(self.ptr_f32(x, n)?), Arg::Ptr(self.ptr_f32(y, n)?), Arg::U32(n as u32)];
        self.launch_1d("silu_mul", n, 256, &args)
    }

    fn sigmoid_mul(&mut self, gate: View, gate_stride: usize, x: View, y: View, n_groups: usize, dim: usize) -> Result<()> {
        self.enter()?;
        if n_groups == 0 {
            return Ok(());
        }
        let n = n_groups * dim;
        let args = [
            Arg::Ptr(self.ptr_f32(gate, (n_groups - 1) * gate_stride + dim)?),
            Arg::Ptr(self.ptr_f32(x, n)?),
            Arg::Ptr(self.ptr_f32(y, n)?),
            Arg::U32(n_groups as u32),
            Arg::U32(dim as u32),
            Arg::U32(gate_stride as u32),
        ];
        self.launch_1d("sigmoid_mul", n, 256, &args)
    }

    fn rope(&mut self, x: View, cs: View, n_tok: usize, n_head: usize, hd: usize, n_rot: usize) -> Result<()> {
        self.enter()?;
        if n_rot % 2 != 0 || n_rot > hd {
            return Err(shape("rope: n_rot must be even and <= hd"));
        }
        let n = n_tok * n_head * (n_rot / 2);
        let args = [
            Arg::Ptr(self.ptr_f32(x, n_tok * n_head * hd)?),
            Arg::Ptr(self.ptr_f32(cs, n_tok * n_rot)?),
            Arg::U32(n_tok as u32),
            Arg::U32(n_head as u32),
            Arg::U32(hd as u32),
            Arg::U32(n_rot as u32),
        ];
        self.launch_1d("rope", n, 256, &args)
    }

    fn store_f16(&mut self, x: View, dst: View, n: usize) -> Result<()> {
        self.enter()?;
        if dst.off % 2 != 0 {
            return Err(shape("store_f16: unaligned destination"));
        }
        let args = [Arg::Ptr(self.ptr_f32(x, n)?), Arg::Ptr(self.ptr(dst, n * 2)?), Arg::U32(n as u32)];
        self.launch_1d("store_f16", n, 256, &args)
    }

    fn regroup_heads(&mut self, x: View, y: View, n_tok: usize, hd: usize, nk: usize, rep: usize) -> Result<()> {
        self.enter()?;
        let n = n_tok * hd * nk * rep;
        let args = [
            Arg::Ptr(self.ptr_f32(x, n)?),
            Arg::Ptr(self.ptr_f32(y, n)?),
            Arg::U32(n_tok as u32),
            Arg::U32(hd as u32),
            Arg::U32(nk as u32),
            Arg::U32(rep as u32),
        ];
        self.launch_1d("regroup_heads", n, 256, &args)
    }

    // -------------------------------------------------------- attention

    fn attention(&mut self, a: &AttnArgs) -> Result<()> {
        self.enter()?;
        self.attention_impl(a)
    }

    // ---------------------------------------------------- gated delta net

    fn conv_silu(&mut self, x: View, state: View, kernel: View, y: View, n_tok: usize, ch: usize, ks: usize) -> Result<()> {
        self.enter()?;
        if !(2..=8).contains(&ks) {
            return Err(shape("conv_silu: kernel size must be 2..=8"));
        }
        if n_tok == 0 {
            return Ok(());
        }
        let args = [
            Arg::Ptr(self.ptr_f32(x, n_tok * ch)?),
            Arg::Ptr(self.ptr_f32(state, ch * (ks - 1))?),
            Arg::Ptr(self.ptr_f32(kernel, ch * ks)?),
            Arg::Ptr(self.ptr_f32(y, n_tok * ch)?),
            Arg::U32(n_tok as u32),
            Arg::U32(ch as u32),
            Arg::U32(ks as u32),
        ];
        if n_tok >= self.opts.glue_batch_min_tokens {
            // one thread per (channel, 16 tokens), then the state carry
            self.launch("conv_silu_b", (ch.div_ceil(128) as u32, n_tok.div_ceil(16) as u32), 128, 0, &args)?;
            return self.launch_1d("conv_carry", ch, 128, &[args[0], args[1], args[4], args[5], args[6]]);
        }
        // one thread per channel, sequential over tokens
        self.launch_1d("conv_silu", ch, 128, &args)
    }

    fn gdn_delta(&mut self, a: &GdnArgs) -> Result<()> {
        self.enter()?;
        self.gdn_delta_impl(a)
    }

    // ------------------------------------- draft-and-verify decode, MTP head

    fn conv_silu_spec(&mut self, pre: Option<View>, x: View, state: View, kernel: View, y: View, n_tok: usize, ch: usize, ks: usize, n_keep: usize) -> Result<()> {
        self.enter()?;
        self.conv_silu_spec_impl(pre, x, state, kernel, y, n_tok, ch, ks, n_keep)
    }

    fn gdn_delta_spec(&mut self, a: &GdnSpecArgs) -> Result<()> {
        self.enter()?;
        self.gdn_delta_spec_impl(a)
    }

    fn gdn_delta_keep(&mut self, a: &GdnArgs, n_keep: usize) -> Result<()> {
        self.enter()?;
        self.gdn_delta_keep_impl(a, n_keep)
    }

    fn set_pass_replay_paused(&mut self, paused: bool) -> Result<()> {
        NvBackend::set_pass_replay_paused(self, paused)
    }

    fn load_q6k(&mut self, data: &[u8], rows: usize, cols: usize) -> Result<Q6Mat> {
        self.enter()?;
        self.load_q6k_impl(data, rows, cols)
    }

    fn linear_q6k(&mut self, w: &Q6Mat, x: View, outs: &[(usize, View)], n_tok: usize, add: Option<View>) -> Result<()> {
        self.enter()?;
        self.linear_q6k_impl(w, x, outs, n_tok, add)
    }

    fn set_verify_uploads(&mut self, on: bool) {
        self.verify_uploads = on;
    }

    fn set_upload_label(&mut self, label: &str) {
        self.upload_label = label.to_string();
    }

    fn note_resident(&mut self, dst: View, data: &[u8], what: &str) {
        if crate::resident::enabled() {
            self.resident.push(crate::resident::Resident::new(dst, data, what));
        }
    }

    fn verify_resident(&mut self) -> Result<(usize, Vec<String>)> {
        self.verify_resident_impl()
    }

    fn load_qmat(&mut self, fmt: crate::qmat::QFmt, data: &[u8], rows: usize, cols: usize, n_mat: usize, scale: Option<&[f32]>) -> Result<QMat> {
        self.enter()?;
        self.load_qmat_impl(fmt, data, rows, cols, n_mat, scale)
    }

    fn pack_qmat_mat(&self, fmt: crate::qmat::QFmt, raw: &[u8], rows: usize, cols: usize) -> Vec<u8> {
        crate::qmat::to_device(fmt, raw, rows, cols, 1)
    }

    fn linear_q(&mut self, w: &QMat, x: View, y: View, n_rows: usize) -> Result<()> {
        self.enter()?;
        self.linear_q_impl(w, x, y, n_rows)
    }

    fn linear_q_many(&mut self, ops: &[crate::QLinear], n_rows: usize) -> Result<()> {
        self.enter()?;
        self.linear_q_many_impl(ops, n_rows)
    }

    fn linear_q_experts(&mut self, w: &QMat, x: View, x_per_slot: bool, ids: View, k: usize, y: View, n_rows: usize) -> Result<()> {
        self.enter()?;
        self.linear_q_experts_impl(w, x, x_per_slot, ids, k, y, n_rows)
    }

    fn embed_q(&mut self, w: &QMat, ids: &[u32], y: View) -> Result<()> {
        self.enter()?;
        self.embed_q_impl(w, ids, y)
    }

    fn linear_q_experts_glu(&mut self, w: &QMat, x: View, ids: View, k: usize, act: View, n_rows: usize) -> Result<()> {
        self.enter()?;
        self.linear_q_experts_glu_impl(w, x, ids, k, act, n_rows)
    }

    fn linear_q_glu(&mut self, w: &QMat, x: View, act: View, n_rows: usize) -> Result<()> {
        self.enter()?;
        self.linear_q_glu_impl(w, x, act, n_rows)
    }

    fn linear_q_glu_down(&mut self, gate: &QMat, up: &QMat, down: &QMat, x: View, gu: View, y: View, n_rows: usize) -> Result<()> {
        self.enter()?;
        self.linear_q_glu_down_impl(gate, up, down, x, gu, y, n_rows)
    }

    fn linear_q_moe(&mut self, m: &crate::QMoe) -> Result<()> {
        self.enter()?;
        self.linear_q_moe_impl(m)
    }

    fn argmax(&mut self, x: View, n: usize) -> Result<u32> {
        self.enter()?;
        self.argmax_impl(x, n)
    }

    fn attention_pair(&mut self, a: &AttnArgs) -> Result<()> {
        self.enter()?;
        self.attention_pair_impl(a)
    }

    fn attention_paged(&mut self, a: &AttnArgs, pg: &crate::PagedKv, decode: bool) -> Result<()> {
        self.enter()?;
        self.attention_paged_impl(a, pg, decode)
    }

    fn attention_shared(&mut self, a: &AttnArgs, pg: &crate::PagedKv, seqs: &[crate::SeqKv], shared_keys: usize) -> Result<()> {
        self.enter()?;
        if self.attention_shared_impl(a, pg, seqs, shared_keys)? {
            return Ok(());
        }
        let w = a.n_head * a.hd;
        for (i, s) in seqs.iter().enumerate() {
            let one = AttnArgs { q: a.q.add_f32(i * w), out: a.out.add_f32(i * w), n_tok: 1, n_kv: s.n_kv, ..*a };
            self.attention_paged_impl(&one, &crate::PagedKv { table: s.table, ..*pg }, false)?;
        }
        Ok(())
    }

    fn attn_prep(&mut self, a: &crate::AttnPrep) -> Result<()> {
        self.attn_prep_impl(a)
    }

    fn sigmoid_fold(&mut self, gate: View, gate_stride: usize, x: View, y: View, n_tok: usize, n_head: usize, hd: usize, block: usize, signs: Option<View>) -> Result<()> {
        self.sigmoid_fold_impl(gate, gate_stride, x, y, n_tok, n_head, hd, block, signs)
    }

    fn gdn_in(&mut self, a: &crate::GdnIn) -> Result<()> {
        self.gdn_in_impl(a)
    }

    fn linear_gated_fold(&mut self, w: &PtqMat, x: View, gate: View, up: View, y: View, n_tok: usize, block: usize, signs: Option<View>) -> Result<()> {
        self.linear_gated_fold_impl(w, x, gate, up, y, n_tok, block, signs)
    }

    fn top_candidates(&mut self, x: View, n: usize, k: usize) -> Result<Vec<(u32, f32)>> {
        self.enter()?;
        match self.top_candidates_impl(x, n, k)? {
            Some(v) => Ok(v),
            None => crate::host::top_candidates(&self.download_f32(x, n)?, k),
        }
    }

    // ------------------------------------------------ multi-sequence serving

    fn linear_ptq1_0_rows(&mut self, w: &PtqMat, x: View, outs: &[(usize, View)], n_rows: usize, add: Option<View>) -> Result<()> {
        self.enter()?;
        let was = std::mem::replace(&mut self.rows_exact, true);
        let fx = std::mem::replace(&mut self.opts.fixed_point, false); // this op is the exact one by definition
        let r = self.linear_ptq1_0_impl(w, x, outs, n_rows, add);
        self.rows_exact = was;
        self.opts.fixed_point = fx;
        r
    }

    fn set_fixed_point(&mut self, on: bool) {
        self.opts.fixed_point = on;
    }

    fn store_f16_rows(&mut self, x: View, dsts: &[View], n: usize) -> Result<()> {
        self.enter()?;
        self.store_f16_rows_impl(x, dsts, n)
    }

    fn conv_silu_rows(&mut self, x: View, states: &[View], kernel: View, y: View, ch: usize, ks: usize) -> Result<()> {
        self.enter()?;
        self.conv_silu_rows_impl(x, states, kernel, y, ch, ks)
    }

    fn gdn_delta_rows(&mut self, a: &GdnArgs, gate_stride: usize, states: &[View]) -> Result<()> {
        self.enter()?;
        if self.gdn_delta_rows_impl(a, gate_stride, states)? {
            return Ok(());
        }
        // a shape the batched kernel does not take: one call per row
        let w = 2 * a.hk * a.s + a.hv * a.s;
        for (r, st) in states.iter().enumerate() {
            let one = GdnArgs { qkv: a.qkv.add_f32(r * w), alpha: a.alpha.add_f32(r * gate_stride), beta: a.beta.add_f32(r * gate_stride), state: *st, out: a.out.add_f32(r * a.hv * a.s), n_tok: 1, ..*a };
            self.gdn_delta_impl(&one)?;
        }
        Ok(())
    }

    fn set_rows_exact(&mut self, on: bool) {
        self.rows_exact = on;
    }

    fn rope_rows(&mut self, x: View, table: View, pos: &[u32], n_head: usize, hd: usize, n_rot: usize) -> Result<()> {
        self.enter()?;
        self.rope_rows_impl(x, table, pos, n_head, hd, n_rot)
    }

    fn argmax_rows(&mut self, x: View, n: usize, n_rows: usize) -> Result<Vec<u32>> {
        self.enter()?;
        self.argmax_rows_impl(x, n, n_rows)
    }

    fn top_candidates_rows(&mut self, x: View, n: usize, k: usize, n_rows: usize) -> Result<Vec<Vec<(u32, f32)>>> {
        self.enter()?;
        self.top_candidates_rows_impl(x, n, k, n_rows)
    }
}
