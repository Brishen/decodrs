//! Gemma 4 26B A4B QAT device operations and native 32x64 Q4_0 matrix layout.
//!
//! Every matrix in `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` is `Q4_0` with
//! `rows % 32 == 0` and `cols % 64 == 0` (`704, 1024, 1408, 2048, 2112, 2816,
//! 4096, 8192, 262144`). Packing into 32-row x 64-col lane-transposed cells
//! (1152 bytes/cell) gives 0% padding overhead while enabling 512-byte
//! warp-coalesced `ld.global.nc.v4.u32` weight loads and `dp4a.u32.s32` dot
//! products with <= 42 registers/thread (100% SM occupancy on sm_86).

use crate::host::{f16_to_f32, f32_bytes, f32_to_f16};
use crate::{AttnArgs, Backend, Buf, Error, Result, View};

/// Row tile height of a packed `Q40Mat` cell.
pub const Q40_TILE: usize = 32;
/// Column group width of a packed `Q40Mat` cell.
pub const Q40_GROUP: usize = 64;
/// Bytes per 32x64 packed `Q40Mat` cell (2 x 512 B planes + 128 B f16 scales).
pub const Q40_CELL_BYTES: usize = 1152;
/// Raw GGUF Q4_0 block size (32 weights = 2 B f16 scale + 16 B nibbles).
pub const Q40_RAW_BLOCK: usize = 32;
pub const Q40_RAW_BLOCK_BYTES: usize = 18;

/// Handle to a device-resident Q4_0 matrix (or stacked `[n_mat]` experts) in
/// native 32x64 lane-transposed cell layout.
#[derive(Clone, Copy, Debug)]
pub struct Q40Mat {
    pub buf: Buf,
    pub off: usize,
    pub rows: usize,
    pub cols: usize,
    pub n_mat: usize,
    /// Optional `[n_mat]` f32 per-expert output scale (`ffn_down_exps.scale`).
    pub scale: Option<Buf>,
}

impl Q40Mat {
    /// Device bytes per matrix in 32x64 cell layout.
    pub fn mat_bytes(rows: usize, cols: usize) -> usize {
        rows.div_ceil(Q40_TILE) * (cols / Q40_GROUP) * Q40_CELL_BYTES
    }
    /// Raw GGUF Q4_0 bytes per matrix.
    pub fn raw_mat_bytes(rows: usize, cols: usize) -> usize {
        rows * (cols / Q40_RAW_BLOCK) * Q40_RAW_BLOCK_BYTES
    }
    /// Zero-copy tile-aligned row slice of a dense (`n_mat == 1`) `Q40Mat`.
    pub fn slice_rows(&self, row_start: usize, rows: usize) -> Self {
        assert_eq!(self.n_mat, 1);
        assert_eq!(row_start % Q40_TILE, 0);
        assert!(row_start + rows <= self.rows);
        Self {
            buf: self.buf,
            off: self.off + Self::mat_bytes(row_start, self.cols),
            rows,
            cols: self.cols,
            n_mat: 1,
            scale: None,
        }
    }
}

/// Pack one raw GGUF `Q4_0` matrix (`rows x cols`, `cols % 64 == 0`) into the
/// native 32x64 lane-transposed device layout (`Q40Mat::mat_bytes(rows, cols)`).
pub fn pack_q40_32x64_one(raw: &[u8], rows: usize, cols: usize, out: &mut [u8]) {
    assert_eq!(cols % Q40_GROUP, 0, "Q40Mat requires cols % 64 == 0, got {cols}");
    let ng = cols / Q40_GROUP;
    let raw_row_bytes = (cols / Q40_RAW_BLOCK) * Q40_RAW_BLOCK_BYTES;
    assert_eq!(raw.len(), rows * raw_row_bytes);
    assert_eq!(out.len(), Q40Mat::mat_bytes(rows, cols));
    out.fill(0);

    for r in 0..rows {
        let tile = r / Q40_TILE;
        let lane = r % Q40_TILE;
        let row = &raw[r * raw_row_bytes..(r + 1) * raw_row_bytes];
        for g in 0..ng {
            let cell_off = (tile * ng + g) * Q40_CELL_BYTES;
            let b0 = &row[(2 * g) * Q40_RAW_BLOCK_BYTES..(2 * g + 1) * Q40_RAW_BLOCK_BYTES];
            let b1 = &row[(2 * g + 1) * Q40_RAW_BLOCK_BYTES..(2 * g + 2) * Q40_RAW_BLOCK_BYTES];

            // Scales at +1024 + lane * 4: d0 (2 B) | d1 (2 B)
            let sc_off = cell_off + 1024 + lane * 4;
            out[sc_off..sc_off + 2].copy_from_slice(&b0[0..2]);
            out[sc_off + 2..sc_off + 4].copy_from_slice(&b1[0..2]);

            // Pack 32 nibbles of each block into 4 u32 words (16 B) at plane + lane * 16:
            // word i (i=0..3) byte k (k=0..3) = idx[8*i + k] | (idx[8*i + 4 + k] << 4).
            for (pl, blk) in [b0, b1].into_iter().enumerate() {
                let qs = &blk[2..18];
                let mut idx = [0u8; 32];
                for j in 0..16 {
                    idx[j] = qs[j] & 0x0F;
                    idx[j + 16] = qs[j] >> 4;
                }
                let p_off = cell_off + pl * 512 + lane * 16;
                for wi in 0..4 {
                    for k in 0..4 {
                        let lo = idx[8 * wi + k];
                        let hi = idx[8 * wi + 4 + k];
                        out[p_off + 4 * wi + k] = lo | (hi << 4);
                    }
                }
            }
        }
    }
}

/// Pack `n_mat` stacked raw GGUF `Q4_0` matrices into 32x64 device layout.
pub fn pack_q40_32x64(raw: &[u8], rows: usize, cols: usize, n_mat: usize) -> Vec<u8> {
    let sm = Q40Mat::raw_mat_bytes(rows, cols);
    let dm = Q40Mat::mat_bytes(rows, cols);
    assert_eq!(raw.len(), n_mat * sm);
    let mut out = vec![0u8; n_mat * dm];
    if n_mat == 1 {
        pack_q40_32x64_one(raw, rows, cols, &mut out);
        return out;
    }
    let nt = std::thread::available_parallelism().map_or(1, |n| n.get()).min(n_mat);
    std::thread::scope(|s| {
        let per = n_mat.div_ceil(nt);
        for (ti, chunk) in out.chunks_mut(per * dm).enumerate() {
            let m0 = ti * per;
            let m1 = (m0 + per).min(n_mat);
            s.spawn(move || {
                for m in m0..m1 {
                    let dst = &mut chunk[(m - m0) * dm..(m - m0 + 1) * dm];
                    pack_q40_32x64_one(&raw[m * sm..(m + 1) * sm], rows, cols, dst);
                }
            });
        }
    });
    out
}

/// Arguments for Gemma 4 fused attention prep (`g4_attn_prep`).
#[derive(Clone, Copy, Debug)]
pub struct Gemma4AttnPrep {
    pub q: View,
    pub k: View,
    pub v: View,
    /// If true, V is read from `k` (Gemma 4 full-attention layers without `attn_v`).
    pub v_from_k: bool,
    pub q_norm: View,
    pub k_norm: View,
    /// Precomputed RoPE `[n_tok, n_rot]` interleaved `(cos, sin)` pairs.
    pub cs: View,
    /// Destination f16 K cache slice `[n_tok, n_head_kv, hd]`.
    pub k_dst: View,
    /// Destination f16 V cache slice `[n_tok, n_head_kv, hd]`.
    pub v_dst: View,
    pub n_tok: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub hd: usize,
    pub n_rot: usize,
    pub eps: f32,
}

/// Arguments for Gemma 4 fused MoE combine + norms + residual + scale (`gemma4_moe_combine`).
#[derive(Clone, Copy, Debug)]
pub struct Gemma4Combine {
    /// Residual stream `attn_out` `[n_tok, dim]`, updated in place to layer output.
    pub x: View,
    /// Shared dense MLP output `[n_tok, dim]`.
    pub y_sh: View,
    /// Routed GPU expert outputs `[n_tok * k_gpu, dim]`.
    pub y_moe: View,
    /// Optional CPU-computed miss expert sum `[n_tok, dim]` (for hybrid CPU/GPU mode).
    pub y_cpu: Option<View>,
    /// Routing weights for the `k_gpu` GPU experts `[n_tok, k_gpu]`.
    pub weights: View,
    pub post_ffw_norm_1: View,
    pub post_ffw_norm_2: View,
    pub post_ffw_norm: View,
    /// Optional `(next_attn_norm, h_next)` to fuse the next layer's input norm.
    pub next_norm: Option<(View, View)>,
    pub n_tok: usize,
    pub dim: usize,
    pub k_gpu: usize,
    pub layer_scale: f32,
    pub eps: f32,
}

/// Exact GeGLU activation (`gelu_tanh(g) * u`), matching `gemma_fused.ptx` and llama.cpp.
#[inline]
pub fn geglu(g: f32, u: f32) -> f32 {
    let z2 = 1.595_769_1 * g * (1.0 + 0.044_715 * g * g);
    (g / (1.0 + (-z2).exp())) * u
}

/// Exact per-32-element int8 activation quantizer matching `q40_act_q8` / `q8_act`.
pub fn quantize_q8_32(x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(x.len() % 32, 0);
    let nb = x.len() / 32;
    let mut q = vec![0i8; x.len()];
    let mut d = vec![0.0f32; nb];
    for b in 0..nb {
        let sl = &x[b * 32..(b + 1) * 32];
        let amax = sl.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale = amax / 127.0;
        d[b] = scale;
        if amax > 0.0 {
            for i in 0..32 {
                q[b * 32 + i] = (sl[i] / scale).round_ties_even() as i8;
            }
        }
    }
    (q, d)
}

/// Device operations required by the Gemma 4 26B A4B QAT forward pass.
pub trait Gemma4Ops: Backend {
    /// Load `n_mat` raw GGUF Q4_0 matrices (`rows x cols`) into native 32x64 device layout.
    fn load_q40(&mut self, raw: &[u8], rows: usize, cols: usize, n_mat: usize, scale: Option<&[f32]>) -> Result<Q40Mat>;

    /// Load `n_mat` pre-packed 32x64 Q4_0 matrices directly (for paged expert cache init).
    fn load_q40_packed(&mut self, packed: &[u8], rows: usize, cols: usize, n_mat: usize, scale: Option<&[f32]>) -> Result<Q40Mat>;

    /// Overwrite one expert slot in a `Q40Mat` with pre-packed 32x64 bytes and optional scale.
    fn upload_q40_slot(&mut self, w: &Q40Mat, slot: usize, packed: &[u8], scale: Option<f32>) -> Result<()>;

    /// Async upload through pinned staging ring (no GPU drain stall).
    fn upload_async(&mut self, dst: View, data: &[u8]) -> Result<()> {
        self.upload(dst, data)
    }

    /// Pin an owned host buffer for zero-copy async PCIe DMA (`cuMemHostRegister_v2`).
    fn pin_host_buf(&mut self, _ptr: *mut u8, _len: usize) -> bool {
        false
    }

    /// Unpin a previously pinned host buffer (`cuMemHostUnregister`).
    fn unpin_host_buf(&mut self, _ptr: *mut u8) {}

    /// Zero-copy async PCIe DMA of a pre-packed expert slot from pinned host RAM.
    fn upload_q40_slot_pinned(&mut self, w: &Q40Mat, slot: usize, packed: &[u8], scale: Option<f32>, _pinned: bool) -> Result<()> {
        self.upload_q40_slot(w, slot, packed, scale)
    }

    /// Zero-copy async PCIe DMA on the non-blocking side copy stream so transfers
    /// overlap directly with compute on the default stream. Call [`Self::wait_side_uploads`]
    /// before launching kernels that consume the uploaded slots.
    fn upload_q40_slot_side(
        &mut self,
        w: &Q40Mat,
        slot: usize,
        packed: &[u8],
        scale: Option<f32>,
        pinned: bool,
    ) -> Result<()> {
        self.upload_q40_slot_pinned(w, slot, packed, scale, pinned)
    }

    /// Order subsequent default-stream launches after all pending side-stream uploads
    /// without blocking the host CPU.
    fn wait_side_uploads(&mut self) -> Result<()> {
        Ok(())
    }

    /// Grouped multi-token expert Q4_0 GEMV (`groups`: `[n_groups * 3] u32` of
    /// `(slot_id, start, count <= 8)`, reading each expert's weights ONCE per group).
    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<()>;

    /// Grouped multi-token expert fused `[gate; up]` Q4_0 GEMV + exact GeGLU.
    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<()>;

    /// Dense or expert Q4_0 matvec/matmul (`y = W @ x` with Q8_0 activation rounding).
    /// - `ids == None`: dense `n_mat == 1`, `x: [n_tok, cols]`, `y: [n_tok, rows]`
    /// - `ids == Some(v)`: expert pairs `np = n_tok * xdiv`, pair `p` uses `ids[p]` and `x[p / xdiv]`
    #[allow(clippy::too_many_arguments)]
    fn linear_q40(&mut self, w: &Q40Mat, x: View, ids: Option<View>, y: View, n_tok: usize, np: usize, xdiv: usize) -> Result<()>;

    /// Fused `[gate; up]` Q4_0 matvec/matmul + GeGLU (`w.rows = 2 * nff`, outputs `[np, nff]`).
    #[allow(clippy::too_many_arguments)]
    fn linear_q40_geglu(&mut self, w: &Q40Mat, x: View, ids: Option<View>, y: View, n_tok: usize, np: usize, xdiv: usize) -> Result<()>;

    /// Token embedding lookup from packed 32x64 `Q40Mat` (`token_embd.weight`), scaled by `scale`.
    fn embed_q40(&mut self, w: &Q40Mat, tok_ids: View, y: View, n_tok: usize, scale: f32) -> Result<()>;

    /// Fused Q/K RMS norm + parameterless V RMS norm + RoPE + f16 KV cache append.
    fn g4_attn_prep(&mut self, a: &Gemma4AttnPrep) -> Result<()>;

    /// Attention supporting head_dim up to 512 and optional sliding window (`window == 0`: full).
    fn g4_attention(&mut self, a: &AttnArgs, window: usize) -> Result<()>;

    /// Fused post-attention norm + residual + `ffn_norm` (`x_sh`) + `pre_ffn_norm_2` (`x_moe`).
    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<()>;

    /// Fused Gemma 4 MoE router: `rms_norm_no_w(x) / sqrt(n_embd) * scale -> F32 matvec -> softmax -> top-k -> renorm`.
    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<()>;

    /// Fused Gemma 4 MoE combine + norms + residual + layer_scale + optional next attn_norm.
    fn g4_moe_combine(&mut self, c: &Gemma4Combine) -> Result<()>;

    /// In-place logit softcapping `x[i] = cap * tanh(x[i] / cap)`.
    fn g4_softcap(&mut self, x: View, n: usize, cap: f32) -> Result<()>;
}

// =========================================================================
// CpuBackend reference implementation (executable oracle for GPU tests)
// =========================================================================

fn rms_norm_slice(src: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let ss: f32 = src.iter().map(|&v| v * v).sum();
    let sc = 1.0 / (ss / src.len() as f32 + eps).sqrt();
    match w {
        Some(wt) => src.iter().zip(wt).map(|(&x, &g)| x * sc * g).collect(),
        None => src.iter().map(|&x| x * sc).collect(),
    }
}

fn q40_packed_row_dot(cell_buf: &[u8], mat_idx: usize, row: usize, cols: usize, rows: usize, xq: &[i8], xd: &[f32]) -> f32 {
    let ng = cols / Q40_GROUP;
    let dm = Q40Mat::mat_bytes(rows, cols);
    let mbase = mat_idx * dm;
    let tile = row / Q40_TILE;
    let lane = row % Q40_TILE;
    let mut acc = 0.0f32;
    for g in 0..ng {
        let cell_off = mbase + (tile * ng + g) * Q40_CELL_BYTES;
        let sc_off = cell_off + 1024 + lane * 4;
        let d0 = f16_to_f32(u16::from_le_bytes([cell_buf[sc_off], cell_buf[sc_off + 1]]));
        let d1 = f16_to_f32(u16::from_le_bytes([cell_buf[sc_off + 2], cell_buf[sc_off + 3]]));
        for (pl, d_w) in [d0, d1].into_iter().enumerate() {
            let p_off = cell_off + pl * 512 + lane * 16;
            let xbase = g * 64 + pl * 32;
            let mut sum_i = 0i32;
            for wi in 0..4 {
                for k in 0..4 {
                    let byte = cell_buf[p_off + 4 * wi + k];
                    let lo = (byte & 0x0F) as i32 - 8;
                    let hi = (byte >> 4) as i32 - 8;
                    sum_i += lo * xq[xbase + 8 * wi + k] as i32;
                    sum_i += hi * xq[xbase + 8 * wi + 4 + k] as i32;
                }
            }
            acc = (sum_i as f32).mul_add(d_w * xd[g * 2 + pl], acc);
        }
    }
    acc
}

impl Gemma4Ops for crate::cpu::CpuBackend {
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
        self.upload(w.buf.at(slot * dm), packed)?;
        if let (Some(sb), Some(sc)) = (w.scale, scale) {
            self.upload(sb.at(slot * 4), &sc.to_le_bytes())?;
        }
        Ok(())
    }

    fn linear_q40(&mut self, w: &Q40Mat, x: View, ids: Option<View>, y: View, n_tok: usize, np: usize, xdiv: usize) -> Result<()> {
        let mut xb = vec![0u8; n_tok * w.cols * 4];
        self.download(x, &mut xb)?;
        let xf: Vec<f32> = xb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut wb = vec![0u8; w.n_mat * Q40Mat::mat_bytes(w.rows, w.cols)];
        self.download(w.buf.at(w.off), &mut wb)?;
        let scales: Option<Vec<f32>> = match w.scale {
            Some(sb) => {
                let mut sb_b = vec![0u8; w.n_mat * 4];
                self.download(sb.into(), &mut sb_b)?;
                Some(sb_b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
            }
            None => None,
        };
        let id_vec: Vec<usize> = match ids {
            Some(iv) => {
                let mut ib = vec![0u8; np * 4];
                self.download(iv, &mut ib)?;
                ib.chunks_exact(4).map(|c| (u32::from_le_bytes(c.try_into().unwrap()) as usize).min(w.n_mat - 1)).collect()
            }
            None => vec![0; np],
        };
        let mut out = vec![0.0f32; np * w.rows];
        for p in 0..np {
            let xr = p / xdiv;
            let (xq, xd) = quantize_q8_32(&xf[xr * w.cols..(xr + 1) * w.cols]);
            let e = id_vec[p];
            let sc = scales.as_ref().map_or(1.0, |s| s[e]);
            for r in 0..w.rows {
                out[p * w.rows + r] = q40_packed_row_dot(&wb, e, r, w.cols, w.rows, &xq, &xd) * sc;
            }
        }
        self.upload(y, f32_bytes(&out))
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
        let mut xb = vec![0u8; n_x_rows * w.cols * 4];
        self.download(x, &mut xb)?;
        let xf: Vec<f32> = xb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut wb = vec![0u8; w.n_mat * Q40Mat::mat_bytes(w.rows, w.cols)];
        self.download(w.buf.at(w.off), &mut wb)?;
        let scales: Option<Vec<f32>> = match w.scale {
            Some(sb) => {
                let mut sb_b = vec![0u8; w.n_mat * 4];
                self.download(sb.into(), &mut sb_b)?;
                Some(sb_b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
            }
            None => None,
        };
        let mut yb = vec![0u8; n_y_rows * w.rows * 4];
        self.download(y, &mut yb)?;
        let mut out: Vec<f32> = yb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        for grp in groups.chunks_exact(3) {
            let e = (grp[0] as usize).min(w.n_mat - 1);
            let st = grp[1] as usize;
            let cnt = grp[2] as usize;
            let sc = scales.as_ref().map_or(1.0, |s| s[e]);
            for k in 0..cnt {
                let xr = pair_xrow[st + k] as usize;
                let yr = pair_yrow[st + k] as usize;
                let (xq, xd) = quantize_q8_32(&xf[xr * w.cols..(xr + 1) * w.cols]);
                for r in 0..w.rows {
                    out[yr * w.rows + r] = q40_packed_row_dot(&wb, e, r, w.cols, w.rows, &xq, &xd) * sc;
                }
            }
        }
        self.upload(y, f32_bytes(&out))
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
        let nff = w.rows / 2;
        let mut xb = vec![0u8; n_x_rows * w.cols * 4];
        self.download(x, &mut xb)?;
        let xf: Vec<f32> = xb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut wb = vec![0u8; w.n_mat * Q40Mat::mat_bytes(w.rows, w.cols)];
        self.download(w.buf.at(w.off), &mut wb)?;
        let mut yb = vec![0u8; n_y_rows * nff * 4];
        self.download(y, &mut yb)?;
        let mut out: Vec<f32> = yb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        for grp in groups.chunks_exact(3) {
            let e = (grp[0] as usize).min(w.n_mat - 1);
            let st = grp[1] as usize;
            let cnt = grp[2] as usize;
            for k in 0..cnt {
                let xr = pair_xrow[st + k] as usize;
                let yr = pair_yrow[st + k] as usize;
                let (xq, xd) = quantize_q8_32(&xf[xr * w.cols..(xr + 1) * w.cols]);
                for r in 0..nff {
                    let g = q40_packed_row_dot(&wb, e, r, w.cols, w.rows, &xq, &xd);
                    let u = q40_packed_row_dot(&wb, e, nff + r, w.cols, w.rows, &xq, &xd);
                    out[yr * nff + r] = geglu(g, u);
                }
            }
        }
        self.upload(y, f32_bytes(&out))
    }

    fn linear_q40_geglu(&mut self, w: &Q40Mat, x: View, ids: Option<View>, y: View, n_tok: usize, np: usize, xdiv: usize) -> Result<()> {
        let nff = w.rows / 2;
        let tmp = self.alloc(np * w.rows * 4)?;
        self.linear_q40(w, x, ids, tmp.into(), n_tok, np, xdiv)?;
        let mut tb = vec![0u8; np * w.rows * 4];
        self.download(tmp.into(), &mut tb)?;
        self.free(tmp)?;
        let tf: Vec<f32> = tb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut out = vec![0.0f32; np * nff];
        for p in 0..np {
            for i in 0..nff {
                let g = tf[p * w.rows + i];
                let u = tf[p * w.rows + nff + i];
                out[p * nff + i] = geglu(g, u);
            }
        }
        self.upload(y, f32_bytes(&out))
    }

    fn embed_q40(&mut self, w: &Q40Mat, tok_ids: View, y: View, n_tok: usize, scale: f32) -> Result<()> {
        let mut ib = vec![0u8; n_tok * 4];
        self.download(tok_ids, &mut ib)?;
        let ids: Vec<usize> = ib.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()) as usize).collect();
        let mut wb = vec![0u8; Q40Mat::mat_bytes(w.rows, w.cols)];
        self.download(w.buf.into(), &mut wb)?;
        let ng = w.cols / Q40_GROUP;
        let mut out = vec![0.0f32; n_tok * w.cols];
        for (t, &row) in ids.iter().enumerate() {
            let tile = row / Q40_TILE;
            let lane = row % Q40_TILE;
            for g in 0..ng {
                let cell_off = (tile * ng + g) * Q40_CELL_BYTES;
                let sc_off = cell_off + 1024 + lane * 4;
                let d0 = f16_to_f32(u16::from_le_bytes([wb[sc_off], wb[sc_off + 1]]));
                let d1 = f16_to_f32(u16::from_le_bytes([wb[sc_off + 2], wb[sc_off + 3]]));
                for (pl, d_w) in [d0, d1].into_iter().enumerate() {
                    let p_off = cell_off + pl * 512 + lane * 16;
                    for wi in 0..4 {
                        for k in 0..4 {
                            let byte = wb[p_off + 4 * wi + k];
                            let lo = ((byte & 0x0F) as i32 - 8) as f32 * d_w * scale;
                            let hi = ((byte >> 4) as i32 - 8) as f32 * d_w * scale;
                            out[t * w.cols + g * 64 + pl * 32 + 8 * wi + k] = lo;
                            out[t * w.cols + g * 64 + pl * 32 + 8 * wi + 4 + k] = hi;
                        }
                    }
                }
            }
        }
        self.upload(y, f32_bytes(&out))
    }

    fn g4_attn_prep(&mut self, a: &Gemma4AttnPrep) -> Result<()> {
        let (nt, nh, nkv, hd, nrot) = (a.n_tok, a.n_head, a.n_head_kv, a.hd, a.n_rot);
        let rd = |b: &mut Self, v: View, n: usize| -> Result<Vec<f32>> {
            let mut buf = vec![0u8; n * 4];
            b.download(v, &mut buf)?;
            Ok(buf.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
        };
        let mut q = rd(self, a.q, nt * nh * hd)?;
        let k = rd(self, a.k, nt * nkv * hd)?;
        let v = if a.v_from_k { k.clone() } else { rd(self, a.v, nt * nkv * hd)? };
        let qw = rd(self, a.q_norm, hd)?;
        let kw = rd(self, a.k_norm, hd)?;
        let cs = rd(self, a.cs, nt * nrot)?;

        let half = nrot / 2;
        let apply_rope = |vec: &mut [f32], cs_t: &[f32]| {
            for i in 0..half {
                let c = cs_t[2 * i];
                let s = cs_t[2 * i + 1];
                let x0 = vec[i];
                let x1 = vec[i + half];
                vec[i] = x0 * c - x1 * s;
                vec[i + half] = x0 * s + x1 * c;
            }
        };

        for t in 0..nt {
            let cs_t = &cs[t * nrot..(t + 1) * nrot];
            for h in 0..nh {
                let off = (t * nh + h) * hd;
                let mut hn = rms_norm_slice(&q[off..off + hd], Some(&qw), a.eps);
                apply_rope(&mut hn, cs_t);
                q[off..off + hd].copy_from_slice(&hn);
            }
        }
        let mut kd = Vec::with_capacity(nt * nkv * hd * 2);
        let mut vd = Vec::with_capacity(nt * nkv * hd * 2);
        for t in 0..nt {
            let cs_t = &cs[t * nrot..(t + 1) * nrot];
            for h in 0..nkv {
                let off = (t * nkv + h) * hd;
                let mut kn = rms_norm_slice(&k[off..off + hd], Some(&kw), a.eps);
                apply_rope(&mut kn, cs_t);
                let vn = rms_norm_slice(&v[off..off + hd], None, a.eps);
                for &x in &kn {
                    kd.extend_from_slice(&f32_to_f16(x).to_le_bytes());
                }
                for &x in &vn {
                    vd.extend_from_slice(&f32_to_f16(x).to_le_bytes());
                }
            }
        }
        self.upload(a.q, f32_bytes(&q))?;
        self.upload(a.k_dst, &kd)?;
        self.upload(a.v_dst, &vd)
    }

    fn g4_attention(&mut self, a: &AttnArgs, window: usize) -> Result<()> {
        let (nt, nh, nkv, hd) = (a.n_tok, a.n_head, a.n_head_kv, a.hd);
        let mut qb = vec![0u8; nt * nh * hd * 4];
        let mut kb = vec![0u8; a.n_kv * nkv * hd * 2];
        let mut vb = vec![0u8; a.n_kv * nkv * hd * 2];
        self.download(a.q, &mut qb)?;
        self.download(a.k_cache, &mut kb)?;
        self.download(a.v_cache, &mut vb)?;
        let q: Vec<f32> = qb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let kf: Vec<f32> = kb.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
        let vf: Vec<f32> = vb.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
        let group = nh / nkv;
        let mut out = vec![0.0f32; nt * nh * hd];
        for t in 0..nt {
            let last = a.n_kv - nt + t;
            let first = if window == 0 { 0 } else { (last + 1).saturating_sub(window) };
            for h in 0..nh {
                let kvh = h / group;
                let qh = &q[(t * nh + h) * hd..][..hd];
                let mut scores = Vec::with_capacity(last + 1 - first);
                let mut max_s = f32::NEG_INFINITY;
                for j in first..=last {
                    let kh = &kf[(j * nkv + kvh) * hd..][..hd];
                    let s: f32 = qh.iter().zip(kh).map(|(&a, &b)| a * b).sum::<f32>() * a.scale;
                    if s > max_s {
                        max_s = s;
                    }
                    scores.push(s);
                }
                let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                let inv = 1.0 / exps.iter().sum::<f32>();
                let oh = &mut out[(t * nh + h) * hd..][..hd];
                for (idx, &e) in exps.iter().enumerate() {
                    let p = e * inv;
                    let vh = &vf[((first + idx) * nkv + kvh) * hd..][..hd];
                    for d in 0..hd {
                        oh[d] += p * vh[d];
                    }
                }
            }
        }
        self.upload(a.out, f32_bytes(&out))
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
        let rd = |b: &mut Self, v: View, n: usize| -> Result<Vec<f32>> {
            let mut buf = vec![0u8; n * 4];
            b.download(v, &mut buf)?;
            Ok(buf.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
        };
        let ov = rd(self, o, n_tok * dim)?;
        let mut xv = rd(self, x, n_tok * dim)?;
        let pw = rd(self, post_w, dim)?;
        let w1 = rd(self, ffn1_w, dim)?;
        let w2 = rd(self, ffn2_w, dim)?;
        let mut sh = vec![0.0f32; n_tok * dim];
        let mut moe = vec![0.0f32; n_tok * dim];
        for t in 0..n_tok {
            let on = rms_norm_slice(&ov[t * dim..(t + 1) * dim], Some(&pw), eps);
            for i in 0..dim {
                xv[t * dim + i] += on[i];
            }
            let s1 = rms_norm_slice(&xv[t * dim..(t + 1) * dim], Some(&w1), eps);
            let s2 = rms_norm_slice(&xv[t * dim..(t + 1) * dim], Some(&w2), eps);
            sh[t * dim..(t + 1) * dim].copy_from_slice(&s1);
            moe[t * dim..(t + 1) * dim].copy_from_slice(&s2);
        }
        self.upload(x, f32_bytes(&xv))?;
        self.upload(x_sh, f32_bytes(&sh))?;
        self.upload(x_moe, f32_bytes(&moe))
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
        let rd = |b: &mut Self, v: View, n: usize| -> Result<Vec<f32>> {
            let mut buf = vec![0u8; n * 4];
            b.download(v, &mut buf)?;
            Ok(buf.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
        };
        let xv = rd(self, x, n_tok * n_embd)?;
        let sv = rd(self, gate_inp_s, n_embd)?;
        let wv = rd(self, gate_inp_w, n_expert * n_embd)?;
        let inv_sqrt = 1.0 / (n_embd as f32).sqrt();
        let mut ids_all = vec![0u32; n_tok * k];
        let mut ws_all = vec![0.0f32; n_tok * k];
        for t in 0..n_tok {
            let xn = rms_norm_slice(&xv[t * n_embd..(t + 1) * n_embd], None, eps);
            let tmp: Vec<f32> = xn.iter().zip(&sv).map(|(&a, &s)| a * inv_sqrt * s).collect();
            let mut logits = vec![0.0f32; n_expert];
            for e in 0..n_expert {
                logits[e] = wv[e * n_embd..(e + 1) * n_embd].iter().zip(&tmp).map(|(&a, &b)| a * b).sum();
            }
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = logits.iter().map(|&l| (l - max_l).exp()).collect();
            let inv_s = 1.0 / exps.iter().sum::<f32>();
            let probs: Vec<f32> = exps.iter().map(|&e| e * inv_s).collect();
            let mut idx: Vec<usize> = (0..n_expert).collect();
            idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
            idx.truncate(k);
            let sum = idx.iter().map(|&i| probs[i]).sum::<f32>().max(6.103_515_6e-5);
            for (j, &e) in idx.iter().enumerate() {
                ids_all[t * k + j] = e as u32;
                ws_all[t * k + j] = probs[e] / sum;
            }
        }
        self.upload(out_ids, crate::host::u32_bytes(&ids_all))?;
        self.upload(out_w, f32_bytes(&ws_all))
    }

    fn g4_moe_combine(&mut self, c: &Gemma4Combine) -> Result<()> {
        let rd = |b: &mut Self, v: View, n: usize| -> Result<Vec<f32>> {
            let mut buf = vec![0u8; n * 4];
            b.download(v, &mut buf)?;
            Ok(buf.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
        };
        let (nt, dim, kg) = (c.n_tok, c.dim, c.k_gpu);
        let mut xv = rd(self, c.x, nt * dim)?;
        let ysh = rd(self, c.y_sh, nt * dim)?;
        let ymoe = if kg > 0 { rd(self, c.y_moe, nt * kg * dim)? } else { Vec::new() };
        let wts = if kg > 0 { rd(self, c.weights, nt * kg)? } else { Vec::new() };
        let ycpu = match c.y_cpu {
            Some(vc) => Some(rd(self, vc, nt * dim)?),
            None => None,
        };
        let p1 = rd(self, c.post_ffw_norm_1, dim)?;
        let p2 = rd(self, c.post_ffw_norm_2, dim)?;
        let pw = rd(self, c.post_ffw_norm, dim)?;
        let nw = match c.next_norm {
            Some((w, _)) => Some(rd(self, w, dim)?),
            None => None,
        };
        let mut hnext = vec![0.0f32; nt * dim];
        for t in 0..nt {
            let mut msum = match &ycpu {
                Some(yc) => yc[t * dim..(t + 1) * dim].to_vec(),
                None => vec![0.0f32; dim],
            };
            for s in 0..kg {
                let wt = wts[t * kg + s];
                let row = &ymoe[(t * kg + s) * dim..][..dim];
                for i in 0..dim {
                    msum[i] += wt * row[i];
                }
            }
            let c1 = rms_norm_slice(&ysh[t * dim..(t + 1) * dim], Some(&p1), c.eps);
            let c2 = rms_norm_slice(&msum, Some(&p2), c.eps);
            let sum: Vec<f32> = c1.iter().zip(&c2).map(|(&a, &b)| a + b).collect();
            let comb = rms_norm_slice(&sum, Some(&pw), c.eps);
            for i in 0..dim {
                xv[t * dim + i] = (xv[t * dim + i] + comb[i]) * c.layer_scale;
            }
            if let Some(ref nw_v) = nw {
                let hn = rms_norm_slice(&xv[t * dim..(t + 1) * dim], Some(nw_v), c.eps);
                hnext[t * dim..(t + 1) * dim].copy_from_slice(&hn);
            }
        }
        self.upload(c.x, f32_bytes(&xv))?;
        if let Some((_, hv)) = c.next_norm {
            self.upload(hv, f32_bytes(&hnext))?;
        }
        Ok(())
    }

    fn g4_softcap(&mut self, x: View, n: usize, cap: f32) -> Result<()> {
        let mut xb = vec![0u8; n * 4];
        self.download(x, &mut xb)?;
        let mut xf: Vec<f32> = xb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        for v in &mut xf {
            *v = cap * (*v / cap).tanh();
        }
        self.upload(x, f32_bytes(&xf))
    }
}
