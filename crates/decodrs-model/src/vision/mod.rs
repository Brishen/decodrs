//! The vision encoder of a qwen35 model (`mmproj` GGUF, `clip.projector_type
//! = qwen3vl_merger`): image -> embeddings in the language model's input
//! space, one per 2x2 block of 16-pixel patches. The specification is
//! llama.cpp's `tools/mtmd/models/qwen3vl.cpp` with the inputs of
//! `mtmd-subcontext.cpp`; written against [`Backend`], so the same code on
//! [`decodrs_gpu::cpu::CpuBackend`] is the plain-f32 reference.
//!
//! ```text
//! patches  p (merge order: 2x2 blocks in raster order, raster inside)   [n][3*16*16]
//! h = p (W0 + W1)^T + b_patch + pos(y, x)       W0, W1: the two temporal kernels
//!                                               pos: 48x48 table, bilinear (align corners)
//! for 27 blocks:
//!     t = LN1(h);  q, k, v = t Wq + bq, t Wk + bk, t Wv + bv     16 heads of 72
//!     q, k = rope2d(q), rope2d(k)              pairs (i, i+36): i < 18 by y, else by x
//!     h += attn(q, k, v) Wo + bo               every patch sees every patch
//!     h += gelu(LN2(h) Wup + bup) Wdown + bdown
//! e = gelu(LN_post(h) as [n/4][4*1152] W0 + b0) W2 + b2                 [n/4][5120]
//! ```
//!
//! In the language model, image token `i` of an `nx x ny` grid starting at
//! position `p0` has M-RoPE position `(t, y, x) = (p0, p0 + i / nx, p0 +
//! i % nx)`, and the text after it continues at `p0 + max(nx, ny)`.

pub mod image;

use std::path::Path;

use decodrs_gguf::{ggml_type, GgufFile, TensorInfo};
use decodrs_gpu::q3::{HMat, Q3Linear, Q3Mat, Qwen3Ops};
use decodrs_gpu::qmat::QFmt;
use decodrs_gpu::{Backend, Buf, DType, QLinear, QMat, View};

use crate::hparams::ModelError;
pub use image::{PreparedImage, Rgb8};

/// Hyper-parameters of the vision encoder (`clip.vision.*`).
#[derive(Clone, Debug)]
pub struct VisionHparams {
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub patch: usize,
    pub merge: usize,
    /// output width (the language model's `n_embd`)
    pub proj_dim: usize,
    pub eps: f32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// side of the learned position table (48)
    pub pos_side: usize,
    /// image token limits (llama.cpp's defaults: 8 and 46 * 46)
    pub min_tokens: usize,
    pub max_tokens: usize,
}

impl VisionHparams {
    fn from_gguf(g: &GgufFile) -> Result<Self, ModelError> {
        let u = |k: &str| g.meta_u32(k).map(|v| v as usize).ok_or_else(|| ModelError::Unsupported(format!("mmproj: missing {k}")));
        if g.meta_str("general.architecture") != Some("clip") || g.meta_bool("clip.has_vision_encoder") != Some(true) {
            return Err(ModelError::Unsupported("not a vision projector (clip) GGUF".into()));
        }
        match g.meta_str("clip.projector_type") {
            Some("qwen3vl_merger") => {}
            other => return Err(ModelError::Unsupported(format!("projector type {other:?} (only qwen3vl_merger)"))),
        }
        if let Some(decodrs_gguf::MetaArray::Bool(v)) = g.meta_array("clip.vision.is_deepstack_layers") {
            if v.iter().any(|b| *b) {
                return Err(ModelError::Unsupported("deepstack layers".into()));
            }
        }
        let arr3 = |k: &str| -> Result<[f32; 3], ModelError> {
            let v = g.meta_f32_array(k).ok_or_else(|| ModelError::Unsupported(format!("mmproj: missing {k}")))?;
            v.try_into().map_err(|_| ModelError::Unsupported(format!("mmproj: {k} is not 3 values")))
        };
        let hp = VisionHparams {
            n_embd: u("clip.vision.embedding_length")?,
            n_ff: u("clip.vision.feed_forward_length")?,
            n_layer: u("clip.vision.block_count")?,
            n_head: u("clip.vision.attention.head_count")?,
            patch: u("clip.vision.patch_size")?,
            merge: g.meta_u32("clip.vision.spatial_merge_size").map(|v| v as usize).unwrap_or(2),
            proj_dim: u("clip.vision.projection_dim")?,
            eps: g.meta_f32("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-6),
            mean: arr3("clip.vision.image_mean")?,
            std: arr3("clip.vision.image_std")?,
            pos_side: 0,
            min_tokens: 8,
            max_tokens: 46 * 46,
        };
        if hp.merge != 2 || hp.n_embd % hp.n_head != 0 || hp.n_embd / hp.n_head != 72 {
            return Err(ModelError::Unsupported(format!("vision geometry: merge {}, {} heads of width {}", hp.merge, hp.n_head, hp.n_embd)));
        }
        Ok(hp)
    }

    pub fn head_dim(&self) -> usize {
        self.n_embd / self.n_head
    }

    /// Pixels per image token edge (32).
    pub fn cell(&self) -> usize {
        self.patch * self.merge
    }

    /// The size an image of `width x height` is resized to.
    pub fn target_size(&self, width: usize, height: usize) -> (usize, usize) {
        let area = self.cell() * self.cell();
        image::target_size(width, height, self.cell(), self.min_tokens * area, self.max_tokens * area)
    }
}

/// An encoded image: `nx * ny` embeddings of `n_embd`, raster order.
#[derive(Clone, Debug)]
pub struct ImageEmbd {
    pub nx: usize,
    pub ny: usize,
    pub n_embd: usize,
    /// `[ny * nx][n_embd]`
    pub data: Vec<f32>,
}

impl ImageEmbd {
    pub fn n_tokens(&self) -> usize {
        self.nx * self.ny
    }
}

/// A weight matrix: block-quantised (int8 activations on a GPU) or 16-bit
/// (`Qwen3Ops::q3_linear`: activations rounded to the 16-bit type, f32
/// accumulation on the tensor cores, as llama.cpp's cuBLAS path).
#[derive(Clone, Copy)]
enum Mat {
    Q(QMat),
    Half(HMat),
}

impl Mat {
    fn apply<B: Backend + Qwen3Ops + ?Sized>(&self, be: &mut B, x: View, y: View, n: usize) -> decodrs_gpu::Result<()> {
        match self {
            Mat::Q(m) => be.linear_q(m, x, y, n),
            Mat::Half(h) => be.q3_linear(&Q3Linear { w: &Q3Mat::Half(*h), x, n_rows: n, norm: None, eps: 0.0, add: false, y, tmp: y, y_carried: false, x_carried: false }),
        }
    }
}

/// The device dtype of a 16-bit GGUF type (kept as it is), `None` for others.
fn half_dtype(t: u32) -> Option<DType> {
    match t {
        ggml_type::F16 => Some(DType::F16),
        ggml_type::BF16 => Some(DType::BF16),
        _ => None,
    }
}

/// f32 values as f16 bytes.
fn f16_bytes(w: &[f32]) -> Vec<u8> {
    w.iter().flat_map(|v| decodrs_gpu::host::f32_to_f16(*v).to_le_bytes()).collect()
}

struct Layer {
    ln1: (View, View),
    ln2: (View, View),
    /// q, k, v (rows of `attn_qkv`) and their biases
    qkv: [Mat; 3],
    qkv_b: [View; 3],
    out: Mat,
    out_b: View,
    up: Mat,
    up_b: View,
    /// `[n_embd][n_ff_pad]` (columns past `n_ff` zero)
    down: Mat,
    down_b: View,
}

/// The vision encoder on a backend.
pub struct VisionModel<B: Backend + Qwen3Ops> {
    be: B,
    hp: VisionHparams,
    /// `[n_embd][3*patch*patch]` f32: the two temporal kernels summed
    patch_w: View,
    patch_b: View,
    /// `[pos_side * pos_side][n_embd]`, row = y * side + x
    pos: Vec<f32>,
    layers: Vec<Layer>,
    post_ln: (View, View),
    mm0: Mat,
    mm0_b: View,
    mm2: Mat,
    mm2_b: View,
    /// the FFN width padded to a multiple of 64 (zero rows / columns)
    n_ff_pad: usize,
    _bufs: Vec<Buf>,
}

fn vision_q8() -> bool {
    std::env::var("DECODRS_VISION_Q8").is_ok_and(|v| v == "1")
}

fn tensor<'a>(g: &'a GgufFile, name: &str) -> Result<&'a TensorInfo, ModelError> {
    g.tensor(name).ok_or_else(|| ModelError::MissingTensor(name.into()))
}

impl<B: Backend + Qwen3Ops> VisionModel<B> {
    pub fn load(path: impl AsRef<Path>, mut be: B) -> Result<Self, ModelError> {
        let g = GgufFile::open(path.as_ref())?;
        let mut hp = VisionHparams::from_gguf(&g)?;
        let dev = |e: decodrs_gpu::Error| ModelError::Device(e.to_string());
        let (e, ff) = (hp.n_embd, hp.n_ff);
        let n_ff_pad = ff.next_multiple_of(64);
        let mut bufs = Vec::new();
        // small f32 tensors: one buffer, views into it
        let mut small: Vec<f32> = Vec::new();
        let mut push = |g: &GgufFile, name: &str, len: usize, pad: usize| -> Result<usize, ModelError> {
            let t = tensor(g, name)?;
            let v = g.dequantize_f32(t)?;
            if v.len() != len {
                return Err(ModelError::Unsupported(format!("{name}: {} values, expected {len}", v.len())));
            }
            let off = small.len();
            small.extend_from_slice(&v);
            small.resize(off + pad.max(len), 0.0);
            Ok(off)
        };
        struct SmallL {
            ln1: (usize, usize),
            ln2: (usize, usize),
            qkv_b: usize,
            out_b: usize,
            up_b: usize,
            down_b: usize,
        }
        let mut sl = Vec::new();
        for il in 0..hp.n_layer {
            let n = |s: &str| format!("v.blk.{il}.{s}");
            sl.push(SmallL {
                ln1: (push(&g, &n("ln1.weight"), e, 0)?, push(&g, &n("ln1.bias"), e, 0)?),
                ln2: (push(&g, &n("ln2.weight"), e, 0)?, push(&g, &n("ln2.bias"), e, 0)?),
                qkv_b: push(&g, &n("attn_qkv.bias"), 3 * e, 0)?,
                out_b: push(&g, &n("attn_out.bias"), e, 0)?,
                up_b: push(&g, &n("ffn_up.bias"), ff, n_ff_pad)?,
                down_b: push(&g, &n("ffn_down.bias"), e, 0)?,
            });
        }
        let post = (push(&g, "v.post_ln.weight", e, 0)?, push(&g, "v.post_ln.bias", e, 0)?);
        let patch_b = push(&g, "v.patch_embd.bias", e, 0)?;
        let mm0_b = push(&g, "mm.0.bias", 4 * e, 0)?;
        let mm2_b = push(&g, "mm.2.bias", hp.proj_dim, 0)?;
        let sbuf = be.alloc_f32(&small).map_err(dev)?;
        bufs.push(sbuf);
        let sv = |off: usize| sbuf.at_f32(off);

        // patch embedding: both temporal kernels, [out][c][ky][kx] = rows x 768
        let kp = 3 * hp.patch * hp.patch;
        let w0 = g.dequantize_f32(tensor(&g, "v.patch_embd.weight")?)?;
        let w1 = g.dequantize_f32(tensor(&g, "v.patch_embd.weight.1")?)?;
        if w0.len() != e * kp || w1.len() != e * kp {
            return Err(ModelError::Unsupported("v.patch_embd.weight: unexpected shape".into()));
        }
        let w: Vec<f32> = w0.iter().zip(&w1).map(|(a, b)| a + b).collect();
        let pw = be.alloc_f32(&w).map_err(dev)?;
        bufs.push(pw);

        let pos = g.dequantize_f32(tensor(&g, "v.position_embd.weight")?)?;
        let side = ((pos.len() / e) as f64).sqrt() as usize;
        if side * side * e != pos.len() {
            return Err(ModelError::Unsupported("v.position_embd.weight is not a square grid".into()));
        }
        hp.pos_side = side;

        // The block-quantised matrices are dequantised to f16 and applied to
        // f32 activations: rounding the activations to 8 bits in front of
        // each product (the Q8_0 kernels) is amplified by the last blocks'
        // outlier features (token cosine 0.77 against f32 after 27 blocks,
        // 1.000000 this way) and moves the language model's logprobs twice
        // as far from llama.cpp's (tests/gliese27_vision.rs). Twice the
        // encode time; DECODRS_VISION_Q8=1 keeps the 8-bit path.
        let dense = !vision_q8();
        let q8 = |be: &mut B, name: &str, rows: usize, cols: usize, row0: usize, n: usize| -> Result<Mat, ModelError> {
            let t = tensor(&g, name)?;
            // a 16-bit matrix (a BF16 / F16 mmproj) as it is
            if let Some(dt) = half_dtype(t.ggml_type) {
                if t.dims != [cols as u64, rows as u64] {
                    return Err(ModelError::Unsupported(format!("{name}: dims {:?}, expected [{cols}, {rows}]", t.dims)));
                }
                let bytes = &g.tensor_bytes(t)[row0 * cols * 2..(row0 + n) * cols * 2];
                return be.q3_load_half(dt, &[bytes], cols, false).map(Mat::Half).map_err(dev);
            }
            let fmt = QFmt::from_ggml(t.ggml_type).ok_or_else(|| ModelError::Unsupported(format!("{name}: type {}", decodrs_gguf::type_name(t.ggml_type))))?;
            if t.dims != [cols as u64, rows as u64] {
                return Err(ModelError::Unsupported(format!("{name}: dims {:?}, expected [{cols}, {rows}]", t.dims)));
            }
            let rb = fmt.mat_bytes(1, cols, 1);
            let bytes = &g.tensor_bytes(t)[row0 * rb..(row0 + n) * rb];
            if dense {
                let w = g.dequantize_rows_f32(t, row0, n)?;
                return be.q3_load_half(DType::F16, &[&f16_bytes(&w)], cols, false).map(Mat::Half).map_err(dev);
            }
            be.load_qmat(fmt, bytes, n, cols, 1, None).map(Mat::Q).map_err(dev)
        };
        let mut layers = Vec::with_capacity(hp.n_layer);
        for (il, s) in sl.iter().enumerate() {
            let n = |s: &str| format!("v.blk.{il}.{s}");
            let qkv = [q8(&mut be, &n("attn_qkv.weight"), 3 * e, e, 0, e)?, q8(&mut be, &n("attn_qkv.weight"), 3 * e, e, e, e)?, q8(&mut be, &n("attn_qkv.weight"), 3 * e, e, 2 * e, e)?];
            let out = q8(&mut be, &n("attn_out.weight"), e, e, 0, e)?;
            // ffn_up padded with zero rows to n_ff_pad
            let up = {
                let name = n("ffn_up.weight");
                let t = tensor(&g, &name)?;
                if t.dims != [e as u64, ff as u64] {
                    return Err(ModelError::Unsupported(format!("{name}: dims {:?}", t.dims)));
                }
                let fmt = QFmt::from_ggml(t.ggml_type);
                if let Some(dt) = half_dtype(t.ggml_type) {
                    let mut bytes = g.tensor_bytes(t).to_vec();
                    bytes.resize(n_ff_pad * e * 2, 0);
                    Mat::Half(be.q3_load_half(dt, &[&bytes], e, false).map_err(dev)?)
                } else if fmt.is_none() {
                    return Err(ModelError::Unsupported(format!("{name}: type {}", decodrs_gguf::type_name(t.ggml_type))));
                } else if dense {
                    let mut w = g.dequantize_f32(t)?;
                    w.resize(n_ff_pad * e, 0.0);
                    Mat::Half(be.q3_load_half(DType::F16, &[&f16_bytes(&w)], e, false).map_err(dev)?)
                } else {
                    let fmt = fmt.unwrap();
                    let mut bytes = g.tensor_bytes(t).to_vec();
                    bytes.resize(fmt.mat_bytes(n_ff_pad, e, 1), 0);
                    Mat::Q(be.load_qmat(fmt, &bytes, n_ff_pad, e, 1, None).map_err(dev)?)
                }
            };
            // ffn_down: 16-bit, columns padded to n_ff_pad
            let down = {
                let name = n("ffn_down.weight");
                let t = tensor(&g, &name)?;
                if t.dims != [ff as u64, e as u64] {
                    return Err(ModelError::Unsupported(format!("{name}: dims {:?}", t.dims)));
                }
                let (dt, src): (DType, std::borrow::Cow<[u8]>) = match half_dtype(t.ggml_type) {
                    Some(dt) => (dt, g.tensor_bytes(t).into()),
                    None => (DType::F16, f16_bytes(&g.dequantize_f32(t)?).into()),
                };
                let mut bytes = vec![0u8; e * n_ff_pad * 2];
                for r in 0..e {
                    bytes[r * n_ff_pad * 2..][..ff * 2].copy_from_slice(&src[r * ff * 2..][..ff * 2]);
                }
                Mat::Half(be.q3_load_half(dt, &[&bytes], n_ff_pad, false).map_err(dev)?)
            };
            layers.push(Layer {
                ln1: (sv(s.ln1.0), sv(s.ln1.1)),
                ln2: (sv(s.ln2.0), sv(s.ln2.1)),
                qkv,
                qkv_b: [sv(s.qkv_b), sv(s.qkv_b + e), sv(s.qkv_b + 2 * e)],
                out,
                out_b: sv(s.out_b),
                up,
                up_b: sv(s.up_b),
                down,
                down_b: sv(s.down_b),
            });
        }
        let mm0 = q8(&mut be, "mm.0.weight", 4 * e, 4 * e, 0, 4 * e)?;
        let mm2 = q8(&mut be, "mm.2.weight", hp.proj_dim, 4 * e, 0, hp.proj_dim)?;

        Ok(VisionModel {
            be,
            hp,
            patch_w: pw.into(),
            patch_b: sv(patch_b),
            pos,
            layers,
            post_ln: (sv(post.0), sv(post.1)),
            mm0,
            mm0_b: sv(mm0_b),
            mm2,
            mm2_b: sv(mm2_b),
            n_ff_pad,
            _bufs: bufs,
        })
    }

    pub fn hparams(&self) -> &VisionHparams {
        &self.hp
    }

    pub fn hparams_mut(&mut self) -> &mut VisionHparams {
        &mut self.hp
    }

    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.be
    }

    /// Decode and preprocess an encoded image (PNG, JPEG, ...).
    pub fn prepare(&self, bytes: &[u8]) -> Result<PreparedImage, String> {
        let img = image::decode(bytes)?;
        Ok(self.prepare_rgb(&img))
    }

    pub fn prepare_rgb(&self, img: &Rgb8) -> PreparedImage {
        let (w, h) = self.hp.target_size(img.width, img.height);
        image::prepare(img, w, h, self.hp.mean, self.hp.std)
    }

    /// Encode a preprocessed image.
    pub fn encode(&mut self, img: &PreparedImage) -> Result<ImageEmbd, String> {
        self.encode_dev(img, None).map_err(|e| e.to_string())
    }

    /// For checks: the residual stream `[n_patches][n_embd]` (merge order)
    /// after the first `n_layers` blocks.
    pub fn hidden_after(&mut self, img: &PreparedImage, n_layers: usize) -> Result<Vec<f32>, String> {
        self.encode_dev(img, Some(n_layers)).map(|e| e.data).map_err(|e| e.to_string())
    }

    fn encode_dev(&mut self, img: &PreparedImage, stop: Option<usize>) -> decodrs_gpu::Result<ImageEmbd> {
        let hp = &self.hp;
        let (ps, cell) = (hp.patch, hp.cell());
        if img.width % cell != 0 || img.height % cell != 0 || img.width == 0 || img.height == 0 {
            return Err(decodrs_gpu::Error::Shape(format!("image {}x{} is not a whole number of {cell}-pixel cells", img.width, img.height)));
        }
        let (px, py) = (img.width / ps, img.height / ps);
        let n = px * py;
        let (e, nh, hd, ffp) = (hp.n_embd, hp.n_head, hp.head_dim(), self.n_ff_pad);
        let kp = 3 * ps * ps;
        // patch order: merge blocks in raster order, 2x2 raster inside
        let order: Vec<(usize, usize)> = (0..py / 2).flat_map(|ty| (0..px / 2).flat_map(move |tx| (0..4).map(move |k| (2 * ty + k / 2, 2 * tx + k % 2)))).collect();
        // ---- host inputs: patches, position embeddings, rope table
        let mut patches = vec![0f32; n * kp];
        for (i, &(y, x)) in order.iter().enumerate() {
            let p = &mut patches[i * kp..][..kp];
            for c in 0..3 {
                for ky in 0..ps {
                    for kx in 0..ps {
                        p[c * ps * ps + ky * ps + kx] = img.data[((y * ps + ky) * img.width + x * ps + kx) * 3 + c];
                    }
                }
            }
        }
        let pos_grid = interp_pos(&self.pos, hp.pos_side, e, px, py);
        let mut pos = vec![0f32; n * e];
        for (i, &(y, x)) in order.iter().enumerate() {
            pos[i * e..][..e].copy_from_slice(&pos_grid[(y * px + x) * e..][..e]);
        }
        let cs = rope_table(&order, hd);

        let be = &mut self.be;
        let mut tmp = Vec::new();
        let mut alloc = |be: &mut B, floats: usize| -> decodrs_gpu::Result<View> {
            let b = be.alloc(floats * 4)?;
            tmp.push(b);
            Ok(b.into())
        };
        let r = (|| -> decodrs_gpu::Result<ImageEmbd> {
            let xin = alloc(be, n * kp)?;
            be.upload_f32(xin, &patches)?;
            let h = alloc(be, n * e)?;
            let t = alloc(be, n * e)?;
            let t2 = alloc(be, n * e)?;
            let qkv = [alloc(be, n * e)?, alloc(be, n * e)?, alloc(be, n * e)?];
            let u = alloc(be, n * ffp)?;
            let pe = alloc(be, n * e)?;
            let csv = alloc(be, cs.len())?;
            be.upload_f32(pe, &pos)?;
            be.upload_f32(csv, &cs)?;
            be.linear_dense(self.patch_w, DType::F32, e, kp, xin, h, n)?;
            be.add_bias(h, self.patch_b, h, n, e)?;
            be.add(h, pe, h, n * e)?;
            let scale = 1.0 / (hd as f32).sqrt();
            for (il, l) in self.layers.iter().enumerate() {
                if stop == Some(il) {
                    return Ok(ImageEmbd { nx: px / 2, ny: py / 2, n_embd: e, data: be.download_f32(h, n * e)? });
                }
                be.layer_norm(h, t, n, e, l.ln1.0, l.ln1.1, hp.eps)?;
                match l.qkv {
                    [Mat::Q(a), Mat::Q(b), Mat::Q(c)] => be.linear_q_many(&[QLinear { w: a, x: t, y: qkv[0] }, QLinear { w: b, x: t, y: qkv[1] }, QLinear { w: c, x: t, y: qkv[2] }], n)?,
                    m => {
                        for i in 0..3 {
                            m[i].apply(be, t, qkv[i], n)?;
                        }
                    }
                }
                for i in 0..3 {
                    be.add_bias(qkv[i], l.qkv_b[i], qkv[i], n, e)?;
                }
                be.rope(qkv[0], csv, n, nh, hd, hd)?;
                be.rope(qkv[1], csv, n, nh, hd, hd)?;
                be.attention_full(qkv[0], qkv[1], qkv[2], t, n, nh, hd, scale)?;
                l.out.apply(be, t, t2, n)?;
                be.add_bias(t2, l.out_b, t2, n, e)?;
                be.add(h, t2, h, n * e)?;
                be.layer_norm(h, t, n, e, l.ln2.0, l.ln2.1, hp.eps)?;
                l.up.apply(be, t, u, n)?;
                be.add_bias(u, l.up_b, u, n, ffp)?;
                be.gelu(u, u, n * ffp)?;
                l.down.apply(be, u, t2, n)?;
                be.add_bias(t2, l.down_b, t2, n, e)?;
                be.add(h, t2, h, n * e)?;
            }
            be.layer_norm(h, t, n, e, self.post_ln.0, self.post_ln.1, hp.eps)?;
            // merger: four consecutive patches are one token, [n/4][4e]
            let m = n / 4;
            let m1 = u; // n * ffp >= m * 4e
            self.mm0.apply(be, t, m1, m)?;
            be.add_bias(m1, self.mm0_b, m1, m, 4 * e)?;
            be.gelu(m1, m1, m * 4 * e)?;
            let out = alloc(be, m * hp.proj_dim)?;
            self.mm2.apply(be, m1, out, m)?;
            be.add_bias(out, self.mm2_b, out, m, hp.proj_dim)?;
            let data = be.download_f32(out, m * hp.proj_dim)?;
            Ok(ImageEmbd { nx: px / 2, ny: py / 2, n_embd: hp.proj_dim, data })
        })();
        for b in tmp {
            self.be.free(b).ok();
        }
        r
    }
}

/// The learned `side x side` position table resized to `px x py` (ggml
/// `interpolate`, bilinear, align corners): `[py][px][e]`.
fn interp_pos(pos: &[f32], side: usize, e: usize, px: usize, py: usize) -> Vec<f32> {
    if px == side && py == side {
        return pos.to_vec();
    }
    let sf = |out: usize, inp: usize| if out > 1 && inp > 1 { (out - 1) as f32 / (inp - 1) as f32 } else { out as f32 / inp as f32 };
    let (sf0, sf1) = (sf(px, side), sf(py, side));
    let mut out = vec![0f32; px * py * e];
    for i1 in 0..py {
        let y = i1 as f32 / sf1;
        let y0 = (y.floor() as i64).clamp(0, side as i64 - 1) as usize;
        let y1 = (y.floor() as i64 + 1).clamp(0, side as i64 - 1) as usize;
        let dy = (y - y0 as f32).clamp(0.0, 1.0);
        for i0 in 0..px {
            let x = i0 as f32 / sf0;
            let x0 = (x.floor() as i64).clamp(0, side as i64 - 1) as usize;
            let x1 = (x.floor() as i64 + 1).clamp(0, side as i64 - 1) as usize;
            let dx = (x - x0 as f32).clamp(0.0, 1.0);
            let (a, b, c, d) = (&pos[(y0 * side + x0) * e..], &pos[(y0 * side + x1) * e..], &pos[(y1 * side + x0) * e..], &pos[(y1 * side + x1) * e..]);
            let o = &mut out[(i1 * px + i0) * e..][..e];
            for k in 0..e {
                o[k] = a[k] * (1.0 - dx) * (1.0 - dy) + b[k] * dx * (1.0 - dy) + c[k] * (1.0 - dx) * dy + d[k] * dx * dy;
            }
        }
    }
    out
}

/// The vision 2D RoPE table, `[n][hd/2][cos, sin]` for the patches at
/// `order` (`(y, x)`): ggml's `rope_multi` in vision mode with sections
/// `[hd/4; 4]` and positions `(y, x, y, x)`: pair `i < hd/4` turns by
/// `y * s^i`, pair `hd/4 + j` by `x * s^j`, `s = 10000^(-2/(hd/2))` (the
/// angles by repeated f32 multiplication, as ggml computes them).
fn rope_table(order: &[(usize, usize)], hd: usize) -> Vec<f32> {
    let half = hd / 2;
    let sect = hd / 4;
    let s = 10000f32.powf(-2.0 / half as f32);
    let mut out = Vec::with_capacity(order.len() * hd);
    for &(y, x) in order {
        let (mut tt, mut th) = (y as f32, x as f32);
        for i in 0..half {
            if i == sect {
                th = x as f32;
            }
            let theta = if i < sect { tt } else { th };
            out.push(theta.cos());
            out.push(theta.sin());
            tt *= s;
            th *= s;
        }
    }
    out
}
