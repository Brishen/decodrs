//! Image preprocessing of the Qwen3-VL vision encoder, as llama.cpp's
//! `mtmd` does it (`mtmd-image.cpp`, `mtmd_image_preprocessor_dyn_size`):
//! decode to 8-bit RGB, pick the size (aspect ratio kept, both edges a
//! multiple of `patch_size * merge`, the pixel count between the token
//! limits), resize with the Pillow-compatible separable bicubic filter in
//! fixed point, then scale to `[0, 1]` and normalise with the model's mean
//! and standard deviation.

/// 8-bit RGB, rows top to bottom, `[height][width][3]`.
#[derive(Clone, Debug)]
pub struct Rgb8 {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

/// A preprocessed image: normalised f32, `[height][width][3]`.
#[derive(Clone, Debug)]
pub struct PreparedImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

/// Decode an encoded image (PNG, JPEG, WebP, GIF's first frame, BMP) to RGB.
pub fn decode(bytes: &[u8]) -> Result<Rgb8, String> {
    let img = image::load_from_memory(bytes).map_err(|e| format!("cannot decode the image: {e}"))?;
    let rgb = img.into_rgb8();
    let (width, height) = (rgb.width() as usize, rgb.height() as usize);
    Ok(Rgb8 { width, height, data: rgb.into_raw() })
}

/// llama.cpp's `img_tool::calc_size_preserved_ratio` without a longest
/// edge, with `round_half_even` (Qwen-VL: Python's `round`): the target
/// `(width, height)`.
pub fn target_size(width: usize, height: usize, align: usize, min_pixels: usize, max_pixels: usize) -> (usize, usize) {
    if width == 0 || height == 0 {
        return (0, 0);
    }
    let f = align as f32;
    let (w, h) = (width as f32, height as f32);
    // nearbyint under the default rounding mode: half to even
    let round_by = |x: f32| ((x / f).round_ties_even() as i64) as usize * align;
    let ceil_by = |x: f32| ((x / f).ceil() as i64) as usize * align;
    let floor_by = |x: f32| ((x / f).floor() as i64) as usize * align;
    let mut w_bar = align.max(round_by(w));
    let mut h_bar = align.max(round_by(h));
    if max_pixels > 0 && h_bar * w_bar > max_pixels {
        let beta = (h * w / max_pixels as f32).sqrt();
        h_bar = align.max(floor_by(h / beta));
        w_bar = align.max(floor_by(w / beta));
    } else if min_pixels > 0 && h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f32 / (h * w)).sqrt();
        h_bar = ceil_by(h * beta);
        w_bar = ceil_by(w * beta);
    }
    (w_bar, h_bar)
}

const PRECISION_BITS: u32 = 32 - 8 - 2;

/// Pillow's bicubic kernel (a = -0.5).
fn bicubic(x: f64) -> f64 {
    let x = x.abs();
    const A: f64 = -0.5;
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// Fixed-point filter coefficients of one dimension: `(ksize, bounds
/// [(first input, count)], weights [out][ksize])`.
fn coefficients(in_size: usize, out_size: usize) -> (usize, Vec<(usize, usize)>, Vec<i32>) {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut pre = vec![0f64; out_size * ksize];
    let mut bounds = Vec::with_capacity(out_size);
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize - xmin;
        let k = &mut pre[xx * ksize..][..ksize];
        let mut ww = 0.0;
        for x in 0..xmax {
            let w = bicubic((x as f64 + xmin as f64 - center + 0.5) * ss);
            k[x] = w;
            ww += w;
        }
        if ww != 0.0 {
            k[..xmax].iter_mut().for_each(|w| *w /= ww);
        }
        bounds.push((xmin, xmax));
    }
    let fxp = (1u64 << PRECISION_BITS) as f64;
    let weights = pre.iter().map(|&w| (w * fxp + if w < 0.0 { -0.5 } else { 0.5 }) as i32).collect();
    (ksize, bounds, weights)
}

fn clip8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// llama.cpp's `resize_pillow` with the bicubic filter: a horizontal pass,
/// then a vertical one, each skipped when that edge keeps its size.
pub fn resize_bicubic(src: &Rgb8, width: usize, height: usize) -> Rgb8 {
    let mut cur = src.clone();
    if width != cur.width {
        let (ksize, bounds, weights) = coefficients(cur.width, width);
        let mut out = vec![0u8; width * cur.height * 3];
        for yy in 0..cur.height {
            let row = &cur.data[yy * cur.width * 3..][..cur.width * 3];
            for (xx, &(xmin, xcnt)) in bounds.iter().enumerate() {
                let k = &weights[xx * ksize..][..ksize];
                let mut ss = [1i32 << (PRECISION_BITS - 1); 3];
                for (x, &w) in k.iter().take(xcnt).enumerate() {
                    let p = &row[(xmin + x) * 3..][..3];
                    for c in 0..3 {
                        ss[c] = ss[c].wrapping_add(p[c] as i32 * w);
                    }
                }
                for c in 0..3 {
                    out[(yy * width + xx) * 3 + c] = clip8(ss[c] >> PRECISION_BITS);
                }
            }
        }
        cur = Rgb8 { width, height: cur.height, data: out };
    }
    if height != cur.height {
        let (ksize, bounds, weights) = coefficients(cur.height, height);
        let row_elems = cur.width * 3;
        let mut out = vec![0u8; row_elems * height];
        let mut acc = vec![0i32; row_elems];
        for (yy, &(ymin, ycnt)) in bounds.iter().enumerate() {
            let k = &weights[yy * ksize..][..ksize];
            acc.fill(1 << (PRECISION_BITS - 1));
            for (y, &w) in k.iter().take(ycnt).enumerate() {
                let row = &cur.data[(ymin + y) * row_elems..][..row_elems];
                acc.iter_mut().zip(row).for_each(|(a, &p)| *a = a.wrapping_add(p as i32 * w));
            }
            out[yy * row_elems..][..row_elems].iter_mut().zip(&acc).for_each(|(o, &a)| *o = clip8(a >> PRECISION_BITS));
        }
        cur = Rgb8 { width: cur.width, height, data: out };
    }
    cur
}

/// Resize to `(width, height)` (bicubic) and normalise: `(v / 255 - mean) / std`.
pub fn prepare(img: &Rgb8, width: usize, height: usize, mean: [f32; 3], std: [f32; 3]) -> PreparedImage {
    let resized;
    let img = if (img.width, img.height) == (width, height) {
        img
    } else {
        resized = resize_bicubic(img, width, height);
        &resized
    };
    let data = img.data.chunks_exact(3).flat_map(|p| (0..3).map(move |c| (p[c] as f32 / 255.0 - mean[c]) / std[c])).collect();
    PreparedImage { width, height, data }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_as_llama_cpp() {
        // (input, target) as llama-server sized them (prompt token counts of
        // tests/fixtures/gliese27v): 32-pixel cells, 8..2116 tokens
        let t = |w, h| target_size(w, h, 32, 8 * 1024, 2116 * 1024);
        assert_eq!(t(768, 512), (768, 512));
        assert_eq!(t(448, 640), (448, 640));
        assert_eq!(t(500, 333), (512, 320));
        assert_eq!(t(64, 64), (96, 96));
        // too large: scaled down under the budget
        let (w, h) = t(4000, 3000);
        assert!(w * h <= 2116 * 1024 && w % 32 == 0 && h % 32 == 0, "{w}x{h}");
    }

    #[test]
    fn resize_keeps_a_flat_image_flat() {
        let src = Rgb8 { width: 50, height: 30, data: [10u8, 128, 250].repeat(50 * 30) };
        for (w, h) in [(96, 64), (20, 12), (50, 61)] {
            let r = resize_bicubic(&src, w, h);
            assert!(r.data.chunks_exact(3).all(|p| p == [10, 128, 250]), "{w}x{h}");
        }
    }
}
