//! The vision encoder's kernels (`kernels/vision.ptx`) against their host
//! definitions (`decodrs_gpu::vision`): LayerNorm with bias, the bias add,
//! GELU and non-causal attention, on the Qwen3-VL ViT's shapes (width 1152,
//! 16 heads of 72) and awkward token counts.
use decodrs_gpu::host::Rng;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::vision;
use decodrs_gpu::Backend;

fn max_rel(a: &[f32], b: &[f32]) -> f32 {
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / scale
}

#[test]
fn layer_norm_bias_gelu() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(7);
    for &(rows, dim) in &[(1usize, 1152usize), (37, 1152), (300, 1152), (5, 64)] {
        // an offset so the mean matters
        let x: Vec<f32> = rng.normals(rows * dim, 3.0).iter().map(|v| v + 40.0).collect();
        let w = rng.normals(dim, 1.0);
        let b = rng.normals(dim, 1.0);
        let (bx, bw, bb) = (nv.alloc_f32(&x).unwrap(), nv.alloc_f32(&w).unwrap(), nv.alloc_f32(&b).unwrap());
        let by = nv.alloc(rows * dim * 4).unwrap();
        nv.layer_norm(bx.into(), by.into(), rows, dim, bw.into(), bb.into(), 1e-6).unwrap();
        let got = nv.download_f32(by.into(), rows * dim).unwrap();
        let mut want = x.clone();
        vision::layer_norm_rows(&mut want, dim, &w, &b, 1e-6);
        let e = max_rel(&got, &want);
        assert!(e < 2e-5, "layer_norm {rows}x{dim}: rel err {e}");

        nv.add_bias(bx.into(), bb.into(), by.into(), rows, dim).unwrap();
        let got = nv.download_f32(by.into(), rows * dim).unwrap();
        let want: Vec<f32> = x.iter().enumerate().map(|(i, v)| v + b[i % dim]).collect();
        assert_eq!(got, want, "add_bias {rows}x{dim}");

        let g = rng.normals(rows * dim, 3.0);
        let bg = nv.alloc_f32(&g).unwrap();
        nv.gelu(bg.into(), by.into(), rows * dim).unwrap();
        let got = nv.download_f32(by.into(), rows * dim).unwrap();
        for (i, (a, x)) in got.iter().zip(&g).enumerate() {
            let w = vision::gelu(*x);
            assert!((a - w).abs() <= 2e-6 * (1.0 + w.abs()), "gelu[{i}]({x}) = {a}, want {w}");
        }
        for buf in [bx, bw, bb, by, bg] {
            nv.free(buf).unwrap();
        }
    }
    // the tails: large |x|
    let g: Vec<f32> = (-60..=60).map(|i| i as f32 * 0.5).collect();
    let bg = nv.alloc_f32(&g).unwrap();
    nv.gelu(bg.into(), bg.into(), g.len()).unwrap();
    let got = nv.download_f32(bg.into(), g.len()).unwrap();
    for (a, x) in got.iter().zip(&g) {
        let w = vision::gelu(*x);
        assert!((a - w).abs() <= 2e-6 * (1.0 + w.abs()), "gelu({x}) = {a}, want {w}");
    }
}

#[test]
fn attention_full_d72() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    let mut rng = Rng(11);
    let (nh, hd) = (16usize, 72usize);
    for &n in &[1usize, 17, 31, 33, 63, 64, 65, 200, 513, 2304] {
        let w = n * nh * hd;
        let (q, k, v) = (rng.normals(w, 1.0), rng.normals(w, 1.0), rng.normals(w, 1.0));
        let (bq, bk, bv) = (nv.alloc_f32(&q).unwrap(), nv.alloc_f32(&k).unwrap(), nv.alloc_f32(&v).unwrap());
        let bo = nv.alloc(w * 4).unwrap();
        let scale = 1.0 / (hd as f32).sqrt();
        nv.attention_full(bq.into(), bk.into(), bv.into(), bo.into(), n, nh, hd, scale).unwrap();
        let got = nv.download_f32(bo.into(), w).unwrap();
        let mut want = vec![0f32; w];
        vision::attention_full_rows(&q, &k, &v, &mut want, n, nh, hd, scale);
        let e = max_rel(&got, &want);
        // the tensor-core kernel: two-part f16 (about 22 bits)
        assert!(e < 4e-3, "attention_full n={n}: rel err {e}");
        eprintln!("attention_full n={n}: max rel err {e:.2e}");
        for buf in [bq, bk, bv, bo] {
            nv.free(buf).unwrap();
        }
    }
}
