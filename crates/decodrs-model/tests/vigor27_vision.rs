//! The Qwen3-VL vision encoder (`decodrs_model::vision`) of
//! `VIGOR-27B.mmproj-bf16.gguf` (BF16 matrices, kept 16-bit): the GPU
//! against the plain-f32 reference (the same code on `CpuBackend`), and the
//! whole image path against llama-server (`fixtures/vigor27v/reference.json`,
//! captured with `tools/capture_qwen35_fixtures.py --no-think` on the
//! `gliese27v` images with the classifier prompt in `fixtures/vigor27v/system.txt`,
//! the same mmproj and default image limits), plain and with the MTP head
//! drafting ([`MtpSpec`]). Skipped unless `DECODRS_VIGOR27` is set (the
//! mmproj is found beside the model).
//!
//! ```text
//! DECODRS_VIGOR27=~/models/vigor-27b/VIGOR-27B.Q5_K_M.gguf \
//!     cargo test --release -p decodrs-model --test vigor27_vision -- --nocapture --test-threads 1
//! ```

use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::nv::NvBackend;
use decodrs_model::vision::VisionModel;

fn mmproj() -> Option<String> {
    let p = std::env::var("DECODRS_VIGOR27").ok()?;
    Some(p.replace(".Q5_K_M.gguf", ".mmproj-bf16.gguf"))
}

fn fixture(name: &str) -> Vec<u8> {
    // the images are the Gliese fixtures'; the reference is VIGOR's own
    let dir = if name.ends_with(".png") { "gliese27v" } else { "vigor27v" };
    std::fs::read(format!("{}/tests/fixtures/{dir}/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        ab += *x as f64 * *y as f64;
        aa += *x as f64 * *x as f64;
        bb += *y as f64 * *y as f64;
    }
    ab / (aa.sqrt() * bb.sqrt())
}

/// Token-wise cosine similarity and relative error of the GPU encoder
/// against the f32 reference: the GPU keeps the weights' BF16 values and
/// rounds the activations to 16 bits in front of each product, f32 accumulation.
#[test]
fn encoder_gpu_vs_cpu() {
    let Some(p) = mmproj() else { return eprintln!("DECODRS_VIGOR27 not set; skipping") };
    let mut cpu = VisionModel::load(&p, CpuBackend::new()).expect("load on cpu");
    let mut gpu = VisionModel::load(&p, NvBackend::new().expect("device")).expect("load on gpu");
    for name in ["img_64x64.png"] {
        let img = gpu.prepare(&fixture(name)).unwrap();
        let t0 = std::time::Instant::now();
        let want = cpu.encode(&img).unwrap();
        let t_cpu = t0.elapsed().as_secs_f64();
        let got = gpu.encode(&img).unwrap();
        assert_eq!((got.nx, got.ny, got.n_embd), (want.nx, want.ny, want.n_embd));
        let e = want.n_embd;
        let mut worst = 1f64;
        for t in 0..got.n_tokens() {
            worst = worst.min(cosine(&got.data[t * e..][..e], &want.data[t * e..][..e]));
        }
        let scale = want.data.iter().fold(0f32, |m, v| m.max(v.abs()));
        let max_abs = got.data.iter().zip(&want.data).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("{name}: {}x{} tokens, worst token cosine {worst:.6}, max |d| {max_abs:.4} (max |v| {scale:.2}); cpu {t_cpu:.1} s", got.nx, got.ny);
        assert!(worst > 0.999, "{name}: token cosine {worst}");
    }
}

#[test]
fn encoder_gpu_speed() {
    let Some(p) = mmproj() else { return };
    let mut gpu = VisionModel::load(&p, NvBackend::new().expect("device")).expect("load on gpu");
    for name in ["img_768x512.png", "img_448x640.png"] {
        let img = gpu.prepare(&fixture(name)).unwrap();
        gpu.encode(&img).unwrap();
        let t0 = std::time::Instant::now();
        let out = gpu.encode(&img).unwrap();
        eprintln!("{name}: {} tokens in {:.1} ms", out.n_tokens(), t0.elapsed().as_secs_f64() * 1e3);
        assert!(out.data.iter().all(|v| v.is_finite()));
    }
}

#[path = "common/qwen3_fx.rs"]
#[allow(dead_code)]
mod fx;
mod common;

/// See [`image_prompts_vs_llama_server`].
const IMG_SCALE: f64 = 3.0;

/// The whole image path against llama-server: the rendered prompt split at
/// its media marker, `<|vision_start|>` image `<|vision_end|>` as mtmd
/// tokenizes it, the image encoded and evaluated; then the next-token top-20
/// and the 64-token greedy continuation (equal, or diverging only at a
/// reference near-tie).
///
/// Tolerance: [`IMG_SCALE`] times the text gates'. An image prompt is far
/// more sensitive to the encoder's arithmetic than a text prompt to the
/// language model's: llama-server against itself with only the encoder moved
/// from CUDA to the CPU (`--no-mmproj-offload`) differs by up to 0.51 (head
/// max) and 0.17 (mean) on these four images, and its greedy captions part
/// after 11 to 64 tokens. The gate is about 1.5 times that spread.
#[test]
fn image_prompts_vs_llama_server() {
    use decodrs_api::Forward;
    let Some(path) = std::env::var("DECODRS_VIGOR27").ok() else { return };
    let g = decodrs_gguf::GgufFile::open(std::path::Path::new(&path)).unwrap();
    let tok = decodrs_tok::Tokenizer::new(common::vocab_from_gguf(&g)).unwrap();
    drop(g);
    let by_bytes: std::collections::HashMap<Vec<u8>, u32> = (0..tok.n_vocab() as u32).map(|i| (tok.token_bytes(i).to_vec(), i)).collect();
    let mut vis = VisionModel::load(mmproj().unwrap(), NvBackend::new().unwrap()).unwrap();
    let mut m = decodrs_model::GpuModel::load(&path, NvBackend::new().unwrap(), 4096).unwrap();
    let fx_all: serde_json::Value = serde_json::from_slice(&fixture("reference.json")).unwrap();
    for (name, c) in fx_all["cases"].as_object().unwrap() {
        let rendered = c["prompt_rendered"].as_str().unwrap();
        let a = rendered.find("<__media_").unwrap();
        let b = a + rendered[a..].find("__>").unwrap() + 3;
        let before = tok.encode(&format!("{}<|vision_start|>", &rendered[..a]), true);
        let after = tok.encode(&format!("<|vision_end|>{}", &rendered[b..]), true);
        let img = vis.prepare(&fixture(name)).unwrap();
        let t0 = std::time::Instant::now();
        let embd = vis.encode(&img).unwrap();
        let t_enc = t0.elapsed().as_secs_f64();
        let n_img = embd.n_tokens();
        assert_eq!(before.len() + n_img + after.len(), c["prompt_tokens"].as_u64().unwrap() as usize, "{name}: prompt token count");
        let ids: Vec<u32> = (0..n_img as u32).map(|i| 0x8000_0000 | i).collect();
        m.reset();
        m.eval(&before).unwrap();
        m.eval_image(&embd, &ids, false).unwrap();
        let mut logits = m.eval(&after).unwrap();
        let top: Vec<(u32, f64)> = c["top20"].as_array().unwrap().iter().map(|t| {
            let bytes: Vec<u8> = t[2].as_array().unwrap().iter().map(|b| b.as_u64().unwrap() as u8).collect();
            (by_bytes[&bytes], t[1].as_f64().unwrap())
        }).collect();
        fx::check_top(&format!("{name} ({n_img} image tokens, encoded in {:.0} ms)", t_enc * 1e3), &logits, &top, IMG_SCALE);
        // greedy
        let gen = c["gen"].as_array().unwrap();
        let mut same = 0;
        for (i, gtok) in gen.iter().enumerate() {
            let want = by_bytes.get(gtok[0].as_str().unwrap().as_bytes()).copied();
            let mine = fx::argmax(&logits);
            if Some(mine) != want {
                let t2 = gtok[2].as_array().unwrap();
                let gap = t2[0][1].as_f64().unwrap() - t2[1][1].as_f64().unwrap();
                eprintln!("{name}: diverges at {i}: mine {:?}, reference {:?} (reference top-2 gap {gap:.4})", String::from_utf8_lossy(tok.token_bytes(mine)), gtok[0].as_str().unwrap());
                assert!(gap < fx::TIE * IMG_SCALE, "{name}: diverged at {i} where the reference was sure (gap {gap})");
                break;
            }
            same += 1;
            logits = m.eval(&[mine]).unwrap();
        }
        eprintln!("{name}: {same}/{} greedy tokens equal", gen.len());
    }
}


/// The image prompts again, decoded greedily through the `Forward` draft
/// calls with the MTP head drafting (its rows of the image positions come
/// from the image embeddings, as llama-server's): the 64-token answer equal
/// to the reference, or diverging only at a reference near-tie.
#[test]
fn image_prompts_mtp() {
    use decodrs_api::{Forward, Logits};
    let Some(path) = std::env::var("DECODRS_VIGOR27").ok() else { return };
    let g = decodrs_gguf::GgufFile::open(std::path::Path::new(&path)).unwrap();
    let tok = decodrs_tok::Tokenizer::new(common::vocab_from_gguf(&g)).unwrap();
    drop(g);
    let by_bytes: std::collections::HashMap<Vec<u8>, u32> = (0..tok.n_vocab() as u32).map(|i| (tok.token_bytes(i).to_vec(), i)).collect();
    let mut vis = VisionModel::load(mmproj().unwrap(), NvBackend::new().unwrap()).unwrap();
    let m = decodrs_model::GpuModel::load(&path, NvBackend::new().unwrap(), 4096).unwrap();
    let mut f = decodrs_model::MtpSpec::new(m, 8).unwrap();
    let dense = |l: Logits| match l {
        Logits::Dense(v) => v,
        Logits::Sparse(_) => unreachable!(),
    };
    let fx_all: serde_json::Value = serde_json::from_slice(&fixture("reference.json")).unwrap();
    for (name, c) in fx_all["cases"].as_object().unwrap() {
        let rendered = c["prompt_rendered"].as_str().unwrap();
        let a = rendered.find("<__media_").unwrap();
        let b = a + rendered[a..].find("__>").unwrap() + 3;
        let before = tok.encode(&format!("{}<|vision_start|>", &rendered[..a]), true);
        let after = tok.encode(&format!("<|vision_end|>{}", &rendered[b..]), true);
        let embd = vis.encode(&vis.prepare(&fixture(name)).unwrap()).unwrap();
        let ids: Vec<u32> = (0..embd.n_tokens() as u32).map(|i| 0x8000_0000 | i).collect();
        f.reset();
        f.eval(&before).unwrap();
        f.eval_image_rows(&embd, 0, &ids, false).unwrap();
        let mut logits = f.eval(&after).unwrap();
        let want: Vec<(Option<u32>, f64)> = c["gen"].as_array().unwrap().iter().map(|g| {
            let t2 = g[2].as_array().unwrap();
            (by_bytes.get(g[0].as_str().unwrap().as_bytes()).copied(), t2[0][1].as_f64().unwrap() - t2[1][1].as_f64().unwrap())
        }).collect();
        let (mut out, mut drafted, mut accepted) = (Vec::new(), 0, 0);
        let mut sampled = None;
        while out.len() < want.len() {
            let t = sampled.take().unwrap_or_else(|| fx::argmax(&logits));
            out.push(t);
            if out.len() == want.len() {
                break;
            }
            let drafts = f.draft_n(t, 8).unwrap();
            if drafts.is_empty() {
                logits = f.eval(&[t]).unwrap();
                continue;
            }
            drafted += drafts.len();
            logits = dense(f.eval_drafts_k(t, &drafts, 0).unwrap());
            for &d in &drafts {
                let next = fx::argmax(&logits);
                if next != d || out.len() + 1 == want.len() {
                    f.reject_draft();
                    sampled = Some(next);
                    break;
                }
                logits = dense(f.accept_draft_k(0).unwrap());
                accepted += 1;
                out.push(next);
            }
        }
        let same = out.iter().zip(&want).take_while(|(m, w)| Some(**m) == w.0).count();
        if same < want.len() {
            let gap = want[same].1;
            eprintln!("{name}: diverges at {same} (reference top-2 gap {gap:.4})");
            assert!(gap < fx::TIE * IMG_SCALE, "{name}: diverged at {same} where the reference was sure (gap {gap})");
        }
        eprintln!("{name}: {same}/{} greedy tokens equal with drafts; {accepted}/{drafted} drafts accepted", want.len());
        assert!(accepted * 3 > drafted, "{name}: the head guesses badly after an image ({accepted}/{drafted})");
    }
}
