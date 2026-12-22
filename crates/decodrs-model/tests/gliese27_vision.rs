//! The Qwen3-VL vision encoder (`decodrs_model::vision`) of
//! `Gliese-Qwen3.5-27B-Abliterated-Caption.mmproj-Q8_0.gguf`: the GPU
//! against the plain-f32 reference (the same code on `CpuBackend`), and the
//! whole image path against llama-server (`fixtures/gliese27v/`, captured
//! with the same mmproj and default image limits). Skipped unless
//! `DECODRS_GLIESE27` is set (the mmproj is found beside the model).
//!
//! ```text
//! DECODRS_GLIESE27=~/models/gliese-qwen3.5-27b/Gliese-Qwen3.5-27B-Abliterated-Caption.Q5_K_M.gguf \
//!     cargo test --release -p decodrs-model --test gliese27_vision -- --nocapture --test-threads 1
//! ```

use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::nv::NvBackend;
use decodrs_model::vision::VisionModel;

fn mmproj() -> Option<String> {
    let p = std::env::var("DECODRS_GLIESE27").ok()?;
    Some(p.replace(".Q5_K_M.gguf", ".mmproj-Q8_0.gguf"))
}

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("{}/tests/fixtures/gliese27v/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap()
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
/// against the f32 reference: the GPU rounds the weights (Q8_0 values) and
/// the activations to f16 in front of each product, f32 accumulation.
#[test]
fn encoder_gpu_vs_cpu() {
    let Some(p) = mmproj() else { return eprintln!("DECODRS_GLIESE27 not set; skipping") };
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
    let Some(path) = std::env::var("DECODRS_GLIESE27").ok() else { return };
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

/// The scheduler's side of a batch: pages handed out in order.
struct Host {
    next_page: u32,
    pages: std::collections::HashMap<u32, Vec<u32>>,
    pos: std::collections::HashMap<u32, usize>,
}

impl Host {
    fn pass(&mut self, m: &mut decodrs_model::GpuModel<NvBackend>, b: &mut decodrs_model::Batch, rows: &[(u32, Vec<u32>, bool)]) -> Vec<Vec<f32>> {
        const PR: usize = 256;
        for (seq, t, _) in rows {
            let need = (self.pos[seq] + t.len()).div_ceil(PR);
            let pg = self.pages.get_mut(seq).unwrap();
            while pg.len() < need {
                self.next_page += 1;
                pg.push(self.next_page);
            }
        }
        let entries: Vec<decodrs_model::BatchEntry> = rows.iter().map(|(seq, t, d)| decodrs_model::BatchEntry { seq: *seq, pos: self.pos[seq], tokens: t, pages: &self.pages[seq], decode: *d, logits: Some(0) }).collect();
        let out = m.batch_eval(b, &entries).unwrap();
        for (seq, t, _) in rows {
            *self.pos.get_mut(seq).unwrap() += t.len();
        }
        out.into_iter().map(|l| match l.unwrap() { decodrs_api::Logits::Dense(v) => v, _ => unreachable!() }).collect()
    }
}

/// The multi-sequence pass (`-np > 1`) with images: two image prompts and a
/// text prompt prefilled side by side in passes of 128 rows (so the larger
/// image is cut across passes), each against the llama-server top-20; then
/// the two captions decoded side by side, one row each per pass (greedy,
/// as in `image_prompts_vs_llama_server`); and a fork from a checkpoint
/// taken after an image prompt continues as the original.
#[test]
fn batch_with_images() {
    use decodrs_model::media::ImageStore;
    use decodrs_model::{BatchOptions, GpuModel, GpuOptions, MediaTokens};
    use std::collections::HashMap;
    let Some(path) = std::env::var("DECODRS_GLIESE27").ok() else { return };
    let g = decodrs_gguf::GgufFile::open(std::path::Path::new(&path)).unwrap();
    let tok = decodrs_tok::Tokenizer::new(common::vocab_from_gguf(&g)).unwrap();
    drop(g);
    let by_bytes: HashMap<Vec<u8>, u32> = (0..tok.n_vocab() as u32).map(|i| (tok.token_bytes(i).to_vec(), i)).collect();
    let one = |s: &str| tok.encode(s, true)[0];
    let toks = MediaTokens { begin: one("<|vision_start|>"), end: one("<|vision_end|>"), pad: one("<|image_pad|>") };
    let store = ImageStore::new(vec![Box::new(VisionModel::load(mmproj().unwrap(), NvBackend::new().unwrap()).unwrap())], toks, 16);
    let mut m = GpuModel::load_with(&path, NvBackend::new().unwrap(), GpuOptions { mtp: false, rope_ctx: 4096, ..GpuOptions::new(16) }).unwrap();
    const PR: usize = 256;
    let o = BatchOptions { n_ctx: 4096, page_rows: PR, max_rows: 256, max_seqs: 8, budget_bytes: 0, shared_attention: false };
    let probe = m.batch_new(BatchOptions { budget_bytes: 1 << 30, ..o.clone() }).unwrap();
    let lay = probe.layout();
    m.batch_free(probe);
    let mut b = m.batch_new(BatchOptions { budget_bytes: 8 * (lay.state_bytes + 4 * lay.page_bytes), ..o }).unwrap();
    b.set_media(Some(store.clone()));

    let fx_all: serde_json::Value = serde_json::from_slice(&fixture("reference.json")).unwrap();
    let cases = ["img_768x512.png", "img_448x640.png"];
    // prompts: text around store.add(image) (which brings its begin / end markers)
    let mut prompts: Vec<Vec<u32>> = cases.iter().map(|name| {
        let r = fx_all["cases"][name]["prompt_rendered"].as_str().unwrap();
        let a = r.find("<__media_").unwrap();
        let z = a + r[a..].find("__>").unwrap() + 3;
        let mut p = tok.encode(&r[..a], true);
        p.extend(store.add(&fixture(name)).unwrap());
        p.extend(tok.encode(&r[z..], true));
        assert_eq!(p.len(), fx_all["cases"][name]["prompt_tokens"].as_u64().unwrap() as usize, "{name}");
        p
    }).collect();
    let text_fx: serde_json::Value = serde_json::from_str(include_str!("fixtures/gliese27/next_token_top20.json")).unwrap();
    prompts.push(fx::ids(&text_fx["cases"]["p100_prose"]["prompt_ids"]));

    let mut h = Host { next_page: 0, pages: HashMap::new(), pos: HashMap::new() };
    for s in 0..prompts.len() as u32 {
        m.batch_seq_open(&mut b, s, 100 + s, None, 0).unwrap();
        h.pages.insert(s, Vec::new());
        h.pos.insert(s, 0);
    }
    // prefill side by side, 128 rows a pass (two sequences' chunks of 64)
    let mut done = vec![0usize; prompts.len()];
    let mut last: Vec<Vec<f32>> = vec![Vec::new(); 10];
    while done.iter().zip(&prompts).any(|(d, p)| d < &p.len()) {
        let rows: Vec<(u32, Vec<u32>, bool)> = (0..prompts.len()).filter(|i| done[*i] < prompts[*i].len()).take(2).map(|i| {
            let c = (prompts[i].len() - done[i]).min(64);
            (i as u32, prompts[i][done[i]..done[i] + c].to_vec(), false)
        }).collect();
        let out = h.pass(&mut m, &mut b, &rows);
        for ((seq, t, _), l) in rows.iter().zip(out) {
            done[*seq as usize] += t.len();
            last[*seq as usize] = l;
        }
    }
    for (i, name) in cases.iter().enumerate() {
        let top: Vec<(u32, f64)> = fx_all["cases"][name]["top20"].as_array().unwrap().iter().map(|t| {
            let bytes: Vec<u8> = t[2].as_array().unwrap().iter().map(|b| b.as_u64().unwrap() as u8).collect();
            (by_bytes[&bytes], t[1].as_f64().unwrap())
        }).collect();
        fx::check_top(&format!("batch {name}"), &last[i], &top, IMG_SCALE);
    }
    fx::check_top("batch p100_prose (beside the images)", &last[2], &fx::top_of(&text_fx["cases"]["p100_prose"]["top20"]), 2.0);

    // a checkpoint of sequence 0 after its prompt, forked into sequence 9
    m.batch_save_state(&mut b, 0, 200).unwrap();
    m.batch_seq_open(&mut b, 9, 209, Some(200), h.pos[&0]).unwrap();
    let p0 = h.pos[&0];
    let mut fork_pages = h.pages[&0][..p0.div_ceil(PR)].to_vec();
    if p0 % PR != 0 {
        h.next_page += 1;
        m.batch_copy_page(&mut b, *fork_pages.last().unwrap(), h.next_page).unwrap();
        *fork_pages.last_mut().unwrap() = h.next_page;
    }
    h.pages.insert(9, fork_pages);
    h.pos.insert(9, p0);
    last[9] = last[0].clone();

    // greedy side by side; for 8 steps the fork gets sequence 0's tokens
    let gens: Vec<Vec<u32>> = cases.iter().map(|n| fx_all["cases"][n]["gen"].as_array().unwrap().iter().map(|g| by_bytes[g[0].as_str().unwrap().as_bytes()]).collect()).collect();
    let mut live = [true, true];
    let mut same = [0usize, 0];
    for step in 0..64 {
        let mut rows = Vec::new();
        for i in 0..2 {
            if !live[i] {
                continue;
            }
            let mine = fx::argmax(&last[i]);
            if mine != gens[i][step] {
                let t2 = fx_all["cases"][cases[i]]["gen"][step][2].as_array().unwrap().clone();
                let gap = t2[0][1].as_f64().unwrap() - t2[1][1].as_f64().unwrap();
                eprintln!("batch {}: diverges at {step} (reference top-2 gap {gap:.4})", cases[i]);
                assert!(gap < fx::TIE * IMG_SCALE, "batch {}: diverged at {step} where the reference was sure", cases[i]);
                live[i] = false;
                continue;
            }
            same[i] += 1;
            rows.push((i as u32, vec![mine], true));
        }
        let fork = step < 8 && live[0];
        if fork {
            assert_eq!(fx::argmax(&last[9]), fx::argmax(&last[0]), "the fork's continuation differs at step {step}");
            rows.push((9, vec![fx::argmax(&last[0])], true));
        }
        if rows.is_empty() {
            break;
        }
        let out = h.pass(&mut m, &mut b, &rows);
        for ((seq, _, _), l) in rows.iter().zip(out) {
            last[*seq as usize] = l;
        }
    }
    for i in 0..2 {
        eprintln!("batch {}: {}/64 greedy tokens equal (decoded beside the other)", cases[i], same[i]);
    }
}
