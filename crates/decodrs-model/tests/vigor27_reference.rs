//! `qwen35` with K-quant weights: the CPU reference (`CpuModel`, plain f32
//! on dequantised weights) and the device forward pass (`GpuModel`) against
//! upstream llama-server's top-20 and greedy continuation on
//! `VIGOR-27B.Q5_K_M.gguf` (Q5_K and Q6_K matrices, no Hadamard folding;
//! unlike Gliese, the file carries its MTP block, `blk.64`, which these
//! trunk tests leave unloaded: see `vigor27_draft.rs`). Skipped unless
//! `DECODRS_VIGOR27` points at that file:
//!
//! ```text
//! DECODRS_VIGOR27=~/models/vigor-27b/VIGOR-27B.Q5_K_M.gguf \
//!     cargo test --release -p decodrs-model --test vigor27_reference -- --nocapture --test-threads 1
//! ```
//!
//! Fixtures (`fixtures/vigor27/`): `POST /completion` on token ids,
//! `temperature 0`, `n_probs 20`, `cache_prompt false`, no BOS
//! (`tokens_evaluated` checked), from llama-server's CUDA backend split over
//! two RTX 3090s. That backend rounds activations to 8 bits (q8_1) in front
//! of every quantised mat-vec, so it is itself noisy against exact f32; the
//! tolerances are the Qwen3 Q8_0 gates' (`common/qwen3_fx.rs`, scale 2).

#[path = "common/qwen3_fx.rs"]
#[allow(dead_code)]
mod fx;

use std::sync::OnceLock;

use decodrs_api::Forward;
use decodrs_model::{CpuModel, GpuModel, GpuOptions};
use serde_json::Value;

const SCALE: f64 = 2.0;

fn path() -> Option<String> {
    fx::model_path("DECODRS_VIGOR27")
}

fn next_token() -> &'static Value {
    static F: OnceLock<Value> = OnceLock::new();
    F.get_or_init(|| serde_json::from_str(include_str!("fixtures/vigor27/next_token_top20.json")).unwrap())
}

fn greedy() -> &'static Value {
    static F: OnceLock<Value> = OnceLock::new();
    F.get_or_init(|| serde_json::from_str(include_str!("fixtures/vigor27/greedy_300.json")).unwrap())
}

fn case(name: &str) -> (Vec<u32>, Vec<(u32, f64)>) {
    let c = &next_token()["cases"][name];
    assert!(!c.is_null(), "no fixture {name}");
    (fx::ids(&c["prompt_ids"]), fx::top_of(&c["top20"]))
}

const CPU_CASES: [&str; 4] = ["p1_one_token", "p10_english", "chat", "p100_code"];
const GPU_CASES: [&str; 6] = ["p1_one_token", "p10_english", "chat", "p100_prose", "p100_code", "p700_prose"];

/// Slow (minutes per case: every matrix is dequantised on each use).
#[test]
fn cpu_next_token() {
    let Some(p) = path() else { return };
    let m = CpuModel::load(&p).expect("load");
    for name in CPU_CASES {
        let (toks, top) = case(name);
        let mut st = m.new_state();
        let t0 = std::time::Instant::now();
        let logits = m.eval(&mut st, &toks);
        eprintln!("cpu {name}: {} tokens in {:.1} s", toks.len(), t0.elapsed().as_secs_f64());
        fx::check_top(name, &logits, &top, SCALE);
    }
}

/// The trunk alone (the draft head is `vigor27_draft.rs`'s).
fn trunk(n_ctx: usize) -> GpuOptions {
    GpuOptions { mtp: false, ..GpuOptions::new(n_ctx) }
}

fn gpu(p: &str, n_ctx: usize) -> GpuModel<decodrs_gpu::nv::NvBackend> {
    let be = decodrs_gpu::nv::NvBackend::new().expect("device");
    GpuModel::load_with(p, be, trunk(n_ctx)).expect("load")
}

/// The layers split over two cards (`--backend gpu2`); `None` without two.
fn gpu2(p: &str, n_ctx: usize) -> Option<GpuModel<decodrs_gpu::nv2::Nv2Backend>> {
    let be = decodrs_gpu::nv2::Nv2Backend::with_options(Default::default()).ok()?;
    Some(GpuModel::load_with(p, be, trunk(n_ctx)).expect("load"))
}

#[test]
fn gpu_next_token() {
    let Some(p) = path() else { return };
    next_token_on(gpu(&p, 4096));
}

#[test]
fn gpu2_next_token() {
    let Some(p) = path() else { return };
    let Some(m) = gpu2(&p, 4096) else { return eprintln!("two devices needed; skipping") };
    next_token_on(m);
}

fn next_token_on<B: decodrs_gpu::Backend + Send>(mut m: GpuModel<B>) {
    for name in GPU_CASES {
        let (toks, top) = case(name);
        m.reset();
        let logits = m.eval(&toks).unwrap();
        fx::check_top(name, &logits, &top, SCALE);
        // the same prompt one token at a time (the decode path)
        if toks.len() <= 15 {
            m.reset();
            let mut l = Vec::new();
            for t in &toks {
                l = m.eval(&[*t]).unwrap();
            }
            fx::check_top(&format!("{name} (token by token)"), &l, &top, SCALE);
        }
    }
}

/// Greedy decode of 300 tokens: equal to the reference's, or diverging only
/// where the reference's top two were within `fx::TIE * SCALE`. (On two
/// devices the feed-forward sum is split in two, so the rounding noise and
/// the point of a tie-break differ from one device's.)
#[test]
fn gpu_greedy() {
    let Some(p) = path() else { return };
    greedy_on(gpu(&p, 4096));
}

#[test]
fn gpu2_greedy() {
    let Some(p) = path() else { return };
    let Some(m) = gpu2(&p, 4096) else { return eprintln!("two devices needed; skipping") };
    greedy_on(m);
}

fn greedy_on<B: decodrs_gpu::Backend + Send>(mut m: GpuModel<B>) {
    for (name, c) in greedy()["cases"].as_object().unwrap() {
        let prompt = fx::ids(&c["prompt_ids"]);
        let want = fx::ids(&c["gen"]);
        let top2 = c["top2"].as_array().unwrap();
        m.reset();
        let mut logits = m.eval(&prompt).unwrap();
        let mut n_same = 0;
        for (i, &w) in want.iter().enumerate() {
            let mine = fx::argmax(&logits);
            if mine != w {
                let t = &top2[i];
                let gap = t[0][1].as_f64().unwrap() - t[1][1].as_f64().unwrap();
                eprintln!("{name}: diverges at {i}: mine {mine}, reference {w} (reference top-2 gap {gap:.4})");
                assert!(gap < fx::TIE * SCALE, "{name}: diverged at {i} where the reference was sure (gap {gap})");
                break;
            }
            n_same += 1;
            logits = m.eval(&[w]).unwrap();
        }
        // a divergence is accepted only at a reference near-tie (above)
        eprintln!("{name}: {n_same}/{} greedy tokens equal", want.len());
    }
}
