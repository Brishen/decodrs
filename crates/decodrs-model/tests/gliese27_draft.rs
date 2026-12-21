//! Speculative decoding with a separate draft model ([`DraftPair`]) on the
//! Gliese Qwen3.5 family: the 27B Q5_K_M checked by its 0.8B or 2B Q8_0
//! sibling (same tokenizer). Greedy decoding through the `Forward` draft
//! calls, in the order `decodrs-engine` makes them, against the
//! llama-server greedy fixtures of `gliese27_reference.rs` (equal, or
//! diverging only at a reference near-tie). Skipped unless
//! `DECODRS_GLIESE27` is set; the draft models are looked up beside it.
//!
//! ```text
//! DECODRS_GLIESE27=~/models/gliese-qwen3.5-27b/Gliese-Qwen3.5-27B-Abliterated-Caption.Q5_K_M.gguf \
//!     cargo test --release -p decodrs-model --test gliese27_draft -- --nocapture --test-threads 1
//! ```

#[path = "common/qwen3_fx.rs"]
#[allow(dead_code)]
mod fx;

use decodrs_api::{Forward, Logits};
use decodrs_gpu::nv::NvBackend;
use decodrs_model::{DraftPair, GpuModel, GpuOptions};
use serde_json::Value;

const SCALE: f64 = 2.0;

fn dense(l: Logits) -> Vec<f32> {
    match l {
        Logits::Dense(v) => v,
        Logits::Sparse(_) => panic!("asked for every logit"),
    }
}

/// The engine's draft loop (`Session::generate`), greedy: `n` tokens after
/// `prompt`, and (drafted, accepted).
fn generate(f: &mut dyn Forward, prompt: &[u32], n: usize, n_draft: usize) -> (Vec<u32>, usize, usize) {
    let mut logits = f.eval(prompt).unwrap();
    let (mut out, mut drafted, mut accepted) = (Vec::new(), 0, 0);
    let mut sampled = None;
    while out.len() < n {
        let tok = sampled.take().unwrap_or_else(|| fx::argmax(&logits));
        out.push(tok);
        assert_eq!(f.n_past(), prompt.len() + out.len() - 1);
        if out.len() == n {
            break;
        }
        let drafts = f.draft_n(tok, n_draft.min(n - out.len())).unwrap();
        if drafts.is_empty() {
            logits = f.eval(&[tok]).unwrap();
            continue;
        }
        drafted += drafts.len();
        logits = dense(f.eval_drafts_k(tok, &drafts, 0).unwrap());
        for &g in &drafts {
            let next = fx::argmax(&logits);
            if next != g {
                f.reject_draft();
                sampled = Some(next);
                break;
            }
            logits = dense(f.accept_draft_k(0).unwrap());
            accepted += 1;
            out.push(next);
            if out.len() == n {
                f.reject_draft();
                break;
            }
        }
    }
    (out, drafted, accepted)
}

fn pair(target: &str, draft: &str) -> DraftPair<NvBackend, NvBackend> {
    let t = GpuModel::load_with(target, NvBackend::new().unwrap(), GpuOptions { mtp: false, ..GpuOptions::new(4096) }).unwrap();
    let d = GpuModel::load_with(draft, NvBackend::new().unwrap(), GpuOptions { mtp: false, ..GpuOptions::new(4096) }).unwrap();
    DraftPair::new(t, d, 4).unwrap()
}

fn check(drafter: &str) {
    let Some(p) = fx::model_path("DECODRS_GLIESE27") else { return };
    let dp = p.replace("27B-Abliterated-Caption.Q5_K_M", &format!("{drafter}-Abliterated-Caption.Q8_0"));
    if !std::path::Path::new(&dp).exists() {
        return eprintln!("{dp} not found; skipping");
    }
    let mut m = pair(&p, &dp);
    let g: Value = serde_json::from_str(include_str!("fixtures/gliese27/greedy_300.json")).unwrap();
    for (name, c) in g["cases"].as_object().unwrap() {
        let prompt = fx::ids(&c["prompt_ids"]);
        let want = fx::ids(&c["gen"]);
        m.reset();
        let t0 = std::time::Instant::now();
        let (got, drafted, accepted) = generate(&mut m, &prompt, want.len(), 4);
        let secs = t0.elapsed().as_secs_f64();
        let same = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
        if same < want.len() {
            let t = &c["top2"][same];
            let gap = t[0][1].as_f64().unwrap() - t[1][1].as_f64().unwrap();
            eprintln!("{drafter} {name}: diverges at {same}: mine {}, reference {} (reference top-2 gap {gap:.4})", got[same], want[same]);
            assert!(gap < fx::TIE * SCALE, "{name}: diverged at {same} where the reference was sure (gap {gap})");
        }
        eprintln!("{drafter} {name}: {same}/{} equal; {accepted}/{drafted} drafts accepted; {:.1} tok/s incl. prompt", want.len(), got.len() as f64 / secs);
        // a snapshot taken mid-sequence restores to the same continuation
        let s = m.snapshot().unwrap();
        let a = m.eval(&[got[0]]).unwrap();
        m.restore(s).unwrap();
        let b = m.eval(&[got[0]]).unwrap();
        assert_eq!(fx::argmax(&a), fx::argmax(&b), "{name}: snapshot / restore");
        m.drop_snapshot(s);
    }
}

#[test]
fn draft_0_8b() {
    check("0.8B");
}

#[test]
fn draft_2b() {
    check("2B");
}
