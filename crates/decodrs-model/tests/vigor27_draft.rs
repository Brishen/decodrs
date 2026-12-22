//! Speculative decoding with the MTP head of a block-quantised trunk
//! ([`MtpSpec`]) on `VIGOR-27B.Q5_K_M.gguf` (Q5_K/Q6_K trunk and head, no
//! `nextn.embed_tokens`: the head reads the trunk's table). Greedy decoding
//! through the `Forward` draft calls, in the order `decodrs-engine` makes
//! them, against the llama-server greedy fixtures of `vigor27_reference.rs`
//! (equal, or diverging only at a reference near-tie). Plain decoding on the
//! same device is reported beside it: the verification pass multiplies
//! several rows at once, whose K-quant kernels round differently from the
//! one-row ones, so the two part at near-ties too. Skipped unless
//! `DECODRS_VIGOR27` is set.
//!
//! ```text
//! DECODRS_VIGOR27=~/models/vigor-27b/VIGOR-27B.Q5_K_M.gguf \
//!     cargo test --release -p decodrs-model --test vigor27_draft -- --nocapture --test-threads 1
//! ```
//!
//! For scale: llama-server `--spec-type draft-mtp` (3 drafts per step)
//! accepts 0.58-0.60 of its drafts on `bench/prompt.md` summaries.

#[path = "common/qwen3_fx.rs"]
#[allow(dead_code)]
mod fx;

use decodrs_api::{Forward, Logits};
use decodrs_gpu::nv::NvBackend;
use decodrs_model::{GpuModel, GpuOptions, MtpSpec};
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
        let drafts = if n_draft == 0 { Vec::new() } else { f.draft_n(tok, n_draft.min(n - out.len())).unwrap() };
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

fn spec(p: &str, n_max: usize) -> MtpSpec<NvBackend> {
    let m = GpuModel::load_with(p, NvBackend::new().unwrap(), GpuOptions::new(4096)).unwrap();
    assert!(m.has_kq_draft_head(), "the MTP head did not load");
    MtpSpec::new(m, n_max).unwrap()
}

#[test]
fn mtp_greedy() {
    let Some(p) = fx::model_path("DECODRS_VIGOR27") else { return };
    let mut m = spec(&p, 8);
    let g: Value = serde_json::from_str(include_str!("fixtures/vigor27/greedy_300.json")).unwrap();
    for (name, c) in g["cases"].as_object().unwrap() {
        let prompt = fx::ids(&c["prompt_ids"]);
        let want = fx::ids(&c["gen"]);
        m.reset();
        let t0 = std::time::Instant::now();
        let (plain, _, _) = generate(&mut m, &prompt, want.len(), 0);
        let t_plain = t0.elapsed().as_secs_f64();
        m.reset();
        let t0 = std::time::Instant::now();
        let (got, drafted, accepted) = generate(&mut m, &prompt, want.len(), 8);
        let secs = t0.elapsed().as_secs_f64();
        let same_plain = got.iter().zip(&plain).take_while(|(a, b)| a == b).count();
        let same = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
        if same < want.len() {
            let t = &c["top2"][same];
            let gap = t[0][1].as_f64().unwrap() - t[1][1].as_f64().unwrap();
            eprintln!("{name}: diverges at {same}: mine {}, reference {} (reference top-2 gap {gap:.4})", got[same], want[same]);
            assert!(gap < fx::TIE * SCALE, "{name}: diverged at {same} where the reference was sure (gap {gap})");
        }
        eprintln!(
            "{name}: {same}/{} equal to llama-server, {same_plain} to plain decoding; {accepted}/{drafted} drafts accepted ({:.2}); {:.1} tok/s drafted vs {:.1} plain (incl. prompt)",
            want.len(),
            accepted as f64 / drafted.max(1) as f64,
            got.len() as f64 / secs,
            got.len() as f64 / t_plain
        );
        assert!(accepted * 3 > drafted, "{name}: the head guesses badly ({accepted}/{drafted}): broken head?");
        // a snapshot taken mid-sequence restores to the same continuation
        let s = m.snapshot().unwrap();
        let a = m.eval(&[got[0]]).unwrap();
        m.restore(s).unwrap();
        let b = m.eval(&[got[0]]).unwrap();
        assert_eq!(fx::argmax(&a), fx::argmax(&b), "{name}: snapshot / restore");
        m.drop_snapshot(s);
        // and drafting resumes after the restore's first pass
        let d = m.draft_n(fx::argmax(&b), 8).unwrap();
        assert!(!d.is_empty(), "{name}: no drafts after a restore");
        m.reject_draft();
    }
}
