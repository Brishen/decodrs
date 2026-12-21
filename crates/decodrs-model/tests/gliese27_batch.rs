//! The multi-sequence pass (`GpuModel::batch_eval`, the `-np > 1` server)
//! on `Gliese-Qwen3.5-27B-Abliterated-Caption.Q5_K_M.gguf` against the same
//! llama-server fixtures as `gliese27_reference.rs`: every prompt prefilled
//! as its own sequence, then the greedy cases decoded side by side, one row
//! each per pass. Skipped unless `DECODRS_GLIESE27` is set:
//!
//! ```text
//! DECODRS_GLIESE27=~/models/gliese-qwen3.5-27b/Gliese-Qwen3.5-27B-Abliterated-Caption.Q5_K_M.gguf \
//!     cargo test --release -p decodrs-model --test gliese27_batch -- --nocapture --test-threads 1
//! ```

#[path = "common/qwen3_fx.rs"]
#[allow(dead_code)]
mod fx;

use std::collections::HashMap;
use std::sync::OnceLock;

use decodrs_api::Logits;
use decodrs_gpu::Backend;
use decodrs_model::{Batch, BatchEntry, BatchOptions, GpuModel, GpuOptions};
use serde_json::Value;

const SCALE: f64 = 2.0;
const PR: usize = 256;
const CASES: [&str; 6] = ["p1_one_token", "p10_english", "chat", "p100_prose", "p100_code", "p700_prose"];

fn fixtures(name: &str) -> &'static Value {
    static N: OnceLock<Value> = OnceLock::new();
    static G: OnceLock<Value> = OnceLock::new();
    match name {
        "next" => N.get_or_init(|| serde_json::from_str(include_str!("fixtures/gliese27/next_token_top20.json")).unwrap()),
        _ => G.get_or_init(|| serde_json::from_str(include_str!("fixtures/gliese27/greedy_300.json")).unwrap()),
    }
}

fn dense(l: Logits) -> Vec<f32> {
    match l {
        Logits::Dense(v) => v,
        Logits::Sparse(_) => panic!("asked for every logit"),
    }
}

/// The scheduler's side: page ids in order, one slot per sequence.
#[derive(Default)]
struct Host {
    next_page: u32,
    pages: HashMap<u32, Vec<u32>>,
    pos: HashMap<u32, usize>,
}

impl Host {
    fn open<B: Backend>(&mut self, m: &mut GpuModel<B>, b: &mut Batch, seq: u32) {
        m.batch_seq_open(b, seq, 1000 + seq, None, 0).unwrap();
        self.pages.insert(seq, Vec::new());
        self.pos.insert(seq, 0);
    }
    /// One pass of `(seq, tokens, decode)` rows: every entry's last logits.
    fn pass<B: Backend>(&mut self, m: &mut GpuModel<B>, b: &mut Batch, rows: &[(u32, &[u32], bool)]) -> Vec<Vec<f32>> {
        for (seq, t, _) in rows {
            let need = (self.pos[seq] + t.len()).div_ceil(PR);
            while self.pages[seq].len() < need {
                self.next_page += 1;
                let p = self.next_page;
                self.pages.get_mut(seq).unwrap().push(p);
            }
        }
        let entries: Vec<BatchEntry> = rows.iter().map(|(seq, t, decode)| BatchEntry { seq: *seq, pos: self.pos[seq], tokens: t, pages: &self.pages[seq], decode: *decode, logits: Some(0) }).collect();
        let out = m.batch_eval(b, &entries).unwrap();
        for (seq, t, _) in rows {
            *self.pos.get_mut(seq).unwrap() += t.len();
        }
        out.into_iter().map(|l| dense(l.unwrap())).collect()
    }
}

fn run<B: Backend + Send>(be: B, path: &str) {
    let mut m = GpuModel::load_with(path, be, GpuOptions { mtp: false, rope_ctx: 4096, ..GpuOptions::new(16) }).expect("load");
    let o = BatchOptions { n_ctx: 4096, page_rows: PR, max_rows: 256, max_seqs: 8, budget_bytes: 0, shared_attention: false };
    let probe = m.batch_new(BatchOptions { budget_bytes: 1 << 30, ..o.clone() }).unwrap();
    let lay = probe.layout();
    m.batch_free(probe);
    let mut b = m.batch_new(BatchOptions { budget_bytes: 8 * (lay.state_bytes + 4 * lay.page_bytes), ..o }).unwrap();
    let mut host = Host::default();

    // ---- next token: each prompt its own sequence, in passes of at most 256 rows
    for (i, name) in CASES.iter().enumerate() {
        let c = &fixtures("next")["cases"][*name];
        let (toks, top) = (fx::ids(&c["prompt_ids"]), fx::top_of(&c["top20"]));
        let seq = i as u32;
        host.open(&mut m, &mut b, seq);
        let mut logits = Vec::new();
        for chunk in toks.chunks(256) {
            logits = host.pass(&mut m, &mut b, &[(seq, chunk, false)]).pop().unwrap();
        }
        fx::check_top(&format!("batch {name}"), &logits, &top, SCALE);
    }
    for i in 0..CASES.len() as u32 {
        m.batch_seq_close(&mut b, i);
        let pages = host.pages.remove(&i).unwrap();
        m.batch_release(&mut b, &pages, &[1000 + i]);
    }

    // ---- greedy: the cases decoded side by side, one row each per pass
    let g = fixtures("greedy")["cases"].as_object().unwrap();
    let cases: Vec<(&String, &Value)> = g.iter().collect();
    let mut next = Vec::new();
    for (i, (_, c)) in cases.iter().enumerate() {
        let seq = 100 + i as u32;
        host.open(&mut m, &mut b, seq);
        let prompt = fx::ids(&c["prompt_ids"]);
        let mut l = Vec::new();
        for chunk in prompt.chunks(256) {
            l = host.pass(&mut m, &mut b, &[(seq, chunk, false)]).pop().unwrap();
        }
        next.push(fx::argmax(&l));
    }
    let wants: Vec<Vec<u32>> = cases.iter().map(|(_, c)| fx::ids(&c["gen"])).collect();
    let mut live: Vec<bool> = vec![true; cases.len()];
    let mut same = vec![0usize; cases.len()];
    for step in 0..wants.iter().map(|w| w.len()).max().unwrap() {
        for (i, (name, c)) in cases.iter().enumerate() {
            if !live[i] || step >= wants[i].len() {
                live[i] = false;
                continue;
            }
            if next[i] != wants[i][step] {
                let t = &c["top2"][step];
                let gap = t[0][1].as_f64().unwrap() - t[1][1].as_f64().unwrap();
                eprintln!("batch {name}: diverges at {step}: mine {}, reference {} (reference top-2 gap {gap:.4})", next[i], wants[i][step]);
                assert!(gap < fx::TIE * SCALE, "batch {name}: diverged at {step} where the reference was sure (gap {gap})");
                live[i] = false;
            } else {
                same[i] += 1;
            }
        }
        let rows: Vec<(u32, Vec<u32>)> = (0..cases.len()).filter(|i| live[*i]).map(|i| (100 + i as u32, vec![wants[i][step]])).collect();
        if rows.is_empty() {
            break;
        }
        let refs: Vec<(u32, &[u32], bool)> = rows.iter().map(|(s, t)| (*s, &t[..], true)).collect();
        let out = host.pass(&mut m, &mut b, &refs);
        for ((s, _), l) in rows.iter().zip(out) {
            next[(*s - 100) as usize] = fx::argmax(&l);
        }
    }
    for (i, (name, _)) in cases.iter().enumerate() {
        eprintln!("batch {name}: {}/{} greedy tokens equal", same[i], wants[i].len());
    }
}

#[test]
fn batch_one_device() {
    let Some(p) = fx::model_path("DECODRS_GLIESE27") else { return };
    run(decodrs_gpu::nv::NvBackend::new().expect("device"), &p);
}

#[test]
fn batch_two_devices() {
    let Some(p) = fx::model_path("DECODRS_GLIESE27") else { return };
    let Ok(be) = decodrs_gpu::nv2::Nv2Backend::with_options(Default::default()) else { return eprintln!("two devices needed; skipping") };
    run(be, &p);
}
