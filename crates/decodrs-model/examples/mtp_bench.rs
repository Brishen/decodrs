//! Decode speed of a block-quantised qwen35 model with its MTP head
//! (`MtpSpec`), split by phase: drafting, verification, plain steps.
//!
//! ```text
//! cargo run --release -p decodrs-model --example mtp_bench -- MODEL.gguf [--prompt N]... [--gen N] [--drafts N] [--gpu2] [--profile]
//! ```
//! Prompts: the first N tokens of `bench/prompt.md` (repeated), greedy.

use std::time::Instant;

use decodrs_api::{Forward, Logits};
use decodrs_gpu::Backend;
use decodrs_model::{GpuModel, GpuOptions, MtpSpec};

fn argmax(l: &[f32]) -> u32 {
    let mut b = 0;
    for (i, v) in l.iter().enumerate() {
        if *v > l[b] {
            b = i;
        }
    }
    b as u32
}

fn top1(l: Logits) -> u32 {
    match l {
        Logits::Dense(v) => argmax(&v),
        Logits::Sparse(v) => v.iter().fold((u32::MAX, f32::NEG_INFINITY), |a, &(t, x)| if x > a.1 || (x == a.1 && t < a.0) { (t, x) } else { a }).0,
    }
}

fn vocab(g: &decodrs_gguf::GgufFile) -> decodrs_tok::VocabData {
    let strs = |k: &str| g.meta_str_array(k).map(|v| v.to_vec()).unwrap_or_default();
    decodrs_tok::VocabData {
        model: g.meta_str("tokenizer.ggml.model").unwrap_or_default().to_string(),
        pre: g.meta_str("tokenizer.ggml.pre").unwrap_or_default().to_string(),
        tokens: strs("tokenizer.ggml.tokens").into_iter().map(String::into_bytes).collect(),
        token_types: g.meta_i64_array("tokenizer.ggml.token_type").unwrap_or_default().into_iter().map(|t| t as i32).collect(),
        merges: strs("tokenizer.ggml.merges"),
        bos_id: None,
        eos_id: None,
        eot_id: None,
        eom_id: None,
        pad_id: None,
        fim_pad_id: None,
        fim_rep_id: None,
        fim_sep_id: None,
        add_bos: false,
    }
}

struct Times {
    draft: f64,
    verify: f64,
    plain: f64,
    steps: usize,
    drafted: usize,
    accepted: usize,
}

fn run<B: Backend + Send>(f: &mut MtpSpec<B>, prompt: &[u32], n: usize, n_draft: usize, profile: bool) -> (f64, Times) {
    f.reset();
    let mut tok = top1(f.eval_k(prompt, 1).unwrap());
    f.model_mut().set_profiling(profile);
    let mut t = Times { draft: 0.0, verify: 0.0, plain: 0.0, steps: 0, drafted: 0, accepted: 0 };
    let t0 = Instant::now();
    let mut out = 1;
    while out < n {
        t.steps += 1;
        let a = Instant::now();
        let drafts = if n_draft > 0 { f.draft_n(tok, n_draft).unwrap() } else { Vec::new() };
        t.draft += a.elapsed().as_secs_f64();
        let a = Instant::now();
        if drafts.is_empty() {
            tok = top1(f.eval_k(&[tok], 1).unwrap());
            t.plain += a.elapsed().as_secs_f64();
            out += 1;
            continue;
        }
        t.drafted += drafts.len();
        let mut next = top1(f.eval_drafts_k(tok, &drafts, 1).unwrap());
        out += 1;
        for &d in &drafts {
            if next != d || out >= n {
                f.reject_draft();
                break;
            }
            next = top1(f.accept_draft_k(1).unwrap());
            t.accepted += 1;
            out += 1;
        }
        tok = next;
        t.verify += a.elapsed().as_secs_f64();
    }
    (out as f64 / t0.elapsed().as_secs_f64(), t)
}

fn bench<B: Backend + Send>(m: GpuModel<B>, prompts: &[Vec<u32>], gen: usize, drafts: usize, profile: bool) {
    let mut f = MtpSpec::new(m, drafts.max(1)).unwrap();
    for p in prompts {
        run(&mut f, p, 16, drafts, false); // warm-up (graphs)
        let (plain, _) = run(&mut f, p, gen, 0, false);
        let (tps, t) = run(&mut f, p, gen, drafts, false);
        let ms = |s: f64| s * 1e3 / t.steps as f64;
        println!(
            "prompt {:5}: plain {plain:5.1} tok/s | drafted {tps:5.1} tok/s, {}/{} accepted, per step: draft {:.2} ms, verify {:.2} ms, plain {:.2} ms ({} steps)",
            p.len(), t.accepted, t.drafted, ms(t.draft), ms(t.verify), ms(t.plain), t.steps
        );
        if profile {
            let (_, t) = run(&mut f, p, 64, if profile_plain() { 0 } else { drafts }, true);
            println!("  profiled {} steps", t.steps);
            let prof = f.model().profile().cloned().unwrap();
            f.model_mut().set_profiling(false);
            let mut ops = prof.ops.clone();
            ops.sort_by(|a, b| b.2.total_cmp(&a.2));
            println!("  profile (synced ops), total {:.1} ms:", prof.total() * 1e3);
            for (name, calls, s) in ops.iter().take(25) {
                println!("    {name:32} {calls:6} calls {:8.2} ms", s * 1e3);
            }
        }
    }
}

fn profile_plain() -> bool {
    std::env::var("PROFILE_PLAIN").is_ok()
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let path = a[0].clone();
    let (mut lens, mut gen, mut drafts, mut gpu2, mut profile) = (Vec::new(), 200usize, 3usize, false, false);
    let mut i = 1;
    while i < a.len() {
        match a[i].as_str() {
            "--prompt" => { lens.push(a[i + 1].parse::<usize>().unwrap()); i += 1; }
            "--gen" => { gen = a[i + 1].parse().unwrap(); i += 1; }
            "--drafts" => { drafts = a[i + 1].parse().unwrap(); i += 1; }
            "--gpu2" => gpu2 = true,
            "--profile" => profile = true,
            o => panic!("unknown argument {o}"),
        }
        i += 1;
    }
    if lens.is_empty() {
        lens = vec![128, 2048, 8192];
    }
    let g = decodrs_gguf::GgufFile::open(std::path::Path::new(&path)).unwrap();
    let tok = decodrs_tok::Tokenizer::new(vocab(&g)).unwrap();
    drop(g);
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../bench/prompt.md")).unwrap();
    let base = tok.encode(&text.repeat(4), false);
    let tail = tok.encode("\n\nSummarise the above in detail.", false);
    let prompts: Vec<Vec<u32>> = lens.iter().map(|&n| base[..n].iter().chain(&tail).copied().collect()).collect();
    let n_ctx = lens.iter().max().unwrap() + gen + 64;
    let opts = GpuOptions { chunk: 512, ..GpuOptions::new(n_ctx) };
    if gpu2 {
        let be = decodrs_gpu::nv2::Nv2Backend::with_options(Default::default()).unwrap();
        bench(GpuModel::load_with(&path, be, opts).unwrap(), &prompts, gen, drafts, profile);
    } else {
        bench(GpuModel::load_with(&path, decodrs_gpu::nv::NvBackend::new().unwrap(), opts).unwrap(), &prompts, gen, drafts, profile);
    }
}
