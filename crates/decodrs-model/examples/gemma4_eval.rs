//! Verification and placement benchmark driver for Gemma 4 26B A4B QAT.
//!
//! Usage:
//!   cargo run --release -p decodrs-model --example gemma4_eval -- <MODEL.gguf> [mode]
//! Modes:
//!   cpu          - run CPU reference pass on prompt tokens and print top-10 logits
//!   gpu          - run Gemma4Gpu (controlled by DECODRS_GEMMA4_MODE) on prompt + 64 greedy tokens
//!   compare      - compare Gemma4Cpu vs Gemma4Gpu logits on short prompt (Gate 4!)

use std::time::Instant;

use decodrs_api::{Forward, Logits};
use decodrs_gguf::GgufFile;
use decodrs_gpu::nv::NvBackend;
use decodrs_model::gemma4::{Gemma4Cpu, Gemma4Gpu, Gemma4Hparams, Gemma4Placement};
use decodrs_tok::{Tokenizer, VocabData};

fn load_tokenizer(path: &str) -> Tokenizer {
    let g = GgufFile::open(std::path::Path::new(path)).expect("open gguf");
    let model = g.meta_str("tokenizer.ggml.model").unwrap_or("").to_string();
    let pre = g.meta_str("tokenizer.ggml.pre").unwrap_or("").to_string();
    let tokens = match g.meta("tokenizer.ggml.tokens") {
        Some(decodrs_gguf::MetaValue::Array(decodrs_gguf::MetaArray::Str(v))) => v.iter().map(|s| s.as_bytes().to_vec()).collect(),
        _ => panic!("missing tokens"),
    };
    let token_types = match g.meta("tokenizer.ggml.token_type") {
        Some(decodrs_gguf::MetaValue::Array(a)) => a.to_i64_vec().unwrap().into_iter().map(|x| x as i32).collect(),
        _ => Vec::new(),
    };
    let merges = match g.meta("tokenizer.ggml.merges") {
        Some(decodrs_gguf::MetaValue::Array(decodrs_gguf::MetaArray::Str(v))) => v.clone(),
        _ => Vec::new(),
    };
    Tokenizer::new(VocabData {
        model,
        pre,
        tokens,
        token_types,
        merges,
        bos_id: g.meta_u64("tokenizer.ggml.bos_token_id").map(|x| x as u32),
        eos_id: g.meta_u64("tokenizer.ggml.eos_token_id").map(|x| x as u32),
        eot_id: g.meta_u64("tokenizer.ggml.eot_token_id").map(|x| x as u32),
        eom_id: g.meta_u64("tokenizer.ggml.eom_token_id").map(|x| x as u32),
        pad_id: g.meta_u64("tokenizer.ggml.padding_token_id").map(|x| x as u32),
        add_bos: g.meta_bool("tokenizer.ggml.add_bos_token").unwrap_or(false),
        ..Default::default()
    })
    .expect("tokenizer")
}

fn top_k_logits(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    idx.truncate(k);
    idx.into_iter().map(|i| (i as u32, logits[i])).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: gemma4_eval <MODEL.gguf> [gpu|cpu|compare] [n_gen]");
    let mode = args.get(2).map(|s| s.as_str()).unwrap_or("gpu");
    let n_gen: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(64);

    let tok = load_tokenizer(path);
    let prompt_text = std::env::var("GEMMA4_PROMPT")
        .unwrap_or_else(|_| "Explain in three concise bullet points how Mixture-of-Experts routing works in transformer LLMs.".to_string());
    let mut tokens = Vec::new();
    if tok.add_bos() {
        if let Some(bos) = tok.bos_id() {
            tokens.push(bos);
        }
    }
    tokens.extend(tok.encode(&prompt_text, false));
    println!("prompt_tokens={} ids={:?}", tokens.len(), &tokens[..tokens.len().min(12)]);

    match mode {
        "cpu" => {
            let m = Gemma4Cpu::load(path).expect("load cpu");
            let mut st = m.new_state();
            let t0 = Instant::now();
            let logits = m.eval(&mut st, &tokens, true);
            println!("cpu prefill {:.2} s", t0.elapsed().as_secs_f64());
            for (id, l) in top_k_logits(&logits, 10) {
                println!("  top id={id:6} logit={l:8.4} piece={:?}", String::from_utf8_lossy(tok.token_bytes(id)));
            }
        }
        "compare" => {
            let short = &tokens[..tokens.len().min(8)];
            let cpu = Gemma4Cpu::load(path).expect("load cpu");
            let mut st = cpu.new_state();
            let cpu_logits = cpu.eval(&mut st, short, true);

            let g = GgufFile::open(std::path::Path::new(path)).unwrap();
            let hp = Gemma4Hparams::from_gguf(&g).unwrap();
            let be = NvBackend::new().expect("gpu");
            let free_mb = be.info().total_mem.saturating_sub(700 * 1024 * 1024) / (1024 * 1024);
            let placement = Gemma4Placement::from_env(&hp, free_mb);
            let mut gpu = Gemma4Gpu::load(be, path, 2048, placement).expect("load gpu");
            let gpu_logits = gpu.eval(short).expect("eval gpu");

            let max_d = cpu_logits.iter().zip(&gpu_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let cpu_top = top_k_logits(&cpu_logits, 10);
            let gpu_top = top_k_logits(&gpu_logits, 10);
            println!("CPU vs GPU max_logit_diff = {max_d:.5}");
            println!("  CPU top-5: {:?}", &cpu_top[..5]);
            println!("  GPU top-5: {:?}", &gpu_top[..5]);
        }
        _ => {
            let g = GgufFile::open(std::path::Path::new(path)).unwrap();
            let hp = Gemma4Hparams::from_gguf(&g).unwrap();
            let be = NvBackend::new().expect("gpu");
            let free_mb = be.info().total_mem.saturating_sub(700 * 1024 * 1024) / (1024 * 1024);
            let placement = Gemma4Placement::from_env(&hp, free_mb);
            let n_ctx: usize = std::env::var("GEMMA4_CTX").ok().and_then(|s| s.parse().ok()).unwrap_or(4096);
            let mut gpu = Gemma4Gpu::load(be, path, n_ctx, placement).expect("load gpu");

            let t0 = Instant::now();
            let logits = gpu.eval(&tokens).expect("prefill");
            let pf_s = t0.elapsed().as_secs_f64();
            let top = top_k_logits(&logits, 5);
            println!("prefill: {} tok in {:.3} s ({:.1} tok/s), top1={:?}", tokens.len(), pf_s, tokens.len() as f64 / pf_s, top[0]);
            for (id, l) in &top {
                println!("  top id={id:6} logit={l:8.4} piece={:?}", String::from_utf8_lossy(tok.token_bytes(*id)));
            }

            let mut cur = top[0].0;
            let mut gen = vec![cur];
            // Warm up 2 tokens then time n_gen tokens
            let mut t_dec_start = Instant::now();
            let warmup = 4usize;
            for step in 0..(warmup + n_gen) {
                if step == warmup {
                    gpu.reset_cache_stats();
                    t_dec_start = Instant::now();
                }
                let next = match gpu.eval_k(&[cur], 1).expect("decode") {
                    Logits::Sparse(v) => v.into_iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0,
                    Logits::Dense(v) => top_k_logits(&v, 1)[0].0,
                };
                cur = next;
                gen.push(cur);
            }
            let dec_s = t_dec_start.elapsed().as_secs_f64();
            let (hits, misses) = gpu.expert_cache_stats();
            let hit_pct = if hits + misses > 0 { 100.0 * hits as f64 / (hits + misses) as f64 } else { 100.0 };
            println!(
                "decode: {} tok in {:.3} s ({:.2} tok/s) | expert hits={hits} misses={misses} ({hit_pct:.1}% GPU hit rate) | weights_vram={:.2} GiB",
                n_gen,
                dec_s,
                n_gen as f64 / dec_s,
                gpu.vram_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            );
            println!("generated: {}", String::from_utf8_lossy(&tok.decode(&gen)));
        }
    }
}
