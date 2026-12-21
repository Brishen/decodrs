//! Load the model onto the GPU and measure it, or evaluate given token ids.
//!
//! ```text
//! # benchmark: load time, VRAM, prefill and decode speed, generated text
//! cargo run --release -p decodrs-model --example gpu_eval -- MODEL.gguf [--profile]
//!
//! # evaluate token ids, print the top logprobs (and continue greedily)
//! cargo run --release -p decodrs-model --example gpu_eval -- MODEL.gguf \
//!     --tokens 9419,11 [--top 20] [--gen 16] [--stepwise]
//! ```
//!
//! Options: `--n-ctx N` (default 8704), `--chunk N` tokens per prefill pass
//! (default 256), `--backend nv|nv2|cpu` (the scalar CPU backend is only useful
//! for tiny models), `--exact` (NVIDIA: never use the f16 tensor-core
//! kernel), `--gen N` tokens to generate per benchmark section (default 200).
//!
//! In `--tokens` mode the last stdout line is a JSON object for scripts
//! (`tools/compare_gpu_ref.py`), in the format of the `cpu_eval` example
//! plus `"generated": [ids]`.

use std::time::Instant;

use decodrs_api::Forward;
use decodrs_gguf::GgufFile;
use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::nv::{NvBackend, NvOptions};
use decodrs_gpu::Backend;
use decodrs_model::{GpuModel, GpuOptions, Hparams};
use decodrs_tok::{Tokenizer, VocabData};

const MIB: f64 = 1048576.0;

/// A long, real document for the prefill measurements: this crate's own
/// specification and reference implementation (~12 000 tokens).
const DOCUMENT: &str = concat!(include_str!("../src/lib.rs"), "\n", include_str!("../src/cpu.rs"));

struct Args {
    path: String,
    n_ctx: usize,
    chunk: usize,
    backend: String,
    exact: bool,
    profile: bool,
    tokens: Vec<u32>,
    top: usize,
    gen: Option<usize>,
    stepwise: bool,
    no_mtp: bool,
    run: Option<String>,
}

fn parse_args() -> Args {
    let mut it = std::env::args().skip(1);
    let mut a = Args { path: String::new(), n_ctx: 8704, chunk: 256, backend: "nv".into(), exact: false, profile: false, tokens: Vec::new(), top: 20, gen: None, stepwise: false, no_mtp: false, run: None };
    let num = |v: Option<String>, what: &str| -> usize { v.and_then(|s| s.parse().ok()).unwrap_or_else(|| panic!("{what} needs a number")) };
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--n-ctx" => a.n_ctx = num(it.next(), "--n-ctx"),
            "--chunk" => a.chunk = num(it.next(), "--chunk"),
            "--top" => a.top = num(it.next(), "--top"),
            "--gen" => a.gen = Some(num(it.next(), "--gen")),
            "--backend" => a.backend = it.next().expect("--backend nv|cpu"),
            "--exact" => a.exact = true,
            "--profile" => a.profile = true,
            "--stepwise" => a.stepwise = true,
            "--no-mtp" => a.no_mtp = true,
            "--run" => a.run = Some(it.next().expect("--run RUN.json")),
            "--tokens" => {
                let v = it.next().expect("--tokens IDS");
                a.tokens = v.split(',').filter(|p| !p.is_empty()).map(|p| p.trim().parse().unwrap_or_else(|_| panic!("bad token id '{p}'"))).collect();
            }
            other if a.path.is_empty() && !other.starts_with("--") => a.path = other.to_string(),
            other => panic!("unknown argument '{other}'"),
        }
    }
    if a.path.is_empty() {
        eprintln!("usage: gpu_eval MODEL.gguf [--n-ctx N] [--chunk N] [--backend nv|cpu] [--exact] [--profile] [--tokens IDS [--top N] [--gen N] [--stepwise]]");
        std::process::exit(2);
    }
    a
}

/// `VocabData` from the GGUF `tokenizer.ggml.*` metadata.
fn vocab(g: &GgufFile) -> VocabData {
    let strs = |k: &str| g.meta_str_array(k).map(|v| v.to_vec()).unwrap_or_default();
    VocabData {
        model: g.meta_str("tokenizer.ggml.model").unwrap_or_default().to_string(),
        pre: g.meta_str("tokenizer.ggml.pre").unwrap_or_default().to_string(),
        tokens: strs("tokenizer.ggml.tokens").into_iter().map(String::into_bytes).collect(),
        token_types: g.meta_i64_array("tokenizer.ggml.token_type").unwrap_or_default().into_iter().map(|t| t as i32).collect(),
        merges: strs("tokenizer.ggml.merges"),
        bos_id: g.meta_u32("tokenizer.ggml.bos_token_id"),
        eos_id: g.meta_u32("tokenizer.ggml.eos_token_id"),
        eot_id: g.meta_u32("tokenizer.ggml.eot_token_id"),
        eom_id: g.meta_u32("tokenizer.ggml.eom_token_id"),
        pad_id: g.meta_u32("tokenizer.ggml.padding_token_id"),
        fim_pad_id: g.meta_u32("tokenizer.ggml.fim_pad_token_id"),
        fim_rep_id: g.meta_u32("tokenizer.ggml.fim_rep_token_id"),
        fim_sep_id: g.meta_u32("tokenizer.ggml.fim_sep_token_id"),
        add_bos: g.meta_bool("tokenizer.ggml.add_bos_token").unwrap_or(false),
    }
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &l) in logits.iter().enumerate() {
        if l > logits[best] {
            best = i;
        }
    }
    best as u32
}

/// Greedy decode of up to `n` tokens starting from `logits`. Returns the
/// ids and the seconds spent (eval + logits download + host argmax).
fn generate<M: Forward>(m: &mut M, tok: Option<&Tokenizer>, mut logits: Vec<f32>, n: usize) -> (Vec<u32>, f64) {
    let mut out = Vec::new();
    let t0 = Instant::now();
    for _ in 0..n {
        let id = argmax(&logits);
        if tok.is_some_and(|t| t.is_eog(id)) || m.n_past() >= m.n_ctx() {
            break;
        }
        out.push(id);
        logits = m.eval(&[id]).expect("eval");
    }
    (out, t0.elapsed().as_secs_f64())
}

/// Greedy decode with the draft head: draft one token after each sampled
/// token and evaluate both in one pass. Returns the ids (the same as
/// [`generate`] gives), the seconds, and (drafts made, drafts accepted).
fn generate_draft<M: Forward>(m: &mut M, tok: Option<&Tokenizer>, mut logits: Vec<f32>, n: usize) -> (Vec<u32>, f64, (usize, usize)) {
    let mut out = Vec::new();
    let (mut made, mut accepted) = (0usize, 0usize);
    let t0 = Instant::now();
    let mut id = argmax(&logits);
    while out.len() < n {
        if tok.is_some_and(|t| t.is_eog(id)) || m.n_past() >= m.n_ctx() {
            break;
        }
        out.push(id);
        match if out.len() < n { m.draft(id).expect("draft") } else { None } {
            None => {
                logits = m.eval(&[id]).expect("eval");
                id = argmax(&logits);
            }
            Some(d) => {
                made += 1;
                logits = m.eval_draft(id, d).expect("eval_draft");
                let next = argmax(&logits);
                if next == d && !tok.is_some_and(|t| t.is_eog(d)) {
                    accepted += 1;
                    out.push(d);
                    logits = m.accept_draft().expect("accept_draft");
                    id = argmax(&logits);
                } else {
                    m.reject_draft();
                    id = next;
                }
            }
        }
    }
    out.truncate(n);
    (out, t0.elapsed().as_secs_f64(), (made, accepted))
}

/// Re-evaluate `prompt` from scratch and decode with the draft head; check
/// the tokens against the plain decode `want`.
fn draft_run<B: Backend + Send>(m: &mut GpuModel<B>, tok: &Tokenizer, prompt: &[u32], want: &[u32], n: usize) {
    if !m.has_draft_head() {
        return;
    }
    m.reset();
    let logits = m.eval(prompt).expect("eval");
    let (ids, dt, (made, acc)) = generate_draft(m, Some(tok), logits, n);
    println!(
        "drafted decode: {} tokens in {:.3} s = {:.1} tok/s; draft acceptance = {:.5} ({:5} accepted / {:5} generated), mean len = {:5.2}; tokens {} the plain decode",
        ids.len(),
        dt,
        ids.len() as f64 / dt,
        acc as f64 / made.max(1) as f64,
        acc,
        made,
        1.0 + acc as f64 / made.max(1) as f64,
        if ids == want { "identical to" } else { "DIFFER from" }
    );
}

fn print_top(logits: &[f32], top: usize, tok: Option<&Tokenizer>) -> Vec<String> {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = max + logits.iter().map(|&l| (l as f64 - max).exp()).sum::<f64>().ln();
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    idx.truncate(top);
    for &i in idx.iter().take(20) {
        let piece = tok.map(|t| String::from_utf8_lossy(t.token_bytes(i as u32)).into_owned()).unwrap_or_default();
        println!("{i:>7} logit {:>10.5} logprob {:>10.5}  {piece:?}", logits[i], logits[i] as f64 - lse);
    }
    idx.iter().map(|&i| format!("{{\"id\":{i},\"logit\":{},\"logprob\":{}}}", logits[i], logits[i] as f64 - lse)).collect()
}

fn run<B: Backend + Send>(args: &Args, be: B, mem_now: &dyn Fn(&B) -> Option<(usize, usize)>) {
    let g = GgufFile::open(std::path::Path::new(&args.path)).expect("open GGUF");
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let tok = Tokenizer::new(vocab(&g)).ok();
    let plan = decodrs_model::mem_plan_with(&g, &hp, args.chunk, !args.no_mtp);
    drop(g);
    println!(
        "plan: weights {:.0} MiB, draft head {:.0} MiB, recurrent state {:.1} MiB (= one snapshot), scratch {:.0} MiB, {} bytes per context token",
        plan.weights as f64 / MIB,
        plan.mtp as f64 / MIB,
        plan.state as f64 / MIB,
        plan.arena as f64 / MIB,
        plan.per_ctx_token
    );
    let before = mem_now(&be);
    let opts = GpuOptions { chunk: args.chunk, mtp: !args.no_mtp, ..GpuOptions::new(args.n_ctx) };
    if let Some((free, total)) = before {
        println!(
            "device: {:.0} MiB free of {:.0} MiB; with {:.0} MiB kept free the largest n_ctx is {} (or {} with 4 snapshots)",
            free as f64 / MIB,
            total as f64 / MIB,
            opts.reserve as f64 / MIB,
            plan.max_ctx(free, opts.reserve, 0),
            plan.max_ctx(free, opts.reserve, 4)
        );
    }
    let mut m = match GpuModel::load_with(&args.path, be, opts) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("load failed: {e}");
            std::process::exit(1);
        }
    };
    let rep = m.load_report().clone();
    println!(
        "loaded in {:.2} s: {:.0} MiB of weights uploaded ({:.2} GB/s), n_ctx {}, device memory used {:.0} MiB",
        rep.seconds,
        rep.weights as f64 / MIB,
        rep.weights as f64 / 1e9 / rep.seconds,
        args.n_ctx,
        rep.device_bytes() as f64 / MIB
    );

    if let Some(run) = &args.run {
        run_mode(&mut m, run);
        return;
    }
    if !args.tokens.is_empty() {
        tokens_mode(args, &mut m, tok.as_ref());
        return;
    }
    let Some(tok) = tok else {
        eprintln!("the GGUF has no usable tokenizer metadata; use --tokens");
        std::process::exit(1);
    };
    bench(args, &mut m, &tok, mem_now, before);
}

/// `--run RUN.json` (`{"prompt": [ids], "gen": [ids]}`, see the `mtp_accept`
/// example): teacher-force the recorded generation, draft at every generated
/// position, and print what `mtp_accept` prints for the CPU reference.
fn run_mode<B: Backend + Send>(m: &mut GpuModel<B>, run: &str) {
    let text = std::fs::read_to_string(run).expect("read run file");
    let ids = |key: &str| -> Vec<u32> {
        let at = text.find(&format!("\"{key}\"")).unwrap_or_else(|| panic!("no key {key}"));
        let open = text[at..].find('[').unwrap() + at;
        let close = text[open..].find(']').unwrap() + open;
        text[open + 1..close].split(',').filter(|s| !s.trim().is_empty()).map(|s| s.trim().parse().expect("token id")).collect()
    };
    let (prompt, gen) = (ids("prompt"), ids("gen"));
    let np = prompt.len();
    if std::env::var("RUN_BENCH").is_ok() {
        // decode speed on the recorded prompt: plain, drafted, and a drafted profile
        let logits = m.eval(&prompt).expect("eval");
        let (ids0, dt) = generate(m, None, logits, 200);
        println!("plain decode at depth {np}: {} tokens in {dt:.3} s = {:.1} tok/s", ids0.len(), ids0.len() as f64 / dt);
        m.reset();
        let logits = m.eval(&prompt).expect("eval");
        let (ids1, dt, (made, acc)) = generate_draft(m, None, logits, 200);
        println!("drafted decode: {} tokens in {dt:.3} s = {:.1} tok/s, {acc}/{made} accepted, {:.2} ms per cycle, tokens {}", ids1.len(), ids1.len() as f64 / dt, dt * 1e3 / made as f64, if ids0 == ids1 { "identical" } else { "DIFFER" });
        // what the pieces cost, teacher-forced on the plain run's tokens:
        // a plain pass, a draft pass whose guess is wrong, one whose guess is
        // right, and the draft step itself
        let n = ids0.len() - (ids0.len() % 2);
        let time = |m: &mut GpuModel<B>, f: &mut dyn FnMut(&mut GpuModel<B>)| {
            m.reset();
            m.eval(&prompt).expect("eval");
            let t = Instant::now();
            f(m);
            m.backend_mut().sync().ok();
            t.elapsed().as_secs_f64() * 1e3
        };
        let t_plain = time(m, &mut |m| ids0[..n].iter().for_each(|t| drop(m.eval(&[*t]).unwrap()))) / n as f64;
        let t_rej = time(m, &mut |m| {
            for t in &ids0[..n] {
                m.eval_draft(*t, t ^ 1).unwrap();
                m.reject_draft();
            }
        }) / n as f64;
        let t_acc = time(m, &mut |m| {
            for pair in ids0[..n].chunks(2) {
                m.eval_draft(pair[0], pair[1]).unwrap();
                m.accept_draft().unwrap();
            }
        }) / (n / 2) as f64;
        let t_draft = time(m, &mut |m| {
            for t in &ids0[..n] {
                m.draft(*t).unwrap();
                m.eval(&[*t]).unwrap();
            }
        }) / n as f64
            - t_plain;
        println!(
            "ms per pass at depth {np}: plain 1 token {t_plain:.2}; [token, wrong draft] + reject {t_rej:.2} (rejecting costs {:.2} over a plain pass, nothing by itself); [token, right draft] + accept {t_acc:.2} for 2 tokens; draft step {t_draft:.2}",
            t_rej - t_plain
        );
        m.reset();
        let logits = m.eval(&prompt).expect("eval");
        m.set_profiling(true);
        let (_, pdt, (made, _)) = generate_draft(m, None, logits, 60);
        let prof = m.profile().cloned().unwrap();
        m.set_profiling(false);
        let cycles = made.max(1) as f64;
        let total = prof.total();
        let mut ops = prof.ops.clone();
        ops.sort_by(|a, b| b.2.total_cmp(&a.2));
        for (name, calls, secs) in &ops {
            println!("{:<24} {:>6.1} {:>10.1} {:>9.1} {:>6.1}%", name, *calls as f64 / cycles, secs / *calls as f64 * 1e6, secs / cycles * 1e6, secs / total * 100.0);
        }
        println!("{:<24} {:>6} {:>10} {:>9.1}  (wall {:.1} us/cycle)", "total", "", "", total / cycles * 1e6, pdt / cycles * 1e6);
        return;
    }
    let mut logits = m.eval(&prompt).expect("eval");
    let mut draft = Vec::with_capacity(gen.len());
    let mut same_argmax = 0usize;
    for &tok in &gen {
        same_argmax += (argmax(&logits) == tok) as usize;
        draft.push(m.draft(tok).expect("draft").expect("model has no draft head"));
        logits = m.eval(&[tok]).expect("eval");
    }
    let hits_all = (0..gen.len() - 1).filter(|&i| draft[i] == gen[i + 1]).count();
    let (mut i, mut made, mut accepted) = (0usize, 0usize, 0usize);
    while i + 1 < gen.len() {
        made += 1;
        if draft[i] == gen[i + 1] {
            accepted += 1;
            i += 2;
        } else {
            i += 1;
        }
    }
    println!("trunk: {same_argmax} of {} recorded tokens are this model's arg-max", gen.len());
    println!("draft acceptance = {:.5} ({:5} accepted / {:5} generated), mean len = {:5.2}", accepted as f64 / made.max(1) as f64, accepted, made, 1.0 + accepted as f64 / made.max(1) as f64);
    println!("all positions: {hits_all} of {} drafts equal the next token ({:.4})", gen.len() - 1, hits_all as f64 / (gen.len() - 1) as f64);
    let d: Vec<String> = draft.iter().enumerate().map(|(i, d)| format!("[{}, {d}]", np + i)).collect();
    println!("{{\"n_prompt\": {np}, \"made\": {made}, \"accepted\": {accepted}, \"drafts\": [{}]}}", d.join(", "));
}

fn tokens_mode<B: Backend + Send>(args: &Args, m: &mut GpuModel<B>, tok: Option<&Tokenizer>) {
    let t0 = Instant::now();
    let logits = if args.stepwise {
        let mut last = Vec::new();
        for &t in &args.tokens {
            last = m.eval(&[t]).expect("eval");
        }
        last
    } else {
        m.eval(&args.tokens).expect("eval")
    };
    let dt = t0.elapsed().as_secs_f64();
    eprintln!("eval {} tokens ({}) in {:.3}s = {:.1} tok/s", args.tokens.len(), if args.stepwise { "stepwise" } else { "chunked" }, dt, args.tokens.len() as f64 / dt);
    let items = print_top(&logits, args.top, tok);
    let (generated, gdt) = generate(m, tok, logits, args.gen.unwrap_or(0));
    if !generated.is_empty() {
        eprintln!("generated {} tokens in {:.3}s = {:.1} tok/s", generated.len(), gdt, generated.len() as f64 / gdt);
        if let Some(t) = tok {
            println!("text: {:?}", String::from_utf8_lossy(&t.decode(&generated)));
        }
    }
    if let Ok((free, total)) = m.backend().mem_info() {
        if free != usize::MAX {
            eprintln!("device memory now: {:.0} MiB free of {:.0} MiB", free as f64 / MIB, total as f64 / MIB);
        }
    }
    let ids: Vec<String> = generated.iter().map(|t| t.to_string()).collect();
    println!("{{\"n_tokens\":{},\"seconds\":{dt},\"top\":[{}],\"generated\":[{}]}}", args.tokens.len(), items.join(","), ids.join(","));
}

/// `<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`
/// with `user = head + the first `doc_tokens` tokens of DOCUMENT + tail`.
fn chat_prompt(tok: &Tokenizer, head: &str, doc_tokens: usize, tail: &str) -> Vec<u32> {
    let mut ids = tok.encode(&format!("<|im_start|>user\n{head}"), true);
    if doc_tokens > 0 {
        let doc = tok.encode(DOCUMENT, false);
        ids.extend_from_slice(&doc[..doc_tokens.min(doc.len())]);
    }
    ids.extend(tok.encode(&format!("{tail}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"), true));
    ids
}

fn bench<B: Backend + Send>(args: &Args, m: &mut GpuModel<B>, tok: &Tokenizer, mem_now: &dyn Fn(&B) -> Option<(usize, usize)>, before: Option<(usize, usize)>) {
    let n_gen = args.gen.unwrap_or(200);
    let show = |ids: &[u32]| String::from_utf8_lossy(&tok.decode(ids)).into_owned();

    // warm up: first use JITs nothing, but grows the backend's scratch buffers
    m.eval(&[0, 1, 2, 3, 4, 5, 6, 7]).expect("eval");
    m.eval(&[0]).expect("eval");
    m.reset();

    // ---- shallow decode
    let prompt = chat_prompt(tok, "Explain in a few sentences why the sky is blue during the day and red at sunset.", 0, "");
    let t0 = Instant::now();
    let logits = m.eval(&prompt).expect("eval");
    let dt = t0.elapsed().as_secs_f64();
    println!("\n== short chat prompt: {} tokens in {:.3} s", prompt.len(), dt);
    let (ids, gdt) = generate(m, Some(tok), logits, n_gen);
    println!("decode at depth {}..{}: {} tokens in {:.3} s = {:.1} tok/s", prompt.len(), m.n_past(), ids.len(), gdt, ids.len() as f64 / gdt);
    println!("text: {}", show(&ids));
    draft_run(m, tok, &prompt, &ids, n_gen);

    if args.profile {
        // one decode step, op by op (each op synchronised: the sum exceeds the free-running time)
        let logits = m.eval(&[198]).expect("eval");
        m.set_profiling(true);
        let n = 20;
        let (ids, pdt) = generate(m, None, logits, n);
        let prof = m.profile().cloned().unwrap();
        m.set_profiling(false);
        let steps = ids.len() as f64;
        println!("\n== per-op profile of one decode step (mean of {} steps, every op followed by a sync; depth {})", ids.len(), m.n_past());
        println!("{:<24} {:>6} {:>10} {:>9} {:>7}", "op", "calls", "us/call", "us/step", "share");
        let total = prof.total();
        let mut ops = prof.ops.clone();
        ops.sort_by(|a, b| b.2.total_cmp(&a.2));
        for (name, calls, secs) in &ops {
            println!("{:<24} {:>6.0} {:>10.1} {:>9.1} {:>6.1}%", name, *calls as f64 / steps, secs / *calls as f64 * 1e6, secs / steps * 1e6, secs / total * 100.0);
        }
        println!("{:<24} {:>6} {:>10} {:>9.1}  (wall {:.1} us/step incl. host argmax)", "total", "", "", total / steps * 1e6, pdt / steps * 1e6);

        if m.has_draft_head() {
            // draft cycles (draft step + two-token pass), op by op
            let logits = m.eval(&[198]).expect("eval");
            m.set_profiling(true);
            let (ids, pdt, (made, acc)) = generate_draft(m, None, logits, 40);
            let prof = m.profile().cloned().unwrap();
            m.set_profiling(false);
            let cycles = made.max(1) as f64;
            println!("\n== per-op profile of one draft cycle (mean of {made} cycles, {acc} accepted, {} tokens; every op followed by a sync)", ids.len());
            println!("{:<24} {:>6} {:>10} {:>9} {:>7}", "op", "calls", "us/call", "us/cycle", "share");
            let total = prof.total();
            let mut ops = prof.ops.clone();
            ops.sort_by(|a, b| b.2.total_cmp(&a.2));
            for (name, calls, secs) in &ops {
                println!("{:<24} {:>6.1} {:>10.1} {:>9.1} {:>6.1}%", name, *calls as f64 / cycles, secs / *calls as f64 * 1e6, secs / cycles * 1e6, secs / total * 100.0);
            }
            println!("{:<24} {:>6} {:>10} {:>9.1}  (wall {:.1} us/cycle incl. host argmax)", "total", "", "", total / cycles * 1e6, pdt / cycles * 1e6);
        }

        // one prefill pass, op by op
        let doc = tok.encode(DOCUMENT, false);
        let n = args.chunk.min(m.n_ctx() - m.n_past()).min(doc.len());
        let depth = m.n_past();
        m.set_profiling(true);
        m.eval(&doc[..n]).expect("eval");
        let prof = m.profile().cloned().unwrap();
        m.set_profiling(false);
        println!("\n== per-op profile of one prefill pass of {n} tokens at depth {depth} (every op followed by a sync)");
        println!("{:<24} {:>6} {:>10} {:>9} {:>7}", "op", "calls", "us/call", "ms/pass", "share");
        let total = prof.total();
        let mut ops = prof.ops.clone();
        ops.sort_by(|a, b| b.2.total_cmp(&a.2));
        for (name, calls, secs) in &ops {
            println!("{:<24} {:>6} {:>10.1} {:>9.2} {:>6.1}%", name, calls, secs / *calls as f64 * 1e6, secs * 1e3, secs / total * 100.0);
        }
        println!("{:<24} {:>6} {:>10} {:>9.2}  = {:.0} tok/s", "total", "", "", total * 1e3, n as f64 / total);
    }

    // ---- prefill ~2000 tokens, then a short generation
    for (doc_tokens, gen, label) in [(2000usize, 60usize, "~2000-token prompt"), (8000, n_gen, "~8000-token prompt")] {
        let prompt = chat_prompt(
            tok,
            "Below is the specification and reference implementation of a neural network forward pass.\n\n",
            doc_tokens,
            "\n\nSummarise in three sentences what this code and documentation are about.",
        );
        if prompt.len() + gen > m.n_ctx() {
            println!("\n== {label}: skipped, {} tokens + {gen} do not fit n_ctx {}", prompt.len(), m.n_ctx());
            continue;
        }
        m.reset();
        let t0 = Instant::now();
        let logits = m.eval(&prompt).expect("eval");
        let dt = t0.elapsed().as_secs_f64();
        println!("\n== {label}: prefill {} tokens in {:.3} s = {:.0} tok/s (passes of {} tokens)", prompt.len(), dt, prompt.len() as f64 / dt, args.chunk);
        let (ids, gdt) = generate(m, Some(tok), logits, gen);
        println!("decode at depth {}..{}: {} tokens in {:.3} s = {:.1} tok/s", prompt.len(), m.n_past(), ids.len(), gdt, ids.len() as f64 / gdt);
        println!("text: {}", show(&ids));
        draft_run(m, tok, &prompt, &ids, gen);
        if args.profile && m.has_draft_head() && doc_tokens >= 8000 {
            let logits = m.eval(&[198]).expect("eval");
            m.set_profiling(true);
            let (ids, pdt, (made, acc)) = generate_draft(m, None, logits, 40);
            let prof = m.profile().cloned().unwrap();
            m.set_profiling(false);
            let cycles = made.max(1) as f64;
            println!("\n== per-op profile of one draft cycle at depth {} (mean of {made} cycles, {acc} accepted, {} tokens)", m.n_past(), ids.len());
            let total = prof.total();
            let mut ops = prof.ops.clone();
            ops.sort_by(|a, b| b.2.total_cmp(&a.2));
            for (name, calls, secs) in &ops {
                println!("{:<24} {:>6.1} {:>10.1} {:>9.1} {:>6.1}%", name, *calls as f64 / cycles, secs / *calls as f64 * 1e6, secs / cycles * 1e6, secs / total * 100.0);
            }
            println!("{:<24} {:>6} {:>10} {:>9.1}  (wall {:.1} us/cycle incl. host argmax)", "total", "", "", total / cycles * 1e6, pdt / cycles * 1e6);
        }
    }

    // ---- snapshot cost
    let t0 = Instant::now();
    let snap = m.snapshot().expect("snapshot");
    m.backend_mut().sync().ok();
    let t_snap = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    m.restore(snap).expect("restore");
    m.backend_mut().sync().ok();
    let t_restore = t0.elapsed().as_secs_f64();
    if let (Some((free0, _)), Some((free1, total))) = (before, mem_now(m.backend())) {
        println!(
            "\ndevice memory: {:.0} MiB used by this process with one snapshot held ({:.0} MiB free of {:.0} MiB)",
            (free0 - free1) as f64 / MIB,
            free1 as f64 / MIB,
            total as f64 / MIB
        );
    }
    m.drop_snapshot(snap);
    let t0 = Instant::now();
    m.reset();
    m.backend_mut().sync().ok();
    println!(
        "snapshot: {:.1} MiB, taken in {:.2} ms, restored in {:.2} ms; reset in {:.2} ms",
        m.bytes_per_snapshot() as f64 / MIB,
        t_snap * 1e3,
        t_restore * 1e3,
        t0.elapsed().as_secs_f64() * 1e3
    );
}

fn main() {
    let args = parse_args();
    match args.backend.as_str() {
        "nv" => {
            let mut o = NvOptions::default();
            if args.exact {
                o.mma_min_tokens = usize::MAX;
            }
            let be = match NvBackend::with_options(o) {
                Ok(be) => be,
                Err(e) => {
                    eprintln!("no NVIDIA backend: {e}");
                    std::process::exit(1);
                }
            };
            let i = be.info();
            println!("backend: nv, {} (sm_{}{}, {:.1} GiB)", i.name, i.cc_major, i.cc_minor, i.total_mem as f64 / (1u64 << 30) as f64);
            run(&args, be, &|b: &NvBackend| b.mem_info().ok());
        }
        "nv2" => {
            let be = decodrs_gpu::nv2::Nv2Backend::with_options(Default::default()).expect("two NVIDIA devices");
            println!("backend: nv2 (two devices, layers split)");
            run(&args, be, &|b| b.mem_info().ok());
        }
        "cpu" => {
            println!("backend: cpu (scalar oracle; slow)");
            run(&args, CpuBackend::new(), &|_| None);
        }
        other => panic!("unknown backend '{other}'"),
    }
}
