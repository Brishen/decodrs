//! `decodrs-server` binary: OpenAI-compatible server for Ternary-Bonsai-2-27B.
//!
//! Accepts the llama-server flags the runbook launchers pass (`-ngl`, `-fa`,
//! `-ctk`, `-ctv`, `--jinja`, `-np`, `--spec-*`, ...) so the same launch line
//! works; the ones that have no meaning here are ignored.

use std::sync::Arc;

use decodrs_api::{Engine, Forward, GenParams};
use decodrs_chat::ChatDefaults;
use decodrs_engine::{CacheConfig, CpuForward, ModelEngine};
use decodrs_server::mock::MockEngine;
use decodrs_server::{router, ServerConfig};

mod dflash_q4;
mod mtp_q4;
mod sched_engine;
mod sched_ink;
mod sched_q3;
mod sched_q4;
use clap::{CommandFactory, FromArgMatches, Parser};

#[derive(Parser, Debug)]
#[command(
    name = "decodrs-server",
    about = "OpenAI-compatible server (llama-server --jinja compatible subset)"
)]
struct Args {
    /// YAML file with option defaults (keys are long option names). Without
    /// this: ./config.yaml, then ~/.config/decodrs/config.yaml, if present.
    #[arg(long, env = "DECODRS_CONFIG", value_name = "FILE")]
    config: Option<String>,
    /// Print the effective settings (command line, environment, config file,
    /// defaults) as YAML and exit.
    #[arg(long)]
    print_config: bool,
    /// API key clients must send as `Authorization: Bearer <key>` or
    /// `x-api-key: <key>` (supports `label:secret` or bare `secret`; repeat or
    /// comma-separate for several). /health stays open. Unset: no check.
    #[arg(long, env = "DECODRS_API_KEY", value_delimiter = ',', value_name = "KEY")]
    api_key: Vec<String>,
    /// Hot-reloadable file of API keys (one `label:secret` or bare `secret`
    /// per line, `#` comments ignored). Add/revoke keys without restarting.
    #[arg(long, env = "DECODRS_API_KEY_FILE", value_name = "FILE")]
    api_key_file: Option<std::path::PathBuf>,
    /// Generate a fresh 256-bit API key on startup and print it once to stderr
    /// (can be combined with `--api-key` or `--api-key-file`).
    #[arg(long)]
    generate_api_key: bool,
    /// Allowed CORS origins (e.g. `*` or `https://chat.example.com`; repeat or
    /// comma-separate). Handles OPTIONS preflight before auth. Unset: no CORS.
    #[arg(long, env = "DECODRS_CORS_ORIGIN", value_delimiter = ',', value_name = "ORIGIN")]
    cors_origin: Vec<String>,
    /// Per-key sliding-window request rate limit (requests per minute; 429 when
    /// exceeded). Unset: unlimited.
    #[arg(long, env = "DECODRS_RATE_LIMIT_RPM", value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    rate_limit_rpm: Option<u32>,
    /// Maximum concurrent in-flight requests per API key (429 when exceeded;
    /// held across SSE streams). Unset: unlimited.
    #[arg(long, env = "DECODRS_MAX_CONCURRENT_PER_KEY", value_name = "N", value_parser = clap::value_parser!(u64).range(1..))]
    max_concurrent_per_key: Option<u64>,
    /// Most tokens any request may generate; a larger max_tokens is clamped,
    /// and a request without one gets the context left, up to this. Unset: no cap.
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u64).range(1..))]
    max_tokens_cap: Option<u64>,
    /// Stop a generation after this many seconds (fractions allowed): it ends
    /// like a length limit (finish_reason "length"). Checked at each generated
    /// token, so reading a very long prompt is not interrupted. Unset: none.
    #[arg(long, value_name = "SECONDS", value_parser = decodrs_server::limits::parse_seconds)]
    request_timeout: Option<f64>,
    /// Log detail: quiet (start-up and errors), normal, debug (adds an access
    /// line per request and a note per generation).
    #[arg(long, default_value = "normal", value_parser = ["quiet", "normal", "debug"])]
    log_level: String,
    /// Address to listen on.
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// Port to listen on.
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// PEM certificate chain file to enable HTTPS (requires --tls-key;
    /// hot-reloaded on update).
    #[arg(long, alias = "ssl-cert-file", env = "DECODRS_TLS_CERT", value_name = "FILE")]
    tls_cert: Option<std::path::PathBuf>,
    /// PEM private key file for HTTPS (requires --tls-cert; PKCS#8, PKCS#1 RSA,
    /// or SEC1 EC).
    #[arg(long, alias = "ssl-key-file", env = "DECODRS_TLS_KEY", value_name = "FILE")]
    tls_key: Option<std::path::PathBuf>,
    /// PEM CA bundle to require and verify client certificates (mutual TLS;
    /// requires --tls-cert and --tls-key).
    #[arg(long, env = "DECODRS_TLS_CLIENT_CA", value_name = "FILE")]
    tls_client_ca: Option<std::path::PathBuf>,
    /// Path to the GGUF model. With a `models:` map in the config file: the
    /// model (a name of the map, or a path) to load at start-up.
    #[arg(short = 'm', long)]
    model: Option<String>,
    /// With a `models:` map in the config file: seconds a model may take to
    /// load before the request that asked for it fails.
    #[arg(long, default_value_t = 900.0, value_name = "SECONDS", value_parser = decodrs_server::limits::parse_seconds)]
    model_load_timeout: f64,
    /// With a `models:` map in the config file: unload the model after this
    /// many seconds without requests, freeing the cards. Unset: never.
    #[arg(long, value_name = "SECONDS", value_parser = decodrs_server::limits::parse_seconds)]
    model_idle_timeout: Option<f64>,
    /// Run as a model server of a router (`models:`): no config file; the
    /// router passes every setting on the command line.
    #[arg(long, hide = true)]
    router_child: bool,
    /// Context size in tokens (one slot, so this is also n_ctx_slot).
    #[arg(short = 'c', long = "ctx", alias = "ctx-size", default_value_t = 4096)]
    ctx: usize,
    /// Forward-pass backend.
    #[arg(long, default_value = "gpu", value_parser = ["cpu", "gpu", "gpu2"])]
    backend: String,
    /// Maximum number of prompt-cache snapshots (recurrent states; ~157 MB
    /// of VRAM each on the GPU backend). 0 = only reuse the live state.
    #[arg(long, default_value_t = 8)]
    snapshots: usize,
    /// Snapshot every N absolute positions during long prefills (0 = off;
    /// default 4096, 8192 for qwen4exp whose snapshots are 124 MiB).
    #[arg(long)]
    snapshot_interval: Option<usize>,
    /// qwen4exp models: one replica per card, one model over two cards, or
    /// by fit (auto | replica | split). qwen35 with `-np > 1` on gpu2: one
    /// replica per card (auto, replica) or one engine over both (split).
    #[arg(long, default_value = "auto")]
    placement: String,
    /// Tokens per forward call during prompt processing (default 512; 4096
    /// on `--backend gpu2`, whose two cards only overlap within one call).
    #[arg(long)]
    prefill_chunk: Option<usize>,
    /// Reasoning effort given to the chat template ("default" keeps the
    /// template default; this template accepts low / medium / xhigh).
    #[arg(long, default_value = "medium")]
    reasoning_effort: String,
    /// Thinking on|off|auto (like llama-server --reasoning).
    #[arg(long, default_value = "auto")]
    reasoning: String,
    /// Reasoning extraction: deepseek (reasoning_content) | none (inline in content).
    #[arg(long, default_value = "deepseek")]
    reasoning_format: String,
    /// Model name reported by /v1/models (defaults to the GGUF file name).
    #[arg(short = 'a', long)]
    alias: Option<String>,
    /// Serve the scripted MockEngine instead of a real model.
    #[arg(long)]
    mock: bool,
    /// Per-token delay for --mock, in milliseconds.
    #[arg(long, default_value_t = 0)]
    mock_delay_ms: u64,
    /// Log request bodies and rendered prompts to stderr.
    #[arg(long)]
    log_requests: bool,

    // --- sampling defaults (requests may override) ---
    /// Default temperature.
    #[arg(long)]
    temp: Option<f32>,
    /// Default top-p.
    #[arg(long)]
    top_p: Option<f32>,
    /// Default top-k (0 = disabled).
    #[arg(long)]
    top_k: Option<usize>,
    /// Default min-p (0 = disabled).
    #[arg(long)]
    min_p: Option<f32>,

    // --- llama-server flags accepted for launch-line compatibility ---
    /// Slots (-np). 1: one request at a time, with drafting. More: agentic
    /// serving on the GPU backends (several sequences per pass, a scheduler,
    /// a prefix cache shared between requests); `-c` is then the longest
    /// sequence, and `--backend gpu2` runs one replica per card.
    #[arg(long = "parallel", default_value_t = 1)]
    parallel: usize,
    /// With `-np` > 1 on two cards: which card a request goes to.
    #[arg(long, default_value = "balance", value_parser = ["affinity", "balance"])]
    route: String,
    /// With `-np` > 1 on two cards: do not warm the idle card with a long
    /// prompt the other card is evaluating.
    #[arg(long)]
    no_mirror: bool,
    /// With `-np` > 1: decode rows of each sequence read the whole cache
    /// themselves (the exact-score decode attention) instead of sharing the
    /// read of a common prefix.
    #[arg(long)]
    no_shared_attention: bool,
    /// With `-np` > 1: rows per pass while some sequence is generating.
    /// More rows: prompts are evaluated faster, generating sequences step slower.
    #[arg(long, default_value_t = 128)]
    mixed_rows: usize,
    /// (-ngl) ignored.
    #[arg(long = "n-gpu-layers", alias = "gpu-layers", hide = true)]
    n_gpu_layers: Option<String>,
    /// (-fa [on|off|auto]) ignored.
    #[arg(long = "flash-attn", num_args = 0..=1, hide = true)]
    flash_attn: Option<Option<String>>,
    /// (-ctk) ignored.
    #[arg(long = "cache-type-k", hide = true)]
    cache_type_k: Option<String>,
    /// (-ctv) ignored.
    #[arg(long = "cache-type-v", hide = true)]
    cache_type_v: Option<String>,
    /// Ignored (the chat template is always applied with Jinja).
    #[arg(long, hide = true)]
    jinja: bool,
    /// Speculative decoding: `draft-mtp` drafts one token per step with the
    /// model's MTP head and verifies it in the same pass (the default when
    /// the model has such a head; the output is the same either way);
    /// `none` turns drafting off and does not load the head.
    #[arg(long)]
    spec_type: Option<String>,
    /// Tokens drafted per step: 0 turns drafting off; one token is drafted
    /// whatever larger value is given.
    #[arg(long)]
    spec_draft_n_max: Option<String>,
    /// Same as `--spec-type none`.
    #[arg(long)]
    no_draft: bool,
    /// A small model of the same tokenizer that drafts tokens for this one
    /// (`-md`; qwen35, one slot): it guesses up to `--spec-draft-n-max`
    /// tokens (default 4, at most 8) and the model verifies them in one pass.
    /// The output is the model's own either way.
    #[arg(long)]
    model_draft: Option<String>,
    /// The model's vision projector (`mmproj` GGUF; qwen35 with a
    /// qwen3vl_merger projector, one slot): chat messages may then carry
    /// images (`image_url` parts with data: URIs).
    #[arg(long)]
    mmproj: Option<String>,
    /// Most tokens per image (default 2116 = 46 x 46, llama.cpp's default)
    #[arg(long)]
    image_max_tokens: Option<usize>,
    /// Fewest tokens per image (default 8)
    #[arg(long)]
    image_min_tokens: Option<usize>,
}

/// Whether to draft, from `--spec-type` / `--spec-draft-n-max` / `--no-draft`
/// (with a note for requests this server does not implement).
fn want_draft(args: &Args) -> (bool, Vec<String>) {
    let mut notes = Vec::new();
    let mut on = !args.no_draft;
    if args.model_draft.is_some() {
        if args.spec_draft_n_max.as_deref() == Some("0") || matches!(args.spec_type.as_deref(), Some("none") | Some("off")) {
            on = false;
        }
        return (on, notes);
    }
    match args.spec_type.as_deref() {
        None | Some("draft-mtp") => {}
        Some("none") | Some("off") => on = false,
        Some(other) => notes.push(format!("--spec-type {other} is not implemented (only draft-mtp); drafting with the model's MTP head if it has one")),
    }
    if let Some(v) = &args.spec_draft_n_max {
        let max = decodrs_model::gpu::MAX_LOGIT_ROWS - 1;
        match v.parse::<usize>() {
            Ok(0) => on = false,
            Ok(n) if n <= max => {}
            Ok(n) => notes.push(format!("--spec-draft-n-max {n}: at most {max} tokens are drafted per step")),
            Err(_) => notes.push(format!("--spec-draft-n-max {v}: not a number, ignored")),
        }
    }
    (on, notes)
}

/// True when `path` is a PTQ1_0 GGUF (checked from `token_embd.weight` metadata only).
fn is_ptq_gguf(path: &str) -> bool {
    decodrs_gguf::GgufFile::open(std::path::Path::new(path))
        .ok()
        .and_then(|g| g.tensor("token_embd.weight").map(|t| t.ggml_type == decodrs_gguf::ggml_type::PTQ1_0))
        .unwrap_or(false)
}

/// Tokens drafted per pass: clamped to `MAX_LOGIT_ROWS - 1`; `Session` further
/// clamps to the loaded model's `Forward::max_drafts()`.
fn draft_width(args: &Args) -> usize {
    let max = decodrs_model::gpu::MAX_LOGIT_ROWS - 1;
    if args.model_draft.is_some() {
        return args.spec_draft_n_max.as_deref().and_then(|v| v.parse::<usize>().ok()).unwrap_or(4).clamp(1, max);
    }
    let default_n = match args.model.as_deref() {
        Some(p) if !is_ptq_gguf(p) => 4,
        _ => 1,
    };
    args.spec_draft_n_max.as_deref().and_then(|v| v.parse::<usize>().ok()).unwrap_or(default_n).clamp(1, max)
}

/// Map llama-server's multi-letter single-dash flags to long options clap
/// understands (`-ngl 99` -> `--n-gpu-layers 99`, `-fa=on` -> `--flash-attn=on`).
fn normalize_args(args: impl IntoIterator<Item = String>) -> Vec<String> {
    const MAP: &[(&str, &str)] = &[
        ("-ngl", "--n-gpu-layers"),
        ("-fa", "--flash-attn"),
        ("-ctk", "--cache-type-k"),
        ("-ctv", "--cache-type-v"),
        ("-np", "--parallel"),
        ("-md", "--model-draft"),
    ];
    args.into_iter()
        .map(|a| {
            for (short, long) in MAP {
                if a == *short {
                    return long.to_string();
                }
                if let Some(v) = a.strip_prefix(&format!("{short}=")) {
                    return format!("{long}={v}");
                }
            }
            a
        })
        .collect()
}

// ============================================================================
// INTEGRATION POINT (GPU): construct the GPU forward pass here.
// To target another GPU, construct `GpuModel` with a different `decodrs_gpu::Backend`.
// Everything else (tokenizer, prompt cache, sampler) is backend-independent.
// ============================================================================
/// `f` with the vision projector of `--mmproj` (if given).
fn with_media<F: decodrs_model::media::ImageEval + 'static>(f: F, model_path: &str, args: &Args) -> Result<Box<dyn Forward>, String> {
    match image_store(model_path, args)? {
        Some(store) => Ok(Box::new(decodrs_model::MediaForward::new(f, store))),
        None => Ok(Box::new(f)),
    }
}

/// The vision projector of `--mmproj` on the first GPU (`None` without the
/// flag), as an image store the forward passes and the request threads share.
fn image_store(model_path: &str, args: &Args) -> Result<Option<decodrs_model::media::ImageStore>, String> {
    let Some(mm) = args.mmproj.as_deref() else { return Ok(None) };
    use decodrs_gpu::nv::{NvBackend, NvOptions};
    // an encoder on every card the model uses: images of concurrent
    // requests are encoded side by side
    let mut devs: Vec<i32> = if args.backend == "gpu2" { decodrs_gpu::nv2::Nv2Options::default().devices.to_vec() } else { vec![NvOptions::default().device] };
    // DECODRS_VISION_ENCODERS=1: one encoder only (~1 GB less on the second card)
    if let Some(n) = std::env::var("DECODRS_VISION_ENCODERS").ok().and_then(|v| v.parse::<usize>().ok()) {
        devs.truncate(n.max(1));
    }
    let mut encoders: Vec<decodrs_model::vision::VisionModel<NvBackend>> = Vec::new();
    for &dev in &devs {
        let be = NvBackend::with_options(NvOptions { device: dev, ..NvOptions::default() }).map_err(|e| e.to_string())?;
        let mut vision = decodrs_model::vision::VisionModel::load(mm, be).map_err(|e| format!("mmproj {mm}: {e}"))?;
        if let Some(n) = args.image_max_tokens {
            vision.hparams_mut().max_tokens = n.min(decodrs_model::media::MAX_IMAGE_TOKENS);
        }
        if let Some(n) = args.image_min_tokens {
            vision.hparams_mut().min_tokens = n;
        }
        encoders.push(vision);
    }
    let g = decodrs_gguf::GgufFile::open(std::path::Path::new(model_path)).map_err(|e| e.to_string())?;
    let hp = encoders[0].hparams().clone();
    if hp.proj_dim != decodrs_model::Hparams::from_gguf(&g).map_err(|e| e.to_string())?.n_embd {
        return Err(format!("mmproj {mm}: projects to width {}, which is not the model's", hp.proj_dim));
    }
    let (tok, _) = decodrs_engine::tokenizer_from_gguf(&g)?;
    let one = |s: &str| match tok.encode(s, true).as_slice() {
        [id] => Ok(*id),
        _ => Err(format!("the model's vocabulary has no single token {s}")),
    };
    let toks = decodrs_model::MediaTokens { begin: one("<|vision_start|>")?, end: one("<|vision_end|>")?, pad: one("<|image_pad|>")? };
    eprintln!(
        "srv    load_model: vision projector {mm}: {} blocks of {}, images of {}..{} tokens ({} px cells), an encoder on device(s) {devs:?}",
        hp.n_layer, hp.n_embd, hp.min_tokens, hp.max_tokens, hp.cell()
    );
    // the requests in flight each hold their images
    let keep = 2 * args.parallel.max(1) + 8;
    let encoders: Vec<Box<dyn decodrs_model::media::ImageEncoder>> = encoders.into_iter().map(|v| Box::new(v) as Box<dyn decodrs_model::media::ImageEncoder>).collect();
    Ok(Some(decodrs_model::media::ImageStore::new(encoders, toks, keep)))
}

fn gpu_forward<B>(path: &str, n_ctx: usize, draft: bool, wide: bool, open: impl Fn() -> decodrs_gpu::Result<B>, args: &Args) -> Result<Box<dyn Forward>, String>
where
    B: decodrs_gpu::Backend + Send + 'static,
{
    use decodrs_model::{GpuModel, GpuOptions, ModelError};
    let load = |mtp: bool| {
        let be = open().map_err(|e| ModelError::Device(e.to_string()))?;
        GpuModel::load_with(path, be, GpuOptions { mtp, wide: wide && mtp, ..GpuOptions::new(n_ctx) })
    };
    let model = match load(draft) {
        Ok(m) => m,
        // a draft head this build cannot load is not a reason to refuse the model
        Err(ModelError::Unsupported(why)) if draft => {
            let m = load(false).map_err(|_| format!("unsupported model: {why}"))?;
            eprintln!("srv    load_model: warning: the MTP draft head was not loaded ({why}); decoding without drafts");
            m
        }
        Err(e) => return Err(e.to_string()),
    };
    if model.has_draft_head() {
        eprintln!("srv    load_model: MTP draft head loaded: speculative decoding 'draft-mtp', up to {} drafted token(s) per step", model.max_drafts());
    } else if draft {
        eprintln!("srv    load_model: the model has no MTP draft head; decoding without drafts");
    }
    with_media(model, path, args)
}

/// The model with a separate draft model (`--model-draft`): the draft model
/// on one card of its own context (the second one with `--backend gpu2`).
fn pair_forward(path: &str, dpath: &str, args: &Args) -> Result<Box<dyn Forward>, String> {
    use decodrs_gpu::nv::{NvBackend, NvOptions};
    use decodrs_model::{DraftPair, GpuModel, GpuOptions};
    let n = draft_width(args);
    let opts = |n_ctx| GpuOptions { mtp: false, ..GpuOptions::new(n_ctx) };
    let draft_dev = if args.backend == "gpu2" { decodrs_gpu::nv2::Nv2Options::default().devices[1] } else { NvOptions::default().device };
    let draft = GpuModel::load_with(dpath, NvBackend::with_options(NvOptions { device: draft_dev, ..NvOptions::default() }).map_err(|e| e.to_string())?, opts(args.ctx)).map_err(|e| format!("draft model {dpath}: {e}"))?;
    let f: Box<dyn Forward> = if args.backend == "gpu2" {
        let be = decodrs_gpu::nv2::Nv2Backend::with_options(Default::default()).map_err(|e| e.to_string())?;
        let target = GpuModel::load_with(path, be, opts(args.ctx)).map_err(|e| e.to_string())?;
        with_media(DraftPair::new(target, draft, n)?, path, args)?
    } else {
        let target = GpuModel::load_with(path, NvBackend::new().map_err(|e| e.to_string())?, opts(args.ctx)).map_err(|e| e.to_string())?;
        with_media(DraftPair::new(target, draft, n)?, path, args)?
    };
    eprintln!("srv    load_model: draft model {dpath}: up to {n} drafted token(s) per step");
    Ok(f)
}

fn load_engine(args: &Args) -> Result<Arc<dyn Engine>, String> {
    let Some(path) = &args.model else {
        return Err("--model <gguf> is required (or use --mock)".into());
    };
    // Qwen4 / Qwen3.8-Flash-Next: scheduler, DFlash2, or built-in MTP (--spec-type draft-mtp)
    if sched_q4::is_qwen4(path) {
        let devices: &[i32] = if args.backend == "gpu2" { &[0, 1] } else { &[] };
        let route = if args.route == "affinity" { sched_engine::Route::Affinity } else { sched_engine::Route::Balance };
        let a = sched_engine::SchedArgs { path, n_ctx: args.ctx, parallel: args.parallel, snapshot_interval: args.snapshot_interval.unwrap_or(sched_q4::SNAPSHOT_INTERVAL), devices, route, mirror: !args.no_mirror, shared_attention: false, mixed_rows: args.mixed_rows, media: None };
        let mtp_n_max = if !args.no_draft && args.spec_type.as_deref() == Some("draft-mtp") {
            let n = args.spec_draft_n_max.as_deref().and_then(|v| v.parse::<usize>().ok()).unwrap_or(2);
            (n > 0).then_some(n)
        } else {
            None
        };
        let kv_q4 = args.cache_type_k.as_deref().is_some_and(|v| v.eq_ignore_ascii_case("q4_0"))
            || args.cache_type_v.as_deref().is_some_and(|v| v.eq_ignore_ascii_case("q4_0"));
        return if args.backend == "cpu" { sched_q4::cpu_replica(&a, mtp_n_max, kv_q4) } else { sched_q4::load(&a, &args.placement, mtp_n_max, kv_q4) };
    }
    // Inkling-2 and Qwen3 have no single-request engine: every -np goes through the scheduler
    let inkling = sched_ink::is_inkling(path);
    let qwen3 = sched_q3::is_qwen3(path);
    if args.mmproj.is_some() && (inkling || qwen3) {
        eprintln!("srv  llama_server: warning: --mmproj is used with qwen35 models only; image input is refused");
    }
    if (args.parallel > 1 || inkling || qwen3) && args.backend != "cpu" {
        let devices: &[i32] = if args.backend == "gpu2" { &[0, 1] } else { &[decodrs_gpu::nv::NvOptions::default().device] };
        let route = if args.route == "affinity" { sched_engine::Route::Affinity } else { sched_engine::Route::Balance };
        let media = if inkling || qwen3 { None } else { image_store(path, args)? };
        let a = sched_engine::SchedArgs { path, n_ctx: args.ctx, parallel: args.parallel, snapshot_interval: args.snapshot_interval.unwrap_or(4096), devices, route, mirror: !args.no_mirror, shared_attention: !args.no_shared_attention, mixed_rows: args.mixed_rows, media };
        // qwen35 on two cards: one replica per card (auto, replica) or one engine over both (split)
        if args.backend == "gpu2" && args.placement == "split" && !inkling && !qwen3 {
            return sched_engine::split(&a);
        }
        return sched_engine::load(&a);
    }
    if qwen3 {
        let devices: &[i32] = &[];
        return sched_q3::cpu_replica(&sched_engine::SchedArgs { path, n_ctx: args.ctx, parallel: args.parallel, snapshot_interval: args.snapshot_interval.unwrap_or(4096), devices, route: sched_engine::Route::Balance, mirror: false, shared_attention: false, mixed_rows: args.mixed_rows, media: None });
    }
    if inkling {
        let devices: &[i32] = &[];
        return sched_ink::cpu_replica(&sched_engine::SchedArgs { path, n_ctx: args.ctx, parallel: args.parallel, snapshot_interval: args.snapshot_interval.unwrap_or(4096), devices, route: sched_engine::Route::Balance, mirror: false, shared_attention: false, mixed_rows: args.mixed_rows, media: None });
    }
    if let Some(dpath) = args.model_draft.as_deref().filter(|_| args.backend != "cpu" && want_draft(args).0) {
        let forward = pair_forward(path, dpath, args)?;
        let cache = CacheConfig {
            max_snapshots: args.snapshots,
            snapshot_interval: args.snapshot_interval.unwrap_or(4096),
            prefill_chunk: args.prefill_chunk.unwrap_or(if args.backend == "gpu2" { 4096 } else { 512 }),
            verbose: true,
            ..CacheConfig::default()
        };
        return Ok(Arc::new(ModelEngine::from_gguf(path, forward, cache)?));
    }
    let forward: Box<dyn Forward> = match args.backend.as_str() {
        "cpu" => Box::new(CpuForward::load(path, args.ctx)?),
        // two NVIDIA devices, the layers split between them (see decodrs_gpu::nv2)
        "gpu2" => {
            use decodrs_gpu::nv2::{Nv2Backend, Nv2Options};
            // Only PTQ1_0 models replicate weights across both cards for wide multi-draft;
            // block-quantised models verify multiple drafts through the split general pass.
            let wide = is_ptq_gguf(path) && draft_width(args) > 1 && want_draft(args).0;
            let open = move || Nv2Backend::with_options(Nv2Options { replicate: wide || Nv2Options::default().replicate, ..Default::default() });
            gpu_forward(path, args.ctx, want_draft(args).0, wide, open, args)?
        }
        _ => gpu_forward(path, args.ctx, want_draft(args).0, false, decodrs_gpu::nv::NvBackend::new, args)?,
    };
    let cache = CacheConfig {
        max_snapshots: args.snapshots,
        snapshot_interval: args.snapshot_interval.unwrap_or(4096),
        prefill_chunk: args.prefill_chunk.unwrap_or(if args.backend == "gpu2" { 4096 } else { 512 }),
        verbose: true,
        ..CacheConfig::default()
    };
    Ok(Arc::new(ModelEngine::from_gguf(path, forward, cache)?))
}

fn default_params(args: &Args) -> GenParams {
    let mut p = GenParams::default();
    if let Some(t) = args.temp {
        p.temperature = t;
    }
    if let Some(v) = args.top_p {
        p.top_p = v;
    }
    if let Some(k) = args.top_k {
        p.top_k = k;
    }
    if let Some(m) = args.min_p {
        p.min_p = m;
    }
    p.draft = want_draft(args).0;
    p.draft_max = draft_width(args);
    p
}

/// The parsed command line and where its settings came from.
struct Parsed {
    args: Args,
    matches: clap::ArgMatches,
    file: Option<std::path::PathBuf>,
    /// The config file's sections (`models`).
    sections: serde_yaml_ng::Mapping,
}

/// Parse the command line with the config file's defaults merged in
/// (see `decodrs_server::config`); handles `--print-config` and exits on errors.
fn parse_args(argv: Vec<String>) -> Parsed {
    let cmd = Args::command();
    // a router's model server gets everything on its command line
    let loaded = if argv.iter().any(|a| a == "--router-child") {
        decodrs_server::config::Loaded { file: None, argv, sections: Default::default() }
    } else {
        decodrs_server::config::merge_argv(&cmd, argv).unwrap_or_else(|e| {
            eprintln!("error: {e}");
            std::process::exit(2);
        })
    };
    let matches = cmd.clone().get_matches_from(loaded.argv);
    let args = Args::from_arg_matches(&matches).unwrap_or_else(|e| e.exit());
    if args.print_config {
        print!("{}", decodrs_server::config::effective_yaml(&cmd, &matches, &["api_key"]));
        std::process::exit(0);
    }
    Parsed { args, matches, file: loaded.file, sections: loaded.sections }
}

/// Options that belong to a router, not to the model servers it starts
/// (clap ids). A `models:` entry may not set them, except `model`.
const ROUTER_ONLY: &[&str] = &[
    "config", "print_config", "api_key", "api_key_file", "generate_api_key", "cors_origin", "rate_limit_rpm",
    "max_concurrent_per_key", "tls_cert", "tls_key", "tls_client_ca", "host", "port", "model", "alias",
    "model_load_timeout", "model_idle_timeout", "router_child",
];

/// The models of a `models:` map, each with the arguments of its server:
/// the router's own settings (command line and config file; the
/// environment is inherited), then the entry's, which win. Also the model
/// `-m` names, which is loaded at start-up.
fn swap_models(cmd: &clap::Command, m: &clap::ArgMatches, args: &Args, models: &serde_yaml_ng::Value, file: &std::path::Path) -> Result<(Vec<decodrs_server::swap::ModelSpec>, Option<String>), String> {
    use clap::parser::ValueSource;
    use serde_yaml_ng::Value;
    let Value::Mapping(models) = models else { return Err(format!("config file {}: 'models' must map names to models", file.display())) };
    // the router's settings for every model
    let inherited = |skip: &[String]| -> Vec<String> {
        let mut out = vec!["--router-child".to_string()];
        for a in cmd.get_arguments() {
            let id = a.get_id().as_str();
            if ROUTER_ONLY.contains(&id) || skip.iter().any(|s| s == id) || m.value_source(id) != Some(ValueSource::CommandLine) {
                continue;
            }
            let Some(long) = a.get_long() else { continue };
            if !a.get_action().takes_values() {
                if m.get_flag(id) {
                    out.push(format!("--{long}"));
                }
                continue;
            }
            let vals: Vec<String> = m.get_raw(id).map(|r| r.map(|v| v.to_string_lossy().into_owned()).collect()).unwrap_or_default();
            if vals.is_empty() {
                out.push(format!("--{long}"));
            }
            out.extend(vals.iter().map(|v| format!("--{long}={v}")));
        }
        out
    };
    let mut specs: Vec<decodrs_server::swap::ModelSpec> = Vec::new();
    for (k, v) in models {
        let Value::String(name) = k else { return Err(format!("config file {}: model name {k:?} is not a string", file.display())) };
        let at = |msg: String| format!("config file {}: model '{name}': {msg}", file.display());
        let entry = match v {
            // `name: /path/to/model.gguf`
            Value::String(path) => [(Value::String("model".into()), Value::String(path.clone()))].into_iter().collect(),
            Value::Mapping(e) => e.clone(),
            _ => return Err(at("expected a GGUF path or a map of options".into())),
        };
        let own = decodrs_server::config::map_args(cmd, &entry, &at)?;
        if let Some((id, _)) = own.iter().find(|(id, _)| id != "model" && ROUTER_ONLY.contains(&id.as_str())) {
            return Err(at(format!("'{id}' is a setting of the router, not of a model")));
        }
        if !own.iter().any(|(id, a)| id == "model" && !a.is_empty()) {
            return Err(at("'model' (the GGUF path) is required".into()));
        }
        let ids: Vec<String> = own.iter().map(|(id, _)| id.clone()).collect();
        let mut a = inherited(&ids);
        a.extend(["--alias".to_string(), name.clone()]);
        a.extend(own.into_iter().flat_map(|(_, a)| a));
        specs.push(decodrs_server::swap::ModelSpec { name: name.clone(), args: a });
    }
    // -m: a name, an entry's path, or a model of its own
    let preload = match &args.model {
        None => None,
        Some(want) => {
            let path_of = |s: &decodrs_server::swap::ModelSpec| s.args.windows(2).rev().find(|w| w[0] == "--model").map(|w| w[1].clone());
            if let Some(s) = specs.iter().find(|s| &s.name == want || path_of(s).as_deref() == Some(want.as_str())) {
                Some(s.name.clone())
            } else {
                let name = args.alias.clone().unwrap_or_else(|| std::path::Path::new(want).file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_else(|| want.clone()));
                if specs.iter().any(|s| s.name == name) {
                    return Err(format!("-m {want}: no model of {} has this name or path, and its name '{name}' is taken", file.display()));
                }
                let mut a = inherited(&[]);
                a.extend(["--alias".to_string(), name.clone(), "--model".to_string(), want.clone()]);
                specs.push(decodrs_server::swap::ModelSpec { name: name.clone(), args: a });
                Some(name)
            }
        }
    };
    if specs.is_empty() {
        return Err(format!("config file {}: 'models' is empty", file.display()));
    }
    Ok((specs, preload))
}

/// Validate and load TLS settings early (before loading a model).
fn load_tls(args: &Args) -> Option<decodrs_server::tls::TlsServer> {
    let cfg = decodrs_server::tls::TlsConfig::from_options(
        args.tls_cert.clone(),
        args.tls_key.clone(),
        args.tls_client_ca.clone(),
    )
    .unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(2);
    })?;
    Some(decodrs_server::tls::TlsServer::load(cfg).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    }))
}

fn log_tls(tls: Option<&decodrs_server::tls::TlsServer>) {
    let Some(t) = tls else { return };
    let cfg = t.config();
    eprintln!(
        "srv  tls: HTTPS enabled (cert: {}, key: {}; hot-reloading on update)",
        cfg.cert_path.display(),
        cfg.key_path.display()
    );
    if let Some(ref ca) = cfg.client_ca_path {
        eprintln!("srv  tls: mutual TLS client verification enabled (ca: {})", ca.display());
    }
}

async fn serve_app(
    listener: tokio::net::TcpListener,
    app: axum::Router,
    tls: Option<decodrs_server::tls::TlsServer>,
) {
    let res = match tls {
        Some(t) => decodrs_server::tls::serve(listener, app, t, shutdown_signal()).await,
        None => axum::serve(listener, app).with_graceful_shutdown(shutdown_signal()).await,
    };
    if let Err(e) = res {
        eprintln!("server error: {e}");
    }
}

/// Serve the `models:` of the config file, one loaded at a time (see `decodrs_server::swap`).
async fn run_router(p: Parsed, models: &serde_yaml_ng::Value) {
    let args = &p.args;
    let cmd = Args::command();
    let file = p.file.clone().expect("models come from a file");
    let (specs, preload) = swap_models(&cmd, &p.matches, args, models, &file).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(2);
    });
    let tls = load_tls(args);
    let mut api_keys = args.api_key.clone();
    let generated_key = args.generate_api_key.then(|| decodrs_server::auth::generate_api_key().unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    }));
    if let Some(k) = &generated_key {
        api_keys.push(format!("generated:{k}"));
    }
    // the children inherit the environment but not the router's credentials
    let env_remove = cmd.get_arguments().filter(|a| ROUTER_ONLY.contains(&a.get_id().as_str())).filter_map(|a| a.get_env()).map(|e| e.to_string_lossy().into_owned()).collect();
    let cfg = decodrs_server::swap::SwapConfig {
        exe: std::env::current_exe().unwrap_or_else(|e| {
            eprintln!("error: cannot find this binary: {e}");
            std::process::exit(1);
        }),
        default_model: preload.clone(),
        models: specs,
        load_timeout: std::time::Duration::from_secs_f64(args.model_load_timeout),
        idle_timeout: args.model_idle_timeout.map(std::time::Duration::from_secs_f64),
        env_remove,
        auth: decodrs_server::auth::AuthConfig {
            api_keys,
            api_key_file: args.api_key_file.clone(),
            cors_origins: args.cors_origin.clone(),
            rate_limit_rpm: args.rate_limit_rpm,
            max_concurrent_per_key: args.max_concurrent_per_key.map(|n| n as usize),
        },
    };
    let auth_on = cfg.auth.auth_enabled();
    let (app, swapper) = decodrs_server::swap::router(cfg).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    });
    eprintln!("srv  llama_server: model router for {}: {}", file.display(), swapper.names().join(", "));
    if let Some(t) = args.model_idle_timeout {
        eprintln!("srv  llama_server: a model unused for {t} s is unloaded");
    }
    // bind first: a busy port must not leave a loaded model behind
    let addr = format!("{}:{}", args.host, args.port);
    let listener = tokio::net::TcpListener::bind(&addr).await.unwrap_or_else(|e| {
        eprintln!("error: cannot bind {addr}: {e}");
        std::process::exit(1);
    });
    if let Some(name) = &preload {
        if let Err(e) = swapper.load(name).await {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
    let scheme = if tls.is_some() { "https" } else { "http" };
    eprintln!("srv  llama_server: listening on {scheme}://{addr}");
    log_tls(tls.as_ref());
    if let Some(k) = &generated_key {
        eprintln!("srv  llama_server: generated API key: {k}");
    }
    let mtls_on = tls.as_ref().is_some_and(|t| t.mtls_enabled());
    if !auth_on && !mtls_on && !decodrs_server::auth::is_loopback(&args.host) {
        eprintln!("srv  llama_server: warning: listening on {} without --api-key or --api-key-file: anyone who can reach this address can use the models", args.host);
    } else if auth_on && tls.is_none() && !decodrs_server::auth::is_loopback(&args.host) {
        eprintln!("srv  llama_server: warning: listening on {} with API key auth but without TLS (--tls-cert/--tls-key): API keys are sent in plaintext unless a TLS reverse proxy is in front", args.host);
    }
    // SIGTERM too (systemd): the loaded model is stopped before the router exits
    serve_app(listener, app, tls).await;
    swapper.shutdown().await;
}

/// Wait for SIGINT (Ctrl-C) or SIGTERM (systemd / container stop).
async fn shutdown_signal() {
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .expect("SIGTERM handler");
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {}
        _ = term.recv() => {}
    }
}

/// A router's model server exits when the router is gone (killed without
/// the chance to stop it), so no model keeps its cards.
fn exit_with_parent() {
    let parent = std::os::unix::process::parent_id();
    std::thread::spawn(move || loop {
        std::thread::sleep(std::time::Duration::from_millis(500));
        if std::os::unix::process::parent_id() != parent {
            eprintln!("srv  llama_server: the model router exited; stopping");
            std::process::exit(0);
        }
    });
}

#[tokio::main]
async fn main() {
    let parsed = parse_args(normalize_args(std::env::args()));
    decodrs_server::log::set_level(parsed.args.log_level.parse().expect("validated by clap"));
    if let Some(models) = parsed.sections.get("models").cloned() {
        if !parsed.args.router_child {
            if parsed.args.mock {
                eprintln!("error: --mock serves one scripted model; give 'mock: true' to the entries of 'models' instead");
                std::process::exit(2);
            }
            return run_router(parsed, &models).await;
        }
    }
    let Parsed { args, file: config_file, .. } = parsed;
    if args.router_child {
        exit_with_parent();
    }

    match &config_file {
        Some(p) => eprintln!("srv  llama_server: config file: {}", p.display()),
        None if args.router_child => {}
        None => eprintln!("srv  llama_server: config file: none"),
    }
    let tls = load_tls(&args);
    let inkling = args.model.as_deref().is_some_and(|p| sched_ink::is_inkling(p) || sched_q3::is_qwen3(p) || sched_q4::is_qwen4(p));
    if args.parallel > 1 && (args.backend == "cpu" || args.mock) && !(inkling && !args.mock) {
        eprintln!("srv  llama_server: warning: -np {} requested but this backend has 1 slot; using 1", args.parallel);
    }
    let _ignored = (
        &args.n_gpu_layers,
        &args.flash_attn,
        &args.cache_type_k,
        &args.cache_type_v,
        args.jinja,
    );
    let is_q4 = args.model.as_deref().is_some_and(sched_q4::is_qwen4);
    if !is_q4 {
        for note in want_draft(&args).1 {
            eprintln!("srv  llama_server: warning: {note}");
        }
    }

    let engine: Arc<dyn Engine> = if args.mock {
        let mut m = MockEngine::chat_default();
        m.n_ctx = args.ctx;
        m.token_delay = std::time::Duration::from_millis(args.mock_delay_ms);
        Arc::new(m)
    } else {
        eprintln!(
            "srv    load_model: loading model '{}' (backend {})",
            args.model.as_deref().unwrap_or(""),
            args.backend
        );
        match load_engine(&args) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
    };
    eprintln!(
        "srv    load_model: initializing, n_slots = 1, n_ctx_slot = {}, kv_unified = 'false'",
        engine.n_ctx()
    );

    let mut chat = ChatDefaults::with_reasoning_effort(&args.reasoning_effort);
    match args.reasoning.as_str() {
        "on" | "true" | "1" => {
            chat.enable_thinking = true;
            chat.template_kwargs
                .insert("enable_thinking".into(), true.into());
        }
        "off" | "false" | "0" => {
            chat.enable_thinking = false;
            chat.template_kwargs
                .insert("enable_thinking".into(), false.into());
        }
        _ => {}
    }
    chat.extract_reasoning = args.reasoning_format != "none";

    let alias = args.alias.clone().unwrap_or_else(|| match &args.model {
        Some(p) => std::path::Path::new(p)
            .file_name()
            .map(|f| f.to_string_lossy().into_owned())
            .unwrap_or_else(|| p.clone()),
        None => "bonsai-mock".into(),
    });
    let mut api_keys = args.api_key.clone();
    let generated_key = if args.generate_api_key {
        match decodrs_server::auth::generate_api_key() {
            Ok(k) => {
                api_keys.push(format!("generated:{k}"));
                Some(k)
            }
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
    } else {
        None
    };
    let cfg = ServerConfig {
        model_alias: alias,
        chat,
        log_requests: args.log_requests,
        default_params: default_params(&args),
        log_timings: true,
        api_keys,
        api_key_file: args.api_key_file.clone(),
        cors_origins: args.cors_origin.clone(),
        rate_limit_rpm: args.rate_limit_rpm,
        max_concurrent_per_key: args.max_concurrent_per_key.map(|n| n as usize),
        limits: decodrs_server::limits::Limits {
            max_tokens_cap: args.max_tokens_cap.map(|n| n as usize),
            request_timeout: args.request_timeout.map(std::time::Duration::from_secs_f64),
        },
    };
    let app = match router(engine, cfg) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };
    let addr = format!("{}:{}", args.host, args.port);
    let listener = match tokio::net::TcpListener::bind(&addr).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("error: cannot bind {addr}: {e}");
            std::process::exit(1);
        }
    };
    eprintln!("srv  llama_server: model loaded");
    let scheme = if tls.is_some() { "https" } else { "http" };
    eprintln!("srv  llama_server: listening on {scheme}://{addr}");
    log_tls(tls.as_ref());
    let auth_on = generated_key.is_some()
        || args.api_key_file.is_some()
        || args.api_key.iter().any(|k| !k.trim().is_empty());
    let mtls_on = tls.as_ref().is_some_and(|t| t.mtls_enabled());
    if let Some(ref k) = generated_key {
        eprintln!("srv  llama_server: generated API key: {k}");
    }
    if auth_on {
        if let Some(ref f) = args.api_key_file {
            eprintln!("srv  llama_server: API key required on every route except /health (hot-reloading {})", f.display());
        } else {
            eprintln!("srv  llama_server: API key required on every route except /health");
        }
        if tls.is_none() && !decodrs_server::auth::is_loopback(&args.host) {
            eprintln!("srv  llama_server: warning: listening on {} with API key auth but without TLS (--tls-cert/--tls-key): API keys are sent in plaintext unless a TLS reverse proxy is in front", args.host);
        }
    } else if !mtls_on && !decodrs_server::auth::is_loopback(&args.host) {
        eprintln!("srv  llama_server: warning: listening on {} without --api-key or --api-key-file: anyone who can reach this address can use the model", args.host);
    }
    if !args.cors_origin.is_empty() {
        eprintln!("srv  llama_server: CORS enabled for {:?}", args.cors_origin);
    }
    if args.rate_limit_rpm.is_some() || args.max_concurrent_per_key.is_some() {
        eprintln!(
            "srv  llama_server: per-key limits: rpm={:?}, max_concurrent={:?}",
            args.rate_limit_rpm, args.max_concurrent_per_key
        );
    }
    serve_app(listener, app, tls).await;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(line: &str) -> Args {
        let argv = std::iter::once("decodrs-server".to_string())
            .chain(line.split_whitespace().map(String::from));
        Args::try_parse_from(normalize_args(argv)).unwrap()
    }

    #[test]
    fn runbook_launch_line_parses() {
        let a = parse(
            "-m /x/model.gguf -ngl 99 -fa on -c 65536 -np 1 -ctk q4_0 -ctv q4_0 --jinja \
             --reasoning-effort medium --temp 1.0 --top-p 0.95 --top-k 20 \
             --spec-type draft-mtp --spec-draft-n-max 1 --host 127.0.0.1 --port 8899",
        );
        assert_eq!(a.model.as_deref(), Some("/x/model.gguf"));
        assert_eq!(a.ctx, 65536);
        assert_eq!(a.port, 8899);
        assert_eq!(a.parallel, 1);
        assert_eq!(a.backend, "gpu");
        let p = default_params(&a);
        assert_eq!(
            (p.temperature, p.top_p, p.top_k, p.min_p),
            (1.0, 0.95, 20, 0.05)
        );
    }

    #[test]
    fn bare_fa_and_backend_flags() {
        let a = parse("--model m.gguf -fa --jinja --backend cpu --snapshots 3 -np 2 --min-p 0.1");
        assert_eq!(a.backend, "cpu");
        assert_eq!(a.snapshots, 3);
        assert_eq!(a.parallel, 2);
        assert_eq!(a.flash_attn, Some(None));
        assert_eq!(default_params(&a).min_p, 0.1);
        let a = parse("-m m.gguf -fa=off --ctx-size 1024 --generate-api-key");
        assert_eq!(a.flash_attn, Some(Some("off".into())));
        assert_eq!(a.ctx, 1024);
        assert!(a.generate_api_key);
    }

    #[test]
    fn speculative_decoding_flags() {
        let draft = |line: &str| {
            let a = parse(line);
            let (on, notes) = want_draft(&a);
            assert_eq!(default_params(&a).draft, on);
            (on, notes.len())
        };
        // on by default, and with the runbook's flags
        assert_eq!(draft("-m m.gguf"), (true, 0));
        assert_eq!(draft("-m m.gguf --spec-type draft-mtp --spec-draft-n-max 1"), (true, 0));
        // off three ways
        assert_eq!(draft("-m m.gguf --spec-type none"), (false, 0));
        assert_eq!(draft("-m m.gguf --spec-type draft-mtp --spec-draft-n-max 0"), (false, 0));
        assert_eq!(draft("-m m.gguf --no-draft"), (false, 0));
        // multi-draft up to MAX_LOGIT_ROWS - 1 is supported; larger values get a note
        assert_eq!(draft("-m m.gguf --spec-draft-n-max 4"), (true, 0));
        assert_eq!(draft("-m m.gguf --spec-draft-n-max 16"), (true, 1));
        assert_eq!(draft("-m m.gguf --spec-type ngram-cache"), (true, 1));
        assert_eq!(draft("-m m.gguf --spec-draft-n-max many"), (true, 1));
    }

    #[test]
    fn tls_flags_and_aliases() {
        let a = parse("--mock --tls-cert /a/cert.pem --tls-key /a/key.pem --tls-client-ca /a/ca.pem");
        assert_eq!(a.tls_cert.as_deref(), Some(std::path::Path::new("/a/cert.pem")));
        assert_eq!(a.tls_key.as_deref(), Some(std::path::Path::new("/a/key.pem")));
        assert_eq!(a.tls_client_ca.as_deref(), Some(std::path::Path::new("/a/ca.pem")));

        let b = parse("--mock --ssl-cert-file /b/cert.pem --ssl-key-file /b/key.pem");
        assert_eq!(b.tls_cert.as_deref(), Some(std::path::Path::new("/b/cert.pem")));
        assert_eq!(b.tls_key.as_deref(), Some(std::path::Path::new("/b/key.pem")));
        assert_eq!(b.tls_client_ca, None);
    }
}
