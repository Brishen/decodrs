//! OpenAI-compatible HTTP server over the [`decodrs_api::Engine`] trait,
//! mirroring the observable behaviour of llama.cpp's `llama-server --jinja`
//! for the endpoints an OpenAI-compatible client (opencode / ai-sdk) uses.
//!
//! Endpoints: `GET /health`, `GET /v1/models`, `GET /props`,
//! `POST /v1/chat/completions` (stream + non-stream), `POST /tokenize`,
//! `POST /detokenize`, `POST /apply-template`, `POST /v1/completions` (raw prompt).
//! [`swap`] serves several models from one address, one loaded at a time.

// Handlers return `Response` as the error type on purpose (early returns).
#![allow(clippy::result_large_err)]

pub mod auth;
pub mod config;
pub mod limits;
#[macro_use]
pub mod log;
pub mod metrics;
pub mod mock;
pub mod swap;
pub mod tls;

mod chat;
mod completions;
mod generate;
mod routes;
#[cfg(test)]
mod config_tests;

pub use generate::{request_options, timing_lines, RequestOptions};
pub(crate) use generate::{
    run_generation, timings_json, usage_json, GenControl, GenEvent,
};

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::DefaultBodyLimit;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use decodrs_api::{Engine, GenParams};
use decodrs_chat::{ChatDefaults, ChatFormatter};
use serde_json::{json, Value};

/// Server configuration (the parts that are not the engine).
#[derive(Clone, Debug)]
pub struct ServerConfig {
    /// Name reported by `/v1/models` and in responses.
    pub model_alias: String,
    /// Templating defaults (`--reasoning-effort`, `--reasoning`).
    pub chat: ChatDefaults,
    /// Log request bodies to stderr.
    pub log_requests: bool,
    /// Sampling defaults for fields a request leaves out (`--temp`, `--top-p`, ...).
    pub default_params: GenParams,
    /// Print llama-server style per-request timing lines to stderr.
    pub log_timings: bool,
    /// API keys (`label:secret` or bare `secret`); when non-empty every route
    /// but `/health` needs `Authorization: Bearer <key>` or `x-api-key: <key>`.
    pub api_keys: Vec<String>,
    /// Optional hot-reloadable file of API keys (`--api-key-file`).
    pub api_key_file: Option<PathBuf>,
    /// Allowed CORS origins (`*` or exact origins, `--cors-origin`).
    pub cors_origins: Vec<String>,
    /// Per-key requests-per-minute limit (`--rate-limit-rpm`).
    pub rate_limit_rpm: Option<u32>,
    /// Per-key active concurrency cap (`--max-concurrent-per-key`).
    pub max_concurrent_per_key: Option<usize>,
    /// Token cap and request timeout (`--max-tokens-cap`, `--request-timeout`).
    pub limits: limits::Limits,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            model_alias: "bonsai".into(),
            chat: ChatDefaults::with_reasoning_effort("medium"),
            log_requests: false,
            default_params: GenParams::default(),
            log_timings: false,
            api_keys: Vec::new(),
            api_key_file: None,
            cors_origins: Vec::new(),
            rate_limit_rpm: None,
            max_concurrent_per_key: None,
            limits: limits::Limits::default(),
        }
    }
}

pub struct AppState<E: Engine + ?Sized> {
    pub engine: Arc<E>,
    pub formatter: ChatFormatter,
    pub cfg: ServerConfig,
    pub metrics: Arc<metrics::Metrics>,
}

pub fn build_info() -> String {
    format!("decodrs-{}", env!("CARGO_PKG_VERSION"))
}

/// Build the axum router for `engine`.
pub fn router<E: Engine + ?Sized + 'static>(
    engine: Arc<E>,
    cfg: ServerConfig,
) -> Result<Router, String> {
    let template = engine
        .chat_template()
        .unwrap_or_else(|| decodrs_chat::DECODRS_CHAT_TEMPLATE.to_string());
    let mut formatter = ChatFormatter::new(
        &template,
        &engine.bos_token(),
        &engine.eos_token(),
        cfg.chat.clone(),
    )?;
    formatter.set_allow_images(engine.supports_images());
    let auth_cfg = auth::AuthConfig {
        api_keys: cfg.api_keys.clone(),
        api_key_file: cfg.api_key_file.clone(),
        cors_origins: cfg.cors_origins.clone(),
        rate_limit_rpm: cfg.rate_limit_rpm,
        max_concurrent_per_key: cfg.max_concurrent_per_key,
    };
    let metrics = Arc::new(metrics::Metrics::default());
    let state = Arc::new(AppState {
        engine,
        formatter,
        cfg,
        metrics: metrics.clone(),
    });
    let app = Router::new()
        .route("/health", get(routes::health))
        .route("/v1/health", get(routes::health))
        .route("/models", get(routes::models::<E>))
        .route("/v1/models", get(routes::models::<E>))
        .route("/props", get(routes::props::<E>))
        .route("/tokenize", post(routes::tokenize::<E>))
        .route("/detokenize", post(routes::detokenize::<E>))
        .route("/apply-template", post(routes::apply_template::<E>))
        .route("/chat/completions", post(chat::chat_completions::<E>))
        .route("/v1/chat/completions", post(chat::chat_completions::<E>))
        .route("/completions", post(completions::completions::<E>))
        .route("/v1/completions", post(completions::completions::<E>))
        .route("/metrics", get(routes::metrics_page::<E>))
        // Allow 1M-token JSON prompts (Axum's default 2 MiB limit rejects >~650K-token payloads).
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .with_state(state);
    let protected = auth::protect_with(app, &auth_cfg, metrics.clone())?;
    Ok(metrics::count_layer(protected, metrics))
}

pub(crate) fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub(crate) fn json_response(status: StatusCode, v: &Value) -> Response {
    (
        status,
        [(header::CONTENT_TYPE, "application/json; charset=utf-8")],
        v.to_string(),
    )
        .into_response()
}

pub(crate) fn error_json(code: u16, message: &str, ty: &str) -> Value {
    json!({"error": {"code": code, "message": message, "type": ty}})
}

pub(crate) fn error_response(status: StatusCode, message: &str) -> Response {
    let ty = match status.as_u16() {
        400 => "invalid_request_error",
        404 => "not_found_error",
        501 => "not_supported_error",
        _ => "server_error",
    };
    json_response(status, &error_json(status.as_u16(), message, ty))
}

pub(crate) fn parse_body(body: &Bytes) -> Result<Value, Response> {
    serde_json::from_slice::<Value>(body)
        .map_err(|e| error_response(StatusCode::BAD_REQUEST, &format!("invalid JSON body: {e}")))
}

/// Run blocking engine work off the async runtime.
pub(crate) async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> T + Send + 'static,
) -> Result<T, Response> {
    tokio::task::spawn_blocking(f).await.map_err(|e| {
        error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("worker failed: {e}"),
        )
    })
}

pub(crate) fn sse(v: &Value) -> String {
    format!("data: {v}\n\n")
}
