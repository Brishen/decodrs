//! Model swapping: one address, several models, one of them loaded at a time.
//!
//! The router (a config file with a `models:` map) loads no model itself.
//! Each model runs in a child `decodrs-server` on a free loopback port, and
//! the router forwards requests to it. Exiting the child is what frees its
//! VRAM, so a swap cannot leak device memory into the next model.
//!
//! A request picks its model by the `model` field of a JSON body (or a
//! `?model=` query); without one it goes to the loaded model, or loads the
//! default. `POST /models/load` and `POST /models/unload` (`{"model": name}`)
//! swap explicitly, and `GET /v1/models` lists every model with its status.
//!
//! With an idle timeout (`--model-idle-timeout`), a model no request has
//! used for that long is unloaded, freeing the cards until the next request.
//!
//! Forwarded requests hold a read lock on the loaded child until their
//! response body ends (SSE streams included); a swap takes the write lock,
//! so it waits for the requests in flight to finish, and requests that
//! arrive meanwhile wait for the new model.

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{header, HeaderName, StatusCode, Uri};
use axum::response::Response;
use axum::routing::{get, post};
use axum::Router;
use decodrs_api::EngineMetric;
use futures_util::StreamExt;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use serde_json::{json, Value};
use tokio::sync::{OwnedRwLockReadGuard, RwLock};

use crate::{auth, error_response, json_response, metrics, now_secs};

/// Largest request body forwarded (as the single-model server accepts).
const BODY_LIMIT: usize = 64 * 1024 * 1024;

/// One model the router can load: its name (the `model` of requests) and
/// the arguments of the `decodrs-server` that serves it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelSpec {
    pub name: String,
    /// Everything but `--host` / `--port`, which the router adds.
    pub args: Vec<String>,
}

/// Router configuration.
#[derive(Clone, Debug)]
pub struct SwapConfig {
    /// The `decodrs-server` binary children run.
    pub exe: PathBuf,
    /// In the order of the file; the first is the default unless `default_model` says otherwise.
    pub models: Vec<ModelSpec>,
    /// The model a request without `model` loads when none is loaded.
    pub default_model: Option<String>,
    /// How long a child may take to load before the load fails.
    pub load_timeout: Duration,
    /// Unload the model after this long without requests (`None`: never).
    pub idle_timeout: Option<Duration>,
    /// Environment variables children must not see (the router's API keys, ...).
    pub env_remove: Vec<String>,
    /// API keys, CORS and per-key limits, applied by the router (children run without).
    pub auth: auth::AuthConfig,
}

/// A loaded model: the child process and where it listens.
struct Child {
    name: String,
    port: u16,
    proc: Mutex<tokio::process::Child>,
}

impl Child {
    fn alive(&self) -> bool {
        matches!(self.proc.lock().unwrap_or_else(|e| e.into_inner()).try_wait(), Ok(None))
    }
}

type Slot = Option<Child>;

/// The router's state; [`router`] returns it so the caller can preload a
/// model and stop the child on shutdown.
pub struct Swapper {
    cfg: SwapConfig,
    slot: Arc<RwLock<Slot>>,
    /// `loading` / `loaded` by name (absent: unloaded); read without the slot lock.
    status: Mutex<HashMap<String, &'static str>>,
    loads: AtomicU64,
    idle_unloads: AtomicU64,
    /// When a request last started or ended, or a model last loaded.
    last_used: Mutex<Instant>,
    client: Client<HttpConnector, Body>,
    metrics: Arc<metrics::Metrics>,
}

/// Build the router; the [`Swapper`] is shared with its handlers.
pub fn router(cfg: SwapConfig) -> Result<(Router, Arc<Swapper>), String> {
    if cfg.models.is_empty() {
        return Err("no models to serve".into());
    }
    if let Some(d) = &cfg.default_model {
        if !cfg.models.iter().any(|m| &m.name == d) {
            return Err(format!("default model '{d}' is not one of the models"));
        }
    }
    let metrics = Arc::new(metrics::Metrics::default());
    let sw = Arc::new(Swapper {
        slot: Arc::new(RwLock::new(None)),
        status: Mutex::new(HashMap::new()),
        loads: AtomicU64::new(0),
        idle_unloads: AtomicU64::new(0),
        last_used: Mutex::new(Instant::now()),
        client: Client::builder(TokioExecutor::new()).build_http(),
        metrics: metrics.clone(),
        cfg,
    });
    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/health", get(health))
        .route("/models", get(list))
        .route("/v1/models", get(list))
        .route("/models/load", post(load))
        .route("/models/unload", post(unload))
        .route("/metrics", get(metrics_page))
        .fallback(forward)
        .layer(DefaultBodyLimit::max(BODY_LIMIT))
        .with_state(sw.clone());
    if let Some(idle) = sw.cfg.idle_timeout {
        tokio::spawn(reap_idle(Arc::downgrade(&sw), idle));
    }
    let protected = auth::protect_with(app, &sw.cfg.auth, metrics.clone())?;
    Ok((metrics::count_layer(protected, metrics), sw))
}

impl Swapper {
    /// The configured model names, in order.
    pub fn names(&self) -> Vec<String> {
        self.cfg.models.iter().map(|m| m.name.clone()).collect()
    }

    /// The loaded model, if any.
    pub async fn loaded(&self) -> Option<String> {
        self.slot.read().await.as_ref().filter(|c| c.alive()).map(|c| c.name.clone())
    }

    /// Load `name` (unloading another model first) and wait until it serves.
    pub async fn load(self: &Arc<Self>, name: &str) -> Result<(), String> {
        self.touch();
        self.acquire(Some(name)).await.map(drop).map_err(|(_, e)| e)
    }

    /// Unload `name` (any model with `None`), after the requests in flight finish.
    pub async fn unload(&self, name: Option<&str>) {
        let mut w = self.slot.write().await;
        if w.as_ref().is_some_and(|c| name.is_none_or(|n| n == c.name)) {
            self.stop(w.take().expect("checked")).await;
        }
    }

    /// The model is in use now (the idle timer starts over).
    fn touch(&self) {
        *self.last_used.lock().unwrap_or_else(|e| e.into_inner()) = Instant::now();
    }

    fn idle_for(&self) -> Duration {
        self.last_used.lock().unwrap_or_else(|e| e.into_inner()).elapsed()
    }

    /// Unload the model if nothing is in flight and nothing has used it for `idle`.
    async fn unload_if_idle(&self, idle: Duration) {
        // a read lock held means a request in flight; one waiting has touched the timer
        let Ok(mut w) = self.slot.try_write() else { return };
        if w.is_none() || self.idle_for() < idle {
            return;
        }
        let c = w.take().expect("checked");
        log_always!("srv  swap: model '{}' idle for {:.0} s", c.name, self.idle_for().as_secs_f64());
        self.stop(c).await;
        self.idle_unloads.fetch_add(1, Relaxed);
    }

    fn set_status(&self, name: &str, s: Option<&'static str>) {
        let mut m = self.status.lock().unwrap_or_else(|e| e.into_inner());
        match s {
            Some(s) => m.insert(name.to_string(), s),
            None => m.remove(name),
        };
    }

    fn status_of(&self, name: &str) -> &'static str {
        self.status.lock().unwrap_or_else(|e| e.into_inner()).get(name).copied().unwrap_or("unloaded")
    }

    fn default_name(&self) -> &str {
        self.cfg.default_model.as_deref().unwrap_or(&self.cfg.models[0].name)
    }

    /// A read lock on a child serving `name` (`None`: the loaded model, or
    /// the default), loading it first if needed.
    async fn acquire(self: &Arc<Self>, name: Option<&str>) -> Result<OwnedRwLockReadGuard<Slot>, (StatusCode, String)> {
        if let Some(n) = name {
            if !self.cfg.models.iter().any(|m| m.name == n) {
                return Err((StatusCode::NOT_FOUND, format!("model '{n}' not found; this server has {}", self.names().join(", "))));
            }
        }
        let fits = |s: &Slot| s.as_ref().is_some_and(|c| name.is_none_or(|n| n == c.name) && c.alive());
        let r = self.slot.clone().read_owned().await;
        if fits(&r) {
            return Ok(r);
        }
        drop(r);
        let sw = Arc::clone(self);
        let want = name.map(str::to_string);
        // Run the swap on a detached task so a disconnecting client cannot
        // cancel stop()/start() mid-flight, leak GPU VRAM before child exit,
        // or leave `status` stuck at "loading".
        tokio::spawn(async move {
            let mut w = sw.slot.clone().write_owned().await;
            let fits_want = |s: &Slot| s.as_ref().is_some_and(|c| want.as_deref().is_none_or(|n| n == c.name) && c.alive());
            if !fits_want(&w) {
                let target = want.unwrap_or_else(|| sw.default_name().to_string());
                if let Some(old) = w.take() {
                    sw.stop(old).await;
                }
                *w = Some(sw.start(&target).await.map_err(|e| (StatusCode::SERVICE_UNAVAILABLE, e))?);
            }
            Ok(w.downgrade())
        })
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("swap task failed: {e}")))?
    }

    /// Start a child for `name` and wait until its `/health` answers.
    async fn start(&self, name: &str) -> Result<Child, String> {
        let spec = self.cfg.models.iter().find(|m| m.name == name).expect("checked by acquire");
        let port = free_port().map_err(|e| format!("model '{name}': no free port: {e}"))?;
        log_always!("srv  swap: loading model '{name}' (port {port})");
        self.set_status(name, Some("loading"));
        let t0 = Instant::now();
        let mut cmd = tokio::process::Command::new(&self.cfg.exe);
        cmd.args(&spec.args).args(["--host", "127.0.0.1", "--port", &port.to_string()]).stdin(Stdio::null()).kill_on_drop(true);
        for k in &self.cfg.env_remove {
            cmd.env_remove(k);
        }
        let started = cmd.spawn().map_err(|e| format!("model '{name}': cannot start {}: {e}", self.cfg.exe.display()));
        let child = match started {
            Ok(p) => Child { name: name.to_string(), port, proc: Mutex::new(p) },
            Err(e) => {
                self.set_status(name, None);
                return Err(e);
            }
        };
        match self.wait_ready(&child).await {
            Ok(()) => {
                self.set_status(name, Some("loaded"));
                self.loads.fetch_add(1, Relaxed);
                // a long load is not idle time
                self.touch();
                log_always!("srv  swap: model '{name}' loaded in {:.1} s", t0.elapsed().as_secs_f64());
                Ok(child)
            }
            Err(e) => {
                log_always!("srv  swap: error: {e}");
                self.stop(child).await;
                Err(e)
            }
        }
    }

    async fn wait_ready(&self, c: &Child) -> Result<(), String> {
        let deadline = Instant::now() + self.cfg.load_timeout;
        let uri: Uri = format!("http://127.0.0.1:{}/health", c.port).parse().expect("valid uri");
        loop {
            if let Ok(Some(st)) = c.proc.lock().unwrap_or_else(|e| e.into_inner()).try_wait() {
                return Err(format!("model '{}' exited while loading ({st})", c.name));
            }
            let probe = tokio::time::timeout(Duration::from_secs(2), self.client.get(uri.clone())).await;
            if matches!(probe, Ok(Ok(ref r)) if r.status().is_success()) {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(format!("model '{}' did not load within {} s", c.name, self.cfg.load_timeout.as_secs()));
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }

    /// Kill a child and wait for it to exit (its memory is free after that).
    async fn stop(&self, c: Child) {
        let mut p = c.proc.into_inner().unwrap_or_else(|e| e.into_inner());
        if matches!(p.try_wait(), Ok(None)) {
            log_always!("srv  swap: unloading model '{}'", c.name);
            let _ = p.start_kill();
        }
        let _ = p.wait().await;
        self.set_status(&c.name, None);
    }

    /// Stop the loaded child (server shutdown).
    pub async fn shutdown(&self) {
        self.unload(None).await;
    }
}

/// Unload the model after `idle` without requests, while the router lives.
async fn reap_idle(sw: Weak<Swapper>, idle: Duration) {
    let tick = (idle / 4).clamp(Duration::from_millis(50), Duration::from_secs(5));
    loop {
        tokio::time::sleep(tick).await;
        let Some(sw) = sw.upgrade() else { return };
        sw.unload_if_idle(idle).await;
    }
}

/// Restarts the idle timer when a forwarded response ends.
struct EndTouch(Arc<Swapper>);

impl Drop for EndTouch {
    fn drop(&mut self) {
        self.0.touch();
    }
}

/// A port nothing listens on now (the child binds it shortly after).
fn free_port() -> std::io::Result<u16> {
    Ok(std::net::TcpListener::bind("127.0.0.1:0")?.local_addr()?.port())
}

async fn health() -> Response {
    json_response(StatusCode::OK, &json!({"status": "ok"}))
}

async fn list(State(sw): State<Arc<Swapper>>) -> Response {
    let data: Vec<Value> = sw
        .cfg
        .models
        .iter()
        .map(|m| {
            json!({
                "id": m.name,
                "aliases": [m.name],
                "tags": [],
                "object": "model",
                "created": now_secs(),
                "owned_by": "decodrs",
                "status": {"value": sw.status_of(&m.name)},
            })
        })
        .collect();
    json_response(StatusCode::OK, &json!({"object": "list", "data": data}))
}

/// The `model` of a `{"model": ...}` body; `Err` is the response to send.
fn body_model(body: &Bytes) -> Result<Option<String>, Response> {
    if body.is_empty() {
        return Ok(None);
    }
    let v = crate::parse_body(body)?;
    Ok(v.get("model").and_then(Value::as_str).filter(|s| !s.is_empty()).map(String::from))
}

async fn load(State(sw): State<Arc<Swapper>>, body: Bytes) -> Response {
    let name = match body_model(&body) {
        Ok(Some(n)) => n,
        Ok(None) => return error_response(StatusCode::BAD_REQUEST, "\"model\" is required"),
        Err(r) => return r,
    };
    sw.touch();
    match sw.acquire(Some(&name)).await {
        Ok(_) => json_response(StatusCode::OK, &json!({"success": true})),
        Err((s, e)) => error_response(s, &e),
    }
}

async fn unload(State(sw): State<Arc<Swapper>>, body: Bytes) -> Response {
    let name = match body_model(&body) {
        Ok(n) => n,
        Err(r) => return r,
    };
    if let Some(n) = &name {
        if !sw.cfg.models.iter().any(|m| &m.name == n) {
            return error_response(StatusCode::NOT_FOUND, &format!("model '{n}' not found"));
        }
    }
    sw.unload(name.as_deref()).await;
    json_response(StatusCode::OK, &json!({"success": true}))
}

async fn metrics_page(State(sw): State<Arc<Swapper>>) -> Response {
    let mut rows: Vec<EngineMetric> = sw
        .cfg
        .models
        .iter()
        .map(|m| EngineMetric {
            name: "decodrs_model_loaded",
            help: "1 for the model the router has loaded.",
            counter: false,
            label: Some(("model", m.name.clone())),
            value: f64::from(u8::from(sw.status_of(&m.name) == "loaded")),
        })
        .collect();
    rows.push(EngineMetric { name: "decodrs_model_loads_total", help: "Models loaded by the router.", counter: true, label: None, value: sw.loads.load(Relaxed) as f64 });
    rows.push(EngineMetric { name: "decodrs_model_idle_unloads_total", help: "Models unloaded by --model-idle-timeout.", counter: true, label: None, value: sw.idle_unloads.load(Relaxed) as f64 });
    let text = sw.metrics.render(&rows);
    Response::builder()
        .header(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")
        .body(Body::from(text))
        .expect("valid response")
}

/// The `model=` of a query string, percent-decoded.
fn query_model(query: Option<&str>) -> Option<String> {
    let v = query?.split('&').find_map(|kv| kv.strip_prefix("model="))?;
    let b = v.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let hex = b.get(i + 1..i + 3).and_then(|h| std::str::from_utf8(h).ok()).and_then(|h| u8::from_str_radix(h, 16).ok());
        match (b[i], hex) {
            (b'+', _) => out.push(b' '),
            (b'%', Some(c)) => {
                out.push(c);
                i += 2;
            }
            (c, _) => out.push(c),
        }
        i += 1;
    }
    String::from_utf8(out).ok().filter(|s| !s.is_empty())
}

/// Headers that describe one connection, not the message (RFC 9110 7.6.1),
/// and the router's own credentials.
fn dropped_header(h: &HeaderName) -> bool {
    matches!(
        h.as_str(),
        "connection" | "keep-alive" | "proxy-connection" | "transfer-encoding" | "te" | "trailer" | "upgrade" | "host" | "authorization" | "x-api-key" | "content-length"
    )
}

/// Targeted JSON extractor for `"model"` that skips all other fields without
/// allocating a full DOM for large (up to 64 MiB) request bodies.
#[derive(serde::Deserialize)]
struct ModelOnly {
    #[serde(default)]
    model: Option<Value>,
}

/// Every other route: to the child of the request's model.
async fn forward(State(sw): State<Arc<Swapper>>, req: Request) -> Response {
    let (parts, body) = req.into_parts();
    let body = match axum::body::to_bytes(body, BODY_LIMIT).await {
        Ok(b) => b,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, &format!("cannot read the request body: {e}")),
    };
    // a body that is not JSON goes to the loaded model, which answers it
    let name = serde_json::from_slice::<ModelOnly>(&body)
        .ok()
        .and_then(|v| v.model.and_then(|m| m.as_str().map(String::from)).filter(|s| !s.is_empty()))
        .or_else(|| query_model(parts.uri.query()));
    sw.touch();
    let guard = match sw.acquire(name.as_deref()).await {
        Ok(g) => g,
        Err((s, e)) => return error_response(s, &e),
    };
    let child = guard.as_ref().expect("acquire returns a loaded slot");
    let path = parts.uri.path_and_query().map(|p| p.as_str()).unwrap_or("/");
    if !path.starts_with('/') {
        return error_response(StatusCode::BAD_REQUEST, "invalid request path");
    }
    let mut up = axum::http::Request::builder().method(parts.method.clone()).uri(format!("http://127.0.0.1:{}{path}", child.port));
    for (k, v) in parts.headers.iter().filter(|(k, _)| !dropped_header(k)) {
        up = up.header(k, v);
    }
    let up = match up.body(Body::from(body)) {
        Ok(r) => r,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, &format!("invalid request: {e}")),
    };
    let res = match sw.client.request(up).await {
        Ok(r) => r,
        Err(e) => {
            let why = if child.alive() {
                e.to_string()
            } else {
                sw.set_status(&child.name, None);
                "the model's server exited".into()
            };
            log_always!("srv  swap: error: model '{}': {why}", child.name);
            return error_response(StatusCode::BAD_GATEWAY, &format!("model '{}': {why}", child.name));
        }
    };
    let (rparts, incoming) = res.into_parts();
    // the read lock lives as long as the body: a swap waits for the stream
    // to end, and the idle timer starts over when it does
    let end = EndTouch(sw.clone());
    let stream = Body::new(incoming).into_data_stream().map(move |chunk| {
        let _held = (&guard, &end);
        chunk
    });
    let mut out = Response::new(Body::from_stream(stream));
    *out.status_mut() = rparts.status;
    for (k, v) in rparts.headers.iter().filter(|(k, _)| !matches!(k.as_str(), "connection" | "keep-alive" | "transfer-encoding")) {
        out.headers_mut().append(k, v.clone());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_model_decodes() {
        assert_eq!(query_model(Some("model=a%2Fb+c&x=1")).as_deref(), Some("a/b c"));
        assert_eq!(query_model(Some("x=1&model=qwen")).as_deref(), Some("qwen"));
        assert_eq!(query_model(Some("model=50%")).as_deref(), Some("50%"));
        assert_eq!(query_model(Some("model=")), None);
        assert_eq!(query_model(None), None);
    }
}
