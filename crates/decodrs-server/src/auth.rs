//! Optional API-key authentication, hot-reloadable key file, CORS, and
//! per-key rate/concurrency limiting.
//!
//! - Auth accepts `Authorization: Bearer <key>` or `x-api-key: <key>`.
//! - Keys can be passed inline (`--api-key` / `DECODRS_API_KEY`) or via a
//!   hot-reloadable file (`--api-key-file` / `DECODRS_API_KEY_FILE`) with one
//!   `label:secret` or bare `secret` per line (`#` comments and blank lines
//!   ignored).
//! - Health probes (`/health`, `/v1/health`) stay open and unthrottled.
//! - CORS (`--cors-origin` / `DECODRS_CORS_ORIGIN`) handles `OPTIONS` preflight
//!   before auth and attaches CORS headers to all responses (including 401/429).
//! - Per-key sliding-window RPM (`--rate-limit-rpm`) and per-key active
//!   concurrency cap (`--max-concurrent-per-key`) return OpenAI-style `429`
//!   responses; the concurrency permit is held across streaming SSE bodies.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime};

use axum::body::{Body, BodyDataStream};
use axum::extract::{Request, State};
use axum::http::header::HeaderName;
use axum::http::{header, HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::Router;
use bytes::Bytes;
use futures_util::Stream;
use serde_json::json;

use crate::metrics::Metrics;

/// Paths a load balancer or supervisor may probe without a key or rate limit.
const OPEN_PATHS: &[&str] = &["/health", "/v1/health"];

/// `x-api-key` header name (lowercase, per HTTP/2 and `http` crate rules).
const X_API_KEY: HeaderName = HeaderName::from_static("x-api-key");

/// Label of the authenticated key attached to request and response extensions
/// (never the secret itself), used for `/metrics` and debug access logs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyLabel(pub String);

/// Configuration for the auth + rate-limit + concurrency middleware.
#[derive(Clone, Debug, Default)]
pub struct AuthConfig {
    /// Static keys (`label:secret` or bare `secret`) from `--api-key`.
    pub api_keys: Vec<String>,
    /// Optional hot-reloadable file of keys (`--api-key-file`).
    pub api_key_file: Option<PathBuf>,
    /// Allowed CORS origins (`*` or exact origins, `--cors-origin`).
    pub cors_origins: Vec<String>,
    /// Per-key requests-per-minute limit (`--rate-limit-rpm`).
    pub rate_limit_rpm: Option<u32>,
    /// Per-key concurrent in-flight request cap (`--max-concurrent-per-key`).
    pub max_concurrent_per_key: Option<usize>,
}

impl AuthConfig {
    /// True when authentication is active (any non-empty static key or a key file).
    pub fn auth_enabled(&self) -> bool {
        self.api_key_file.is_some() || self.api_keys.iter().any(|k| !k.trim().is_empty())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyEntry {
    pub label: String,
    pub secret: String,
}

fn valid_label(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'@'))
}

/// Parse one key spec (`label:secret` or bare `secret`).
pub fn parse_key_entry(raw: &str, fallback_label: String) -> Option<KeyEntry> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some((label, secret)) = trimmed.split_once(':') {
        let label = label.trim();
        let secret = secret.trim();
        if valid_label(label) && !secret.is_empty() {
            return Some(KeyEntry { label: label.to_string(), secret: secret.to_string() });
        }
    }
    Some(KeyEntry { label: fallback_label, secret: trimmed.to_string() })
}

/// Parse a key file: one `label:secret` or bare `secret` per line, ignoring
/// blank lines and lines starting with `#`.
pub fn parse_key_file(text: &str) -> Vec<KeyEntry> {
    let mut out = Vec::new();
    let mut used_labels = HashSet::new();
    let mut unnamed = 0usize;
    for line in text.lines() {
        let s = line.trim();
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        let mut next_fallback = || loop {
            unnamed += 1;
            let cand = format!("file-{unnamed}");
            if !used_labels.contains(&cand) {
                return cand;
            }
        };
        let fallback = next_fallback();
        if let Some(entry) = parse_key_entry(s, fallback.clone()) {
            if entry.label != fallback {
                // Explicit label was used; rewind the unnamed counter so bare keys stay sequential.
                unnamed -= 1;
            }
            used_labels.insert(entry.label.clone());
            out.push(entry);
        } else {
            unnamed -= 1;
        }
    }
    out
}

/// Constant-time equality: time depends only on max length, never on where the
/// first differing byte is, and length differences never wrap.
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let n = a.len().max(b.len());
    let mut diff: usize = a.len() ^ b.len();
    for i in 0..n {
        let x = a.get(i).copied().unwrap_or(0) as usize;
        let y = b.get(i).copied().unwrap_or(0) as usize;
        diff = std::hint::black_box(diff | (x ^ y));
    }
    std::hint::black_box(diff) == 0
}

/// Whether `token` equals any key (every key is compared, no early exit).
pub fn key_matches(keys: &[String], token: &str) -> bool {
    keys.iter().fold(false, |ok, k| ct_eq(k.as_bytes(), token.as_bytes()) | ok)
}

/// Match `token` against `entries` without early exit, returning the matched
/// entry's label (if any).
fn match_entries(entries: &[KeyEntry], token: &str) -> Option<String> {
    let mut matched: Option<usize> = None;
    for (idx, entry) in entries.iter().enumerate() {
        let eq = ct_eq(entry.secret.as_bytes(), token.as_bytes());
        if eq && matched.is_none() {
            matched = Some(idx);
        }
    }
    matched.map(|i| entries[i].label.clone())
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct FileStamp {
    mtime: Option<SystemTime>,
    len: u64,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(unix)]
    ctime: i64,
    #[cfg(unix)]
    ctime_nsec: i64,
}

impl FileStamp {
    fn from_meta(meta: &std::fs::Metadata) -> Self {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Self {
                mtime: meta.modified().ok(),
                len: meta.len(),
                dev: meta.dev(),
                ino: meta.ino(),
                ctime: meta.ctime(),
                ctime_nsec: meta.ctime_nsec(),
            }
        }
        #[cfg(not(unix))]
        {
            Self {
                mtime: meta.modified().ok(),
                len: meta.len(),
            }
        }
    }
}

struct FileKeys {
    path: PathBuf,
    stamp: FileStamp,
    entries: Vec<KeyEntry>,
}

impl FileKeys {
    fn load(path: PathBuf) -> Result<Self, String> {
        let meta = std::fs::metadata(&path)
            .map_err(|e| format!("cannot read api-key-file {}: {e}", path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = meta.permissions().mode();
            if mode & 0o077 != 0 {
                crate::log_always!(
                    "srv  auth: warning: api-key-file {} has permissions {:04o}; recommend chmod 600",
                    path.display(),
                    mode & 0o777
                );
            }
        }
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("cannot read api-key-file {}: {e}", path.display()))?;
        let entries = parse_key_file(&text);
        Ok(Self {
            path,
            stamp: FileStamp::from_meta(&meta),
            entries,
        })
    }

    /// Re-read the file if its metadata stamp changed. Emptying the file revokes
    /// all file keys; transient read errors keep the previous snapshot.
    fn maybe_reload(&mut self) {
        let Ok(meta) = std::fs::metadata(&self.path) else {
            return;
        };
        let stamp = FileStamp::from_meta(&meta);
        if stamp == self.stamp {
            return;
        }
        match std::fs::read_to_string(&self.path) {
            Ok(text) => {
                self.entries = parse_key_file(&text);
                self.stamp = stamp;
                crate::log_always!(
                    "srv  auth: reloaded {} API key(s) from {}",
                    self.entries.len(),
                    self.path.display()
                );
            }
            Err(e) => {
                crate::log_always!(
                    "srv  auth: error reloading {}: {e} (keeping previous keys)",
                    self.path.display()
                );
            }
        }
    }
}

struct KeyStore {
    static_entries: Vec<KeyEntry>,
    file: Option<Arc<Mutex<FileKeys>>>,
}

impl KeyStore {
    fn new(static_keys: &[String], file_path: Option<&Path>) -> Result<Self, String> {
        let mut static_entries = Vec::new();
        for (i, raw) in static_keys.iter().enumerate() {
            if let Some(entry) = parse_key_entry(raw, format!("key-{}", i + 1)) {
                static_entries.push(entry);
            }
        }
        let file = match file_path {
            Some(p) => Some(Arc::new(Mutex::new(FileKeys::load(p.to_path_buf())?))),
            None => None,
        };
        Ok(Self { static_entries, file })
    }

    fn enabled(&self) -> bool {
        !self.static_entries.is_empty() || self.file.is_some()
    }

    #[cfg(test)]
    fn authenticate(&self, token: &str) -> Option<String> {
        let static_hit = match_entries(&self.static_entries, token);
        let file_hit = match &self.file {
            Some(f) => {
                let mut guard = f.lock().unwrap_or_else(|e| e.into_inner());
                guard.maybe_reload();
                match_entries(&guard.entries, token)
            }
            None => None,
        };
        static_hit.or(file_hit)
    }

    async fn authenticate_async(&self, token: &str) -> Option<String> {
        let static_hit = match_entries(&self.static_entries, token);
        let file_hit = match &self.file {
            Some(f) => {
                let f = Arc::clone(f);
                let tok = token.to_string();
                tokio::task::spawn_blocking(move || {
                    let mut guard = f.lock().unwrap_or_else(|e| e.into_inner());
                    guard.maybe_reload();
                    match_entries(&guard.entries, &tok)
                })
                .await
                .ok()
                .flatten()
            }
            None => None,
        };
        static_hit.or(file_hit)
    }
}

/// Per-key sliding-window RPM rate limiter and active concurrency tracker.
struct KeyLimiter {
    rpm: Option<u32>,
    max_concurrent: Option<usize>,
    windows: Mutex<HashMap<String, VecDeque<Instant>>>,
    active: Mutex<HashMap<String, Arc<AtomicUsize>>>,
}

impl KeyLimiter {
    fn new(rpm: Option<u32>, max_concurrent: Option<usize>) -> Self {
        Self {
            rpm,
            max_concurrent,
            windows: Mutex::new(HashMap::new()),
            active: Mutex::new(HashMap::new()),
        }
    }

    fn enabled(&self) -> bool {
        self.rpm.is_some() || self.max_concurrent.is_some()
    }

    /// Check the 60-second sliding window; returns `Err(retry_after_secs)` if exceeded.
    fn check_rpm(&self, key: &str) -> Result<(), u64> {
        let Some(limit) = self.rpm else {
            return Ok(());
        };
        let now = Instant::now();
        let window = Duration::from_secs(60);
        let mut map = self.windows.lock().unwrap_or_else(|e| e.into_inner());
        let q = map.entry(key.to_string()).or_default();
        while let Some(&oldest) = q.front() {
            if now.saturating_duration_since(oldest) >= window {
                q.pop_front();
            } else {
                break;
            }
        }
        if q.len() >= limit as usize {
            let wait = q
                .front()
                .map(|&oldest| {
                    let elapsed = now.saturating_duration_since(oldest);
                    window.saturating_sub(elapsed).as_secs().max(1)
                })
                .unwrap_or(1);
            return Err(wait);
        }
        q.push_back(now);
        Ok(())
    }

    /// Try to acquire one concurrency slot for `key`.
    fn try_acquire_slot(&self, key: &str) -> Result<Option<ConcurrencyGuard>, usize> {
        let Some(cap) = self.max_concurrent else {
            return Ok(None);
        };
        let counter = {
            let mut map = self.active.lock().unwrap_or_else(|e| e.into_inner());
            map.entry(key.to_string())
                .or_insert_with(|| Arc::new(AtomicUsize::new(0)))
                .clone()
        };
        loop {
            let cur = counter.load(Ordering::Acquire);
            if cur >= cap {
                return Err(cap);
            }
            if counter
                .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Ok(Some(ConcurrencyGuard { counter }));
            }
        }
    }
}

struct ConcurrencyGuard {
    counter: Arc<AtomicUsize>,
}

impl Drop for ConcurrencyGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::Release);
    }
}

/// Wraps a response body stream so the concurrency guard stays alive until the
/// entire body (including SSE streams) finishes or the client disconnects.
struct GuardedStream {
    inner: BodyDataStream,
    _guard: ConcurrencyGuard,
}

impl Stream for GuardedStream {
    type Item = Result<Bytes, axum::Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.get_mut().inner).poll_next(cx)
    }
}

/// The bearer token of an `Authorization` header value.
fn bearer(value: &str) -> Option<&str> {
    let (scheme, token) = value.split_once(' ')?;
    scheme.eq_ignore_ascii_case("bearer").then(|| token.trim())
}

enum AuthHeader<'a> {
    Missing,
    Malformed,
    Token(&'a str),
}

fn extract_token(req: &Request) -> AuthHeader<'_> {
    if let Some(v) = req.headers().get(header::AUTHORIZATION) {
        return match v.to_str().ok().and_then(bearer) {
            Some(t) if !t.is_empty() => AuthHeader::Token(t),
            _ => AuthHeader::Malformed,
        };
    }
    if let Some(v) = req.headers().get(&X_API_KEY) {
        return match v.to_str().ok().map(str::trim) {
            Some(t) if !t.is_empty() => AuthHeader::Token(t),
            _ => AuthHeader::Malformed,
        };
    }
    AuthHeader::Missing
}

fn unauthorized(message: &str) -> Response {
    let body = json!({"error": {"message": message, "type": "invalid_request_error", "param": null, "code": "invalid_api_key"}});
    (
        StatusCode::UNAUTHORIZED,
        [(header::CONTENT_TYPE, "application/json; charset=utf-8"), (header::WWW_AUTHENTICATE, "Bearer")],
        body.to_string(),
    )
        .into_response()
}

fn rate_limited(message: &str, retry_after_secs: u64) -> Response {
    let body = json!({"error": {"message": message, "type": "rate_limit_error", "param": null, "code": "rate_limit_exceeded"}});
    let mut res = (
        StatusCode::TOO_MANY_REQUESTS,
        [(header::CONTENT_TYPE, "application/json; charset=utf-8")],
        body.to_string(),
    )
        .into_response();
    if let Ok(v) = HeaderValue::from_str(&retry_after_secs.to_string()) {
        res.headers_mut().insert(header::RETRY_AFTER, v);
    }
    res
}

struct AuthState {
    store: KeyStore,
    limiter: KeyLimiter,
    metrics: Arc<Metrics>,
}

async fn check(State(st): State<Arc<AuthState>>, mut req: Request, next: Next) -> Response {
    if OPEN_PATHS.contains(&req.uri().path()) {
        return next.run(req).await;
    }

    let key_label: Option<String> = if st.store.enabled() {
        match extract_token(&req) {
            AuthHeader::Missing => {
                return unauthorized("Missing API key: send 'Authorization: Bearer <key>' or 'x-api-key: <key>'.");
            }
            AuthHeader::Malformed => {
                return unauthorized("Incorrect API key provided.");
            }
            AuthHeader::Token(tok) => match st.store.authenticate_async(tok).await {
                Some(label) => Some(label),
                None => return unauthorized("Incorrect API key provided."),
            },
        }
    } else {
        None
    };

    let bucket = key_label.as_deref().unwrap_or("default");

    let slot_guard = match st.limiter.try_acquire_slot(bucket) {
        Ok(g) => g,
        Err(cap) => {
            st.metrics.add_rate_limited();
            let mut res = rate_limited(
                &format!("Too many concurrent requests for this API key (limit {cap})."),
                1,
            );
            if let Some(label) = key_label {
                res.extensions_mut().insert(KeyLabel(label));
            }
            return res;
        }
    };

    if let Err(wait) = st.limiter.check_rpm(bucket) {
        drop(slot_guard);
        st.metrics.add_rate_limited();
        let mut res = rate_limited(
            &format!(
                "Rate limit exceeded ({} requests/min). Retry after {wait}s.",
                st.limiter.rpm.unwrap_or(0)
            ),
            wait,
        );
        if let Some(label) = key_label {
            res.extensions_mut().insert(KeyLabel(label));
        }
        return res;
    }

    if let Some(ref label) = key_label {
        req.extensions_mut().insert(KeyLabel(label.clone()));
    }

    let mut res = next.run(req).await;

    if let Some(guard) = slot_guard {
        res = res.map(|body| {
            Body::from_stream(GuardedStream {
                inner: body.into_data_stream(),
                _guard: guard,
            })
        });
    }
    if let Some(label) = key_label {
        res.extensions_mut().insert(KeyLabel(label));
    }
    res
}

/// Wrap `app` in the key check and per-key rate/concurrency limiters; a no-op
/// when no keys, key file, or per-key limits are configured.
pub fn protect_with(app: Router, cfg: &AuthConfig, metrics: Arc<Metrics>) -> Result<Router, String> {
    let store = KeyStore::new(&cfg.api_keys, cfg.api_key_file.as_deref())?;
    let limiter = KeyLimiter::new(cfg.rate_limit_rpm, cfg.max_concurrent_per_key);
    let app = if store.enabled() || limiter.enabled() {
        let st = Arc::new(AuthState { store, limiter, metrics });
        app.layer(middleware::from_fn_with_state(st, check))
    } else {
        app
    };
    Ok(cors_layer(app, &cfg.cors_origins))
}

/// Backwards-compatible wrapper for simple static key protection.
pub fn protect(app: Router, keys: &[String]) -> Router {
    let cfg = AuthConfig { api_keys: keys.to_vec(), ..AuthConfig::default() };
    protect_with(app, &cfg, Arc::new(Metrics::default())).expect("static keys cannot fail")
}

struct CorsState {
    any: bool,
    origins: Vec<String>,
}

impl CorsState {
    fn allow_origin(&self, req_origin: Option<&str>) -> Option<(HeaderValue, bool)> {
        if self.any {
            return Some((HeaderValue::from_static("*"), false));
        }
        let origin = req_origin?;
        if self.origins.iter().any(|o| o.eq_ignore_ascii_case(origin)) {
            HeaderValue::from_str(origin).ok().map(|v| (v, true))
        } else {
            None
        }
    }
}

fn apply_cors(res: &mut Response, origin: Option<(HeaderValue, bool)>) {
    let Some((val, vary)) = origin else {
        return;
    };
    let h = res.headers_mut();
    h.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, val);
    h.insert(header::ACCESS_CONTROL_ALLOW_METHODS, HeaderValue::from_static("GET, POST, OPTIONS"));
    h.insert(
        header::ACCESS_CONTROL_ALLOW_HEADERS,
        HeaderValue::from_static("Authorization, Content-Type, x-api-key"),
    );
    h.insert(header::ACCESS_CONTROL_MAX_AGE, HeaderValue::from_static("86400"));
    if vary {
        h.append(header::VARY, HeaderValue::from_static("Origin"));
    }
}

async fn cors_mw(State(cors): State<Arc<CorsState>>, req: Request, next: Next) -> Response {
    let origin = req
        .headers()
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let allowed = cors.allow_origin(origin.as_deref());
    if req.method() == Method::OPTIONS {
        let mut res = StatusCode::NO_CONTENT.into_response();
        apply_cors(&mut res, allowed);
        return res;
    }
    let mut res = next.run(req).await;
    apply_cors(&mut res, allowed);
    res
}

/// Optional CORS layer; a no-op when `origins` is empty.
pub fn cors_layer(app: Router, origins: &[String]) -> Router {
    let cleaned: Vec<String> = origins
        .iter()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if cleaned.is_empty() {
        return app;
    }
    let any = cleaned.iter().any(|s| s == "*");
    let st = Arc::new(CorsState { any, origins: cleaned });
    app.layer(middleware::from_fn_with_state(st, cors_mw))
}

/// Generate a fresh 256-bit cryptographically random API key (`sk-<43 base64url chars>`)
/// from the OS CSPRNG (`/dev/urandom`).
pub fn generate_api_key() -> Result<String, String> {
    use std::io::Read;
    let mut bytes = [0u8; 32];
    let mut f = std::fs::File::open("/dev/urandom")
        .map_err(|e| format!("cannot read /dev/urandom to generate API key: {e}"))?;
    f.read_exact(&mut bytes)
        .map_err(|e| format!("short read from /dev/urandom: {e}"))?;
    Ok(format!("sk-{}", base64url_nopad(&bytes)))
}

fn base64url_nopad(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity((input.len() * 4).div_ceil(3));
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 0x3F) as usize] as char);
        }
    }
    out
}

/// True when `host` is a loopback address or `localhost`.
pub fn is_loopback(host: &str) -> bool {
    host.eq_ignore_ascii_case("localhost")
        || host.trim_matches(['[', ']']).parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_time_compare() {
        assert!(ct_eq(b"abc", b"abc"));
        assert!(!ct_eq(b"abc", b"abd"));
        assert!(!ct_eq(b"abc", b"abcd"));
        assert!(!ct_eq(b"", b"a"));
        // lengths differing by 256 (0 vs 256 zeros) must NOT wrap to 0
        assert!(!ct_eq(b"", &[0u8; 256]));
        assert!(!ct_eq(&[0u8; 1], &[0u8; 257]));
        assert!(key_matches(&["x".into(), "sk-2".into()], "sk-2"));
        assert!(!key_matches(&["x".into()], "y"));
    }

    #[test]
    fn key_file_parsing() {
        let text = "\n# comment\nalice:sk-aaa\n  bob : sk-bbb \nsk-bare\n";
        let entries = parse_key_file(text);
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0], KeyEntry { label: "alice".into(), secret: "sk-aaa".into() });
        assert_eq!(entries[1], KeyEntry { label: "bob".into(), secret: "sk-bbb".into() });
        assert_eq!(entries[2], KeyEntry { label: "file-1".into(), secret: "sk-bare".into() });

        // Explicit `file-1` followed by a bare key must not collide on the same bucket label.
        let collision = parse_key_file("file-1:sk-explicit\nsk-bare\n");
        assert_eq!(collision[0], KeyEntry { label: "file-1".into(), secret: "sk-explicit".into() });
        assert_eq!(collision[1], KeyEntry { label: "file-2".into(), secret: "sk-bare".into() });
    }

    #[test]
    fn bearer_parsing() {
        assert_eq!(bearer("Bearer abc"), Some("abc"));
        assert_eq!(bearer("bearer  abc "), Some("abc"));
        assert_eq!(bearer("Basic abc"), None);
        assert_eq!(bearer("abc"), None);
    }

    #[test]
    fn generated_api_keys_are_unique_and_well_formed() {
        let k1 = generate_api_key().unwrap();
        let k2 = generate_api_key().unwrap();
        assert_ne!(k1, k2);
        assert!(k1.starts_with("sk-"));
        assert_eq!(k1.len(), 3 + 43);
        assert!(k1[3..].bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'));
        let store = KeyStore::new(&[format!("generated:{k1}")], None).unwrap();
        assert_eq!(store.authenticate(&k1).as_deref(), Some("generated"));
        assert_eq!(store.authenticate(&k2), None);
    }

    #[test]
    fn loopback() {
        for h in ["127.0.0.1", "localhost", "::1", "[::1]", "127.1.2.3"] {
            assert!(is_loopback(h), "{h}");
        }
        for h in ["0.0.0.0", "192.168.1.5", "::", "example.com"] {
            assert!(!is_loopback(h), "{h}");
        }
    }
}
