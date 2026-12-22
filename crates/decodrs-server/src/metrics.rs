//! `GET /metrics` in the Prometheus text format.
//!
//! Server-side numbers are atomics bumped on the request path (the one
//! mutex, the per-endpoint/status table, is held for a map update and is
//! never held across engine calls). Engine numbers come from
//! [`decodrs_api::Engine::metrics`], which must not block on the engine.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use axum::extract::{Request, State};
use axum::middleware::{self, Next};
use axum::response::Response;
use axum::Router;
use decodrs_api::{EngineMetric, GenStats};

/// Paths that get their own label; anything else is `other` (bounded labels).
const ENDPOINTS: &[&str] = &[
    "/health", "/v1/health", "/models", "/v1/models", "/props", "/tokenize", "/detokenize", "/apply-template",
    "/chat/completions", "/v1/chat/completions", "/completions", "/v1/completions", "/metrics", "/models/load", "/models/unload",
];

fn endpoint_label(path: &str) -> &'static str {
    ENDPOINTS.iter().copied().find(|e| *e == path).unwrap_or("other")
}

/// Escape a Prometheus text-format label value (`\`, `"`, and `\n`).
fn escape_label_value(v: &str) -> String {
    let mut out = String::with_capacity(v.len());
    for c in v.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(c),
        }
    }
    out
}

#[derive(Default)]
pub struct Metrics {
    requests: Mutex<BTreeMap<(&'static str, u16), u64>>,
    requests_by_key: Mutex<BTreeMap<(String, u16), u64>>,
    in_flight: AtomicI64,
    awaiting_first_token: AtomicI64,
    prompt_evaluated: AtomicU64,
    prompt_cached: AtomicU64,
    generated: AtomicU64,
    timeouts: AtomicU64,
    rate_limited: AtomicU64,
}

impl Metrics {
    fn record_request(&self, endpoint: &'static str, status: u16) {
        *self.requests.lock().unwrap_or_else(|e| e.into_inner()).entry((endpoint, status)).or_insert(0) += 1;
    }

    fn record_key_request(&self, key: &str, status: u16) {
        *self.requests_by_key.lock().unwrap_or_else(|e| e.into_inner()).entry((key.to_string(), status)).or_insert(0) += 1;
    }

    /// A generation starts; the guard ends it on drop.
    pub fn begin(self: &Arc<Self>) -> InFlight {
        self.in_flight.fetch_add(1, Relaxed);
        self.awaiting_first_token.fetch_add(1, Relaxed);
        InFlight { m: self.clone(), awaiting: true }
    }

    /// Token totals of a finished generation.
    pub fn add_stats(&self, s: &GenStats) {
        self.prompt_evaluated.fetch_add(s.prompt_eval_tokens as u64, Relaxed);
        self.prompt_cached.fetch_add(s.prompt_tokens.saturating_sub(s.prompt_eval_tokens) as u64, Relaxed);
        self.generated.fetch_add(s.completion_tokens as u64, Relaxed);
    }

    pub fn add_timeout(&self) {
        self.timeouts.fetch_add(1, Relaxed);
    }

    pub fn add_rate_limited(&self) {
        self.rate_limited.fetch_add(1, Relaxed);
    }

    /// The scrape: server numbers, then the engine's.
    pub fn render(&self, engine: &[EngineMetric]) -> String {
        let mut o = String::new();
        let mut block = |name: &str, help: &str, kind: &str, rows: &[(String, f64)]| {
            let _ = writeln!(o, "# HELP {name} {help}\n# TYPE {name} {kind}");
            for (labels, v) in rows {
                let _ = writeln!(o, "{name}{labels} {v}");
            }
        };
        let reqs: Vec<(String, f64)> = self
            .requests
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|((e, s), n)| (format!("{{endpoint=\"{e}\",status=\"{s}\"}}"), *n as f64))
            .collect();
        block("decodrs_requests_total", "HTTP requests by endpoint and status.", "counter", &reqs);
        let by_key: Vec<(String, f64)> = self
            .requests_by_key
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|((k, s), n)| (format!("{{key=\"{}\",status=\"{s}\"}}", escape_label_value(k)), *n as f64))
            .collect();
        if !by_key.is_empty() {
            block("decodrs_requests_by_key_total", "Authenticated HTTP requests by API key label and status.", "counter", &by_key);
        }
        let one = |v: f64| vec![(String::new(), v)];
        block("decodrs_requests_in_flight", "Generations accepted and not yet finished.", "gauge", &one(self.in_flight.load(Relaxed) as f64));
        block("decodrs_requests_awaiting_first_token", "Generations that have not produced a token yet (waiting or reading the prompt).", "gauge", &one(self.awaiting_first_token.load(Relaxed) as f64));
        block("decodrs_prompt_tokens_evaluated_total", "Prompt tokens evaluated.", "counter", &one(self.prompt_evaluated.load(Relaxed) as f64));
        block("decodrs_prompt_tokens_cached_total", "Prompt tokens served from the prompt cache.", "counter", &one(self.prompt_cached.load(Relaxed) as f64));
        block("decodrs_generated_tokens_total", "Tokens generated.", "counter", &one(self.generated.load(Relaxed) as f64));
        block("decodrs_request_timeouts_total", "Generations stopped by --request-timeout.", "counter", &one(self.timeouts.load(Relaxed) as f64));
        block("decodrs_rate_limited_total", "Requests rejected with 429 by --rate-limit-rpm or --max-concurrent-per-key.", "counter", &one(self.rate_limited.load(Relaxed) as f64));
        // engine metrics, grouped by name in first-seen order
        let mut names: Vec<&EngineMetric> = Vec::new();
        for m in engine {
            if !names.iter().any(|n| n.name == m.name) {
                names.push(m);
            }
        }
        for first in names {
            let rows: Vec<(String, f64)> = engine
                .iter()
                .filter(|m| m.name == first.name)
                .map(|m| (m.label.as_ref().map(|(k, v)| format!("{{{k}=\"{}\"}}", escape_label_value(v))).unwrap_or_default(), m.value))
                .collect();
            block(first.name, first.help, if first.counter { "counter" } else { "gauge" }, &rows);
        }
        o
    }
}

/// Marks one generation in flight until dropped.
pub struct InFlight {
    m: Arc<Metrics>,
    awaiting: bool,
}

impl InFlight {
    /// The first token arrived (idempotent).
    pub fn first_token(&mut self) {
        if std::mem::take(&mut self.awaiting) {
            self.m.awaiting_first_token.fetch_sub(1, Relaxed);
        }
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        self.first_token();
        self.m.in_flight.fetch_sub(1, Relaxed);
    }
}

async fn count(State(m): State<Arc<Metrics>>, req: Request, next: Next) -> Response {
    let endpoint = endpoint_label(req.uri().path());
    let method = req.method().clone();
    let start = Instant::now();
    let res = next.run(req).await;
    let status = res.status().as_u16();
    m.record_request(endpoint, status);
    if let Some(crate::auth::KeyLabel(label)) = res.extensions().get::<crate::auth::KeyLabel>() {
        m.record_key_request(label, status);
        crate::log_debug!("srv  request: {method} {endpoint} -> {status} key={label} in {:.1} ms", start.elapsed().as_secs_f64() * 1e3);
    } else {
        crate::log_debug!("srv  request: {method} {endpoint} -> {status} in {:.1} ms", start.elapsed().as_secs_f64() * 1e3);
    }
    res
}

/// Count every request that reaches `app` (wrap it outermost, so 401s count).
pub fn count_layer(app: Router, m: Arc<Metrics>) -> Router {
    app.layer(middleware::from_fn_with_state(m, count))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes_prometheus_label_values() {
        let m = Metrics::default();
        let rendered = m.render(&[EngineMetric {
            name: "decodrs_model_loaded",
            help: "test",
            counter: false,
            label: Some(("model", "bad\"name\\with\nnewline".into())),
            value: 1.0,
        }]);
        assert!(
            rendered.contains(r#"decodrs_model_loaded{model="bad\"name\\with\nnewline"} 1"#),
            "{rendered}"
        );
    }
}
