//! `POST /v1/completions` (and `/completions`): a raw prompt (a string, or
//! an array of token ids) continued as text, streamed or not, in OpenAI's
//! `text_completion` shape; `ignore_eos` as llama-server and vLLM take it.
//! This is the endpoint throughput benchmarks use (`bench/throughput.py`).

use std::convert::Infallible;
use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::Response;
use decodrs_api::Engine;
use decodrs_chat::{random_id, Delta, MessageParser, ParsedMessage};
use serde_json::{json, Value};
use tokio::sync::mpsc;

use super::{blocking, build_info, error_json, error_response, json_response, now_secs, parse_body, request_options, run_generation, sse, timings_json, usage_json, AppState, GenControl, GenEvent};

/// Generated text passed through as content.
#[derive(Default)]
struct TextParser {
    msg: ParsedMessage,
}

impl MessageParser for TextParser {
    fn push(&mut self, text: &str) -> Vec<Delta> {
        if text.is_empty() {
            return Vec::new();
        }
        self.msg.content.push_str(text);
        vec![Delta::Content(text.to_string())]
    }
    fn finish(&mut self) -> Vec<Delta> {
        Vec::new()
    }
    fn message(&self) -> &ParsedMessage {
        &self.msg
    }
    fn into_message(self: Box<Self>) -> ParsedMessage {
        self.msg
    }
}

fn text_of(d: &[Delta]) -> String {
    d.iter().filter_map(|x| if let Delta::Content(s) = x { Some(s.as_str()) } else { None }).collect()
}

pub(crate) async fn completions<E: Engine + ?Sized + 'static>(State(st): State<Arc<AppState<E>>>, body: Bytes) -> Response {
    let body = match parse_body(&body) {
        Ok(b) => b,
        Err(r) => return r,
    };
    let opts = match request_options(&body, &st.cfg.default_params) {
        Ok(o) => o,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, &e),
    };
    let tokens: Vec<u32> = match body.get("prompt") {
        Some(Value::String(s)) => {
            let (engine, s) = (st.engine.clone(), s.clone());
            match blocking(move || engine.tokenize(&s, true)).await {
                Ok(t) => t,
                Err(r) => return r,
            }
        }
        Some(Value::Array(a)) => {
            let mut ids = Vec::with_capacity(a.len());
            for x in a {
                let Some(id) = x.as_u64().and_then(|v| u32::try_from(v).ok()) else {
                    return error_response(StatusCode::BAD_REQUEST, "'prompt' token ids must be unsigned 32-bit integers");
                };
                ids.push(id);
            }
            ids
        }
        _ => return error_response(StatusCode::BAD_REQUEST, "'prompt' must be a string or an array of token ids"),
    };
    let n_ctx = st.engine.n_ctx();
    if tokens.is_empty() || tokens.len() >= n_ctx {
        return error_response(StatusCode::BAD_REQUEST, &format!("prompt of {} tokens: empty or beyond the context size ({n_ctx})", tokens.len()));
    }
    let mut params = opts.params.clone();
    let room = n_ctx - tokens.len();
    params.max_tokens = st.cfg.limits.max_tokens(Some(opts.max_tokens.unwrap_or(16)), room);
    params.ignore_eos = body.get("ignore_eos").and_then(|v| v.as_bool()).unwrap_or(false);
    let (tx, mut rx) = mpsc::unbounded_channel::<GenEvent>();
    let engine = st.engine.clone();
    let (stop, log_timings) = (opts.stop.clone(), st.cfg.log_timings);
    let ctl = GenControl { deadline: st.cfg.limits.deadline(std::time::Instant::now()), guard: st.metrics.begin(), metrics: st.metrics.clone() };
    tokio::task::spawn_blocking(move || run_generation(&*engine, &tokens, &params, stop, Box::new(TextParser::default()), &tx, log_timings, ctl));
    let (id, model, created) = (format!("cmpl-{}", random_id()), st.cfg.model_alias.clone(), now_secs());
    let chunk = move |choices: Value| json!({"id": id, "object": "text_completion", "created": created, "model": model, "system_fingerprint": build_info(), "choices": choices});
    if !opts.stream {
        let mut text = String::new();
        loop {
            match rx.recv().await {
                Some(GenEvent::Deltas(d)) => text.push_str(&text_of(&d)),
                Some(GenEvent::Done { stats, finish_reason, .. }) => {
                    let mut v = chunk(json!([{"text": text, "index": 0, "logprobs": null, "finish_reason": finish_reason}]));
                    v["usage"] = usage_json(&stats);
                    v["timings"] = timings_json(&stats);
                    return json_response(StatusCode::OK, &v);
                }
                Some(GenEvent::Error(e)) => return error_response(StatusCode::INTERNAL_SERVER_ERROR, &e),
                None => return error_response(StatusCode::INTERNAL_SERVER_ERROR, "generation ended unexpectedly"),
            }
        }
    }
    let include_usage = opts.include_usage;
    let chunk = Arc::new(chunk);
    let events = futures_util::stream::unfold(Some(rx), move |rx| {
        let chunk = chunk.clone();
        async move {
            let mut rx = rx?;
            let (text, keep) = match rx.recv().await {
                Some(GenEvent::Deltas(d)) => (sse(&chunk(json!([{"text": text_of(&d), "index": 0, "logprobs": null, "finish_reason": null}]))), true),
                Some(GenEvent::Done { stats, finish_reason, .. }) => {
                    let mut fin = chunk(json!([{"text": "", "index": 0, "logprobs": null, "finish_reason": finish_reason}]));
                    fin["timings"] = timings_json(&stats);
                    let mut s = sse(&fin);
                    if include_usage {
                        let mut u = chunk(json!([]));
                        u["usage"] = usage_json(&stats);
                        s.push_str(&sse(&u));
                    }
                    s.push_str("data: [DONE]\n\n");
                    (s, false)
                }
                Some(GenEvent::Error(e)) => (format!("{}data: [DONE]\n\n", sse(&error_json(500, &e, "server_error"))), false),
                None => return None,
            };
            Some((Ok::<Bytes, Infallible>(Bytes::from(text)), if keep { Some(rx) } else { None }))
        }
    });
    Response::builder().status(StatusCode::OK).header(header::CONTENT_TYPE, "text/event-stream").header(header::CACHE_CONTROL, "no-cache").body(Body::from_stream(events)).unwrap()
}
