//! `POST /v1/chat/completions` (and `/chat/completions`), streaming and non-streaming.

use std::convert::Infallible;
use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::Response;
use decodrs_api::Engine;
use decodrs_chat::random_id;
use futures_util::StreamExt as _;
use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::generate::{
    deltas_to_json, message_json, request_options, run_generation, timings_json, usage_json,
    GenControl, GenEvent,
};
use crate::{
    blocking, build_info, error_json, error_response, json_response, now_secs, parse_body, sse,
    AppState,
};

struct ChunkMeta {
    id: String,
    model: String,
    created: u64,
}

impl ChunkMeta {
    fn chunk(&self, choices: Value) -> Value {
        json!({
            "choices": choices,
            "created": self.created,
            "id": self.id,
            "model": self.model,
            "system_fingerprint": build_info(),
            "object": "chat.completion.chunk",
        })
    }

    fn delta_chunk(&self, delta: Value) -> Value {
        self.chunk(json!([{"finish_reason": null, "index": 0, "delta": delta}]))
    }
}

pub(crate) async fn chat_completions<E: Engine + ?Sized + 'static>(
    State(st): State<Arc<AppState<E>>>,
    body: Bytes,
) -> Response {
    let arrived = std::time::Instant::now();
    if st.cfg.log_requests {
        log_always!(
            "[decodrs-server] POST /v1/chat/completions {}",
            String::from_utf8_lossy(&body)
        );
    }
    let body = match parse_body(&body) {
        Ok(b) => b,
        Err(r) => return r,
    };
    let opts = match request_options(&body, &st.cfg.default_params) {
        Ok(o) => o,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, &e),
    };
    let prepared = match st.formatter.prepare(&body) {
        Ok(p) => p,
        Err(e) => return error_response(StatusCode::BAD_REQUEST, &e.0),
    };
    if st.cfg.log_requests {
        log_always!("[decodrs-server] prompt:\n{}", prepared.prompt);
    }

    let engine = st.engine.clone();
    let prompt = prepared.prompt.clone();
    let media = prepared.media.clone();
    let marker = prepared.media_marker.clone();
    // the rendered prompt cut at its images: text tokenized, each image
    // encoded by the engine (its begin / end markers and placeholders)
    let tokens = match blocking(move || -> Result<Vec<u32>, String> {
        if media.is_empty() {
            return Ok(engine.tokenize(&prompt, true));
        }
        let pieces: Vec<&str> = prompt.split(marker.as_str()).collect();
        if pieces.len() != media.len() + 1 {
            return Err(format!("the chat template placed {} of {} images", pieces.len() - 1, media.len()));
        }
        let mut out = Vec::new();
        for (i, piece) in pieces.iter().enumerate() {
            out.extend(engine.tokenize(piece, true));
            if let Some(m) = media.get(i) {
                out.extend(engine.add_media(m)?);
            }
        }
        Ok(out)
    })
    .await
    {
        Ok(Ok(t)) => Ok(t),
        Ok(Err(e)) => return error_response(StatusCode::BAD_REQUEST, &e),
        Err(r) => Err(r),
    };
    let tokens = match tokens {
        Ok(t) => t,
        Err(r) => return r,
    };
    let n_ctx = st.engine.n_ctx();
    if tokens.is_empty() {
        return error_response(StatusCode::BAD_REQUEST, "rendered prompt is empty");
    }
    if tokens.len() >= n_ctx {
        return json_response(
            StatusCode::BAD_REQUEST,
            &json!({"error": {
                "code": 400,
                "message": format!("request ({} tokens) exceeds the available context size ({} tokens), try increasing it", tokens.len(), n_ctx),
                "type": "exceed_context_size_error",
                "n_prompt_tokens": tokens.len(),
                "n_ctx": n_ctx,
            }}),
        );
    }
    let mut params = opts.params.clone();
    if params.grammar.is_some()
        && params.grammar_trigger.is_none()
        && prepared.start == decodrs_chat::ParseStart::Reasoning
        && prepared.format.name() != "inkling"
        && !params.grammar.as_deref().unwrap_or("").contains("</think>")
    {
        params.grammar_trigger = Some("</think>".into());
    }
    let room = n_ctx - tokens.len();
    params.max_tokens = st.cfg.limits.max_tokens(opts.max_tokens, room);

    let (tx, mut rx) = mpsc::unbounded_channel::<GenEvent>();
    let engine = st.engine.clone();
    let parser = prepared.new_parser();
    let stop = opts.stop.clone();
    let log_timings = st.cfg.log_timings;
    let ctl = GenControl {
        deadline: st.cfg.limits.deadline(arrived),
        guard: st.metrics.begin(),
        metrics: st.metrics.clone(),
    };
    tokio::task::spawn_blocking(move || {
        run_generation(&*engine, &tokens, &params, stop, parser, &tx, log_timings, ctl);
    });

    let meta = ChunkMeta {
        id: format!("chatcmpl-{}", random_id()),
        model: st.cfg.model_alias.clone(),
        created: now_secs(),
    };

    if !opts.stream {
        loop {
            match rx.recv().await {
                Some(GenEvent::Deltas(_)) => continue,
                Some(GenEvent::Done {
                    stats,
                    finish_reason,
                    message,
                }) => {
                    let v = json!({
                        "choices": [{"finish_reason": finish_reason, "index": 0, "message": message_json(&message)}],
                        "created": meta.created,
                        "model": meta.model,
                        "system_fingerprint": build_info(),
                        "object": "chat.completion",
                        "usage": usage_json(&stats),
                        "id": meta.id,
                        "timings": timings_json(&stats),
                    });
                    return json_response(StatusCode::OK, &v);
                }
                Some(GenEvent::Error(e)) => {
                    return error_response(StatusCode::INTERNAL_SERVER_ERROR, &e)
                }
                None => {
                    return error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "generation ended unexpectedly",
                    )
                }
            }
        }
    }

    let include_usage = opts.include_usage;
    let first = sse(&meta.delta_chunk(json!({"role": "assistant", "content": null})));
    let meta = Arc::new(meta);
    let events = futures_util::stream::unfold(Some(rx), move |rx| {
        let meta = meta.clone();
        async move {
            let mut rx = rx?;
            let ev = rx.recv().await;
            let (text, keep) = match ev {
                Some(GenEvent::Deltas(d)) => {
                    let s: String = deltas_to_json(&d)
                        .iter()
                        .map(|x| sse(&meta.delta_chunk(x.clone())))
                        .collect();
                    (s, true)
                }
                Some(GenEvent::Done {
                    stats,
                    finish_reason,
                    ..
                }) => {
                    let mut fin = meta
                        .chunk(json!([{"finish_reason": finish_reason, "index": 0, "delta": {}}]));
                    let mut s;
                    if include_usage {
                        s = sse(&fin);
                        let mut u = meta.chunk(json!([]));
                        u["usage"] = usage_json(&stats);
                        u["timings"] = timings_json(&stats);
                        s.push_str(&sse(&u));
                    } else {
                        fin["timings"] = timings_json(&stats);
                        s = sse(&fin);
                    }
                    s.push_str("data: [DONE]\n\n");
                    (s, false)
                }
                Some(GenEvent::Error(e)) => {
                    let mut s = sse(&error_json(500, &e, "server_error"));
                    s.push_str("data: [DONE]\n\n");
                    (s, false)
                }
                None => return None,
            };
            Some((
                Ok::<Bytes, Infallible>(Bytes::from(text)),
                if keep { Some(rx) } else { None },
            ))
        }
    });
    let stream = futures_util::stream::iter([Ok::<Bytes, Infallible>(Bytes::from(first))])
        .chain(futures_util::StreamExt::boxed(events));
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(stream))
        .unwrap()
}
