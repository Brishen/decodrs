//! Simple utility endpoints: `/health`, `/v1/models`, `/metrics`, `/props`,
//! `/tokenize`, `/detokenize`, `/apply-template`.

use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use decodrs_api::Engine;
use serde_json::{json, Value};

use crate::{blocking, build_info, error_response, json_response, now_secs, parse_body, AppState};

pub(crate) async fn health() -> Response {
    json_response(StatusCode::OK, &json!({"status": "ok"}))
}

pub(crate) async fn models<E: Engine + ?Sized + 'static>(State(st): State<Arc<AppState<E>>>) -> Response {
    let alias = &st.cfg.model_alias;
    json_response(
        StatusCode::OK,
        &json!({
            "object": "list",
            "data": [{
                "id": alias,
                "aliases": [alias],
                "tags": [],
                "object": "model",
                "created": now_secs(),
                "owned_by": "decodrs",
                "meta": {"n_ctx": st.engine.n_ctx()},
            }],
        }),
    )
}

pub(crate) async fn metrics_page<E: Engine + ?Sized + 'static>(State(st): State<Arc<AppState<E>>>) -> Response {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")],
        st.metrics.render(&st.engine.metrics()),
    )
        .into_response()
}

pub(crate) async fn props<E: Engine + ?Sized + 'static>(State(st): State<Arc<AppState<E>>>) -> Response {
    json_response(
        StatusCode::OK,
        &json!({
            "default_generation_settings": {"n_ctx": st.engine.n_ctx()},
            "total_slots": 1,
            "model_alias": st.cfg.model_alias,
            "chat_template": st.formatter.template().source(),
            "bos_token": st.formatter.bos_token,
            "eos_token": st.formatter.eos_token,
            "build_info": build_info(),
            "modalities": {"vision": st.engine.supports_images(), "audio": false, "video": false},
        }),
    )
}

pub(crate) async fn tokenize<E: Engine + ?Sized + 'static>(
    State(st): State<Arc<AppState<E>>>,
    body: Bytes,
) -> Response {
    let body = match parse_body(&body) {
        Ok(b) => b,
        Err(r) => return r,
    };
    let content = body
        .get("content")
        .and_then(|c| c.as_str())
        .unwrap_or("")
        .to_string();
    let parse_special = body
        .get("parse_special")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let with_pieces = body
        .get("with_pieces")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let engine = st.engine.clone();
    let res = blocking(move || {
        let toks = engine.tokenize(&content, parse_special);
        if !with_pieces {
            return json!({"tokens": toks});
        }
        let items: Vec<Value> = toks
            .iter()
            .map(|&t| {
                let b = engine.token_bytes(t);
                let piece = match String::from_utf8(b.clone()) {
                    Ok(s) => json!(s),
                    Err(_) => json!(b),
                };
                json!({"id": t, "piece": piece})
            })
            .collect();
        json!({"tokens": items})
    })
    .await;
    match res {
        Ok(v) => json_response(StatusCode::OK, &v),
        Err(r) => r,
    }
}

pub(crate) async fn detokenize<E: Engine + ?Sized + 'static>(
    State(st): State<Arc<AppState<E>>>,
    body: Bytes,
) -> Response {
    let body = match parse_body(&body) {
        Ok(b) => b,
        Err(r) => return r,
    };
    let toks: Vec<u32> = match body.get("tokens") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(a)) => {
            let mut ids = Vec::with_capacity(a.len());
            for x in a {
                let Some(id) = x.as_u64().and_then(|v| u32::try_from(v).ok()) else {
                    return error_response(StatusCode::BAD_REQUEST, "'tokens' must be an array of unsigned 32-bit integers");
                };
                ids.push(id);
            }
            ids
        }
        Some(_) => return error_response(StatusCode::BAD_REQUEST, "'tokens' must be an array of unsigned 32-bit integers"),
    };
    let engine = st.engine.clone();
    match blocking(move || {
        let mut bytes = Vec::new();
        for t in toks {
            bytes.extend(engine.token_bytes(t));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    })
    .await
    {
        Ok(s) => json_response(StatusCode::OK, &json!({"content": s})),
        Err(r) => r,
    }
}

pub(crate) async fn apply_template<E: Engine + ?Sized + 'static>(
    State(st): State<Arc<AppState<E>>>,
    body: Bytes,
) -> Response {
    let body = match parse_body(&body) {
        Ok(b) => b,
        Err(r) => return r,
    };
    match st.formatter.prepare(&body) {
        Ok(p) => json_response(StatusCode::OK, &json!({"prompt": p.prompt})),
        Err(e) => error_response(StatusCode::BAD_REQUEST, &e.0),
    }
}
