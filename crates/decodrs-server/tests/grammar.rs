//! HTTP option parsing & endpoint validation tests for grammar and JSON Schema constraining.

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use decodrs_api::GenParams;
use decodrs_server::mock::{MockEngine, Script};
use decodrs_server::{request_options, router, ServerConfig};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

async fn post(app: &Router, path: &str, body: Value) -> (StatusCode, Value) {
    let req = Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let res = app.clone().oneshot(req).await.unwrap();
    let status = res.status();
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    (status, serde_json::from_str(&text).unwrap_or_else(|_| panic!("not JSON: {text}")))
}

#[test]
fn request_options_parses_response_format_and_grammar() {
    let d = GenParams::default();

    // response_format: text -> None
    let o = request_options(&json!({"response_format": {"type": "text"}}), &d).unwrap();
    assert!(o.params.grammar.is_none());

    // response_format: json_object -> compiled GBNF
    let o = request_options(&json!({"response_format": {"type": "json_object"}}), &d).unwrap();
    assert!(o.params.grammar.as_deref().unwrap().contains("root ::="));

    // response_format: json_schema (OpenAI nested form)
    let o = request_options(
        &json!({
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "person",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": { "name": { "type": "string" } },
                        "required": ["name"],
                        "additionalProperties": false
                    }
                }
            }
        }),
        &d,
    )
    .unwrap();
    assert!(o.params.grammar.is_some());

    // response_format: json_schema (shorthand form)
    let o = request_options(
        &json!({
            "response_format": {
                "type": "json_schema",
                "schema": { "type": "boolean" }
            }
        }),
        &d,
    )
    .unwrap();
    assert!(o.params.grammar.is_some());

    // Top-level json_schema
    let o = request_options(&json!({"json_schema": {"type": "integer"}}), &d).unwrap();
    assert!(o.params.grammar.is_some());

    // Top-level raw GBNF grammar
    let o = request_options(&json!({"grammar": "root ::= \"yes\" | \"no\""}), &d).unwrap();
    assert_eq!(o.params.grammar.as_deref(), Some("root ::= \"yes\" | \"no\""));

    // Empty grammar string does not conflict with response_format
    let o = request_options(
        &json!({"response_format": {"type": "json_object"}, "grammar": ""}),
        &d,
    )
    .unwrap();
    assert!(o.params.grammar.is_some());
}

#[test]
fn request_options_rejects_invalid_grammar_and_conflicts() {
    let d = GenParams::default();

    // Unsupported response_format.type
    assert!(request_options(&json!({"response_format": {"type": "xml"}}), &d).is_err());
    // Missing schema
    assert!(request_options(&json!({"response_format": {"type": "json_schema"}}), &d).is_err());
    // Invalid GBNF (no root rule)
    assert!(request_options(&json!({"grammar": "foo ::= \"bar\""}), &d).is_err());
    // Conflicting response_format + grammar
    assert!(request_options(
        &json!({"response_format": {"type": "json_object"}, "grammar": "root ::= \"a\""}),
        &d
    )
    .is_err());
    // Conflicting response_format + json_schema
    assert!(request_options(
        &json!({"response_format": {"type": "json_object"}, "json_schema": {"type": "string"}}),
        &d
    )
    .is_err());
}

#[tokio::test]
async fn http_endpoints_validate_grammar_and_set_reasoning_trigger() {
    let engine = Arc::new(MockEngine::new(Script::Fixed(
        "thinking\n</think>\n\n{\"ok\":true}".into(),
    )));
    let app = router(engine.clone(), ServerConfig::default()).unwrap();

    // Invalid GBNF returns 400 Bad Request
    let (status, _) = post(
        &app,
        "/v1/completions",
        json!({"prompt": "hi", "grammar": "not_root ::= \"x\""}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // Invalid response_format.type returns 400 Bad Request
    let (status, _) = post(
        &app,
        "/v1/chat/completions",
        json!({
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "bogus"}
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // Valid response_format json_schema with reasoning enabled succeeds and passes
    // grammar + </think> trigger to the engine.
    let (status, body) = post(
        &app,
        "/v1/chat/completions",
        json!({
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "reply",
                    "schema": {
                        "type": "object",
                        "properties": {"ok": {"type": "boolean"}},
                        "required": ["ok"],
                        "additionalProperties": false
                    }
                }
            }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "unexpected error: {body}");
    assert_eq!(body["choices"][0]["message"]["content"], "{\"ok\":true}");
    assert_eq!(body["choices"][0]["message"]["reasoning_content"], "thinking\n");
    {
        let rec = engine.record.params.lock().unwrap();
        assert_eq!(rec.len(), 1);
        assert!(rec[0].grammar.is_some());
        assert_eq!(rec[0].grammar_trigger.as_deref(), Some("</think>"));
    }

    // With enable_thinking=false, grammar activates immediately (trigger is None).
    engine.set_script(Script::Fixed("{\"ok\":true}".into()));
    let (status, body) = post(
        &app,
        "/v1/chat/completions",
        json!({
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": false},
            "response_format": {"type": "json_object"}
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "unexpected error: {body}");
    assert_eq!(body["choices"][0]["message"]["content"], "{\"ok\":true}");
    {
        let rec = engine.record.params.lock().unwrap();
        assert_eq!(rec.len(), 2);
        assert!(rec[1].grammar.is_some());
        assert_eq!(rec[1].grammar_trigger, None);
    }
}
