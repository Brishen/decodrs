//! End-to-end HTTP tests against `MockEngine`.

use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use decodrs_api::StopReason;
use decodrs_server::mock::{MockEngine, Script};
use decodrs_server::{router, ServerConfig};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const REASONING_TEXT: &str = "The user greets me. I should reply <b>kindly</b>.\n</think>\n\nHello there! 👋 Nice to meet you.";
const REASONING_TOOL: &str = "The user wants a directory listing; use bash.\n</think>\n\n<tool_call>\n<function=bash>\n<parameter=command>\nls -la \"/tmp/ü dir\"\n</parameter>\n<parameter=timeout>\n5000\n</parameter>\n</function>\n</tool_call>";

fn app_with(engine: Arc<MockEngine>) -> Router {
    router(engine, ServerConfig::default()).unwrap()
}

fn mock(script: &str) -> Arc<MockEngine> {
    Arc::new(MockEngine::new(Script::Fixed(script.into())))
}

fn bash_tools() -> Value {
    json!([{
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The command"},
                    "timeout": {"type": "number", "description": "Timeout in ms"}
                },
                "required": ["command"]
            }
        }
    }])
}

async fn call(app: &Router, method: &str, path: &str, body: Option<Value>) -> (StatusCode, String) {
    let req = Request::builder()
        .method(method)
        .uri(path)
        .header("content-type", "application/json")
        .body(match body {
            Some(b) => Body::from(b.to_string()),
            None => Body::empty(),
        })
        .unwrap();
    let res = app.clone().oneshot(req).await.unwrap();
    let status = res.status();
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

async fn post(app: &Router, path: &str, body: Value) -> (StatusCode, Value) {
    let (s, text) = call(app, "POST", path, Some(body)).await;
    (
        s,
        serde_json::from_str(&text).unwrap_or_else(|_| panic!("not JSON: {text}")),
    )
}

/// Parse an SSE body into JSON chunks; asserts framing and the final [DONE].
fn parse_sse(body: &str) -> Vec<Value> {
    assert!(
        body.ends_with("data: [DONE]\n\n"),
        "stream must end with [DONE]: {body:?}"
    );
    let mut out = Vec::new();
    for ev in body.split("\n\n").filter(|e| !e.is_empty()) {
        let data = ev
            .strip_prefix("data: ")
            .unwrap_or_else(|| panic!("bad SSE event {ev:?}"));
        if data == "[DONE]" {
            continue;
        }
        out.push(serde_json::from_str(data).unwrap());
    }
    out
}

struct StreamSummary {
    reasoning: String,
    content: String,
    tool_calls: Vec<(String, String, String)>, // id, name, args
    finish_reason: Option<String>,
    usage: Option<Value>,
}

fn summarize(chunks: &[Value]) -> StreamSummary {
    let mut s = StreamSummary {
        reasoning: String::new(),
        content: String::new(),
        tool_calls: vec![],
        finish_reason: None,
        usage: None,
    };
    for (i, c) in chunks.iter().enumerate() {
        assert_eq!(c["object"], "chat.completion.chunk");
        assert!(c["id"].as_str().unwrap().starts_with("chatcmpl-"));
        if let Some(u) = c.get("usage") {
            assert_eq!(c["choices"], json!([]), "usage chunk has empty choices");
            s.usage = Some(u.clone());
            continue;
        }
        let ch = &c["choices"][0];
        let delta = &ch["delta"];
        if i == 0 {
            assert_eq!(delta, &json!({"role": "assistant", "content": null}));
            continue;
        }
        if let Some(fr) = ch["finish_reason"].as_str() {
            assert_eq!(delta, &json!({}));
            s.finish_reason = Some(fr.to_string());
            continue;
        }
        assert!(ch["finish_reason"].is_null());
        if let Some(r) = delta.get("reasoning_content") {
            s.reasoning.push_str(r.as_str().unwrap());
        }
        if let Some(t) = delta.get("content") {
            let t = t.as_str().unwrap();
            for tag in [
                "<think>",
                "</think>",
                "<tool_call",
                "<function=",
                "<parameter=",
            ] {
                assert!(!t.contains(tag), "markup leaked into content delta: {t:?}");
            }
            s.content.push_str(t);
        }
        if let Some(tcs) = delta.get("tool_calls") {
            for tc in tcs.as_array().unwrap() {
                let idx = tc["index"].as_u64().unwrap() as usize;
                if idx == s.tool_calls.len() {
                    // First delta for a call: id + type + name (OpenAI streaming shape).
                    assert_eq!(tc["type"], "function");
                    let id = tc["id"]
                        .as_str()
                        .expect("first tool delta carries id")
                        .to_string();
                    let name = tc["function"]["name"]
                        .as_str()
                        .expect("first tool delta carries name")
                        .to_string();
                    s.tool_calls.push((id, name, String::new()));
                } else {
                    assert!(tc.get("id").is_none() && tc["function"].get("name").is_none());
                }
                if let Some(a) = tc["function"].get("arguments") {
                    s.tool_calls[idx].2.push_str(a.as_str().unwrap());
                }
            }
        }
    }
    s
}

#[tokio::test]
async fn health_models_props_tokenize() {
    let app = app_with(mock("x"));
    let (s, body) = call(&app, "GET", "/health", None).await;
    assert_eq!((s, body.as_str()), (StatusCode::OK, r#"{"status":"ok"}"#));
    let (s, body) = call(&app, "GET", "/v1/models", None).await;
    assert_eq!(s, StatusCode::OK);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["object"], "list");
    assert_eq!(v["data"][0]["id"], "bonsai");
    let (s, body) = call(&app, "GET", "/props", None).await;
    assert_eq!(s, StatusCode::OK);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["chat_template"], decodrs_chat::DECODRS_CHAT_TEMPLATE);
    assert_eq!(v["eos_token"], "<|im_end|>");

    let (s, v) = post(&app, "/tokenize", json!({"content": "hé"})).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(v, json!({"tokens": [104, 233]}));
    let (_, v) = post(
        &app,
        "/tokenize",
        json!({"content": "hé", "with_pieces": true}),
    )
    .await;
    assert_eq!(
        v,
        json!({"tokens": [{"id": 104, "piece": "h"}, {"id": 233, "piece": "é"}]})
    );
    let (_, v) = post(&app, "/detokenize", json!({"tokens": [104, 233]})).await;
    assert_eq!(v, json!({"content": "hé"}));
}

#[tokio::test]
async fn apply_template_endpoint_matches_fixture() {
    let app = app_with(mock("x"));
    let cases: Vec<Value> = serde_json::from_str(include_str!(
        "../../decodrs-chat/tests/fixtures/apply_template_cases.json"
    ))
    .unwrap();
    for case in cases.iter().filter(|c| c.get("prompt").is_some()) {
        let (s, v) = post(&app, "/apply-template", case["request"].clone()).await;
        assert_eq!(s, StatusCode::OK, "{}", case["name"]);
        assert_eq!(v["prompt"], case["prompt"], "{}", case["name"]);
    }
}

#[tokio::test]
async fn non_stream_reasoning_and_text() {
    let engine = mock(REASONING_TEXT);
    let app = app_with(engine.clone());
    let (s, v) = post(
        &app,
        "/v1/chat/completions",
        json!({"model": "whatever", "messages": [{"role": "user", "content": "Hi"}]}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    assert_eq!(v["object"], "chat.completion");
    assert_eq!(v["model"], "bonsai");
    let ch = &v["choices"][0];
    assert_eq!(ch["finish_reason"], "stop");
    assert_eq!(ch["message"]["role"], "assistant");
    assert_eq!(
        ch["message"]["content"],
        "Hello there! 👋 Nice to meet you."
    );
    assert_eq!(
        ch["message"]["reasoning_content"],
        "The user greets me. I should reply <b>kindly</b>.\n"
    );
    assert!(ch["message"].get("tool_calls").is_none());
    let n = REASONING_TEXT.chars().count() as u64;
    assert_eq!(v["usage"]["completion_tokens"], n);
    let prompt = engine.record.prompts.lock().unwrap()[0].clone();
    assert_eq!(
        prompt,
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n"
    );
    assert_eq!(v["usage"]["prompt_tokens"], prompt.chars().count() as u64);
    assert_eq!(v["timings"]["predicted_n"], n);
}

#[tokio::test]
async fn stream_reasoning_and_text_with_usage() {
    let engine = Arc::new({
        let mut m = MockEngine::new(Script::Fixed(REASONING_TEXT.into()));
        m.byte_tokens = true; // split multi-byte chars across tokens
        m
    });
    let app = app_with(engine);
    let (s, body) = call(
        &app,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "model": "m", "stream": true, "stream_options": {"include_usage": true},
            "messages": [{"role": "user", "content": "Hi"}]
        })),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let chunks = parse_sse(&body);
    let sum = summarize(&chunks);
    assert_eq!(
        sum.reasoning,
        "The user greets me. I should reply <b>kindly</b>.\n"
    );
    assert_eq!(sum.content, "Hello there! 👋 Nice to meet you.");
    assert_eq!(sum.finish_reason.as_deref(), Some("stop"));
    let usage = sum.usage.expect("usage chunk");
    assert_eq!(usage["completion_tokens"], REASONING_TEXT.len() as u64);
    assert!(chunks.last().unwrap().get("timings").is_some());
    // Many small deltas, not one big blob: streaming is incremental.
    assert!(chunks.len() > 20);
}

#[tokio::test]
async fn stream_without_usage_puts_timings_on_finish_chunk() {
    let app = app_with(mock(REASONING_TEXT));
    let (_, body) = call(
        &app,
        "POST",
        "/v1/chat/completions",
        Some(json!({"stream": true, "messages": [{"role": "user", "content": "Hi"}]})),
    )
    .await;
    let chunks = parse_sse(&body);
    let last = chunks.last().unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "stop");
    assert!(last.get("timings").is_some());
    assert!(chunks.iter().all(|c| c.get("usage").is_none()));
}

#[tokio::test]
async fn non_stream_tool_call() {
    let engine = mock(REASONING_TOOL);
    let app = app_with(engine.clone());
    let (s, v) = post(
        &app,
        "/v1/chat/completions",
        json!({"messages": [{"role": "user", "content": "list /tmp"}], "tools": bash_tools(), "max_tokens": 900}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{v}");
    let ch = &v["choices"][0];
    assert_eq!(ch["finish_reason"], "tool_calls");
    let m = &ch["message"];
    assert_eq!(m["content"], "");
    assert_eq!(
        m["reasoning_content"],
        "The user wants a directory listing; use bash.\n"
    );
    let tc = &m["tool_calls"][0];
    assert_eq!(tc["type"], "function");
    assert_eq!(tc["id"].as_str().unwrap().len(), 32);
    assert_eq!(tc["function"]["name"], "bash");
    let args: Value = serde_json::from_str(tc["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(
        args,
        json!({"command": "ls -la \"/tmp/ü dir\"", "timeout": 5000})
    );
    assert!(engine.record.prompts.lock().unwrap()[0].contains("<tools>\n{\"type\": \"function\""));
    assert_eq!(engine.record.params.lock().unwrap()[0].max_tokens, 900);
}

#[tokio::test]
async fn stream_tool_call_deltas() {
    let engine = Arc::new({
        let mut m = MockEngine::new(Script::Fixed(REASONING_TOOL.into()));
        m.byte_tokens = true;
        m
    });
    let app = app_with(engine);
    let (s, body) = call(
        &app,
        "POST",
        "/v1/chat/completions",
        Some(json!({
            "stream": true, "stream_options": {"include_usage": true},
            "messages": [{"role": "user", "content": "list /tmp"}], "tools": bash_tools(), "tool_choice": "auto"
        })),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let chunks = parse_sse(&body);
    let sum = summarize(&chunks);
    assert_eq!(
        sum.reasoning,
        "The user wants a directory listing; use bash.\n"
    );
    assert_eq!(sum.content, "");
    assert_eq!(sum.finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(sum.tool_calls.len(), 1);
    let (id, name, args) = &sum.tool_calls[0];
    assert_eq!(id.len(), 32);
    assert_eq!(name, "bash");
    assert_eq!(
        args,
        r#"{"command":"ls -la \"/tmp/ü dir\"","timeout":5000}"#
    );
    // First tool delta looks like llama.cpp's: header plus "{".
    let first_tool = chunks
        .iter()
        .find_map(|c| c["choices"][0]["delta"].get("tool_calls").cloned())
        .unwrap();
    assert_eq!(first_tool[0]["function"]["arguments"], "{");
    assert_eq!(first_tool[0]["index"], 0);
    // Argument fragments arrive in several chunks.
    let n_arg_chunks = chunks
        .iter()
        .filter(|c| c["choices"][0]["delta"].get("tool_calls").is_some())
        .count();
    assert!(n_arg_chunks > 5, "{n_arg_chunks}");
}

#[tokio::test]
async fn tool_choice_none_and_no_tools_leave_markup_as_content() {
    let app = app_with(mock(REASONING_TOOL));
    let (_, v) = post(
        &app,
        "/v1/chat/completions",
        json!({"messages": [{"role": "user", "content": "x"}], "tools": bash_tools(), "tool_choice": "none"}),
    )
    .await;
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    assert!(v["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .starts_with("<tool_call>"));
}

#[tokio::test]
async fn max_tokens_gives_length() {
    let app = app_with(mock(REASONING_TEXT));
    for key in ["max_tokens", "max_completion_tokens"] {
        let (_, v) = post(
            &app,
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "x"}], key: 10}),
        )
        .await;
        assert_eq!(v["choices"][0]["finish_reason"], "length");
        assert_eq!(
            v["choices"][0]["message"]["reasoning_content"],
            "The user g"
        );
        assert_eq!(v["usage"]["completion_tokens"], 10);
    }
}

#[tokio::test]
async fn stop_strings() {
    let app = app_with(mock(REASONING_TEXT));
    let (_, v) = post(
        &app,
        "/v1/chat/completions",
        json!({"messages": [{"role": "user", "content": "x"}], "stop": ["Nice"]}),
    )
    .await;
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    assert_eq!(v["choices"][0]["message"]["content"], "Hello there! 👋 ");
    let (_, body) = call(
        &app,
        "POST",
        "/v1/chat/completions",
        Some(
            json!({"stream": true, "messages": [{"role": "user", "content": "x"}], "stop": "Nice"}),
        ),
    )
    .await;
    let sum = summarize(&parse_sse(&body));
    assert_eq!(sum.content, "Hello there! 👋 ");
    assert_eq!(sum.finish_reason.as_deref(), Some("stop"));
}

#[tokio::test]
async fn sampling_params_are_forwarded() {
    let engine = mock("ok");
    let app = app_with(engine.clone());
    post(
        &app,
        "/v1/chat/completions",
        json!({"messages": [{"role": "user", "content": "x"}], "temperature": 0.2, "top_p": 0.5, "top_k": 7, "seed": 42}),
    )
    .await;
    let p = engine.record.params.lock().unwrap()[0].clone();
    assert_eq!(
        (p.temperature, p.top_p, p.top_k, p.seed),
        (0.2, 0.5, 7, Some(42))
    );
    assert_eq!(
        p.max_tokens,
        engine.n_ctx - engine.record.prompts.lock().unwrap()[0].chars().count()
    );
}

#[tokio::test]
async fn reasoning_effort_none_disables_thinking() {
    let engine = mock("Just content.");
    let app = app_with(engine.clone());
    let (_, v) = post(
        &app,
        "/v1/chat/completions",
        json!({"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "none"}),
    )
    .await;
    assert!(engine.record.prompts.lock().unwrap()[0].ends_with("<think>\n\n</think>\n\n"));
    assert_eq!(v["choices"][0]["message"]["content"], "Just content.");
    assert!(v["choices"][0]["message"]
        .get("reasoning_content")
        .is_none());
}

#[tokio::test]
async fn errors() {
    let app = app_with(mock("x"));
    let (s, body) = call(&app, "POST", "/v1/chat/completions", None).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "{body}");
    let (s, v) = post(&app, "/v1/chat/completions", json!({"model": "x"})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(v["error"]["type"], "invalid_request_error");
    let (s, v) = post(
        &app,
        "/v1/chat/completions",
        json!({"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "high"}),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(v["error"]["message"]
        .as_str()
        .unwrap()
        .contains("Unexpected reasoning effort high"));

    let small = Arc::new({
        let mut m = MockEngine::new(Script::Fixed("x".into()));
        m.n_ctx = 16;
        m
    });
    let app = app_with(small);
    let (s, v) = post(
        &app,
        "/v1/chat/completions",
        json!({"messages": [{"role": "user", "content": "a long prompt"}]}),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(v["error"]["type"], "exceed_context_size_error");
}

#[tokio::test]
async fn client_disconnect_cancels_generation() {
    let long: String = "word ".repeat(2000);
    let engine = Arc::new({
        let mut m = MockEngine::new(Script::Fixed(format!("think\n</think>\n\n{long}")));
        m.token_delay = Duration::from_millis(1);
        m
    });
    let app = app_with(engine.clone());
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .body(Body::from(
            json!({"stream": true, "messages": [{"role": "user", "content": "x"}]}).to_string(),
        ))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    let mut body = res.into_body();
    // Read a few frames, then hang up.
    for _ in 0..3 {
        body.frame().await.unwrap().unwrap();
    }
    drop(body);
    for _ in 0..200 {
        if !engine.record.stop_reasons.lock().unwrap().is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        engine.record.stop_reasons.lock().unwrap().as_slice(),
        &[StopReason::Cancelled]
    );
    let produced = engine
        .record
        .generated_tokens
        .load(std::sync::atomic::Ordering::SeqCst);
    assert!(
        produced < long.len() / 2,
        "generation should stop early, produced {produced}"
    );
}

#[tokio::test]
async fn mock_default_script_calls_first_tool_then_answers() {
    let app = app_with(Arc::new(MockEngine::chat_default()));
    let (_, v) = post(
        &app,
        "/v1/chat/completions",
        json!({"messages": [{"role": "user", "content": "list files"}], "tools": bash_tools(), "max_tokens": 900}),
    )
    .await;
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
    let tc = v["choices"][0]["message"]["tool_calls"][0].clone();
    let args: Value = serde_json::from_str(tc["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"command": "echo hello from bonsai mock"}));

    let (_, v) = post(
        &app,
        "/v1/chat/completions",
        json!({
            "messages": [
                {"role": "user", "content": "list files"},
                {"role": "assistant", "content": null, "tool_calls": [{"id": tc["id"], "type": "function", "function": tc["function"]}]},
                {"role": "tool", "tool_call_id": tc["id"], "content": "hello from bonsai mock"}
            ],
            "tools": bash_tools()
        }),
    )
    .await;
    assert_eq!(v["choices"][0]["finish_reason"], "stop", "{v}");
    assert!(v["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .starts_with("Mock answer"));
}

#[tokio::test]
async fn rejects_hostile_sampling_and_input_params() {
    let app = app_with(mock("ok"));
    for bad in [
        json!({"messages": [{"role": "user", "content": "hi"}], "top_k": 0, "min_p": 2.0}),
        json!({"messages": [{"role": "user", "content": "hi"}], "min_p": -0.1}),
        json!({"messages": [{"role": "user", "content": "hi"}], "temperature": -1.0}),
        json!({"messages": [{"role": "user", "content": "hi"}], "temperature": 1e300}),
        json!({"messages": [{"role": "user", "content": "hi"}], "top_p": 0.0}),
        json!({"messages": [{"role": "user", "content": "hi"}], "top_p": 1.5}),
        json!({"messages": [], "add_generation_prompt": false}),
    ] {
        let (s, v) = post(&app, "/v1/chat/completions", bad.clone()).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "expected 400 for {bad}, got {v}");
    }
    let (s, v) = post(&app, "/v1/completions", json!({"prompt": [u64::from(u32::MAX) + 1]})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "got {v}");
    let (s, v) = post(&app, "/detokenize", json!({"tokens": [u64::from(u32::MAX) + 1]})).await;
    assert_eq!(s, StatusCode::BAD_REQUEST, "got {v}");
}
