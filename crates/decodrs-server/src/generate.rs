//! Shared request option parsing, generation worker, and JSON/timing formatters.

use std::sync::Arc;

use decodrs_api::{Engine, GenParams, GenStats, StopReason};
use decodrs_chat::{Delta, MessageParser, ParsedMessage, StopMatcher, Utf8Decoder};
use decodrs_engine::grammar::{json_object_grammar, json_schema_to_gbnf, CompiledGrammar};
use serde_json::{json, Map, Value};
use tokio::sync::mpsc;

use crate::metrics;

/// Sampling / stopping options pulled from an OpenAI request.
#[derive(Clone, Debug)]
pub struct RequestOptions {
    pub stream: bool,
    pub include_usage: bool,
    pub max_tokens: Option<usize>,
    pub stop: Vec<String>,
    pub params: GenParams,
}

fn parse_finite_f32(body: &Value, key: &str) -> Result<Option<f32>, String> {
    let Some(v) = body.get(key) else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    let Some(x) = v.as_f64() else {
        return Err(format!("'{key}' must be a finite number"));
    };
    let f = x as f32;
    if !f.is_finite() {
        return Err(format!("'{key}' must be a finite number"));
    }
    Ok(Some(f))
}

/// Parse the request's sampling / stopping options; missing fields take `defaults`.
pub fn request_options(body: &Value, defaults: &GenParams) -> Result<RequestOptions, String> {
    let stream = body
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let include_usage = body
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let mut max_tokens = None;
    for key in ["max_completion_tokens", "max_tokens", "n_predict"] {
        if let Some(v) = body.get(key) {
            if let Some(n) = v.as_i64() {
                max_tokens = if n < 0 { None } else { Some(n as usize) };
                break;
            } else if !v.is_null() {
                return Err(format!("'{key}' must be an integer"));
            }
        }
    }
    let stop = match body.get("stop") {
        None | Some(Value::Null) => vec![],
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(|s| s.as_str().map(String::from))
            .collect(),
        Some(_) => return Err("'stop' must be a string or an array of strings".into()),
    };
    let mut params = defaults.clone();
    if let Some(t) = parse_finite_f32(body, "temperature")? {
        if t < 0.0 {
            return Err("'temperature' must be >= 0".into());
        }
        params.temperature = t;
    }
    if let Some(p) = parse_finite_f32(body, "top_p")? {
        if !(0.0..=1.0).contains(&p) || p == 0.0 {
            return Err("'top_p' must be in (0, 1]".into());
        }
        params.top_p = p;
    }
    if let Some(k) = body.get("top_k").and_then(|v| v.as_i64()) {
        params.top_k = k.max(0) as usize;
    }
    if let Some(m) = parse_finite_f32(body, "min_p")? {
        if !(0.0..=1.0).contains(&m) {
            return Err("'min_p' must be in [0, 1]".into());
        }
        params.min_p = m;
    }
    if let Some(s) = body.get("seed").and_then(|v| v.as_i64()) {
        // llama.cpp: -1 (or 0xFFFFFFFF) = random.
        params.seed = if s < 0 || s == 0xFFFF_FFFF {
            None
        } else {
            Some(s as u64)
        };
    }
    if let Some(c) = body.get("cache_prompt").and_then(|v| v.as_bool()) {
        params.cache_prompt = c;
    }
    if let Some(grammar) = parse_grammar_options(body)? {
        params.grammar = Some(grammar);
    }
    Ok(RequestOptions {
        stream,
        include_usage,
        max_tokens,
        stop,
        params,
    })
}

fn parse_grammar_options(body: &Value) -> Result<Option<String>, String> {
    let mut gbnf: Option<String> = None;

    if let Some(rf) = body.get("response_format") {
        if !rf.is_null() {
            let Some(obj) = rf.as_object() else {
                return Err("'response_format' must be an object".into());
            };
            let Some(kind) = obj.get("type").and_then(|v| v.as_str()) else {
                return Err("'response_format.type' must be a string".into());
            };
            match kind {
                "text" => {}
                "json_object" => {
                    gbnf = Some(json_object_grammar());
                }
                "json_schema" => {
                    let schema = if let Some(js) = obj.get("json_schema") {
                        let Some(js_obj) = js.as_object() else {
                            return Err("'response_format.json_schema' must be an object".into());
                        };
                        js_obj
                            .get("schema")
                            .ok_or_else(|| "'response_format.json_schema.schema' is required".to_string())?
                    } else if let Some(s) = obj.get("schema") {
                        s
                    } else {
                        return Err("'response_format.json_schema.schema' is required".into());
                    };
                    gbnf = Some(json_schema_to_gbnf(schema)?);
                }
                other => {
                    return Err(format!("unsupported 'response_format.type': '{other}'"));
                }
            }
        }
    }

    if let Some(js) = body.get("json_schema") {
        if !js.is_null() {
            if gbnf.is_some() {
                return Err("cannot specify both 'response_format' and 'json_schema'".into());
            }
            gbnf = Some(json_schema_to_gbnf(js)?);
        }
    }

    if let Some(g) = body.get("grammar") {
        if !g.is_null() {
            let Some(s) = g.as_str() else {
                return Err("'grammar' must be a string".into());
            };
            if !s.is_empty() {
                if gbnf.is_some() {
                    return Err("cannot combine 'grammar' with 'response_format' or 'json_schema'".into());
                }
                gbnf = Some(s.to_string());
            }
        }
    }

    if let Some(ref src) = gbnf {
        CompiledGrammar::parse(src)?;
    }
    Ok(gbnf)
}

/// Events from the generation worker.
pub(crate) enum GenEvent {
    Deltas(Vec<Delta>),
    Done {
        stats: GenStats,
        finish_reason: &'static str,
        message: ParsedMessage,
    },
    Error(String),
}

static NEXT_TASK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// llama-server's `print_timings` lines (the runbook's harness parses them).
pub fn timing_lines(task: u64, s: &GenStats) -> String {
    let per = |ms: f64, n: usize| if n > 0 { ms / n as f64 } else { 0.0 };
    let rate = |ms: f64, n: usize| {
        if ms > 0.0 {
            1e3 * n as f64 / ms
        } else {
            0.0
        }
    };
    let head = format!("slot print_timing: id  0 | task {task} | ");
    let mut out = format!(
        "{head}prompt eval time = {:10.2} ms / {:5} tokens ({:8.2} ms per token, {:8.2} tokens per second)\n\
         {head}       eval time = {:10.2} ms / {:5} tokens ({:8.2} ms per token, {:8.2} tokens per second)\n\
         {head}      total time = {:10.2} ms / {:5} tokens",
        s.prompt_ms,
        s.prompt_eval_tokens,
        per(s.prompt_ms, s.prompt_eval_tokens),
        rate(s.prompt_ms, s.prompt_eval_tokens),
        s.completion_ms,
        s.completion_tokens,
        per(s.completion_ms, s.completion_tokens),
        rate(s.completion_ms, s.completion_tokens),
        s.prompt_ms + s.completion_ms,
        s.prompt_eval_tokens + s.completion_tokens,
    );
    if s.draft_tokens > 0 {
        let ratio = s.draft_accepted as f64 / s.draft_tokens as f64;
        out.push_str(&format!(
            "\n{head}draft acceptance = {:0.5} ({:5} accepted / {:5} generated), mean len = {:5.2}",
            ratio,
            s.draft_accepted,
            s.draft_tokens,
            1.0 + ratio
        ));
    }
    out
}

/// What the worker needs besides the engine call: the deadline and the metrics.
pub(crate) struct GenControl {
    pub(crate) deadline: Option<std::time::Instant>,
    pub(crate) guard: metrics::InFlight,
    pub(crate) metrics: Arc<metrics::Metrics>,
}

/// Blocking generation: tokens -> UTF-8 -> stop strings -> parser -> events.
pub(crate) fn run_generation<E: Engine + ?Sized>(
    engine: &E,
    prompt_tokens: &[u32],
    params: &GenParams,
    stop: Vec<String>,
    mut parser: Box<dyn MessageParser>,
    tx: &mpsc::UnboundedSender<GenEvent>,
    log_timings: bool,
    mut ctl: GenControl,
) {
    let task = NEXT_TASK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut dec = Utf8Decoder::new();
    let mut stopper = StopMatcher::new(stop);
    let mut hit_stop = false;
    let mut client_gone = false;
    let mut timed_out = false;
    let res = engine.generate(prompt_tokens, params, &mut |tok| {
        ctl.guard.first_token();
        if ctl.deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            timed_out = true;
            return false;
        }
        let text = dec.push(&engine.token_bytes(tok));
        if text.is_empty() {
            return !tx.is_closed();
        }
        let (safe, stopped) = stopper.push(&text);
        let deltas = parser.push(&safe);
        if !deltas.is_empty() && tx.send(GenEvent::Deltas(deltas)).is_err() {
            client_gone = true;
            return false;
        }
        if tx.is_closed() {
            client_gone = true;
            return false;
        }
        if stopped {
            hit_stop = true;
            return false;
        }
        true
    });
    if let Ok((stats, reason)) = &res {
        ctl.metrics.add_stats(stats);
        if log_timings {
            log_info!("{}", timing_lines(task, stats));
        }
        log_debug!(
            "srv  task {task}: {} prompt tokens ({} evaluated), {} generated, {reason:?}{}",
            stats.prompt_tokens,
            stats.prompt_eval_tokens,
            stats.completion_tokens,
            if timed_out { ", request timeout" } else { "" }
        );
    }
    if timed_out {
        ctl.metrics.add_timeout();
        log_info!("srv  task {task}: request timeout, generation stopped");
    }
    if client_gone {
        return;
    }
    let (stats, reason) = match res {
        Ok(r) => r,
        Err(e) => {
            log_always!("srv  task {task}: generation failed: {e}");
            let _ = tx.send(GenEvent::Error(e));
            return;
        }
    };
    let mut deltas = Vec::new();
    if !hit_stop {
        let tail = dec.finish();
        let (safe, stopped) = stopper.push(&tail);
        deltas.extend(parser.push(&safe));
        if stopped {
            hit_stop = true;
        } else {
            deltas.extend(parser.push(&stopper.finish()));
        }
    }
    deltas.extend(parser.finish());
    if !deltas.is_empty() {
        let _ = tx.send(GenEvent::Deltas(deltas));
    }
    let message = parser.into_message();
    let finish_reason = match reason {
        _ if timed_out => "length",
        StopReason::Length if !hit_stop => "length",
        _ => {
            if message.tool_calls.is_empty() {
                "stop"
            } else {
                "tool_calls"
            }
        }
    };
    let _ = tx.send(GenEvent::Done {
        stats,
        finish_reason,
        message,
    });
}

pub(crate) fn usage_json(stats: &GenStats) -> Value {
    let cached = stats.prompt_tokens.saturating_sub(stats.prompt_eval_tokens);
    json!({
        "completion_tokens": stats.completion_tokens,
        "prompt_tokens": stats.prompt_tokens,
        "total_tokens": stats.completion_tokens + stats.prompt_tokens,
        "prompt_tokens_details": {"cached_tokens": cached},
    })
}

pub(crate) fn timings_json(stats: &GenStats) -> Value {
    let per = |ms: f64, n: usize| if n > 0 { ms / n as f64 } else { 0.0 };
    let rate = |ms: f64, n: usize| {
        if ms > 0.0 {
            1000.0 * n as f64 / ms
        } else {
            0.0
        }
    };
    let mut t = json!({
        "cache_n": stats.prompt_tokens.saturating_sub(stats.prompt_eval_tokens),
        "prompt_n": stats.prompt_eval_tokens,
        "prompt_ms": stats.prompt_ms,
        "prompt_per_token_ms": per(stats.prompt_ms, stats.prompt_eval_tokens),
        "prompt_per_second": rate(stats.prompt_ms, s_eval(stats)),
        "predicted_n": stats.completion_tokens,
        "predicted_ms": stats.completion_ms,
        "predicted_per_token_ms": per(stats.completion_ms, stats.completion_tokens),
        "predicted_per_second": rate(stats.completion_ms, stats.completion_tokens),
    });
    if stats.draft_tokens > 0 {
        t["draft_n"] = json!(stats.draft_tokens);
        t["draft_n_accepted"] = json!(stats.draft_accepted);
    }
    t
}

fn s_eval(s: &GenStats) -> usize {
    s.prompt_eval_tokens
}

pub(crate) fn message_json(m: &ParsedMessage) -> Value {
    let mut o = Map::new();
    o.insert("role".into(), json!("assistant"));
    o.insert("content".into(), json!(m.content));
    if !m.reasoning_content.is_empty() {
        o.insert("reasoning_content".into(), json!(m.reasoning_content));
    }
    if !m.tool_calls.is_empty() {
        let tcs: Vec<Value> = m
            .tool_calls
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {"name": t.name, "arguments": t.arguments},
                    "id": t.id,
                })
            })
            .collect();
        o.insert("tool_calls".into(), Value::Array(tcs));
    }
    Value::Object(o)
}

pub(crate) fn deltas_to_json(deltas: &[Delta]) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    let mut i = 0;
    while i < deltas.len() {
        match &deltas[i] {
            Delta::Reasoning(s) => out.push(json!({"reasoning_content": s})),
            Delta::Content(s) => out.push(json!({"content": s})),
            Delta::ToolCallBegin { index, id, name } => {
                let mut args = String::new();
                if let Some(Delta::ToolCallArgs { index: j, text }) = deltas.get(i + 1) {
                    if j == index {
                        args = text.clone();
                        i += 1;
                    }
                }
                out.push(json!({"tool_calls": [{
                    "index": index, "id": id, "type": "function",
                    "function": {"name": name, "arguments": args},
                }]}));
            }
            Delta::ToolCallArgs { index, text } => {
                out.push(json!({"tool_calls": [{"index": index, "function": {"arguments": text}}]}))
            }
        }
        i += 1;
    }
    out
}
