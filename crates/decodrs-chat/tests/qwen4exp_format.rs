//! Qwen3.8-Flash-Next chat format: selection from the template, the effort
//! levels it honours, and prompts whose expected text follows directly from
//! the template. Reference-server parity is in `qwen4exp_fixtures.rs`.

use decodrs_chat::{detect_format, ChatDefaults, ChatFormatter, DECODRS_CHAT_TEMPLATE};
use serde_json::{json, Value};

const TEMPLATE: &str = include_str!("fixtures/qwen4exp/chat_template.jinja");

fn formatter(d: ChatDefaults) -> ChatFormatter {
    ChatFormatter::new(TEMPLATE, "<|endoftext|>", "<|im_end|>", d).unwrap()
}

fn prompt(req: Value) -> String {
    formatter(ChatDefaults::default()).prepare(&req).unwrap().prompt
}

const XHIGH: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";

#[test]
fn format_is_selected_from_the_template() {
    assert_eq!(detect_format(TEMPLATE).name(), "qwen4");
    // the first model's template keeps its own format
    assert_eq!(detect_format(DECODRS_CHAT_TEMPLATE).name(), "qwen");
}

#[test]
fn effort_levels_follow_the_template() {
    let f = formatter(ChatDefaults::default());
    let p = |v: Value| f.prepare(&v).map(|p| p.prompt);
    let msgs = json!([{"role": "user", "content": "Hi"}]);
    // `high` is an alias of the default `xhigh`
    let high = p(json!({"messages": msgs, "reasoning_effort": "high"})).unwrap();
    assert_eq!(high, p(json!({"messages": msgs})).unwrap());
    assert!(high.contains(XHIGH));
    let low = p(json!({"messages": msgs, "reasoning_effort": "low"})).unwrap();
    assert!(low.contains("Reasoning effort is set to low."));
    // medium has no instruction line
    let medium = p(json!({"messages": msgs, "reasoning_effort": "medium"})).unwrap();
    assert_eq!(medium, "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n");
    // levels the template raises on are rejected, `none` turns thinking off
    assert!(p(json!({"messages": msgs, "reasoning_effort": "max"})).is_err());
    let none = p(json!({"messages": msgs, "reasoning_effort": "none"})).unwrap();
    assert!(none.ends_with("<think>\n\n</think>\n\n") && !none.contains("Reasoning effort"));
}

#[test]
fn developer_and_system_messages_are_merged() {
    let got = prompt(json!({"messages": [
        {"role": "developer", "content": "Dev rules."},
        {"role": "system", "content": "Sys."},
        {"role": "user", "content": "Hi"}]}));
    assert_eq!(
        got,
        format!("<|im_start|>system\n{XHIGH}\n\nDev rules.\nSys.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n")
    );
}

#[test]
fn tool_call_and_result_round_trip() {
    let got = prompt(json!({"messages": [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function",
            "function": {"name": "ls", "arguments": "{\"path\":\"/tmp\",\"all\":true}"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "a b"}]}));
    assert!(got.contains(
        "<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n<function=ls>\n<parameter=path>\n/tmp\n</parameter>\n<parameter=all>\ntrue\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\na b\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n"
    ), "{got}");
}

#[test]
fn text_content_arrays_reach_the_template_as_parts() {
    let got = prompt(json!({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]}));
    assert!(got.contains("<|im_start|>user\nab<|im_end|>"), "{got}");
}

#[test]
fn prefilled_assistant_with_tool_calls_is_refused() {
    let f = formatter(ChatDefaults::default());
    let err = f.prepare(&json!({"messages": [{"role": "user", "content": "x"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function",
            "function": {"name": "ls", "arguments": "{}"}}]}], "continue_final_message": true}))
        .unwrap_err();
    assert!(err.0.contains("tool calls"), "{err}");

    // Parameterless tool call history (`arguments: null`) should parse as `{}` instead of failing.
    let ok = f.prepare(&json!({"messages": [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function",
            "function": {"name": "ping", "arguments": null}}]},
        {"role": "tool", "tool_call_id": "1", "content": "pong"}
    ]}));
    assert!(ok.is_ok(), "{ok:?}");
}

#[test]
fn newline_before_think_close_is_not_reasoning_under_any_split() {
    let f = formatter(ChatDefaults::default());
    let prepared = f.prepare(&json!({"messages": [{"role": "user", "content": "x"}]})).unwrap();
    let text = "first\nsecond\n</think>\n\nThe answer.";
    for cut in (0..=text.len()).filter(|i| text.is_char_boundary(*i)) {
        let mut p = prepared.new_parser();
        let (mut reasoning, mut content) = (String::new(), String::new());
        for part in [&text[..cut], &text[cut..]] {
            for d in p.push(part) {
                match d {
                    decodrs_chat::Delta::Reasoning(t) => reasoning.push_str(&t),
                    decodrs_chat::Delta::Content(t) => content.push_str(&t),
                    _ => {}
                }
            }
        }
        for d in p.finish() {
            match d {
                decodrs_chat::Delta::Reasoning(t) => reasoning.push_str(&t),
                decodrs_chat::Delta::Content(t) => content.push_str(&t),
                _ => {}
            }
        }
        assert_eq!((reasoning.as_str(), content.as_str()), ("first\nsecond", "The answer."), "cut {cut}");
        assert_eq!(p.into_message().reasoning_content, "first\nsecond");
    }
}
