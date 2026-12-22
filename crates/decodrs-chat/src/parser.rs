//! Incremental parser for the model's output format.
//!
//! The generation prompt ends with `<|im_start|>assistant\n<think>\n` when
//! thinking is enabled, so the model starts *inside* the reasoning block:
//!
//! ```text
//! <reasoning text>\n</think>\n\n<content text>
//! <tool_call>
//! <function=NAME>
//! <parameter=ARG>
//! value (raw text for string-typed params, JSON otherwise)
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//!
//! This mirrors llama.cpp's PEG parser for the Qwen3-Coder / Qwen3.5 family
//! (`common_chat_params_init_qwen3_coder` + `common_chat_peg_mapper`):
//!
//! * reasoning: leading whitespace skipped, ends at `</think>` or `<tool_call>`
//!   (trailing whitespace kept); an unterminated block stays reasoning.
//! * content: leading whitespace skipped; ends at `<tool_call>` or at
//!   `<function=NAME>` for a declared tool (the model sometimes omits `<tool_call>`).
//! * tool call arguments are emitted as a JSON object built incrementally:
//!   `{` at the function name, `"arg":` at each parameter, string values
//!   streamed JSON-escaped between quotes, non-string values verbatim, `}` at
//!   `</function>`.
//!
//! Deltas are produced as soon as text can no longer be part of a markup tag,
//! so partial tags split across tokens never leak into `content`/`reasoning`.
//! Malformed markup that never produced a tool-call header falls back to
//! plain content.

use serde_json::Value;

/// Per-tool information the parser needs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolSpec {
    pub name: String,
    /// Parameters whose schema resolves to a string (value is raw text).
    pub string_params: Vec<String>,
    /// Declared parameters with a non-string schema (value is JSON).
    pub other_params: Vec<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParserConfig {
    /// The prompt ended inside an open `<think>` block.
    pub start_in_reasoning: bool,
    /// Split reasoning out (llama.cpp reasoning_format != none).
    pub extract_reasoning: bool,
    /// Tools were declared and tool_choice != none.
    pub parse_tool_calls: bool,
    pub tools: Vec<ToolSpec>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// JSON object text.
    pub arguments: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParsedMessage {
    pub reasoning_content: String,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
}

/// One incremental update.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Delta {
    Reasoning(String),
    Content(String),
    /// A new tool call; always followed by `ToolCallArgs` with `{`.
    ToolCallBegin {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallArgs {
        index: usize,
        text: String,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Reasoning,
    Content,
    /// After `<tool_call>`, expecting `<function=` (or `{` for JSON calls).
    ToolOpen,
    /// After `<function=`, reading the name up to `>`.
    FuncName,
    /// Inside `<function=...>`, expecting `<parameter=` or `</function>`.
    Args,
    /// After `<parameter=`, reading the name up to `>`.
    ParamName,
    /// Reading a parameter value up to `</parameter>`.
    ParamValue,
    /// After `</function>`, expecting `</tool_call>`.
    AfterFunction,
    /// Between / after tool calls.
    AfterCall,
    /// `<tool_call>{"name":..., "arguments":...}</tool_call>` (JSON style, lenient).
    JsonCall,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParamKind {
    String,
    Json,
    Unknown,
}

const THINK_CLOSE: &str = "</think>";
const THINK_CLOSE_NL: &str = "\n</think>";
const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";
const FUNC_OPEN: &str = "<function=";
const FUNC_CLOSE: &str = "</function>";
const PARAM_OPEN: &str = "<parameter=";
const PARAM_CLOSE: &str = "</parameter>";
const PARAM_CLOSE_NL: &str = "\n</parameter>";

/// Streaming output parser. Feed text with [`push`](Self::push), call
/// [`finish`](Self::finish) at the end; [`message`](Self::message) holds the
/// accumulated result (equal to the concatenation of all deltas).
#[derive(Debug)]
pub struct OutputParser {
    cfg: ParserConfig,
    content_triggers: Vec<String>,
    state: State,
    buf: String,
    /// Leading whitespace of the current reasoning/content section was skipped.
    section_started: bool,
    /// Raw markup consumed for a tool call that has not produced a header yet.
    raw: String,
    // current tool call
    arg_count: usize,
    param_kind: ParamKind,
    param_value: String,
    param_quote_open: bool,
    msg: ParsedMessage,
    id_gen: IdGen,
    /// The model opens its own `<think>` block (Qwen3: the generation prompt
    /// does not): a leading `<think>` switches to reasoning.
    open_think: bool,
    /// JSON-style tool calls keep `arguments` as written (Qwen3, Hermes style).
    raw_args: bool,
    /// Newer llama.cpp: the newline the template puts before `</think>` is not
    /// part of the reasoning (`\n</think>` closes the block).
    trim_think_newline: bool,
}

impl OutputParser {
    pub fn new(cfg: ParserConfig) -> Self {
        let mut content_triggers = vec![TOOL_CALL_OPEN.to_string()];
        for t in &cfg.tools {
            content_triggers.push(format!("{FUNC_OPEN}{}>", t.name));
        }
        let state = if cfg.start_in_reasoning && cfg.extract_reasoning {
            State::Reasoning
        } else {
            State::Content
        };
        Self {
            cfg,
            content_triggers,
            state,
            buf: String::new(),
            section_started: false,
            raw: String::new(),
            arg_count: 0,
            param_kind: ParamKind::Unknown,
            param_value: String::new(),
            param_quote_open: false,
            msg: ParsedMessage::default(),
            id_gen: IdGen::new(),
            open_think: false,
            raw_args: false,
            trim_think_newline: false,
        }
    }

    /// Qwen3's output (Hermes-style JSON tool calls, the model opens its own
    /// `<think>`): see [`crate::Qwen3Format`].
    pub fn qwen3(mut self) -> Self {
        self.open_think = true;
        self.raw_args = true;
        self
    }

    /// Leave the newline before `</think>` out of the reasoning (the newer
    /// llama.cpp `qwen3-coder` parser; Qwen3.8-Flash-Next).
    pub fn with_think_newline_trimmed(mut self) -> Self {
        self.trim_think_newline = true;
        self
    }

    /// Use deterministic tool-call ids (`<prefix><n>`), for tests.
    pub fn with_id_prefix(mut self, prefix: &str) -> Self {
        self.id_gen = IdGen::Fixed(prefix.to_string(), 0);
        self
    }

    pub fn message(&self) -> &ParsedMessage {
        &self.msg
    }

    pub fn into_message(self) -> ParsedMessage {
        self.msg
    }

    /// Feed generated text; returns the deltas it unlocks.
    pub fn push(&mut self, text: &str) -> Vec<Delta> {
        self.buf.push_str(text);
        let mut out = Vec::new();
        self.run(false, &mut out);
        out
    }

    /// End of generation: flush everything that is still held back.
    pub fn finish(&mut self) -> Vec<Delta> {
        let mut out = Vec::new();
        self.run(true, &mut out);
        out
    }

    /// Parse a complete output in one go.
    pub fn parse_all(cfg: ParserConfig, text: &str) -> ParsedMessage {
        let mut p = OutputParser::new(cfg);
        p.push(text);
        p.finish();
        p.msg
    }

    // ---- emission helpers -------------------------------------------------

    fn emit(&mut self, out: &mut Vec<Delta>, d: Delta) {
        match &d {
            Delta::Reasoning(s) => {
                if s.is_empty() {
                    return;
                }
                self.msg.reasoning_content.push_str(s);
            }
            Delta::Content(s) => {
                if s.is_empty() {
                    return;
                }
                self.msg.content.push_str(s);
            }
            Delta::ToolCallBegin { id, name, .. } => self.msg.tool_calls.push(ToolCall {
                id: id.clone(),
                name: name.clone(),
                arguments: String::new(),
            }),
            Delta::ToolCallArgs { text, .. } => {
                if text.is_empty() {
                    return;
                }
                if let Some(tc) = self.msg.tool_calls.last_mut() {
                    tc.arguments.push_str(text);
                }
            }
        }
        // Merge with the previous delta of the same kind.
        match (out.last_mut(), d) {
            (Some(Delta::Reasoning(a)), Delta::Reasoning(b)) => a.push_str(&b),
            (Some(Delta::Content(a)), Delta::Content(b)) => a.push_str(&b),
            (
                Some(Delta::ToolCallArgs { index: i, text: a }),
                Delta::ToolCallArgs { index: j, text: b },
            ) if *i == j => a.push_str(&b),
            (_, d) => out.push(d),
        }
    }

    fn emit_args(&mut self, out: &mut Vec<Delta>, text: &str) {
        let index = self.msg.tool_calls.len().saturating_sub(1);
        self.emit(
            out,
            Delta::ToolCallArgs {
                index,
                text: text.to_string(),
            },
        );
    }

    fn begin_call(&mut self, out: &mut Vec<Delta>, name: &str) {
        let index = self.msg.tool_calls.len();
        let id = self.id_gen.next();
        self.emit(
            out,
            Delta::ToolCallBegin {
                index,
                id,
                name: name.to_string(),
            },
        );
        self.emit_args(out, "{");
        self.arg_count = 0;
        self.raw.clear();
    }

    fn end_call(&mut self, out: &mut Vec<Delta>) {
        self.emit_args(out, "}");
    }

    /// Give up on tool-call markup that never produced a header: it becomes content.
    fn fallback_to_content(&mut self, out: &mut Vec<Delta>) {
        let raw = std::mem::take(&mut self.raw);
        self.emit(out, Delta::Content(raw));
        self.state = State::Content;
        self.section_started = true;
    }

    fn consume(&mut self, n: usize) -> String {
        let s: String = self.buf[..n].to_string();
        self.buf.drain(..n);
        s
    }

    /// Drop leading whitespace from `buf`; true if anything non-ws remains.
    fn skip_ws(&mut self, keep_raw: bool) -> bool {
        let n = self.buf.len() - self.buf.trim_start().len();
        if n > 0 {
            let s = self.consume(n);
            if keep_raw {
                self.raw.push_str(&s);
            }
        }
        !self.buf.is_empty()
    }

    // ---- state machine ----------------------------------------------------

    fn run(&mut self, finishing: bool, out: &mut Vec<Delta>) {
        loop {
            let progressed = match self.state {
                State::Reasoning => self.st_reasoning(finishing, out),
                State::Content => self.st_content(finishing, out),
                State::ToolOpen => self.st_tool_open(finishing, out),
                State::FuncName => self.st_func_name(finishing, out),
                State::Args => self.st_args(finishing, out),
                State::ParamName => self.st_param_name(finishing, out),
                State::ParamValue => self.st_param_value(finishing, out),
                State::AfterFunction => self.st_after_function(finishing),
                State::AfterCall => self.st_after_call(finishing),
                State::JsonCall => self.st_json_call(finishing, out),
            };
            if !progressed {
                break;
            }
        }
    }

    fn st_reasoning(&mut self, finishing: bool, out: &mut Vec<Delta>) -> bool {
        if !self.section_started {
            if !self.skip_ws(false) {
                return false;
            }
            self.section_started = true;
        }
        let close = if self.trim_think_newline { THINK_CLOSE_NL } else { THINK_CLOSE };
        // `</think>` alone still closes when no newline precedes it.
        let triggers = [close, THINK_CLOSE, TOOL_CALL_OPEN];
        if let Some((pos, which)) = find_first(&self.buf, &triggers) {
            let text = self.consume(pos);
            self.emit(out, Delta::Reasoning(text));
            if which < 2 {
                self.consume(triggers[which].len());
            }
            self.state = State::Content;
            self.section_started = false;
            return true;
        }
        let keep = if finishing {
            0
        } else {
            partial_suffix_len(&self.buf, &triggers)
        };
        let n = self.buf.len() - keep;
        if n > 0 {
            let text = self.consume(n);
            self.emit(out, Delta::Reasoning(text));
        }
        false
    }

    fn st_content(&mut self, finishing: bool, out: &mut Vec<Delta>) -> bool {
        if !self.section_started {
            if !self.skip_ws(false) {
                return false;
            }
            if self.open_think && self.cfg.extract_reasoning && self.msg.content.is_empty() && self.msg.reasoning_content.is_empty() {
                const OPEN: &str = "<think>";
                if self.buf.starts_with(OPEN) {
                    self.consume(OPEN.len());
                    self.open_think = false;
                    self.state = State::Reasoning;
                    return true;
                }
                if OPEN.starts_with(self.buf.as_str()) && !finishing {
                    return false;
                }
            }
            self.section_started = true;
        }
        if !self.cfg.parse_tool_calls {
            let text = std::mem::take(&mut self.buf);
            self.emit(out, Delta::Content(text));
            return false;
        }
        let triggers = std::mem::take(&mut self.content_triggers);
        let trig_refs: Vec<&str> = triggers.iter().map(|s| s.as_str()).collect();
        let found = find_first(&self.buf, &trig_refs);
        let keep = if finishing {
            0
        } else {
            partial_suffix_len(&self.buf, &trig_refs)
        };
        let trig_len = found.map(|(_, w)| triggers[w].len());
        drop(trig_refs);
        self.content_triggers = triggers;
        if let Some((pos, which)) = found {
            let text = self.consume(pos);
            self.emit(out, Delta::Content(text));
            let trig = self.consume(trig_len.unwrap_or(0));
            if which == 0 {
                self.raw = trig;
                self.state = State::ToolOpen;
            } else {
                let name = trig[FUNC_OPEN.len()..trig.len() - 1].to_string();
                self.begin_call(out, &name);
                self.state = State::Args;
            }
            return true;
        }
        let n = self.buf.len() - keep;
        if n > 0 {
            let text = self.consume(n);
            self.emit(out, Delta::Content(text));
        }
        false
    }

    fn st_tool_open(&mut self, finishing: bool, out: &mut Vec<Delta>) -> bool {
        if !self.skip_ws(true) {
            if finishing {
                self.fallback_to_content(out);
            }
            return false;
        }
        if self.buf.starts_with(FUNC_OPEN) {
            let s = self.consume(FUNC_OPEN.len());
            self.raw.push_str(&s);
            self.state = State::FuncName;
            return true;
        }
        if self.buf.starts_with('{') {
            self.state = State::JsonCall;
            return true;
        }
        if FUNC_OPEN.starts_with(self.buf.as_str()) && !finishing {
            return false; // partial "<function="
        }
        self.fallback_to_content(out);
        true
    }

    fn st_func_name(&mut self, finishing: bool, out: &mut Vec<Delta>) -> bool {
        match self.buf.find('>') {
            Some(pos) => {
                let name = self.buf[..pos].trim().to_string();
                if name.is_empty() || name.contains(|c: char| c.is_whitespace() || c == '<') {
                    self.fallback_to_content(out);
                    return true;
                }
                self.consume(pos + 1);
                self.begin_call(out, &name);
                self.state = State::Args;
                true
            }
            None => {
                if finishing || self.buf.contains(['\n', '<']) || self.buf.len() > 256 {
                    self.fallback_to_content(out);
                    return true;
                }
                false
            }
        }
    }

    fn st_args(&mut self, finishing: bool, out: &mut Vec<Delta>) -> bool {
        if !self.skip_ws(false) {
            if finishing {
                self.end_call(out);
                self.state = State::AfterCall;
            }
            return false;
        }
        if self.buf.starts_with(PARAM_OPEN) {
            self.consume(PARAM_OPEN.len());
            self.state = State::ParamName;
            return true;
        }
        if self.buf.starts_with(FUNC_CLOSE) {
            self.consume(FUNC_CLOSE.len());
            self.end_call(out);
            self.state = State::AfterFunction;
            return true;
        }
        if self.buf.starts_with(TOOL_CALL_CLOSE) {
            // Missing </function>: be lenient.
            self.consume(TOOL_CALL_CLOSE.len());
            self.end_call(out);
            self.state = State::AfterCall;
            return true;
        }
        let partial = [PARAM_OPEN, FUNC_CLOSE, TOOL_CALL_CLOSE]
            .iter()
            .any(|t| t.starts_with(self.buf.as_str()));
        if partial && !finishing {
            return false;
        }
        if finishing && partial {
            self.buf.clear();
            return true;
        }
        // Unexpected text inside a function block: skip to the next tag.
        let first = self.buf.chars().next().map_or(0, char::len_utf8);
        let skip = self.buf[first..]
            .find('<')
            .map(|p| p + first)
            .unwrap_or(self.buf.len());
        self.consume(skip);
        true
    }

    fn st_param_name(&mut self, finishing: bool, out: &mut Vec<Delta>) -> bool {
        let Some(pos) = self.buf.find('>') else {
            if finishing {
                self.buf.clear();
                self.end_call(out);
                self.state = State::AfterCall;
                return true;
            }
            return false;
        };
        // Need to see the char after '>' to drop the conventional newline.
        if self.buf.len() == pos + 1 && !finishing {
            return false;
        }
        let name = self.buf[..pos].trim().to_string();
        self.consume(pos + 1);
        if self.buf.starts_with('\n') {
            self.consume(1);
        }
        let spec = self
            .msg
            .tool_calls
            .last()
            .and_then(|tc| self.cfg.tools.iter().find(|t| t.name == tc.name));
        self.param_kind = match spec {
            Some(s) if s.string_params.contains(&name) => ParamKind::String,
            Some(s) if s.other_params.contains(&name) => ParamKind::Json,
            _ => ParamKind::Unknown,
        };
        let mut key = String::new();
        if self.arg_count > 0 {
            key.push(',');
        }
        key.push_str(&serde_json::to_string(&name).unwrap_or_default());
        key.push(':');
        self.arg_count += 1;
        self.emit_args(out, &key);
        self.param_value.clear();
        self.param_quote_open = false;
        self.state = State::ParamValue;
        true
    }

    fn st_param_value(&mut self, finishing: bool, out: &mut Vec<Delta>) -> bool {
        if let Some(pos) = self.buf.find(PARAM_CLOSE) {
            let mut chunk = self.consume(pos);
            self.consume(PARAM_CLOSE.len());
            if chunk.ends_with('\n') {
                chunk.pop();
            }
            self.value_chunk(out, &chunk);
            self.close_param(out);
            self.state = State::Args;
            return true;
        }
        if finishing {
            let chunk = std::mem::take(&mut self.buf);
            self.value_chunk(out, &chunk);
            self.close_param(out);
            self.end_call(out);
            self.state = State::AfterCall;
            return true;
        }
        let keep = partial_suffix_len(&self.buf, &[PARAM_CLOSE, PARAM_CLOSE_NL]);
        let n = self.buf.len() - keep;
        if n > 0 {
            let chunk = self.consume(n);
            self.value_chunk(out, &chunk);
        }
        false
    }

    fn value_chunk(&mut self, out: &mut Vec<Delta>, chunk: &str) {
        if chunk.is_empty() {
            return;
        }
        match self.param_kind {
            ParamKind::String => {
                let mut s = String::new();
                if !self.param_quote_open {
                    s.push('"');
                    self.param_quote_open = true;
                }
                s.push_str(&escape_json_inner(chunk));
                self.emit_args(out, &s);
            }
            ParamKind::Json | ParamKind::Unknown => self.param_value.push_str(chunk),
        }
    }

    fn close_param(&mut self, out: &mut Vec<Delta>) {
        let text = match self.param_kind {
            ParamKind::String => {
                if self.param_quote_open {
                    "\"".to_string()
                } else {
                    "\"\"".to_string()
                }
            }
            ParamKind::Json => json_value_text(&self.param_value, false),
            ParamKind::Unknown => json_value_text(&self.param_value, true),
        };
        self.param_quote_open = false;
        self.param_value.clear();
        self.emit_args(out, &text);
    }

    fn st_after_function(&mut self, finishing: bool) -> bool {
        if !self.skip_ws(false) {
            return false;
        }
        if self.buf.starts_with(TOOL_CALL_CLOSE) {
            self.consume(TOOL_CALL_CLOSE.len());
            self.state = State::AfterCall;
            return true;
        }
        if TOOL_CALL_CLOSE.starts_with(self.buf.as_str()) && !finishing {
            return false;
        }
        self.state = State::AfterCall;
        true
    }

    fn st_after_call(&mut self, finishing: bool) -> bool {
        if !self.skip_ws(false) {
            return false;
        }
        if self.buf.starts_with(TOOL_CALL_OPEN) {
            self.raw = self.consume(TOOL_CALL_OPEN.len());
            self.state = State::ToolOpen;
            return true;
        }
        if self.buf.starts_with(FUNC_OPEN) {
            self.raw = self.consume(FUNC_OPEN.len());
            self.state = State::FuncName;
            return true;
        }
        let partial = [TOOL_CALL_OPEN, FUNC_OPEN]
            .iter()
            .any(|t| t.starts_with(self.buf.as_str()));
        if partial && !finishing {
            return false;
        }
        // Trailing text after the tool calls: keep it as content (lenient).
        self.state = State::Content;
        self.section_started = true;
        true
    }

    fn st_json_call(&mut self, finishing: bool, out: &mut Vec<Delta>) -> bool {
        let (body, complete) = match self.buf.find(TOOL_CALL_CLOSE) {
            Some(pos) => (self.buf[..pos].to_string(), Some(pos)),
            None if finishing => (self.buf.clone(), None),
            None => return false,
        };
        let parsed: Option<(String, String)> = serde_json::from_str::<Value>(body.trim())
            .ok()
            .and_then(|v| {
                let name = v.get("name")?.as_str()?.to_string();
                let key = if v.get("arguments").is_some() { "arguments" } else { "parameters" };
                let args = match v.get(key) {
                    Some(Value::String(s)) => s.clone(),
                    Some(a) if self.raw_args => crate::json_span::raw_member(body.trim(), key).map_or_else(|| a.to_string(), str::to_string),
                    Some(a) => a.to_string(),
                    None => "{}".to_string(),
                };
                Some((name, args))
            });
        match parsed {
            Some((name, args)) => {
                match complete {
                    Some(pos) => {
                        self.consume(pos + TOOL_CALL_CLOSE.len());
                    }
                    None => self.buf.clear(),
                }
                let index = self.msg.tool_calls.len();
                let id = self.id_gen.next();
                self.emit(out, Delta::ToolCallBegin { index, id, name });
                self.emit_args(out, &args);
                self.raw.clear();
                self.state = State::AfterCall;
            }
            None => {
                let n = match complete {
                    Some(pos) => pos + TOOL_CALL_CLOSE.len(),
                    None => self.buf.len(),
                };
                let s = self.consume(n);
                self.raw.push_str(&s);
                self.fallback_to_content(out);
            }
        }
        true
    }
}

/// Text for a non-string parameter value: verbatim JSON when valid, else
/// a few Python-isms are normalised, else (lenient) a JSON string.
fn json_value_text(raw: &str, unknown: bool) -> String {
    let t = raw.trim();
    if !t.is_empty() && serde_json::from_str::<Value>(t).is_ok() {
        return t.to_string();
    }
    if !unknown {
        match t {
            "True" => return "true".into(),
            "False" => return "false".into(),
            "None" => return "null".into(),
            _ => {}
        }
        let swapped = t.replace('\'', "\"");
        if !t.is_empty() && serde_json::from_str::<Value>(&swapped).is_ok() {
            return swapped;
        }
    }
    serde_json::to_string(raw).unwrap_or_default()
}

/// JSON string escaping without the surrounding quotes.
pub fn escape_json_inner(s: &str) -> String {
    let q = serde_json::to_string(s).unwrap_or_default();
    q[1..q.len() - 1].to_string()
}

/// Earliest occurrence of any trigger: (byte position, trigger index).
fn find_first(buf: &str, triggers: &[&str]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for (i, t) in triggers.iter().enumerate() {
        if let Some(p) = buf.find(t) {
            if best.is_none_or(|(bp, _)| p < bp) {
                best = Some((p, i));
            }
        }
    }
    best
}

/// Length of the longest suffix of `buf` that is a proper prefix of a trigger.
pub fn partial_suffix_len(buf: &str, triggers: &[&str]) -> usize {
    let mut best = 0;
    for t in triggers {
        let max = t.len().saturating_sub(1).min(buf.len());
        for len in (best + 1..=max).rev() {
            let start = buf.len() - len;
            if buf.is_char_boundary(start) && t.as_bytes().starts_with(&buf.as_bytes()[start..]) {
                best = len;
                break;
            }
        }
    }
    best
}

#[derive(Debug)]
pub(crate) enum IdGen {
    Random(u64),
    Fixed(String, usize),
}

impl IdGen {
    pub(crate) fn new() -> Self {
        use std::hash::{BuildHasher, Hasher};
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u128(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0),
        );
        IdGen::Random(h.finish() | 1)
    }

    pub(crate) fn next(&mut self) -> String {
        match self {
            IdGen::Fixed(p, n) => {
                *n += 1;
                format!("{p}{n}")
            }
            IdGen::Random(state) => random_alnum(state, 32),
        }
    }
}

/// xorshift-based alphanumeric id (llama.cpp uses 32 random alnum chars).
pub(crate) fn random_alnum(state: &mut u64, n: usize) -> String {
    const CHARS: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    (0..n)
        .map(|_| {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            CHARS[(*state % CHARS.len() as u64) as usize] as char
        })
        .collect()
}

/// Random 32-char alphanumeric string (for completion / tool-call ids).
pub fn random_id() -> String {
    match IdGen::new() {
        IdGen::Random(mut s) => random_alnum(&mut s, 32),
        IdGen::Fixed(..) => unreachable!(),
    }
}

#[cfg(test)]
mod security_tests {
    use super::*;

    #[test]
    fn st_args_handles_multibyte_utf8_without_panicking() {
        let mut p = OutputParser::new(ParserConfig {
            start_in_reasoning: false,
            extract_reasoning: false,
            parse_tool_calls: true,
            tools: vec![],
        });
        // Multi-byte UTF-8 unexpected text inside <function=...> previously sliced &buf[1..] and panicked.
        let _ = p.push("<tool_call>\n<function=demo>\n你好🎉<parameter=x>1</parameter>\n</function>\n</tool_call>");
        let _ = p.finish();
        let msg = p.into_message();
        assert_eq!(msg.tool_calls.len(), 1);
        assert_eq!(msg.tool_calls[0].name, "demo");
    }
}
