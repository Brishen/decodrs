//! Incremental parser for Gemma 4 output, a port of llama.cpp's
//! `common_chat_params_init_gemma4` PEG grammar + `common_chat_peg_gemma4_mapper`.
//!
//! Like llama.cpp, the input is `generation_prompt + output`:
//!
//! ```text
//! start    := "<|turn>model\n"?
//! (no tools)   start message+
//! (tools)      start message* scan-to-toolcall tool-call{0,n}
//! message  := thought content
//! thought  := "<|channel>"(?!thought)* "<|channel>thought" ws* REASONING "<channel|>"
//!           | (?!"<|channel>")
//! content  := until "<|channel>" | "<channel|>" (| "<|tool_call>" with tools)
//! scan-to-toolcall := until "<|tool_call>"          (dropped)
//! tool-call := "<|tool_call>call:" NAME "{"... dict "<tool_call|>"  (calls are adjacent)
//! dict     := "{" ws ("}" | key ":" ws value ("," ws key ":" ws value)* ws "}")
//! value    := <|"|>TEXT<|"|> | dict | array | json-number | true | false | null
//! ```
//!
//! Consequences reproduced on purpose (they are the oracle's behaviour):
//! * reasoning has its leading whitespace stripped, trailing kept; content is
//!   not trimmed; empty / bare `<|channel>` tokens before a thought are dropped;
//! * a stray `<channel|>` in content ends the message: without tools the rest
//!   of the output is dropped, with tools everything up to the next
//!   `<|tool_call>` is dropped;
//! * with tools, text after the tool calls (or between non-adjacent calls) is
//!   dropped, and with `single_tool_call` only the first call is kept;
//! * with `extract_reasoning == false` the thought block (markup included)
//!   becomes content;
//! * a trailing partial delimiter (e.g. a final `<`) is dropped at the end.
//!
//! Arguments are emitted as compact JSON (`{"city":"Paris","n":3}`): strings
//! JSON-escaped, numbers / booleans / null verbatim, keys escaped.

use crate::format::{ChatFormat, ContinueKind, MessageParser, ParseStart};
use crate::parser::{
    escape_json_inner, partial_suffix_len, Delta, IdGen, ParsedMessage, ParserConfig, ToolCall,
};

#[derive(Debug)]
pub struct Gemma4Format;

impl ChatFormat for Gemma4Format {
    fn name(&self) -> &'static str {
        "gemma4"
    }
    fn matches(&self, template: &str) -> bool {
        template.contains("<|turn>") && template.contains("<|channel>")
    }
    fn probes_reasoning_effort(&self) -> bool {
        false
    }
    fn typed_content(&self) -> bool {
        false
    }
    fn rejects_tool_call_continuation(&self) -> bool {
        false
    }
    fn supports_thinking(&self, template: &str) -> bool {
        template.contains("enable_thinking") || template.contains("<|channel>thought")
    }
    fn continuation(
        &self,
        thinking: bool,
        reasoning: &str,
        content: &str,
        kind: ContinueKind,
    ) -> (String, ParseStart) {
        let mut gp = String::from("<|turn>model\n");
        if thinking {
            gp.push_str("<|channel>thought\n");
            gp.push_str(reasoning);
            if kind == ContinueKind::Content {
                gp.push_str("<channel|>");
            }
        }
        if kind == ContinueKind::Content {
            gp.push_str(content);
        }
        let start = if kind == ContinueKind::Reasoning && thinking {
            ParseStart::Reasoning
        } else {
            ParseStart::Auto
        };
        (gp, start)
    }
    fn start_after(&self, generation_prompt: &str) -> ParseStart {
        if generation_prompt.ends_with("<|channel>thought\n") || generation_prompt.ends_with("<|channel>thought") {
            ParseStart::Reasoning
        } else {
            ParseStart::Auto
        }
    }
    fn new_parser(&self, cfg: ParserConfig, _start: ParseStart) -> Box<dyn MessageParser> {
        Box::new(GemmaParser::new(cfg))
    }
}

impl MessageParser for GemmaParser {
    fn push(&mut self, text: &str) -> Vec<Delta> {
        GemmaParser::push(self, text)
    }
    fn finish(&mut self) -> Vec<Delta> {
        GemmaParser::finish(self)
    }
    fn message(&self) -> &ParsedMessage {
        GemmaParser::message(self)
    }
    fn into_message(self: Box<Self>) -> ParsedMessage {
        self.msg
    }
}

const TURN_MODEL: &str = "<|turn>model\n";
const CH_OPEN: &str = "<|channel>";
const THOUGHT: &str = "thought";
const CH_CLOSE: &str = "<channel|>";
const TC_OPEN: &str = "<|tool_call>";
const TC_CALL: &str = "<|tool_call>call:";
const TC_CLOSE: &str = "<tool_call|>";
const QUOTE: &str = "<|\"|>";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum St {
    Start,
    MsgStart,
    ThoughtWs,
    Thought,
    Content,
    ToolScan,
    ToolCall,
    ToolName,
    Args,
    ToolClose,
    AfterCall,
    /// Parsing stopped; the rest of the output is ignored.
    Dead,
}

/// Argument scanner states (one per grammar position).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum A {
    /// Expect the `{` of the arguments dict.
    Open,
    /// After `{`: whitespace, then `}` or a key.
    DictFirst,
    /// After `,`: whitespace, then a key.
    DictComma,
    /// Reading a key (into `tok`) up to `:`.
    Key,
    /// After `key:`: whitespace, then a value.
    Colon,
    /// After a value inside a dict: `,` or whitespace then `}`.
    DictAfter,
    DictAfterWs,
    ArrFirst,
    ArrComma,
    ArrAfter,
    ArrAfterWs,
    /// Inside `<|"|>...<|"|>`.
    Str,
    /// Reading a number (into `tok`).
    Num,
    /// Reading `true` / `false` / `null` (into `tok`).
    Lit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Frame {
    Dict,
    Arr,
}

enum Step {
    /// Consumed input or changed state.
    Progress,
    /// Need more input.
    Wait,
    /// The current tool call does not match the grammar.
    Fail,
    /// The arguments dict is closed.
    Done,
}

#[derive(Debug)]
pub(crate) struct GemmaParser {
    cfg: ParserConfig,
    st: St,
    buf: String,
    a: A,
    stack: Vec<Frame>,
    tok: String,
    msg: ParsedMessage,
    pub(crate) id_gen: IdGen,
}

/// `std::isspace` in the C locale.
fn is_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\u{0b}' | '\u{0c}' | '\r')
}

enum Pre {
    Yes,
    Partial,
    No,
}

/// Does `buf` start with `lit` (Yes), is it a proper prefix of it (Partial)?
fn prefix(buf: &str, lit: &str) -> Pre {
    if buf.starts_with(lit) {
        Pre::Yes
    } else if lit.starts_with(buf) {
        Pre::Partial
    } else {
        Pre::No
    }
}

/// JSON number as matched by llama.cpp's `json_number` rule.
fn is_json_number(s: &str) -> bool {
    let b = s.as_bytes();
    let mut i = 0;
    if b.get(i) == Some(&b'-') {
        i += 1;
    }
    match b.get(i) {
        Some(b'0') => i += 1,
        Some(c) if c.is_ascii_digit() => {
            while b.get(i).is_some_and(|c| c.is_ascii_digit()) {
                i += 1;
            }
        }
        _ => return false,
    }
    if b.get(i) == Some(&b'.') {
        i += 1;
        let s = i;
        while b.get(i).is_some_and(|c| c.is_ascii_digit()) {
            i += 1;
        }
        if i == s {
            return false;
        }
    }
    if matches!(b.get(i), Some(b'e' | b'E')) {
        i += 1;
        if matches!(b.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        let s = i;
        while b.get(i).is_some_and(|c| c.is_ascii_digit()) {
            i += 1;
        }
        if i == s {
            return false;
        }
    }
    i == b.len()
}

impl GemmaParser {
    pub(crate) fn new(cfg: ParserConfig) -> Self {
        let buf = if cfg.start_in_reasoning {
            "<|turn>model\n<|channel>thought\n".to_string()
        } else {
            String::new()
        };
        Self {
            cfg,
            st: St::Start,
            buf,
            a: A::Open,
            stack: Vec::new(),
            tok: String::new(),
            msg: ParsedMessage::default(),
            id_gen: IdGen::new(),
        }
    }

    pub(crate) fn message(&self) -> &ParsedMessage {
        &self.msg
    }

    #[allow(dead_code)]
    pub(crate) fn into_message(self) -> ParsedMessage {
        self.msg
    }

    pub(crate) fn push(&mut self, text: &str) -> Vec<Delta> {
        self.buf.push_str(text);
        let mut out = Vec::new();
        self.run(false, &mut out);
        out
    }

    pub(crate) fn finish(&mut self) -> Vec<Delta> {
        let mut out = Vec::new();
        self.run(true, &mut out);
        // whatever is still held back (partial delimiters) is dropped, as the
        // oracle's lenient parse stops in front of it; a pending number /
        // literal value is what the oracle would map from the partial node
        if self.st == St::Args && matches!(self.a, A::Num | A::Lit) && !self.tok.is_empty() {
            let t = std::mem::take(&mut self.tok);
            self.emit_args(&mut out, &t);
        }
        self.buf.clear();
        out
    }

    // ---- emission (same merging rules as the Qwen parser) ------------------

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

    /// Reasoning text, or content when reasoning is not extracted.
    fn emit_thought(&mut self, out: &mut Vec<Delta>, s: String) {
        if self.cfg.extract_reasoning {
            self.emit(out, Delta::Reasoning(s));
        } else {
            self.emit(out, Delta::Content(s));
        }
    }

    fn consume(&mut self, n: usize) -> String {
        let s = self.buf[..n].to_string();
        self.buf.drain(..n);
        s
    }

    fn tools_on(&self) -> bool {
        self.cfg.parse_tool_calls && !self.cfg.tools.is_empty()
    }

    /// The `message` repetition ended: with tools the parser goes on to scan
    /// for a tool call, without tools the rest is ignored.
    fn end_messages(&mut self) {
        self.st = if self.tools_on() {
            St::ToolScan
        } else {
            St::Dead
        };
    }

    // ---- state machine ----------------------------------------------------

    fn run(&mut self, fin: bool, out: &mut Vec<Delta>) {
        loop {
            let progressed = match self.st {
                St::Start => self.st_start(fin),
                St::MsgStart => self.st_msg_start(fin, out),
                St::ThoughtWs => self.st_thought_ws(out),
                St::Thought => self.st_thought(fin, out),
                St::Content => self.st_content(fin, out),
                St::ToolScan => self.st_tool_scan(),
                St::ToolCall => self.st_tool_call(fin),
                St::ToolName => self.st_tool_name(fin, out),
                St::Args => self.st_args(fin, out),
                St::ToolClose => self.st_tool_close(fin),
                St::AfterCall => self.st_after_call(fin),
                St::Dead => {
                    self.buf.clear();
                    false
                }
            };
            if !progressed {
                break;
            }
        }
    }

    fn st_start(&mut self, fin: bool) -> bool {
        match prefix(&self.buf, TURN_MODEL) {
            Pre::Yes => {
                self.consume(TURN_MODEL.len());
                self.st = St::MsgStart;
                true
            }
            Pre::Partial if !fin => false,
            Pre::Partial if self.buf.is_empty() => {
                self.st = St::MsgStart;
                true
            }
            Pre::Partial => {
                self.st = St::Dead;
                true
            }
            Pre::No => {
                self.st = St::MsgStart;
                true
            }
        }
    }

    fn st_msg_start(&mut self, fin: bool, out: &mut Vec<Delta>) -> bool {
        if self.buf.is_empty() {
            return false;
        }
        let mut p = 0;
        loop {
            match prefix(&self.buf[p..], CH_OPEN) {
                Pre::No if p == 0 => {
                    // thought := (?!"<|channel>"): an empty thought
                    self.st = St::Content;
                    return true;
                }
                Pre::No => {
                    // empty channels not followed by a thought: no message
                    self.end_messages();
                    return true;
                }
                Pre::Partial => {
                    if fin {
                        self.end_messages();
                        return true;
                    }
                    return false;
                }
                Pre::Yes => {
                    let after = p + CH_OPEN.len();
                    match prefix(&self.buf[after..], THOUGHT) {
                        Pre::Yes => {
                            self.buf.drain(..p);
                            let head = self.consume(CH_OPEN.len() + THOUGHT.len());
                            if !self.cfg.extract_reasoning {
                                self.emit(out, Delta::Content(head));
                            }
                            self.st = St::ThoughtWs;
                            return true;
                        }
                        Pre::Partial => {
                            if fin {
                                self.end_messages();
                                return true;
                            }
                            return false;
                        }
                        Pre::No => p = after, // an empty channel, skipped
                    }
                }
            }
        }
    }

    fn st_thought_ws(&mut self, out: &mut Vec<Delta>) -> bool {
        let n = self.buf.len() - self.buf.trim_start_matches(is_space).len();
        if n > 0 {
            let ws = self.consume(n);
            if !self.cfg.extract_reasoning {
                self.emit(out, Delta::Content(ws));
            }
        }
        if self.buf.is_empty() {
            return false;
        }
        self.st = St::Thought;
        true
    }

    fn st_thought(&mut self, fin: bool, out: &mut Vec<Delta>) -> bool {
        if let Some(pos) = self.buf.find(CH_CLOSE) {
            let text = self.consume(pos);
            self.emit_thought(out, text);
            let close = self.consume(CH_CLOSE.len());
            if !self.cfg.extract_reasoning {
                self.emit(out, Delta::Content(close));
            }
            self.st = St::Content;
            return true;
        }
        let keep = partial_suffix_len(&self.buf, &[CH_CLOSE]);
        let n = self.buf.len() - keep;
        if n > 0 {
            let text = self.consume(n);
            self.emit_thought(out, text);
        }
        if fin {
            self.buf.clear();
        }
        false
    }

    fn st_content(&mut self, fin: bool, out: &mut Vec<Delta>) -> bool {
        let tools = self.tools_on();
        let triggers: &[&str] = if tools {
            &[CH_OPEN, CH_CLOSE, TC_OPEN]
        } else {
            &[CH_OPEN, CH_CLOSE]
        };
        let found = triggers
            .iter()
            .enumerate()
            .filter_map(|(i, t)| self.buf.find(t).map(|p| (p, i)))
            .min();
        if let Some((pos, which)) = found {
            let text = self.consume(pos);
            self.emit(out, Delta::Content(text));
            match which {
                0 => self.st = St::MsgStart,
                1 => self.end_messages(),
                _ => self.st = St::ToolCall,
            }
            return true;
        }
        let keep = partial_suffix_len(&self.buf, triggers);
        let n = self.buf.len() - keep;
        if n > 0 {
            let text = self.consume(n);
            self.emit(out, Delta::Content(text));
        }
        if fin {
            self.buf.clear();
        }
        false
    }

    fn st_tool_scan(&mut self) -> bool {
        if let Some(pos) = self.buf.find(TC_OPEN) {
            self.consume(pos);
            self.st = St::ToolCall;
            return true;
        }
        let keep = partial_suffix_len(&self.buf, &[TC_OPEN]);
        let n = self.buf.len() - keep;
        self.buf.drain(..n);
        false
    }

    fn st_tool_call(&mut self, fin: bool) -> bool {
        match prefix(&self.buf, TC_CALL) {
            Pre::Yes => {
                self.consume(TC_CALL.len());
                self.st = St::ToolName;
                true
            }
            Pre::Partial if !fin => false,
            _ => {
                self.st = St::Dead;
                true
            }
        }
    }

    fn st_tool_name(&mut self, fin: bool, out: &mut Vec<Delta>) -> bool {
        let mut partial = false;
        let mut hit = None;
        for t in &self.cfg.tools {
            let pat = format!("{}{{", t.name);
            match prefix(&self.buf, &pat) {
                Pre::Yes => {
                    hit = Some(t.name.clone());
                    break;
                }
                Pre::Partial => partial = true,
                Pre::No => {}
            }
        }
        match hit {
            Some(name) => {
                self.consume(name.len());
                let index = self.msg.tool_calls.len();
                let id = self.id_gen.next();
                self.emit(out, Delta::ToolCallBegin { index, id, name });
                self.a = A::Open;
                self.stack.clear();
                self.tok.clear();
                self.st = St::Args;
                true
            }
            None if partial && !fin => false,
            None => {
                self.st = St::Dead;
                true
            }
        }
    }

    fn st_args(&mut self, fin: bool, out: &mut Vec<Delta>) -> bool {
        loop {
            match self.arg_step(fin, out) {
                Step::Progress => continue,
                Step::Wait => return false,
                Step::Fail => {
                    self.st = St::Dead;
                    return true;
                }
                Step::Done => {
                    self.st = St::ToolClose;
                    return true;
                }
            }
        }
    }

    fn st_tool_close(&mut self, fin: bool) -> bool {
        match prefix(&self.buf, TC_CLOSE) {
            Pre::Yes => {
                self.consume(TC_CLOSE.len());
                self.st = St::AfterCall;
                true
            }
            Pre::Partial if !fin => false,
            _ => {
                self.st = St::Dead;
                true
            }
        }
    }

    fn st_after_call(&mut self, fin: bool) -> bool {
        if false {
            self.st = St::Dead;
            return true;
        }
        match prefix(&self.buf, TC_OPEN) {
            Pre::Yes => {
                self.st = St::ToolCall;
                true
            }
            Pre::Partial if !fin => false,
            _ => {
                self.st = St::Dead;
                true
            }
        }
    }

    // ---- arguments --------------------------------------------------------

    fn skip_ws(&mut self) -> bool {
        let n = self.buf.len() - self.buf.trim_start_matches(is_space).len();
        self.buf.drain(..n);
        !self.buf.is_empty()
    }

    /// A value just ended: continue in the enclosing container.
    fn value_done(&mut self) -> Step {
        match self.stack.last() {
            Some(Frame::Dict) => {
                self.a = A::DictAfter;
                Step::Progress
            }
            Some(Frame::Arr) => {
                self.a = A::ArrAfter;
                Step::Progress
            }
            None => Step::Done,
        }
    }

    fn close(&mut self, out: &mut Vec<Delta>, c: &str) -> Step {
        self.consume(1);
        self.stack.pop();
        self.emit_args(out, c);
        self.value_done()
    }

    fn start_value(&mut self, fin: bool, out: &mut Vec<Delta>) -> Step {
        let Some(c) = self.buf.chars().next() else {
            return Step::Wait;
        };
        match c {
            '<' => match prefix(&self.buf, QUOTE) {
                Pre::Yes => {
                    self.consume(QUOTE.len());
                    self.emit_args(out, "\"");
                    self.a = A::Str;
                    Step::Progress
                }
                Pre::Partial if !fin => Step::Wait,
                _ => Step::Fail,
            },
            '{' => {
                self.consume(1);
                self.stack.push(Frame::Dict);
                self.emit_args(out, "{");
                self.a = A::DictFirst;
                Step::Progress
            }
            '[' => {
                self.consume(1);
                self.stack.push(Frame::Arr);
                self.emit_args(out, "[");
                self.a = A::ArrFirst;
                Step::Progress
            }
            '-' | '0'..='9' => {
                self.tok.clear();
                self.a = A::Num;
                Step::Progress
            }
            't' | 'f' | 'n' => {
                self.tok.clear();
                self.a = A::Lit;
                Step::Progress
            }
            _ => Step::Fail,
        }
    }

    fn arg_step(&mut self, fin: bool, out: &mut Vec<Delta>) -> Step {
        match self.a {
            A::Open => match self.buf.chars().next() {
                None => Step::Wait,
                Some('{') => {
                    self.consume(1);
                    self.stack.push(Frame::Dict);
                    self.emit_args(out, "{");
                    self.a = A::DictFirst;
                    Step::Progress
                }
                Some(_) => Step::Fail,
            },
            A::DictFirst | A::DictComma => {
                if !self.skip_ws() {
                    return Step::Wait;
                }
                if self.buf.starts_with('}') {
                    if self.a == A::DictFirst {
                        return self.close(out, "}");
                    }
                    return Step::Fail;
                }
                self.tok.clear();
                self.a = A::Key;
                Step::Progress
            }
            A::Key => {
                // key := [^:}]+ ":"
                match self.buf.find([':', '}']) {
                    Some(p) => {
                        let part = self.consume(p);
                        self.tok.push_str(&part);
                        if self.buf.starts_with('}') || self.tok.is_empty() {
                            return Step::Fail;
                        }
                        self.consume(1);
                        let key = format!("\"{}\":", escape_json_inner(&self.tok));
                        self.tok.clear();
                        self.emit_args(out, &key);
                        self.a = A::Colon;
                        Step::Progress
                    }
                    None => {
                        let all = std::mem::take(&mut self.buf);
                        self.tok.push_str(&all);
                        Step::Wait
                    }
                }
            }
            A::Colon | A::ArrComma => {
                if !self.skip_ws() {
                    return Step::Wait;
                }
                self.start_value(fin, out)
            }
            A::ArrFirst => {
                if !self.skip_ws() {
                    return Step::Wait;
                }
                if self.buf.starts_with(']') {
                    return self.close(out, "]");
                }
                self.start_value(fin, out)
            }
            A::DictAfter | A::ArrAfter => {
                let (close, ws_state, comma_state) = if self.a == A::DictAfter {
                    ('}', A::DictAfterWs, A::DictComma)
                } else {
                    (']', A::ArrAfterWs, A::ArrComma)
                };
                match self.buf.chars().next() {
                    None => Step::Wait,
                    Some(',') => {
                        self.consume(1);
                        self.emit_args(out, ",");
                        self.a = comma_state;
                        Step::Progress
                    }
                    Some(c) if c == close => self.close(out, &close.to_string()),
                    Some(c) if is_space(c) => {
                        self.a = ws_state;
                        Step::Progress
                    }
                    Some(_) => Step::Fail,
                }
            }
            A::DictAfterWs | A::ArrAfterWs => {
                if !self.skip_ws() {
                    return Step::Wait;
                }
                let close = if self.a == A::DictAfterWs { '}' } else { ']' };
                if self.buf.starts_with(close) {
                    return self.close(out, &close.to_string());
                }
                Step::Fail
            }
            A::Str => {
                if let Some(p) = self.buf.find(QUOTE) {
                    let text = self.consume(p);
                    self.consume(QUOTE.len());
                    let s = format!("{}\"", escape_json_inner(&text));
                    self.emit_args(out, &s);
                    return self.value_done();
                }
                let keep = partial_suffix_len(&self.buf, &[QUOTE]);
                let n = self.buf.len() - keep;
                if n > 0 {
                    let text = self.consume(n);
                    self.emit_args(out, &escape_json_inner(&text));
                }
                Step::Wait
            }
            A::Num => {
                let n = self
                    .buf
                    .find(|c: char| !matches!(c, '0'..='9' | '.' | 'e' | 'E' | '+' | '-'))
                    .unwrap_or(self.buf.len());
                let part = self.consume(n);
                self.tok.push_str(&part);
                if self.buf.is_empty() {
                    return Step::Wait;
                }
                if !is_json_number(&self.tok) {
                    return Step::Fail;
                }
                let t = std::mem::take(&mut self.tok);
                self.emit_args(out, &t);
                self.value_done()
            }
            A::Lit => {
                while let Some(c) = self.buf.chars().next() {
                    let mut cand = self.tok.clone();
                    cand.push(c);
                    if !["true", "false", "null"]
                        .iter()
                        .any(|l| l.starts_with(&cand))
                    {
                        return Step::Fail;
                    }
                    self.consume(c.len_utf8());
                    self.tok = cand;
                    if matches!(self.tok.as_str(), "true" | "false" | "null") {
                        let t = std::mem::take(&mut self.tok);
                        self.emit_args(out, &t);
                        return self.value_done();
                    }
                }
                Step::Wait
            }
        }
    }
}
