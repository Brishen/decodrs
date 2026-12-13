//! Per-model chat formats: how a model's assistant turn is continued, and
//! which parser reads its output. The server and [`crate::ChatFormatter`]
//! only talk to [`ChatFormat`] / [`MessageParser`]; every model-specific
//! detail lives in one `impl` (Open/Closed: a new model is a new file).

use std::fmt::Debug;

use crate::inkling::InklingFormat;
use crate::qwen4::Qwen4Format;
use crate::parser::{Delta, OutputParser, ParsedMessage, ParserConfig};
use crate::request::GEN_PREFIX;

/// Where the parser starts reading the generated text.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ParseStart {
    /// Before any block: the model opens its own turn / block.
    #[default]
    Auto,
    /// The prompt ended inside an open reasoning block.
    Reasoning,
    /// The prompt ended inside an open content block.
    Content,
}

/// Which part of a prefilled assistant message the model continues.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContinueKind {
    Reasoning,
    Content,
}

/// Incremental splitter of generated text into reasoning / content / tool calls.
pub trait MessageParser: Send {
    /// Feed generated text (special tokens rendered as text).
    fn push(&mut self, text: &str) -> Vec<Delta>;
    /// End of generation: flush everything held back.
    fn finish(&mut self) -> Vec<Delta>;
    /// The message accumulated so far (equals the concatenated deltas).
    fn message(&self) -> &ParsedMessage;
    fn into_message(self: Box<Self>) -> ParsedMessage;
}

impl MessageParser for OutputParser {
    fn push(&mut self, text: &str) -> Vec<Delta> {
        OutputParser::push(self, text)
    }
    fn finish(&mut self) -> Vec<Delta> {
        OutputParser::finish(self)
    }
    fn message(&self) -> &ParsedMessage {
        OutputParser::message(self)
    }
    fn into_message(self: Box<Self>) -> ParsedMessage {
        OutputParser::into_message(*self)
    }
}

/// Everything that differs between model families.
pub trait ChatFormat: Send + Sync + Debug {
    fn name(&self) -> &'static str;
    /// True when `template` (the GGUF chat template source) is this format's.
    fn matches(&self, template: &str) -> bool;
    /// Whether the server should probe the template's `reasoning_effort`
    /// levels (llama.cpp's newer behaviour: reject levels the template
    /// raises on, keep `none` when honoured). The first model keeps the
    /// older behaviour of passing the value through.
    fn probes_reasoning_effort(&self) -> bool;
    /// Pass `content` arrays to the template as typed parts (`[{"type":"text",
    /// "text":..}]`) instead of joining them with newlines.
    fn typed_content(&self) -> bool;
    /// Refuse to continue an assistant message that carries tool calls
    /// (newer llama.cpp server behaviour).
    fn rejects_tool_call_continuation(&self) -> bool;
    /// Whether the template can produce reasoning (llama.cpp `supports_thinking`).
    fn supports_thinking(&self, template: &str) -> bool;
    /// Text appended to the prompt to continue a prefilled assistant message,
    /// and where the parser starts afterwards.
    fn continuation(
        &self,
        thinking: bool,
        reasoning: &str,
        content: &str,
        kind: ContinueKind,
    ) -> (String, ParseStart);
    /// Parser start implied by the template's generation prompt.
    fn start_after(&self, generation_prompt: &str) -> ParseStart;
    fn new_parser(&self, cfg: ParserConfig, start: ParseStart) -> Box<dyn MessageParser>;
}

/// Qwen3.5 family (ChatML + `<think>` + `<tool_call>` XML), the first model.
#[derive(Debug)]
pub struct QwenFormat;

impl ChatFormat for QwenFormat {
    fn name(&self) -> &'static str {
        "qwen"
    }
    fn matches(&self, _template: &str) -> bool {
        true // the fallback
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
        template.contains("<think>")
    }
    fn continuation(
        &self,
        thinking: bool,
        reasoning: &str,
        content: &str,
        kind: ContinueKind,
    ) -> (String, ParseStart) {
        let mut gp = GEN_PREFIX.to_string();
        if thinking {
            gp.push_str("<think>\n");
            gp.push_str(reasoning);
            if kind == ContinueKind::Content {
                gp.push_str("\n</think>\n\n");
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
    fn start_after(&self, gp: &str) -> ParseStart {
        match gp.rfind("<think>") {
            Some(i) if !gp[i..].contains("</think>") => ParseStart::Reasoning,
            _ => ParseStart::Auto,
        }
    }
    fn new_parser(&self, cfg: ParserConfig, _start: ParseStart) -> Box<dyn MessageParser> {
        Box::new(OutputParser::new(cfg))
    }
}

static GEMMA4: crate::gemma::Gemma4Format = crate::gemma::Gemma4Format;
static INKLING: InklingFormat = InklingFormat;
static QWEN3: crate::qwen3_format::Qwen3Format = crate::qwen3_format::Qwen3Format;
static QWEN4: Qwen4Format = Qwen4Format;
static QWEN: QwenFormat = QwenFormat;

/// Pick the format from the chat template source (Qwen when nothing else matches).
pub fn detect_format(template: &str) -> &'static dyn ChatFormat {
    let all: [&'static dyn ChatFormat; 5] = [&GEMMA4, &INKLING, &QWEN3, &QWEN4, &QWEN];
    all.into_iter().find(|f| f.matches(template)).unwrap_or(&QWEN)
}
