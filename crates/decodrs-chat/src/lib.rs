//! Chat layer for decodrs: OpenAI chat requests -> prompt (via the model's
//! own Jinja chat template, llama.cpp-compatible), and model output ->
//! `reasoning_content` / `content` / `tool_calls`, one-shot or streaming.
//!
//! Wire format of Ternary-Bonsai-2 (Qwen3.5 family), see [`parser`]:
//! reasoning in `<think>...</think>` (the generation prompt opens the block),
//! tool calls as `<tool_call>\n<function=NAME>\n<parameter=ARG>\nVALUE\n</parameter>\n</function>\n</tool_call>`.

mod effort;
pub mod format;
pub mod gemma;
pub mod inkling;
mod inkling_parser;
mod inkling_tool;
mod json_span;
pub mod parser;
mod qwen3_format;
pub mod qwen4;
pub mod request;
mod shim;
pub mod stream;
pub mod template;

pub use format::{detect_format, ChatFormat, ContinueKind, MessageParser, ParseStart, QwenFormat};
pub use gemma::Gemma4Format;
pub use inkling::InklingFormat;
pub use inkling_parser::InklingParser;
pub use qwen3_format::Qwen3Format;
pub use qwen4::Qwen4Format;
pub use parser::{random_id, Delta, OutputParser, ParsedMessage, ParserConfig, ToolCall, ToolSpec};
pub use request::{ChatDefaults, ChatError, ChatFormatter, PreparedChat, ToolChoice, GEN_PREFIX};
pub use stream::{StopMatcher, Utf8Decoder};
pub use template::ChatTemplate;

/// The Ternary-Bonsai-2-27B chat template (identical to the GGUF
/// `tokenizer.chat_template`), used as a fallback and by tests / the mock engine.
pub const DECODRS_CHAT_TEMPLATE: &str = include_str!("../tests/fixtures/chat_template.jinja");
pub const DECODRS_BOS_TOKEN: &str = "<|endoftext|>";
pub const DECODRS_EOS_TOKEN: &str = "<|im_end|>";
