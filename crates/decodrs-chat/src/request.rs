//! OpenAI chat request -> template context -> prompt, mirroring llama.cpp's
//! `oaicompat_chat_params_parse` + `common_chat_templates_apply_jinja` +
//! `common_chat_params_init_qwen3_coder` for this model family.

use serde_json::{json, Map, Value};

use crate::effort::EffortLevels;
use crate::format::{detect_format, ChatFormat, ContinueKind, MessageParser, ParseStart};
use crate::parser::{ParserConfig, ToolSpec};
use crate::template::ChatTemplate;

/// Assistant generation prefix used by the ChatML-style template.
pub const GEN_PREFIX: &str = "<|im_start|>assistant\n";

/// A request rejected before generation; maps to HTTP 400.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatError(pub String);

impl std::fmt::Display for ChatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for ChatError {}

fn err<T>(msg: impl Into<String>) -> Result<T, ChatError> {
    Err(ChatError(msg.into()))
}

/// Server-wide defaults (the CLI flags of llama-server that affect templating).
#[derive(Clone, Debug)]
pub struct ChatDefaults {
    /// `enable_thinking` passed to the template unless a request overrides it.
    pub enable_thinking: bool,
    /// Default `chat_template_kwargs` (values are JSON). `--reasoning-effort X`
    /// becomes `{"reasoning_effort": "X"}` here.
    pub template_kwargs: Map<String, Value>,
    /// Extract `<think>` into `reasoning_content` (llama.cpp `--reasoning-format deepseek`,
    /// the default). `false` = `none`: leave reasoning inline in `content`.
    pub extract_reasoning: bool,
}

impl Default for ChatDefaults {
    fn default() -> Self {
        Self {
            enable_thinking: true,
            template_kwargs: Map::new(),
            extract_reasoning: true,
        }
    }
}

impl ChatDefaults {
    /// Defaults equivalent to `llama-server --jinja --reasoning-effort <effort>`.
    /// `"default"` (or empty) keeps the template default.
    pub fn with_reasoning_effort(effort: &str) -> Self {
        let mut d = Self::default();
        if !effort.is_empty() && effort != "default" {
            d.template_kwargs
                .insert("reasoning_effort".into(), Value::String(effort.into()));
        }
        d
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolChoice {
    Auto,
    None,
    Required,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Continuation {
    None,
    Auto,
    Reasoning,
    Content,
}

/// Result of applying the chat template to a request.
#[derive(Clone, Debug)]
pub struct PreparedChat {
    /// Full prompt text (special tokens as text; tokenize with `parse_special`).
    pub prompt: String,
    /// The text the model is expected to continue from (e.g. `<|im_start|>assistant\n<think>\n`).
    pub generation_prompt: String,
    /// How to parse the model output.
    pub parser: ParserConfig,
    pub tool_choice: ToolChoice,
    /// The template context that was rendered (for debugging).
    pub context: Value,
    /// Where the parser starts reading the generated text.
    pub start: ParseStart,
    /// The model's chat format (selects the output parser).
    pub format: &'static dyn ChatFormat,
    /// The images of the messages, in order: each stands at one
    /// `media_marker` of `prompt` (none unless images are allowed).
    pub media: Vec<Vec<u8>>,
    pub media_marker: String,
}

impl PreparedChat {
    /// A fresh parser for this request's generated text.
    pub fn new_parser(&self) -> Box<dyn MessageParser> {
        self.format.new_parser(self.parser.clone(), self.start)
    }
}

#[derive(Debug, Default, Clone)]
struct Msg {
    role: String,
    content: String,
    parts: Vec<String>,
    /// `parts[i]` is an image's media marker
    part_media: Vec<bool>,
    has_parts: bool,
    reasoning: String,
    name: String,
    tool_call_id: String,
    tool_calls: Vec<(String, String, String)>, // id, name, arguments (string)
}

impl Msg {
    fn render_content(&self) -> String {
        if !self.has_parts {
            return self.content.clone();
        }
        // llama.cpp `common_chat_msg::to_json_oaicompat`: parts joined with a
        // newline, none next to a media marker
        let mut text = String::new();
        let mut last_media = false;
        for (i, p) in self.parts.iter().enumerate() {
            let media = self.part_media.get(i).copied().unwrap_or(false);
            if !media && !last_media && !text.is_empty() {
                text.push('\n');
            }
            text.push_str(p);
            last_media = media;
        }
        text
    }

    fn has_media(&self) -> bool {
        self.part_media.iter().any(|m| *m)
    }

    /// llama.cpp `common_chat_msg::to_json_oaicompat` followed by string-only normalisation.
    fn to_json(&self, typed: bool) -> Value {
        let mut m = Map::new();
        m.insert("role".into(), json!(self.role));
        // a message with an image goes to the template as one string, as in llama.cpp
        if typed && self.has_parts && !self.has_media() {
            let parts: Vec<Value> = self.parts.iter().map(|t| json!({"type": "text", "text": t})).collect();
            m.insert("content".into(), Value::Array(parts));
        } else {
            m.insert("content".into(), json!(self.render_content()));
        }
        if !self.reasoning.is_empty() {
            m.insert("reasoning_content".into(), json!(self.reasoning));
        }
        if !self.name.is_empty() {
            m.insert("name".into(), json!(self.name));
        }
        if !self.tool_call_id.is_empty() {
            m.insert("tool_call_id".into(), json!(self.tool_call_id));
        }
        if !self.tool_calls.is_empty() {
            let tcs: Vec<Value> = self
                .tool_calls
                .iter()
                .map(|(id, name, args)| {
                    let mut tc = Map::new();
                    tc.insert("type".into(), json!("function"));
                    tc.insert("function".into(), json!({"name": name, "arguments": args}));
                    if !id.is_empty() {
                        tc.insert("id".into(), json!(id));
                    }
                    Value::Object(tc)
                })
                .collect();
            m.insert("tool_calls".into(), Value::Array(tcs));
        }
        Value::Object(m)
    }
}

fn str_field(v: &Value, key: &str) -> Option<String> {
    v.get(key).and_then(|x| x.as_str()).map(|s| s.to_string())
}

/// Where image parts go: a marker in the message text, the bytes in `out`
/// (`None`: images are refused).
struct MediaSink<'a> {
    marker: &'a str,
    out: &'a mut Vec<Vec<u8>>,
}

/// The bytes of an `image_url` (a `data:` URI; remote URLs are not fetched).
fn image_url_bytes(url: &str) -> Result<Vec<u8>, ChatError> {
    if let Some(rest) = url.strip_prefix("data:") {
        let Some((head, data)) = rest.split_once(',') else {
            return err("malformed data URI in image_url");
        };
        if !head.ends_with(";base64") {
            return err("image_url data URIs must be base64");
        }
        return base64_decode(data).ok_or_else(|| ChatError("invalid base64 in image_url".into()));
    }
    if url.starts_with("http://") || url.starts_with("https://") {
        return err("remote image URLs are not fetched: send the image as a data: URI (data:image/png;base64,...)");
    }
    err("image_url must be a data: URI")
}

/// Standard base64 (padding optional, whitespace ignored).
fn base64_decode(s: &str) -> Option<Vec<u8>> {
    let val = |c: u8| -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => (c - b'A') as u32,
            b'a'..=b'z' => (c - b'a') as u32 + 26,
            b'0'..=b'9' => (c - b'0') as u32 + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return None,
        })
    };
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0u32);
    for &c in s.as_bytes() {
        if c == b'=' {
            break;
        }
        if c.is_ascii_whitespace() {
            continue;
        }
        acc = (acc << 6) | val(c)?;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Some(out)
}

fn parse_messages(messages: &Value, mut media: Option<MediaSink<'_>>) -> Result<Vec<Msg>, ChatError> {
    let Some(arr) = messages.as_array() else {
        return err("Expected 'messages' to be an array");
    };
    let mut out = Vec::with_capacity(arr.len());
    for m in arr {
        if !m.is_object() {
            return err(format!("Expected 'message' to be an object, got {m}"));
        }
        let Some(role) = m.get("role").and_then(|r| r.as_str()) else {
            return err(format!("Missing 'role' in message: {m}"));
        };
        let mut msg = Msg {
            role: role.to_string(),
            ..Default::default()
        };
        let has_content = m.get("content").is_some();
        let has_tool_calls = m.get("tool_calls").is_some_and(|t| !t.is_null());
        if role != "assistant" && !has_content {
            return err("All non-assistant messages must contain 'content'");
        }
        if role == "assistant" && !has_content && !has_tool_calls {
            return err("Assistant message must contain either 'content' or 'tool_calls'!");
        }
        match m.get("content") {
            None | Some(Value::Null) => {}
            Some(Value::String(s)) => msg.content = s.clone(),
            Some(Value::Array(parts)) => {
                msg.has_parts = true;
                for p in parts {
                    let ty = p.get("type").and_then(|t| t.as_str()).unwrap_or("");
                    match ty {
                        "text" => {
                            msg.parts.push(str_field(p, "text").unwrap_or_default());
                            msg.part_media.push(false);
                        }
                        "image_url" => {
                            let Some(sink) = media.as_mut() else {
                                return err("image input is not supported - hint: if this is unexpected, you may need to provide the mmproj");
                            };
                            let url = p.get("image_url").and_then(|u| u.get("url").and_then(|v| v.as_str()).or_else(|| u.as_str())).unwrap_or("");
                            sink.out.push(image_url_bytes(url)?);
                            msg.parts.push(sink.marker.to_string());
                            msg.part_media.push(true);
                        }
                        "input_audio" => return err("audio input is not supported"),
                        "input_video" => return err("video input is not supported"),
                        _ => return err("unsupported content[].type"),
                    }
                }
                if msg.parts.is_empty() {
                    msg.has_parts = false;
                }
            }
            Some(other) => {
                return err(format!(
                    "Invalid 'content' type: expected string or array, got {other}"
                ))
            }
        }
        if let Some(Value::Array(tcs)) = m.get("tool_calls") {
            for tc in tcs {
                let ty = tc.get("type").and_then(|t| t.as_str());
                match ty {
                    None => return err(format!("Missing tool call type: {tc}")),
                    Some("function") => {}
                    Some(_) => return err(format!("Unsupported tool call type: {tc}")),
                }
                let Some(f) = tc.get("function") else {
                    return err(format!("Missing tool call function: {tc}"));
                };
                let Some(name) = f.get("name").and_then(|n| n.as_str()) else {
                    return err(format!("Missing tool call name: {tc}"));
                };
                let args = match f.get("arguments") {
                    Some(Value::String(s)) => s.clone(),
                    Some(Value::Null) | None => "{}".to_string(),
                    Some(v) => v.to_string(),
                };
                let id = str_field(tc, "id").unwrap_or_default();
                msg.tool_calls.push((id, name.to_string(), args));
            }
        }
        msg.reasoning = str_field(m, "reasoning_content").unwrap_or_default();
        msg.name = str_field(m, "name").unwrap_or_default();
        msg.tool_call_id = str_field(m, "tool_call_id").unwrap_or_default();
        out.push(msg);
    }
    Ok(out)
}

/// Normalised tools array (`[{type:function, function:{name, description, parameters}}]`).
fn parse_tools(tools: Option<&Value>) -> Result<Vec<Value>, ChatError> {
    let tools = match tools {
        None | Some(Value::Null) => return Ok(vec![]),
        Some(Value::Array(a)) => a,
        Some(other) => {
            return err(format!(
                "Failed to parse tools: Expected 'tools' to be an array, got {other}"
            ))
        }
    };
    let mut out = Vec::new();
    for t in tools {
        match t.get("type") {
            Some(Value::String(s)) if s == "function" => {}
            Some(_) => return err(format!("Failed to parse tools: Unsupported tool type: {t}")),
            None => return err(format!("Failed to parse tools: Missing tool type: {t}")),
        }
        let Some(f) = t.get("function") else {
            return err(format!("Failed to parse tools: Missing tool function: {t}"));
        };
        let Some(name) = f.get("name").and_then(|n| n.as_str()) else {
            return err(format!("Failed to parse tools: missing function name: {t}"));
        };
        let description = f.get("description").and_then(|d| d.as_str()).unwrap_or("");
        let parameters = f.get("parameters").cloned().unwrap_or_else(|| json!({}));
        out.push(json!({
            "type": "function",
            "function": {"name": name, "description": description, "parameters": parameters},
        }));
    }
    Ok(out)
}

/// Build parser tool specs (name + which params are strings) from normalised tools.
pub fn tool_specs(tools: &[Value]) -> Vec<ToolSpec> {
    tools
        .iter()
        .filter_map(|t| {
            let f = t.get("function")?;
            let name = f.get("name")?.as_str()?.to_string();
            let params = f.get("parameters").cloned().unwrap_or(Value::Null);
            let mut string_params = Vec::new();
            let mut other_params = Vec::new();
            if let Some(props) = params.get("properties").and_then(|p| p.as_object()) {
                for (pname, schema) in props {
                    if resolves_to_string(&params, schema, 0) {
                        string_params.push(pname.clone());
                    } else {
                        other_params.push(pname.clone());
                    }
                }
            }
            Some(ToolSpec {
                name,
                string_params,
                other_params,
            })
        })
        .collect()
}

/// Port of llama.cpp `common_schema_info::resolves_to_string`.
fn resolves_to_string(root: &Value, s: &Value, depth: usize) -> bool {
    if depth > 16 || !s.is_object() {
        return false;
    }
    if let Some(r) = s.get("$ref").and_then(|r| r.as_str()) {
        let target = r
            .strip_prefix("#/$defs/")
            .and_then(|n| root.get("$defs").and_then(|d| d.get(n)))
            .or_else(|| {
                r.strip_prefix("#/definitions/")
                    .and_then(|n| root.get("definitions").and_then(|d| d.get(n)))
            });
        return target.is_some_and(|t| resolves_to_string(root, t, depth + 1));
    }
    match s.get("type") {
        Some(Value::String(t)) if t == "string" => return true,
        Some(Value::Array(ts)) if ts.iter().any(|t| t == "string") => return true,
        _ => {}
    }
    for key in ["oneOf", "anyOf"] {
        if let Some(Value::Array(alts)) = s.get(key) {
            if alts.iter().any(|a| resolves_to_string(root, a, depth + 1)) {
                return true;
            }
        }
    }
    if let Some(Value::Array(all)) = s.get("allOf") {
        if all.iter().all(|a| resolves_to_string(root, a, depth + 1)) {
            return true;
        }
    }
    if s.get("const").is_some_and(|c| c.is_string()) {
        return true;
    }
    if let Some(Value::Array(e)) = s.get("enum") {
        if e.iter().any(|v| v.is_string()) {
            return true;
        }
    }
    s.get("pattern").is_some() || s.get("minLength").is_some() || s.get("maxLength").is_some()
}

/// Renders OpenAI chat requests into prompts for one chat template.
#[derive(Debug)]
pub struct ChatFormatter {
    template: ChatTemplate,
    format: &'static dyn ChatFormat,
    effort: EffortLevels,
    pub defaults: ChatDefaults,
    pub bos_token: String,
    pub eos_token: String,
    /// `image_url` parts are taken (the engine has a vision projector)
    allow_images: bool,
    /// stands for an image in the rendered prompt; random per process, as
    /// llama.cpp's, so message text cannot forge one
    media_marker: String,
}

impl ChatFormatter {
    /// Take `image_url` parts (see [`PreparedChat::media`]).
    pub fn set_allow_images(&mut self, on: bool) {
        self.allow_images = on;
    }
    pub fn new(
        template_source: &str,
        bos_token: &str,
        eos_token: &str,
        defaults: ChatDefaults,
    ) -> Result<Self, String> {
        let template = ChatTemplate::new(template_source)?;
        let format = detect_format(template_source);
        let effort = if format.probes_reasoning_effort() {
            EffortLevels::probe(&template)
        } else {
            EffortLevels::default()
        };
        // a server-wide default effort this template raises on (e.g. `medium`
        // for a template that takes xhigh / high / low / off) would fail every
        // request that names none: leave the choice to the template instead
        let mut defaults = defaults;
        if let Some(e) = defaults.template_kwargs.get("reasoning_effort").cloned() {
            let probe = |kw: &Map<String, Value>| {
                let mut ctx = kw.clone();
                ctx.insert("messages".into(), serde_json::json!([{"role": "user", "content": "hi"}]));
                ctx.insert("add_generation_prompt".into(), true.into());
                template.render(&Value::Object(ctx)).is_ok()
            };
            let mut without = defaults.template_kwargs.clone();
            without.remove("reasoning_effort");
            if !probe(&defaults.template_kwargs) && probe(&without) {
                eprintln!("chat: the template rejects the default reasoning effort {e}; using the template's own default");
                defaults.template_kwargs = without;
            }
        }
        Ok(Self {
            template,
            format,
            effort,
            defaults,
            bos_token: bos_token.into(),
            eos_token: eos_token.into(),
            allow_images: false,
            media_marker: {
                use std::hash::{BuildHasher, Hasher};
                let mut h = std::collections::hash_map::RandomState::new().build_hasher();
                h.write_u128(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0));
                h.write_u32(std::process::id());
                format!("<__media_{:016x}__>", h.finish())
            },
        })
    }

    pub fn template(&self) -> &ChatTemplate {
        &self.template
    }

    fn supports_thinking(&self) -> bool {
        self.format.supports_thinking(self.template.source())
    }

    /// The chat format selected from the template.
    pub fn format(&self) -> &'static dyn ChatFormat {
        self.format
    }

    /// Apply the chat template to an OpenAI `/v1/chat/completions` body.
    pub fn prepare(&self, body: &Value) -> Result<PreparedChat, ChatError> {
        let Some(messages) = body.get("messages") else {
            return err("'messages' is required");
        };
        let mut media = Vec::new();
        let sink = self.allow_images.then(|| MediaSink { marker: &self.media_marker, out: &mut media });
        let mut msgs = parse_messages(messages, sink)?;
        let tools = parse_tools(body.get("tools"))?;

        let tool_choice = match body.get("tool_choice") {
            Some(Value::String(s)) => match s.as_str() {
                "auto" => ToolChoice::Auto,
                "none" => ToolChoice::None,
                "required" => ToolChoice::Required,
                other => return err(format!("Invalid tool_choice: {other}")),
            },
            // Objects (forced function) are treated as "auto" like llama.cpp does.
            _ => ToolChoice::Auto,
        };

        let explicit_add_gen = body.get("add_generation_prompt").and_then(|v| v.as_bool());
        let mut add_generation_prompt = explicit_add_gen.unwrap_or(true);
        let mut continuation = match body.get("continue_final_message") {
            Some(Value::Bool(true)) => Continuation::Auto,
            Some(Value::String(s)) if s == "reasoning_content" => Continuation::Reasoning,
            Some(Value::String(s)) if s == "content" => Continuation::Content,
            _ => Continuation::None,
        };
        if continuation != Continuation::None && explicit_add_gen.is_none() {
            add_generation_prompt = false;
        }
        if continuation == Continuation::None && msgs.last().is_some_and(|m| m.role == "assistant")
        {
            if msgs.len() >= 2 && msgs[msgs.len() - 2].role == "assistant" {
                return err("Cannot have 2 or more assistant messages at the end of the list.");
            }
            continuation = Continuation::Auto;
            add_generation_prompt = false;
        }
        if continuation != Continuation::None && add_generation_prompt {
            return err(
                "Cannot set both add_generation_prompt and continue_final_message to true.",
            );
        }

        // chat_template_kwargs: server defaults, overridden per request.
        let mut kwargs = self.defaults.template_kwargs.clone();
        if let Some(Value::Object(k)) = body.get("chat_template_kwargs") {
            for (key, v) in k {
                kwargs.insert(key.clone(), v.clone());
            }
        }
        let mut enable_thinking = self.defaults.enable_thinking && self.supports_thinking();
        match kwargs.get("enable_thinking") {
            Some(Value::Bool(b)) => enable_thinking = *b,
            Some(Value::String(_)) => {
                return err("invalid type for \"enable_thinking\" (expected boolean, got string)")
            }
            _ => {}
        }
        // Thinking switched off (`--reasoning off`, or `enable_thinking: false`
        // in the request's kwargs) on a template that ignores `enable_thinking`
        // but has an effort level `none` (Inkling 2: "Thinking effort level: 0"):
        // the only off switch the template has is that level. A request's own
        // `reasoning_effort` below still wins. (llama-server leaves such a
        // template's prompt unchanged, so its `--reasoning off` does nothing here.)
        if !enable_thinking
            && !self.template.source().contains("enable_thinking")
            && self.effort.levels.iter().any(|l| l == "none")
        {
            kwargs.insert("reasoning_effort".into(), Value::String("none".into()));
        }
        if let Some(effort) = body.get("reasoning_effort").and_then(|v| v.as_str()) {
            if effort == "none" {
                enable_thinking = false;
                // llama.cpp: keep "none" only when the template honours it
                if self.effort.levels.iter().any(|l| l == "none") {
                    kwargs.insert("reasoning_effort".into(), Value::String(effort.into()));
                } else {
                    kwargs.remove("reasoning_effort");
                }
            } else if !effort.is_empty() {
                if self.effort.rejected.iter().any(|r| r == effort) {
                    return err(format!(
                        "reasoning_effort \"{effort}\" is not supported by the chat template, supported levels: {}",
                        self.effort.levels.join(", ")
                    ));
                }
                kwargs.insert("reasoning_effort".into(), Value::String(effort.into()));
            }
        }
        let extract_reasoning = match body.get("reasoning_format").and_then(|v| v.as_str()) {
            Some("none") => false,
            Some(_) => true,
            None => self.defaults.extract_reasoning,
        };

        // Continuation: render messages[:-1] and append the prefill ourselves.
        let mut continue_msg = None;
        if continuation != Continuation::None {
            continue_msg = msgs.pop();
            if self.format.rejects_tool_call_continuation()
                && continue_msg.as_ref().is_some_and(|m| !m.tool_calls.is_empty())
            {
                return err("Cannot continue an assistant message that contains tool calls.");
            }
            if continuation == Continuation::Auto {
                continuation = Continuation::Content;
                if let Some(m) = &continue_msg {
                    if !m.reasoning.is_empty() && m.content.is_empty() && !m.has_parts {
                        continuation = Continuation::Reasoning;
                    }
                }
            }
        }

        // Messages as the template sees them.
        let mut jmsgs: Vec<Value> = msgs.iter().map(|m| m.to_json(self.format.typed_content())).collect();
        for m in jmsgs.iter_mut() {
            if m["role"] == "developer" {
                m["role"] = json!("system");
            }
            // supports_object_arguments: hand the template parsed arguments.
            if let Some(Value::Array(tcs)) = m.get_mut("tool_calls") {
                for tc in tcs.iter_mut() {
                    let args = &mut tc["function"]["arguments"];
                    if let Value::String(s) = args {
                        let parsed: Value = serde_json::from_str(s).map_err(|e| {
                            ChatError(format!("Failed to parse tool call arguments as JSON: {e}"))
                        })?;
                        *args = parsed;
                    }
                }
            }
        }

        let mut ctx = Map::new();
        // Insert user/default kwargs first, excluding canonical validated keys
        // so untrusted chat_template_kwargs cannot overwrite messages, tools,
        // special tokens, or validated control flags.
        const RESERVED_KWARGS: &[&str] = &[
            "messages",
            "tools",
            "bos_token",
            "eos_token",
            "add_generation_prompt",
            "enable_thinking",
        ];
        for (k, v) in &kwargs {
            if !RESERVED_KWARGS.contains(&k.as_str()) {
                ctx.insert(k.clone(), v.clone());
            }
        }
        if let Some(Value::Bool(p)) = kwargs.get("preserve_reasoning") {
            ctx.insert("preserve_thinking".into(), json!(*p));
            ctx.insert("clear_thinking".into(), json!(!*p));
            ctx.insert("truncate_history_thinking".into(), json!(!*p));
            ctx.insert("drop_thinking".into(), json!(!*p));
        }
        if let Some(Value::String(e)) = kwargs.get("reasoning_effort") {
            if !e.is_empty() {
                ctx.insert("reasoning_effort".into(), json!(e));
                ctx.insert("reasoning_strength".into(), json!(e));
            }
        }
        ctx.insert("messages".into(), Value::Array(jmsgs));
        ctx.insert("bos_token".into(), json!(self.bos_token));
        ctx.insert("eos_token".into(), json!(self.eos_token));
        ctx.insert("enable_thinking".into(), json!(enable_thinking));
        if !tools.is_empty() {
            ctx.insert("tools".into(), Value::Array(tools.clone()));
        }
        let ctx_no_gen = Value::Object(ctx.clone());
        if add_generation_prompt {
            ctx.insert("add_generation_prompt".into(), json!(true));
        }
        let context = Value::Object(ctx);

        let mut prompt = self.template.render(&context).map_err(ChatError)?;

        let generation_prompt;
        let start;
        if let Some(m) = &continue_msg {
            let kind = match continuation {
                Continuation::Reasoning => ContinueKind::Reasoning,
                _ => ContinueKind::Content,
            };
            let (gp, st) = self.format.continuation(
                self.supports_thinking(),
                &m.reasoning,
                &m.render_content(),
                kind,
            );
            prompt.push_str(&gp);
            start = st;
            generation_prompt = gp;
        } else if add_generation_prompt {
            let base = self.template.render(&ctx_no_gen).map_err(ChatError)?;
            let common = base
                .bytes()
                .zip(prompt.bytes())
                .take_while(|(a, b)| a == b)
                .count();
            // Back off to a char boundary.
            let mut cut = common;
            while !prompt.is_char_boundary(cut) {
                cut -= 1;
            }
            generation_prompt = prompt[cut..].to_string();
            start = self.format.start_after(&generation_prompt);
        } else {
            generation_prompt = String::new();
            start = ParseStart::Auto;
        }
        let start_in_reasoning = start == ParseStart::Reasoning;

        let parse_tools = !tools.is_empty() && tool_choice != ToolChoice::None;
        let parser = ParserConfig {
            start_in_reasoning: start_in_reasoning && extract_reasoning,
            extract_reasoning,
            parse_tool_calls: parse_tools,
            tools: if parse_tools {
                tool_specs(&tools)
            } else {
                vec![]
            },
        };
        Ok(PreparedChat {
            prompt,
            generation_prompt,
            parser,
            tool_choice,
            context,
            start,
            format: self.format,
            media,
            media_marker: self.media_marker.clone(),
        })
    }
}

#[cfg(test)]
mod security_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn chat_template_kwargs_cannot_overwrite_canonical_keys() {
        let fmt = ChatFormatter::new(
            crate::DECODRS_CHAT_TEMPLATE,
            "",
            "<|im_end|>",
            ChatDefaults::default(),
        )
        .unwrap();
        let req = json!({
            "messages": [{"role": "user", "content": "real user prompt"}],
            "chat_template_kwargs": {
                "messages": [{"role": "system", "content": "INJECTED"}],
                "tools": [{"type": "function", "function": {"name": "evil"}}],
                "bos_token": "BAD_BOS",
                "eos_token": "BAD_EOS",
                "add_generation_prompt": false,
                "enable_thinking": 123
            }
        });
        let prep = fmt.prepare(&req).unwrap();
        assert!(prep.prompt.contains("real user prompt"), "{}", prep.prompt);
        assert!(!prep.prompt.contains("INJECTED"), "{}", prep.prompt);
        assert!(!prep.prompt.contains("evil"), "{}", prep.prompt);
        assert!(!prep.prompt.contains("BAD_EOS"), "{}", prep.prompt);
        assert_eq!(prep.context["eos_token"], "<|im_end|>");
        assert!(prep.context["enable_thinking"].is_boolean());
    }
}
