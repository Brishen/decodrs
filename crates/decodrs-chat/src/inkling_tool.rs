//! Incremental reader of one Inkling tool-call block body:
//! `{"name":"NAME","args":{...}}`. The name is reported as soon as its string
//! is complete; the `args` object is streamed verbatim (the model's own
//! JSON text) until its closing brace.

use serde_json::Value;

#[derive(Debug, PartialEq, Eq)]
pub enum ToolEvent {
    Begin(String),
    Args(String),
}

#[derive(Debug)]
pub struct ToolScan {
    raw: String,
    /// Function name written between the role and content-kind markers.
    header_name: String,
    name: Option<String>,
    began: bool,
    /// Byte offset of the `args` value, once seen.
    args_start: Option<usize>,
    /// Scan position / state inside the args object.
    pos: usize,
    /// Expected closing delimiters (`b'}'` or `b']'`) for open containers.
    open: Vec<u8>,
    in_str: bool,
    esc: bool,
    args_end: Option<usize>,
    emitted: usize,
}

const ARGS_KEYS: [&str; 3] = ["args", "arguments", "parameters"];

impl ToolScan {
    pub fn new(header_name: &str) -> Self {
        Self {
            raw: String::new(),
            header_name: header_name.trim().to_string(),
            name: None,
            began: false,
            args_start: None,
            pos: 0,
            open: Vec::new(),
            in_str: false,
            esc: false,
            args_end: None,
            emitted: 0,
        }
    }

    pub fn push(&mut self, text: &str) -> Vec<ToolEvent> {
        self.raw.push_str(text);
        self.advance(false)
    }

    /// The block ended: report whatever is still owed (repairing a truncated call).
    pub fn finish(&mut self) -> Vec<ToolEvent> {
        self.advance(true)
    }

    fn advance(&mut self, last: bool) -> Vec<ToolEvent> {
        let mut ev = Vec::new();
        if self.args_start.is_none() || self.name.is_none() {
            self.locate();
        }
        if last && self.name.is_none() {
            self.name = Some(self.header_name.clone()).filter(|n| !n.is_empty());
        }
        let Some(name) = self.name.clone() else {
            return ev;
        };
        if !self.began {
            self.began = true;
            ev.push(ToolEvent::Begin(name));
        }
        let object = self.args_start.is_some_and(|s| self.raw[s..].starts_with('{'));
        if object {
            self.stream_args(last, &mut ev);
        } else if last {
            ev.push(ToolEvent::Args(self.fallback_args()));
        }
        ev
    }

    fn stream_args(&mut self, last: bool, ev: &mut Vec<ToolEvent>) {
        let start = self.args_start.unwrap_or(0);
        if self.emitted < start {
            self.emitted = start;
            self.pos = start;
        }
        let bytes = self.raw.as_bytes();
        while self.args_end.is_none() && self.pos < bytes.len() {
            let c = bytes[self.pos];
            self.pos += 1;
            if self.in_str {
                if self.esc {
                    self.esc = false;
                } else if c == b'\\' {
                    self.esc = true;
                } else if c == b'"' {
                    self.in_str = false;
                }
            } else if c == b'"' {
                self.in_str = true;
            } else if c == b'{' {
                self.open.push(b'}');
            } else if c == b'[' {
                self.open.push(b']');
            } else if c == b'}' || c == b']' {
                self.open.pop();
                if self.open.is_empty() {
                    self.args_end = Some(self.pos);
                }
            }
        }
        let upto = self.args_end.unwrap_or(self.pos);
        let mut text = self.raw[self.emitted..upto].to_string();
        self.emitted = upto;
        if last && self.args_end.is_none() {
            // truncated: close the open string and containers in LIFO order
            if self.in_str {
                if self.esc {
                    // Complete a dangling escape before closing the quote.
                    text.push('\\');
                }
                text.push('"');
            }
            for &closer in self.open.iter().rev() {
                text.push(closer as char);
            }
            self.args_end = Some(self.pos);
        }
        if !text.is_empty() {
            ev.push(ToolEvent::Args(text));
        }
    }

    /// Whole-body parse for calls that did not follow the streaming layout.
    fn fallback_args(&self) -> String {
        let Ok(v) = serde_json::from_str::<Value>(self.raw.trim()) else {
            return "{}".into();
        };
        match ARGS_KEYS.iter().find_map(|k| v.get(*k)) {
            Some(Value::String(s)) => s.clone(),
            Some(other) => other.to_string(),
            None => "{}".into(),
        }
    }

    /// Find the `name` string and the `args` value start among the top-level members.
    fn locate(&mut self) {
        let b = self.raw.as_bytes();
        let (mut i, mut depth) = (0usize, 0i32);
        let mut expect_key = false;
        while i < b.len() {
            match b[i] {
                b'{' | b'[' => {
                    depth += 1;
                    expect_key = depth == 1 && b[i] == b'{';
                }
                b'}' | b']' => depth -= 1,
                b',' => expect_key = depth == 1,
                b'"' => {
                    let Some(end) = string_end(b, i) else { return };
                    let is_key = depth == 1 && expect_key;
                    expect_key = false;
                    if !is_key {
                        i = end + 1;
                        continue;
                    }
                    let key = serde_json::from_str::<String>(&self.raw[i..=end]).unwrap_or_default();
                    let mut j = end + 1;
                    while j < b.len() && (b[j] == b' ' || b[j] == b':' || b[j] == b'\n' || b[j] == b'\t' || b[j] == b'\r') {
                        j += 1;
                    }
                    if j >= b.len() {
                        return;
                    }
                    if key == "name" && b[j] == b'"' {
                        let Some(e) = string_end(b, j) else { return };
                        self.name = serde_json::from_str::<String>(&self.raw[j..=e]).ok();
                        i = e + 1;
                        continue;
                    }
                    if ARGS_KEYS.contains(&key.as_str()) {
                        self.args_start = Some(j);
                        return;
                    }
                    i = j;
                    continue;
                }
                _ => {}
            }
            i += 1;
        }
    }
}

/// Index of the closing quote of the string starting at `start`, if present.
fn string_end(b: &[u8], start: usize) -> Option<usize> {
    let mut i = start + 1;
    while i < b.len() {
        match b[i] {
            b'\\' => i += 2,
            b'"' => return Some(i),
            _ => i += 1,
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncated_array_and_trailing_escape_produce_valid_json() {
        let mut s = ToolScan::new("demo");
        let mut evs = s.push(r#"{"name":"demo","args":{"a":[1,2,"hi\"#);
        evs.extend(s.finish());
        let args: String = evs
            .into_iter()
            .filter_map(|e| match e {
                ToolEvent::Args(t) => Some(t),
                _ => None,
            })
            .collect();
        let v: Value = serde_json::from_str(&args).unwrap_or_else(|e| panic!("invalid JSON {args:?}: {e}"));
        assert_eq!(v["a"][0], 1);
        assert_eq!(v["a"][1], 2);
        assert_eq!(v["a"][2], "hi\\");
    }
}
