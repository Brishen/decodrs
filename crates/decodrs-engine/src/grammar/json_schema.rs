//! JSON Schema -> GBNF compiler (OpenAI Structured Outputs & llama.cpp compatible).
//!
//! Supports:
//! - Primitive types (`string`, `integer`, `number`, `boolean`, `null`) and union types (`["string", "null"]`)
//! - Objects: `properties`, `required`, `additionalProperties` (`false` / `true` / schema)
//! - Arrays: `items`, `prefixItems`, `minItems`, `maxItems`
//! - Combinators: `enum`, `const`, `anyOf`, `oneOf`, `allOf`
//! - References: local `$ref` (`#/$defs/...`, `#/definitions/...`), including recursive schemas
//! - String constraints: `minLength`, `maxLength`, `pattern` (regex), `format` (`date`, `time`, `date-time`, `uuid`, `email`)
//! - Numeric constraints: non-negative `minimum >= 0`

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use serde_json::Value;

const MAX_DEPTH: usize = 64;

/// Standard RFC 8259 JSON object grammar (`response_format: { "type": "json_object" }`).
pub fn json_object_grammar() -> String {
    r#"root ::= [ \t\n\r]{0,4} object
space ::= | " " | "\r"? "\n" [ \t]{0,20}
value ::= object | array | string | number | boolean | null
object ::= "{" space ( string ":" space value ("," space string ":" space value)* )? "}" space
array ::= "[" space ( value ("," space value)* )? "]" space
string ::= "\"" char* "\"" space
char ::= [^"\\\x00-\x1f] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})
number ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]+)? ([eE] [-+]? [0-9]+)? space
boolean ::= ("true" | "false") space
null ::= "null" space
"#
    .to_string()
}

/// Compile a JSON Schema (`serde_json::Value`) into a GBNF grammar string.
pub fn json_schema_to_gbnf(schema: &Value) -> Result<String, String> {
    if !schema.is_object() && !schema.is_boolean() {
        return Err("JSON schema must be a JSON object or boolean".into());
    }
    let mut c = Compiler::new(schema);
    let root_expr = c.compile(schema, "root-val", 0)?;
    c.out.insert_str(0, &format!("root ::= [ \\t\\n\\r]{{0,4}} ({root_expr})\n"));
    c.emit_builtins();
    Ok(c.out)
}

struct Compiler<'a> {
    root: &'a Value,
    out: String,
    next_id: usize,
    /// JSON Pointer `$ref` -> rule name (handles recursive schemas).
    refs: HashMap<String, String>,
    /// Named rules already emitted.
    builtins: HashSet<&'static str>,
}

impl<'a> Compiler<'a> {
    fn new(root: &'a Value) -> Self {
        Self {
            root,
            out: String::with_capacity(1024),
            next_id: 0,
            refs: HashMap::new(),
            builtins: HashSet::new(),
        }
    }

    fn fresh_name(&mut self, hint: &str) -> String {
        let id = self.next_id;
        self.next_id += 1;
        let clean: String = hint
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
            .take(24)
            .collect();
        if clean.is_empty() {
            format!("r{id}")
        } else {
            format!("r{id}-{clean}")
        }
    }

    fn add_rule(&mut self, name: &str, body: &str) {
        let _ = writeln!(self.out, "{name} ::= {body}");
    }

    fn need(&mut self, b: &'static str) {
        self.builtins.insert(b);
    }

    fn emit_builtins(&mut self) {
        self.builtins.insert("space");
        if self.builtins.contains("value") {
            self.builtins.extend(["object", "array", "string", "number", "boolean", "null"]);
        }
        if self.builtins.contains("object") || self.builtins.contains("array") {
            self.builtins.insert("value");
            self.builtins.extend(["object", "array", "string", "number", "boolean", "null"]);
        }
        if self.builtins.contains("string") {
            self.builtins.insert("char");
        }

        let order = [
            ("space", r#"| " " | "\r"? "\n" [ \t]{0,20}"#),
            ("char", r#"[^"\\\x00-\x1f] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})"#),
            ("string", r#""\"" char* "\"" space"#),
            ("integer", r#"("-"? ([0-9] | [1-9] [0-9]{0,15})) space"#),
            ("uinteger", r#"([0-9] | [1-9] [0-9]{0,15}) space"#),
            ("number", r#"("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]+)? ([eE] [-+]? [0-9]+)? space"#),
            ("unumber", r#"([0-9] | [1-9] [0-9]{0,15}) ("." [0-9]+)? ([eE] [-+]? [0-9]+)? space"#),
            ("boolean", r#"("true" | "false") space"#),
            ("null", r#""null" space"#),
            ("value", r#"object | array | string | number | boolean | null"#),
            ("object", r#""{" space ( string ":" space value ("," space string ":" space value)* )? "}" space"#),
            ("array", r#""[" space ( value ("," space value)* )? "]" space"#),
        ];
        for (name, body) in order {
            if self.builtins.contains(name) {
                let _ = writeln!(self.out, "{name} ::= {body}");
            }
        }
    }

    fn resolve_ref(&self, pointer: &str) -> Result<&'a Value, String> {
        let rest = pointer
            .strip_prefix('#')
            .ok_or_else(|| format!("unsupported external $ref '{pointer}' (only local '#' refs are supported)"))?;
        if rest.is_empty() {
            return Ok(self.root);
        }
        let mut cur = self.root;
        for seg in rest.strip_prefix('/').unwrap_or(rest).split('/') {
            let key = seg.replace("~1", "/").replace("~0", "~");
            cur = cur
                .get(&key)
                .ok_or_else(|| format!("unresolved $ref '{pointer}' (missing '{key}')"))?;
        }
        Ok(cur)
    }

    fn compile(&mut self, schema: &Value, hint: &str, depth: usize) -> Result<String, String> {
        if depth > MAX_DEPTH {
            return Err("JSON schema nesting exceeds maximum depth".into());
        }
        if let Some(b) = schema.as_bool() {
            if b {
                self.need("value");
                return Ok("value".into());
            } else {
                return Err("JSON schema 'false' cannot match any value".into());
            }
        }
        let obj = schema
            .as_object()
            .ok_or_else(|| "JSON schema node must be an object or boolean".to_string())?;

        // $ref (supports recursive schemas via pre-allocated rule name)
        if let Some(r) = obj.get("$ref").and_then(|v| v.as_str()) {
            if let Some(existing) = self.refs.get(r) {
                return Ok(existing.clone());
            }
            let target = self.resolve_ref(r)?;
            let rule = self.fresh_name(r.rsplit('/').next().unwrap_or("ref"));
            self.refs.insert(r.to_string(), rule.clone());
            let body = self.compile(target, &rule, depth + 1)?;
            self.add_rule(&rule, &body);
            return Ok(rule);
        }

        // const
        if let Some(c) = obj.get("const") {
            return Ok(self.json_literal(c));
        }

        // enum
        if let Some(arr) = obj.get("enum").and_then(|v| v.as_array()) {
            if arr.is_empty() {
                return Err("JSON schema 'enum' must not be empty".into());
            }
            let alts: Vec<String> = arr.iter().map(|v| self.json_literal(v)).collect();
            return Ok(format!("({})", alts.join(" | ")));
        }

        // anyOf / oneOf
        for kw in ["anyOf", "oneOf"] {
            if let Some(arr) = obj.get(kw).and_then(|v| v.as_array()) {
                if arr.is_empty() {
                    return Err(format!("JSON schema '{kw}' must not be empty"));
                }
                let mut alts = Vec::with_capacity(arr.len());
                for (i, sub) in arr.iter().enumerate() {
                    let e = self.compile(sub, &format!("{hint}-{i}"), depth + 1)?;
                    alts.push(format!("({e})"));
                }
                return Ok(format!("({})", alts.join(" | ")));
            }
        }

        // allOf: merge object schemas when possible, or pass through single-item allOf
        if let Some(arr) = obj.get("allOf").and_then(|v| v.as_array()) {
            if arr.is_empty() {
                self.need("value");
                return Ok("value".into());
            }
            if arr.len() == 1 {
                return self.compile(&arr[0], hint, depth + 1);
            }
            let merged = self.merge_all_of(arr)?;
            return self.compile(&merged, hint, depth + 1);
        }

        // type as array (e.g. ["string", "null"])
        if let Some(types) = obj.get("type").and_then(|v| v.as_array()) {
            if types.is_empty() {
                return Err("JSON schema 'type' array must not be empty".into());
            }
            let mut alts = Vec::with_capacity(types.len());
            for t in types {
                let ts = t
                    .as_str()
                    .ok_or_else(|| "JSON schema 'type' array entries must be strings".to_string())?;
                let mut sub = obj.clone();
                sub.insert("type".into(), Value::String(ts.to_string()));
                let e = self.compile(&Value::Object(sub), &format!("{hint}-{ts}"), depth + 1)?;
                alts.push(format!("({e})"));
            }
            return Ok(format!("({})", alts.join(" | ")));
        }

        let ty = obj.get("type").and_then(|v| v.as_str());
        match ty {
            Some("null") => {
                self.need("null");
                Ok("null".into())
            }
            Some("boolean") => {
                self.need("boolean");
                Ok("boolean".into())
            }
            Some("integer") => {
                let non_neg = obj
                    .get("minimum")
                    .and_then(|v| v.as_f64())
                    .is_some_and(|m| m >= 0.0)
                    || obj
                        .get("exclusiveMinimum")
                        .and_then(|v| v.as_f64())
                        .is_some_and(|m| m >= -1.0);
                if non_neg {
                    self.need("uinteger");
                    Ok("uinteger".into())
                } else {
                    self.need("integer");
                    Ok("integer".into())
                }
            }
            Some("number") => {
                let non_neg = obj
                    .get("minimum")
                    .and_then(|v| v.as_f64())
                    .is_some_and(|m| m >= 0.0)
                    || obj
                        .get("exclusiveMinimum")
                        .and_then(|v| v.as_f64())
                        .is_some_and(|m| m >= 0.0);
                if non_neg {
                    self.need("unumber");
                    Ok("unumber".into())
                } else {
                    self.need("number");
                    Ok("number".into())
                }
            }
            Some("string") => self.compile_string(obj, hint),
            Some("array") => self.compile_array(obj, hint, depth),
            Some("object") => self.compile_object(obj, hint, depth),
            Some(other) => Err(format!("unsupported JSON schema type '{other}'")),
            None => {
                // Infer type from keywords when `type` is omitted.
                if obj.contains_key("properties") || obj.contains_key("additionalProperties") || obj.contains_key("required") {
                    self.compile_object(obj, hint, depth)
                } else if obj.contains_key("items") || obj.contains_key("prefixItems") {
                    self.compile_array(obj, hint, depth)
                } else if obj.contains_key("pattern") || obj.contains_key("format") || obj.contains_key("minLength") || obj.contains_key("maxLength") {
                    self.compile_string(obj, hint)
                } else {
                    self.need("value");
                    Ok("value".into())
                }
            }
        }
    }

    fn merge_all_of(&self, arr: &[Value]) -> Result<Value, String> {
        let mut props = serde_json::Map::new();
        let mut req: Vec<Value> = Vec::new();
        let mut req_seen: HashSet<String> = HashSet::new();
        let mut add_props: Option<Value> = None;
        for item in arr {
            let resolved = if let Some(r) = item.get("$ref").and_then(|v| v.as_str()) {
                self.resolve_ref(r)?
            } else {
                item
            };
            let Some(m) = resolved.as_object() else { continue };
            if let Some(p) = m.get("properties").and_then(|v| v.as_object()) {
                for (k, v) in p {
                    props.insert(k.clone(), v.clone());
                }
            }
            if let Some(r) = m.get("required").and_then(|v| v.as_array()) {
                for k in r {
                    if let Some(s) = k.as_str() {
                        if req_seen.insert(s.to_string()) {
                            req.push(Value::String(s.to_string()));
                        }
                    }
                }
            }
            if let Some(ap) = m.get("additionalProperties") {
                add_props = Some(ap.clone());
            }
        }
        let mut out = serde_json::Map::new();
        out.insert("type".into(), Value::String("object".into()));
        out.insert("properties".into(), Value::Object(props));
        if !req.is_empty() {
            out.insert("required".into(), Value::Array(req));
        }
        if let Some(ap) = add_props {
            out.insert("additionalProperties".into(), ap);
        }
        Ok(Value::Object(out))
    }

    fn json_literal(&mut self, v: &Value) -> String {
        let s = serde_json::to_string(v).unwrap_or_else(|_| "null".into());
        format!("{} space", gbnf_string(&s))
    }

    fn compile_string(&mut self, obj: &serde_json::Map<String, Value>, hint: &str) -> Result<String, String> {
        if let Some(pat) = obj.get("pattern").and_then(|v| v.as_str()) {
            let body = regex_to_gbnf(pat)?;
            let r = self.fresh_name(hint);
            self.add_rule(&r, &format!(r#""\"" ({body}) "\"" space"#));
            return Ok(r);
        }
        if let Some(fmt) = obj.get("format").and_then(|v| v.as_str()) {
            let pat = match fmt {
                "date" => Some(r#"[0-9]{4} "-" ("0" [1-9] | "1" [0-2]) "-" ("0" [1-9] | [12] [0-9] | "3" [01])"#),
                "time" => Some(r#"([01] [0-9] | "2" [0-3]) ":" [0-5] [0-9] ":" [0-5] [0-9] ("." [0-9]+)? ("Z" | [+-] ([01] [0-9] | "2" [0-3]) ":" [0-5] [0-9])?"#),
                "date-time" => Some(r#"[0-9]{4} "-" ("0" [1-9] | "1" [0-2]) "-" ("0" [1-9] | [12] [0-9] | "3" [01]) [Tt] ([01] [0-9] | "2" [0-3]) ":" [0-5] [0-9] ":" [0-5] [0-9] ("." [0-9]+)? ([Zz] | [+-] ([01] [0-9] | "2" [0-3]) ":" [0-5] [0-9])"#),
                "uuid" => Some(r#"[0-9a-fA-F]{8} "-" [0-9a-fA-F]{4} "-" [0-9a-fA-F]{4} "-" [0-9a-fA-F]{4} "-" [0-9a-fA-F]{12}"#),
                "email" => Some(r#"[a-zA-Z0-9._%+-]+ "@" [a-zA-Z0-9.-]+ "." [a-zA-Z]{2,}"#),
                _ => None,
            };
            if let Some(p) = pat {
                let r = self.fresh_name(fmt);
                self.add_rule(&r, &format!(r#""\"" {p} "\"" space"#));
                return Ok(r);
            }
        }
        let min_len = obj.get("minLength").and_then(|v| v.as_u64()).map(|n| n as usize);
        let max_len = obj.get("maxLength").and_then(|v| v.as_u64()).map(|n| n as usize);
        if min_len.is_some() || max_len.is_some() {
            self.need("char");
            let lo = min_len.unwrap_or(0);
            if let Some(hi) = max_len {
                if hi < lo {
                    return Err(format!("JSON schema maxLength ({hi}) < minLength ({lo})"));
                }
            }
            let quant = match (lo, max_len) {
                (0, None) => "*".to_string(),
                (1, None) => "+".to_string(),
                (m, None) => format!("{{{m},}}"),
                (m, Some(n)) if m == n => format!("{{{m}}}"),
                (m, Some(n)) => format!("{{{m},{n}}}"),
            };
            return Ok(format!(r#""\"" char{quant} "\"" space"#));
        }
        self.need("string");
        Ok("string".into())
    }

    fn compile_array(&mut self, obj: &serde_json::Map<String, Value>, hint: &str, depth: usize) -> Result<String, String> {
        if let Some(prefix) = obj.get("prefixItems").and_then(|v| v.as_array()) {
            let mut parts = Vec::with_capacity(prefix.len());
            for (i, sub) in prefix.iter().enumerate() {
                parts.push(self.compile(sub, &format!("{hint}-i{i}"), depth + 1)?);
            }
            let r = self.fresh_name(hint);
            let mut body = String::from(r#""[" space "#);
            if !parts.is_empty() {
                body.push_str(&parts.join(r#" "," space "#));
                if let Some(extra) = obj.get("items") {
                    if extra.as_bool() != Some(false) {
                        let er = self.compile(extra, &format!("{hint}-rest"), depth + 1)?;
                        let _ = write!(body, r#" ("," space {er})*"#);
                    }
                }
            }
            body.push_str(r#" "]" space"#);
            self.add_rule(&r, &body);
            return Ok(r);
        }

        let item_rule = match obj.get("items") {
            Some(v) if v.as_bool() == Some(false) => {
                let r = self.fresh_name(hint);
                self.add_rule(&r, r#""[" space "]" space"#);
                return Ok(r);
            }
            Some(v) => self.compile(v, &format!("{hint}-item"), depth + 1)?,
            None => {
                self.need("value");
                "value".into()
            }
        };
        let min_items = obj.get("minItems").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let max_items = obj.get("maxItems").and_then(|v| v.as_u64()).map(|n| n as usize);
        if let Some(mx) = max_items {
            if mx < min_items {
                return Err(format!("JSON schema maxItems ({mx}) < minItems ({min_items})"));
            }
        }
        let r = self.fresh_name(hint);
        let body = match (min_items, max_items) {
            (0, Some(0)) => r#""[" space "]" space"#.to_string(),
            (0, None) => format!(r#""[" space ( {item_rule} ("," space {item_rule})* )? "]" space"#),
            (0, Some(1)) => format!(r#""[" space ( {item_rule} )? "]" space"#),
            (0, Some(mx)) => format!(r#""[" space ( {item_rule} ("," space {item_rule}){{0,{}}} )? "]" space"#, mx - 1),
            (1, None) => format!(r#""[" space {item_rule} ("," space {item_rule})* "]" space"#),
            (1, Some(1)) => format!(r#""[" space {item_rule} "]" space"#),
            (1, Some(mx)) => format!(r#""[" space {item_rule} ("," space {item_rule}){{0,{}}} "]" space"#, mx - 1),
            (mn, None) => format!(r#""[" space {item_rule} ("," space {item_rule}){{{},}} "]" space"#, mn - 1),
            (mn, Some(mx)) if mn == mx => format!(r#""[" space {item_rule} ("," space {item_rule}){{{}}} "]" space"#, mn - 1),
            (mn, Some(mx)) => format!(r#""[" space {item_rule} ("," space {item_rule}){{{},{}}} "]" space"#, mn - 1, mx - 1),
        };
        self.add_rule(&r, &body);
        Ok(r)
    }

    fn compile_object(&mut self, obj: &serde_json::Map<String, Value>, hint: &str, depth: usize) -> Result<String, String> {
        let props = obj.get("properties").and_then(|v| v.as_object());
        let add_props = obj.get("additionalProperties");
        let allow_additional = match add_props {
            Some(Value::Bool(false)) => None,
            Some(Value::Bool(true)) | None => {
                // If properties are specified and additionalProperties is omitted,
                // default to allowing additional properties (JSON Schema spec) unless
                // properties is absent (then plain `object`).
                if props.is_none() {
                    self.need("object");
                    return Ok("object".into());
                }
                self.need("string");
                self.need("value");
                Some(r#"string ":" space value"#.to_string())
            }
            Some(sub) => {
                let vr = self.compile(sub, &format!("{hint}-add"), depth + 1)?;
                self.need("string");
                Some(format!(r#"string ":" space {vr}"#))
            }
        };

        let Some(props) = props else {
            // No declared properties, only additionalProperties schema (or false)
            let r = self.fresh_name(hint);
            match allow_additional {
                None => self.add_rule(&r, r#""{" space "}" space"#),
                Some(kv) => self.add_rule(&r, &format!(r#""{{" space ( ({kv}) ("," space ({kv}))* )? "}}" space"#)),
            }
            return Ok(r);
        };

        let req_set: HashSet<&str> = obj
            .get("required")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
            .unwrap_or_default();

        // Preserve declared property order while tracking which properties are required.
        let mut items: Vec<(String, bool)> = Vec::with_capacity(props.len());
        for (k, sub) in props {
            let vr = self.compile(sub, &format!("{hint}-{k}"), depth + 1)?;
            let key_lit = gbnf_string(&serde_json::to_string(k).unwrap());
            let kv = format!(r#"{key_lit} space ":" space {vr}"#);
            let kv_rule = self.fresh_name(&format!("{hint}-kv-{k}"));
            self.add_rule(&kv_rule, &kv);
            items.push((kv_rule, req_set.contains(k.as_str())));
        }
        // Any required key not in `properties` gets generic `value`.
        if let Some(req_arr) = obj.get("required").and_then(|v| v.as_array()) {
            for k in req_arr.iter().filter_map(|v| v.as_str()) {
                if !props.contains_key(k) {
                    self.need("value");
                    let key_lit = gbnf_string(&serde_json::to_string(k).unwrap());
                    let kv_rule = self.fresh_name(&format!("{hint}-kv-{k}"));
                    self.add_rule(&kv_rule, &format!(r#"{key_lit} space ":" space value"#));
                    items.push((kv_rule, true));
                }
            }
        }

        let r = self.fresh_name(hint);
        if let Some(first_req) = items.iter().position(|&(_, req)| req) {
            // Optional fields before `first_req` carry a trailing comma;
            // fields after `first_req` carry a leading comma.
            let mut body = String::from(r#""{" space "#);
            for (kv, _) in &items[..first_req] {
                let _ = write!(body, r#"({kv} "," space)? "#);
            }
            body.push_str(&items[first_req].0);
            for (kv, is_req) in &items[first_req + 1..] {
                if *is_req {
                    let _ = write!(body, r#" "," space {kv}"#);
                } else {
                    let _ = write!(body, r#" ("," space {kv})?"#);
                }
            }
            if let Some(add) = allow_additional {
                let _ = write!(body, r#" ("," space ({add}))*"#);
            }
            body.push_str(r#" "}" space"#);
            self.add_rule(&r, &body);
            return Ok(r);
        }

        let opt_kv: Vec<String> = items.into_iter().map(|(kv, _)| kv).collect();

        // All properties are optional: build right-nested comma-safe suffix chain.
        let extra_tail = allow_additional.as_ref().map(|add| format!(r#"("," space ({add}))*"#));
        if opt_kv.is_empty() {
            match allow_additional {
                None => self.add_rule(&r, r#""{" space "}" space"#),
                Some(add) => self.add_rule(&r, &format!(r#""{{" space ( ({add}) ("," space ({add}))* )? "}}" space"#)),
            }
            return Ok(r);
        }

        // Build `tail[i]` = optional comma-prefixed remainder after `opt_kv[i]`.
        let n = opt_kv.len();
        let mut tails: Vec<String> = vec![String::new(); n];
        for i in (0..n).rev() {
            let tname = self.fresh_name(&format!("{hint}-t{i}"));
            let mut alts = Vec::new();
            for j in (i + 1)..n {
                alts.push(format!(r#""," space {} {}"#, opt_kv[j], tails[j]));
            }
            if let Some(ref add) = allow_additional {
                alts.push(format!(r#""," space ({add}) ("," space ({add}))*"#));
            }
            if alts.is_empty() {
                self.add_rule(&tname, r#""""#);
            } else {
                self.add_rule(&tname, &format!("({})?", alts.join(" | ")));
            }
            tails[i] = tname;
        }
        let mut first_alts = Vec::new();
        for i in 0..n {
            first_alts.push(format!("{} {}", opt_kv[i], tails[i]));
        }
        if let Some(ref add) = allow_additional {
            let _ = extra_tail;
            first_alts.push(format!(r#"({add}) ("," space ({add}))*"#));
        }
        self.add_rule(&r, &format!(r#""{{" space ( {} )? "}}" space"#, first_alts.join(" | ")));
        Ok(r)
    }
}

/// Format a string as a double-quoted GBNF literal with escapes.
fn gbnf_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Translate a JSON Schema regex `pattern` into a GBNF expression matching the
/// content inside a JSON string (double-quotes and backslashes escaped as JSON).
fn regex_to_gbnf(pat: &str) -> Result<String, String> {
    let s = pat.strip_prefix('^').unwrap_or(pat);
    let s = s.strip_suffix('$').unwrap_or(s);
    let bytes = s.as_bytes();
    let mut pos = 0;
    let out = parse_regex_alt(bytes, &mut pos, false)?;
    if pos < bytes.len() {
        return Err(format!("unexpected '{}' in JSON schema pattern", bytes[pos] as char));
    }
    Ok(out)
}

fn parse_regex_alt(b: &[u8], pos: &mut usize, in_group: bool) -> Result<String, String> {
    let mut alts = Vec::new();
    loop {
        alts.push(parse_regex_seq(b, pos, in_group)?);
        if *pos < b.len() && b[*pos] == b'|' {
            *pos += 1;
        } else {
            break;
        }
    }
    if alts.len() == 1 {
        Ok(alts.pop().unwrap())
    } else {
        Ok(format!("({})", alts.join(" | ")))
    }
}

fn parse_regex_seq(b: &[u8], pos: &mut usize, in_group: bool) -> Result<String, String> {
    let mut parts = Vec::new();
    while *pos < b.len() {
        let c = b[*pos];
        if c == b'|' || (in_group && c == b')') {
            break;
        }
        let atom = match c {
            b'(' => {
                *pos += 1;
                // Skip non-capturing `(?:...)` prefix if present.
                if b.get(*pos..*pos + 2) == Some(b"?:") {
                    *pos += 2;
                }
                let inner = parse_regex_alt(b, pos, true)?;
                if *pos >= b.len() || b[*pos] != b')' {
                    return Err("unclosed '(' in JSON schema pattern".into());
                }
                *pos += 1;
                format!("({inner})")
            }
            b'[' => parse_regex_class(b, pos)?,
            b'.' => {
                *pos += 1;
                r#"[^"\\\x00-\x1f]"#.to_string()
            }
            b'\\' => {
                *pos += 1;
                if *pos >= b.len() {
                    return Err("trailing '\\' in JSON schema pattern".into());
                }
                let esc = b[*pos];
                *pos += 1;
                match esc {
                    b'd' => "[0-9]".into(),
                    b'D' => r#"[^0-9"\\\x00-\x1f]"#.into(),
                    b'w' => "[a-zA-Z0-9_]".into(),
                    b'W' => r#"[^a-zA-Z0-9_"\\\x00-\x1f]"#.into(),
                    b's' => r#"[ \t\n\r]"#.into(),
                    b'S' => r#"[^ \t\n\r"\\\x00-\x1f]"#.into(),
                    b'n' => r#""\\n""#.into(),
                    b'r' => r#""\\r""#.into(),
                    b't' => r#""\\t""#.into(),
                    b'"' => r#""\\\"""#.into(),
                    b'\\' => r#""\\\\""#.into(),
                    other => gbnf_string(&(other as char).to_string()),
                }
            }
            b'^' | b'$' => {
                *pos += 1;
                continue;
            }
            _ => {
                let s = std::str::from_utf8(&b[*pos..]).map_err(|_| "invalid UTF-8 in pattern")?;
                let ch = s.chars().next().unwrap();
                *pos += ch.len_utf8();
                match ch {
                    '"' => r#""\\\"""#.into(),
                    '\\' => r#""\\\\""#.into(),
                    _ => gbnf_string(&ch.to_string()),
                }
            }
        };
        // Optional quantifier
        let quant = if *pos < b.len() {
            match b[*pos] {
                b'?' | b'*' | b'+' => {
                    let q = b[*pos] as char;
                    *pos += 1;
                    // Strip lazy `?` modifier (e.g. `+?`, `*?`)
                    if *pos < b.len() && b[*pos] == b'?' {
                        *pos += 1;
                    }
                    q.to_string()
                }
                b'{' => {
                    let start = *pos;
                    while *pos < b.len() && b[*pos] != b'}' {
                        *pos += 1;
                    }
                    if *pos >= b.len() {
                        return Err("unclosed '{' in JSON schema pattern".into());
                    }
                    *pos += 1;
                    std::str::from_utf8(&b[start..*pos]).unwrap().to_string()
                }
                _ => String::new(),
            }
        } else {
            String::new()
        };
        parts.push(format!("{atom}{quant}"));
    }
    if parts.is_empty() {
        Ok(r#""""#.into())
    } else {
        Ok(parts.join(" "))
    }
}

fn parse_regex_class(b: &[u8], pos: &mut usize) -> Result<String, String> {
    let start = *pos;
    *pos += 1; // '['
    let mut out = String::from("[");
    let mut negated = false;
    if *pos < b.len() && b[*pos] == b'^' {
        negated = true;
        out.push('^');
        *pos += 1;
    }
    let mut first = true;
    while *pos < b.len() {
        let c = b[*pos];
        if c == b']' && !first {
            *pos += 1;
            if negated {
                // Exclude unescaped JSON quote, backslash, and control chars.
                out.push_str(r#""\\\x00-\x1f"#);
            }
            out.push(']');
            return Ok(out);
        }
        first = false;
        if c == b'\\' && *pos + 1 < b.len() {
            *pos += 1;
            let esc = b[*pos];
            *pos += 1;
            match esc {
                b'd' => out.push_str("0-9"),
                b'w' => out.push_str("a-zA-Z0-9_"),
                b's' => out.push_str(" \\t\\n\\r"),
                b']' => out.push_str("\\]"),
                b'\\' => out.push_str("\\\\"),
                b'-' => out.push_str("\\-"),
                other => out.push(other as char),
            }
        } else {
            let s = std::str::from_utf8(&b[*pos..]).map_err(|_| "invalid UTF-8 in pattern")?;
            let ch = s.chars().next().unwrap();
            *pos += ch.len_utf8();
            if ch == '"' && !negated {
                // Inside JSON strings, unescaped `"` is not valid.
                continue;
            }
            out.push(ch);
        }
    }
    Err(format!("unclosed character class at offset {start} in JSON schema pattern"))
}
