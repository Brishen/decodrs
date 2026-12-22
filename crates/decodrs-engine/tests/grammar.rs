//! Comprehensive unit & integration tests for GBNF grammar parsing,
//! JSON Schema compilation, UTF-8 pushdown matching, constrained sampling,
//! and end-to-end `Session::generate` (with and without speculative drafts).

use std::sync::Arc;

use decodrs_api::{Forward, GenParams, Logits, SnapshotId, StopReason};
use decodrs_engine::grammar::{
    json_object_grammar, json_schema_to_gbnf, CompiledGrammar, GrammarMatcher, GrammarVocab,
};
use decodrs_engine::sampler::{Rng, Sampler, SamplingParams};
use decodrs_engine::{CacheConfig, Session};
use serde_json::json;

/// Helper: feed `s` byte-by-byte into a fresh `GrammarMatcher` and check whether
/// it matches cleanly and reaches an accepting EOF state.
fn matches_full(gbnf: &str, s: &str) -> bool {
    let mut m = GrammarMatcher::from_gbnf(gbnf, None).expect("valid gbnf");
    for &b in s.as_bytes() {
        if !m.accept_bytes(&[b]) {
            return false;
        }
    }
    m.can_finish()
}

/// Helper: same as `matches_full` but feeds all bytes at once (tests multi-byte path).
fn matches_full_bulk(gbnf: &str, s: &str) -> bool {
    let mut m = GrammarMatcher::from_gbnf(gbnf, None).expect("valid gbnf");
    m.accept_bytes(s.as_bytes()) && m.can_finish()
}

#[test]
fn gbnf_basics_and_quantifiers() {
    let g = r#"
        # Comment line
        root ::= "hello" [ ]+ word ("!" | "?")?
        word ::= [a-z]{2,4}
    "#;
    assert!(matches_full(g, "hello ab"));
    assert!(matches_full(g, "hello   abcd!"));
    assert!(matches_full(g, "hello xyz?"));
    assert!(!matches_full(g, "hello a"));
    assert!(!matches_full(g, "hello abcde"));
    assert!(!matches_full(g, "hello ab!!"));
    assert!(!matches_full(g, "helloab"));
}

#[test]
fn gbnf_multiline_and_escapes() {
    let g = r#"
        root ::= line "\n"
        line ::= "a\tb\"c\\"
               | [^x-z]+
    "#;
    assert!(matches_full(g, "a\tb\"c\\\n"));
    assert!(matches_full(g, "hello 123\n"));
    assert!(!matches_full(g, "xyz\n"));
    assert!(!matches_full(g, "hello")); // missing trailing \n
}

#[test]
fn gbnf_exact_and_unbounded_repeats() {
    let g = r#"root ::= [0-9]{3} "-" [a-z]{2,}"#;
    assert!(matches_full(g, "123-ab"));
    assert!(matches_full(g, "000-abcdefg"));
    assert!(!matches_full(g, "12-ab"));
    assert!(!matches_full(g, "1234-ab"));
    assert!(!matches_full(g, "123-a"));
}

#[test]
fn gbnf_recursion_right_and_left_guard() {
    // Right recursion matches arbitrarily long chains.
    let g_right = r#"
        root ::= expr
        expr ::= term ("+" expr)?
        term ::= [0-9]+
    "#;
    assert!(matches_full(g_right, "1"));
    assert!(matches_full(g_right, "12+34+56"));
    assert!(!matches_full(g_right, "+1"));
    assert!(!matches_full(g_right, "1+"));

    // Direct left recursion is safely guarded (never loops/stack-overflows).
    let g_left = r#"
        root ::= expr
        expr ::= expr "+" term | term
        term ::= [0-9]+
    "#;
    assert!(matches_full(g_left, "1"));
    assert!(!matches_full(g_left, "+1"));
}

#[test]
fn gbnf_error_cases() {
    // Missing root
    assert!(CompiledGrammar::parse("foo ::= \"a\"").is_err());
    // Undefined rule reference
    assert!(CompiledGrammar::parse("root ::= missing-rule").is_err());
    // Inverted range
    assert!(CompiledGrammar::parse("root ::= [z-a]").is_err());
    // Excessive repetition count
    assert!(CompiledGrammar::parse("root ::= \"a\"{0,9999}").is_err());
    // Empty grammar
    assert!(CompiledGrammar::parse("   # only comment").is_err());
    // Unterminated string
    assert!(CompiledGrammar::parse("root ::= \"abc").is_err());
}

#[test]
fn json_object_grammar_accepts_valid_and_rejects_invalid() {
    let g = json_object_grammar();
    assert!(matches_full(&g, "{}"));
    assert!(matches_full(&g, r#"{"a": 1, "b": [true, false, null, "hi\n\"there\""], "c": {"d": -3.14e+2}}"#));
    assert!(matches_full_bulk(&g, "  \n{\"k\": \"v\"} "));
    // Not an object
    assert!(!matches_full(&g, "[]"));
    assert!(!matches_full(&g, "\"hello\""));
    assert!(!matches_full(&g, "42"));
    // Trailing comma / invalid syntax
    assert!(!matches_full(&g, r#"{"a": 1,}"#));
    assert!(!matches_full(&g, r#"{"a": }"#));
    assert!(!matches_full(&g, r#"{"a": 1} extra"#));
}

#[test]
fn json_schema_nested_object_required_and_optional() {
    let schema = json!({
        "type": "object",
        "properties": {
            "name": { "type": "string", "minLength": 1, "maxLength": 10 },
            "age": { "type": "integer", "minimum": 0 },
            "nickname": { "type": ["string", "null"] },
            "tags": {
                "type": "array",
                "items": { "type": "string" },
                "minItems": 1,
                "maxItems": 3
            }
        },
        "required": ["name", "age"],
        "additionalProperties": false
    });
    let g = json_schema_to_gbnf(&schema).expect("compile schema");

    assert!(matches_full(&g, r#"{"name": "Ada", "age": 36}"#));
    assert!(matches_full(&g, r#"{"name": "Ada", "age": 0, "nickname": null, "tags": ["math", "code"]}"#));
    assert!(matches_full(&g, r#"{"name": "Ada", "age": 36, "tags": ["only"]}"#));

    // Missing required field
    assert!(!matches_full(&g, r#"{"name": "Ada"}"#));
    // Negative integer violates minimum: 0
    assert!(!matches_full(&g, r#"{"name": "Ada", "age": -1}"#));
    // Float violates integer
    assert!(!matches_full(&g, r#"{"name": "Ada", "age": 36.5}"#));
    // Empty name violates minLength: 1
    assert!(!matches_full(&g, r#"{"name": "", "age": 36}"#));
    // Extra property violates additionalProperties: false
    assert!(!matches_full(&g, r#"{"name": "Ada", "age": 36, "extra": 1}"#));
    // Too few / too many array items
    assert!(!matches_full(&g, r#"{"name": "Ada", "age": 36, "tags": []}"#));
    assert!(!matches_full(&g, r#"{"name": "Ada", "age": 36, "tags": ["a", "b", "c", "d"]}"#));
}

#[test]
fn json_schema_all_optional_object_comma_safety() {
    let schema = json!({
        "type": "object",
        "properties": {
            "a": { "type": "integer" },
            "b": { "type": "boolean" },
            "c": { "type": "string" }
        },
        "additionalProperties": false
    });
    let g = json_schema_to_gbnf(&schema).expect("compile schema");
    assert!(matches_full(&g, "{}"));
    assert!(matches_full(&g, r#"{"a": 1}"#));
    assert!(matches_full(&g, r#"{"b": true}"#));
    assert!(matches_full(&g, r#"{"c": "hi"}"#));
    assert!(matches_full(&g, r#"{"a": 1, "c": "hi"}"#));
    assert!(matches_full(&g, r#"{"a": 1, "b": false, "c": "hi"}"#));
    assert!(!matches_full(&g, r#"{,"a": 1}"#));
    assert!(!matches_full(&g, r#"{"a": 1,}"#));
}

#[test]
fn json_schema_enum_const_anyof_prefix_items_and_recursive_ref() {
    let schema = json!({
        "$defs": {
            "node": {
                "type": "object",
                "properties": {
                    "kind": { "const": "node" },
                    "color": { "enum": ["red", "blue", "green"] },
                    "pair": {
                        "type": "array",
                        "prefixItems": [
                            { "type": "integer" },
                            { "type": "boolean" }
                        ]
                    },
                    "next": {
                        "anyOf": [
                            { "$ref": "#/$defs/node" },
                            { "type": "null" }
                        ]
                    }
                },
                "required": ["kind", "color", "next"],
                "additionalProperties": false
            }
        },
        "$ref": "#/$defs/node"
    });
    let g = json_schema_to_gbnf(&schema).expect("compile recursive schema");
    assert!(matches_full(&g, r#"{"kind": "node", "color": "red", "next": null}"#));
    assert!(matches_full(
        &g,
        r#"{"kind": "node", "color": "blue", "pair": [7, true], "next": {"kind": "node", "color": "green", "next": null}}"#
    ));
    assert!(!matches_full(&g, r#"{"kind": "other", "color": "red", "next": null}"#));
    assert!(!matches_full(&g, r#"{"kind": "node", "color": "yellow", "next": null}"#));
    assert!(!matches_full(&g, r#"{"kind": "node", "color": "red", "pair": ["bad", true], "next": null}"#));
}

#[test]
fn json_schema_string_formats_and_pattern() {
    let date_g = json_schema_to_gbnf(&json!({"type": "string", "format": "date"})).unwrap();
    assert!(matches_full(&date_g, r#""2026-12-22""#));
    assert!(!matches_full(&date_g, r#""2026-13-01""#));
    assert!(!matches_full(&date_g, r#""not-a-date""#));

    let uuid_g = json_schema_to_gbnf(&json!({"type": "string", "format": "uuid"})).unwrap();
    assert!(matches_full(&uuid_g, r#""550e8400-e29b-41d4-a716-446655440000""#));
    assert!(!matches_full(&uuid_g, r#""550e8400-e29b-41d4-a716-44665544000z""#));

    let pat_g = json_schema_to_gbnf(&json!({"type": "string", "pattern": "^[A-Z]{2}-[0-9]{3}$"})).unwrap();
    assert!(matches_full(&pat_g, r#""AB-123""#));
    assert!(!matches_full(&pat_g, r#""ab-123""#));
    assert!(!matches_full(&pat_g, r#""AB-12""#));
}

#[test]
fn matcher_utf8_token_splitting_and_control_eog() {
    // 4-byte emoji 🦀 = [0xF0, 0x9F, 0xA6, 0x80]
    let g = r#"root ::= "\"" [^"]+ "\"""#;
    let vocab_entries: Vec<(&[u8], bool, bool)> = vec![
        (b"<|im_end|>", true, true),          // 0: EOG
        (b"<|im_start|>", false, true),       // 1: non-EOG control
        (b"\"", false, false),                // 2: quote
        (&[0xF0, 0x9F], false, false),        // 3: first half of 🦀
        (&[0xA6, 0x80], false, false),        // 4: second half of 🦀
        (&[0xFF, 0xFE], false, false),        // 5: invalid UTF-8
        (b"ok", false, false),                // 6: ASCII
        (&[], false, false),                  // 7: empty padding token
    ];
    let vocab = GrammarVocab::from_fn(
        vocab_entries.len(),
        |id| vocab_entries[id as usize].0.to_vec(),
        |id| vocab_entries[id as usize].1,
        |id| vocab_entries[id as usize].2,
    );
    let mut m = GrammarMatcher::from_gbnf(g, None).unwrap();

    // Initially only '"' (2) is allowed; EOG, control, empty, and invalid UTF-8 rejected.
    assert!(!m.accepts_token(&vocab, 0));
    assert!(!m.accepts_token(&vocab, 1));
    assert!(m.accepts_token(&vocab, 2));
    assert!(!m.accepts_token(&vocab, 3));
    assert!(!m.accepts_token(&vocab, 7));

    m.accept_token(&vocab, 2); // "
    assert!(m.accepts_token(&vocab, 3)); // [0xF0, 0x9F] valid prefix
    assert!(!m.accepts_token(&vocab, 4)); // continuation without lead rejected
    assert!(!m.accepts_token(&vocab, 5)); // invalid UTF-8 rejected
    assert!(!m.accepts_token(&vocab, 0)); // EOG still rejected

    m.accept_token(&vocab, 3); // [0xF0, 0x9F]
    // Mid-codepoint: EOG and quote must be rejected; second half accepted!
    assert!(!m.accepts_token(&vocab, 0));
    assert!(!m.accepts_token(&vocab, 2));
    assert!(m.accepts_token(&vocab, 4));

    m.accept_token(&vocab, 4); // [0xA6, 0x80] -> completed 🦀
    assert!(m.accepts_token(&vocab, 6)); // "ok"
    assert!(m.accepts_token(&vocab, 2)); // closing '"'

    m.accept_token(&vocab, 2); // closing '"'
    // Now ONLY EOG is allowed!
    assert!(m.accepts_token(&vocab, 0));
    assert!(!m.accepts_token(&vocab, 1));
    assert!(!m.accepts_token(&vocab, 2));
    assert!(!m.accepts_token(&vocab, 6));
}

#[test]
fn matcher_lazy_trigger_split_and_combined_tokens() {
    let g = r#"root ::= [ \n]* "{\"ok\":true}""#;
    let tokens: Vec<(&[u8], bool, bool)> = vec![
        (b"<|im_end|>", true, true),        // 0: EOG
        (b"thinking...", false, false),     // 1
        (b"</thi", false, false),           // 2: split trigger part 1
        (b"nk>", false, false),             // 3: split trigger part 2
        (b"</think>\n{", false, false),     // 4: combined trigger + post-trigger bytes
        (b"\"ok\":true}", false, false),    // 5
        (b"{\"ok\":true}", false, false),   // 6
    ];
    let vocab = GrammarVocab::from_fn(
        tokens.len(),
        |id| tokens[id as usize].0.to_vec(),
        |id| tokens[id as usize].1,
        |id| tokens[id as usize].2,
    );

    // Case 1: split trigger across tokens 2 and 3
    let mut m1 = GrammarMatcher::from_gbnf(g, Some("</think>".into())).unwrap();
    assert!(!m1.is_active());
    assert!(m1.accepts_token(&vocab, 1)); // free during reasoning
    m1.accept_token(&vocab, 1);
    m1.accept_token(&vocab, 2);
    assert!(!m1.is_active());
    m1.accept_token(&vocab, 3);
    assert!(m1.is_active());
    assert!(!m1.accepts_token(&vocab, 1)); // now constrained!
    assert!(m1.accepts_token(&vocab, 6));
    m1.accept_token(&vocab, 6);
    assert!(m1.accepts_token(&vocab, 0)); // EOG allowed after match

    // Case 2: combined token "</think>\n{" feeds "\n{" immediately into grammar
    let mut m2 = GrammarMatcher::from_gbnf(g, Some("</think>".into())).unwrap();
    m2.accept_token(&vocab, 4);
    assert!(m2.is_active());
    assert!(!m2.accepts_token(&vocab, 6)); // already consumed '{'
    assert!(m2.accepts_token(&vocab, 5)); // '"ok":true}' completes it
    m2.accept_token(&vocab, 5);
    assert!(m2.accepts_token(&vocab, 0));
}

#[test]
fn sampler_constrained_greedy_topk_and_full_vocab() {
    let g = r#"root ::= "yes" | "no""#;
    let toks: Vec<(&[u8], bool)> = vec![
        (b"<|eos|>", true),   // 0
        (b"maybe", false),    // 1: disallowed
        (b"yes", false),      // 2: allowed
        (b"no", false),       // 3: allowed
        (b"nope", false),     // 4: disallowed
    ];
    let vocab = GrammarVocab::from_fn(
        toks.len(),
        |id| toks[id as usize].0.to_vec(),
        |id| toks[id as usize].1,
        |_| false,
    );
    let m = GrammarMatcher::from_gbnf(g, None).unwrap();
    // Make disallowed tokens have MUCH higher logits than allowed ones.
    let logits = Logits::Dense(vec![100.0, 99.0, 1.0, 2.0, 98.0]);
    let mut sampler = Sampler::new();
    let mut rng = Rng::new(42);

    // Greedy must pick token 3 ("no", logit 2.0 > 1.0), ignoring 0/1/4.
    let sp_greedy = SamplingParams { temperature: 0.0, top_k: 40, top_p: 1.0, min_p: 0.0 };
    let t = sampler.sample_logits_constrained(&logits, &sp_greedy, &mut rng, Some((&m, &vocab)));
    assert_eq!(t, 3);

    // Stochastic with top_k=2 AND with top_k=0 must ONLY ever sample 2 or 3.
    for top_k in [2usize, 0] {
        let sp = SamplingParams { temperature: 1.0, top_k, top_p: 1.0, min_p: 0.0 };
        for _ in 0..50 {
            let tok = sampler.sample_logits_constrained(&logits, &sp, &mut rng, Some((&m, &vocab)));
            assert!(tok == 2 || tok == 3, "disallowed token {tok} sampled with top_k={top_k}");
        }
    }

    // verify_draft_logits_constrained must ALWAYS reject disallowed draft token 1
    // and return an allowed replacement (2 or 3).
    let sp = SamplingParams { temperature: 0.8, top_k: 0, top_p: 0.95, min_p: 0.05 };
    for _ in 0..20 {
        let (ok, tok) = sampler.verify_draft_logits_constrained(&logits, 1, &sp, &mut rng, Some((&m, &vocab)));
        assert!(!ok);
        assert!(tok == 2 || tok == 3);
    }
}

/// Minimal deterministic `Forward` with a tiny JSON token vocabulary and optional
/// speculative drafts, used to verify `Session::generate` end-to-end.
struct ToyForward {
    hist: Vec<u32>,
    pending: Option<u32>,
    n_vocab: usize,
    has_draft: bool,
}

impl ToyForward {
    fn new(n_vocab: usize, has_draft: bool) -> Self {
        Self { hist: Vec::new(), pending: None, n_vocab, has_draft }
    }

    fn logits_for(&self) -> Vec<f32> {
        let mut h: u64 = 0x9e37_79b9_7f4a_7c15;
        for &t in &self.hist {
            h = h.wrapping_mul(6364136223846793005).wrapping_add(t as u64 + 1);
        }
        (0..self.n_vocab)
            .map(|i| {
                let x = h.wrapping_mul(2862933555777941757).wrapping_add((i as u64) * 31337);
                ((x >> 32) % 1000) as f32 / 100.0
            })
            .collect()
    }
}

impl Forward for ToyForward {
    fn n_vocab(&self) -> usize {
        self.n_vocab
    }
    fn n_ctx(&self) -> usize {
        128
    }
    fn n_past(&self) -> usize {
        self.hist.len()
    }
    fn reset(&mut self) {
        self.hist.clear();
        self.pending = None;
    }
    fn eval(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        self.pending = None;
        self.hist.extend_from_slice(tokens);
        Ok(self.logits_for())
    }
    fn draft(&mut self, _token: u32) -> Result<Option<u32>, String> {
        if !self.has_draft {
            return Ok(None);
        }
        // Propose an arbitrary (often grammar-violating!) draft token to stress rejection.
        let guess = (self.hist.len() as u32 * 7 + 1) % self.n_vocab as u32;
        Ok(Some(guess))
    }
    fn eval_draft(&mut self, token: u32, draft: u32) -> Result<Vec<f32>, String> {
        let l0 = self.eval(&[token])?;
        self.pending = Some(draft);
        Ok(l0)
    }
    fn accept_draft(&mut self) -> Result<Vec<f32>, String> {
        let d = self.pending.take().ok_or("no pending draft")?;
        self.hist.push(d);
        Ok(self.logits_for())
    }
    fn reject_draft(&mut self) {
        self.pending = None;
    }
    fn snapshot(&mut self) -> Result<SnapshotId, String> {
        Ok(0)
    }
    fn restore(&mut self, _id: SnapshotId) -> Result<(), String> {
        Ok(())
    }
    fn drop_snapshot(&mut self, _id: SnapshotId) {}
}

#[test]
fn session_generate_json_schema_and_draft_equivalence() {
    let pieces: Vec<&[u8]> = vec![
        b"<|eos|>", // 0 (EOG)
        b"{",       // 1
        b"}",       // 2
        b"\"",      // 3
        b":",       // 4
        b",",       // 5
        b" ",       // 6
        b"ok",      // 7
        b"n",       // 8
        b"true",    // 9
        b"false",   // 10
        b"0",       // 11
        b"42",      // 12
        b"JUNK!",   // 13 (never valid in schema)
    ];
    let gvocab = Arc::new(GrammarVocab::from_fn(
        pieces.len(),
        |id| pieces[id as usize].to_vec(),
        |id| id == 0,
        |_| false,
    ));

    let schema = json!({
        "type": "object",
        "properties": {
            "ok": { "type": "boolean" },
            "n": { "type": "integer", "minimum": 0 }
        },
        "required": ["ok", "n"],
        "additionalProperties": false
    });
    let gbnf = json_schema_to_gbnf(&schema).unwrap();

    let run = |with_draft: bool, temp: f32, seed: u64| -> (Vec<u32>, StopReason, String) {
        let mut sess = Session::new(
            Box::new(ToyForward::new(pieces.len(), with_draft)),
            CacheConfig::default(),
            vec![0],
        );
        sess.set_grammar_vocab(gvocab.clone());
        let params = GenParams {
            max_tokens: 64,
            temperature: temp,
            top_k: 4,
            top_p: 0.95,
            min_p: 0.0,
            seed: Some(seed),
            draft: with_draft,
            grammar: Some(gbnf.clone()),
            ..GenParams::default()
        };
        let mut out = Vec::new();
        let (_stats, reason) = sess
            .generate(&[1, 2], &params, &|t| t == 0, &mut |t| {
                out.push(t);
                true
            })
            .expect("generate ok");
        let text: String = out
            .iter()
            .flat_map(|&t| pieces[t as usize].iter().copied())
            .map(|b| b as char)
            .collect();
        (out, reason, text)
    };

    for (temp, seed) in [(0.0, 1), (0.8, 12345)] {
        let (toks_plain, reason_plain, text_plain) = run(false, temp, seed);
        let (toks_draft, reason_draft, _text_draft) = run(true, temp, seed);

        // Speculative drafting must produce the EXACT same tokens & stop reason!
        assert_eq!(toks_plain, toks_draft);
        assert_eq!(reason_plain, reason_draft);
        assert_eq!(reason_plain, StopReason::Eos);

        // And the generated text MUST parse as valid JSON matching the schema!
        let v: serde_json::Value =
            serde_json::from_str(&text_plain).unwrap_or_else(|e| panic!("invalid JSON {text_plain:?}: {e}"));
        let obj = v.as_object().expect("json object");
        assert_eq!(obj.len(), 2);
        assert!(obj["ok"].is_boolean());
        assert!(obj["n"].as_u64().is_some());
    }
}

#[test]
fn long_json_strings_and_arrays_do_not_hit_stack_limit() {
    // Regression: without tail-call optimization in `expand_stack`, `char*`
    // grew the stack by 1 frame per character and capped JSON strings at ~507 chars.
    let schema = json!({
        "type": "object",
        "properties": {
            "caption": { "type": "string" },
            "tags": { "type": "array", "items": { "type": "string" } }
        },
        "required": ["caption", "tags"],
        "additionalProperties": false
    });
    let gbnf = json_schema_to_gbnf(&schema).unwrap();

    // 4,000-character string (far past MAX_STACK_DEPTH = 512) + 800-item array.
    let long_caption = "A detailed description of the scene with many words. ".repeat(80);
    assert!(long_caption.len() > 4000);
    let tags: Vec<String> = (0..800).map(|i| format!("tag_{i}")).collect();
    let doc = json!({ "caption": long_caption, "tags": tags }).to_string();
    assert!(matches_full(&gbnf, &doc), "grammar rejected long JSON document (len={})", doc.len());
    assert!(matches_full_bulk(&gbnf, &doc));

    // Bounded maxLength up to MAX_REPEAT (exercises make_opt_chain tail calls).
    let bounded_schema = json!({
        "type": "object",
        "properties": { "s": { "type": "string", "maxLength": 256 } },
        "required": ["s"],
        "additionalProperties": false
    });
    let bounded_gbnf = json_schema_to_gbnf(&bounded_schema).unwrap();
    let ok_doc = json!({ "s": "a".repeat(256) }).to_string();
    let too_long_doc = json!({ "s": "a".repeat(257) }).to_string();
    assert!(matches_full(&bounded_gbnf, &ok_doc));
    assert!(!matches_full(&bounded_gbnf, &too_long_doc));

    // Consecutive nullable references and epsilon cycles must still terminate cleanly.
    let nullable = r#"
        root ::= a b
        a ::= "" | "x"
        b ::= a "y"
    "#;
    assert!(matches_full(nullable, "y"));
    assert!(matches_full(nullable, "xy"));
    assert!(matches_full(nullable, "xxy"));

    let tail_cycle = r#"
        root ::= a "z"
        a ::= b | ""
        b ::= a
    "#;
    assert!(matches_full(tail_cycle, "z"));
}
