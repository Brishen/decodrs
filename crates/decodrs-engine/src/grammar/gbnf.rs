//! GBNF (GGML Backus-Naur Form) grammar parser and desugarer.
//!
//! Compatible with llama.cpp's GBNF syntax:
//! - Rules: `name ::= expr` (multiline continuations supported; entry rule `root`)
//! - Alternation `|`, concatenation, grouping `(...)`
//! - Quantifiers: `?`, `*`, `+`, `{m}`, `{m,}`, `{m,n}`
//! - String literals `"..."` with `\n`, `\r`, `\t`, `\"`, `\\`, `\xHH`, `\uHHHH`, `\UHHHHHHHH`
//! - Character classes `[a-z0-9_]` and negated `[^"\\\x00-\x1f]`
//! - Any-character wildcard `.`
//! - Line comments `# ...`

use std::collections::HashMap;

/// Maximum input grammar text length (256 KiB) to guard against DoS.
pub const MAX_GRAMMAR_BYTES: usize = 256 * 1024;
/// Maximum number of rules (including synthetic desugared rules).
pub const MAX_RULES: usize = 8192;
/// Maximum repetition count in `{m,n}` quantifiers.
pub const MAX_REPEAT: usize = 256;

/// Inclusive Unicode scalar value range set (optionally negated).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CharClass {
    pub negated: bool,
    /// Sorted, merged inclusive `(lo, hi)` Unicode codepoint ranges.
    pub ranges: Vec<(u32, u32)>,
}

impl CharClass {
    pub fn single(cp: u32) -> Self {
        Self { negated: false, ranges: vec![(cp, cp)] }
    }

    pub fn any() -> Self {
        Self { negated: true, ranges: Vec::new() }
    }

    pub fn from_ranges(negated: bool, mut ranges: Vec<(u32, u32)>) -> Self {
        ranges.sort_unstable();
        let mut merged: Vec<(u32, u32)> = Vec::with_capacity(ranges.len());
        for (lo, hi) in ranges {
            if let Some(last) = merged.last_mut() {
                if lo <= last.1.saturating_add(1) {
                    last.1 = last.1.max(hi);
                    continue;
                }
            }
            merged.push((lo, hi));
        }
        Self { negated, ranges: merged }
    }

    #[inline]
    pub fn matches(&self, cp: u32) -> bool {
        let mut found = false;
        for &(lo, hi) in &self.ranges {
            if cp < lo {
                break;
            }
            if cp <= hi {
                found = true;
                break;
            }
        }
        found ^ self.negated
    }

    /// Populate `allowed[b]` for every ASCII byte `0..128` matched by this class,
    /// and return whether any non-ASCII Unicode codepoint (`>= 0x80`) is matched.
    pub fn mark_first_bytes(&self, allowed: &mut [bool; 256]) -> bool {
        let mut any_non_ascii = false;
        if !self.negated {
            for &(lo, hi) in &self.ranges {
                if lo < 128 {
                    let end = hi.min(127);
                    for b in lo..=end {
                        allowed[b as usize] = true;
                    }
                }
                if hi >= 128 {
                    any_non_ascii = true;
                    mark_utf8_lead_bytes(lo.max(128), hi.min(0x10_FFFF), allowed);
                }
            }
        } else {
            // Negated class: test ASCII directly; for non-ASCII, check whether
            // anything in 0x80..=0x10FFFF is NOT covered by `self.ranges`.
            for b in 0u32..128 {
                if self.matches(b) {
                    allowed[b as usize] = true;
                }
            }
            let mut cursor = 0x80u32;
            for &(lo, hi) in &self.ranges {
                if hi < cursor {
                    continue;
                }
                if lo > cursor {
                    any_non_ascii = true;
                    mark_utf8_lead_bytes(cursor, (lo - 1).min(0x10_FFFF), allowed);
                }
                cursor = hi.saturating_add(1);
                if cursor > 0x10_FFFF {
                    break;
                }
            }
            if cursor <= 0x10_FFFF {
                any_non_ascii = true;
                mark_utf8_lead_bytes(cursor, 0x10_FFFF, allowed);
            }
        }
        any_non_ascii
    }
}

/// Mark every valid UTF-8 leading byte that can begin a codepoint in `[lo, hi]`.
fn mark_utf8_lead_bytes(lo: u32, hi: u32, allowed: &mut [bool; 256]) {
    if lo > hi {
        return;
    }
    // 2-byte UTF-8: U+0080..=U+07FF -> lead bytes 0xC2..=0xDF
    if lo <= 0x07FF && hi >= 0x0080 {
        let a = lo.max(0x0080);
        let b = hi.min(0x07FF);
        let lb0 = (0xC0 | (a >> 6)) as usize;
        let lb1 = (0xC0 | (b >> 6)) as usize;
        allowed[lb0..=lb1].fill(true);
    }
    // 3-byte UTF-8: U+0800..=U+FFFF -> lead bytes 0xE0..=0xEF
    if lo <= 0xFFFF && hi >= 0x0800 {
        let a = lo.max(0x0800);
        let b = hi.min(0xFFFF);
        let lb0 = (0xE0 | (a >> 12)) as usize;
        let lb1 = (0xE0 | (b >> 12)) as usize;
        allowed[lb0..=lb1].fill(true);
    }
    // 4-byte UTF-8: U+10000..=U+10FFFF -> lead bytes 0xF0..=0xF4
    if hi >= 0x1_0000 {
        let a = lo.max(0x1_0000);
        let b = hi.min(0x10_FFFF);
        let lb0 = (0xF0 | (a >> 18)) as usize;
        let lb1 = (0xF0 | (b >> 18)) as usize;
        allowed[lb0..=lb1].fill(true);
    }
}

/// One element in a desugared grammar production alternative.
#[derive(Clone, Debug)]
pub enum Elem {
    Char(CharClass),
    RuleRef(u32),
}

/// A compiled, desugared GBNF grammar ready for [`super::GrammarMatcher`].
#[derive(Clone, Debug)]
pub struct CompiledGrammar {
    /// `rules[rule_id]` is a list of alternatives; each alternative is a sequence of `Elem`.
    pub rules: Vec<Vec<Vec<Elem>>>,
    pub root: u32,
}

impl CompiledGrammar {
    /// Parse and compile a GBNF grammar string (entry rule `"root"`).
    pub fn parse(src: &str) -> Result<Self, String> {
        if src.len() > MAX_GRAMMAR_BYTES {
            return Err(format!("grammar exceeds maximum size of {} bytes", MAX_GRAMMAR_BYTES));
        }
        let mut p = Parser::new(src);
        p.parse_all()
    }
}

struct Parser<'a> {
    src: &'a [u8],
    pos: usize,
    names: HashMap<String, u32>,
    defined: Vec<bool>,
    rules: Vec<Vec<Vec<Elem>>>,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src: src.as_bytes(),
            pos: 0,
            names: HashMap::new(),
            defined: Vec::new(),
            rules: Vec::new(),
        }
    }

    fn err(&self, msg: impl Into<String>) -> String {
        let line = self.src[..self.pos].iter().filter(|&&b| b == b'\n').count() + 1;
        format!("grammar error at line {line}: {}", msg.into())
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn skip_space(&mut self, allow_newline: bool) {
        while let Some(b) = self.peek() {
            if b == b' ' || b == b'\t' || b == b'\r' || (allow_newline && b == b'\n') {
                self.pos += 1;
            } else if b == b'#' {
                while let Some(c) = self.peek() {
                    self.pos += 1;
                    if c == b'\n' {
                        if !allow_newline {
                            self.pos -= 1;
                        }
                        break;
                    }
                }
            } else {
                break;
            }
        }
    }

    fn is_ident_byte(b: u8) -> bool {
        b.is_ascii_alphanumeric() || b == b'-' || b == b'_'
    }

    fn parse_ident(&mut self) -> Result<String, String> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if Self::is_ident_byte(b) {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(self.err("expected rule name"));
        }
        Ok(std::str::from_utf8(&self.src[start..self.pos]).unwrap().to_string())
    }

    /// True if the current position starts a new `ident ::=`.
    fn starts_rule(&self) -> bool {
        let mut i = self.pos;
        let start = i;
        while i < self.src.len() && Self::is_ident_byte(self.src[i]) {
            i += 1;
        }
        if i == start {
            return false;
        }
        while i < self.src.len() && matches!(self.src[i], b' ' | b'\t' | b'\r') {
            i += 1;
        }
        self.src.get(i..i + 3) == Some(b"::=")
    }

    fn intern_rule(&mut self, name: &str) -> Result<u32, String> {
        if let Some(&id) = self.names.get(name) {
            return Ok(id);
        }
        let id = self.alloc_rule()?;
        self.names.insert(name.to_string(), id);
        Ok(id)
    }

    fn alloc_rule(&mut self) -> Result<u32, String> {
        if self.rules.len() >= MAX_RULES {
            return Err(self.err(format!("grammar exceeds limit of {MAX_RULES} rules")));
        }
        let id = self.rules.len() as u32;
        self.rules.push(Vec::new());
        self.defined.push(false);
        Ok(id)
    }

    fn parse_all(&mut self) -> Result<CompiledGrammar, String> {
        loop {
            self.skip_space(true);
            if self.pos >= self.src.len() {
                break;
            }
            let name = self.parse_ident()?;
            self.skip_space(false);
            if self.src.get(self.pos..self.pos + 3) != Some(b"::=") {
                return Err(self.err(format!("expected '::=' after rule '{name}'")));
            }
            self.pos += 3;
            let id = self.intern_rule(&name)?;
            if self.defined[id as usize] {
                return Err(self.err(format!("duplicate rule '{name}'")));
            }
            let alts = self.parse_alternates(false)?;
            self.rules[id as usize] = alts;
            self.defined[id as usize] = true;
        }
        if self.rules.is_empty() {
            return Err("grammar is empty".into());
        }
        for (name, &id) in &self.names {
            if !self.defined[id as usize] {
                return Err(format!("grammar references undefined rule '{name}'"));
            }
        }
        let root = *self
            .names
            .get("root")
            .ok_or_else(|| "grammar must define a 'root' rule".to_string())?;
        Ok(CompiledGrammar { rules: std::mem::take(&mut self.rules), root })
    }

    fn parse_alternates(&mut self, in_group: bool) -> Result<Vec<Vec<Elem>>, String> {
        let mut alts = Vec::new();
        loop {
            self.skip_space(true);
            let seq = self.parse_sequence(in_group)?;
            alts.push(seq);
            self.skip_space(true);
            if self.peek() == Some(b'|') {
                self.pos += 1;
            } else {
                break;
            }
        }
        Ok(alts)
    }

    fn parse_sequence(&mut self, in_group: bool) -> Result<Vec<Elem>, String> {
        let mut seq = Vec::new();
        loop {
            self.skip_space(in_group);
            let Some(b) = self.peek() else { break };
            if b == b'|' {
                break;
            }
            if b == b')' {
                if in_group {
                    break;
                }
                return Err(self.err("unexpected ')'"));
            }
            if b == b'\n' {
                // Multi-line rule continuation: keep going unless the next
                // non-blank line starts a new `name ::=`.
                let save = self.pos;
                self.skip_space(true);
                if self.pos >= self.src.len() || self.peek() == Some(b'|') || self.starts_rule() {
                    self.pos = save;
                    break;
                }
                continue;
            }
            if !in_group && self.starts_rule() {
                break;
            }

            let atom = self.parse_atom()?;
            self.skip_space(false);
            match self.peek() {
                Some(b'?') => {
                    self.pos += 1;
                    let r = self.make_opt_chain(atom, 1)?;
                    seq.push(Elem::RuleRef(r));
                }
                Some(b'*') => {
                    self.pos += 1;
                    let r = self.make_star(atom)?;
                    seq.push(Elem::RuleRef(r));
                }
                Some(b'+') => {
                    self.pos += 1;
                    let r = self.make_plus(atom)?;
                    seq.push(Elem::RuleRef(r));
                }
                Some(b'{') => {
                    let (min, max) = self.parse_repeat()?;
                    for _ in 0..min {
                        seq.extend(atom.iter().cloned());
                    }
                    match max {
                        None => {
                            let r = self.make_star(atom)?;
                            seq.push(Elem::RuleRef(r));
                        }
                        Some(mx) if mx > min => {
                            let r = self.make_opt_chain(atom, mx - min)?;
                            seq.push(Elem::RuleRef(r));
                        }
                        Some(_) => {}
                    }
                }
                _ => seq.extend(atom),
            }
        }
        Ok(seq)
    }

    fn make_star(&mut self, atom: Vec<Elem>) -> Result<u32, String> {
        let r = self.alloc_rule()?;
        let mut rec = atom;
        rec.push(Elem::RuleRef(r));
        self.rules[r as usize] = vec![rec, Vec::new()];
        self.defined[r as usize] = true;
        Ok(r)
    }

    fn make_plus(&mut self, atom: Vec<Elem>) -> Result<u32, String> {
        let r = self.alloc_rule()?;
        let mut rec = atom.clone();
        rec.push(Elem::RuleRef(r));
        self.rules[r as usize] = vec![rec, atom];
        self.defined[r as usize] = true;
        Ok(r)
    }

    /// Right-nested optional chain for `atom{0, count}`: avoids exponential
    /// stack blowup that `count` independent `atom?` rules would cause.
    fn make_opt_chain(&mut self, atom: Vec<Elem>, count: usize) -> Result<u32, String> {
        debug_assert!(count >= 1);
        let mut next: Option<u32> = None;
        for _ in 0..count {
            let r = self.alloc_rule()?;
            let mut take = atom.clone();
            if let Some(n) = next {
                take.push(Elem::RuleRef(n));
            }
            self.rules[r as usize] = vec![take, Vec::new()];
            self.defined[r as usize] = true;
            next = Some(r);
        }
        Ok(next.unwrap())
    }

    fn parse_repeat(&mut self) -> Result<(usize, Option<usize>), String> {
        self.pos += 1; // '{'
        self.skip_space(false);
        let min = self.parse_uint()?;
        if min > MAX_REPEAT {
            return Err(self.err(format!("repetition count {min} exceeds maximum {MAX_REPEAT}")));
        }
        self.skip_space(false);
        let max = match self.peek() {
            Some(b'}') => {
                self.pos += 1;
                Some(min)
            }
            Some(b',') => {
                self.pos += 1;
                self.skip_space(false);
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    None
                } else {
                    let mx = self.parse_uint()?;
                    if mx > MAX_REPEAT {
                        return Err(self.err(format!("repetition count {mx} exceeds maximum {MAX_REPEAT}")));
                    }
                    if mx < min {
                        return Err(self.err(format!("repetition max {mx} < min {min}")));
                    }
                    self.skip_space(false);
                    if self.peek() != Some(b'}') {
                        return Err(self.err("expected '}' in repetition quantifier"));
                    }
                    self.pos += 1;
                    Some(mx)
                }
            }
            _ => return Err(self.err("expected ',' or '}' in repetition quantifier")),
        };
        Ok((min, max))
    }

    fn parse_uint(&mut self) -> Result<usize, String> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(self.err("expected integer"));
        }
        std::str::from_utf8(&self.src[start..self.pos])
            .unwrap()
            .parse::<usize>()
            .map_err(|_| self.err("integer overflow"))
    }

    fn parse_atom(&mut self) -> Result<Vec<Elem>, String> {
        let b = self.peek().ok_or_else(|| self.err("unexpected end of grammar"))?;
        match b {
            b'"' => self.parse_string_literal(),
            b'[' => Ok(vec![Elem::Char(self.parse_char_class()?)]),
            b'.' => {
                self.pos += 1;
                Ok(vec![Elem::Char(CharClass::any())])
            }
            b'(' => {
                self.pos += 1;
                let alts = self.parse_alternates(true)?;
                self.skip_space(true);
                if self.peek() != Some(b')') {
                    return Err(self.err("unclosed '('"));
                }
                self.pos += 1;
                if alts.len() == 1 {
                    Ok(alts.into_iter().next().unwrap())
                } else {
                    let r = self.alloc_rule()?;
                    self.rules[r as usize] = alts;
                    self.defined[r as usize] = true;
                    Ok(vec![Elem::RuleRef(r)])
                }
            }
            b if Self::is_ident_byte(b) => {
                let name = self.parse_ident()?;
                let id = self.intern_rule(&name)?;
                Ok(vec![Elem::RuleRef(id)])
            }
            other => Err(self.err(format!("unexpected character '{}'", other as char))),
        }
    }

    fn parse_string_literal(&mut self) -> Result<Vec<Elem>, String> {
        self.pos += 1; // '"'
        let mut elems = Vec::new();
        while let Some(b) = self.peek() {
            if b == b'"' {
                self.pos += 1;
                return Ok(elems);
            }
            let cp = self.parse_char()?;
            elems.push(Elem::Char(CharClass::single(cp)));
        }
        Err(self.err("unterminated string literal"))
    }

    fn parse_char_class(&mut self) -> Result<CharClass, String> {
        self.pos += 1; // '['
        let negated = if self.peek() == Some(b'^') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut ranges = Vec::new();
        let mut first = true;
        while let Some(b) = self.peek() {
            if b == b']' && !first {
                self.pos += 1;
                return Ok(CharClass::from_ranges(negated, ranges));
            }
            first = false;
            let lo = self.parse_char()?;
            if self.peek() == Some(b'-') && self.src.get(self.pos + 1) != Some(&b']') {
                self.pos += 1;
                let hi = self.parse_char()?;
                if hi < lo {
                    return Err(self.err(format!("inverted character range U+{lo:04X}-U+{hi:04X}")));
                }
                ranges.push((lo, hi));
            } else {
                ranges.push((lo, lo));
            }
        }
        Err(self.err("unterminated character class '['"))
    }

    fn parse_char(&mut self) -> Result<u32, String> {
        let b = self.peek().ok_or_else(|| self.err("unexpected end of input"))?;
        if b == b'\\' {
            self.pos += 1;
            let esc = self.peek().ok_or_else(|| self.err("trailing backslash"))?;
            self.pos += 1;
            match esc {
                b'n' => Ok(b'\n' as u32),
                b'r' => Ok(b'\r' as u32),
                b't' => Ok(b'\t' as u32),
                b'"' => Ok(b'"' as u32),
                b'\\' => Ok(b'\\' as u32),
                b']' => Ok(b']' as u32),
                b'[' => Ok(b'[' as u32),
                b'-' => Ok(b'-' as u32),
                b'x' => self.parse_hex(2),
                b'u' => self.parse_hex(4),
                b'U' => self.parse_hex(8),
                other => Ok(other as u32),
            }
        } else {
            let s = std::str::from_utf8(&self.src[self.pos..])
                .map_err(|_| self.err("invalid UTF-8 in grammar"))?;
            let ch = s.chars().next().ok_or_else(|| self.err("unexpected EOF"))?;
            self.pos += ch.len_utf8();
            Ok(ch as u32)
        }
    }

    fn parse_hex(&mut self, n: usize) -> Result<u32, String> {
        let slice = self
            .src
            .get(self.pos..self.pos + n)
            .ok_or_else(|| self.err(format!("expected {n} hex digits")))?;
        let s = std::str::from_utf8(slice).map_err(|_| self.err("invalid hex escape"))?;
        let v = u32::from_str_radix(s, 16).map_err(|_| self.err(format!("invalid hex escape '{s}'")))?;
        if char::from_u32(v).is_none() {
            return Err(self.err(format!("invalid Unicode scalar value U+{v:04X}")));
        }
        self.pos += n;
        Ok(v)
    }
}
