//! Fast UTF-8 pushdown stack automaton (`GrammarMatcher`) and flat compact
//! vocabulary table (`GrammarVocab`) for constrained token sampling.

use std::collections::HashSet;

use super::gbnf::{CharClass, CompiledGrammar, Elem};

/// Maximum call-stack depth (protects against pathological recursive grammars).
const MAX_STACK_DEPTH: usize = 512;
/// Maximum simultaneous nondeterministic parse stacks kept alive.
const MAX_STACKS: usize = 4096;

const FLAG_EOG: u8 = 1 << 0;
const FLAG_CONTROL: u8 = 1 << 1;

/// Compact read-only vocabulary byte table shared across requests via `Arc`.
#[derive(Debug)]
pub struct GrammarVocab {
    bytes: Vec<u8>,
    offs: Vec<u32>,
    flags: Vec<u8>,
}

impl GrammarVocab {
    /// Build from a [`decodrs_tok::Tokenizer`].
    pub fn from_tokenizer(tok: &decodrs_tok::Tokenizer) -> Self {
        let n = tok.n_vocab();
        let mut bytes = Vec::with_capacity(n * 8);
        let mut offs = Vec::with_capacity(n + 1);
        let mut flags = Vec::with_capacity(n);
        offs.push(0);
        for id in 0..n as u32 {
            let b = tok.token_bytes(id);
            bytes.extend_from_slice(b);
            offs.push(bytes.len() as u32);
            let mut f = 0u8;
            if tok.is_eog(id) {
                f |= FLAG_EOG;
            }
            if tok.is_control(id) {
                f |= FLAG_CONTROL;
            }
            flags.push(f);
        }
        Self { bytes, offs, flags }
    }

    /// Build from generic closures (used by `decodrs-sched` `Vocab` implementations).
    pub fn from_fn(
        n_vocab: usize,
        mut token_bytes: impl FnMut(u32) -> Vec<u8>,
        mut is_eog: impl FnMut(u32) -> bool,
        mut is_control: impl FnMut(u32) -> bool,
    ) -> Self {
        let mut bytes = Vec::with_capacity(n_vocab * 8);
        let mut offs = Vec::with_capacity(n_vocab + 1);
        let mut flags = Vec::with_capacity(n_vocab);
        offs.push(0);
        for id in 0..n_vocab as u32 {
            let b = token_bytes(id);
            bytes.extend_from_slice(&b);
            offs.push(bytes.len() as u32);
            let mut f = 0u8;
            if is_eog(id) {
                f |= FLAG_EOG;
            }
            if is_control(id) {
                f |= FLAG_CONTROL;
            }
            flags.push(f);
        }
        Self { bytes, offs, flags }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.flags.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.flags.is_empty()
    }

    #[inline]
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        let i = id as usize;
        if i >= self.flags.len() {
            return &[];
        }
        &self.bytes[self.offs[i] as usize..self.offs[i + 1] as usize]
    }

    #[inline]
    pub fn is_eog(&self, id: u32) -> bool {
        self.flags.get(id as usize).is_some_and(|&f| f & FLAG_EOG != 0)
    }

    #[inline]
    pub fn is_control(&self, id: u32) -> bool {
        self.flags.get(id as usize).is_some_and(|&f| f & FLAG_CONTROL != 0)
    }
}

/// One frame in a parse stack: `(rule_id, alt_idx, elem_idx)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Frame {
    rule: u32,
    alt: u16,
    elem: u16,
}

type Stack = Vec<Frame>;

/// Incremental GBNF pushdown matcher supporting UTF-8 token boundaries and
/// optional lazy trigger activation (e.g. after `"</think>"`).
#[derive(Clone, Debug)]
pub struct GrammarMatcher {
    grammar: CompiledGrammar,
    /// Canonical active stacks: each stack is either empty (accepting EOF) or
    /// its top frame points directly at an `Elem::Char`.
    stacks: Vec<Stack>,
    /// Incomplete UTF-8 codepoint bytes carried across token boundaries.
    partial: [u8; 4],
    partial_len: u8,
    /// Cached allowed first bytes from the current state (recomputed on commit).
    first_byte_ok: [bool; 256],
    /// Whether EOG is currently allowed (`partial_len == 0` and some stack is empty).
    eof_ok: bool,
    /// Optional lazy trigger string; when `Some`, constraints stay inactive
    /// until the trigger substring has been emitted.
    trigger: Option<String>,
    trigger_tail: Vec<u8>,
    active: bool,
}

impl GrammarMatcher {
    /// Compile `gbnf` and initialize a matcher (with optional lazy `trigger`).
    pub fn from_gbnf(gbnf: &str, trigger: Option<String>) -> Result<Self, String> {
        let grammar = CompiledGrammar::parse(gbnf)?;
        Ok(Self::new(grammar, trigger))
    }

    pub fn new(grammar: CompiledGrammar, trigger: Option<String>) -> Self {
        let active = trigger.as_ref().is_none_or(|t| t.is_empty());
        let mut init = Vec::new();
        let mut seen = HashSet::new();
        for alt in 0..grammar.rules[grammar.root as usize].len() {
            let s = vec![Frame { rule: grammar.root, alt: alt as u16, elem: 0 }];
            expand_stack(&grammar, s, &mut init, &mut seen, &mut Vec::new());
        }
        let mut m = Self {
            grammar,
            stacks: init,
            partial: [0; 4],
            partial_len: 0,
            first_byte_ok: [false; 256],
            eof_ok: false,
            trigger: trigger.filter(|t| !t.is_empty()),
            trigger_tail: Vec::new(),
            active,
        };
        m.refresh_cache();
        m
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.active
    }

    #[inline]
    pub fn can_finish(&self) -> bool {
        !self.active || self.eof_ok
    }

    /// True if no further bytes or EOG can legally continue (malformed or dead-end grammar).
    #[inline]
    pub fn is_dead(&self) -> bool {
        self.active && self.stacks.is_empty()
    }

    /// Fast pre-filter + exact multi-byte check for candidate token `id`.
    #[inline]
    pub fn accepts_token(&self, vocab: &GrammarVocab, id: u32) -> bool {
        if !self.active {
            return true;
        }
        if vocab.is_eog(id) {
            return self.eof_ok;
        }
        if vocab.is_control(id) {
            return false;
        }
        let bytes = vocab.token_bytes(id);
        if bytes.is_empty() {
            return false;
        }
        // Fast O(1) first-byte rejection (eliminates >92% of vocab in 1 lookup).
        let b0 = bytes[0];
        if !self.first_byte_ok[b0 as usize] {
            return false;
        }
        // Fast exact O(1) acceptance for single-byte ASCII tokens!
        if bytes.len() == 1 && self.partial_len == 0 && b0 < 0x80 {
            return true;
        }
        self.accepts_bytes(bytes)
    }

    /// Check whether `bytes` can be appended to the current grammar state without
    /// mutating `self`.
    pub fn accepts_bytes(&self, bytes: &[u8]) -> bool {
        if !self.active {
            return true;
        }
        if bytes.is_empty() {
            return false;
        }
        let mut partial = self.partial;
        let mut plen = self.partial_len as usize;
        // Borrow `self.stacks` until the first complete codepoint advances it.
        let mut owned: Option<Vec<Stack>> = None;
        for &b in bytes {
            let cur: &[Stack] = owned.as_deref().unwrap_or(&self.stacks);
            if plen == 0 {
                if b < 0x80 {
                    let next = advance_codepoint(&self.grammar, cur, b as u32);
                    if next.is_empty() {
                        return false;
                    }
                    owned = Some(next);
                } else {
                    if !is_utf8_lead(b) {
                        return false;
                    }
                    partial[0] = b;
                    plen = 1;
                    if !utf8_prefix_allowed(&self.grammar, cur, &partial[..plen]) {
                        return false;
                    }
                }
            } else {
                if !is_valid_utf8_cont(&partial[..plen], b) {
                    return false;
                }
                partial[plen] = b;
                plen += 1;
                if plen == utf8_seq_len(partial[0]) {
                    let Ok(s) = std::str::from_utf8(&partial[..plen]) else {
                        return false;
                    };
                    let cp = s.chars().next().unwrap() as u32;
                    let next = advance_codepoint(&self.grammar, cur, cp);
                    if next.is_empty() {
                        return false;
                    }
                    owned = Some(next);
                    plen = 0;
                } else if !utf8_prefix_allowed(&self.grammar, cur, &partial[..plen]) {
                    return false;
                }
            }
        }
        true
    }

    /// Commit a generated token `id`, advancing the grammar state (or trigger buffer).
    pub fn accept_token(&mut self, vocab: &GrammarVocab, id: u32) {
        if vocab.is_eog(id) {
            return;
        }
        let bytes = vocab.token_bytes(id);
        if !self.active {
            if let Some(ref trig) = self.trigger {
                self.trigger_tail.extend_from_slice(bytes);
                let tb = trig.as_bytes();
                if let Some(pos) = find_subslice(&self.trigger_tail, tb) {
                    let after: Vec<u8> = self.trigger_tail[pos + tb.len()..].to_vec();
                    self.trigger_tail.clear();
                    self.active = true;
                    if !after.is_empty() {
                        self.advance_bytes_in_place(&after);
                    }
                    self.refresh_cache();
                } else {
                    // Keep only a bounded suffix long enough to catch split triggers.
                    let keep = tb.len().saturating_sub(1);
                    if self.trigger_tail.len() > keep + 64 {
                        let drop_n = self.trigger_tail.len() - keep;
                        self.trigger_tail.drain(..drop_n);
                    }
                }
            }
            return;
        }
        if vocab.is_control(id) || bytes.is_empty() {
            return;
        }
        self.advance_bytes_in_place(bytes);
        self.refresh_cache();
    }

    /// Advance the matcher directly by raw bytes (useful in unit tests).
    pub fn accept_bytes(&mut self, bytes: &[u8]) -> bool {
        if !self.accepts_bytes(bytes) {
            return false;
        }
        self.advance_bytes_in_place(bytes);
        self.refresh_cache();
        true
    }

    fn advance_bytes_in_place(&mut self, bytes: &[u8]) {
        for &b in bytes {
            if self.partial_len == 0 {
                if b < 0x80 {
                    self.stacks = advance_codepoint(&self.grammar, &self.stacks, b as u32);
                } else if is_utf8_lead(b) {
                    self.partial[0] = b;
                    self.partial_len = 1;
                } else {
                    self.stacks.clear();
                    return;
                }
            } else {
                let plen = self.partial_len as usize;
                if !is_valid_utf8_cont(&self.partial[..plen], b) {
                    self.stacks.clear();
                    return;
                }
                self.partial[plen] = b;
                self.partial_len += 1;
                if self.partial_len as usize == utf8_seq_len(self.partial[0]) {
                    if let Ok(s) = std::str::from_utf8(&self.partial[..self.partial_len as usize]) {
                        let cp = s.chars().next().unwrap() as u32;
                        self.stacks = advance_codepoint(&self.grammar, &self.stacks, cp);
                    } else {
                        self.stacks.clear();
                    }
                    self.partial_len = 0;
                }
            }
            if self.stacks.is_empty() {
                return;
            }
        }
    }

    fn refresh_cache(&mut self) {
        self.first_byte_ok = [false; 256];
        if !self.active {
            self.first_byte_ok = [true; 256];
            self.eof_ok = true;
            return;
        }
        self.eof_ok = self.partial_len == 0 && self.stacks.iter().any(|s| s.is_empty());
        if self.partial_len == 0 {
            for s in &self.stacks {
                if let Some(cc) = top_char_class(&self.grammar, s) {
                    cc.mark_first_bytes(&mut self.first_byte_ok);
                }
            }
        } else {
            let prefix = &self.partial[..self.partial_len as usize];
            for b in 0x80u8..=0xBF {
                if is_valid_utf8_cont(prefix, b) {
                    let mut next = [0u8; 4];
                    next[..prefix.len()].copy_from_slice(prefix);
                    next[prefix.len()] = b;
                    if utf8_prefix_allowed(&self.grammar, &self.stacks, &next[..prefix.len() + 1]) {
                        self.first_byte_ok[b as usize] = true;
                    }
                }
            }
        }
    }
}

#[inline]
fn top_char_class<'a>(g: &'a CompiledGrammar, s: &Stack) -> Option<&'a CharClass> {
    let f = s.last()?;
    match &g.rules[f.rule as usize][f.alt as usize][f.elem as usize] {
        Elem::Char(cc) => Some(cc),
        Elem::RuleRef(_) => None,
    }
}

fn expand_stack(
    g: &CompiledGrammar,
    mut stack: Stack,
    out: &mut Vec<Stack>,
    seen: &mut HashSet<Stack>,
    visiting: &mut Vec<(u32, usize)>,
) {
    if out.len() >= MAX_STACKS {
        return;
    }
    let mut popped_visiting: Vec<(u32, usize)> = Vec::new();
    loop {
        let Some(&top) = stack.last() else {
            if seen.insert(stack.clone()) {
                out.push(stack);
            }
            break;
        };
        let alt = &g.rules[top.rule as usize][top.alt as usize];
        if top.elem as usize >= alt.len() {
            stack.pop();
            while let Some(&last) = visiting.last() {
                if last.1 >= stack.len() {
                    popped_visiting.push(visiting.pop().unwrap());
                } else {
                    break;
                }
            }
            if let Some(parent) = stack.last_mut() {
                parent.elem += 1;
            }
            continue;
        }
        match &alt[top.elem as usize] {
            Elem::Char(_) => {
                if seen.insert(stack.clone()) {
                    out.push(stack);
                }
                break;
            }
            Elem::RuleRef(child) => {
                let child = *child;
                // Tail-call optimization: when `child` is the last element of
                // `top`, pop `top` before pushing `child` so right-recursive
                // repetitions (`char*`, `char+`, `atom{0,N}`, `("," item)*`)
                // run in O(1) stack depth instead of hitting `MAX_STACK_DEPTH`.
                let is_tail = top.elem as usize + 1 == alt.len();
                if (!is_tail && stack.len() >= MAX_STACK_DEPTH)
                    || visiting.iter().any(|&(r, _)| r == child)
                {
                    break;
                }
                if !seen.insert(stack.clone()) {
                    break;
                }
                if is_tail {
                    stack.pop();
                }
                let depth = stack.len();
                visiting.push((child, depth));
                let n_alts = g.rules[child as usize].len();
                for a in 0..n_alts {
                    if out.len() >= MAX_STACKS {
                        break;
                    }
                    let mut next = stack.clone();
                    next.push(Frame { rule: child, alt: a as u16, elem: 0 });
                    expand_stack(g, next, out, seen, visiting);
                }
                visiting.pop();
                break;
            }
        }
    }
    while let Some(v) = popped_visiting.pop() {
        visiting.push(v);
    }
}

fn advance_codepoint(g: &CompiledGrammar, stacks: &[Stack], cp: u32) -> Vec<Stack> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut visiting = Vec::new();
    for s in stacks {
        let Some(cc) = top_char_class(g, s) else { continue };
        if !cc.matches(cp) {
            continue;
        }
        let mut next = s.clone();
        next.last_mut().unwrap().elem += 1;
        expand_stack(g, next, &mut out, &mut seen, &mut visiting);
    }
    out
}

#[inline]
fn is_utf8_lead(b: u8) -> bool {
    (0xC2..=0xF4).contains(&b)
}

#[inline]
fn utf8_seq_len(lead: u8) -> usize {
    if lead < 0x80 {
        1
    } else if lead < 0xE0 {
        2
    } else if lead < 0xF0 {
        3
    } else {
        4
    }
}

#[inline]
fn is_valid_utf8_cont(prefix: &[u8], b: u8) -> bool {
    if !(0x80..=0xBF).contains(&b) {
        return false;
    }
    if prefix.len() == 1 {
        match prefix[0] {
            0xE0 => b >= 0xA0,
            0xED => b <= 0x9F,
            0xF0 => b >= 0x90,
            0xF4 => b <= 0x8F,
            _ => true,
        }
    } else {
        true
    }
}

/// Codepoint range `[lo, hi]` achievable by completing the partial UTF-8 prefix.
fn utf8_prefix_range(prefix: &[u8]) -> (u32, u32) {
    let total = utf8_seq_len(prefix[0]);
    let mut lo: u32 = match total {
        2 => (prefix[0] & 0x1F) as u32,
        3 => (prefix[0] & 0x0F) as u32,
        4 => (prefix[0] & 0x07) as u32,
        _ => return (prefix[0] as u32, prefix[0] as u32),
    };
    let mut hi = lo;
    for &b in &prefix[1..] {
        let v = (b & 0x3F) as u32;
        lo = (lo << 6) | v;
        hi = (hi << 6) | v;
    }
    let rem = total - prefix.len();
    for _ in 0..rem {
        lo <<= 6;
        hi = (hi << 6) | 0x3F;
    }
    // Clamp away overlong / surrogate / out-of-range codepoints.
    match total {
        2 => lo = lo.max(0x0080),
        3 => lo = lo.max(0x0800),
        4 => {
            lo = lo.max(0x1_0000);
            hi = hi.min(0x10_FFFF);
        }
        _ => {}
    }
    (lo, hi)
}

fn char_class_overlaps(cc: &CharClass, lo: u32, hi: u32) -> bool {
    if lo > hi {
        return false;
    }
    if !cc.negated {
        cc.ranges.iter().any(|&(a, b)| a <= hi && b >= lo)
    } else {
        // Negated: overlaps `[lo, hi]` iff `[lo, hi]` is NOT completely covered by `cc.ranges`.
        let mut cursor = lo;
        for &(a, b) in &cc.ranges {
            if b < cursor {
                continue;
            }
            if a > cursor {
                return true;
            }
            if b >= hi {
                return false;
            }
            cursor = b + 1;
        }
        cursor <= hi
    }
}

fn utf8_prefix_allowed(g: &CompiledGrammar, stacks: &[Stack], prefix: &[u8]) -> bool {
    let (lo, hi) = utf8_prefix_range(prefix);
    stacks
        .iter()
        .filter_map(|s| top_char_class(g, s))
        .any(|cc| char_class_overlaps(cc, lo, hi))
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}
