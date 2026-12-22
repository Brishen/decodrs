//! `ModelEngine`: a [`decodrs_api::Engine`] over any [`decodrs_api::Forward`]
//! (CPU reference via [`CpuForward`], GPU once merged), with
//!
//! * the GGUF tokenizer glue ([`vocab`]),
//! * a llama.cpp-compatible sampler ([`sampler`]),
//! * a prompt cache built on recurrent-state snapshots ([`session`]).
//!
//! Locking: `tokenize`, `token_bytes`, `is_eog`, `n_ctx` and the template
//! getters never touch the generation mutex, so the server may call them from
//! inside `on_token` and from other requests while a generation runs.
//! Concurrent `generate` calls queue on the mutex (one sequence).

pub mod cpu;
pub mod grammar;
pub mod sampler;
pub mod session;
pub mod vocab;

use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};

use decodrs_api::{Engine, Forward, GenParams, GenStats, StopReason};
use decodrs_tok::Tokenizer;

pub use cpu::CpuForward;
pub use grammar::{CompiledGrammar, GrammarMatcher, GrammarVocab};
pub use session::{CacheConfig, Resume, Session, SnapInfo, SnapKind};
pub use vocab::{tokenizer_from_gguf, vocab_from_gguf, ChatMeta};

pub struct ModelEngine {
    tok: Tokenizer,
    gvocab: Arc<GrammarVocab>,
    meta: ChatMeta,
    n_ctx: usize,
    images: bool,
    session: Mutex<Session>,
}

impl ModelEngine {
    /// Build an engine from a forward pass, its tokenizer and template strings.
    /// Message boundaries for snapshot placement are the tokenizer's EOG ids.
    pub fn new(
        forward: Box<dyn Forward>,
        tokenizer: Tokenizer,
        meta: ChatMeta,
        cache: CacheConfig,
    ) -> Self {
        let n_ctx = forward.n_ctx();
        let images = forward.supports_images();
        let gvocab = Arc::new(GrammarVocab::from_tokenizer(&tokenizer));
        let mut session = Session::new(forward, cache, tokenizer.eog_ids().to_vec());
        session.set_grammar_vocab(gvocab.clone());
        Self {
            tok: tokenizer,
            gvocab,
            meta,
            n_ctx,
            images,
            session: Mutex::new(session),
        }
    }

    /// Like [`ModelEngine::new`], reading the tokenizer and template from the GGUF at `path`.
    pub fn from_gguf(
        path: impl AsRef<Path>,
        forward: Box<dyn Forward>,
        cache: CacheConfig,
    ) -> Result<Self, String> {
        let path = path.as_ref();
        let g =
            decodrs_gguf::GgufFile::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let (tok, meta) = tokenizer_from_gguf(&g)?;
        if tok.n_vocab() > forward.n_vocab() {
            return Err(format!(
                "tokenizer has {} tokens but the model outputs {} logits",
                tok.n_vocab(),
                forward.n_vocab()
            ));
        }
        Ok(Self::new(forward, tok, meta, cache))
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tok
    }

    pub fn grammar_vocab(&self) -> &Arc<GrammarVocab> {
        &self.gvocab
    }

    /// Lock the session (waits for a running generation). For diagnostics/tests.
    pub fn session(&self) -> MutexGuard<'_, Session> {
        self.session.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl Engine for ModelEngine {
    fn tokenize(&self, text: &str, parse_special: bool) -> Vec<u32> {
        self.tok.encode(text, parse_special)
    }

    fn token_bytes(&self, token: u32) -> Vec<u8> {
        // ids past the vocabulary stand for image positions: no text
        if token as usize >= self.tok.n_vocab() {
            return Vec::new();
        }
        self.tok.token_bytes(token).to_vec()
    }

    fn is_eog(&self, token: u32) -> bool {
        self.tok.is_eog(token)
    }

    fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    fn chat_template(&self) -> Option<String> {
        self.meta.chat_template.clone()
    }

    fn bos_token(&self) -> String {
        self.meta.bos_token.clone()
    }

    fn eos_token(&self) -> String {
        self.meta.eos_token.clone()
    }

    fn generate(
        &self,
        prompt: &[u32],
        params: &GenParams,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(GenStats, StopReason), String> {
        let tok = &self.tok;
        self.session()
            .generate(prompt, params, &|t| tok.is_eog(t), on_token)
    }

    fn supports_images(&self) -> bool {
        self.images
    }

    fn add_media(&self, data: &[u8]) -> Result<Vec<u32>, String> {
        self.session().add_media(data)
    }
}
