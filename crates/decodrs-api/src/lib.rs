//! Shared contract between the inference engine and the HTTP/chat layer.
//! Kept dependency-free so every crate can depend on it.

/// Sampling and stopping parameters for one generation.
#[derive(Clone, Debug)]
pub struct GenParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    /// Drop tokens whose probability is below `min_p` x the top probability (0 disables).
    pub min_p: f32,
    pub seed: Option<u64>,
    /// Reuse the longest common token prefix with the previous request.
    pub cache_prompt: bool,
    /// Use the model's draft head, if it has one, to evaluate two tokens per
    /// pass where the draft is right (see [`Forward::draft`]). Never changes
    /// which tokens are generated, only how fast.
    pub draft: bool,
    /// Most tokens to draft per pass; the model's own limit
    /// ([`Forward::max_drafts`]) applies as well.
    pub draft_max: usize,
    /// Keep generating after end-of-generation tokens (they are emitted as
    /// ordinary tokens): benchmarks that ask for an exact token count.
    /// Honoured by the multi-sequence scheduler.
    pub ignore_eos: bool,
    /// Optional GBNF grammar constraining generated tokens (`None` = unconstrained).
    pub grammar: Option<String>,
    /// Optional trigger string (e.g. `"</think>"`) after which `grammar` activates,
    /// allowing unconstrained reasoning before constrained content.
    pub grammar_trigger: Option<String>,
}

impl Default for GenParams {
    fn default() -> Self {
        Self {
            max_tokens: 4096,
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.05,
            seed: None,
            cache_prompt: true,
            draft: true,
            draft_max: 8,
            ignore_eos: false,
            grammar: None,
            grammar_trigger: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// Model emitted an end-of-generation token.
    Eos,
    /// `max_tokens` or the context window was reached.
    Length,
    /// The `on_token` callback returned `false` (stop string hit, client gone).
    Cancelled,
}

#[derive(Clone, Debug, Default)]
pub struct GenStats {
    pub prompt_tokens: usize,
    /// Prompt tokens actually evaluated (prompt_tokens minus the cached prefix).
    pub prompt_eval_tokens: usize,
    pub prompt_ms: f64,
    pub completion_tokens: usize,
    pub completion_ms: f64,
    /// Tokens drafted and evaluated speculatively.
    pub draft_tokens: usize,
    /// Drafted tokens that turned out to be the sampled token.
    pub draft_accepted: usize,
}

/// One engine-side measurement for the server's `/metrics` page.
#[derive(Clone, Debug, PartialEq)]
pub struct EngineMetric {
    /// Prometheus name (the server prefixes nothing).
    pub name: &'static str,
    pub help: &'static str,
    /// True for a total that only grows, false for a gauge.
    pub counter: bool,
    /// An optional single label, e.g. `("card", "0")`.
    pub label: Option<(&'static str, String)>,
    pub value: f64,
}

/// A loaded model that can tokenize and generate. Implementations serialise
/// access internally; callers may invoke from any thread.
pub trait Engine: Send + Sync {
    /// Text -> token ids. `parse_special` makes control tokens such as
    /// `<|im_start|>` map to their single ids.
    fn tokenize(&self, text: &str, parse_special: bool) -> Vec<u32>;
    /// Raw bytes of one token (may be a partial UTF-8 sequence).
    fn token_bytes(&self, token: u32) -> Vec<u8>;
    /// True for end-of-generation tokens (never passed to `on_token`).
    fn is_eog(&self, token: u32) -> bool;
    /// Context window in tokens.
    fn n_ctx(&self) -> usize;
    /// The GGUF `tokenizer.chat_template` Jinja source, if present.
    fn chat_template(&self) -> Option<String>;
    /// BOS / EOS token text for the template (`bos_token`, `eos_token`).
    fn bos_token(&self) -> String;
    fn eos_token(&self) -> String;
    /// Evaluate `prompt` then sample until a stop condition. `on_token` is
    /// called once per generated non-EOG token; returning `false` cancels.
    fn generate(
        &self,
        prompt: &[u32],
        params: &GenParams,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(GenStats, StopReason), String>;
    /// Whether [`add_media`](Self::add_media) takes images (a vision
    /// projector is loaded).
    fn supports_images(&self) -> bool {
        false
    }
    /// Take an encoded image (PNG, JPEG, ...) for the next prompts: the
    /// token ids that stand for it in a prompt, the model's begin and end
    /// markers included (e.g. `<|vision_start|>` placeholders
    /// `<|vision_end|>`). The same image gives the same ids, so a prompt
    /// cache can reuse it.
    fn add_media(&self, data: &[u8]) -> Result<Vec<u32>, String> {
        let _ = data;
        Err(MEDIA_UNSUPPORTED.into())
    }
    /// Measurements for `/metrics`; nothing by default. Must not block on
    /// the engine's request path.
    fn metrics(&self) -> Vec<EngineMetric> {
        Vec::new()
    }
}

/// The logits of one position, as a [`Forward`] hands them to a sampler.
#[derive(Clone, Debug, PartialEq)]
pub enum Logits {
    /// One value per token id (`n_vocab`).
    Dense(Vec<f32>),
    /// `(token id, logit)` of some of the tokens, in no particular order:
    /// what a forward pass may return when the caller said it only needs the
    /// `k` best (see [`Forward::eval_k`]). It holds at least those `k`
    /// (every token when the vocabulary is smaller), each id once, and the
    /// logits are exactly the dense ones.
    Sparse(Vec<(u32, f32)>),
}

/// Identifier of a saved model state (see [`Forward::snapshot`]).
pub type SnapshotId = u64;

/// The error of an engine without a vision projector (llama-server's wording).
pub const MEDIA_UNSUPPORTED: &str = "image input is not supported - hint: if this is unexpected, you may need to provide the mmproj";

/// One sequence of a loaded model: the stateful forward pass an [`Engine`] is
/// built on. The model has recurrent layers, so its state cannot be truncated
/// to an arbitrary position; rewinding is only possible to a snapshot.
pub trait Forward: Send {
    fn n_ctx(&self) -> usize;
    fn n_vocab(&self) -> usize;
    /// Number of tokens evaluated so far in the current state.
    fn n_past(&self) -> usize;
    /// Evaluate `tokens` at positions `n_past()..` and return the logits
    /// (`n_vocab`) for the last one. `tokens` must be non-empty and fit in `n_ctx`.
    fn eval(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String>;
    /// Forget everything (n_past = 0). Does not drop snapshots.
    fn reset(&mut self);
    /// Save the state at the current `n_past()` so it can be restored later.
    /// May fail when out of memory; callers should then drop older snapshots.
    fn snapshot(&mut self) -> Result<SnapshotId, String>;
    /// Return to a snapshot's state and position. The snapshot stays valid.
    /// Only valid if the tokens up to that position are the ones it was taken with.
    fn restore(&mut self, id: SnapshotId) -> Result<(), String>;
    fn drop_snapshot(&mut self, id: SnapshotId);

    /// [`Engine::supports_images`] of the forward pass.
    fn supports_images(&self) -> bool {
        false
    }

    /// [`Engine::add_media`] of the forward pass: encode the image now and
    /// return its token ids. Ids at or above `n_vocab()` may stand for image
    /// positions; only this forward pass gives them meaning.
    fn add_media(&mut self, data: &[u8]) -> Result<Vec<u32>, String> {
        let _ = data;
        Err(MEDIA_UNSUPPORTED.into())
    }

    // ---- draft-and-verify decoding (optional) ----
    //
    // A forward pass with a draft head can guess the token after the one
    // about to be evaluated and evaluate both in one pass:
    //
    // ```text
    // logits = eval(prompt)
    // loop {
    //     tok = sample(logits)
    //     match draft(tok)? {
    //         None => logits = eval(&[tok])?,
    //         Some(d) => {
    //             logits = eval_draft(tok, d)?;          // logits after tok
    //             let next = sample(logits);             // the ordinary sampler
    //             if next == d { logits = accept_draft()? }   // logits after d, for free
    //             else { reject_draft() }                //  ... then evaluate `next`
    //         }
    //     }
    // }
    // ```
    //
    // The results are exactly those of one-token `eval` calls: the same
    // logits, and after `accept_draft` / `reject_draft` the same state.

    /// Guess the token that follows `token`, where `token` is the one about
    /// to be evaluated at position `n_past()` (typically just sampled from
    /// the last logits). `None`: no guess (no draft head, no room for two
    /// more tokens, ...). Does not change `n_past()`.
    fn draft(&mut self, token: u32) -> Result<Option<u32>, String> {
        let _ = token;
        Ok(None)
    }

    /// Evaluate `token` at position `n_past()` and, speculatively, `draft`
    /// after it. Returns the logits after `token`, as `eval(&[token])`
    /// would, and `n_past()` advances by one. The speculative token stays
    /// pending until [`accept_draft`](Self::accept_draft) or
    /// [`reject_draft`](Self::reject_draft); any other call rejects it.
    ///
    /// The default evaluates `token` only and remembers nothing, so that
    /// `accept_draft` must not be relied on unless [`draft`](Self::draft)
    /// returned a token.
    fn eval_draft(&mut self, token: u32, draft: u32) -> Result<Vec<f32>, String> {
        let _ = draft;
        self.eval(&[token])
    }

    /// The pending speculative token is the right one: commit it
    /// (`n_past()` advances by one) and return the logits after it, as
    /// `eval(&[draft])` would have.
    fn accept_draft(&mut self) -> Result<Vec<f32>, String> {
        Err("no speculative token is pending".into())
    }

    /// Discard the pending speculative token, if any. Cheap.
    fn reject_draft(&mut self) {}

    // ---- logits for a top-k sampler (optional) ----
    //
    // A sampler with top-k = k (or a greedy one, k = 1) looks at the k best
    // logits only, where "better" is a larger logit and, on equal logits,
    // the lower token id (NaN counts as -inf). The `_k` variants let a
    // forward pass return just a superset of those instead of copying
    // `n_vocab` values to the host; `k == 0` asks for all of them. The
    // defaults return everything.

    /// [`eval`](Self::eval), for a caller that needs the `k` best logits.
    fn eval_k(&mut self, tokens: &[u32], k: usize) -> Result<Logits, String> {
        let _ = k;
        self.eval(tokens).map(Logits::Dense)
    }

    /// [`eval_draft`](Self::eval_draft), for a caller that needs the `k` best logits.
    fn eval_draft_k(&mut self, token: u32, draft: u32, k: usize) -> Result<Logits, String> {
        let _ = k;
        self.eval_draft(token, draft).map(Logits::Dense)
    }

    /// [`accept_draft`](Self::accept_draft), for a caller that needs the `k` best logits.
    fn accept_draft_k(&mut self, k: usize) -> Result<Logits, String> {
        let _ = k;
        self.accept_draft().map(Logits::Dense)
    }

    /// Most tokens [`draft_n`](Self::draft_n) drafts per step (0: none).
    fn max_drafts(&self) -> usize {
        1
    }

    /// Like [`draft`](Self::draft), for up to `n` tokens: guesses of the
    /// tokens that follow `token`, in order (possibly fewer than `n`, or
    /// none). Each guess is made as if the ones before it were right.
    fn draft_n(&mut self, token: u32, n: usize) -> Result<Vec<u32>, String> {
        let _ = n;
        Ok(self.draft(token)?.into_iter().collect())
    }

    /// Like [`eval_draft_k`](Self::eval_draft_k) for the chain `drafts` from
    /// [`draft_n`](Self::draft_n): evaluate `token`, commit it, and return
    /// its logits. Each `accept_draft_k` then commits the next draft of the
    /// chain and returns the logits after it; `reject_draft` drops the rest.
    fn eval_drafts_k(&mut self, token: u32, drafts: &[u32], k: usize) -> Result<Logits, String> {
        match drafts {
            [d] => self.eval_draft_k(token, *d, k),
            _ => Err("this model evaluates one drafted token per pass".into()),
        }
    }
}
