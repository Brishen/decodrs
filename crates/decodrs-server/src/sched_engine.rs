//! `-np N` with N > 1: agentic serving. Several sequences per pass, a
//! scheduler and a prefix cache shared between requests
//! (docs/agentic-serving.md), one model replica per card.
//!
//! With `--backend gpu2` each card runs its own replica and scheduler and
//! [`Router`] places every request on one of them.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use decodrs_api::{Engine, GenParams, GenStats, StopReason};
use decodrs_engine::{tokenizer_from_gguf, ChatMeta, GrammarVocab};
use decodrs_gpu::nv::{NvBackend, NvOptions};
use decodrs_gpu::Backend;
use decodrs_model::{BatchOptions, GpuModel, GpuOptions};
use decodrs_sched::{GpuBatch, SchedConfig, SchedEngine, Vocab};

const MIB: usize = 1 << 20;

/// What `-np`, `-c` and friends ask for.
pub struct SchedArgs<'a> {
    pub path: &'a str,
    /// longest sequence
    pub n_ctx: usize,
    /// sequences generating at once
    pub parallel: usize,
    pub snapshot_interval: usize,
    /// device indices, one replica each
    pub devices: &'a [i32],
    /// how a request picks a card when there are two
    pub route: Route,
    /// warm an idle card with a long prompt another card is evaluating
    pub mirror: bool,
    /// decode rows read shared prefix pages once per pass (`BatchOptions::shared_attention`)
    pub shared_attention: bool,
    /// rows per pass while some sequence decodes (`SchedConfig::mixed_row_cap`)
    pub mixed_rows: usize,
    /// the vision projector's image store (`--mmproj`), shared by every card
    pub media: Option<decodrs_model::media::ImageStore>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// the card holding the longest prefix of the prompt, then the less busy
    Affinity,
    /// the card where the request costs least: prompt tokens it does not
    /// hold, plus [`BUSY_TOKENS`] for every request in flight on it
    Balance,
}

/// What a request already in flight on a card costs a newcomer, in prompt
/// tokens it would have to evaluate elsewhere (about a third of a second).
const BUSY_TOKENS: usize = 300;

pub(crate) struct Tok {
    tok: decodrs_tok::Tokenizer,
    meta: ChatMeta,
}

impl Vocab for Tok {
    fn tokenize(&self, text: &str, parse_special: bool) -> Vec<u32> {
        self.tok.encode(text, parse_special)
    }
    fn token_bytes(&self, token: u32) -> Vec<u8> {
        self.tok.token_bytes(token).to_vec()
    }
    fn is_eog(&self, token: u32) -> bool {
        self.tok.eog_ids().contains(&token)
    }
    fn is_control(&self, token: u32) -> bool {
        self.tok.is_control(token)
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
}

impl Tok {
    pub(crate) fn eog_ids(&self) -> Vec<u32> {
        self.tok.eog_ids().to_vec()
    }

    pub(crate) fn grammar_vocab(&self) -> GrammarVocab {
        GrammarVocab::from_tokenizer(&self.tok)
    }
}

pub(crate) fn vocab(path: &str) -> Result<Tok, String> {
    let g = decodrs_gguf::GgufFile::open(std::path::Path::new(path)).map_err(|e| format!("{path}: {e}"))?;
    let (tok, meta) = tokenizer_from_gguf(&g)?;
    Ok(Tok { tok, meta })
}

/// One replica: the model on `device`, every byte the card has left as the pool.
fn replica(a: &SchedArgs, device: i32) -> Result<Arc<dyn Engine>, String> {
    if crate::sched_ink::is_inkling(a.path) {
        return crate::sched_ink::nv_replica(a, device);
    }
    if crate::sched_q3::is_qwen3(a.path) {
        return crate::sched_q3::nv_replica(a, device);
    }
    let be = NvBackend::with_options(NvOptions { device, ..NvOptions::default() }).map_err(|e| e.to_string())?;
    pooled(a, be, &format!("device {device}"))
}

/// `-np N` on both cards as one engine (`--backend gpu2 --placement split`):
/// the layers split between the cards and, for block-quantised weights,
/// each feed-forward block's decode rows split too (`GpuModel`), one pool.
pub fn split(a: &SchedArgs) -> Result<Arc<dyn Engine>, String> {
    let be = decodrs_gpu::nv2::Nv2Backend::with_options(Default::default()).map_err(|e| e.to_string())?;
    pooled(a, be, "devices 0+1 (layers split)")
}

/// The model on `be`, every byte the device(s) have left as the pool.
fn pooled<B: Backend + Send + 'static>(a: &SchedArgs, be: B, label: &str) -> Result<Arc<dyn Engine>, String> {
    // the model keeps no context of its own: sequences live in the pool
    let model = GpuModel::load_with(a.path, be, GpuOptions { mtp: false, rope_ctx: a.n_ctx, ..GpuOptions::new(16) }).map_err(|e| e.to_string())?;
    let (free, _) = model.backend().mem_info().map_err(|e| e.to_string())?;
    let max_rows = 256;
    // arena (about 0.4 MiB per row), logits, kernel scratch, and what must stay free
    let keep = 300 * MIB + max_rows * MIB / 2 + 256 * MIB;
    // the vision encoder's activations (up to ~0.45 GB for the largest image)
    let keep = keep + if a.media.is_some() { 512 * MIB } else { 0 };
    // two devices: the pool and the pass's buffers are mirrored on each, and
    // each runs its own kernels' scratch (the two-part FFN's on both)
    let keep = keep + if model.backend().devices() > 1 { std::env::var("DECODRS_SPLIT_KEEP_MIB").ok().and_then(|v| v.parse().ok()).unwrap_or(2048) * MIB } else { 0 };
    let budget = free.checked_sub(keep).ok_or("not enough device memory for a sequence pool")?;
    let opts = BatchOptions { n_ctx: a.n_ctx, page_rows: 256, max_rows, max_seqs: a.parallel, budget_bytes: budget, shared_attention: a.shared_attention };
    let mut fwd = GpuBatch::new(model, opts)?;
    fwd.set_media(a.media.clone());
    let lay = fwd.batch().layout();
    eprintln!(
        "srv    load_model: {label}: sequence pool {} MiB = {} pages of {} positions ({} MiB each); a live sequence or checkpoint takes {} MiB; {} sequences at once, {} rows per pass",
        lay.budget_bytes / MIB,
        lay.budget_bytes / lay.page_bytes,
        lay.page_rows,
        lay.page_bytes / MIB,
        lay.state_bytes / MIB,
        a.parallel,
        lay.max_rows
    );
    let v = vocab(a.path)?;
    let cfg = SchedConfig { mixed_row_cap: a.mixed_rows, max_live: a.parallel, snapshot_interval: a.snapshot_interval, boundary: v.tok.eog_ids().to_vec(), ..SchedConfig::default() };
    Ok(Arc::new(SchedEngine::new(Box::new(fwd), v, cfg).with_media(a.media.clone())))
}

/// The engine of `-np N`: one scheduler per card.
pub fn load(a: &SchedArgs) -> Result<Arc<dyn Engine>, String> {
    let mut cards = Vec::new();
    for d in a.devices {
        cards.push(Card { engine: replica(a, *d)?, busy: AtomicUsize::new(0), recent: Mutex::new(Vec::new()) });
    }
    if cards.len() == 1 {
        return Ok(cards.pop().unwrap().engine);
    }
    Ok(Arc::new(Router { cards: Arc::new(cards), route: a.route, mirror: a.mirror }))
}

/// One engine per card behind the request router (`a.route`, `a.mirror`),
/// for replicas built elsewhere; a single engine is returned as it is.
pub fn route_over(mut engines: Vec<Arc<dyn Engine>>, a: &SchedArgs) -> Arc<dyn Engine> {
    if engines.len() == 1 {
        return engines.pop().unwrap();
    }
    let cards = engines.into_iter().map(|engine| Card { engine, busy: AtomicUsize::new(0), recent: Mutex::new(Vec::new()) }).collect();
    Arc::new(Router { cards: Arc::new(cards), route: a.route, mirror: a.mirror })
}

struct Card {
    engine: Arc<dyn Engine>,
    /// requests in flight
    busy: AtomicUsize,
    /// prompts sent here lately (their prefixes are, or are about to be, cached)
    recent: Mutex<Vec<Vec<u32>>>,
}

const RECENT: usize = 32;

/// A prompt is worth mirroring when the idle card lacks this many of its tokens.
const MIRROR_MIN: usize = 2048;

/// Places each request on one card.
///
/// **Mirroring.** A prefix is cached per card. When a request brings a long
/// prompt to one card while another card is idle and does not hold it, the
/// idle card evaluates the same prompt at the same time (one generated
/// token, thrown away). It costs no wall time, and the burst of subagents
/// that follows a lead agent's first request can then be spread over the
/// cards without any of them computing the shared prefix again.
pub struct Router {
    cards: Arc<Vec<Card>>,
    route: Route,
    mirror: bool,
}

fn lcp(c: &Card, prompt: &[u32]) -> usize {
    c.recent.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|p| p.iter().zip(prompt).take_while(|(a, b)| a == b).count()).max().unwrap_or(0)
}

fn remember(c: &Card, prompt: &[u32]) {
    let mut r = c.recent.lock().unwrap_or_else(|e| e.into_inner());
    if r.len() == RECENT {
        r.remove(0);
    }
    r.push(prompt.to_vec());
}

struct BusyGuard<'a>(&'a AtomicUsize);

impl<'a> BusyGuard<'a> {
    fn acquire(counter: &'a AtomicUsize) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(counter)
    }
}

impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

impl Router {
    fn pick(&self, prompt: &[u32]) -> usize {
        let key = |i: usize| {
            let c = &self.cards[i];
            let (shared, busy) = (lcp(c, prompt), c.busy.load(Ordering::Acquire));
            match self.route {
                // coarse: a few hundred tokens of prefix do not outweigh a free card
                Route::Affinity => (usize::MAX - shared / 1024, busy, i),
                Route::Balance => (prompt.len() - shared + BUSY_TOKENS * busy, busy, i),
            }
        };
        (0..self.cards.len()).min_by_key(|i| key(*i)).unwrap()
    }

    /// Start the prompt on every idle card that lacks most of it.
    fn mirror(&self, on: usize, prompt: &[u32], params: &GenParams) {
        for i in 0..self.cards.len() {
            let c = &self.cards[i];
            if i == on || prompt.len() < lcp(c, prompt) + MIRROR_MIN {
                continue;
            }
            if c.busy.compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire).is_err() {
                continue;
            }
            remember(c, prompt);
            let (cards, prompt) = (self.cards.clone(), prompt.to_vec());
            let params = GenParams {
                max_tokens: 1,
                cache_prompt: true,
                grammar: None,
                grammar_trigger: None,
                ..params.clone()
            };
            std::thread::spawn(move || {
                let _guard = BusyGuard(&cards[i].busy);
                // compare_exchange already incremented busy from 0 -> 1; compensate for BusyGuard::acquire
                let _ = cards[i].engine.generate(&prompt, &params, &mut |_| true);
            });
        }
    }
}

impl Engine for Router {
    fn tokenize(&self, text: &str, parse_special: bool) -> Vec<u32> {
        self.cards[0].engine.tokenize(text, parse_special)
    }
    fn token_bytes(&self, token: u32) -> Vec<u8> {
        self.cards[0].engine.token_bytes(token)
    }
    fn is_eog(&self, token: u32) -> bool {
        self.cards[0].engine.is_eog(token)
    }
    fn n_ctx(&self) -> usize {
        self.cards[0].engine.n_ctx()
    }
    fn chat_template(&self) -> Option<String> {
        self.cards[0].engine.chat_template()
    }
    fn bos_token(&self) -> String {
        self.cards[0].engine.bos_token()
    }
    fn eos_token(&self) -> String {
        self.cards[0].engine.eos_token()
    }
    // one image store behind every card: a request's placeholders are
    // valid wherever it is routed
    fn supports_images(&self) -> bool {
        self.cards[0].engine.supports_images()
    }
    fn add_media(&self, data: &[u8]) -> Result<Vec<u32>, String> {
        self.cards[0].engine.add_media(data)
    }
    fn metrics(&self) -> Vec<decodrs_api::EngineMetric> {
        let per_card = |(i, c): (usize, &Card)| c.engine.metrics().into_iter().map(move |m| decodrs_api::EngineMetric { label: Some(("card", i.to_string())), ..m });
        self.cards.iter().enumerate().flat_map(per_card).collect()
    }
    fn generate(&self, prompt: &[u32], params: &GenParams, on_token: &mut dyn FnMut(u32) -> bool) -> Result<(GenStats, StopReason), String> {
        let i = self.pick(prompt);
        let c = &self.cards[i];
        if self.mirror && params.cache_prompt {
            self.mirror(i, prompt, params);
        }
        let _guard = BusyGuard::acquire(&c.busy);
        remember(c, prompt);
        c.engine.generate(prompt, params, on_token)
    }
}
