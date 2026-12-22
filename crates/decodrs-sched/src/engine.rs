//! The thin threaded wrapper: [`SchedThread`] runs a [`Scheduler`] on its
//! own thread (the one that owns the device), and [`SchedEngine`]
//! implements [`decodrs_api::Engine`] on top of it, so the HTTP layer does not
//! change: `generate` submits to the queue and blocks on a channel.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use decodrs_api::{Engine, GenParams, GenStats, StopReason};
use decodrs_engine::GrammarVocab;

use crate::clock::WallClock;
use crate::forward::BatchForward;
use crate::profile::{StepClock, Timed};
use crate::gauges::SchedGauges;
use crate::sched::{Finished, IsEog, SchedConfig, Scheduler, TokenSink};

enum Msg {
    Submit(Vec<u32>, GenParams, Box<dyn TokenSink>),
    Shutdown,
}

/// A [`Scheduler`] on its own thread.
pub struct SchedThread {
    tx: Mutex<Sender<Msg>>,
    join: Option<JoinHandle<()>>,
    gauges: Arc<SchedGauges>,
}

impl SchedThread {
    pub fn spawn(fwd: Box<dyn BatchForward>, cfg: SchedConfig, is_eog: IsEog) -> Self {
        Self::spawn_with_vocab(fwd, cfg, is_eog, None)
    }

    pub fn spawn_with_vocab(
        fwd: Box<dyn BatchForward>,
        cfg: SchedConfig,
        is_eog: IsEog,
        gvocab: Option<Arc<GrammarVocab>>,
    ) -> Self {
        let (tx, rx): (Sender<Msg>, Receiver<Msg>) = mpsc::channel();
        let gauges = Arc::new(SchedGauges::default());
        let g = gauges.clone();
        let join = std::thread::Builder::new()
            .name("decodrs-sched".into())
            .spawn(move || {
                let mut s = Scheduler::with_vocab(fwd.caps(), cfg, is_eog, Arc::new(WallClock::default()), gvocab);
                s.set_images(fwd.takes_images());
                g.update(&s);
                let mut clock = StepClock::from_env();
                let mut timed = Timed::new(fwd);
                let fwd = &mut timed;
                let mut open = true;
                while open || !s.is_idle() {
                    // block only when there is nothing to do
                    if s.is_idle() {
                        if let Some(c) = clock.as_mut() {
                            c.idle(fwd, &mut s.timing);
                        }
                    }
                    let first = if s.is_idle() {
                        match rx.recv() {
                            Ok(m) => Some(m),
                            Err(_) => {
                                open = false;
                                None
                            }
                        }
                    } else {
                        None
                    };
                    for m in first.into_iter().chain(std::iter::from_fn(|| rx.try_recv().ok())) {
                        match m {
                            Msg::Submit(p, params, sink) => {
                                let _ = s.submit(p, params, sink);
                            }
                            Msg::Shutdown => open = false,
                        }
                    }
                    if !open {
                        s.fail_all(fwd, "the scheduler is shutting down");
                        g.update(&s);
                        break;
                    }
                    s.step(fwd);
                    if let Some(c) = clock.as_mut() {
                        c.tick(fwd, &mut s.timing);
                    }
                    g.update(&s);
                }
            })
            .expect("spawn the scheduler thread");
        Self { tx: Mutex::new(tx), join: Some(join), gauges }
    }

    /// Lock-free view of the scheduler's numbers (for `/metrics`).
    pub fn gauges(&self) -> &SchedGauges {
        &self.gauges
    }

    /// Queue a request; the sink hears its tokens and its end.
    pub fn submit(&self, prompt: Vec<u32>, params: GenParams, sink: Box<dyn TokenSink>) {
        let tx = self.tx.lock().unwrap_or_else(|e| e.into_inner());
        if let Err(mpsc::SendError(Msg::Submit(_, _, mut sink))) = tx.send(Msg::Submit(prompt, params, sink)) {
            sink.done(Err("the scheduler is not running".into()));
        }
    }
}

impl Drop for SchedThread {
    fn drop(&mut self) {
        let _ = self.tx.lock().unwrap_or_else(|e| e.into_inner()).send(Msg::Shutdown);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

/// What a request's caller receives.
#[derive(Debug)]
pub enum Event {
    Token(u32),
    Done(Result<Finished, String>),
}

/// A sink that forwards to a channel; `cancel` (set by the receiver)
/// cancels the request at the next token or pass boundary.
pub struct ChannelSink {
    pub tx: Sender<Event>,
    pub cancel: Arc<AtomicBool>,
}

impl TokenSink for ChannelSink {
    fn token(&mut self, t: u32) -> bool {
        self.tx.send(Event::Token(t)).is_ok() && !self.cancel.load(Ordering::Relaxed)
    }
    fn done(&mut self, result: Result<Finished, String>) {
        let _ = self.tx.send(Event::Done(result));
    }
    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
}

/// The text side of an engine (everything but `generate`): what
/// `ModelEngine` gets from its tokenizer and GGUF metadata.
pub trait Vocab: Send + Sync {
    fn tokenize(&self, text: &str, parse_special: bool) -> Vec<u32>;
    fn token_bytes(&self, token: u32) -> Vec<u8>;
    fn is_eog(&self, token: u32) -> bool;
    fn is_control(&self, _token: u32) -> bool {
        false
    }
    fn chat_template(&self) -> Option<String>;
    fn bos_token(&self) -> String;
    fn eos_token(&self) -> String;
}

/// [`decodrs_api::Engine`] over the scheduler.
pub struct SchedEngine<V: Vocab> {
    vocab: Arc<V>,
    n_ctx: usize,
    thread: SchedThread,
    /// where images become placeholders ([`Engine::add_media`]); the batch
    /// forward pass reads the same store
    media: Option<decodrs_model::media::ImageStore>,
}

impl<V: Vocab + 'static> SchedEngine<V> {
    /// `cfg.boundary` should hold the message-boundary ids (the tokenizer's
    /// EOG ids, as `ModelEngine` uses).
    pub fn new(fwd: Box<dyn BatchForward>, vocab: V, cfg: SchedConfig) -> Self {
        let vocab = Arc::new(vocab);
        let n_ctx = fwd.caps().n_ctx;
        let n_vocab = fwd.caps().n_vocab;
        let gvocab = Arc::new(GrammarVocab::from_fn(
            n_vocab,
            |t| vocab.token_bytes(t),
            |t| vocab.is_eog(t),
            |t| vocab.is_control(t),
        ));
        let v = vocab.clone();
        let thread = SchedThread::spawn_with_vocab(fwd, cfg, Arc::new(move |t| v.is_eog(t)), Some(gvocab));
        Self { vocab, n_ctx, thread, media: None }
    }

    /// Take images through `store` (the same store the batch forward pass
    /// was given, [`crate::gpu::GpuBatch::set_media`]).
    pub fn with_media(mut self, store: Option<decodrs_model::media::ImageStore>) -> Self {
        self.media = store;
        self
    }

    pub fn thread(&self) -> &SchedThread {
        &self.thread
    }
}

impl<V: Vocab + 'static> Engine for SchedEngine<V> {
    fn tokenize(&self, text: &str, parse_special: bool) -> Vec<u32> {
        self.vocab.tokenize(text, parse_special)
    }
    fn token_bytes(&self, token: u32) -> Vec<u8> {
        self.vocab.token_bytes(token)
    }
    fn is_eog(&self, token: u32) -> bool {
        self.vocab.is_eog(token)
    }
    fn n_ctx(&self) -> usize {
        self.n_ctx
    }
    fn chat_template(&self) -> Option<String> {
        self.vocab.chat_template()
    }
    fn bos_token(&self) -> String {
        self.vocab.bos_token()
    }
    fn eos_token(&self) -> String {
        self.vocab.eos_token()
    }

    fn metrics(&self) -> Vec<decodrs_api::EngineMetric> {
        self.thread.gauges().metrics()
    }

    fn supports_images(&self) -> bool {
        self.media.is_some()
    }

    fn add_media(&self, data: &[u8]) -> Result<Vec<u32>, String> {
        match &self.media {
            Some(m) => m.add(data),
            None => Err(decodrs_api::MEDIA_UNSUPPORTED.into()),
        }
    }

    /// Submit and block. `on_token` runs on the caller's thread; when it
    /// returns `false` the request is cancelled and tokens the scheduler had
    /// already produced past that point are dropped, so the caller sees
    /// exactly what `Session::generate` would report.
    fn generate(&self, prompt: &[u32], params: &GenParams, on_token: &mut dyn FnMut(u32) -> bool) -> Result<(GenStats, StopReason), String> {
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        self.thread.submit(prompt.to_vec(), params.clone(), Box::new(ChannelSink { tx, cancel: cancel.clone() }));
        let mut n = 0usize;
        let mut stopped = false;
        loop {
            match rx.recv() {
                Ok(Event::Token(t)) => {
                    if stopped {
                        continue;
                    }
                    n += 1;
                    if !on_token(t) {
                        stopped = true;
                        cancel.store(true, Ordering::Relaxed);
                    }
                }
                Ok(Event::Done(r)) => {
                    let f = r?;
                    let mut stats = f.stats;
                    if stopped {
                        stats.completion_tokens = n;
                        return Ok((stats, StopReason::Cancelled));
                    }
                    return Ok((stats, f.reason));
                }
                Err(_) => return Err("the scheduler stopped".into()),
            }
        }
    }
}
