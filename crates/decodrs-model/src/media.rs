//! Images in the prompt: [`MediaForward`] wraps a forward pass with a vision
//! encoder ([`crate::vision`]) and gives each image token ids of its own.
//!
//! [`Forward::add_media`] encodes an image and returns `begin`, one
//! placeholder per image token, `end` (`<|vision_start|>` ...
//! `<|vision_end|>`, as llama.cpp's mtmd tokenizes an image chunk). A
//! placeholder is `MEDIA_BIT | tag << 12 | i`: `tag` names the image (the
//! same bytes keep their tag, so a prompt cache can reuse a prefix with the
//! image in it) and `i` is the image token, so a prompt evaluated in pieces
//! may cut an image anywhere. Evaluation splits the tokens into runs of text
//! and of image tokens and hands the latter to [`ImageEval`].

use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

use decodrs_api::{Forward, Logits, SnapshotId};
use decodrs_gpu::q3::Qwen3Ops;
use decodrs_gpu::Backend;

use crate::vision::{ImageEmbd, VisionModel};

/// Placeholder ids have this bit set (no vocabulary is that large).
pub const MEDIA_BIT: u32 = 0x8000_0000;
const INDEX_BITS: u32 = 12;
/// Most image tokens of one image (`4096`, a 64 x 64 grid).
pub const MAX_IMAGE_TOKENS: usize = 1 << INDEX_BITS;
const MAX_TAGS: u32 = (MEDIA_BIT >> INDEX_BITS) - 1;
/// Encoded images kept for evaluation (the latest ones), at least.
const KEEP_IMAGES: usize = 16;

/// `(tag, image token)` of a placeholder id.
pub fn placeholder(id: u32) -> Option<(u32, usize)> {
    (id & MEDIA_BIT != 0).then(|| ((id & !MEDIA_BIT) >> INDEX_BITS, (id & ((1 << INDEX_BITS) - 1)) as usize))
}

/// A forward pass that can evaluate image embeddings in place of tokens.
pub trait ImageEval: Forward {
    /// Image tokens `i0 .. i0 + ids.len()` of `img` at positions `n_past()..`
    /// (`ids` their placeholders; `pad` a text token a pass without the
    /// image, e.g. a draft model, may see instead). With `want_logits`,
    /// the logits after the last of them.
    fn eval_image_rows(&mut self, img: &ImageEmbd, i0: usize, ids: &[u32], want_logits: bool, pad: u32) -> Result<Option<Vec<f32>>, String>;
}

impl<B: Backend + Send> ImageEval for crate::GpuModel<B> {
    fn eval_image_rows(&mut self, img: &ImageEmbd, i0: usize, ids: &[u32], want_logits: bool, _pad: u32) -> Result<Option<Vec<f32>>, String> {
        crate::GpuModel::eval_image_rows(self, img, i0, ids, want_logits)
    }
}

impl<B: Backend + Send, C: Backend + Send> ImageEval for crate::DraftPair<B, C> {
    fn eval_image_rows(&mut self, img: &ImageEmbd, i0: usize, ids: &[u32], want_logits: bool, pad: u32) -> Result<Option<Vec<f32>>, String> {
        crate::DraftPair::eval_image_rows(self, img, i0, ids, want_logits, pad)
    }
}

impl<B: Backend + Send> ImageEval for crate::MtpSpec<B> {
    fn eval_image_rows(&mut self, img: &ImageEmbd, i0: usize, ids: &[u32], want_logits: bool, _pad: u32) -> Result<Option<Vec<f32>>, String> {
        crate::MtpSpec::eval_image_rows(self, img, i0, ids, want_logits)
    }
}

/// The text tokens around an image.
#[derive(Clone, Copy, Debug)]
pub struct MediaTokens {
    /// `<|vision_start|>`
    pub begin: u32,
    /// `<|vision_end|>`
    pub end: u32,
    /// `<|image_pad|>`: what a pass without the image sees
    pub pad: u32,
}

/// Something that turns an encoded image into embeddings (a
/// [`VisionModel`] on some backend).
pub trait ImageEncoder: Send {
    fn encode_bytes(&mut self, data: &[u8]) -> Result<ImageEmbd, String>;
}

impl<B: Backend + Qwen3Ops + Send> ImageEncoder for VisionModel<B> {
    fn encode_bytes(&mut self, data: &[u8]) -> Result<ImageEmbd, String> {
        let img = self.prepare(data)?;
        self.encode(&img)
    }
}

struct Registry {
    /// content hash -> tag
    tags: HashMap<u64, u32>,
    images: HashMap<u32, Arc<ImageEmbd>>,
    /// tags by last use, oldest first
    recent: VecDeque<u32>,
    next_tag: u32,
    keep: usize,
}

impl Registry {
    fn touch(&mut self, tag: u32) {
        self.recent.retain(|t| *t != tag);
        self.recent.push_back(tag);
        while self.recent.len() > self.keep {
            if let Some(old) = self.recent.pop_front() {
                self.images.remove(&old);
            }
        }
    }
}

/// The encoder and the images it encoded, shared by whoever takes images
/// (the request threads, [`Forward::add_media`]) and whoever evaluates them
/// (the forward pass or the multi-sequence passes). Cheap to clone.
#[derive(Clone)]
pub struct ImageStore {
    /// one encoder per device: an image goes to an idle one
    encoders: Arc<Vec<Mutex<Box<dyn ImageEncoder>>>>,
    next: Arc<std::sync::atomic::AtomicUsize>,
    reg: Arc<Mutex<Registry>>,
    toks: MediaTokens,
}

impl ImageStore {
    /// `encoders`: one or more (e.g. one per device), used side by side;
    /// `keep`: encoded images held at least (more requests at once need more).
    pub fn new(encoders: Vec<Box<dyn ImageEncoder>>, toks: MediaTokens, keep: usize) -> Self {
        assert!(!encoders.is_empty(), "an image store needs an encoder");
        let reg = Registry { tags: HashMap::new(), images: HashMap::new(), recent: VecDeque::new(), next_tag: 0, keep: keep.max(KEEP_IMAGES) };
        ImageStore { encoders: Arc::new(encoders.into_iter().map(Mutex::new).collect()), next: Default::default(), reg: Arc::new(Mutex::new(reg)), toks }
    }

    /// Encode on an idle encoder (or, all busy, the next one in turn).
    fn encode(&self, data: &[u8]) -> Result<ImageEmbd, String> {
        for e in self.encoders.iter() {
            if let Ok(mut e) = e.try_lock() {
                return e.encode_bytes(data);
            }
        }
        let i = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % self.encoders.len();
        self.encoders[i].lock().unwrap().encode_bytes(data)
    }

    pub fn tokens(&self) -> MediaTokens {
        self.toks
    }

    /// [`Forward::add_media`]: encode `data` (unless held) and return
    /// `begin`, its placeholders, `end`.
    pub fn add(&self, data: &[u8]) -> Result<Vec<u32>, String> {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        data.hash(&mut h);
        let key = h.finish();
        let tag = {
            let mut r = self.reg.lock().unwrap();
            let tag = match r.tags.get(&key) {
                Some(t) => *t,
                None => {
                    if r.next_tag >= MAX_TAGS {
                        return Err("too many distinct images for this server process".into());
                    }
                    let t = r.next_tag;
                    r.next_tag += 1;
                    r.tags.insert(key, t);
                    t
                }
            };
            if let Some(img) = r.images.get(&tag).cloned() {
                r.touch(tag);
                return Ok(self.ids(tag, img.n_tokens()));
            }
            tag
        };
        // encode without holding the registry: evaluation may read it meanwhile
        let embd = self.encode(data)?;
        if embd.n_tokens() > MAX_IMAGE_TOKENS {
            return Err(format!("image of {} tokens (at most {MAX_IMAGE_TOKENS})", embd.n_tokens()));
        }
        let n = embd.n_tokens();
        let mut r = self.reg.lock().unwrap();
        r.images.insert(tag, Arc::new(embd));
        r.touch(tag);
        Ok(self.ids(tag, n))
    }

    fn ids(&self, tag: u32, n: usize) -> Vec<u32> {
        let mut ids = Vec::with_capacity(n + 2);
        ids.push(self.toks.begin);
        ids.extend((0..n as u32).map(|i| MEDIA_BIT | (tag << INDEX_BITS) | i));
        ids.push(self.toks.end);
        ids
    }

    /// The image of a placeholder's tag, if still held.
    pub fn get(&self, tag: u32) -> Result<Arc<ImageEmbd>, String> {
        let mut r = self.reg.lock().unwrap();
        let img = r.images.get(&tag).cloned().ok_or_else(|| format!("image {tag} of this prompt is no longer held; send it again"))?;
        r.touch(tag);
        Ok(img)
    }
}

/// A forward pass with a vision encoder.
pub struct MediaForward<F: ImageEval> {
    inner: F,
    store: ImageStore,
}

impl<F: ImageEval> MediaForward<F> {
    pub fn new(inner: F, store: ImageStore) -> Self {
        MediaForward { inner, store }
    }

    pub fn inner(&self) -> &F {
        &self.inner
    }

    /// Evaluate `tokens`: runs of text through the inner pass, runs of image
    /// tokens through [`ImageEval`]. Logits after the last token if `k` is
    /// `Some`.
    fn eval_runs(&mut self, tokens: &[u32], k: Option<usize>) -> Result<Option<Logits>, String> {
        if tokens.is_empty() {
            return Err("eval needs at least one token".into());
        }
        let mut out = None;
        let mut a = 0;
        while a < tokens.len() {
            let media = placeholder(tokens[a]);
            let mut b = a + 1;
            match media {
                None => {
                    while b < tokens.len() && placeholder(tokens[b]).is_none() {
                        b += 1;
                    }
                }
                Some((tag, i0)) => {
                    // the same image, consecutive image tokens
                    while b < tokens.len() && placeholder(tokens[b]) == Some((tag, i0 + (b - a))) {
                        b += 1;
                    }
                }
            }
            let last = b == tokens.len();
            let run = &tokens[a..b];
            out = match media {
                None => {
                    let want = if last { k.unwrap_or(0) } else { 1 };
                    let l = self.inner.eval_k(run, want)?;
                    if last { Some(l) } else { None }
                }
                Some((tag, i0)) => {
                    let img = self.store.get(tag)?;
                    let l = self.inner.eval_image_rows(&img, i0, run, last && k.is_some(), self.store.tokens().pad)?;
                    l.map(Logits::Dense)
                }
            };
            a = b;
        }
        Ok(out)
    }
}

impl<F: ImageEval> Forward for MediaForward<F> {
    fn n_ctx(&self) -> usize {
        self.inner.n_ctx()
    }
    fn n_vocab(&self) -> usize {
        self.inner.n_vocab()
    }
    fn n_past(&self) -> usize {
        self.inner.n_past()
    }
    fn eval(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        match self.eval_runs(tokens, Some(0))? {
            Some(Logits::Dense(v)) => Ok(v),
            Some(Logits::Sparse(_)) | None => Err("eval: no logits".into()),
        }
    }
    fn eval_k(&mut self, tokens: &[u32], k: usize) -> Result<Logits, String> {
        self.eval_runs(tokens, Some(k))?.ok_or_else(|| "eval: no logits".into())
    }
    fn reset(&mut self) {
        self.inner.reset()
    }
    fn snapshot(&mut self) -> Result<SnapshotId, String> {
        self.inner.snapshot()
    }
    fn restore(&mut self, id: SnapshotId) -> Result<(), String> {
        self.inner.restore(id)
    }
    fn drop_snapshot(&mut self, id: SnapshotId) {
        self.inner.drop_snapshot(id)
    }
    fn draft(&mut self, token: u32) -> Result<Option<u32>, String> {
        self.inner.draft(token)
    }
    fn eval_draft(&mut self, token: u32, draft: u32) -> Result<Vec<f32>, String> {
        self.inner.eval_draft(token, draft)
    }
    fn accept_draft(&mut self) -> Result<Vec<f32>, String> {
        self.inner.accept_draft()
    }
    fn reject_draft(&mut self) {
        self.inner.reject_draft()
    }
    fn eval_draft_k(&mut self, token: u32, draft: u32, k: usize) -> Result<Logits, String> {
        self.inner.eval_draft_k(token, draft, k)
    }
    fn accept_draft_k(&mut self, k: usize) -> Result<Logits, String> {
        self.inner.accept_draft_k(k)
    }
    fn max_drafts(&self) -> usize {
        self.inner.max_drafts()
    }
    fn draft_n(&mut self, token: u32, n: usize) -> Result<Vec<u32>, String> {
        self.inner.draft_n(token, n)
    }
    fn eval_drafts_k(&mut self, token: u32, drafts: &[u32], k: usize) -> Result<Logits, String> {
        self.inner.eval_drafts_k(token, drafts, k)
    }
    fn supports_images(&self) -> bool {
        true
    }
    fn add_media(&mut self, data: &[u8]) -> Result<Vec<u32>, String> {
        self.store.add(data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placeholder_ids() {
        assert_eq!(placeholder(1234), None);
        let id = MEDIA_BIT | (77 << INDEX_BITS) | 4095;
        assert_eq!(placeholder(id), Some((77, 4095)));
        assert_eq!(placeholder(MEDIA_BIT | (MAX_TAGS << INDEX_BITS)), Some((MAX_TAGS, 0)));
    }
}
