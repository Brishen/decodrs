//! Speculative decoding with the MTP head of a block-quantised trunk
//! (`GpuModel::has_kq_draft_head`): [`MtpSpec`] implements [`Forward`]'s
//! draft calls with the head's chained guesses and the trunk's
//! [`GpuModel::eval_spec`] verification, the way [`crate::DraftPair`] does
//! with a separate draft model.
//!
//! Per step the head guesses up to `n_max` tokens after the sampled one, and
//! the trunk checks them in one pass: the sampled token plus the guesses,
//! with the logits after each. The engine samples every position from the
//! trunk's logits and keeps a guess only if it is the token it sampled, so
//! the output is the trunk's alone.
//!
//! The trunk cannot cut its recurrent state back, so it commits only the
//! sampled token of a verification pass; the guesses it then accepts
//! (`pre`) are evaluated again, committed, at the front of its next pass.
//! The head has no state to roll back: its KV rows are rewritten by every
//! pass for the rows it evaluates.

use decodrs_api::{Forward, Logits, SnapshotId};
use decodrs_gpu::Backend;

use crate::gpu::{GpuModel, MAX_LOGIT_ROWS};

/// A trunk with its MTP draft head.
pub struct MtpSpec<B: Backend> {
    m: GpuModel<B>,
    n_max: usize,
    /// committed tokens the trunk still owes its recurrent update
    pre: Vec<u32>,
    /// the guesses being verified, the logits after each (last first), how many accepted
    chain: Vec<u32>,
    rows: Vec<Logits>,
    accepted: usize,
    verifying: bool,
}

impl<B: Backend + Send> MtpSpec<B> {
    /// `n_max`: most guesses per step (1 ..= `MAX_LOGIT_ROWS - 1`). The model
    /// must have a draft head for a block-quantised trunk.
    pub fn new(m: GpuModel<B>, n_max: usize) -> Result<Self, String> {
        if !m.has_kq_draft_head() {
            return Err("the model has no MTP draft head for block-quantised weights".into());
        }
        let n_max = n_max.clamp(1, MAX_LOGIT_ROWS - 1);
        Ok(MtpSpec { m, n_max, pre: Vec::new(), chain: Vec::new(), rows: Vec::new(), accepted: 0, verifying: false })
    }

    pub fn model(&self) -> &GpuModel<B> {
        &self.m
    }

    pub fn model_mut(&mut self) -> &mut GpuModel<B> {
        &mut self.m
    }

    /// Close the verification in flight (if any): the accepted guesses are owed.
    fn settle(&mut self) {
        if !self.verifying {
            return;
        }
        self.pre = self.chain[..self.accepted].to_vec();
        self.chain.clear();
        self.rows.clear();
        self.accepted = 0;
        self.verifying = false;
    }

    /// The trunk up to date (no owed tokens).
    fn catch_up(&mut self) -> Result<(), String> {
        self.settle();
        if !self.pre.is_empty() {
            let t = std::mem::take(&mut self.pre);
            self.m.eval(&t)?;
        }
        Ok(())
    }

    /// [`crate::media::ImageEval`]: the trunk evaluates the image (the head
    /// writes its rows from the image embeddings).
    pub fn eval_image_rows(&mut self, img: &crate::vision::ImageEmbd, i0: usize, ids: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>, String> {
        self.catch_up()?;
        self.m.eval_image_rows(img, i0, ids, want_logits)
    }
}

impl<B: Backend + Send> Forward for MtpSpec<B> {
    fn n_ctx(&self) -> usize {
        self.m.n_ctx()
    }

    fn n_vocab(&self) -> usize {
        self.m.n_vocab()
    }

    fn n_past(&self) -> usize {
        let pending = if self.verifying { self.accepted } else { 0 };
        self.m.n_past() + self.pre.len() + pending
    }

    fn eval(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        match self.eval_k(tokens, 0)? {
            Logits::Dense(v) => Ok(v),
            Logits::Sparse(_) => unreachable!("k = 0 asks for every logit"),
        }
    }

    fn eval_k(&mut self, tokens: &[u32], k: usize) -> Result<Logits, String> {
        self.settle();
        let t: Vec<u32> = std::mem::take(&mut self.pre).into_iter().chain(tokens.iter().copied()).collect();
        self.m.eval_k(&t, k)
    }

    fn reset(&mut self) {
        self.m.reset();
        self.pre.clear();
        self.chain.clear();
        self.rows.clear();
        self.accepted = 0;
        self.verifying = false;
    }

    fn snapshot(&mut self) -> Result<SnapshotId, String> {
        self.catch_up()?;
        self.m.snapshot()
    }

    fn restore(&mut self, id: SnapshotId) -> Result<(), String> {
        self.reset();
        self.m.restore(id)
    }

    fn drop_snapshot(&mut self, id: SnapshotId) {
        self.m.drop_snapshot(id);
    }

    fn max_drafts(&self) -> usize {
        self.n_max
    }

    fn draft_n(&mut self, token: u32, n: usize) -> Result<Vec<u32>, String> {
        self.settle();
        let n = n.min(self.n_max);
        // the trunk verifies `pre`, the token and the guesses in one pass
        let n = n.min(self.m.chunk_capacity().saturating_sub(self.pre.len() + 1));
        if n == 0 || self.n_past() + 1 + n > self.n_ctx() {
            return Ok(Vec::new());
        }
        let out = self.m.kq_draft(token, self.n_past(), n)?;
        self.chain = out.clone();
        Ok(out)
    }

    fn eval_drafts_k(&mut self, token: u32, drafts: &[u32], k: usize) -> Result<Logits, String> {
        self.settle();
        if drafts.is_empty() {
            return self.eval_k(&[token], k);
        }
        if drafts != self.chain.as_slice() {
            return Err("eval_drafts_k: the drafts are not the ones draft_n just returned".into());
        }
        let pre = std::mem::take(&mut self.pre);
        let mut rows = self.m.eval_spec(&pre, token, drafts, k)?;
        rows.reverse();
        let first = rows.pop().expect("one row per token");
        self.rows = rows;
        self.accepted = 0;
        self.verifying = true;
        Ok(first)
    }

    fn accept_draft_k(&mut self, _k: usize) -> Result<Logits, String> {
        if !self.verifying || self.accepted >= self.chain.len() {
            return Err("accept_draft: no pending draft".into());
        }
        self.accepted += 1;
        Ok(self.rows.pop().expect("one row per draft"))
    }

    fn accept_draft(&mut self) -> Result<Vec<f32>, String> {
        match self.accept_draft_k(0)? {
            Logits::Dense(v) => Ok(v),
            Logits::Sparse(_) => Err("accept_draft: the verification asked for the best logits only".into()),
        }
    }

    fn reject_draft(&mut self) {
        self.settle();
    }
}
