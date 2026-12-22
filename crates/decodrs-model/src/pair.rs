//! Speculative decoding with a separate draft model: [`DraftPair`] runs a
//! small model of the same tokenizer (e.g. a 0.8B or 2B sibling of a 27B)
//! next to the target and implements [`Forward`]'s draft calls with it.
//!
//! Per step the draft model guesses `n` tokens greedily ([`GpuModel::eval_argmax`]),
//! and the target checks them in one pass ([`GpuModel::eval_spec`]): the
//! sampled token plus the guesses, with the logits after each. The engine
//! samples every position from the target's logits and keeps a guess only
//! if it is the token it sampled, so the output is the target's alone.
//!
//! Neither model can cut its recurrent state back, so both run behind:
//!
//! * the target commits only the sampled token of a verification pass; the
//!   guesses it then accepts (`t_pre`) are evaluated again, committed, at
//!   the front of its next pass (rows are nearly free in a decode pass);
//! * the draft model is snapshotted after the sampled token; after the
//!   verdict it is either where it should be, one token short (`d_pre`,
//!   caught up at its next step), or restored and given the accepted guesses
//!   as `d_pre`.
//!
//! `n_past()` counts every committed token, owed updates included. Before a
//! snapshot both models catch up.

use std::collections::HashMap;

use decodrs_api::{Forward, Logits, SnapshotId};
use decodrs_gpu::Backend;

use crate::gpu::{GpuModel, MAX_LOGIT_ROWS};

/// A target model and its draft model.
pub struct DraftPair<B: Backend, C: Backend> {
    target: GpuModel<B>,
    draft: GpuModel<C>,
    n_max: usize,
    /// committed tokens the target still owes its recurrent update
    t_pre: Vec<u32>,
    /// committed tokens the draft model has not evaluated
    d_pre: Vec<u32>,
    /// the guesses being verified, the logits after each, how many accepted
    chain: Vec<u32>,
    rows: Vec<Logits>,
    accepted: usize,
    /// the draft model's state after the sampled token of the step
    d_snap: Option<SnapshotId>,
    snaps: HashMap<SnapshotId, (SnapshotId, SnapshotId)>,
    next_snap: SnapshotId,
    /// a rollback failed where no error could be returned (`reject_draft`):
    /// every call fails until `reset` or `restore`
    broken: Option<String>,
}

impl<B: Backend + Send, C: Backend + Send> DraftPair<B, C> {
    /// `n_max`: most guesses per step (at most `MAX_LOGIT_ROWS - 1`). The two
    /// models must share their vocabulary.
    pub fn new(target: GpuModel<B>, draft: GpuModel<C>, n_max: usize) -> Result<Self, String> {
        if target.n_vocab() != draft.n_vocab() {
            return Err(format!("draft model vocabulary {} differs from the target's {}", draft.n_vocab(), target.n_vocab()));
        }
        if draft.n_ctx() < target.n_ctx() {
            return Err(format!("draft model context {} is shorter than the target's {}", draft.n_ctx(), target.n_ctx()));
        }
        let n_max = n_max.clamp(1, MAX_LOGIT_ROWS - 1);
        Ok(DraftPair { target, draft, n_max, t_pre: Vec::new(), d_pre: Vec::new(), chain: Vec::new(), rows: Vec::new(), accepted: 0, d_snap: None, snaps: HashMap::new(), next_snap: 1, broken: None })
    }

    pub fn target(&self) -> &GpuModel<B> {
        &self.target
    }

    /// Close the verification in flight (if any): settle what each model owes.
    fn settle(&mut self) -> Result<(), String> {
        if let Some(e) = &self.broken {
            return Err(format!("draft model: {e}; reset or restore first"));
        }
        let Some(snap) = self.d_snap.take() else { return Ok(()) };
        let (n, a) = (self.chain.len(), self.accepted);
        self.t_pre = self.chain[..a].to_vec();
        // the draft model evaluated the sampled token and chain[..n-1]
        let r = if a == n {
            self.d_pre = vec![self.chain[n - 1]];
            Ok(())
        } else if a + 1 == n {
            Ok(())
        } else {
            self.d_pre = self.chain[..a].to_vec();
            self.draft.restore(snap)
        };
        self.draft.drop_snapshot(snap);
        self.chain.clear();
        self.rows.clear();
        self.accepted = 0;
        r
    }

    /// Both models up to date (no owed tokens).
    fn catch_up(&mut self) -> Result<(), String> {
        self.settle()?;
        if !self.t_pre.is_empty() {
            let t = std::mem::take(&mut self.t_pre);
            self.target.eval(&t)?;
        }
        if !self.d_pre.is_empty() {
            let t = std::mem::take(&mut self.d_pre);
            self.draft.eval(&t)?;
        }
        Ok(())
    }
}

impl<B: Backend + Send, C: Backend + Send> DraftPair<B, C> {
    /// [`crate::media::ImageEval`]: the target evaluates the image; the draft
    /// model (no vision encoder) sees `pad` in its place, which only makes its
    /// guesses about what follows worse.
    pub fn eval_image_rows(&mut self, img: &crate::vision::ImageEmbd, i0: usize, ids: &[u32], want_logits: bool, pad: u32) -> Result<Option<Vec<f32>>, String> {
        self.catch_up()?;
        let pads = vec![pad; ids.len()];
        if pads.len() <= self.draft.chunk_capacity() {
            self.draft.eval_argmax(&pads)?;
        } else {
            self.draft.eval(&pads)?;
        }
        self.target.eval_image_rows(img, i0, ids, want_logits)
    }
}

impl<B: Backend + Send, C: Backend + Send> Forward for DraftPair<B, C> {
    fn n_ctx(&self) -> usize {
        self.target.n_ctx()
    }

    fn n_vocab(&self) -> usize {
        self.target.n_vocab()
    }

    fn n_past(&self) -> usize {
        let pending = if self.d_snap.is_some() { self.accepted } else { 0 };
        self.target.n_past() + self.t_pre.len() + pending
    }

    fn eval(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        match self.eval_k(tokens, 0)? {
            Logits::Dense(v) => Ok(v),
            Logits::Sparse(_) => unreachable!("k = 0 asks for every logit"),
        }
    }

    fn eval_k(&mut self, tokens: &[u32], k: usize) -> Result<Logits, String> {
        self.settle()?;
        let t: Vec<u32> = std::mem::take(&mut self.t_pre).into_iter().chain(tokens.iter().copied()).collect();
        let d: Vec<u32> = std::mem::take(&mut self.d_pre).into_iter().chain(tokens.iter().copied()).collect();
        // the draft model needs no logits: its next guess starts from here
        if d.len() <= self.draft.chunk_capacity() {
            self.draft.eval_argmax(&d)?;
        } else {
            self.draft.eval(&d)?;
        }
        self.target.eval_k(&t, k)
    }

    fn reset(&mut self) {
        self.broken = None;
        self.target.reset();
        self.draft.reset();
        self.t_pre.clear();
        self.d_pre.clear();
        self.chain.clear();
        self.rows.clear();
        self.accepted = 0;
        if let Some(s) = self.d_snap.take() {
            self.draft.drop_snapshot(s);
        }
    }

    fn snapshot(&mut self) -> Result<SnapshotId, String> {
        self.catch_up()?;
        let t = self.target.snapshot()?;
        let d = match self.draft.snapshot() {
            Ok(d) => d,
            Err(e) => {
                self.target.drop_snapshot(t);
                return Err(e);
            }
        };
        let id = self.next_snap;
        self.next_snap += 1;
        self.snaps.insert(id, (t, d));
        Ok(id)
    }

    fn restore(&mut self, id: SnapshotId) -> Result<(), String> {
        let &(t, d) = self.snaps.get(&id).ok_or_else(|| format!("no snapshot {id}"))?;
        self.reset();
        self.target.restore(t)?;
        self.draft.restore(d)
    }

    fn drop_snapshot(&mut self, id: SnapshotId) {
        if let Some((t, d)) = self.snaps.remove(&id) {
            self.target.drop_snapshot(t);
            self.draft.drop_snapshot(d);
        }
    }

    fn max_drafts(&self) -> usize {
        self.n_max
    }

    fn draft_n(&mut self, token: u32, n: usize) -> Result<Vec<u32>, String> {
        self.settle()?;
        let n = n.min(self.n_max);
        if n == 0 || self.n_past() + 1 + n > self.n_ctx() {
            return Ok(Vec::new());
        }
        let first: Vec<u32> = std::mem::take(&mut self.d_pre).into_iter().chain(std::iter::once(token)).collect();
        let mut g = self.draft.eval_argmax(&first)?;
        // the sampled token is committed whatever the verdict
        self.d_snap = Some(self.draft.snapshot()?);
        let mut out = vec![g];
        while out.len() < n {
            g = self.draft.eval_argmax(&[g])?;
            out.push(g);
        }
        self.chain = out.clone();
        Ok(out)
    }

    fn eval_drafts_k(&mut self, token: u32, drafts: &[u32], k: usize) -> Result<Logits, String> {
        if self.d_snap.is_none() || drafts != self.chain.as_slice() {
            return Err("eval_drafts_k: the drafts are not the ones draft_n just returned".into());
        }
        let pre = std::mem::take(&mut self.t_pre);
        let mut rows = self.target.eval_spec(&pre, token, drafts, k)?;
        rows.reverse();
        let first = rows.pop().expect("one row per token");
        self.rows = rows;
        self.accepted = 0;
        Ok(first)
    }

    fn accept_draft_k(&mut self, _k: usize) -> Result<Logits, String> {
        if let Some(e) = &self.broken {
            return Err(e.clone());
        }
        if self.d_snap.is_none() || self.accepted >= self.chain.len() {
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
        // settle now so that n_past stops counting the rest of the chain
        if let Err(e) = self.settle() {
            self.broken = Some(e);
        }
    }
}
