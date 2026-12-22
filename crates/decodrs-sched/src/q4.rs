//! [`BatchForward`] for Qwen3.8-Flash-Next (`qwen4exp`): a thin adapter
//! over `decodrs_model::qwen4::batch::Qwen4Batch`.
//!
//! A page is 256 positions of the 12 attention blocks' K/V and indexer keys
//! (half on each part / card); a state slot is a sequence's GDN states and
//! conv histories (118 MB; see the model's `batch/layout.rs`). No drafting.

use decodrs_gpu::q4::Qwen4Ops;
use decodrs_model::qwen4::batch::{Q4Entry, Qwen4Batch};

use crate::forward::{BatchCaps, BatchForward, PageId, SeqId, SeqOut, SeqRows, SlotId};

pub struct Q4Batch<B: Qwen4Ops + Send> {
    b: Qwen4Batch<B>,
}

impl<B: Qwen4Ops + Send> Q4Batch<B> {
    pub fn new(b: Qwen4Batch<B>) -> Self {
        Q4Batch { b }
    }
    pub fn inner(&self) -> &Qwen4Batch<B> {
        &self.b
    }
    pub fn inner_mut(&mut self) -> &mut Qwen4Batch<B> {
        &mut self.b
    }
}

impl<B: Qwen4Ops + Send> BatchForward for Q4Batch<B> {
    fn caps(&self) -> BatchCaps {
        let l = self.b.layout();
        BatchCaps {
            n_ctx: l.n_ctx,
            n_vocab: self.b.hparams().n_vocab,
            max_rows: l.max_rows.min(l.max_seq_rows),
            page_size: l.page_rows,
            page_bytes: l.page_bytes() as u64,
            state_bytes: l.state_bytes() as u64,
            budget_bytes: l.budget_bytes() as u64,
            draft: false,
        }
    }

    fn seq_open(&mut self, seq: SeqId, slot: Option<SlotId>, from: Option<SlotId>, pos: usize) -> Result<(), String> {
        let slot = slot.ok_or("qwen4: a sequence needs a state slot")?;
        self.b.seq_open(seq.0, slot.0, from.map(|s| s.0), pos)
    }

    fn seq_close(&mut self, seq: SeqId) {
        self.b.seq_close(seq.0);
    }

    fn save_state(&mut self, seq: SeqId, dst: SlotId) -> Result<(), String> {
        self.b.save_state(seq.0, dst.0)
    }

    fn copy_page(&mut self, src: PageId, dst: PageId, _n: usize) -> Result<(), String> {
        self.b.copy_page(src.0, dst.0)
    }

    fn eval_batch(&mut self, rows: &[SeqRows<'_>]) -> Result<Vec<SeqOut>, String> {
        if rows.iter().any(|r| r.draft) {
            return Err("qwen4: no drafting (BatchCaps::draft is false)".into());
        }
        let entries: Vec<Q4Entry> = rows
            .iter()
            .map(|r| Q4Entry { seq: r.seq.0, pos: r.pos, tokens: r.tokens, pages: PageId::as_raw_slice(r.pages), logits: r.logits })
            .collect();
        Ok(self.b.eval(&entries)?.into_iter().map(|logits| SeqOut { logits, draft: None }).collect())
    }

    fn draft_resolve(&mut self, _seq: SeqId, _accepted: bool) {}

    fn release(&mut self, pages: &[PageId], slots: &[SlotId]) {
        self.b.release(PageId::as_raw_slice(pages), SlotId::as_raw_slice(slots));
    }
}
