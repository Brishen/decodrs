//! [`BatchForward`] for Inkling-2 (`inkling2_loop`): a thin adapter over
//! `decodrs_model::inkling::batch::InklingBatch`.
//!
//! A page is 256 positions of the 8 full-attention cache slots; a state
//! slot is a sequence's sliding-window rings and conv history (see the
//! model's `batch/layout.rs`). No drafting.

use decodrs_gpu::ink::InklingOps;
use decodrs_model::inkling::batch::{InkEntry, InklingBatch};

use crate::forward::{BatchCaps, BatchForward, PageId, SeqId, SeqOut, SeqRows, SlotId};

pub struct InkBatch<B: InklingOps + Send> {
    b: InklingBatch<B>,
}

impl<B: InklingOps + Send> InkBatch<B> {
    pub fn new(b: InklingBatch<B>) -> Self {
        InkBatch { b }
    }
    pub fn inner(&self) -> &InklingBatch<B> {
        &self.b
    }
    pub fn inner_mut(&mut self) -> &mut InklingBatch<B> {
        &mut self.b
    }
}

impl<B: InklingOps + Send> BatchForward for InkBatch<B> {
    fn caps(&self) -> BatchCaps {
        let l = self.b.layout();
        BatchCaps {
            n_ctx: l.n_ctx,
            n_vocab: self.b.hparams().n_vocab,
            max_rows: l.max_rows.min(l.max_seq_rows),
            page_size: l.page_rows,
            page_bytes: l.unit_bytes as u64,
            state_bytes: l.state_bytes() as u64,
            budget_bytes: l.budget_bytes() as u64,
            draft: false,
        }
    }

    fn seq_open(&mut self, seq: SeqId, slot: Option<SlotId>, from: Option<SlotId>, pos: usize) -> Result<(), String> {
        let slot = slot.ok_or("inkling: a sequence needs a state slot")?;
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
            return Err("inkling: no drafting (BatchCaps::draft is false)".into());
        }
        let entries: Vec<InkEntry> = rows
            .iter()
            .map(|r| InkEntry { seq: r.seq.0, pos: r.pos, tokens: r.tokens, pages: PageId::as_raw_slice(r.pages), logits: r.logits })
            .collect();
        Ok(self.b.eval(&entries)?.into_iter().map(|logits| SeqOut { logits, draft: None }).collect())
    }

    fn draft_resolve(&mut self, _seq: SeqId, _accepted: bool) {}

    fn release(&mut self, pages: &[PageId], slots: &[SlotId]) {
        self.b.release(PageId::as_raw_slice(pages), SlotId::as_raw_slice(slots));
    }
}
