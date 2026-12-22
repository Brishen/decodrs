//! [`BatchForward`] for Qwen3 (`qwen3`): a thin adapter over
//! `decodrs_model::qwen3::batch::Qwen3Batch`.
//!
//! The model carries nothing but key/value rows, so it declares
//! `state_bytes = 0`: the scheduler then never hands out state slots,
//! checkpoints cost nothing but the pages they pin, and a sequence can be
//! forked at any position (a partly filled last page is copied). No drafting.

use decodrs_gpu::q3::Qwen3Ops;
use decodrs_model::qwen3::batch::{Q3Entry, Qwen3Batch};

use crate::forward::{BatchCaps, BatchForward, PageId, RowKind, SeqId, SeqOut, SeqRows, SlotId};

pub struct Q3Batch<B: Qwen3Ops + Send> {
    b: Qwen3Batch<B>,
}

impl<B: Qwen3Ops + Send> Q3Batch<B> {
    pub fn new(b: Qwen3Batch<B>) -> Self {
        Q3Batch { b }
    }
    pub fn inner(&self) -> &Qwen3Batch<B> {
        &self.b
    }
    pub fn inner_mut(&mut self) -> &mut Qwen3Batch<B> {
        &mut self.b
    }
}

impl<B: Qwen3Ops + Send> BatchForward for Q3Batch<B> {
    fn caps(&self) -> BatchCaps {
        let (l, o) = (self.b.layout(), self.b.options());
        BatchCaps {
            n_ctx: o.n_ctx,
            n_vocab: self.b.hparams().n_vocab,
            max_rows: o.max_rows,
            page_size: l.page_rows,
            page_bytes: l.page_bytes as u64,
            state_bytes: 0,
            budget_bytes: l.budget_bytes() as u64,
            draft: false,
        }
    }

    fn seq_open(&mut self, seq: SeqId, slot: Option<SlotId>, from: Option<SlotId>, pos: usize) -> Result<(), String> {
        if slot.is_some() || from.is_some() {
            return Err("qwen3: no state slots (state_bytes is 0)".into());
        }
        self.b.seq_open(seq.0, pos)
    }

    fn seq_close(&mut self, seq: SeqId) {
        self.b.seq_close(seq.0);
    }

    fn save_state(&mut self, _seq: SeqId, _dst: SlotId) -> Result<(), String> {
        Err("qwen3: no state slots (state_bytes is 0)".into())
    }

    fn copy_page(&mut self, src: PageId, dst: PageId, n: usize) -> Result<(), String> {
        self.b.copy_page(src.0, dst.0, n)
    }

    fn eval_batch(&mut self, rows: &[SeqRows<'_>]) -> Result<Vec<SeqOut>, String> {
        if rows.iter().any(|r| r.draft) {
            return Err("qwen3: no drafting (BatchCaps::draft is false)".into());
        }
        let entries: Vec<Q3Entry> = rows
            .iter()
            .map(|r| Q3Entry { seq: r.seq.0, pos: r.pos, tokens: r.tokens, pages: PageId::as_raw_slice(r.pages), logits: r.logits, decode: r.kind == RowKind::Decode })
            .collect();
        Ok(self.b.eval(&entries)?.into_iter().map(|logits| SeqOut { logits, draft: None }).collect())
    }

    fn draft_resolve(&mut self, _seq: SeqId, _accepted: bool) {}

    fn release(&mut self, pages: &[PageId], _slots: &[SlotId]) {
        self.b.release(PageId::as_raw_slice(pages));
    }
}
