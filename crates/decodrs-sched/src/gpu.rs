//! [`BatchForward`] on a device: a thin adapter over the multi-sequence
//! passes of `decodrs-model` (`GpuModel::batch_*`, see its `gpu/batch.rs`).
//! The only GPU-facing code of this crate; everything else runs against the
//! fake model.
//!
//! No drafting yet (`BatchCaps::draft` is false): a decode entry is one row.

use decodrs_gpu::Backend;
use decodrs_model::{Batch, BatchEntry, BatchOptions, GpuModel};

use crate::forward::{BatchCaps, BatchForward, PageId, RowKind, SeqId, SeqOut, SeqRows, SlotId};

/// A loaded model serving several sequences per pass.
pub struct GpuBatch<B: Backend + Send> {
    model: GpuModel<B>,
    batch: Option<Batch>,
    media: bool,
}

impl<B: Backend + Send> GpuBatch<B> {
    /// `model` is loaded with a RoPE table of at least `opts.n_ctx`
    /// positions (`GpuOptions::rope_ctx`) and needs no context of its own.
    pub fn new(mut model: GpuModel<B>, opts: BatchOptions) -> Result<Self, String> {
        let batch = model.batch_new(opts)?;
        Ok(GpuBatch { model, batch: Some(batch), media: false })
    }
    pub fn model(&self) -> &GpuModel<B> {
        &self.model
    }
    pub fn batch(&self) -> &Batch {
        self.batch.as_ref().expect("batch")
    }
    pub fn batch_mut(&mut self) -> &mut Batch {
        self.batch.as_mut().expect("batch")
    }
    /// Take prompts with images, the placeholders of `store`.
    pub fn set_media(&mut self, store: Option<decodrs_model::media::ImageStore>) {
        self.batch_mut().set_media(store.clone());
        self.media = store.is_some();
    }
    fn parts(&mut self) -> (&mut GpuModel<B>, &mut Batch) {
        (&mut self.model, self.batch.as_mut().expect("batch"))
    }
}

impl<B: Backend + Send> Drop for GpuBatch<B> {
    fn drop(&mut self) {
        if let Some(b) = self.batch.take() {
            self.model.batch_free(b);
        }
    }
}

impl<B: Backend + Send> BatchForward for GpuBatch<B> {
    fn caps(&self) -> BatchCaps {
        let l = self.batch().layout();
        BatchCaps {
            n_ctx: l.n_ctx,
            n_vocab: self.model.hparams().n_vocab,
            max_rows: l.max_rows,
            page_size: l.page_rows,
            page_bytes: l.page_bytes as u64,
            state_bytes: l.state_bytes as u64,
            budget_bytes: l.budget_bytes as u64,
            draft: false,
        }
    }

    fn seq_open(&mut self, seq: SeqId, slot: Option<SlotId>, from: Option<SlotId>, pos: usize) -> Result<(), String> {
        let slot = slot.ok_or("this model has recurrent state: a sequence needs a slot")?;
        let (m, b) = self.parts();
        m.batch_seq_open(b, seq.0, slot.0, from.map(|s| s.0), pos)
    }

    fn seq_close(&mut self, seq: SeqId) {
        let (m, b) = self.parts();
        m.batch_seq_close(b, seq.0);
    }

    fn save_state(&mut self, seq: SeqId, dst: SlotId) -> Result<(), String> {
        let (m, b) = self.parts();
        m.batch_save_state(b, seq.0, dst.0)
    }

    fn copy_page(&mut self, src: PageId, dst: PageId, _n: usize) -> Result<(), String> {
        let (m, b) = self.parts();
        m.batch_copy_page(b, src.0, dst.0)
    }

    fn eval_batch(&mut self, rows: &[SeqRows<'_>]) -> Result<Vec<SeqOut>, String> {
        if rows.iter().any(|r| r.draft) {
            return Err("this model does not draft (BatchCaps::draft is false)".into());
        }
        let pages: Vec<Vec<u32>> = rows.iter().map(|r| r.pages.iter().map(|p| p.0).collect()).collect();
        let entries: Vec<BatchEntry> = rows
            .iter()
            .zip(&pages)
            .map(|(r, p)| BatchEntry { seq: r.seq.0, pos: r.pos, tokens: r.tokens, pages: p, decode: r.kind == RowKind::Decode && r.tokens.len() == 1, logits: r.logits })
            .collect();
        let (m, b) = self.parts();
        Ok(m.batch_eval(b, &entries)?.into_iter().map(|logits| SeqOut { logits, draft: None }).collect())
    }

    fn draft_resolve(&mut self, _seq: SeqId, _accepted: bool) {}

    fn takes_images(&self) -> bool {
        self.media
    }

    fn release(&mut self, pages: &[PageId], slots: &[SlotId]) {
        let (pages, slots): (Vec<u32>, Vec<u32>) = (pages.iter().map(|p| p.0).collect(), slots.iter().map(|s| s.0).collect());
        let (m, b) = self.parts();
        m.batch_release(b, &pages, &slots);
    }
}
