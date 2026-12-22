//! [`BatchForward`]: one model evaluating rows of several sequences per pass,
//! on memory the scheduler allocates.
//!
//! # Division of labour
//!
//! The scheduler owns every memory decision: which page holds which
//! positions of which sequence, which state slot holds which recurrent state,
//! when something is freed. The model owns the arithmetic and a little
//! per-sequence bookkeeping it cannot avoid (a pending draft, a lagging fold
//! of an accepted one, the last hidden state for the draft head). This is the
//! main refinement of the sketch in `docs/agentic-serving.md` section 4,
//! where the model owned checkpoints and pages behind opaque ids; see the
//! crate docs for why.
//!
//! # Memory
//!
//! The model reserves one pool of [`BatchCaps::budget_bytes`] at load. Pages
//! ([`BatchCaps::page_bytes`] each, [`BatchCaps::page_size`] positions of the
//! key/value cache of every attention layer, draft head included) and state
//! slots ([`BatchCaps::state_bytes`] each: one recurrent state, conv windows,
//! delta memories and whatever else a sequence needs to resume) are both
//! drawn from it. The contract: **any** set of page ids below
//! [`BatchCaps::max_pages`] and slot ids below [`BatchCaps::max_slots`] whose
//! total size is within the budget can be live at once. How the model lays
//! them out (fixed blocks with an id -> block table, a slot split into
//! page-sized per-layer pieces, ...) is its business.
//!
//! # Contract of a pass
//!
//! For every entry of [`BatchForward::eval_batch`]:
//!
//! * the sequence is open and its position is exactly `pos`;
//! * `pages` covers positions `0 .. pos + tokens.len()` (plus one when
//!   `draft`); positions below `pos` were written by earlier passes (or by a
//!   [`BatchForward::copy_page`]) and are read only; the slots the entry writes
//!   have not been written since the page was last handed out;
//! * a sequence appears at most once per pass, and the sum of rows
//!   (`tokens.len()`, plus one per drafted entry) is at most
//!   [`BatchCaps::max_rows`];
//! * **the results of an entry do not depend on the other entries** (the
//!   correctness rule of section 4: the arithmetic regime is chosen per
//!   [`RowKind`], never per pass).

use decodrs_api::Logits;

/// A live sequence, named by the scheduler.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SeqId(pub u32);

/// A key/value cache page (`page_size` positions of every attention layer).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PageId(pub u32);

impl PageId {
    /// Zero-copy view of a `&[PageId]` slice as raw `u32` page indices.
    #[inline]
    pub fn as_raw_slice(pages: &[PageId]) -> &[u32] {
        // SAFETY: `PageId` is `#[repr(transparent)]` over `u32`.
        unsafe { std::slice::from_raw_parts(pages.as_ptr() as *const u32, pages.len()) }
    }
}

/// A recurrent-state slot.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SlotId(pub u32);

impl SlotId {
    /// Zero-copy view of a `&[SlotId]` slice as raw `u32` slot indices.
    #[inline]
    pub fn as_raw_slice(slots: &[SlotId]) -> &[u32] {
        // SAFETY: `SlotId` is `#[repr(transparent)]` over `u32`.
        unsafe { std::slice::from_raw_parts(slots.as_ptr() as *const u32, slots.len()) }
    }
}

/// What a [`BatchForward`] can do and what its memory costs.
#[derive(Clone, Debug, PartialEq)]
pub struct BatchCaps {
    pub n_ctx: usize,
    pub n_vocab: usize,
    /// Rows per pass (tokens of all entries plus draft rows).
    pub max_rows: usize,
    /// Positions per page.
    pub page_size: usize,
    /// Bytes of one page (all attention layers, draft head included).
    pub page_bytes: u64,
    /// Bytes of one state slot; 0 = the model has no recurrent state, so
    /// slots are never used and a sequence can be forked at any position.
    pub state_bytes: u64,
    /// The pool pages and slots are drawn from.
    pub budget_bytes: u64,
    /// The model has a draft head ([`SeqRows::draft`] may produce a guess).
    pub draft: bool,
}

impl BatchCaps {
    pub fn has_state(&self) -> bool {
        self.state_bytes > 0
    }
    /// Page ids are below this.
    pub fn max_pages(&self) -> usize {
        (self.budget_bytes / self.page_bytes.max(1)) as usize
    }
    /// Slot ids are below this (0 without recurrent state).
    pub fn max_slots(&self) -> usize {
        if self.has_state() {
            (self.budget_bytes / self.state_bytes) as usize
        } else {
            0
        }
    }
}

/// The arithmetic regime of an entry's rows (section 4: a property of the
/// row, not of the pass).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowKind {
    /// Prompt tokens: the fixed-point (tensor-core) linears.
    Prefill,
    /// One generated token (plus an optional draft): the exact linears.
    Decode,
}

/// The rows of one sequence in a pass.
#[derive(Clone, Copy, Debug)]
pub struct SeqRows<'a> {
    pub seq: SeqId,
    /// The sequence's current length; `tokens` go to `pos..`.
    pub pos: usize,
    pub tokens: &'a [u32],
    /// The sequence's page table (see the module docs for what it covers).
    pub pages: &'a [PageId],
    pub kind: RowKind,
    /// Decode entries with one token only: also guess the token after it
    /// and evaluate the guess speculatively at `pos + 1` (needs
    /// `pos + 2 <= n_ctx`). The guess stays pending until
    /// [`BatchForward::draft_resolve`].
    pub draft: bool,
    /// `Some(k)`: return the logits after the last token, at least the `k`
    /// best (0 = all; see [`decodrs_api::Forward::eval_k`]). `None`: no logits.
    pub logits: Option<usize>,
}

impl SeqRows<'_> {
    /// Rows this entry occupies in the pass.
    pub fn rows(&self) -> usize {
        self.tokens.len() + self.draft as usize
    }
}

/// Result of one entry of a pass.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SeqOut {
    /// The logits after the entry's last token, if asked for.
    pub logits: Option<Logits>,
    /// With [`SeqRows::draft`]: the guessed token and the logits after it
    /// (as if it had been evaluated normally). `None`: no guess was made.
    pub draft: Option<(u32, Logits)>,
}

/// A model evaluating rows of several sequences per pass.
pub trait BatchForward: Send {
    fn caps(&self) -> BatchCaps;

    /// Open sequence `seq` at position `pos`. `slot` holds its recurrent
    /// state (`None` iff the model has no recurrent state). `from`: a slot to
    /// copy the state from (a checkpoint taken at exactly `pos`); `None`
    /// starts from the empty state, which with recurrent state requires
    /// `pos == 0`. The page table comes with each pass.
    fn seq_open(&mut self, seq: SeqId, slot: Option<SlotId>, from: Option<SlotId>, pos: usize) -> Result<(), String>;

    /// Close `seq`. Its slot then holds its state at its final position, at
    /// rest (an accepted draft folded in), so the scheduler may keep the slot
    /// as a checkpoint without a copy. No draft may be pending.
    fn seq_close(&mut self, seq: SeqId);

    /// Copy the state of `seq` (at rest, at its current position) into slot
    /// `dst`: a checkpoint. No draft may be pending.
    fn save_state(&mut self, seq: SeqId, dst: SlotId) -> Result<(), String>;

    /// Copy positions `0..n` of page `src` into page `dst` (a fork's partly
    /// filled last page). `dst` was just handed out.
    fn copy_page(&mut self, src: PageId, dst: PageId, n: usize) -> Result<(), String>;

    /// Prompts may hold image placeholders this pass resolves (ids with the
    /// top bit set, see `decodrs_model::media`).
    fn takes_images(&self) -> bool {
        false
    }

    /// One pass. Returns one [`SeqOut`] per entry, in order.
    fn eval_batch(&mut self, rows: &[SeqRows<'_>]) -> Result<Vec<SeqOut>, String>;

    /// The fate of the guess of the last pass for `seq`: `accepted` commits
    /// it (the position advances by one more), otherwise it is discarded.
    /// Called once after every pass in which `seq` got a guess, before
    /// anything else touches `seq`.
    fn draft_resolve(&mut self, seq: SeqId, accepted: bool);

    /// The scheduler no longer uses these pages and slots; their ids may be
    /// handed out again after this call. A device needs to do nothing; a
    /// checking implementation poisons them.
    fn release(&mut self, pages: &[PageId], slots: &[SlotId]) {
        let _ = (pages, slots);
    }
}
