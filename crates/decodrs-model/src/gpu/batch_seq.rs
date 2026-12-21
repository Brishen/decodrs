//! Multi-sequence serving: opening, forking and closing sequences, and the
//! device page table (see `batch.rs` for the memory they live in).

use decodrs_gpu::{Backend, View};

use super::batch::{dev, Batch, Seq};
use super::GpuModel;

impl<B: Backend> GpuModel<B> {
    /// Open `seq` at `pos` on state slot `slot`: a copy of slot `from` (a
    /// checkpoint taken at `pos`), or the empty state (`pos` must be 0).
    pub fn batch_seq_open(&mut self, b: &mut Batch, seq: u32, slot: u32, from: Option<u32>, pos: usize) -> Result<(), String> {
        if b.seqs.contains_key(&seq) {
            return Err(format!("batch: sequence {seq} is already open"));
        }
        if from.is_none() && pos != 0 {
            return Err("batch: a sequence without a checkpoint starts at position 0".into());
        }
        let (cb, sb) = (self.hp.conv_state_len() * 4, self.hp.gdn_state_len() * 4);
        let dst = b.pieces(slot, cb, sb)?;
        match from {
            Some(f) if f != slot => {
                let src = b.pieces(f, cb, sb)?;
                for ((s, n), (d, _)) in src.iter().zip(&dst) {
                    self.be.copy(b.pool.at(*s), b.pool.at(*d), *n).map_err(dev)?;
                }
            }
            Some(_) => {}
            None => {
                for (d, n) in &dst {
                    self.be.zero(b.pool.at(*d), *n).map_err(dev)?;
                }
            }
        }
        let tbl = b.tbl_free.pop().ok_or("batch: too many open sequences")?;
        let rope_off = from.and_then(|f| b.slot_rope.get(&f).copied()).unwrap_or(0);
        b.seqs.insert(seq, Seq { slot, pos, rope_off, tbl, pages: Vec::new() });
        Ok(())
    }

    /// Close `seq`; its slot keeps its state.
    pub fn batch_seq_close(&mut self, b: &mut Batch, seq: u32) {
        if let Some(s) = b.seqs.remove(&seq) {
            b.slot_rope.insert(s.slot, s.rope_off);
            b.tbl_free.push(s.tbl);
        }
    }

    /// Copy the state of `seq` into slot `dst` (a checkpoint).
    pub fn batch_save_state(&mut self, b: &mut Batch, seq: u32, dst: u32) -> Result<(), String> {
        let (slot, rope_off) = b.seqs.get(&seq).map(|s| (s.slot, s.rope_off)).ok_or_else(|| format!("batch: unknown sequence {seq}"))?;
        b.slot_rope.insert(dst, rope_off);
        let (cb, sb) = (self.hp.conv_state_len() * 4, self.hp.gdn_state_len() * 4);
        let (src, dst) = (b.pieces(slot, cb, sb)?, b.pieces(dst, cb, sb)?);
        for ((s, n), (d, _)) in src.iter().zip(&dst) {
            self.be.copy(b.pool.at(*s), b.pool.at(*d), *n).map_err(dev)?;
        }
        Ok(())
    }

    /// Copy page `src` into page `dst` (a fork's partly filled last page).
    pub fn batch_copy_page(&mut self, b: &mut Batch, src: u32, dst: u32) -> Result<(), String> {
        let (s, d) = (b.page_off(src)?, b.page_off(dst)?);
        let bytes = b.kv_at.last().map(|(_, v)| v + (v - b.kv_at[b.kv_at.len() - 1].0)).unwrap_or(0);
        self.be.copy(b.pool.at(s), b.pool.at(d), bytes).map_err(dev)
    }

    /// The scheduler no longer uses these pages and slots.
    pub fn batch_release(&mut self, b: &mut Batch, pages: &[u32], slots: &[u32]) {
        for p in pages {
            if let Some(u) = b.page_unit.remove(p) {
                b.free.push(u);
            }
        }
        for s in slots {
            b.slot_rope.remove(s);
            if let Some(us) = b.slot_units.remove(s) {
                b.free.extend(us);
            }
        }
    }

    /// Bring `seq`'s row of the device page table in line with `pages`
    /// (the first `need` of them). Nothing is queued on the device between
    /// passes, so the upload cannot race a kernel.
    pub(super) fn batch_table(&mut self, b: &mut Batch, seq: u32, pages: &[u32], need: usize) -> Result<View, String> {
        if need > pages.len() || need > b.tbl_cap {
            return Err(format!("batch: sequence {seq} needs {need} pages, its entry brings {} (the table holds {})", pages.len(), b.tbl_cap));
        }
        let row = b.seqs[&seq].tbl;
        let have = b.seqs[&seq].pages.clone();
        let lo = (0..need).find(|i| have.get(*i) != Some(&pages[*i]));
        if let Some(lo) = lo {
            let mut raw = Vec::with_capacity((need - lo) * 8);
            for p in &pages[lo..need] {
                raw.extend_from_slice(&(b.page_off(*p)? as u64).to_le_bytes());
            }
            self.be.upload(b.tbl.at((row * b.tbl_cap + lo) * 8), &raw).map_err(dev)?;
            let s = b.seqs.get_mut(&seq).unwrap();
            s.pages.truncate(lo);
            s.pages.extend_from_slice(&pages[lo..need]);
        }
        Ok(b.tbl.at(row * b.tbl_cap * 8))
    }
}
