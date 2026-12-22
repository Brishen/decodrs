//! The page allocator: fixed-size pages and recurrent-state slots drawn from
//! one byte budget, pages reference-counted, page tables per holder.
//!
//! A holder (a live sequence or a checkpoint) owns a [`PageTable`]; each entry
//! is one reference. A page is freed when its last reference goes. Rules the
//! scheduler keeps (and the fake model checks):
//!
//! * a page has at most one *writer*: the live sequence whose position lies
//!   inside or at the end of it. Every other holder only reads positions
//!   below its own length, which the writer never rewrites (append only);
//! * a fork copies the partly filled last page ([`Allocator::fork`]) and
//!   shares the full ones, so the fork is the writer of its own copy;
//! * a checkpoint of a live sequence shares even the partly filled last page
//!   ([`Allocator::share`]): it reads positions below its length only, and the
//!   sequence keeps appending above.
//!
//! Freed ids are reported once ([`Allocator::take_freed`]) so the device can
//! be told before they are handed out again; handing out an id while freed
//! ids are unreported is a bug (debug assertion).

use crate::forward::{PageId, SlotId};

/// The pages of one holder, in position order: page `i` holds positions
/// `i * page_size ..`.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct PageTable {
    pages: Vec<PageId>,
}

impl PageTable {
    pub fn pages(&self) -> &[PageId] {
        &self.pages
    }
    pub fn len(&self) -> usize {
        self.pages.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }
}

/// A page copy a fork needs: positions `0..n` of `src` into `dst`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageCopy {
    pub src: PageId,
    pub dst: PageId,
    pub n: usize,
}

#[derive(Clone, Debug)]
pub struct Allocator {
    page_size: usize,
    page_bytes: u64,
    state_bytes: u64,
    budget: u64,
    max_pages: usize,
    max_slots: usize,
    /// Reference count per page id ever handed out (0 = free).
    refs: Vec<u32>,
    free_pages: Vec<PageId>,
    slot_used: Vec<bool>,
    free_slots: Vec<SlotId>,
    n_pages: usize,
    n_slots: usize,
    freed_pages: Vec<PageId>,
    freed_slots: Vec<SlotId>,
    peak_bytes: u64,
}

/// Positions -> pages.
pub fn pages_for(positions: usize, page_size: usize) -> usize {
    positions.div_ceil(page_size)
}

impl Allocator {
    pub fn new(page_size: usize, page_bytes: u64, state_bytes: u64, budget: u64) -> Self {
        assert!(page_size > 0 && page_bytes > 0, "pages must have a size");
        let max_pages = (budget / page_bytes) as usize;
        let max_slots = budget.checked_div(state_bytes).unwrap_or(0) as usize;
        Self {
            page_size,
            page_bytes,
            state_bytes,
            budget,
            max_pages,
            max_slots,
            refs: Vec::new(),
            free_pages: Vec::new(),
            slot_used: Vec::new(),
            free_slots: Vec::new(),
            n_pages: 0,
            n_slots: 0,
            freed_pages: Vec::new(),
            freed_slots: Vec::new(),
            peak_bytes: 0,
        }
    }

    pub fn page_size(&self) -> usize {
        self.page_size
    }
    pub fn page_bytes(&self) -> u64 {
        self.page_bytes
    }
    pub fn state_bytes(&self) -> u64 {
        self.state_bytes
    }
    pub fn budget(&self) -> u64 {
        self.budget
    }
    pub fn has_state(&self) -> bool {
        self.state_bytes > 0
    }
    /// Pages and slots held, in bytes.
    pub fn used_bytes(&self) -> u64 {
        self.n_pages as u64 * self.page_bytes + self.n_slots as u64 * self.state_bytes
    }
    pub fn free_bytes(&self) -> u64 {
        self.budget - self.used_bytes()
    }
    pub fn peak_bytes(&self) -> u64 {
        self.peak_bytes
    }
    pub fn n_pages(&self) -> usize {
        self.n_pages
    }
    pub fn n_slots(&self) -> usize {
        self.n_slots
    }
    pub fn refs(&self, p: PageId) -> u32 {
        self.refs.get(p.0 as usize).copied().unwrap_or(0)
    }
    pub fn slot_live(&self, s: SlotId) -> bool {
        self.slot_used.get(s.0 as usize).copied().unwrap_or(false)
    }

    fn bump_peak(&mut self) {
        self.peak_bytes = self.peak_bytes.max(self.used_bytes());
    }

    /// Ids freed since the last call (to tell the device).
    pub fn take_freed(&mut self) -> (Vec<PageId>, Vec<SlotId>) {
        (std::mem::take(&mut self.freed_pages), std::mem::take(&mut self.freed_slots))
    }
    pub fn has_unreported_frees(&self) -> bool {
        !self.freed_pages.is_empty() || !self.freed_slots.is_empty()
    }

    /// A new page with one reference, if the budget allows.
    pub fn alloc_page(&mut self) -> Option<PageId> {
        debug_assert!(!self.has_unreported_frees(), "freed ids must be reported before allocating");
        if self.used_bytes() + self.page_bytes > self.budget {
            return None;
        }
        let p = match self.free_pages.pop() {
            Some(p) => p,
            None => {
                if self.refs.len() >= self.max_pages {
                    return None;
                }
                self.refs.push(0);
                PageId(self.refs.len() as u32 - 1)
            }
        };
        debug_assert_eq!(self.refs[p.0 as usize], 0);
        self.refs[p.0 as usize] = 1;
        self.n_pages += 1;
        self.bump_peak();
        Some(p)
    }

    /// One more reference to a live page.
    pub fn retain(&mut self, p: PageId) {
        let r = &mut self.refs[p.0 as usize];
        assert!(*r > 0, "retain of free page {p:?}");
        *r += 1;
    }

    /// Drop one reference; true when the page was freed.
    pub fn release(&mut self, p: PageId) -> bool {
        let r = &mut self.refs[p.0 as usize];
        assert!(*r > 0, "release of free page {p:?} (double free)");
        *r -= 1;
        if *r == 0 {
            self.n_pages -= 1;
            self.free_pages.push(p);
            self.freed_pages.push(p);
            true
        } else {
            false
        }
    }

    pub fn alloc_slot(&mut self) -> Option<SlotId> {
        debug_assert!(!self.has_unreported_frees(), "freed ids must be reported before allocating");
        if !self.has_state() || self.used_bytes() + self.state_bytes > self.budget {
            return None;
        }
        let s = match self.free_slots.pop() {
            Some(s) => s,
            None => {
                if self.slot_used.len() >= self.max_slots {
                    return None;
                }
                self.slot_used.push(false);
                SlotId(self.slot_used.len() as u32 - 1)
            }
        };
        debug_assert!(!self.slot_used[s.0 as usize]);
        self.slot_used[s.0 as usize] = true;
        self.n_slots += 1;
        self.bump_peak();
        Some(s)
    }

    pub fn free_slot(&mut self, s: SlotId) {
        let u = &mut self.slot_used[s.0 as usize];
        assert!(*u, "free of free slot {s:?}");
        *u = false;
        self.n_slots -= 1;
        self.free_slots.push(s);
        self.freed_slots.push(s);
    }

    // ---- page tables ----

    /// Make `pt` cover `positions`; false (and `pt` unchanged) when the
    /// budget does not allow it.
    pub fn grow(&mut self, pt: &mut PageTable, positions: usize) -> bool {
        let want = pages_for(positions, self.page_size);
        let need = want.saturating_sub(pt.pages.len());
        if need == 0 {
            return true;
        }
        if self.used_bytes() + need as u64 * self.page_bytes > self.budget {
            return false;
        }
        for _ in 0..need {
            match self.alloc_page() {
                Some(p) => pt.pages.push(p),
                None => unreachable!("budget checked"),
            }
        }
        true
    }

    /// Release the pages of `pt` beyond those covering `positions`.
    pub fn truncate(&mut self, pt: &mut PageTable, positions: usize) {
        let keep = pages_for(positions, self.page_size);
        while pt.pages.len() > keep {
            let p = pt.pages.pop().expect("len checked");
            self.release(p);
        }
    }

    /// Release every page of `pt`.
    pub fn release_table(&mut self, pt: &mut PageTable) {
        self.truncate(pt, 0);
    }

    /// A table sharing the pages of `src` that cover `positions`, the partly
    /// filled last one included (for a checkpoint of a live sequence).
    pub fn share(&mut self, src: &PageTable, positions: usize) -> PageTable {
        let n = pages_for(positions, self.page_size);
        assert!(n <= src.pages.len(), "share beyond the source table");
        let pages = src.pages[..n].to_vec();
        for &p in &pages {
            self.retain(p);
        }
        PageTable { pages }
    }

    /// A table for a new sequence forked from `src` at `positions`: the full
    /// pages shared, the partly filled last one copied into a new page (the
    /// returned copy, which the caller performs on the device). `None` when
    /// the budget has no room for the copy.
    pub fn fork(&mut self, src: &PageTable, positions: usize) -> Option<(PageTable, Option<PageCopy>)> {
        let full = positions / self.page_size;
        let part = positions % self.page_size;
        assert!(pages_for(positions, self.page_size) <= src.pages.len(), "fork beyond the source table");
        let copy = if part > 0 {
            let dst = self.alloc_page()?;
            Some(PageCopy { src: src.pages[full], dst, n: part })
        } else {
            None
        };
        let mut pages = src.pages[..full].to_vec();
        for &p in &pages {
            self.retain(p);
        }
        if let Some(c) = copy {
            pages.push(c.dst);
        }
        Some((PageTable { pages }, copy))
    }

    /// Bytes that releasing all of `tables` and `slots` would free (pages
    /// shared with anything else stay).
    pub fn reclaimable(&self, tables: &[&PageTable], slots: usize) -> u64 {
        let mut count = vec![0u32; self.refs.len()];
        let mut pages = 0usize;
        for t in tables {
            for &p in &t.pages {
                let idx = p.0 as usize;
                let c = &mut count[idx];
                *c += 1;
                if *c == self.refs[idx] {
                    pages += 1;
                }
            }
        }
        pages as u64 * self.page_bytes + slots as u64 * self.state_bytes
    }

    /// Check the accounting against every holder: reference counts equal the
    /// references held, no holder refers to a free page, slots held are
    /// exactly the slots in use, bytes equal the sum of what is held.
    pub fn check(&self, tables: &[&PageTable], slots: &[SlotId]) -> Result<(), String> {
        let mut count = vec![0u32; self.refs.len()];
        for t in tables {
            for &p in &t.pages {
                let i = p.0 as usize;
                if i >= count.len() {
                    return Err(format!("{p:?} was never handed out"));
                }
                if self.refs[i] == 0 {
                    return Err(format!("{p:?} is referenced but free"));
                }
                count[i] += 1;
            }
        }
        for (i, (&c, &r)) in count.iter().zip(&self.refs).enumerate() {
            if c != r {
                return Err(format!("page {i}: refcount {r} but {c} references held"));
            }
        }
        let held_pages = count.iter().filter(|&&c| c > 0).count();
        if held_pages != self.n_pages {
            return Err(format!("{} pages counted live, {held_pages} held", self.n_pages));
        }
        let mut seen = vec![false; self.slot_used.len()];
        for &s in slots {
            let i = s.0 as usize;
            if i >= seen.len() || !self.slot_used[i] {
                return Err(format!("{s:?} is held but free"));
            }
            if seen[i] {
                return Err(format!("{s:?} held twice"));
            }
            seen[i] = true;
        }
        if slots.len() != self.n_slots {
            return Err(format!("{} slots counted live, {} held", self.n_slots, slots.len()));
        }
        let bytes = held_pages as u64 * self.page_bytes + slots.len() as u64 * self.state_bytes;
        if bytes != self.used_bytes() || bytes > self.budget {
            return Err(format!("accounting {} bytes, held {bytes}, budget {}", self.used_bytes(), self.budget));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn alloc() -> Allocator {
        // 10 pages of 4 positions, or slots of 3 pages each
        Allocator::new(4, 100, 300, 1000)
    }

    fn drain(a: &mut Allocator) {
        a.take_freed();
    }

    #[test]
    fn budget_is_shared_by_pages_and_slots() {
        let mut a = alloc();
        let s1 = a.alloc_slot().unwrap();
        let s2 = a.alloc_slot().unwrap();
        let s3 = a.alloc_slot().unwrap();
        assert!(a.alloc_slot().is_none());
        let p = a.alloc_page().unwrap();
        assert!(a.alloc_page().is_none());
        assert_eq!(a.used_bytes(), 1000);
        a.free_slot(s2);
        drain(&mut a);
        let ps: Vec<_> = (0..3).map(|_| a.alloc_page().unwrap()).collect();
        assert!(a.alloc_page().is_none());
        a.release(p);
        for q in ps {
            a.release(q);
        }
        a.free_slot(s1);
        a.free_slot(s3);
        assert_eq!(a.used_bytes(), 0);
        a.check(&[], &[]).unwrap();
    }

    #[test]
    fn fork_shares_full_pages_and_copies_the_partial_one() {
        let mut a = alloc();
        let mut t = PageTable::default();
        assert!(a.grow(&mut t, 10)); // 3 pages: 4 + 4 + 2
        assert_eq!(t.len(), 3);
        let ck = a.share(&t, 10);
        let (f, copy) = a.fork(&ck, 10).unwrap();
        assert_eq!(copy, Some(PageCopy { src: t.pages()[2], dst: f.pages()[2], n: 2 }));
        assert_eq!(&f.pages()[..2], &t.pages()[..2]);
        assert_eq!(a.refs(t.pages()[0]), 3);
        assert_eq!(a.refs(t.pages()[2]), 2);
        assert_eq!(a.n_pages(), 4);
        // a fork at a page boundary copies nothing
        let (g, c2) = a.fork(&t, 8).unwrap();
        assert_eq!(c2, None);
        assert_eq!(g.len(), 2);
        a.check(&[&t, &ck, &f, &g], &[]).unwrap();
        let (mut t, mut ck, mut f, mut g) = (t, ck, f, g);
        for x in [&mut t, &mut ck, &mut f, &mut g] {
            a.release_table(x);
        }
        assert_eq!(a.used_bytes(), 0);
        a.check(&[], &[]).unwrap();
    }

    #[test]
    fn no_page_freed_while_referenced() {
        let mut a = alloc();
        let mut t = PageTable::default();
        a.grow(&mut t, 8);
        let mut c = a.share(&t, 5);
        a.release_table(&mut t);
        // both pages still referenced by the checkpoint
        assert_eq!(a.n_pages(), 2);
        let (fp, _) = a.take_freed();
        assert!(fp.is_empty());
        a.check(&[&c], &[]).unwrap();
        a.release_table(&mut c);
        let (fp, _) = a.take_freed();
        assert_eq!(fp.len(), 2);
    }

    #[test]
    fn grow_is_all_or_nothing_and_truncate_frees() {
        let mut a = alloc();
        let mut t = PageTable::default();
        assert!(!a.grow(&mut t, 41));
        assert!(t.is_empty());
        assert!(a.grow(&mut t, 40));
        a.truncate(&mut t, 13);
        assert_eq!(t.len(), 4);
        assert_eq!(a.n_pages(), 4);
        a.check(&[&t], &[]).unwrap();
    }

    #[test]
    fn check_catches_bad_accounting() {
        let mut a = alloc();
        let mut t = PageTable::default();
        a.grow(&mut t, 4);
        let ghost = PageTable { pages: t.pages.clone() };
        assert!(a.check(&[&t, &ghost], &[]).is_err());
        assert!(a.check(&[], &[]).is_err());
        let s = a.alloc_slot().unwrap();
        assert!(a.check(&[&t], &[]).is_err());
        assert!(a.check(&[&t], &[s, s]).is_err());
        a.check(&[&t], &[s]).unwrap();
    }

    #[test]
    fn reclaimable_counts_only_unshared_pages() {
        let mut a = alloc();
        let mut t = PageTable::default();
        a.grow(&mut t, 8);
        let c = a.share(&t, 6);
        assert_eq!(a.reclaimable(&[&c], 1), 300);
        assert_eq!(a.reclaimable(&[&c, &t], 0), 200);
    }

    /// Random operations against a model of what is held.
    #[test]
    fn random_ops_keep_invariants() {
        let mut x: u64 = 0x9e3779b97f4a7c15;
        let mut rnd = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        let mut a = Allocator::new(3, 10, 25, 400);
        let mut tables: Vec<PageTable> = Vec::new();
        let mut slots: Vec<SlotId> = Vec::new();
        for _ in 0..5000 {
            match rnd(6) {
                0 => {
                    let mut t = PageTable::default();
                    if a.grow(&mut t, rnd(20) as usize) {
                        tables.push(t);
                    }
                }
                1 if !tables.is_empty() => {
                    let i = rnd(tables.len() as u64) as usize;
                    let cover = tables[i].len() * 3;
                    let pos = rnd(cover as u64 + 1) as usize;
                    if let Some((t, _)) = a.fork(&tables[i], pos) {
                        tables.push(t);
                    }
                }
                2 if !tables.is_empty() => {
                    let i = rnd(tables.len() as u64) as usize;
                    let pos = rnd(tables[i].len() as u64 * 3 + 1) as usize;
                    let t = a.share(&tables[i], pos);
                    tables.push(t);
                }
                3 if !tables.is_empty() => {
                    let i = rnd(tables.len() as u64) as usize;
                    let mut t = tables.swap_remove(i);
                    a.release_table(&mut t);
                }
                4 => {
                    if rnd(2) == 0 {
                        if let Some(s) = a.alloc_slot() {
                            slots.push(s);
                        }
                    } else if !slots.is_empty() {
                        let i = rnd(slots.len() as u64) as usize;
                        a.free_slot(slots.swap_remove(i));
                    }
                }
                _ if !tables.is_empty() => {
                    let i = rnd(tables.len() as u64) as usize;
                    let more = tables[i].len() * 3 + rnd(7) as usize;
                    let mut t = std::mem::take(&mut tables[i]);
                    a.grow(&mut t, more);
                    tables[i] = t;
                }
                _ => {}
            }
            a.take_freed();
            let refs: Vec<&PageTable> = tables.iter().collect();
            a.check(&refs, &slots).unwrap();
        }
        for mut t in tables {
            a.release_table(&mut t);
        }
        for s in slots {
            a.free_slot(s);
        }
        assert_eq!(a.used_bytes(), 0);
        a.check(&[], &[]).unwrap();
    }
}
