//! [`Nv2Backend`] for the multi-sequence pass's per-row ops (`*_rows`, paged
//! attention): each runs on the device of its main input, as one launch
//! there, instead of the trait's per-row defaults (one launch per row, and
//! for paged attention a host round trip and a gather per call).
//!
//! Paged attention reads the pool through a device page table, so the
//! ranges it reads cannot be made current one by one: it reads the pool in
//! place on the query's device. That is sound because an attention layer
//! appends its keys and values (`store_f16*`, routed like any write) and
//! reads them on its own device, and a page copy (`copy`) copies each
//! range on the device that holds it.

use super::Nv2Backend;
use crate::{AttnArgs, Backend, GdnArgs, PagedKv, Result, SeqKv, View};

impl Nv2Backend {
    /// The pool view on device `d`, read in place (see the module docs).
    fn pool_on(&mut self, d: usize, pool: View) -> Result<View> {
        Ok(View { buf: self.inner(pool.buf, d)?, off: pool.off })
    }

    pub(crate) fn store_f16_rows_impl(&mut self, x: View, dsts: &[View], n: usize) -> Result<()> {
        let d = self.pick(x)?;
        let x = self.rd(d, x, dsts.len() * n * 4)?;
        let dsts = dsts.iter().map(|v| self.wr(d, *v, n * 2)).collect::<Result<Vec<_>>>()?;
        self.cur = d;
        self.nv[d].store_f16_rows(x, &dsts, n)
    }

    pub(crate) fn conv_silu_rows_impl(&mut self, x: View, states: &[View], kernel: View, y: View, ch: usize, ks: usize) -> Result<()> {
        let d = self.pick(x)?;
        let rows = states.len();
        let kernel = self.rd(d, kernel, ch * ks * 4)?;
        let x = self.rd(d, x, rows * ch * 4)?;
        let states = states.iter().map(|v| self.rw(d, *v, ch * ks.saturating_sub(1) * 4)).collect::<Result<Vec<_>>>()?;
        let y = self.wr(d, y, rows * ch * 4)?;
        self.cur = d;
        self.nv[d].conv_silu_rows(x, &states, kernel, y, ch, ks)
    }

    pub(crate) fn gdn_delta_rows_impl(&mut self, a: &GdnArgs, gate_stride: usize, states: &[View]) -> Result<()> {
        let d = self.pick(a.qkv)?;
        let rows = states.len();
        let g = self.gdn_args(d, a, rows, gate_stride, rows)?;
        let states = states.iter().map(|v| self.rw(d, *v, a.hv * a.s * a.s * 4)).collect::<Result<Vec<_>>>()?;
        self.cur = d;
        self.nv[d].gdn_delta_rows(&g, gate_stride, &states)
    }

    pub(crate) fn rope_rows_impl(&mut self, x: View, table: View, pos: &[u32], n_head: usize, hd: usize, n_rot: usize) -> Result<()> {
        let d = self.pick(x)?;
        let n_pos = pos.iter().max().map_or(0, |p| *p as usize + 1);
        let table = self.rd(d, table, n_pos * n_rot * 4)?;
        let x = self.rw(d, x, pos.len() * n_head * hd * 4)?;
        self.cur = d;
        self.nv[d].rope_rows(x, table, pos, n_head, hd, n_rot)
    }

    pub(crate) fn attention_paged_impl(&mut self, a: &AttnArgs, pg: &PagedKv, decode: bool) -> Result<()> {
        let d = self.pick(a.q)?;
        let qn = a.n_tok * a.n_head * a.hd * 4;
        let q = self.rd(d, a.q, qn)?;
        let table = self.rd(d, pg.table, a.n_kv.div_ceil(pg.page_rows) * 8)?;
        let pool = self.pool_on(d, pg.pool)?;
        let out = self.wr(d, a.out, qn)?;
        self.cur = d;
        let a = AttnArgs { q, out, k_cache: pool, v_cache: pool, ..*a };
        self.nv[d].attention_paged(&a, &PagedKv { table, pool, ..*pg }, decode)
    }

    pub(crate) fn attention_shared_impl(&mut self, a: &AttnArgs, pg: &PagedKv, seqs: &[SeqKv], shared_keys: usize) -> Result<()> {
        if seqs.is_empty() {
            return Ok(());
        }
        let d = self.pick(a.q)?;
        let qn = seqs.len() * a.n_head * a.hd * 4;
        let q = self.rd(d, a.q, qn)?;
        let seqs = seqs.iter().map(|s| Ok(SeqKv { table: self.rd(d, s.table, s.n_kv.div_ceil(pg.page_rows) * 8)?, ..*s })).collect::<Result<Vec<_>>>()?;
        let table = seqs[0].table;
        let pool = self.pool_on(d, pg.pool)?;
        let out = self.wr(d, a.out, qn)?;
        self.cur = d;
        let a = AttnArgs { q, out, k_cache: pool, v_cache: pool, ..*a };
        self.nv[d].attention_shared(&a, &PagedKv { table, pool, ..*pg }, &seqs, shared_keys)
    }
}
