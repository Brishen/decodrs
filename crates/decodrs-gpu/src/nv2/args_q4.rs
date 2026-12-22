//! Argument translation of the shared pieces of the [`crate::q4`] ops on
//! [`Nv2Backend`]: the device an op runs on, rows, per-sequence state
//! blocks, page tables, combine inputs.

use super::Nv2Backend;
use crate::q4::{ConvState, InkRows, KvPages, Q4Add, Q4HcLo, Q4HcPost, Q4HcPre, Q4Out, Q4Pages, Qwen4Ops};
use crate::{Backend, Buf, Result, View};

impl Nv2Backend {
    /// The device of an op whose anchor is `v`: a weight's (or a
    /// [`crate::q4::Qwen4Ops::q4_load_dense`] parameter's) home, else where
    /// `v` is current.
    pub(crate) fn q4_dev(&self, v: View) -> Result<usize> {
        match self.entry(v.buf)?.home {
            Some(_) => Ok(self.home(v.buf)?.0),
            None => self.pick(v),
        }
    }

    /// [`crate::q4::Qwen4Ops::q4_load_dense`]: on the device of the part being placed.
    pub(crate) fn q4_load_dense_impl(&mut self, data: &[u8]) -> Result<Buf> {
        let d = self.place;
        let inner = self.nv[d].alloc(data.len().max(4))?;
        if let Err(e) = self.nv[d].upload_verified(inner.into(), data, "q4 dense") {
            self.nv[d].free(inner)?;
            return Err(e);
        }
        self.register_weights(d, inner)
    }

    pub(crate) fn q4_rows(&mut self, d: usize, r: &InkRows) -> Result<InkRows> {
        let pos = self.rd(d, r.pos, r.n_rows * 4)?;
        let seq = self.rd(d, r.seq, r.n_rows * 4)?;
        let span = self.rd(d, r.span, r.n_seqs * 8)?;
        Ok(InkRows { pos, seq, span, ..*r })
    }

    /// The whole pool from `v` on, read and written on `d`.
    fn q4_pool(&mut self, d: usize, v: View, write: bool) -> Result<View> {
        let size = self.size_of(v.buf)?;
        let bytes = size.checked_sub(v.off).ok_or_else(|| {
            crate::Error::Shape(format!("pool offset {} exceeds buffer of {} bytes", v.off, size))
        })?;
        if write {
            self.rw(d, v, bytes)
        } else {
            self.rd(d, v, bytes)
        }
    }

    pub(crate) fn q4_state(&mut self, d: usize, s: &ConvState, n_seqs: usize) -> Result<ConvState> {
        let blocks = self.rd(d, s.blocks, n_seqs * 4)?;
        let pool = self.q4_pool(d, s.pool, true)?;
        Ok(ConvState { pool, blocks, ..*s })
    }

    pub(crate) fn q4_pages(&mut self, d: usize, c: &Q4Pages, n_seqs: usize, write: bool) -> Result<Q4Pages> {
        let table = self.rd(d, c.kv.table, n_seqs * c.kv.table_stride * 4)?;
        let pool = self.q4_pool(d, c.kv.pool, write)?;
        Ok(Q4Pages { kv: KvPages { pool, table, ..c.kv }, ..*c })
    }

    pub(crate) fn q4_add(&mut self, d: usize, a: &Q4Add, n_rows: usize, n: usize, hc: usize) -> Result<Q4Add> {
        let out = match a.out {
            Q4Out::Plain(v) => Q4Out::Plain(self.rd(d, v, n_rows * n * 4)?),
            Q4Out::Moe { src, wts, k, shared, sgate } => Q4Out::Moe {
                src: self.rd(d, src, n_rows * k * n * 4)?,
                wts: self.rd(d, wts, n_rows * k * 4)?,
                k,
                shared: self.rd(d, shared, n_rows * n * 4)?,
                sgate: self.rd(d, sgate, n_rows * 4)?,
            },
        };
        Ok(Q4Add { out, inj: self.rd(d, a.inj, n_rows * hc * 4)? })
    }

    /// The quantized mixer's glue ops: on the card of the gamma (pre), or
    /// where their input is current (lo, post).
    pub(crate) fn q4_hc_pre_fw(&mut self, a: &Q4HcPre) -> Result<()> {
        let d = self.q4_dev(a.norm)?;
        let (nr, w) = (a.n_rows, a.hc * a.n);
        let add = match &a.add {
            Some(x) => Some(self.q4_add(d, x, nr, a.n, a.hc)?),
            None => None,
        };
        let res = if add.is_some() { self.rw(d, a.res, nr * w * 4)? } else { self.rd(d, a.res, nr * w * 4)? };
        let norm = self.rd(d, a.norm, w * 4)?;
        let xn = self.wr(d, a.xn, nr * w * 4)?;
        self.cur = d;
        self.nv[d].q4_hc_pre(&Q4HcPre { res, add, norm, xn, ..*a })
    }

    pub(crate) fn q4_hc_lo_fw(&mut self, a: &Q4HcLo) -> Result<()> {
        let d = self.q4_dev(a.lo)?;
        let lo = self.rw(d, a.lo, a.n_rows * a.rank * 4)?;
        let inj = match a.inj {
            Some(v) => Some(self.rw(d, v, a.n_rows * a.hc * 4)?),
            None => None,
        };
        self.cur = d;
        self.nv[d].q4_hc_lo(&Q4HcLo { lo, inj, ..*a })
    }

    pub(crate) fn q4_hc_post_fw(&mut self, a: &Q4HcPost) -> Result<()> {
        let d = self.q4_dev(a.g)?;
        let w = a.n_rows * a.hc * a.n * 4;
        let xn = self.rd(d, a.xn, w)?;
        let g = self.rd(d, a.g, w)?;
        let cur = self.wr(d, a.cur, a.n_rows * a.n * 4)?;
        self.cur = d;
        self.nv[d].q4_hc_post(&Q4HcPost { xn, g, cur, ..*a })
    }

    /// The quantized mixer on the card of its matrices (all on one card).
    pub(crate) fn q4_mix_q_fw(&mut self, a: &crate::q4::Q4MixQ) -> Result<()> {
        let (d, down) = self.qmat_on(&a.down)?;
        let (du, up) = self.qmat_on(&a.up)?;
        let inject = match &a.inject {
            Some(w) => {
                let (di, wi) = self.qmat_on(w)?;
                if di != d {
                    return Err(crate::Error::Shape("q4_mix_q: matrices on different cards".into()));
                }
                Some(wi)
            }
            None => None,
        };
        if du != d {
            return Err(crate::Error::Shape("q4_mix_q: matrices on different cards".into()));
        }
        let (nr, w) = (a.n_rows, a.hc * a.n);
        let add = match &a.add {
            Some(x) => Some(self.q4_add(d, x, nr, a.n, a.hc)?),
            None => None,
        };
        let res = if add.is_some() { self.rw(d, a.res, nr * w * 4)? } else { self.rd(d, a.res, nr * w * 4)? };
        let norm = self.rd(d, a.norm, w * 4)?;
        let cur = self.wr(d, a.cur, nr * a.n * 4)?;
        let inj = if inject.is_some() { self.wr(d, a.inj, nr * a.hc * 4)? } else { a.inj };
        let xn = self.wr(d, a.xn, nr * w * 4)?;
        let lo = self.wr(d, a.lo, nr * a.down.rows * 4)?;
        let g = self.wr(d, a.g, nr * w * 4)?;
        self.cur = d;
        self.nv[d].q4_mix_q(&crate::q4::Q4MixQ { res, add, norm, down, inject, up, cur, inj, xn, lo, g, ..*a })
    }
}
