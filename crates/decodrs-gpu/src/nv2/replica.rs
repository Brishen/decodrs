//! Weights on both devices, and steering ops to one of them
//! ([`crate::Backend::on_replica`], [`crate::Backend::fetch`]).

use std::ffi::c_void;

use super::valid::BOTH;
use super::Nv2Backend;
use crate::nv::{cu, ffi::CUevent};
use crate::{AttnPrep, Backend, Error, PtqMat, Result, View};

impl Nv2Backend {
    pub(crate) fn reserve_impl(&mut self, bytes: usize) -> Result<()> {
        // the split is by parts, not bytes: leave slack, a matrix that does
        // not fit its pool simply gets its own allocation
        if self.opts.replicate {
            self.nv[0].reserve_weights(bytes)?;
            return self.nv[1].reserve_weights(bytes);
        }
        let first = (bytes as f64 * self.opts.split as f64) as usize;
        self.nv[0].reserve_weights(first + bytes / 16)?;
        self.nv[1].reserve_weights(bytes - first + bytes / 8)
    }

    pub(crate) fn on_replica_impl(&mut self, r: Option<usize>) -> Result<()> {
        if r.is_some_and(|r| r >= self.replicas()) {
            return Err(Error::Shape(format!("nv2: no replica {:?}", r)));
        }
        self.hint = r;
        Ok(())
    }

    /// Flush deferred pass-replay queues on both devices back-to-back so
    /// paired cross-GPU kernels launch together without deadlocking.
    pub(crate) fn flush_both(&mut self) -> Result<()> {
        self.pending_mapped_ar = false;
        self.nv[0].flush_deferred()?;
        self.nv[1].flush_deferred()
    }

    pub(crate) fn on_device_impl(&mut self, d: Option<usize>) -> Result<()> {
        if d.is_some_and(|d| d >= 2) {
            return Err(Error::Shape(format!("nv2: no device {:?}", d)));
        }
        // Flush the previous device's sub-layer immediately so it starts
        // running while the host queues the peer's sub-layer.
        if let Some(prev) = self.hint {
            if d != Some(prev) {
                self.nv[prev].flush_deferred()?;
            }
        }
        self.hint = d;
        Ok(())
    }

    pub(crate) fn mirror_impl(&mut self, v: View, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.rd(0, v, bytes)?;
        self.rd(1, v, bytes)?;
        Ok(())
    }

    /// Full-duplex two-GPU all-reduce + residual add:
    /// `x[i] = (t0[i] + t1[i]) + x[i]` computed identically on both GPUs,
    /// leaving `x` valid on both devices.
    pub(crate) fn all_reduce_add_impl(&mut self, t0: View, t1: View, x: View, n: usize) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let bytes = n * 4;
        self.check(t0, bytes)?;
        self.check(t1, bytes)?;
        self.check(x, bytes)?;

        let v_t0 = self.rd(0, t0, bytes)?;
        let v_t1 = self.rd(1, t1, bytes)?;
        let v_x0 = self.rd(0, x, bytes)?;
        let v_x1 = self.rd(1, x, bytes)?;

        // Fast zero-copy mapped host-memory single-kernel all-reduce for small
        // payloads (decode & speculative batches <= 512 KiB): eliminates all
        // cross-context cuEventRecord / cuStreamWaitEvent / DMA engine overhead.
        const AR_MAPPED_MAX: usize = 512 << 10;
        if self.ar_mapped_mode && self.async_copy && bytes <= AR_MAPPED_MAX && n.is_multiple_of(4) {
            let pt0 = self.nv[0].ptr(v_t0, bytes)?;
            let pt1 = self.nv[1].ptr(v_t1, bytes)?;
            let px0 = self.nv[0].ptr(v_x0, bytes)?;
            let px1 = self.nv[1].ptr(v_x1, bytes)?;
            if (pt0 | pt1 | px0 | px1).is_multiple_of(16) {
                if self.ar_mapped_host == 0 {
                    self.flush_both()?;
                    let total = 4 * AR_MAPPED_MAX + 4096;
                    let hp = self.nv[0].alloc_host_mapped(total)?;
                    let d0 = self.nv[0].host_device_ptr(hp)?;
                    let d1 = match self.nv[1].host_device_ptr(hp) {
                        Ok(d) => d,
                        Err(e) => {
                            self.nv[0].free_host(hp);
                            return Err(e);
                        }
                    };
                    self.ar_mapped_host = hp as usize;
                    self.ar_mapped_dev = [d0, d1];
                }
                if self.ar_mapped_seq == u32::MAX {
                    self.drain()?;
                    unsafe {
                        let base = (self.ar_mapped_host as *mut u8).add(4 * AR_MAPPED_MAX);
                        std::ptr::write_bytes(base, 0, 256);
                    }
                    self.ar_mapped_seq = 0;
                }
                self.settle(0, x.buf, x.off, x.off + bytes)?;
                self.settle(1, x.buf, x.off, x.off + bytes)?;
                let seq = self.ar_mapped_seq + 1;
                self.ar_mapped_seq = seq;
                let slot = (seq & 1) as u64;
                let off0 = slot * AR_MAPPED_MAX as u64;
                let off1 = (2 + slot) * AR_MAPPED_MAX as u64;
                let f0_off = (4 * AR_MAPPED_MAX) as u64;
                let f1_off = f0_off + 128;
                let [d0, d1] = self.ar_mapped_dev;
                let n4 = n / 4;
                let f16 = self.ar_f16_mode && bytes >= (64 << 10);
                let t_start = std::time::Instant::now();
                self.nv[0].all_reduce_add_mapped(pt0, px0, d0 + off0, d0 + off1, d0 + f0_off, d0 + f1_off, seq, n4, f16)?;
                self.nv[1].all_reduce_add_mapped(pt1, px1, d1 + off1, d1 + off0, d1 + f1_off, d1 + f0_off, seq, n4, f16)?;
                self.flush_both()?;
                self.last_was_wr = true;
                if !self.unread.is_empty() {
                    self.unread.retain(|u| !(u.buf == x.buf.0 && u.off < x.off + bytes && x.off < u.off + u.len));
                }
                let e = self.entry_mut(x.buf)?;
                e.valid.set(x.off, x.off + bytes, BOTH);
                e.param = false;
                self.stats.peer_copies += 2;
                self.stats.peer_bytes += 2 * bytes as u64;
                self.stats.peer_host_ns += t_start.elapsed().as_nanos() as u64;
                return Ok(());
            }
        }

        if self.pending_mapped_ar {
            self.flush_both()?;
        }

        // Grow per-device peer receive scratch if needed (8 MiB floor avoids reallocs).
        if self.ar_dev[0].is_none_or(|(_, cap)| cap < bytes) {
            self.drain()?;
            let cap = bytes.max(8 << 20);
            for d in 0..2 {
                if let Some((old, _)) = self.ar_dev[d].take() {
                    self.nv[d].free(old)?;
                }
                let b = self.nv[d].alloc(cap)?;
                self.ar_dev[d] = Some((b, cap));
            }
        }
        let use_f16 = self.ar_host_mode && self.async_copy && self.ar_f16_mode && bytes > AR_MAPPED_MAX;
        let xbytes = if use_f16 { n * 2 } else { bytes };
        if use_f16 && self.ar_send[0].is_none_or(|(_, cap)| cap < xbytes) {
            self.drain()?;
            let cap = xbytes.max(4 << 20);
            for d in 0..2 {
                if let Some((old, _)) = self.ar_send[d].take() {
                    self.nv[d].free(old)?;
                }
                let b = self.nv[d].alloc(cap)?;
                self.ar_send[d] = Some((b, cap));
            }
        }
        if self.ar_host_mode && self.async_copy && self.ar_host_cap < xbytes {
            self.drain()?;
            for p in &mut self.ar_host {
                if *p != 0 {
                    self.nv[0].free_host(*p as *mut c_void);
                    *p = 0;
                }
            }
            let cap = xbytes.max(8 << 20);
            let h0 = self.nv[0].alloc_host_portable(cap)?;
            let h1 = match self.nv[0].alloc_host_portable(cap) {
                Ok(p) => p,
                Err(e) => {
                    self.nv[0].free_host(h0);
                    return Err(e);
                }
            };
            self.ar_host = [h0 as usize, h1 as usize];
            self.ar_host_cap = cap;
        }

        // Flush any deferred pass-replay queues on both cards so both GPUs
        // compute `t0` and `t1` concurrently before the exchange.
        self.nv[0].flush_deferred()?;
        self.nv[1].flush_deferred()?;
        self.settle(0, x.buf, x.off, x.off + bytes)?;
        self.settle(1, x.buf, x.off, x.off + bytes)?;
        if self.nv[0].events_used().max(self.nv[1].events_used()) >= 4096 {
            self.drain()?;
        }

        let t_start = std::time::Instant::now();
        let dst0_buf = self.ar_dev[0].unwrap().0;
        let dst1_buf = self.ar_dev[1].unwrap().0;
        let pd0 = self.nv[0].ptr(dst0_buf.into(), xbytes)?;
        let pd1 = self.nv[1].ptr(dst1_buf.into(), xbytes)?;

        if use_f16 {
            // Pipelined 4-chunk full-duplex f16 exchange for large prefill payloads:
            // halves PCIe bytes and overlaps DtoH(chunk k+1) with HtoD(chunk k).
            let send0_buf = self.ar_send[0].unwrap().0;
            let send1_buf = self.ar_send[1].unwrap().0;
            self.nv[0].store_f16(v_t0, send0_buf.into(), n)?;
            self.nv[1].store_f16(v_t1, send1_buf.into(), n)?;
            let ps0 = self.nv[0].ptr(send0_buf.into(), xbytes)?;
            let ps1 = self.nv[1].ptr(send1_buf.into(), xbytes)?;
            let ev0 = self.nv[0].record_event()?;
            let ev1 = self.nv[1].record_event()?;
            let h0 = self.ar_host[0] as *mut u8;
            let h1 = self.ar_host[1] as *mut u8;
            let n_chunks = if xbytes >= (256 << 10) { 4 } else { 1 };
            let chunk = (xbytes.div_ceil(n_chunks) + 255) & !255;
            let mut last_dtoh0 = std::ptr::null_mut();
            let mut last_dtoh1 = std::ptr::null_mut();
            let mut last_got0 = std::ptr::null_mut();
            let mut last_got1 = std::ptr::null_mut();
            let mut off = 0usize;
            while off < xbytes {
                let len = (xbytes - off).min(chunk);
                let first = off == 0;
                let h0p = unsafe { h0.add(off) as *mut c_void };
                let h1p = unsafe { h1.add(off) as *mut c_void };
                last_dtoh0 = if first && self.ar_host_free[0] != 0 {
                    let after = [ev0, self.ar_host_free[0] as CUevent];
                    self.nv[0].copy_to_host_async(h0p, ps0 + off as u64, len, &after)?
                } else if first {
                    self.nv[0].copy_to_host_async(h0p, ps0 + off as u64, len, &[ev0])?
                } else {
                    self.nv[0].copy_to_host_async(h0p, ps0 + off as u64, len, &[])?
                };
                last_dtoh1 = if first && self.ar_host_free[1] != 0 {
                    let after = [ev1, self.ar_host_free[1] as CUevent];
                    self.nv[1].copy_to_host_async(h1p, ps1 + off as u64, len, &after)?
                } else if first {
                    self.nv[1].copy_to_host_async(h1p, ps1 + off as u64, len, &[ev1])?
                } else {
                    self.nv[1].copy_to_host_async(h1p, ps1 + off as u64, len, &[])?
                };
                last_got1 = if first {
                    self.nv[0].copy_from_host_async(pd0 + off as u64, h1p, len, &[ev0, last_dtoh1])?
                } else {
                    self.nv[0].copy_from_host_async(pd0 + off as u64, h1p, len, &[last_dtoh1])?
                };
                last_got0 = if first {
                    self.nv[1].copy_from_host_async(pd1 + off as u64, h0p, len, &[ev1, last_dtoh0])?
                } else {
                    self.nv[1].copy_from_host_async(pd1 + off as u64, h0p, len, &[last_dtoh0])?
                };
                off += len;
            }
            self.ar_host_free = [last_got0 as usize, last_got1 as usize];
            self.nv[0].wait_event(last_got1)?;
            self.nv[0].wait_event(last_dtoh0)?;
            self.nv[1].wait_event(last_got0)?;
            self.nv[1].wait_event(last_dtoh1)?;
            // Identical operand order `(f16(t0) + f16(t1)) + x` on both devices.
            self.nv[0].add3_f16_f32(send0_buf.into(), dst0_buf.into(), v_x0, n)?;
            self.nv[1].add3_f16_f32(dst1_buf.into(), send1_buf.into(), v_x1, n)?;
        } else {
            let pt0 = self.nv[0].ptr(v_t0, bytes)?;
            let pt1 = self.nv[1].ptr(v_t1, bytes)?;
            if !self.async_copy {
                self.nv[0].sync()?;
                self.nv[1].sync()?;
                let (c0, c1) = (self.nv[0].raw_ctx(), self.nv[1].raw_ctx());
                {
                    let nv0 = &mut self.nv[0];
                    nv0.enter()?;
                    cu!(nv0, (nv0.cu.memcpy_peer)(pd0, c0, pt1, c1, bytes));
                }
                {
                    let nv1 = &mut self.nv[1];
                    nv1.enter()?;
                    cu!(nv1, (nv1.cu.memcpy_peer)(pd1, c1, pt0, c0, bytes));
                }
            } else if self.ar_host_mode {
                let ev0 = self.nv[0].record_event()?;
                let ev1 = self.nv[1].record_event()?;
                let h0 = self.ar_host[0] as *mut c_void;
                let h1 = self.ar_host[1] as *mut c_void;
                let dtoh0 = if self.ar_host_free[0] != 0 {
                    let after = [ev0, self.ar_host_free[0] as CUevent];
                    self.nv[0].copy_to_host_async(h0, pt0, bytes, &after)?
                } else {
                    self.nv[0].copy_to_host_async(h0, pt0, bytes, &[ev0])?
                };
                let dtoh1 = if self.ar_host_free[1] != 0 {
                    let after = [ev1, self.ar_host_free[1] as CUevent];
                    self.nv[1].copy_to_host_async(h1, pt1, bytes, &after)?
                } else {
                    self.nv[1].copy_to_host_async(h1, pt1, bytes, &[ev1])?
                };
                let got1_on_0 = self.nv[0].copy_from_host_async(pd0, h1, bytes, &[ev0, dtoh1])?;
                let got0_on_1 = self.nv[1].copy_from_host_async(pd1, h0, bytes, &[ev1, dtoh0])?;
                self.ar_host_free = [got0_on_1 as usize, got1_on_0 as usize];
                self.nv[0].wait_event(got1_on_0)?;
                self.nv[1].wait_event(got0_on_1)?;
                self.busy.push((0, t0.buf.0, t0.off, t0.off + bytes, dtoh0 as usize));
                self.busy.push((1, t1.buf.0, t1.off, t1.off + bytes, dtoh1 as usize));
            } else {
                let ev0 = self.nv[0].record_event()?;
                let ev1 = self.nv[1].record_event()?;
                let (c0, c1) = (self.nv[0].raw_ctx(), self.nv[1].raw_ctx());
                let got1_on_0 = self.nv[0].copy_from_peer(pd0, pt1, c1, bytes, &[ev0, ev1])?;
                let got0_on_1 = self.nv[1].copy_from_peer(pd1, pt0, c0, bytes, &[ev1, ev0])?;
                self.nv[0].wait_event(got1_on_0)?;
                self.nv[1].wait_event(got0_on_1)?;
                self.busy.push((0, t0.buf.0, t0.off, t0.off + bytes, got0_on_1 as usize));
                self.busy.push((1, t1.buf.0, t1.off, t1.off + bytes, got1_on_0 as usize));
            }

            // Identical operand order `(t0 + t1) + x` on both devices keeps `x`
            // bit-for-bit identical across GPU 0 and GPU 1 with zero drift.
            self.nv[0].add3(v_t0, dst0_buf.into(), v_x0, v_x0, n)?;
            self.nv[1].add3(dst1_buf.into(), v_t1, v_x1, v_x1, n)?;
        }

        self.last_was_wr = true;
        if !self.unread.is_empty() {
            self.unread.retain(|u| !(u.buf == x.buf.0 && u.off < x.off + bytes && x.off < u.off + u.len));
        }
        let e = self.entry_mut(x.buf)?;
        e.valid.set(x.off, x.off + bytes, BOTH);
        e.param = false;
        self.stats.peer_copies += 2;
        self.stats.peer_bytes += 2 * bytes as u64;
        self.stats.peer_host_ns += t_start.elapsed().as_nanos() as u64;
        Ok(())
    }

    pub(crate) fn fetch_impl(&mut self, v: View, bytes: usize) -> Result<()> {
        match self.hint {
            Some(d) if bytes > 0 => self.rd(d, v, bytes).map(|_| ()),
            _ => Ok(()),
        }
    }

    pub(crate) fn load_ptq_impl(&mut self, data: &[u8], rows: usize, cols: usize) -> Result<PtqMat> {
        let d = self.place;
        if self.opts.replicate {
            let a = self.nv[0].load_ptq1_0(data, rows, cols)?;
            let b = self.nv[1].load_ptq1_0(data, rows, cols)?;
            return Ok(PtqMat { buf: self.register_twin(d, [a.buf, b.buf])?, rows, cols });
        }
        let m = self.nv[d].load_ptq1_0(data, rows, cols)?;
        Ok(PtqMat { buf: self.register_weights(d, m.buf)?, rows, cols })
    }

    pub(crate) fn copy_impl(&mut self, src: View, dst: View, bytes: usize) -> Result<()> {
        if self.pending_mapped_ar {
            self.flush_both()?;
        }
        for (s, t, d) in self.sources(src, bytes)? {
            let from = self.rd(d, View { buf: src.buf, off: s }, t - s)?;
            let to = self.wr(d, View { buf: dst.buf, off: dst.off + (s - src.off) }, t - s)?;
            self.nv[d].copy(from, to, t - s)?;
        }
        Ok(())
    }

    pub(crate) fn attn_prep_impl(&mut self, a: &AttnPrep) -> Result<()> {
        let d = self.pick(a.qf)?;
        let (n, hd) = (a.n_tok, a.hd);
        let (qw, kw) = (n * a.n_head * hd, n * a.n_head_kv * hd);
        let b = AttnPrep {
            q_norm: self.rd(d, a.q_norm, hd * 4)?,
            k_norm: self.rd(d, a.k_norm, hd * 4)?,
            cs: self.rd(d, a.cs, n * a.n_rot * 4)?,
            qf: self.rd(d, a.qf, 2 * qw * 4)?,
            k: self.rd(d, a.k, kw * 4)?,
            v: self.rd(d, a.v, kw * 4)?,
            qn: self.wr(d, a.qn, qw * 4)?,
            kn: self.wr(d, a.kn, kw * 4)?,
            k_row: self.wr(d, a.k_row, kw * 2)?,
            v_row: self.wr(d, a.v_row, kw * 2)?,
            ..*a
        };
        self.cur = d;
        self.nv[d].attn_prep(&b)
    }
}
