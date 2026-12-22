//! Routing: on which device an op runs, and making its inputs current there.

use super::valid::{Mask, RangeMap, BOTH};
use super::{Entry, Nv2Backend, Upload};

/// How many ops an uploaded value is followed through before giving up.
const MAX_HOPS: u8 = 2;
use crate::nv::cu;
use crate::{Backend, Buf, Error, PtqMat, Q6Mat, Result, View};

fn shape(msg: String) -> Error {
    Error::Shape(msg)
}

impl Nv2Backend {
    /// A mirrored buffer of `bytes` zero bytes (nothing is allocated on a
    /// device until an op touches the buffer there).
    pub(crate) fn alloc_mirrored(&mut self, bytes: usize) -> Buf {
        let size = bytes.max(4);
        self.register(Entry { size, inner: [None, None], valid: RangeMap::new(size, BOTH), home: None, param: true })
    }

    /// Register a weight matrix that lives on device `d` only.
    pub(crate) fn register_weights(&mut self, d: usize, inner: Buf) -> Result<Buf> {
        let size = self.nv[d].size_of(inner)?;
        let mut e = Entry { size, inner: [None, None], valid: RangeMap::new(size, 1 << d), home: Some(d), param: false };
        e.inner[d] = Some(inner);
        Ok(self.register(e))
    }

    /// Register a weight matrix loaded on both devices (home `d`).
    pub(crate) fn register_twin(&mut self, d: usize, inner: [Buf; 2]) -> Result<Buf> {
        let size = self.nv[d].size_of(inner[d])?;
        Ok(self.register(Entry { size, inner: [Some(inner[0]), Some(inner[1])], valid: RangeMap::new(size, BOTH), home: Some(d), param: false }))
    }

    /// Device and single-device handle of a PTQ1_0 matrix.
    pub(crate) fn mat(&self, w: &PtqMat) -> Result<(usize, PtqMat)> {
        let (d, buf) = self.home(w.buf)?;
        Ok((d, PtqMat { buf, rows: w.rows, cols: w.cols }))
    }
    pub(crate) fn mat_q6(&self, w: &Q6Mat) -> Result<(usize, Q6Mat)> {
        let (d, buf) = self.home(w.buf)?;
        Ok((d, Q6Mat { buf, rows: w.rows, cols: w.cols }))
    }
    pub(crate) fn home(&self, b: Buf) -> Result<(usize, Buf)> {
        let e = self.entry(b)?;
        match e.home {
            // a replicated matrix runs where the model asked
            Some(_) if self.hint.is_some_and(|h| e.inner[h].is_some()) => {
                let h = self.hint.unwrap();
                Ok((h, e.inner[h].unwrap()))
            }
            Some(d) => Ok((d, e.inner[d].expect("weights are allocated at load"))),
            None => Err(shape(format!("{:?} is not a weight matrix of this backend", b))),
        }
    }

    /// Device an op whose main input is `v` runs on: where that input is
    /// current, or the device of the previous op when both hold it.
    pub(crate) fn pick(&self, v: View) -> Result<usize> {
        if let Some(h) = self.hint {
            self.entry(v.buf)?;
            return Ok(h);
        }
        Ok(match self.entry(v.buf)?.valid.at(v.off) {
            1 => 0,
            2 => 1,
            _ => self.cur,
        })
    }

    /// The buffer on device `d`, allocated (zeroed) on first use.
    pub(crate) fn inner(&mut self, b: Buf, d: usize) -> Result<Buf> {
        let e = self.entry(b)?;
        if let Some(i) = e.inner[d] {
            return Ok(i);
        }
        if e.home.is_some() {
            return Err(shape(format!("weight matrix {:?} used on the device it is not on", b)));
        }
        let size = e.size;
        let i = self.nv[d].alloc(size)?;
        self.entry_mut(b)?.inner[d] = Some(i);
        Ok(i)
    }

    pub(crate) fn check(&self, v: View, bytes: usize) -> Result<()> {
        let e = self.entry(v.buf)?;
        let end = v.off.checked_add(bytes).ok_or_else(|| {
            shape(format!("{} bytes at offset {} overflow buffer bounds", bytes, v.off))
        })?;
        if end > e.size {
            return Err(shape(format!("{} bytes at offset {} exceed buffer of {} bytes", bytes, v.off, e.size)));
        }
        Ok(())
    }

    /// Make `bytes` at `v` current on device `d` and return the view there.
    pub(crate) fn rd(&mut self, d: usize, v: View, bytes: usize) -> Result<View> {
        self.check(v, bytes)?;
        let inner = self.inner(v.buf, d)?;
        let (lo, hi) = (v.off, v.off + bytes);
        let e = self.entry(v.buf)?;
        let current = e.valid.all_on(lo, hi, d);
        let (param, size) = (e.param, e.size);
        if self.last_was_wr {
            // first input of a new op
            self.taint = None;
            self.last_was_wr = false;
        }
        if !self.unread.is_empty() {
            self.note_read(v.buf, lo, hi, d);
        }
        if !current {
            // uploaded parameters are read piecewise forever: mirror them whole
            let (lo, hi) = if param { (0, size) } else { (lo, hi) };
            let mut segs = std::mem::take(&mut self.segs);
            self.entry(v.buf)?.valid.query(lo, hi, &mut segs);
            // only what was copied is on both devices now: a part that was
            // current here alone still is
            let r = segs.iter().filter(|s| s.2 & (1 << d) == 0).try_for_each(|&(s, t, _)| {
                self.peer_copy(v.buf, s, t, d ^ 1, d)?;
                self.entry_mut(v.buf)?.valid.set(s, t, BOTH);
                Ok(())
            });
            self.segs = segs;
            r?;
        }
        Ok(inner.at(v.off))
    }

    /// Declare `bytes` at `v` about to be written on device `d` (it becomes
    /// the only device holding them) and return the view there.
    pub(crate) fn wr(&mut self, d: usize, v: View, bytes: usize) -> Result<View> {
        self.check(v, bytes)?;
        if self.trace {
            let now = std::time::Instant::now();
            let gap = (now - self.last.0).as_secs_f64() * 1e3;
            if gap > 5.0 {
                eprintln!("nv2 slow: {:.1} ms after the write of buf {} [{}, +{}) on device {}", gap, self.last.1, self.last.2, self.last.3, self.last.4);
            }
            self.last = (now, v.buf.0, v.off, bytes, d);
        }
        let inner = self.inner(v.buf, d)?;
        self.settle(d, v.buf, v.off, v.off + bytes)?;
        self.last_was_wr = true;
        if !self.unread.is_empty() {
            self.unread.retain(|u| !(u.buf == v.buf.0 && u.off < v.off + bytes && v.off < u.off + u.len));
        }
        if let Some((key, hops)) = self.taint {
            // computed from an upload nobody has moved yet: keep following it
            self.track(Upload { buf: v.buf.0, off: v.off, len: bytes, dev: d, key, hops });
        }
        let e = self.entry_mut(v.buf)?;
        e.valid.set(v.off, v.off + bytes, 1 << d as Mask);
        e.param = false;
        Ok(inner.at(v.off))
    }

    /// [`rd`](Self::rd) then [`wr`](Self::wr): an in-place operand.
    pub(crate) fn rw(&mut self, d: usize, v: View, bytes: usize) -> Result<View> {
        self.rd(d, v, bytes)?;
        self.wr(d, v, bytes)
    }

    /// [`rd`](Self::rd) of an optional operand.
    pub(crate) fn rd_opt(&mut self, d: usize, v: Option<View>, bytes: usize) -> Result<Option<View>> {
        v.map(|v| self.rd(d, v, bytes)).transpose()
    }

    /// An op on device `d` reads `[lo, hi)`: uploads (or values computed
    /// from them, up to [`MAX_HOPS`] ops on) that had to be moved to `d`
    /// teach the next upload to the same place to go straight to `d`.
    fn note_read(&mut self, buf: Buf, lo: usize, hi: usize, d: usize) {
        let (aff, taint) = (&mut self.affinity, &mut self.taint);
        self.unread.retain(|u| {
            let hit = u.buf == buf.0 && u.off < hi && lo < u.off + u.len;
            if hit && u.dev != d {
                aff.insert(u.key, d);
            } else if hit && u.hops < MAX_HOPS {
                *taint = Some((u.key, u.hops + 1));
            }
            !hit
        });
    }

    fn track(&mut self, u: Upload) {
        if self.unread.len() >= 16 {
            self.unread.remove(0);
        }
        self.unread.push(u);
    }

    /// Record an upload of `bytes` at `v` that went to device `d`.
    pub(crate) fn note_upload(&mut self, v: View, bytes: usize, d: usize) {
        self.track(Upload { buf: v.buf.0, off: v.off, len: bytes, dev: d, key: (v.buf.0, v.off), hops: 0 });
    }

    /// Copy `[lo, hi)` of a mirrored buffer from device `from` to device `to`.
    fn peer_copy(&mut self, b: Buf, lo: usize, hi: usize, from: usize, to: usize) -> Result<()> {
        if self.pending_mapped_ar {
            self.flush_both()?;
        }
        let src = self.inner(b, from)?;
        let dst = self.inner(b, to)?;
        if self.async_copy {
            return self.peer_copy_queued(b, src, dst, lo, hi, from, to);
        }
        // the source must have finished writing the range, the destination
        // reading whatever the range held before
        let t0 = std::time::Instant::now();
        self.nv[from].sync()?;
        let t1 = std::time::Instant::now();
        self.nv[to].sync()?;
        if self.trace {
            static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            eprintln!("nv2 @{:.1} ms peer copy buf {} [{}, +{}) {} -> {}: waited {:.2} ms for the source, {:.2} ms for the destination", (t0 - *T0.get_or_init(|| t0)).as_secs_f64() * 1e3, b.0, lo, hi - lo, from, to, (t1 - t0).as_secs_f64() * 1e3, t1.elapsed().as_secs_f64() * 1e3);
        }
        let ps = self.nv[from].ptr(src.at(lo), hi - lo)?;
        let pd = self.nv[to].ptr(dst.at(lo), hi - lo)?;
        let (cs, cd) = (self.nv[from].raw_ctx(), self.nv[to].raw_ctx());
        let nv = &mut self.nv[to];
        nv.enter()?;
        cu!(nv, (nv.cu.memcpy_peer)(pd, cd, ps, cs, hi - lo));
        self.stats.peer_copies += 1;
        self.stats.peer_bytes += (hi - lo) as u64;
        Ok(())
    }

    /// [`peer_copy`](Self::peer_copy) without waiting on the host: the
    /// destination's queue waits for the source to reach this point, then
    /// copies; the source may run on, but waits for the copy before it
    /// writes the range again ([`settle`](Self::settle)).
    #[allow(clippy::too_many_arguments)]
    fn peer_copy_queued(&mut self, b: Buf, src: Buf, dst: Buf, lo: usize, hi: usize, from: usize, to: usize) -> Result<()> {
        if self.nv[0].events_used().max(self.nv[1].events_used()) >= 4096 {
            self.drain()?;
        }
        let t0 = std::time::Instant::now();
        // the destination may itself be read by a copy the other way
        self.settle(to, b, lo, hi)?;
        let written = self.nv[from].record_event()?;
        let ps = self.nv[from].ptr(src.at(lo), hi - lo)?;
        let pd = self.nv[to].ptr(dst.at(lo), hi - lo)?;
        let cs = self.nv[from].raw_ctx();
        // after the source wrote the range and the destination's queue so
        // far (which may read or write it) has run; the destination's later
        // ops wait for the copy
        let here = self.nv[to].record_event()?;
        let copied = self.nv[to].copy_from_peer(pd, ps, cs, hi - lo, &[here, written])?;
        self.nv[to].wait_event(copied)?;
        self.busy.push((from, b.0, lo, hi, copied as usize));
        if self.trace {
            eprintln!("nv2 queued peer copy buf {} [{}, +{}) {} -> {}", b.0, lo, hi - lo, from, to);
        }
        self.stats.peer_copies += 1;
        self.stats.peer_bytes += (hi - lo) as u64;
        self.stats.peer_host_ns += t0.elapsed().as_nanos() as u64;
        Ok(())
    }

    /// Device `d` is about to write `[lo, hi)` of `b`: its queue first waits
    /// for the copies that still read the range there.
    pub(crate) fn settle(&mut self, d: usize, b: Buf, lo: usize, hi: usize) -> Result<()> {
        if self.busy.is_empty() {
            return Ok(());
        }
        let mut i = 0;
        while i < self.busy.len() {
            let (dev, buf, s, t, ev) = self.busy[i];
            if dev == d && buf == b.0 && s < hi && lo < t {
                self.nv[d].wait_event(ev as crate::nv::ffi::CUevent)?;
                self.busy.swap_remove(i);
            } else {
                i += 1;
            }
        }
        Ok(())
    }

    /// Wait for both devices; afterwards no queued copy is outstanding.
    pub(crate) fn drain(&mut self) -> Result<()> {
        if self.pending_mapped_ar {
            self.flush_both()?;
        }
        self.nv[0].sync()?;
        self.nv[1].sync()?;
        // a queue may have been waiting for the other one
        self.nv[0].sync()?;
        self.busy.clear();
        self.ar_host_free = [0, 0];
        self.nv[0].reset_events();
        self.nv[1].reset_events();
        Ok(())
    }

    /// The sub-ranges of `bytes` at `v` with the device to read each from.
    pub(crate) fn sources(&mut self, v: View, bytes: usize) -> Result<Vec<(usize, usize, usize)>> {
        self.check(v, bytes)?;
        let mut segs = std::mem::take(&mut self.segs);
        self.entry(v.buf)?.valid.query(v.off, v.off + bytes, &mut segs);
        let cur = self.cur;
        let out = segs.iter().map(|&(s, t, m)| (s, t, if m & (1 << cur) != 0 { cur } else { cur ^ 1 })).collect();
        self.segs = segs;
        Ok(out)
    }
}
