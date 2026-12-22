//! Asynchronous host -> device uploads through a pinned staging ring, and
//! the raw handles the two-device backend (`crate::nv2`) needs. Nothing here
//! is used by the single-device path.

use std::ffi::c_void;

use super::ffi::*;
use super::{cu, NvBackend};
use crate::{Result, View};

/// Size of the staging ring; uploads larger than half of it go synchronously.
const STAGE_BYTES: usize = 64 << 20;

pub(crate) struct Stage {
    pub ptr: *mut c_void,
    used: usize,
    /// events of this context, reused after [`NvBackend::reset_events`]
    pub events: Vec<CUevent>,
    events_used: usize,
    /// a stream of its own for copies from the other device (and DtoH in
    /// host-staged all-reduce), so that they order against the default stream
    /// only through events
    pub side: CUstream,
    /// a second non-blocking side stream for HtoD in host-staged all-reduce so
    /// DtoH and HtoD overlap without head-of-line blocking
    pub side_in: CUstream,
}

impl Default for Stage {
    fn default() -> Self {
        Stage { ptr: std::ptr::null_mut(), used: 0, events: Vec::new(), events_used: 0, side: std::ptr::null_mut(), side_in: std::ptr::null_mut() }
    }
}

impl Stage {
    /// The device has drained: the whole ring is free again.
    pub(crate) fn reset(&mut self) {
        self.used = 0;
    }
}

impl NvBackend {
    /// The driver context of this backend.
    pub(crate) fn raw_ctx(&self) -> CUcontext {
        self.ctx
    }

    /// [`Backend::upload`](crate::Backend::upload) that does not wait for the
    /// device: the bytes are copied to pinned memory and the transfer is
    /// queued behind the ops already issued. (A synchronous upload waits for
    /// the device to drain, which would stall the other device's feed.)
    pub(crate) fn upload_staged(&mut self, dst: View, data: &[u8]) -> Result<()> {
        if data.len() > STAGE_BYTES / 2 {
            return self.upload_impl(dst, data);
        }
        self.enter()?;
        if data.is_empty() {
            return Ok(());
        }
        let p = self.ptr(dst, data.len())?;
        if self.stage.ptr.is_null() {
            let mut h = std::ptr::null_mut();
            cu!(self, (self.cu.mem_alloc_host)(&mut h, STAGE_BYTES));
            self.stage.ptr = h;
        }
        if self.stage.used + data.len() > STAGE_BYTES {
            // queued transfers may still read the ring: drain before reuse
            cu!(self, (self.cu.ctx_synchronize)());
            self.stage.used = 0;
        }
        let at = unsafe { (self.stage.ptr as *mut u8).add(self.stage.used) };
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), at, data.len()) };
        self.stage.used += (data.len() + 63) & !63;
        cu!(self, (self.cu.memcpy_htod_async)(p, at as *const c_void, data.len(), std::ptr::null_mut()));
        Ok(())
    }

    /// Let this context address the memory of `peer` directly, so copies
    /// between the two go device to device. `false` when the driver refuses
    /// (copies then go through the host, as before).
    pub(crate) fn enable_peer(&mut self, peer: CUcontext) -> Result<bool> {
        self.enter()?;
        Ok(unsafe { (self.cu.ctx_enable_peer_access)(peer, 0) } == CUDA_SUCCESS)
    }

    fn next_event(&mut self) -> Result<CUevent> {
        if self.stage.events_used == self.stage.events.len() {
            let mut e = std::ptr::null_mut();
            cu!(self, (self.cu.event_create)(&mut e, 0));
            self.stage.events.push(e);
        }
        self.stage.events_used += 1;
        Ok(self.stage.events[self.stage.events_used - 1])
    }

    /// An event that fires when everything queued on this device so far has
    /// run. Valid until [`reset_events`](Self::reset_events).
    pub(crate) fn record_event(&mut self) -> Result<CUevent> {
        self.enter()?;
        let e = self.next_event()?;
        cu!(self, (self.cu.event_record)(e, std::ptr::null_mut()));
        Ok(e)
    }

    /// Events handed out since the last reset.
    pub(crate) fn events_used(&self) -> usize {
        self.stage.events_used
    }

    /// Every event may be recorded anew. Only when no queue on any device
    /// still waits for one (both devices drained).
    pub(crate) fn reset_events(&mut self) {
        self.stage.events_used = 0;
    }

    /// Work queued on this device from now on starts after `event` (of any
    /// device) has fired. Does not block the host.
    pub(crate) fn wait_event(&mut self, event: CUevent) -> Result<()> {
        self.enter()?;
        cu!(self, (self.cu.stream_wait_event)(std::ptr::null_mut(), event, 0));
        Ok(())
    }

    /// Queue a copy of `bytes` from `src` in context `src_ctx` to `dst` on
    /// this device, to run once every event of `after` has fired. Returns
    /// the event that fires when the copy is done. The copy runs on a side
    /// stream: a peer copy on the default stream holds up the source
    /// device's default stream until it has run.
    pub(crate) fn copy_from_peer(&mut self, dst: u64, src: u64, src_ctx: CUcontext, bytes: usize, after: &[CUevent]) -> Result<CUevent> {
        self.enter()?;
        if self.stage.side.is_null() {
            let mut st = std::ptr::null_mut();
            // 1 = CU_STREAM_NON_BLOCKING: no implicit ordering with the default stream
            cu!(self, (self.cu.stream_create)(&mut st, 1));
            self.stage.side = st;
        }
        let side = self.stage.side;
        for &e in after {
            cu!(self, (self.cu.stream_wait_event)(side, e, 0));
        }
        cu!(self, (self.cu.memcpy_peer_async)(dst, self.ctx, src, src_ctx, bytes, side));
        let done = self.next_event()?;
        cu!(self, (self.cu.event_record)(done, side));
        Ok(done)
    }

    /// Allocate `bytes` of portable pinned host memory accessible to all CUDA
    /// contexts (for full-duplex host-staged two-GPU exchanges).
    pub(crate) fn alloc_host_portable(&mut self, bytes: usize) -> Result<*mut c_void> {
        self.enter()?;
        let mut h = std::ptr::null_mut();
        cu!(self, (self.cu.mem_host_alloc)(&mut h, bytes, CU_MEMHOSTALLOC_PORTABLE));
        Ok(h)
    }

    /// Allocate `bytes` of portable, device-mapped pinned host memory (zero-copy
    /// accessible directly from kernels on all CUDA contexts), zero-initialised.
    pub(crate) fn alloc_host_mapped(&mut self, bytes: usize) -> Result<*mut c_void> {
        self.enter()?;
        let mut h = std::ptr::null_mut();
        cu!(self, (self.cu.mem_host_alloc)(&mut h, bytes, CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP));
        unsafe { std::ptr::write_bytes(h as *mut u8, 0, bytes) };
        Ok(h)
    }

    /// Device pointer in this context corresponding to a device-mapped host buffer.
    pub(crate) fn host_device_ptr(&mut self, host_ptr: *mut c_void) -> Result<CUdeviceptr> {
        self.enter()?;
        let mut d: CUdeviceptr = 0;
        cu!(self, (self.cu.mem_host_get_device_pointer)(&mut d, host_ptr, 0));
        Ok(d)
    }

    /// Free pinned host memory allocated by [`Self::alloc_host_portable`].
    pub(crate) fn free_host(&mut self, ptr: *mut c_void) {
        if !ptr.is_null() {
            let _ = self.enter();
            unsafe { (self.cu.mem_free_host)(ptr) };
        }
    }

    /// Queue an asynchronous device -> portable-pinned-host copy on `side`
    /// after `after` have fired; returns the event recorded when it finishes.
    pub(crate) fn copy_to_host_async(&mut self, host_dst: *mut c_void, src: u64, bytes: usize, after: &[CUevent]) -> Result<CUevent> {
        self.enter()?;
        if self.stage.side.is_null() {
            let mut st = std::ptr::null_mut();
            cu!(self, (self.cu.stream_create)(&mut st, 1));
            self.stage.side = st;
        }
        let side = self.stage.side;
        for &e in after {
            cu!(self, (self.cu.stream_wait_event)(side, e, 0));
        }
        cu!(self, (self.cu.memcpy_dtoh_async)(host_dst, src, bytes, side));
        let done = self.next_event()?;
        cu!(self, (self.cu.event_record)(done, side));
        Ok(done)
    }

    /// Queue an asynchronous portable-pinned-host -> device copy on `side_in`
    /// after `after` have fired; returns the event recorded when it finishes.
    pub(crate) fn copy_from_host_async(&mut self, dst: u64, host_src: *const c_void, bytes: usize, after: &[CUevent]) -> Result<CUevent> {
        self.enter()?;
        if self.stage.side_in.is_null() {
            let mut st = std::ptr::null_mut();
            cu!(self, (self.cu.stream_create)(&mut st, 1));
            self.stage.side_in = st;
        }
        let side = self.stage.side_in;
        for &e in after {
            cu!(self, (self.cu.stream_wait_event)(side, e, 0));
        }
        cu!(self, (self.cu.memcpy_htod_async)(dst, host_src, bytes, side));
        let done = self.next_event()?;
        cu!(self, (self.cu.event_record)(done, side));
        Ok(done)
    }
}
