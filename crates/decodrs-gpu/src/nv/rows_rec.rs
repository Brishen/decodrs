//! Multi-sequence serving: the recurrent ops of a batched decode pass in
//! one launch for all rows (`kernels/rows_rec.ptx`), each row with its own
//! state. Bit-identical per row to the one-sequence, one-token ops.

use super::{Arg, NvBackend};
use crate::{Backend, Error, GdnArgs, Result, View};

impl NvBackend {
    /// Device table of the rows' offsets (bytes, from row 0's view) into
    /// the buffer they share. `slot` 0: conv states, 1: key/value caches,
    /// 2: GDN states. Keeping conv and GDN in separate slots avoids two
    /// `cuCtxSynchronize()` stalls per GDN layer when their offsets differ.
    fn rows_rel(&mut self, slot: usize, views: &[View]) -> Result<u64> {
        const NAMES: [&str; 3] = ["rows_rel0", "rows_rel1", "rows_rel2"];
        let base = views[0];
        if views.iter().any(|s| s.buf != base.buf) {
            return Err(Error::Shape("rows: the sequences' states (or caches) must live in one buffer".into()));
        }
        let rel: Vec<u64> = views.iter().map(|s| (s.off as u64).wrapping_sub(base.off as u64)).collect();
        let bytes = (rel.len() * 8).max(16 * 8);
        if self.rows_rel_host[slot] != rel {
            // queued kernels may still read the old table
            self.sync()?;
            let buf = self.scratch(NAMES[slot], bytes)?;
            let raw: Vec<u8> = rel.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.upload(buf.into(), &raw)?;
            self.rows_rel_host[slot] = rel;
        }
        let buf = self.scratch(NAMES[slot], bytes)?;
        self.ptr(buf.into(), views.len() * 8)
    }

    pub(crate) fn store_f16_rows_impl(&mut self, x: View, dsts: &[View], n: usize) -> Result<()> {
        let rows = dsts.len();
        if rows == 0 || n == 0 {
            return Ok(());
        }
        for d in dsts {
            if d.off % 2 != 0 {
                return Err(Error::Shape("store_f16_rows: unaligned destination".into()));
            }
            self.ptr(*d, n * 2)?;
        }
        let prel = self.rows_rel(1, dsts)?;
        let args = [Arg::Ptr(self.ptr_f32(x, rows * n)?), Arg::Ptr(self.ptr(dsts[0], n * 2)?), Arg::Ptr(prel), Arg::U32(n as u32)];
        self.launch("store_f16_rows", (n.div_ceil(256) as u32, rows as u32), 256, 0, &args)
    }

    pub(crate) fn conv_silu_rows_impl(&mut self, x: View, states: &[View], kernel: View, y: View, ch: usize, ks: usize) -> Result<()> {
        let n = states.len();
        if n == 0 {
            return Ok(());
        }
        if !(2..=8).contains(&ks) {
            return Err(Error::Shape("conv_silu_rows: kernel size must be 2..=8".into()));
        }
        for s in states {
            self.ptr_f32(*s, ch * (ks - 1))?;
        }
        let prel = self.rows_rel(0, states)?;
        let args = [
            Arg::Ptr(self.ptr_f32(x, n * ch)?),
            Arg::Ptr(self.ptr_f32(states[0], ch * (ks - 1))?),
            Arg::Ptr(prel),
            Arg::Ptr(self.ptr_f32(kernel, ch * ks)?),
            Arg::Ptr(self.ptr_f32(y, n * ch)?),
            Arg::U32(ch as u32),
            Arg::U32(ks as u32),
        ];
        self.launch("conv_silu_rows", (ch.div_ceil(128) as u32, n as u32), 128, 0, &args)
    }

    /// Returns `Ok(false)` for a shape the kernel does not take.
    pub(crate) fn gdn_delta_rows_impl(&mut self, a: &GdnArgs, gate_stride: usize, states: &[View]) -> Result<bool> {
        let (n, hk, hv, s) = (states.len(), a.hk, a.hv, a.s);
        if n == 0 {
            return Ok(true);
        }
        if !s.is_power_of_two() || !(32..=128).contains(&s) || hk == 0 || hv == 0 || gate_stride < hv {
            return Ok(false);
        }
        for st in states {
            self.ptr_f32(*st, hv * s * s)?;
        }
        let prel = self.rows_rel(2, states)?;
        let w = 2 * hk * s + hv * s;
        let args = [
            Arg::Ptr(self.ptr_f32(a.qkv, n * w)?),
            Arg::Ptr(self.ptr_f32(a.alpha, (n - 1) * gate_stride + hv)?),
            Arg::Ptr(self.ptr_f32(a.beta, (n - 1) * gate_stride + hv)?),
            Arg::Ptr(self.ptr_f32(a.dt_bias, hv)?),
            Arg::Ptr(self.ptr_f32(a.a, hv)?),
            Arg::Ptr(self.ptr_f32(states[0], hv * s * s)?),
            Arg::Ptr(self.ptr_f32(a.out, n * hv * s)?),
            Arg::Ptr(prel),
            Arg::U32(gate_stride as u32),
            Arg::U32(hk as u32),
            Arg::U32(hv as u32),
            Arg::U32(s as u32),
            Arg::F32(a.eps),
            Arg::F32(1.0 / (s as f32).sqrt()),
        ];
        let smem = (s * (s + 1) * 4 + 8 * s + 48) as u32;
        if !self.gdn_rows_rec_smem_set {
            self.set_max_smem("gdn_delta_rows", (128 * 129 * 4 + 8 * 128 + 48) as u32)?;
            self.gdn_rows_rec_smem_set = true;
        }
        self.launch("gdn_delta_rows", (hv as u32, n as u32), s as u32, smem, &args)?;
        Ok(true)
    }
}
