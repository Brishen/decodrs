//! Diagnostics: `DECODRS_Q4G_DUMP=DIR` writes the activations of the first
//! 97 `q4_mix` calls (one pass: call `i` = block `i / 2`, attention mixer
//! for even `i`, FFN mixer for odd, 96 = the output mixer) whose row count
//! is at least `DECODRS_Q4G_DUMP_ROWS` (default 64): `xn` `[R][4 n]` and
//! `lo' = silu(down xn / 4)` `[R][rank]`, little-endian f32, as
//! `DIR/mixNNN_rR_xn.f32` and `..._lo.f32`. Off unless set (a sync and two
//! downloads per dumped call). Used to measure activation-rounding
//! definitions on real data (`kloop-q-glue/tools/mix_defs.py`).

use super::NvBackend;
use crate::{Backend, Result, View};
use std::sync::atomic::{AtomicUsize, Ordering};

static CALLS: AtomicUsize = AtomicUsize::new(0);

fn dir() -> Option<&'static (String, usize)> {
    static CFG: std::sync::OnceLock<Option<(String, usize)>> = std::sync::OnceLock::new();
    CFG.get_or_init(|| {
        let d = std::env::var("DECODRS_Q4G_DUMP").ok()?;
        let rows = std::env::var("DECODRS_Q4G_DUMP_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
        Some((d, rows))
    })
    .as_ref()
}

impl NvBackend {
    /// Whether this call is dumped, and its index.
    pub(super) fn q4_dump_slot(&self, r: usize) -> Option<usize> {
        let &(_, min_rows) = dir()?;
        if r < min_rows {
            return None;
        }
        let i = CALLS.fetch_add(1, Ordering::SeqCst);
        (i < 97).then_some(i)
    }

    pub(super) fn q4_dump(&mut self, i: usize, r: usize, what: &str, v: View, n: usize) -> Result<()> {
        let Some((d, _)) = dir() else { return Ok(()) };
        self.sync()?;
        let x = self.download_f32(v, n)?;
        let b: Vec<u8> = x.iter().flat_map(|f| f.to_le_bytes()).collect();
        std::fs::create_dir_all(&d).ok();
        std::fs::write(format!("{d}/mix{i:03}_r{r}_{what}.f32"), b).map_err(|e| crate::Error::Device(format!("dump: {e}")))
    }
}
