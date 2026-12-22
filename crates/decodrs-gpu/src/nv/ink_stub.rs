//! [`InklingOps`] on the NVIDIA backend: the glue ops run the kernels of
//! `ink_glue*.rs`, attention prep `ink_prep.rs`, attention `ink_attn.rs`.

use super::NvBackend;
use crate::ink::{InkAttn, InkAttnPrep, InkControl, InkConv, InkDense, InkMix, InkRouter, InklingOps};
use crate::{Result, View};

impl InklingOps for NvBackend {
    fn ink_router(&mut self, a: &InkRouter) -> Result<()> {
        self.enter()?;
        self.ink_router_impl(a)
    }
    fn ink_situ(&mut self, gu: View, y: View, n: usize, nff: usize, beta: f32, lbeta: f32) -> Result<()> {
        self.enter()?;
        self.ink_situ_impl(gu, y, n, nff, beta, lbeta)
    }
    fn ink_experts_situ(&mut self, w: &crate::QMat, x: View, ids: View, k: usize, act: View, n_rows: usize, beta: f32, lbeta: f32) -> Result<()> {
        self.enter()?;
        self.ink_experts_situ_impl(w, x, ids, k, act, n_rows, beta, lbeta)
    }
    fn ink_linear_q_many_small(&mut self, ops: &[crate::QLinear], small: &[InkDense], n_rows: usize) -> Result<()> {
        self.enter()?;
        self.linear_q_many_small_impl(ops, small, n_rows)
    }
    fn ink_linear_small(&mut self, ops: &[InkDense], n_rows: usize) -> Result<()> {
        self.enter()?;
        self.ink_linear_small_impl(ops, n_rows)
    }
    fn ink_mix(&mut self, a: &InkMix) -> Result<()> {
        self.enter()?;
        self.ink_mix_impl(a)
    }
    fn ink_control(&mut self, a: &[InkControl]) -> Result<()> {
        self.enter()?;
        self.ink_control_impl(a)
    }
    fn ink_conv(&mut self, a: &InkConv) -> Result<()> {
        self.enter()?;
        self.ink_conv_impl(a)
    }
    fn ink_attn_prep(&mut self, a: &InkAttnPrep) -> Result<()> {
        self.enter()?;
        self.ink_attn_prep_nv(a)
    }
    fn ink_attention(&mut self, a: &InkAttn) -> Result<()> {
        self.enter()?;
        self.ink_attention_nv(a)
    }
    fn ink_softcap(&mut self, x: View, x_stride: usize, y: View, n_rows: usize, n: usize, cap: f32) -> Result<()> {
        self.enter()?;
        self.ink_softcap_impl(x, x_stride, y, n_rows, n, cap)
    }
}
