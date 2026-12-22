//! The wide draft-and-verify pass: `[token, draft 1, draft 2, draft 3]` in
//! one pass, two columns per replica.
//!
//! The two-token decode pass ([`super::draft`]) verifies one drafted token.
//! With a second copy of the weights (`Backend::replicas() == 2`) a second
//! device can verify two more in the same wall time: half A (columns 0-1)
//! runs on replica 0, half B (columns 2-3) on replica 1, layer by layer.
//! What half B needs of half A's columns travels with the backend's
//! mirrored buffers: the two K/V rows of an attention layer, the two raw
//! q/k/v rows and gate rows of a gated-delta-net layer.
//!
//! * **Recurrent state** exists once per replica (`state` and `state1`),
//!   advanced by the same folds, so neither device ever needs the other's
//!   3 MB delta-net memory. Half B replays half A's two tokens from their
//!   inputs: its recurrent ops run `lag + 4` rows where half A runs
//!   `lag + 2`, on a scratch copy of the state past the committed token.
//! * **Inputs of unfolded tokens** live in a ring per layer (`ring_q`,
//!   `ring_g`), so the accepted drafts of the last pass (`lag` of them) lie
//!   directly in front of this pass's rows and one launch covers both.
//! * Per token every op is the one-token op (same kernels, same k-chunking),
//!   so the logits and the state equal plain decoding bit for bit, on one
//!   device or two. On a backend without replicas both halves run on the one
//!   device: correct, and slower than the two-token pass (tests only).
//!
//! The model is in *wide mode* between [`GpuModel::enter_wide`] and
//! [`GpuModel::leave_wide`]; every other entry point leaves it first, which
//! folds the accepted drafts and restores the state at rest.

use decodrs_gpu::{AttnArgs, AttnPrep, Backend, Buf, DenseOut, GdnArgs, GdnIn, GdnSpecArgs, NormKind, View};

use super::draft::MtpScratch;
use super::{DevResult, Layer, Mixer, Run};
use crate::hparams::Hparams;

/// Rows per layer of the recurrent-input ring.
pub(super) const RING: usize = 32;
/// Most drafted tokens per pass.
pub const MAX_DRAFTS: usize = 3;

/// Activation buffers of one half (two columns).
#[derive(Clone, Copy)]
pub(super) struct Half {
    pub(super) x: View,
    pub(super) h: View,
    pub(super) xh: View,
    pub(super) z: View,
    pub(super) rg: View,
    pub(super) qf: View,
    pub(super) k: View,
    pub(super) kn: View,
    pub(super) v: View,
    pub(super) qn: View,
    pub(super) ao: View,
    pub(super) up: View,
    pub(super) gate: View,
    /// `[MAX_DRAFTS + 4][conv_dim]`, `[..][value_dim]`: lag rows first
    pub(super) cv: View,
    pub(super) go: View,
}

pub(super) struct Wide {
    #[allow(dead_code)]
    pub(super) arena: Buf,
    /// replica 1's recurrent state (layout of the model's `state`)
    pub(super) state1: Buf,
    /// one delta-net memory: the state past the committed token
    pub(super) scratch: Buf,
    /// per gdn layer `[RING][conv_dim]` raw q/k/v, `[RING][2 * nv]` gates
    pub(super) ring_q: Buf,
    pub(super) ring_g: Buf,
    pub(super) half: [Half; 2],
    /// `[4][n_embd]`, `[4][n_vocab]`
    pub(super) hfin: View,
    pub(super) logits: View,
    pub(super) ms: MtpScratch,
    pub(super) conv_dim: usize,
    pub(super) gate_w: usize,
    /// ring row of the first unfolded token, and how many there are
    pub(super) base: usize,
    pub(super) lag: usize,
    pub(super) active: bool,
    /// replica 1's state is behind the model's
    pub(super) stale1: bool,
    /// drafts of the last pass not yet accepted or rejected
    pub(super) pending: Vec<u32>,
    /// position of the last pass's first token (none since entering)
    pub(super) pass_p0: Option<usize>,
    /// row of `hfin` holding the hidden state of position `n_past - 1`
    pub(super) h_row: usize,
    /// the replica half A runs on
    pub(super) lead: usize,
}

impl Wide {
    pub(super) fn new<B: Backend>(be: &mut B, hp: &Hparams, state_bytes: usize) -> DevResult<Wide> {
        let (e, conv, value, attn, kv, ff) = (hp.n_embd, hp.gdn_conv_dim(), hp.gdn_value_dim(), hp.n_embd_attn(), hp.n_embd_kv(), hp.n_ff);
        let rows = MAX_DRAFTS + 4;
        let half_len = 3 * 2 * e + 2 * 2 * value + 2 * 2 * attn + 3 * 2 * kv + 2 * 2 * attn + 2 * 2 * ff + rows * (conv + value);
        let total = 2 * half_len + 4 * e + 4 * hp.n_vocab + 4 * 4 * e + 3 * 4 * kv;
        let arena = be.alloc(total * 4)?;
        let mut off = 0usize;
        let mut slot = |n: usize| {
            let v = arena.at_f32(off);
            off += n;
            v
        };
        let mut half = || Half {
            x: slot(2 * e),
            h: slot(2 * e),
            xh: slot(2 * e),
            z: slot(2 * value),
            rg: slot(2 * value),
            qf: slot(2 * 2 * attn),
            k: slot(2 * kv),
            kn: slot(2 * kv),
            v: slot(2 * kv),
            qn: slot(2 * attn),
            ao: slot(2 * attn),
            up: slot(2 * ff),
            gate: slot(2 * ff),
            cv: slot(rows * conv),
            go: slot(rows * value),
        };
        let half = [half(), half()];
        let (hfin, logits) = (slot(4 * e), slot(4 * hp.n_vocab));
        let ms = MtpScratch { e: slot(4 * e), hn: slot(4 * e), x: slot(4 * e), a: slot(4 * e), k: slot(4 * kv), kn: slot(4 * kv), v: slot(4 * kv) };
        debug_assert_eq!(off, total);
        let n_gdn = hp.recurrent.iter().filter(|r| **r).count();
        let gate_w = 2 * hp.gdn_v_heads();
        Ok(Wide {
            arena,
            state1: be.alloc(state_bytes.max(4))?,
            scratch: be.alloc((hp.gdn_state_len() * 4).max(4))?,
            ring_q: be.alloc((n_gdn * RING * conv * 4).max(4))?,
            ring_g: be.alloc((n_gdn * RING * gate_w * 4).max(4))?,
            half,
            hfin,
            logits,
            ms,
            conv_dim: conv,
            gate_w,
            base: 0,
            lag: 0,
            active: false,
            stale1: true,
            pending: Vec::new(),
            pass_p0: None,
            h_row: 0,
            lead: 0,
        })
    }

    /// Ring rows `row..` of gdn layer `ig`: `(raw q/k/v, gates)`.
    pub(super) fn ring(&self, ig: usize, row: usize) -> (View, View) {
        (self.ring_q.at_f32((ig * RING + row) * self.conv_dim), self.ring_g.at_f32((ig * RING + row) * self.gate_w))
    }

    /// Forget everything speculative; replica 1 has to be brought up again.
    pub(super) fn clear(&mut self) {
        self.active = false;
        self.stale1 = true;
        self.pending.clear();
        self.pass_p0 = None;
        self.base = 0;
        self.lag = 0;
        self.h_row = 0;
    }
}

/// What one half needs to know about the pass.
pub(super) struct Cols {
    /// tokens in this half, and the column of its first
    pub(super) n: usize,
    pub(super) c0: usize,
    pub(super) p0: usize,
    pub(super) lag: usize,
    pub(super) base: usize,
}

/// One layer for one half. `state` holds this replica's recurrent state.
#[allow(clippy::too_many_arguments)]
pub(super) fn half_layer<B: Backend>(r: &mut Run<'_, '_, B>, hp: &Hparams, layer: &Layer, ig: usize, hf: &Half, c: &Cols, w: &Wide, state: Buf, rope: Buf) -> DevResult<()> {
    let n = c.n;
    let (e, n_ff, eps) = (hp.n_embd, hp.n_ff, hp.f_norm_rms_eps);
    let (conv_dim, value_dim) = (hp.gdn_conv_dim(), hp.gdn_value_dim());
    let (dd, nk, nv) = (hp.gdn_head_dim(), hp.gdn_k_heads(), hp.gdn_v_heads());
    let (attn_w, kv_w, hd, nh, nkv) = (hp.n_embd_attn(), hp.n_embd_kv(), hp.n_embd_head_k, hp.n_head, hp.n_head_kv);
    let pos = c.p0 + c.c0;
    match &layer.mixer {
        Mixer::Gdn(g) => {
            let (q0, g0) = w.ring(ig, c.base);
            let (new_q, new_g) = w.ring(ig, c.base + c.lag + c.c0);
            let (conv_state, s_state) = (View { buf: state, off: g.conv_state.off }, View { buf: state, off: g.s_state.off });
            let xin = r.norm_fold(hf.x, hf.h, hf.xh, true, e, layer.attn_norm, eps, g.qkvz.fold)?;
            // rows: the unfolded tokens, this pass's columns up to this half's
            let rows = c.lag + c.c0 + n;
            let fold = c.lag + 1;
            // product, dense gates and the convolution over all the rows
            let dense = [DenseOut { w: g.alpha.w, dtype: g.alpha.dtype, rows: 2 * nv, y: new_g }];
            r.be.gdn_in(&GdnIn { w: &g.qkvz.w(), x: xin, q: new_q, z: hf.z, conv_dim, h: hf.h, e, dense: &dense, conv_x: q0, conv_rows: rows, pre: None, state: conv_state, kernel: g.conv, cv: hf.cv, ks: hp.ssm_d_conv, n_keep: fold, n_tok: n })?;
            let gdn = GdnArgs { qkv: hf.cv, alpha: g0, beta: g0.add_f32(nv), dt_bias: g.dt_bias, a: g.a, state: s_state, out: hf.go, n_tok: rows, hk: nk, hv: nv, s: dd, eps };
            if c.c0 == 0 {
                r.be.gdn_delta_spec(&GdnSpecArgs { gdn, gate_stride: 2 * nv, pre: None, spec: (n == 2) as usize })?;
            } else {
                // fold what is committed, then run on from a copy of the state
                r.be.gdn_delta_spec(&GdnSpecArgs { gdn: GdnArgs { n_tok: fold, ..gdn }, gate_stride: 2 * nv, pre: None, spec: 0 })?;
                r.be.copy(s_state, w.scratch.into(), hp.gdn_state_len() * 4)?;
                let g1 = g0.add_f32(fold * 2 * nv);
                let rest = GdnArgs { qkv: hf.cv.add_f32(fold * conv_dim), alpha: g1, beta: g1.add_f32(nv), state: w.scratch.into(), out: hf.go.add_f32(fold * value_dim), n_tok: rows - fold, ..gdn };
                r.be.gdn_delta_spec(&GdnSpecArgs { gdn: rest, gate_stride: 2 * nv, pre: None, spec: 0 })?;
            }
            let go = hf.go.add_f32((c.lag + c.c0) * value_dim);
            let regroup = g.grouped.then_some((dd, nk, nv / nk));
            let xin = match g.out.fold {
                Some(f) => {
                    r.be.gated_fold(go, Some(hf.z), hf.rg, n, value_dim, f.block, f.signs, Some((g.norm, dd, eps)), regroup)?;
                    hf.rg
                }
                None => {
                    r.be.norm(NormKind::Rms, go, dd, go, n * nv, dd, Some(g.norm), eps)?;
                    r.be.silu_mul(hf.z, go, go, n * value_dim)?;
                    match regroup {
                        Some((hd, k, rep)) => {
                            r.be.regroup_heads(go, hf.rg, n, hd, k, rep)?;
                            hf.rg
                        }
                        None => go,
                    }
                }
            };
            r.be.linear_ptq1_0_add(&g.out.w(), xin, hf.x, hf.x, n)?;
        }
        Mixer::Attn(a) => {
            let cs = rope.at_f32(pos * hp.n_rot);
            let xin = r.norm_fold(hf.x, hf.h, hf.xh, false, e, layer.attn_norm, eps, a.qkv.fold)?;
            r.be.linear_ptq1_0_split(&a.qkv.w(), xin, &[(2 * attn_w, hf.qf), (kv_w, hf.k), (kv_w, hf.v)], n)?;
            let row = pos * kv_w * 2;
            let (k_row, v_row) = (View { buf: a.k_cache.buf, off: a.k_cache.off + row }, View { buf: a.v_cache.buf, off: a.v_cache.off + row });
            r.be.attn_prep(&AttnPrep { qf: hf.qf, k: hf.k, v: hf.v, qn: hf.qn, kn: hf.kn, k_row, v_row, q_norm: a.q_norm, k_norm: a.k_norm, cs, n_tok: n, n_head: nh, n_head_kv: nkv, hd, n_rot: hp.n_rot, eps })?;
            let at = AttnArgs { q: hf.qn, k_cache: a.k_cache, v_cache: a.v_cache, out: hf.ao, n_tok: n, n_kv: pos + n, n_head: nh, n_head_kv: nkv, hd, scale: 1.0 / (hd as f32).sqrt() };
            r.be.attention_pair(&at)?;
            match a.out.fold {
                Some(f) => r.be.sigmoid_fold(hf.qf.add_f32(hd), 2 * hd, hf.ao, hf.ao, n, nh, hd, f.block, f.signs)?,
                None => r.be.sigmoid_mul(hf.qf.add_f32(hd), 2 * hd, hf.ao, hf.ao, n * nh, hd)?,
            }
            r.be.linear_ptq1_0_add(&a.out.w(), hf.ao, hf.x, hf.x, n)?;
        }
    }
    let xin = r.norm_fold(hf.x, hf.h, hf.xh, false, e, layer.post_norm, eps, layer.gate_up.fold)?;
    match layer.down.fold {
        Some(f) => r.be.linear_gated_fold(&layer.gate_up.w(), xin, hf.gate, hf.up, hf.up, n, f.block, f.signs)?,
        None => {
            r.be.linear_ptq1_0_split(&layer.gate_up.w(), xin, &[(n_ff, hf.gate), (n_ff, hf.up)], n)?;
            r.be.silu_mul(hf.gate, hf.up, hf.up, n * n_ff)?;
        }
    }
    r.be.linear_ptq1_0_add(&layer.down.w(), hf.up, hf.x, hf.x, n)
}
