//! The wide pass itself: both halves layer by layer, the fold of accepted
//! drafts, and the ring's housekeeping. See [`super::wide`].

use decodrs_gpu::{Backend, GdnArgs, GdnSpecArgs, View};

use super::wide::{half_layer, Cols, RING};
use super::{DevResult, GpuModel, Mixer, Run};

impl<B: Backend> GpuModel<B> {
    /// One wide pass of `tokens` (1..=4) at positions `n_past..`, the first
    /// committed and the others speculative. Queues everything.
    pub(super) fn forward_wide(&mut self, tokens: &[u32]) -> DevResult<()> {
        let GpuModel { be, hp, layers, embd, host_embd, gguf, embd_fold, rope, out_norm, output, n_past, wide, state, .. } = self;
        let w = wide.as_ref().expect("caller checked");
        let (p0, e, eps) = (*n_past, hp.n_embd, hp.f_norm_rms_eps);
        let two = be.replicas() >= 2;
        let states = [*state, w.state1];
        let n_half = [tokens.len().min(2), tokens.len().saturating_sub(2)];
        let mut r = Run { be, prof: None, trace: None, n: 0 };
        let cols = |hi: usize| Cols { n: n_half[hi], c0: 2 * hi, p0, lag: w.lag, base: w.base };
        // half A runs on the replica that verified the last accepted token:
        // it holds every row written so far, so only half B fetches
        let lead = w.lead;
        let kv_w = hp.n_embd_kv();
        let since = w.pass_p0.unwrap_or(0);
        macro_rules! on {
            ($hi:expr) => {
                if two {
                    r.be.on_replica(Some(lead ^ $hi))?;
                }
                r.n = n_half[$hi];
            };
        }
        for hi in 0..2 {
            if n_half[hi] == 0 {
                continue;
            }
            on!(hi);
            let toks = &tokens[2 * hi..2 * hi + n_half[hi]];
            Self::embed_tokens(r.be, *embd, host_embd.as_ref(), gguf, e, toks, w.half[hi].x)?;
            if let Some(f) = embd_fold {
                r.be.hadamard(w.half[hi].x, w.half[hi].x, toks.len(), e, f.block, f.signs, true)?;
            }
        }
        let mut ig = 0usize;
        for layer in layers.iter() {
            for hi in 0..2 {
                if n_half[hi] == 0 {
                    continue;
                }
                on!(hi);
                if two && hi == 1 {
                    // what half A just wrote for this layer, and whatever of
                    // the last pass this replica has not seen: one copy each
                    match &layer.mixer {
                        Mixer::Gdn(_) => {
                            let (q, g) = w.ring(ig, w.base);
                            r.be.fetch(q, (w.lag + 2) * w.conv_dim * 4)?;
                            r.be.fetch(g, (w.lag + 2) * w.gate_w * 4)?;
                        }
                        Mixer::Attn(a) => {
                            let (row, n) = (since * kv_w * 2, (p0 + 2 - since) * kv_w * 2);
                            r.be.fetch(View { buf: a.k_cache.buf, off: a.k_cache.off + row }, n)?;
                            r.be.fetch(View { buf: a.v_cache.buf, off: a.v_cache.off + row }, n)?;
                        }
                    }
                }
                half_layer(&mut r, hp, layer, ig, &w.half[hi], &cols(hi), w, states[lead ^ hi], *rope)?;
            }
            ig += matches!(layer.mixer, Mixer::Gdn(_)) as usize;
        }
        for hi in 0..2 {
            if n_half[hi] == 0 {
                continue;
            }
            on!(hi);
            let hf = &w.half[hi];
            let xin = r.norm_fold(hf.x, w.hfin.add_f32(2 * hi * e), hf.xh, true, e, *out_norm, eps, output.fold)?;
            r.be.linear_ptq1_0(&output.w(), xin, w.logits.add_f32(2 * hi * hp.n_vocab), n_half[hi])?;
        }
        if two {
            r.be.on_replica(None)?;
        }
        Ok(())
    }

    /// Fold the `lag` accepted drafts into both replicas' recurrent state.
    pub(super) fn wide_fold(&mut self) -> DevResult<()> {
        let GpuModel { be, hp, layers, wide, state, .. } = self;
        let w = wide.as_mut().expect("caller checked");
        if w.lag == 0 {
            return Ok(());
        }
        let (conv_dim, nv, nk, dd) = (hp.gdn_conv_dim(), hp.gdn_v_heads(), hp.gdn_k_heads(), hp.gdn_head_dim());
        let two = be.replicas() >= 2;
        for (hi, st) in [*state, w.state1].into_iter().enumerate() {
            if two {
                be.on_replica(Some(hi))?;
            }
            let hf = &w.half[hi];
            let mut ig = 0usize;
            for layer in layers.iter() {
                let Mixer::Gdn(g) = &layer.mixer else { continue };
                let (q0, g0) = w.ring(ig, w.base);
                ig += 1;
                be.conv_silu_spec(None, q0, View { buf: st, off: g.conv_state.off }, g.conv, hf.cv, w.lag, conv_dim, hp.ssm_d_conv, w.lag)?;
                let gdn = GdnArgs { qkv: hf.cv, alpha: g0, beta: g0.add_f32(nv), dt_bias: g.dt_bias, a: g.a, state: View { buf: st, off: g.s_state.off }, out: hf.go, n_tok: w.lag, hk: nk, hv: nv, s: dd, eps: hp.f_norm_rms_eps };
                be.gdn_delta_spec(&GdnSpecArgs { gdn, gate_stride: 2 * nv, pre: None, spec: false })?;
            }
        }
        if two {
            be.on_replica(None)?;
        }
        w.base += w.lag;
        w.lag = 0;
        Ok(())
    }

    /// Move the unfolded rows to the front of the ring when the next pass
    /// would run off its end.
    pub(super) fn wide_ring_room(&mut self) -> DevResult<()> {
        let GpuModel { be, hp, wide, .. } = self;
        let w = wide.as_mut().expect("caller checked");
        if w.base + w.lag + 4 <= RING {
            return Ok(());
        }
        if w.lag > 0 {
            let n_gdn = hp.recurrent.iter().filter(|r| **r).count();
            for ig in 0..n_gdn {
                let ((qs, gs), (qd, gd)) = (w.ring(ig, w.base), w.ring(ig, 0));
                be.copy(qs, qd, w.lag * w.conv_dim * 4)?;
                be.copy(gs, gd, w.lag * w.gate_w * 4)?;
            }
        }
        w.base = 0;
        Ok(())
    }
}
