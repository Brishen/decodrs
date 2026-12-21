//! Multi-sequence decode pass (experiment; docs/agentic-serving.md section 4).
//!
//! `R` independent sequences share one pass over the weights: one row each
//! (or two with a speculative draft row). Every sequence has its own
//! recurrent state and its own contiguous key/value cache region; there is
//! no page table and no scheduler here, and contexts are short. The pass is
//! the op sequence of `GpuModel::forward` with
//!
//! * the backend in the row regime (`Backend::set_rows_exact`): every row is
//!   computed with the arithmetic of a one-row pass, so a sequence's logits
//!   do not depend on what else is in the pass;
//! * RoPE with a position per row (`rope_rows`);
//! * the recurrent ops (causal convolution, gated-delta-net update) as one
//!   launch for all rows, each row with its own state (`conv_silu_rows`,
//!   `gdn_delta_rows`; with draft rows: once per sequence, speculative
//!   kernels), and key/value append and attention once per sequence.
//!
//! This is a test and measurement path beside `GpuModel`, not part of it:
//! nothing in the single-sequence path calls it.

use decodrs_gpu::{AttnArgs, Backend, Buf, GdnArgs, GdnSpecArgs, NormKind, View};

use super::{DevResult, GpuModel, Mixer};

/// One sequence's private state.
struct Seq {
    n_past: usize,
    /// per gated-delta-net layer: `(conv window, recurrent state)` offsets
    /// (in f32) into `MultiSeq::state`
    gdn: Vec<(usize, usize)>,
    /// per attention layer: `(key cache, value cache)` byte offsets into
    /// `MultiSeq::kv`
    attn: Vec<(usize, usize)>,
}

/// `R` live sequences and the activation arena of their passes.
pub struct MultiSeq {
    seqs: Vec<Seq>,
    n_ctx: usize,
    /// rows per sequence in a pass (2 with a draft row)
    per_seq: usize,
    state: Buf,
    kv: Buf,
    arena: Buf,
    // arena views, each `[rows][width]`
    x: View,
    h: View,
    xh: View,
    a: [View; 6],
    up: View,
    gate: View,
    logits: Buf,
    rows_cap: usize,
    /// seconds per backend op, accumulated while profiling
    prof: Option<std::cell::RefCell<std::collections::BTreeMap<&'static str, f64>>>,
}

impl MultiSeq {
    pub fn n_seqs(&self) -> usize {
        self.seqs.len()
    }
    pub fn n_past(&self, seq: usize) -> usize {
        self.seqs[seq].n_past
    }
    /// Time every backend op of the following passes (a device sync after
    /// each: the passes are slower, the shares are right).
    pub fn set_profiling(&mut self, on: bool) {
        self.prof = on.then(Default::default);
    }
    /// `(op, seconds)` accumulated since `set_profiling(true)`.
    pub fn profile(&self) -> Vec<(&'static str, f64)> {
        self.prof.as_ref().map(|p| p.borrow().iter().map(|(k, v)| (*k, *v)).collect()).unwrap_or_default()
    }
    /// Device bytes held (states, caches, arena, logits).
    pub fn device_bytes<B: Backend>(&self, m: &GpuModel<B>) -> usize {
        [self.state, self.kv, self.arena, self.logits].iter().map(|b| m.be.size_of(*b).unwrap_or(0)).sum()
    }
}

impl<B: Backend> GpuModel<B> {
    /// Allocate `n_seq` empty sequences of up to `n_ctx` positions each.
    /// With `draft` a pass may carry a second, speculative row per sequence.
    pub fn multi_new(&mut self, n_seq: usize, n_ctx: usize, draft: bool) -> Result<MultiSeq, String> {
        if !self.ptq {
            return Err("the multi-sequence passes are written for PTQ1_0 weights; this model is block-quantised (serve it with -np 1)".into());
        }
        let hp = &self.hp;
        if n_ctx > self.opts.n_ctx {
            return Err(format!("multi_new: n_ctx {} exceeds the model's RoPE table ({})", n_ctx, self.opts.n_ctx));
        }
        let per_seq = 1 + draft as usize;
        let rows = n_seq * per_seq;
        let (conv_len, s_len) = (hp.conv_state_len(), hp.gdn_state_len());
        let kv_w = hp.n_embd_kv();
        let mut seqs = Vec::new();
        let (mut so, mut ko) = (0usize, 0usize);
        for _ in 0..n_seq {
            let mut s = Seq { n_past: 0, gdn: Vec::new(), attn: Vec::new() };
            for layer in &self.layers {
                match &layer.mixer {
                    Mixer::Gdn(_) => {
                        s.gdn.push((so, so + conv_len));
                        so += conv_len + s_len;
                    }
                    Mixer::Attn(_) => {
                        // one spare row: the draft row's keys and values
                        let bytes = (n_ctx + 1) * kv_w * 2;
                        s.attn.push((ko, ko + bytes));
                        ko += 2 * bytes;
                    }
                }
            }
            seqs.push(s);
        }
        let dev = |e: decodrs_gpu::Error| e.to_string();
        let widths = super::SlotWidths::new(hp);
        let w6 = [widths.w[4], widths.w[5], widths.w[6], widths.w[7], widths.w[8], widths.w[9]];
        let total: usize = 3 * hp.n_embd + w6.iter().sum::<usize>() + 2 * hp.n_ff;
        let state = self.be.alloc(so.max(1) * 4).map_err(dev)?;
        let kv = self.be.alloc(ko.max(4)).map_err(dev)?;
        let arena = self.be.alloc(rows * total * 4).map_err(dev)?;
        let logits = self.be.alloc(rows * hp.n_vocab * 4).map_err(dev)?;
        let mut off = 0usize;
        let mut take = |w: usize| {
            let v = arena.at_f32(off);
            off += rows * w;
            v
        };
        let (x, h, xh) = (take(hp.n_embd), take(hp.n_embd), take(hp.n_embd));
        let a = [take(w6[0]), take(w6[1]), take(w6[2]), take(w6[3]), take(w6[4]), take(w6[5])];
        let (up, gate) = (take(hp.n_ff), take(hp.n_ff));
        Ok(MultiSeq { seqs, n_ctx, per_seq, state, kv, arena, x, h, xh, a, up, gate, logits, rows_cap: rows, prof: None })
    }

    pub fn multi_free(&mut self, m: MultiSeq) {
        let _ = self.be.sync();
        for b in [m.state, m.kv, m.arena, m.logits] {
            let _ = self.be.free(b);
        }
    }

    /// One pass: sequence `seqs[i]` appends `tokens[i]` at its position.
    /// With `drafts` every sequence also evaluates `drafts[i]` at the next
    /// position as a speculative row (it leaves the sequence's state and
    /// position untouched; its logits are row `2*i + 1`). Queues everything;
    /// the logits of all rows end up on the device (`multi_logits`,
    /// `multi_argmax`). A sequence may appear at most once.
    pub fn multi_eval(&mut self, m: &mut MultiSeq, seqs: &[usize], tokens: &[u32], drafts: Option<&[u32]>) -> Result<(), String> {
        let ps = 1 + drafts.is_some() as usize;
        if seqs.len() != tokens.len() || drafts.is_some_and(|d| d.len() != tokens.len()) || ps > m.per_seq || seqs.len() * ps > m.rows_cap {
            return Err("multi_eval: one token (and one draft) per sequence, within the allocated rows".into());
        }
        for (i, s) in seqs.iter().enumerate() {
            if *s >= m.seqs.len() || seqs[..i].contains(s) {
                return Err("multi_eval: unknown or repeated sequence".into());
            }
            if m.seqs[*s].n_past + ps > m.n_ctx + (ps - 1) {
                return Err("multi_eval: context overflow".into());
            }
        }
        let mut row_tokens = Vec::with_capacity(seqs.len() * ps);
        let mut pos = Vec::with_capacity(seqs.len() * ps);
        for (i, s) in seqs.iter().enumerate() {
            row_tokens.push(tokens[i]);
            pos.push(m.seqs[*s].n_past as u32);
            if let Some(d) = drafts {
                row_tokens.push(d[i]);
                pos.push(m.seqs[*s].n_past as u32 + 1);
            }
        }
        self.be.set_rows_exact(true);
        let r = self.multi_forward(m, seqs, &row_tokens, &pos, ps);
        self.be.set_rows_exact(false);
        r.map_err(|e| e.to_string())?;
        for s in seqs {
            m.seqs[*s].n_past += 1;
        }
        Ok(())
    }

    fn multi_forward(&mut self, m: &MultiSeq, seqs: &[usize], tokens: &[u32], pos: &[u32], ps: usize) -> DevResult<()> {
        let GpuModel { be, hp, layers, embd, host_embd, gguf, embd_fold, rope, out_norm, output, .. } = self;
        let n = tokens.len();
        let e = hp.n_embd;
        let n_ff = hp.n_ff;
        let eps = hp.f_norm_rms_eps;
        let (conv_dim, value_dim) = (hp.gdn_conv_dim(), hp.gdn_value_dim());
        let (d, nk, nv) = (hp.gdn_head_dim(), hp.gdn_k_heads(), hp.gdn_v_heads());
        let (attn_w, kv_w, hd, nh, nkv) = (hp.n_embd_attn(), hp.n_embd_kv(), hp.n_embd_head_k, hp.n_head, hp.n_head_kv);
        let ks = hp.ssm_d_conv;
        let rope_t: View = (*rope).into();
        // optional per-op times (`MultiSeq::set_profiling`): a sync after every op
        let prof = m.prof.as_ref();
        if prof.is_some() {
            be.sync()?;
        }
        let mut last = std::time::Instant::now();
        macro_rules! tick {
            ($name:expr) => {
                if let Some(p) = prof {
                    be.sync()?;
                    let now = std::time::Instant::now();
                    *p.borrow_mut().entry($name).or_insert(0.0) += (now - last).as_secs_f64();
                    #[allow(unused_assignments)]
                    {
                        last = now;
                    }
                }
            };
        }

        Self::embed_tokens(be, *embd, host_embd.as_ref(), gguf, e, tokens, m.x)?;
        if let Some(f) = embd_fold {
            be.hadamard(m.x, m.x, n, e, f.block, f.signs, true)?;
            tick!("hadamard");
        }
        // norm + fold of the residual stream for a folded consumer
        macro_rules! norm_fold {
            ($w:expr, $fold:expr, $need_h:expr) => {{
                match $fold {
                    Some(f) => {
                        be.norm_hadamard(m.x, ($need_h).then_some(m.h), m.xh, n, e, Some($w), eps, f.block, f.signs)?;
                        tick!("norm_hadamard");
                        m.xh
                    }
                    None => {
                        be.norm(NormKind::Rms, m.x, e, m.h, n, e, Some($w), eps)?;
                        tick!("norm");
                        m.h
                    }
                }
            }};
        }
        let (mut ig, mut ia) = (0usize, 0usize);
        for layer in layers.iter() {
            match &layer.mixer {
                Mixer::Gdn(g) => {
                    let (qkv, z, cv, go, rg, al) = (m.a[0], m.a[1], m.a[2], m.a[3], m.a[4], m.a[5]);
                    let xin = norm_fold!(layer.attn_norm, g.qkvz.fold, true);
                    be.linear_ptq1_0_split(&g.qkvz.w(), xin, &[(conv_dim, qkv), (value_dim, z)], n)?;
                    tick!("linear_ptq1_0_split");
                    // gates: row t holds [alpha | beta] (stacked) or alpha rows then beta rows
                    let (gate_stride, beta_off) = if g.alpha_beta_stacked {
                        be.linear_dense(g.alpha.w, g.alpha.dtype, 2 * nv, e, m.h, al, n)?;
                        tick!("linear_dense");
                        (2 * nv, nv)
                    } else {
                        be.linear_dense(g.alpha.w, g.alpha.dtype, nv, e, m.h, al, n)?;
                        tick!("linear_dense");
                        be.linear_dense(g.beta.w, g.beta.dtype, nv, e, m.h, al.add_f32(n * nv), n)?;
                        tick!("linear_dense");
                        (nv, n * nv)
                    };
                    // sequence-dependent: each row its own state
                    if ps == 1 {
                        // one launch for all rows (bit-identical per row to a call per sequence)
                        let conv_states: Vec<View> = seqs.iter().map(|s| m.state.at_f32(m.seqs[*s].gdn[ig].0)).collect();
                        let s_states: Vec<View> = seqs.iter().map(|s| m.state.at_f32(m.seqs[*s].gdn[ig].1)).collect();
                        be.conv_silu_rows(qkv, &conv_states, g.conv, cv, conv_dim, ks)?;
                        tick!("conv_silu_rows");
                        let args = GdnArgs { qkv: cv, alpha: al, beta: al.add_f32(beta_off), dt_bias: g.dt_bias, a: g.a, state: s_states[0], out: go, n_tok: 1, hk: nk, hv: nv, s: d, eps };
                        be.gdn_delta_rows(&args, gate_stride, &s_states)?;
                        tick!("gdn_delta_rows");
                    } else {
                        // [token, draft] per sequence: the state is carried as after the token only
                        for (i, s) in seqs.iter().enumerate() {
                            let (co, so) = m.seqs[*s].gdn[ig];
                            let (conv_state, s_state) = (m.state.at_f32(co), m.state.at_f32(so));
                            let r0 = i * ps;
                            let args = GdnArgs {
                                qkv: cv.add_f32(r0 * conv_dim),
                                alpha: al.add_f32(r0 * gate_stride),
                                beta: al.add_f32(r0 * gate_stride + beta_off),
                                dt_bias: g.dt_bias,
                                a: g.a,
                                state: s_state,
                                out: go.add_f32(r0 * value_dim),
                                n_tok: ps,
                                hk: nk,
                                hv: nv,
                                s: d,
                                eps,
                            };
                            be.conv_silu_spec(None, qkv.add_f32(r0 * conv_dim), conv_state, g.conv, cv.add_f32(r0 * conv_dim), 2, conv_dim, ks, 1)?;
                            tick!("conv_silu_spec");
                            be.gdn_delta_spec(&GdnSpecArgs { gdn: args, gate_stride, pre: None, spec: true })?;
                            tick!("gdn_delta_spec");
                        }
                    }
                    ig += 1;
                    let regroup = g.grouped.then_some((d, nk, nv / nk));
                    let xin = match g.out.fold {
                        Some(f) => {
                            be.gated_fold(go, Some(z), rg, n, value_dim, f.block, f.signs, Some((g.norm, d, eps)), regroup)?;
                            tick!("gated_fold");
                            rg
                        }
                        None => {
                            be.norm(NormKind::Rms, go, d, go, n * nv, d, Some(g.norm), eps)?;
                            tick!("norm");
                            be.silu_mul(z, go, go, n * value_dim)?;
                            tick!("silu_mul");
                            match regroup {
                                Some((hd, k, rep)) => {
                                    be.regroup_heads(go, rg, n, hd, k, rep)?;
                                    tick!("regroup_heads");
                                    rg
                                }
                                None => go,
                            }
                        }
                    };
                    be.linear_ptq1_0_add(&g.out.w(), xin, m.x, m.x, n)?;
                    tick!("linear_ptq1_0_add");
                }
                Mixer::Attn(a) => {
                    let (qf, k, qn, ao, kn, v) = (m.a[0], m.a[1], m.a[2], m.a[3], m.a[4], m.a[5]);
                    let xin = norm_fold!(layer.attn_norm, a.qkv.fold, false);
                    be.linear_ptq1_0_split(&a.qkv.w(), xin, &[(2 * attn_w, qf), (kv_w, k), (kv_w, v)], n)?;
                    tick!("linear_ptq1_0_split");
                    be.norm(NormKind::Rms, qf, 2 * hd, qn, n * nh, hd, Some(a.q_norm), eps)?;
                    tick!("norm");
                    be.norm(NormKind::Rms, k, hd, kn, n * nkv, hd, Some(a.k_norm), eps)?;
                    tick!("norm");
                    be.rope_rows(qn, rope_t, pos, nh, hd, hp.n_rot)?;
                    tick!("rope_rows");
                    be.rope_rows(kn, rope_t, pos, nkv, hd, hp.n_rot)?;
                    tick!("rope_rows");
                    if ps == 1 {
                        // every row appends to its own sequence's cache: one launch each for K and V
                        let kd: Vec<View> = seqs.iter().map(|s| m.kv.at(m.seqs[*s].attn[ia].0 + m.seqs[*s].n_past * kv_w * 2)).collect();
                        let vd: Vec<View> = seqs.iter().map(|s| m.kv.at(m.seqs[*s].attn[ia].1 + m.seqs[*s].n_past * kv_w * 2)).collect();
                        be.store_f16_rows(kn, &kd, kv_w)?;
                        tick!("store_f16_rows");
                        be.store_f16_rows(v, &vd, kv_w)?;
                        tick!("store_f16_rows");
                    }
                    for (i, s) in seqs.iter().enumerate() {
                        let (ko, vo) = m.seqs[*s].attn[ia];
                        let p0 = m.seqs[*s].n_past;
                        let r0 = i * ps;
                        let row = p0 * kv_w * 2;
                        if ps > 1 {
                            be.store_f16(kn.add_f32(r0 * kv_w), m.kv.at(ko + row), ps * kv_w)?;
                            tick!("store_f16");
                            be.store_f16(v.add_f32(r0 * kv_w), m.kv.at(vo + row), ps * kv_w)?;
                            tick!("store_f16");
                        }
                        let args = AttnArgs {
                            q: qn.add_f32(r0 * attn_w),
                            k_cache: m.kv.at(ko),
                            v_cache: m.kv.at(vo),
                            out: ao.add_f32(r0 * attn_w),
                            n_tok: ps,
                            n_kv: p0 + ps,
                            n_head: nh,
                            n_head_kv: nkv,
                            hd,
                            scale: 1.0 / (hd as f32).sqrt(),
                        };
                        // the decode kernel: each query equals a one-query call at its position
                        be.attention_pair(&args)?;
                        tick!("attention_pair");
                    }
                    ia += 1;
                    be.sigmoid_mul(qf.add_f32(hd), 2 * hd, ao, ao, n * nh, hd)?;
                    tick!("sigmoid_mul");
                    let xin = match a.out.fold {
                        Some(f) => {
                            be.hadamard(ao, ao, n, attn_w, f.block, f.signs, false)?;
                            tick!("hadamard");
                            ao
                        }
                        None => ao,
                    };
                    be.linear_ptq1_0_add(&a.out.w(), xin, m.x, m.x, n)?;
                    tick!("linear_ptq1_0_add");
                }
            }
            // ---- feed-forward
            let xin = norm_fold!(layer.post_norm, layer.gate_up.fold, false);
            be.linear_ptq1_0_split(&layer.gate_up.w(), xin, &[(n_ff, m.gate), (n_ff, m.up)], n)?;
            tick!("linear_ptq1_0_split");
            let xin = match layer.down.fold {
                Some(f) => {
                    be.gated_fold(m.up, Some(m.gate), m.up, n, n_ff, f.block, f.signs, None, None)?;
                    tick!("gated_fold");
                    m.up
                }
                None => {
                    be.silu_mul(m.gate, m.up, m.up, n * n_ff)?;
                    tick!("silu_mul");
                    m.up
                }
            };
            be.linear_ptq1_0_add(&layer.down.w(), xin, m.x, m.x, n)?;
            tick!("linear_ptq1_0_add");
        }
        // ---- head: every row's logits
        let xin = norm_fold!(*out_norm, output.fold, false);
        be.linear_ptq1_0(&output.w(), xin, m.logits.into(), n)?;
        tick!("linear_ptq1_0 (head)");
        Ok(())
    }

    /// The logits of the first `n_rows` rows of the last pass, `[n_rows][n_vocab]`.
    pub fn multi_logits(&mut self, m: &MultiSeq, n_rows: usize) -> Result<Vec<f32>, String> {
        self.be.download_f32(m.logits.into(), n_rows * self.hp.n_vocab).map_err(|e| e.to_string())
    }

    /// Arg-max of each of the first `n_rows` rows of logits of the last pass
    /// (device side, one read-back).
    pub fn multi_argmax(&mut self, m: &MultiSeq, n_rows: usize) -> Result<Vec<u32>, String> {
        self.be.argmax_rows(m.logits.into(), self.hp.n_vocab, n_rows).map_err(|e| e.to_string())
    }
}
