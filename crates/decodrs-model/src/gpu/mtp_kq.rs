//! The MTP draft head (`blk.<n_layer>`) of a block-quantised trunk
//! (K-quants, Q8_0, ...), e.g. `VIGOR-27B.Q5_K_M.gguf`. Same math as
//! [`crate::mtp`] (llama.cpp's `llama_model_qwen35::graph_mtp`), driven the
//! way llama.cpp's `common_speculative_impl_draft_mtp` drives it:
//!
//! * after every general pass, the head writes its KV rows for all the
//!   pass's rows (speculative ones included: a rejected row is overwritten
//!   by the next token at its position, like the trunk's), each from its
//!   token's embedding (an image row: the image embedding) and the trunk's
//!   final-normed hidden state of the row before it;
//! * a draft step for token `t` at position `p` feeds `(t, h_{p-1})`
//!   through the whole block, takes the arg-max of the logits, and chains:
//!   the next step is fed the drafted token and the head's own final-normed
//!   hidden state (`h_nextn`), at `p + 1`.
//!
//! Unlike the PTQ1_0 head ([`super::draft`]) the matrices stay in their file
//! format and go through the trunk's linears, so prefill rows use the
//! batched kernels. Verification is the trunk's [`GpuModel::eval_spec`]; the
//! bookkeeping around it is [`crate::mtp_spec::MtpSpec`]'s.
//!
//! Hidden states: the state buffer's tail holds `h` of position
//! `n_past - 1` (snapshots carry it), and the last [`MAX_LOGIT_ROWS`] rows
//! of the latest pass are kept too, for a draft after accepted drafts.

use decodrs_gguf::{GgufFile, TensorInfo};
use decodrs_gpu::qmat::QFmt;
use decodrs_gpu::{AttnArgs, Backend, Buf, NormKind, View};

use super::draft::host_rows;
use super::{tensor, unsupported, DevResult, GpuModel, Loader, Stack, StackW, MAX_LOGIT_ROWS};
use crate::hparams::{Hparams, ModelError};
use crate::mtp::mtp_name;

/// The head of a block-quantised trunk on the device.
pub(super) struct KqHead {
    /// the head's embedding table (`nextn.embed_tokens`, else the trunk's), host side
    embed: TensorInfo,
    enorm: View,
    hnorm: View,
    attn_norm: View,
    post_norm: View,
    head_norm: View,
    q_norm: View,
    k_norm: View,
    /// `eh_proj` split by input half: embedding half, hidden half
    eh_e: Stack,
    eh_h: Stack,
    q: Stack,
    k: Stack,
    v: Stack,
    o: Stack,
    gate_up: Stack,
    down: Stack,
    k_cache: View,
    v_cache: View,
    /// one draft step's scratch
    sc: Scratch,
    /// final-normed trunk hidden states of the last `hrows_n` rows of the
    /// latest pass, `[MAX_LOGIT_ROWS][n_embd]`, the first at position `hrows_p0`
    hrows: View,
    hrows_p0: usize,
    hrows_n: usize,
    /// the input rows of an image pass (`[chunk][n_embd]`, on first use)
    img: Option<Buf>,
}

/// Scratch of one draft row.
#[derive(Clone, Copy)]
struct Scratch {
    e: View,
    hn: View,
    x: View,
    a: View,
    t: View,
    qf: View,
    qn: View,
    ao: View,
    k: View,
    kn: View,
    v: View,
    h: View,
    act: View,
    gate: View,
    /// the head's `h_nextn` (fed to the next step of a chain)
    hout: View,
    logits: View,
}

/// f32 elements of [`Scratch`].
fn scratch_len(hp: &Hparams) -> usize {
    let (e, attn, kv) = (hp.n_embd, hp.n_embd_attn(), hp.n_embd_kv());
    7 * e + 2 * attn + attn + attn + 3 * kv + 2 * hp.n_ff + hp.n_vocab
}

const MATS: [&str; 8] = ["nextn.eh_proj.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"];

/// Device bytes of the head: `(fixed, per context token)`, `None` when a
/// matrix is missing or not block-quantised.
pub(super) fn head_bytes(g: &GgufFile, hp: &Hparams, il: usize) -> Option<(usize, usize)> {
    let mut fixed = 0usize;
    for name in MATS {
        let t = g.tensor(&mtp_name(il, name))?;
        QFmt::from_ggml(t.ggml_type)?;
        fixed += t.nbytes as usize;
    }
    fixed += (5 * hp.n_embd + 2 * hp.n_embd_head_k) * 4 + (scratch_len(hp) + MAX_LOGIT_ROWS * hp.n_embd) * 4;
    Some((fixed, 2 * hp.n_embd_kv() * 2))
}

impl KqHead {
    /// Load block `il` (after the trunk's head: the same device).
    pub(super) fn load<B: Backend>(ld: &mut Loader<'_, B>, il: usize, n_ctx: usize) -> Result<KqHead, ModelError> {
        let (g, hp) = (ld.g, ld.hp);
        let e = hp.n_embd;
        let (attn_w, kv_w, hd) = (hp.n_embd_attn(), hp.n_embd_kv(), hp.n_embd_head_k);
        let n = |s: &str| mtp_name(il, s);
        // the head's own table, or (llama.cpp's fallback) the trunk's, plain rows
        let embed = match g.tensor(&n("nextn.embed_tokens.weight")) {
            Some(t) => t.clone(),
            None => tensor(g, "token_embd.weight")?.clone(),
        };
        if embed.dims != [e as u64, hp.n_vocab as u64] {
            return unsupported(format!("{}: dims {:?}", embed.name, embed.dims));
        }
        let head_norm_name = if g.tensor(&n("nextn.shared_head_norm.weight")).is_some() { n("nextn.shared_head_norm.weight") } else { "output_norm.weight".to_string() };
        let mut params = Vec::new();
        let mut offs = Vec::new();
        for (name, len) in [(n("nextn.enorm.weight"), e), (n("nextn.hnorm.weight"), e), (n("attn_norm.weight"), e), (n("post_attention_norm.weight"), e), (head_norm_name, e), (n("attn_q_norm.weight"), hd), (n("attn_k_norm.weight"), hd)] {
            let t = tensor(g, &name)?;
            if t.n_elements() as usize != len {
                return unsupported(format!("{name}: {} elements, expected {len}", t.n_elements()));
            }
            offs.push(params.len());
            params.extend(g.dequantize_f32(t)?);
        }
        let pbuf = ld.be.alloc_f32(&params).map_err(super::dev)?;
        ld.weights += params.len() * 4;
        let pv = |i: usize| pbuf.at_f32(offs[i]);

        // eh_proj reads [embedding | hidden]: its columns split in two
        // matrices, so that the halves multiply separate activations
        let t = tensor(g, &n("nextn.eh_proj.weight"))?;
        let tn = decodrs_gguf::type_name(t.ggml_type);
        let Some(fmt) = QFmt::from_ggml(t.ggml_type) else {
            return unsupported(format!("{}: weight type {tn} (the device draft head of a block-quantised trunk takes block-quantised weights)", t.name));
        };
        if t.dims != [2 * e as u64, e as u64] || !e.is_multiple_of(fmt.col_multiple()) {
            return unsupported(format!("{}: dims {:?} in {tn}", t.name, t.dims));
        }
        let bytes = g.tensor_bytes(t);
        let row = bytes.len() / e;
        let (mut be_, mut bh) = (Vec::with_capacity(bytes.len() / 2), Vec::with_capacity(bytes.len() / 2));
        for r in bytes.chunks_exact(row) {
            be_.extend_from_slice(&r[..row / 2]);
            bh.extend_from_slice(&r[row / 2..]);
        }
        let eh_e = Stack { mat: StackW::Q(vec![ld.be.load_qmat(fmt, &be_, e, e, 1, None).map_err(super::dev)?]), fold: None };
        let eh_h = Stack { mat: StackW::Q(vec![ld.be.load_qmat(fmt, &bh, e, e, 1, None).map_err(super::dev)?]), fold: None };
        ld.weights += bytes.len();
        drop((be_, bh));
        let q = ld.stack(&[n("attn_q.weight")], e, &[2 * attn_w])?;
        let k = ld.stack(&[n("attn_k.weight")], e, &[kv_w])?;
        let v = ld.stack(&[n("attn_v.weight")], e, &[kv_w])?;
        let o = ld.stack(&[n("attn_output.weight")], attn_w, &[e])?;
        let gate_up = ld.gate_up(n("ffn_gate.weight"), n("ffn_up.weight"), e, hp.n_ff)?;
        let down = ld.stack(&[n("ffn_down.weight")], hp.n_ff, &[e])?;
        for s in [&q, &k, &v, &o, &gate_up, &down] {
            if s.is_ptq() {
                return unsupported("a PTQ1_0 matrix in the draft head of a block-quantised trunk".into());
            }
        }

        let cache = ld.be.alloc((2 * n_ctx * kv_w * 2).max(4)).map_err(super::dev)?;
        let sbuf = ld.be.alloc((scratch_len(hp) + MAX_LOGIT_ROWS * e) * 4).map_err(super::dev)?;
        let mut off = 0usize;
        let mut slot = |len: usize| {
            let v = sbuf.at_f32(off);
            off += len;
            v
        };
        let sc = Scratch {
            e: slot(e),
            hn: slot(e),
            x: slot(e),
            a: slot(e),
            t: slot(e),
            h: slot(e),
            hout: slot(e),
            qf: slot(2 * attn_w),
            qn: slot(attn_w),
            ao: slot(attn_w),
            k: slot(kv_w),
            kn: slot(kv_w),
            v: slot(kv_w),
            act: slot(hp.n_ff),
            gate: slot(hp.n_ff),
            logits: slot(hp.n_vocab),
        };
        let hrows = slot(MAX_LOGIT_ROWS * e);
        debug_assert_eq!(off, scratch_len(hp) + MAX_LOGIT_ROWS * e);
        Ok(KqHead {
            embed,
            enorm: pv(0),
            hnorm: pv(1),
            attn_norm: pv(2),
            post_norm: pv(3),
            head_norm: pv(4),
            q_norm: pv(5),
            k_norm: pv(6),
            eh_e,
            eh_h,
            q,
            k,
            v,
            o,
            gate_up,
            down,
            k_cache: cache.into(),
            v_cache: cache.at(n_ctx * kv_w * 2),
            sc,
            hrows,
            hrows_p0: 0,
            hrows_n: 0,
            img: None,
        })
    }

    /// Forget the kept hidden rows (reset, restore).
    pub(super) fn forget(&mut self) {
        self.hrows_n = 0;
    }
}

/// Logit lead of a drafted token over the head's runner-up below which the
/// chain stops (`DECODRS_MTP_GAP`; 0 keeps drafting to the limit).
const DRAFT_GAP: f32 = 2.0;

fn draft_gap() -> f32 {
    static G: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *G.get_or_init(|| std::env::var("DECODRS_MTP_GAP").ok().and_then(|v| v.parse().ok()).unwrap_or(DRAFT_GAP))
}

/// `act = silu(gate) * up` of `n` rows (one launch for a GLU stack).
fn ffn_act<B: Backend>(be: &mut B, w: &Stack, x: View, act: View, gate: View, n: usize, n_ff: usize) -> DevResult<()> {
    match &w.mat {
        StackW::Glu(m) => be.linear_q_glu(m, x, act, n),
        _ => {
            w.split(be, x, &[(n_ff, gate), (n_ff, act)], n)?;
            be.silu_mul(gate, act, act, n * n_ff)
        }
    }
}

impl<B: Backend> GpuModel<B> {
    /// True when a draft head for a block-quantised trunk is loaded
    /// (drafting goes through [`crate::mtp_spec::MtpSpec`]).
    pub fn has_kq_draft_head(&self) -> bool {
        self.kq.is_some()
    }

    /// Before a pass whose input rows are already in `slots.x` (an image):
    /// keep them, they are the head's embeddings of those rows.
    pub(super) fn kq_keep_input(&mut self, n: usize) -> DevResult<()> {
        let e = self.hp.n_embd;
        let cap = self.chunk_capacity;
        let Some(k) = self.kq.as_mut() else { return Ok(()) };
        if k.img.is_none() {
            k.img = Some(self.be.alloc(cap * e * 4)?);
        }
        let dst = k.img.unwrap();
        self.be.copy(self.slots.x, dst.into(), n * e * 4)
    }

    /// After a general pass of `tokens` at positions `p0..` (`nc` of them
    /// committed; `cs` the pass's rope rows, `image`: its inputs were kept by
    /// [`kq_keep_input`](Self::kq_keep_input)): the head's KV rows for all of
    /// them, and the trunk's hidden states kept for drafting. Uses the
    /// activation arena (idle after the pass) but `slots.x` and the logits.
    pub(super) fn kq_after_pass(&mut self, tokens: &[u32], p0: usize, nc: usize, cs: View, image: bool) -> DevResult<()> {
        let GpuModel { be, hp, gguf, slots: s, out_norm, kq, state, plan, .. } = self;
        let Some(m) = kq.as_mut() else { return Ok(()) };
        let n = tokens.len();
        let e = hp.n_embd;
        let eps = hp.f_norm_rms_eps;
        let (kv_w, hd, nkv) = (hp.n_embd_kv(), hp.n_embd_head_k, hp.n_head_kv);
        let h_last = state.at(plan.state - e * 4);
        // trunk hidden states, final-normed: [h_0 .. h_{n-1}]
        let hh = s.h;
        be.norm(NormKind::Rms, s.x, e, hh, n, e, Some(*out_norm), eps)?;
        // the head's normed hidden input: [hnorm(h_last), hnorm(h_0) .. hnorm(h_{n-2})]
        let hn = s.xh;
        be.norm(NormKind::Rms, h_last, e, hn, 1, e, Some(m.hnorm), eps)?;
        if n > 1 {
            be.norm(NormKind::Rms, hh, e, hn.add_f32(e), n - 1, e, Some(m.hnorm), eps)?;
        }
        // embeddings, normed
        let emb = s.t;
        if image {
            be.copy(m.img.expect("kept by kq_keep_input").into(), emb, n * e * 4)?;
        } else {
            be.upload_f32(emb, &host_rows(gguf, &m.embed, tokens)?)?;
        }
        be.norm(NormKind::Rms, emb, e, emb, n, e, Some(m.enorm), eps)?;
        let (x, a, t) = (s.a0, s.a2, s.a3);
        m.eh_e.apply(be, emb, x, n)?;
        m.eh_h.apply_add(be, hn, x, x, t, n)?;
        be.norm(NormKind::Rms, x, e, a, n, e, Some(m.attn_norm), eps)?;
        let (k, kn, v) = (s.a1, s.a4, s.a5);
        m.k.apply(be, a, k, n)?;
        m.v.apply(be, a, v, n)?;
        be.norm(NormKind::Rms, k, hd, kn, n * nkv, hd, Some(m.k_norm), eps)?;
        be.rope(kn, cs, n, nkv, hd, hp.n_rot)?;
        let row = p0 * kv_w * 2;
        be.store_f16(kn, View { buf: m.k_cache.buf, off: m.k_cache.off + row }, n * kv_w)?;
        be.store_f16(v, View { buf: m.v_cache.buf, off: m.v_cache.off + row }, n * kv_w)?;
        // hidden states to keep
        be.copy(hh.add_f32((nc - 1) * e), h_last, e * 4)?;
        let keep = n.min(MAX_LOGIT_ROWS);
        be.copy(hh.add_f32((n - keep) * e), m.hrows, keep * e * 4)?;
        m.hrows_p0 = p0 + n - keep;
        m.hrows_n = keep;
        Ok(())
    }

    /// Up to `n` drafts after `token` at position `pos` (`pos <= n_past +
    /// MAX_LOGIT_ROWS`): the arg-max of the head, chained. Empty when the
    /// trunk's hidden state of `pos - 1` is not at hand (after a restore,
    /// until the next pass) or the drafts would not fit in the context.
    pub(crate) fn kq_draft(&mut self, token: u32, pos: usize, n: usize) -> Result<Vec<u32>, String> {
        if self.kq.is_none() || n == 0 || pos == 0 || pos + n + 1 > self.opts.n_ctx {
            return Ok(Vec::new());
        }
        if self.poisoned {
            return Err("a device error interrupted an earlier eval; reset() or restore() first".into());
        }
        self.check_token(token)?;
        let e = self.hp.n_embd;
        let h = {
            let m = self.kq.as_ref().unwrap();
            if (m.hrows_p0..m.hrows_p0 + m.hrows_n).contains(&(pos - 1)) {
                m.hrows.add_f32((pos - 1 - m.hrows_p0) * e)
            } else if pos == self.n_past {
                self.h_last_state()
            } else {
                return Ok(Vec::new());
            }
        };
        let mut out = Vec::with_capacity(n);
        let r = (|| -> DevResult<()> {
            let (mut t, mut hsrc) = (token, h);
            for i in 0..n {
                let (d, sure) = self.kq_step(t, pos + i, hsrc)?;
                out.push(d);
                // a guess the head is unsure of ends the chain (the next one
                // would build on it)
                if !sure {
                    break;
                }
                t = d;
                hsrc = self.kq.as_ref().unwrap().sc.hout;
            }
            Ok(())
        })();
        if let Err(e) = r {
            self.poisoned = true;
            return Err(e.to_string());
        }
        Ok(out)
    }

    /// One row through the head: `token` at position `p` with the hidden
    /// state `h` of the row before it. Writes the head's KV row at `p`,
    /// leaves `h_nextn` in `sc.hout`; returns the arg-max token and whether
    /// it leads the runner-up by at least [`draft_gap`] (no other logit within it).
    fn kq_step(&mut self, token: u32, p: usize, h: View) -> DevResult<(u32, bool)> {
        let GpuModel { be, hp, gguf, kq, rope, rope_off, output, prof, .. } = self;
        let m = kq.as_ref().expect("caller checked");
        let sc = m.sc;
        let e = hp.n_embd;
        let eps = hp.f_norm_rms_eps;
        let (attn_w, kv_w, hd, nh, nkv) = (hp.n_embd_attn(), hp.n_embd_kv(), hp.n_embd_head_k, hp.n_head, hp.n_head_kv);
        let cs = rope.at_f32((p as i64 + *rope_off) as usize * hp.n_rot);
        be.upload_f32(sc.e, &host_rows(gguf, &m.embed, &[token])?)?;
        be.norm(NormKind::Rms, sc.e, e, sc.e, 1, e, Some(m.enorm), eps)?;
        be.norm(NormKind::Rms, h, e, sc.hn, 1, e, Some(m.hnorm), eps)?;
        m.eh_e.apply(be, sc.e, sc.x, 1)?;
        m.eh_h.apply_add(be, sc.hn, sc.x, sc.x, sc.t, 1)?;
        be.norm(NormKind::Rms, sc.x, e, sc.a, 1, e, Some(m.attn_norm), eps)?;
        m.q.apply(be, sc.a, sc.qf, 1)?;
        m.k.apply(be, sc.a, sc.k, 1)?;
        m.v.apply(be, sc.a, sc.v, 1)?;
        be.norm(NormKind::Rms, sc.qf, 2 * hd, sc.qn, nh, hd, Some(m.q_norm), eps)?;
        be.norm(NormKind::Rms, sc.k, hd, sc.kn, nkv, hd, Some(m.k_norm), eps)?;
        be.rope(sc.qn, cs, 1, nh, hd, hp.n_rot)?;
        be.rope(sc.kn, cs, 1, nkv, hd, hp.n_rot)?;
        let row = p * kv_w * 2;
        be.store_f16(sc.kn, View { buf: m.k_cache.buf, off: m.k_cache.off + row }, kv_w)?;
        be.store_f16(sc.v, View { buf: m.v_cache.buf, off: m.v_cache.off + row }, kv_w)?;
        be.attention_pair(&AttnArgs { q: sc.qn, k_cache: m.k_cache, v_cache: m.v_cache, out: sc.ao, n_tok: 1, n_kv: p + 1, n_head: nh, n_head_kv: nkv, hd, scale: 1.0 / (hd as f32).sqrt() })?;
        be.sigmoid_mul(sc.qf.add_f32(hd), 2 * hd, sc.ao, sc.ao, nh, hd)?;
        debug_assert_eq!(attn_w, nh * hd);
        m.o.apply_add(be, sc.ao, sc.x, sc.x, sc.t, 1)?;
        be.norm(NormKind::Rms, sc.x, e, sc.h, 1, e, Some(m.post_norm), eps)?;
        ffn_act(be, &m.gate_up, sc.h, sc.act, sc.gate, 1, hp.n_ff)?;
        m.down.apply_add(be, sc.act, sc.x, sc.x, sc.t, 1)?;
        be.norm(NormKind::Rms, sc.x, e, sc.hout, 1, e, Some(m.head_norm), eps)?;
        output.apply(be, sc.hout, sc.logits, 1)?;
        let (d, close) = be.argmax_gap(sc.logits, hp.n_vocab, draft_gap())?;
        if let Some(p) = prof.as_mut() {
            p.add("mtp draft step");
        }
        Ok((d, !close))
    }
}
