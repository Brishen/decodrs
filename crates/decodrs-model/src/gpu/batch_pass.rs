//! One pass over rows of several sequences (see `batch.rs`).
//!
//! Rows are ordered decode entries first (one row each), then the prompt
//! entries (their tokens in order). Row-independent ops run once over all
//! rows. The sequence-dependent ops:
//!
//! | op | decode rows | a prompt entry |
//! |---|---|---|
//! | conv window, delta-net state | one launch for all (`conv_silu_rows`, `gdn_delta_rows`), a state per row | `conv_silu`, `gdn_delta` on its slot |
//! | key/value append | one launch each (`store_f16_rows`) | `store_f16`, split at page ends |
//! | attention | `attention_paged(decode)` per row | `attention_paged(prefill)` |

use decodrs_api::Logits;
use decodrs_gpu::{AttnArgs, Backend, GdnArgs, NormKind, PagedKv, SeqKv, View, ATTN_CHUNK_KEYS};

use super::batch::{Batch, BatchEntry};
use super::{ffn_parts, DevResult, GpuModel, Mixer, StackW};

/// The rows of one entry inside a pass.
struct Seg {
    r0: usize,
    n: usize,
    p0: usize,
    decode: bool,
    slot: u32,
    table: View,
    /// pool offsets of the pages holding positions `p0 .. p0 + n`
    pages: Vec<usize>,
}

/// Runs of decode entries (sorted by first page) that share prefix pages:
/// `(first row, rows, shared positions)`. The shared positions are whole
/// pages below every member's position, cut to whole attention chunks.
fn share_groups(dec: &[&BatchEntry<'_>], pr: usize) -> Vec<(usize, usize, usize)> {
    let mut out = Vec::new();
    let mut r0 = 0;
    while r0 < dec.len() {
        let mut len = 1;
        while r0 + len < dec.len() && dec[r0 + len].pages[0] == dec[r0].pages[0] {
            len += 1;
        }
        let g = &dec[r0..r0 + len];
        let full = g.iter().map(|e| e.pos / pr).min().unwrap();
        let common = (0..full).take_while(|p| g.iter().all(|e| e.pages[*p] == g[0].pages[*p])).count();
        let shared = if len > 1 { common * pr / ATTN_CHUNK_KEYS * ATTN_CHUNK_KEYS } else { 0 };
        out.push((r0, len, shared));
        r0 += len;
    }
    out
}

impl<B: Backend> GpuModel<B> {
    /// One pass: every entry appends its tokens to its sequence. Returns,
    /// per entry, the logits after its last token if it asked for them.
    pub fn batch_eval(&mut self, b: &mut Batch, entries: &[BatchEntry<'_>]) -> Result<Vec<Option<Logits>>, String> {
        let (pr, n_vocab) = (b.lay.page_rows, self.hp.n_vocab);
        let (mut n_rows, mut n_log) = (0usize, 0usize);
        for (i, e) in entries.iter().enumerate() {
            let pos = b.pos(e.seq).ok_or_else(|| format!("batch: unknown sequence {}", e.seq))?;
            if pos != e.pos || e.tokens.is_empty() || (e.decode && e.tokens.len() != 1) || entries[..i].iter().any(|o| o.seq == e.seq) {
                return Err(format!("batch: bad entry for sequence {} (position {} vs {}, {} tokens)", e.seq, e.pos, pos, e.tokens.len()));
            }
            if e.pos + e.tokens.len() > b.lay.n_ctx {
                return Err(format!("batch: sequence {} would exceed n_ctx {}", e.seq, b.lay.n_ctx));
            }
            if let Some(bad) = e.tokens.iter().find(|t| **t as usize >= n_vocab) {
                return Err(format!("token id {bad} out of range (n_vocab {n_vocab})"));
            }
            n_rows += e.tokens.len();
            n_log += e.logits.is_some() as usize;
        }
        if n_rows > b.lay.max_rows || n_log > b.logit_rows {
            return Err(format!("batch: {n_rows} rows / {n_log} logit rows exceed the pass ({} / {})", b.lay.max_rows, b.logit_rows));
        }
        if n_rows == 0 {
            return Ok(Vec::new());
        }
        // rows: decode entries first, sequences that share their first page side by side
        let mut dec: Vec<usize> = (0..entries.len()).filter(|i| entries[*i].decode).collect();
        if b.shared_attention {
            dec.sort_by_key(|i| entries[*i].pages[0]);
        }
        let groups = if b.shared_attention { share_groups(&dec.iter().map(|i| &entries[*i]).collect::<Vec<_>>(), pr) } else { Vec::new() };
        let order = dec.into_iter().chain((0..entries.len()).filter(|i| !entries[*i].decode));
        let (mut segs, mut tokens, mut pos) = (Vec::new(), Vec::with_capacity(n_rows), Vec::with_capacity(n_rows));
        let mut row_of = vec![0usize; entries.len()];
        for i in order {
            let e = &entries[i];
            let n = e.tokens.len();
            let table = self.batch_table(b, e.seq, e.pages, (e.pos + n).div_ceil(pr))?;
            let pages = (e.pos / pr..(e.pos + n).div_ceil(pr)).map(|p| b.page_off(e.pages[p])).collect::<Result<Vec<_>, _>>()?;
            row_of[i] = tokens.len();
            segs.push(Seg { r0: tokens.len(), n, p0: e.pos, decode: e.decode, slot: b.seqs[&e.seq].slot, table, pages });
            tokens.extend_from_slice(e.tokens);
            pos.extend((e.pos..e.pos + n).map(|p| p as u32));
        }
        let want: Vec<usize> = entries.iter().enumerate().filter(|(_, e)| e.logits.is_some()).map(|(i, e)| row_of[i] + e.tokens.len() - 1).collect();
        let mut prof = b.prof.take();
        let r = self.batch_forward(b, &segs, &groups, &tokens, &pos, &want, &mut prof);
        b.prof = prof;
        r.map_err(|e| e.to_string())?;
        // ---- read back
        let ks: Vec<usize> = entries.iter().filter_map(|e| e.logits).collect();
        let lv: View = b.logits.into();
        let mut rows: Vec<Logits> = if !ks.is_empty() && ks.iter().all(|k| *k > 0 && *k < n_vocab) {
            let k = *ks.iter().max().unwrap();
            self.be.top_candidates_rows(lv, n_vocab, k, ks.len()).map_err(|e| e.to_string())?.into_iter().map(Logits::Sparse).collect()
        } else {
            let mut v = Vec::new();
            for (j, k) in ks.iter().enumerate() {
                let at = lv.add_f32(j * n_vocab);
                v.push(if *k == 0 || *k >= n_vocab {
                    Logits::Dense(self.be.download_f32(at, n_vocab).map_err(|e| e.to_string())?)
                } else {
                    Logits::Sparse(self.be.top_candidates(at, n_vocab, *k).map_err(|e| e.to_string())?)
                });
            }
            v
        };
        self.be.sync().map_err(|e| e.to_string())?;
        for e in entries {
            b.seqs.get_mut(&e.seq).unwrap().pos += e.tokens.len();
        }
        rows.reverse();
        Ok(entries.iter().map(|e| e.logits.and_then(|_| rows.pop())).collect())
    }

    #[allow(clippy::too_many_arguments)]
    fn batch_forward(&mut self, b: &Batch, segs: &[Seg], groups: &[(usize, usize, usize)], tokens: &[u32], pos: &[u32], want: &[usize], prof: &mut Option<std::collections::BTreeMap<&'static str, f64>>) -> DevResult<()> {
        let GpuModel { be, hp, layers, embd, host_embd, gguf, embd_fold, rope, out_norm, output, .. } = self;
        let n = tokens.len();
        let (e, n_ff, eps) = (hp.n_embd, hp.n_ff, hp.f_norm_rms_eps);
        let (conv_dim, value_dim) = (hp.gdn_conv_dim(), hp.gdn_value_dim());
        let (d, nk, nv) = (hp.gdn_head_dim(), hp.gdn_k_heads(), hp.gdn_v_heads());
        let (attn_w, kv_w, hd, nh, nkv) = (hp.n_embd_attn(), hp.n_embd_kv(), hp.n_embd_head_k, hp.n_head, hp.n_head_kv);
        let (ks, pr) = (hp.ssm_d_conv, b.lay.page_rows);
        let rope_t: View = (*rope).into();
        // arena columns, each `[max_rows][width]`
        let widths = super::SlotWidths::new(hp);
        let mut off = 0usize;
        let mut take = |w: usize| {
            let v = b.arena.at_f32(off);
            off += b.lay.max_rows * w;
            v
        };
        let (x, h, xh, xl) = (take(e), take(e), take(e), take(e));
        let a: Vec<View> = (4..10).map(|i| take(widths.w[i])).collect();
        let (up, gate) = (take(n_ff), take(n_ff));
        let n_dec = segs.iter().take_while(|s| s.decode).count();

        if prof.is_some() {
            be.sync()?;
        }
        let mut last = std::time::Instant::now();
        macro_rules! tick {
            ($name:expr) => {
                if let Some(p) = prof.as_mut() {
                    be.sync()?;
                    let now = std::time::Instant::now();
                    *p.entry($name).or_insert(0.0) += (now - last).as_secs_f64();
                    #[allow(unused_assignments)]
                    {
                        last = now;
                    }
                }
            };
        }
        macro_rules! norm_fold {
            ($src:expr, $rows:expr, $w:expr, $fold:expr, $need_h:expr) => {{
                match $fold {
                    Some(f) => {
                        be.norm_hadamard($src, ($need_h).then_some(h), xh, $rows, e, Some($w), eps, f.block, f.signs)?;
                        tick!("norm + fold");
                        xh
                    }
                    None => {
                        be.norm(NormKind::Rms, $src, e, h, $rows, e, Some($w), eps)?;
                        tick!("norm + fold");
                        h
                    }
                }
            }};
        }

        Self::embed_tokens(be, *embd, host_embd.as_ref(), gguf, e, tokens, x)?;
        if let Some(f) = embd_fold {
            be.hadamard(x, x, n, e, f.block, f.signs, true)?;
        }
tick!("embed");
        let (mut ig, mut ia) = (0usize, 0usize);
        for layer in layers.iter() {
            match &layer.mixer {
                Mixer::Gdn(g) => {
                    let (qkv, z, cv, go, rg, al) = (a[0], a[1], a[2], a[3], a[4], a[5]);
                    let xin = norm_fold!(x, n, layer.attn_norm, g.qkvz.fold, true);
                    g.qkvz.split(be, xin, &[(conv_dim, qkv), (value_dim, z)], n)?;
                    tick!("ternary linears");
                    // gates: alpha rows, then beta rows
                    let be_ = al.add_f32(n * nv);
                    match &g.gates_q {
                        Some(gq) => gq.split(be, h, &[(nv, al), (nv, be_)], n)?,
                        None => {
                            be.linear_dense(g.alpha.w, g.alpha.dtype, nv, e, h, al, n)?;
                            be.linear_dense(g.beta.w, g.beta.dtype, nv, e, h, be_, n)?;
                        }
                    }
                    tick!("gate projections");
                    let args = |r0: usize, n_tok: usize, state: View| GdnArgs { qkv: cv.add_f32(r0 * conv_dim), alpha: al.add_f32(r0 * nv), beta: be_.add_f32(r0 * nv), dt_bias: g.dt_bias, a: g.a, state, out: go.add_f32(r0 * value_dim), n_tok, hk: nk, hv: nv, s: d, eps };
                    if n_dec > 0 {
                        let st: Vec<(View, View)> = segs[..n_dec].iter().map(|s| b.state_views(s.slot, ig)).collect();
                        let (cs, ss): (Vec<View>, Vec<View>) = st.into_iter().unzip();
                        be.conv_silu_rows(qkv, &cs, g.conv, cv, conv_dim, ks)?;
                        be.gdn_delta_rows(&args(0, 1, ss[0]), nv, &ss)?;
                    }
                    for s in &segs[n_dec..] {
                        let (cs, ss) = b.state_views(s.slot, ig);
                        be.conv_silu(qkv.add_f32(s.r0 * conv_dim), cs, g.conv, cv.add_f32(s.r0 * conv_dim), s.n, conv_dim, ks)?;
                        be.gdn_delta(&args(s.r0, s.n, ss))?;
                    }
tick!("recurrent state");
                    ig += 1;
                    let regroup = g.grouped.then_some((d, nk, nv / nk));
                    let xin = match g.out.fold {
                        Some(f) => {
                            be.gated_fold(go, Some(z), rg, n, value_dim, f.block, f.signs, Some((g.norm, d, eps)), regroup)?;
                            rg
                        }
                        None => {
                            be.norm(NormKind::Rms, go, d, go, n * nv, d, Some(g.norm), eps)?;
                            be.silu_mul(z, go, go, n * value_dim)?;
                            match regroup {
                                Some((hd, k, rep)) => {
                                    be.regroup_heads(go, rg, n, hd, k, rep)?;
                                    rg
                                }
                                None => go,
                            }
                        }
                    };
tick!("norm + fold");
                    g.out.apply_add(be, xin, x, x, xh, n)?;
                    tick!("ternary linears");
                }
                Mixer::Attn(at) => {
                    let (qf, k, qn, ao, kn, v) = (a[0], a[1], a[2], a[3], a[4], a[5]);
                    let xin = norm_fold!(x, n, layer.attn_norm, at.qkv.fold, false);
                    at.qkv.split(be, xin, &[(2 * attn_w, qf), (kv_w, k), (kv_w, v)], n)?;
                    tick!("ternary linears");
                    be.norm(NormKind::Rms, qf, 2 * hd, qn, n * nh, hd, Some(at.q_norm), eps)?;
                    be.norm(NormKind::Rms, k, hd, kn, n * nkv, hd, Some(at.k_norm), eps)?;
                    be.rope_rows(qn, rope_t, pos, nh, hd, hp.n_rot)?;
                    be.rope_rows(kn, rope_t, pos, nkv, hd, hp.n_rot)?;
                    tick!("head norms + rope");
                    let (k_off, v_off) = b.kv_at[ia];
                    let row = kv_w * 2;
                    if n_dec > 0 {
                        let at_row = |s: &Seg, o: usize| b.pool.at(s.pages[0] + o + (s.p0 % pr) * row);
                        let kd: Vec<View> = segs[..n_dec].iter().map(|s| at_row(s, k_off)).collect();
                        let vd: Vec<View> = segs[..n_dec].iter().map(|s| at_row(s, v_off)).collect();
                        be.store_f16_rows(kn, &kd, kv_w)?;
                        be.store_f16_rows(v, &vd, kv_w)?;
                    }
                    for s in &segs[n_dec..] {
                        let (mut p, mut r) = (s.p0, s.r0);
                        while p < s.p0 + s.n {
                            let cnt = (pr - p % pr).min(s.p0 + s.n - p);
                            let page = s.pages[p / pr - s.p0 / pr] + (p % pr) * row;
                            be.store_f16(kn.add_f32(r * kv_w), b.pool.at(page + k_off), cnt * kv_w)?;
                            be.store_f16(v.add_f32(r * kv_w), b.pool.at(page + v_off), cnt * kv_w)?;
                            p += cnt;
                            r += cnt;
                        }
                    }
tick!("key/value append");
                    // decode rows that share prefix pages read them once
                    for (r0, len, shared) in groups {
                        let seqs: Vec<SeqKv> = segs[*r0..r0 + len].iter().map(|s| SeqKv { table: s.table, n_kv: s.p0 + 1 }).collect();
                        let pg = PagedKv { table: seqs[0].table, pool: b.pool.into(), k_off, v_off, page_rows: pr };
                        let args = AttnArgs { q: qn.add_f32(r0 * attn_w), k_cache: b.pool.into(), v_cache: b.pool.into(), out: ao.add_f32(r0 * attn_w), n_tok: *len, n_kv: 0, n_head: nh, n_head_kv: nkv, hd, scale: 1.0 / (hd as f32).sqrt() };
                        be.attention_shared(&args, &pg, &seqs, *shared)?;
                    }
                    for s in &segs[if groups.is_empty() { 0 } else { n_dec }..] {
                        let pg = PagedKv { table: s.table, pool: b.pool.into(), k_off, v_off, page_rows: pr };
                        let args = AttnArgs { q: qn.add_f32(s.r0 * attn_w), k_cache: b.pool.into(), v_cache: b.pool.into(), out: ao.add_f32(s.r0 * attn_w), n_tok: s.n, n_kv: s.p0 + s.n, n_head: nh, n_head_kv: nkv, hd, scale: 1.0 / (hd as f32).sqrt() };
                        be.attention_paged(&args, &pg, s.decode)?;
                    }
tick!("attention");
                    ia += 1;
                    be.sigmoid_mul(qf.add_f32(hd), 2 * hd, ao, ao, n * nh, hd)?;
                    if let Some(f) = at.out.fold {
                        be.hadamard(ao, ao, n, attn_w, f.block, f.signs, false)?;
                    }
tick!("norm + fold");
                    at.out.apply_add(be, ao, x, x, xh, n)?;
                    tick!("ternary linears");
                }
            }
            // ---- feed-forward
            let xin = norm_fold!(x, n, layer.post_norm, layer.gate_up.fold, false);
            // block-quantised: xh and xl are free here (no folds; xl is the head's)
            match (&layer.half, &layer.gate_up.mat, &layer.down.mat) {
                (Some(hf), StackW::Glu(wa), StackW::Q(da)) => {
                    ffn_parts(be, hf, wa, &da[0], xin, x, [up, gate], [xh, xl], n, e)?;
                    tick!("ternary linears");
                    continue;
                }
                (_, StackW::Glu(w), _) => {
                    be.linear_q_glu(w, xin, up, n)?;
                    layer.down.apply_add(be, up, x, x, xh, n)?;
                    tick!("ternary linears");
                    continue;
                }
                _ => {}
            }
            layer.gate_up.split(be, xin, &[(n_ff, gate), (n_ff, up)], n)?;
            tick!("ternary linears");
            match layer.down.fold {
                Some(f) => be.gated_fold(up, Some(gate), up, n, n_ff, f.block, f.signs, None, None)?,
                None => be.silu_mul(gate, up, up, n * n_ff)?,
            }
tick!("norm + fold");
            layer.down.apply_add(be, up, x, x, xh, n)?;
            tick!("ternary linears");
        }
        // ---- head: the rows somebody reads, gathered
        if !want.is_empty() {
            let src = if want.iter().enumerate().all(|(j, r)| *r == j) {
                x
            } else {
                for (j, r) in want.iter().enumerate() {
                    be.copy(x.add_f32(r * e), xl.add_f32(j * e), e * 4)?;
                }
                xl
            };
            let xin = norm_fold!(src, want.len(), *out_norm, output.fold, false);
            output.apply(be, xin, b.logits.into(), want.len())?;
            tick!("head");
        }
        Ok(())
    }
}
