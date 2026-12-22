//! Single-stream built-in MTP (`blk.{n_layer}.*`) speculative decoding session
//! over [`Qwen4Batch`].

use std::time::Instant;

use decodrs_api::Logits;
use decodrs_gpu::q4::Qwen4Ops;

use super::MtpDevice;
use crate::qwen4::batch::memory::dev;
use crate::qwen4::batch::spec::{PassCapture, PassRollback};
use crate::qwen4::batch::{Q4Entry, Qwen4Batch};
use crate::qwen4::dflash::session::SpecStats;

const SEQ_ID: u32 = 0;
const LIVE_SLOT: u32 = 0;
const BACKUP_SLOT: u32 = 1;
const CACHE_SLOT: u32 = 2;

fn argmax_logits(l: &Logits) -> u32 {
    match l {
        Logits::Dense(v) => v
            .iter()
            .enumerate()
            .fold((0u32, f32::NEG_INFINITY), |(bi, bv), (i, &x)| if x > bv { (i as u32, x) } else { (bi, bv) })
            .0,
        Logits::Sparse(v) => v
            .iter()
            .copied()
            .fold((0u32, f32::NEG_INFINITY), |(bi, bv), (i, x)| if x > bv || (x == bv && i < bi) { (i, x) } else { (bi, bv) })
            .0,
    }
}

struct CachedMtpPrefix {
    tokens: Vec<u32>,
    pages: Vec<u32>,
    mtp_pages: Vec<u32>,
    pending_h: Vec<f32>,
}

/// Complete single-stream built-in MTP speculative decoding engine on [`Qwen4Batch`].
/// Supports exact greedy and stochastic rejection sampling, configurable `n_max`
/// (`1..=8`, default `2`), and O(1) multi-turn prompt prefix caching.
pub struct MtpSession<B: Qwen4Ops> {
    pub target: Qwen4Batch<B>,
    pub mtp: MtpDevice,
    pub n_max: usize,
    cap: PassCapture,
    rb: PassRollback,
    pages: Vec<u32>,
    next_page_id: u32,
    open: bool,
    cache: Option<CachedMtpPrefix>,
}

impl<B: Qwen4Ops> MtpSession<B> {
    pub fn new(mut target: Qwen4Batch<B>, n_max: usize, expert_cache_slots: Option<usize>) -> Result<Self, String> {
        let n_max = n_max.clamp(1, 8);
        let hp = target.hparams().clone();
        let lay = target.layout().clone();
        let max_rows = lay.max_rows;
        let hd = hp.hc_dim();
        let last_part = lay.parts - 1;
        let mtp = MtpDevice::upload(&mut target, expert_cache_slots)?;
        let (cap_buf, rb) = {
            let be = target.backend();
            be.place_hint(last_part, 2).map_err(dev)?;
            let cap_buf = be.q4_alloc_placed(max_rows * hd * 4).map_err(dev)?;
            let rb = PassRollback::new(be, &hp, n_max + 1)?;
            (cap_buf, rb)
        };
        let cap = PassCapture { layers: Vec::new(), capture_h_nextn: true, buf: cap_buf };
        Ok(Self { target, mtp, n_max, cap, rb, pages: Vec::new(), next_page_id: 0, open: false, cache: None })
    }

    pub fn close(&mut self) {
        if self.open {
            self.target.seq_close(SEQ_ID);
            let unshared: Vec<u32> = match &self.cache {
                Some(c) => self.pages.iter().copied().filter(|p| !c.pages.contains(p)).collect(),
                None => self.pages.clone(),
            };
            self.target.release(&unshared, &[LIVE_SLOT, BACKUP_SLOT]);
            self.pages.clear();
            let keep = self.cache.as_ref().map(|c| c.mtp_pages.as_slice());
            self.mtp.reset_pages(keep);
            self.open = false;
        }
    }

    pub fn clear_cache(&mut self) {
        if let Some(c) = self.cache.take() {
            let unshared: Vec<u32> = c.pages.into_iter().filter(|p| !self.pages.contains(p)).collect();
            self.target.release(&unshared, &[CACHE_SLOT]);
            self.mtp.release_cached_pages(&c.mtp_pages);
        }
    }

    fn alloc_page_id(&mut self) -> u32 {
        let id = self.next_page_id;
        self.next_page_id = self.next_page_id.wrapping_add(1);
        id
    }

    fn reset_seq(&mut self) -> Result<(), String> {
        self.close();
        self.target.seq_open(SEQ_ID, LIVE_SLOT, None, 0)?;
        self.open = true;
        Ok(())
    }

    fn ensure_pages(&mut self, end_pos: usize) {
        let need = end_pos.div_ceil(self.target.layout().page_rows);
        while self.pages.len() < need {
            let pid = self.alloc_page_id();
            self.pages.push(pid);
        }
    }

    /// Greedy speculative generation from `prompt` up to `max_tokens`.
    pub fn generate_greedy(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        mut stop: impl FnMut(u32) -> bool,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, SpecStats), String> {
        self.generate_with_sampler(prompt, max_tokens, 1, false, |l| argmax_logits(l), |l, d| (argmax_logits(l) == d, argmax_logits(l)), &mut stop, &mut on_token)
    }

    /// Speculative generation with custom sampler & draft verifier (supports both
    /// greedy and lossless stochastic rejection sampling) and O(1) prefix caching.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_sampler(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        top_k: usize,
        cache_prompt: bool,
        mut sample: impl FnMut(&Logits) -> u32,
        mut verify: impl FnMut(&Logits, u32) -> (bool, u32),
        mut stop: impl FnMut(u32) -> bool,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, SpecStats), String> {
        let mut st = SpecStats { prompt_tokens: prompt.len(), ..Default::default() };
        if prompt.is_empty() || max_tokens == 0 {
            return Ok((Vec::new(), st));
        }
        let n_ctx = self.target.layout().n_ctx;
        if prompt.len() >= n_ctx {
            return Err(format!("qwen4 mtp: prompt length {} >= n_ctx {n_ctx}", prompt.len()));
        }
        let hd = self.target.hparams().hc_dim();
        let max_rows = self.target.layout().max_rows;

        // 1. Prefill (with optional O(1) prefix cache reuse)
        let t_prefill = Instant::now();
        let mut pos = 0usize;
        if cache_prompt {
            let hit = self.cache.as_ref().is_some_and(|c| c.tokens.len() < prompt.len() && prompt.starts_with(&c.tokens));
            if hit {
                self.close();
                let (c_len, c_pages, c_mtp_pages, c_pending) = {
                    let c = self.cache.as_ref().unwrap();
                    (c.tokens.len(), c.pages.clone(), c.mtp_pages.clone(), c.pending_h.clone())
                };
                self.target.seq_open(SEQ_ID, LIVE_SLOT, Some(CACHE_SLOT), c_len)?;
                self.pages = c_pages;
                self.mtp.reset_pages(Some(&c_mtp_pages));
                self.target.backend().upload_f32(self.mtp.pending_h.into(), &c_pending).map_err(dev)?;
                self.open = true;
                pos = c_len;
            } else {
                self.clear_cache();
                self.reset_seq()?;
                self.target.backend().copy(self.mtp.zeros_h.into(), self.mtp.pending_h.into(), hd * 4).map_err(dev)?;
            }
        } else {
            self.clear_cache();
            self.reset_seq()?;
            self.target.backend().copy(self.mtp.zeros_h.into(), self.mtp.pending_h.into(), hd * 4).map_err(dev)?;
        }

        let eval_start = pos;
        let mut last_logits: Option<Logits> = None;
        while pos < prompt.len() {
            let chunk_len = (prompt.len() - pos).min(max_rows);
            let is_last = pos + chunk_len == prompt.len();
            self.ensure_pages(pos + chunk_len);
            let entry = Q4Entry {
                seq: SEQ_ID,
                pos,
                tokens: &prompt[pos..pos + chunk_len],
                pages: &self.pages,
                logits: is_last.then_some(top_k),
            };
            let logits = self.target.eval_capture(entry, &mut self.cap)?;
            if is_last {
                last_logits = logits;
            }
            // Assemble shifted h_in: row 0 = pending_h, rows 1..chunk_len = cap.buf[0..chunk_len-1]
            {
                let be = self.target.backend();
                be.copy(self.mtp.pending_h.into(), self.mtp.h_in.into(), hd * 4).map_err(dev)?;
                if chunk_len > 1 {
                    be.copy(self.cap.buf.into(), self.mtp.h_in.at(hd * 4), (chunk_len - 1) * hd * 4).map_err(dev)?;
                }
            }
            // Catch up MTP 1-layer KV cache on this chunk (no lm_head needed).
            let h_in_view = self.mtp.h_in.into();
            self.mtp.run_rows(&mut self.target, pos, &prompt[pos..pos + chunk_len], h_in_view, false, 0)?;
            // pending_h = last row of cap.buf
            self.target.backend().copy(self.cap.buf.at((chunk_len - 1) * hd * 4), self.mtp.pending_h.into(), hd * 4).map_err(dev)?;
            pos += chunk_len;
        }
        st.prompt_eval_tokens = pos - eval_start;
        st.prompt_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        // Save prefix cache at the end of prompt (at page boundary so future turns share pages cleanly)
        if cache_prompt {
            let page_rows = self.target.layout().page_rows;
            if prompt.len() >= page_rows && prompt.len() % page_rows == 0 {
                self.clear_cache();
                self.target.save_state(SEQ_ID, CACHE_SLOT)?;
                let pending_host = self.target.backend().download_f32(self.mtp.pending_h.into(), hd).map_err(dev)?;
                let n_pages = prompt.len().div_ceil(page_rows);
                self.cache = Some(CachedMtpPrefix {
                    tokens: prompt.to_vec(),
                    pages: self.pages[..n_pages].to_vec(),
                    mtp_pages: self.mtp.pages_snapshot(),
                    pending_h: pending_host,
                });
            }
        }

        // Sample first token from prefill logits
        let first_tok = sample(last_logits.as_ref().ok_or("qwen4 mtp: missing prefill logits")?);
        let mut generated: Vec<u32> = Vec::with_capacity(max_tokens);
        if stop(first_tok) {
            return Ok((generated, st));
        }
        generated.push(first_tok);
        if !on_token(first_tok) || generated.len() >= max_tokens || pos + 1 >= n_ctx {
            st.generated_tokens = generated.len();
            return Ok((generated, st));
        }

        // 2. Speculative decode loop
        let t_decode = Instant::now();
        let mut cur_tok = first_tok;
        let mut drafts: Vec<u32> = Vec::with_capacity(self.n_max);
        let mut verify_toks: Vec<u32> = Vec::with_capacity(self.n_max + 1);

        while generated.len() < max_tokens && pos + 1 < n_ctx {
            let rem_gen = max_tokens - generated.len();
            let rem_ctx = n_ctx - 1 - pos;
            let n_draft = self.n_max.min(rem_gen).min(rem_ctx);
            if n_draft == 0 {
                break;
            }

            // 2a. Draft n_draft tokens autoregressively via blk.40
            let t_d = Instant::now();
            drafts.clear();
            for step in 0..n_draft {
                let (tok_in, h_view) = if step == 0 {
                    (cur_tok, self.mtp.pending_h.into())
                } else {
                    (drafts[step - 1], self.mtp.h_step.into())
                };
                let d_logits = self
                    .mtp
                    .run_rows(&mut self.target, pos + step, &[tok_in], h_view, true, 1)?
                    .ok_or("qwen4 mtp: missing draft logits")?;
                drafts.push(argmax_logits(&d_logits));
            }
            st.draft_ms += t_d.elapsed().as_secs_f64() * 1000.0;
            st.draft_proposed += n_draft;

            // 2b. Verify [cur_tok, drafts[0..n_draft]] in one target pass
            let k_rows = n_draft + 1;
            verify_toks.clear();
            verify_toks.push(cur_tok);
            verify_toks.extend_from_slice(&drafts);
            self.ensure_pages(pos + k_rows);

            let t_v = Instant::now();
            let (v_logits, handle) = self.target.eval_verify(SEQ_ID, BACKUP_SLOT, pos, &verify_toks, &self.pages, top_k, &mut self.cap, &mut self.rb)?;
            st.verify_ms += t_v.elapsed().as_secs_f64() * 1000.0;
            st.verify_steps += 1;

            // 2c. Accept prefix + sample bonus/correction token
            let mut accepted = 0usize;
            let mut next_tok = 0u32;
            for i in 0..n_draft {
                let (ok, tok) = verify(&v_logits[i], drafts[i]);
                if ok {
                    accepted += 1;
                } else {
                    next_tok = tok;
                    break;
                }
            }
            if accepted == n_draft {
                next_tok = sample(&v_logits[n_draft]);
            }
            let m = accepted + 1; // target rows committed: cur_tok + drafts[0..accepted]
            st.draft_accepted += accepted;

            // 2d. Rollback target recurrent state if m < k_rows
            let t_r = Instant::now();
            self.target.commit_verify(handle, m, &self.rb)?;
            st.rollback_ms += t_r.elapsed().as_secs_f64() * 1000.0;

            // 2e. Emit accepted draft tokens and next_tok
            let mut finished = false;
            for &dt in &drafts[..accepted] {
                if stop(dt) {
                    finished = true;
                    break;
                }
                generated.push(dt);
                if !on_token(dt) || generated.len() >= max_tokens {
                    finished = true;
                    break;
                }
            }
            if !finished {
                if stop(next_tok) {
                    finished = true;
                } else {
                    generated.push(next_tok);
                    if !on_token(next_tok) || generated.len() >= max_tokens {
                        finished = true;
                    }
                }
            }
            if finished {
                pos += m;
                let _ = pos;
                break;
            }

            // 2f. MTP KV catch-up: cell `pos` is already exact from draft step 0;
            // only cells `pos + 1 .. pos + accepted` need true target h rows `cap.buf[0..accepted]`.
            if accepted >= 1 {
                let t_c = Instant::now();
                let cap_view = self.cap.buf.into();
                self.mtp.run_rows(&mut self.target, pos + 1, &drafts[..accepted], cap_view, false, 0)?;
                st.draft_ms += t_c.elapsed().as_secs_f64() * 1000.0;
            }
            // pending_h = cap.buf[accepted] (target hidden state of the last committed row)
            self.target.backend().copy(self.cap.buf.at(accepted * hd * 4), self.mtp.pending_h.into(), hd * 4).map_err(dev)?;

            pos += m;
            cur_tok = next_tok;
        }

        st.generated_tokens = generated.len();
        st.decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        Ok((generated, st))
    }
}
