//! High-speed multi-threaded AVX2+FMA+F16C CPU Q4_0 MoE expert executor.
//!
//! Operates directly on raw GGUF `Q4_0` blocks (18 bytes / 32 weights) with
//! Q8_0 activation quantization (`_mm256_maddubs_epi16` + `_mm256_madd_epi16`),
//! hardware F16C `_mm_cvtph_ps`, and 4-row simultaneous weight streaming so
//! activation `Q8Block`s stay in registers while saturating DDR4 bandwidth on
//! AMD Ryzen 9 5950X (16 cores).

use decodrs_gguf::quant::f16_to_f32;
use decodrs_gpu::gemma4::geglu;
use rayon::prelude::*;

/// Quantized Q8_0 activation block (32 weights): matches `quantize_q8_32` and `q40_act_q8`.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
pub struct Q8Block {
    pub q: [i8; 32],
    pub d: f32,
    pub sum8: i32,
}

pub fn quantize_q8_blocks(x: &[f32]) -> Vec<Q8Block> {
    assert_eq!(x.len() % 32, 0);
    let nb = x.len() / 32;
    let mut out = Vec::with_capacity(nb);
    for b in 0..nb {
        let sl = &x[b * 32..(b + 1) * 32];
        let amax = sl.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = amax / 127.0;
        let mut q = [0i8; 32];
        let mut s = 0i32;
        if amax > 0.0 {
            let inv = 1.0 / d;
            for i in 0..32 {
                let qi = (sl[i] * inv).round_ties_even() as i8;
                q[i] = qi;
                s += qi as i32;
            }
        }
        out.push(Q8Block { q, d, sum8: s * 8 });
    }
    out
}

#[inline]
fn dot_q40_q8_scalar(row: &[u8], xq: &[Q8Block]) -> f32 {
    let mut acc = 0.0f32;
    for (blk, xb) in row.chunks_exact(18).zip(xq.iter()) {
        let d_w = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        let mut sum_i = 0i32;
        for j in 0..16 {
            let b = qs[j];
            let lo = (b & 0x0F) as i32;
            let hi = (b >> 4) as i32;
            sum_i += lo * xb.q[j] as i32 + hi * xb.q[j + 16] as i32;
        }
        sum_i -= xb.sum8;
        acc = (sum_i as f32).mul_add(d_w * xb.d, acc);
    }
    acc
}

/// Fast single-row AVX2+FMA+F16C dot product.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q40_q8_avx2_f16c(row: &[u8], xq: &[Q8Block]) -> f32 {
    use std::arch::x86_64::*;

    let mask_lo = _mm256_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);
    let mut acc_v = _mm256_setzero_ps();
    let mut ptr = row.as_ptr();

    for xb in xq {
        let d_bits = (ptr as *const u16).read_unaligned() as i32;
        let d_w = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d_bits)));
        let packed = _mm_loadu_si128(ptr.add(2) as *const __m128i);
        let hi_128 = _mm_srli_epi16(packed, 4);
        let u_nib = _mm256_and_si256(_mm256_set_m128i(hi_128, packed), mask_lo);
        let x_vec = _mm256_load_si256(xb.q.as_ptr() as *const __m256i);

        let prod16 = _mm256_maddubs_epi16(u_nib, x_vec);
        let prod32 = _mm256_madd_epi16(prod16, ones_16);
        let scale_v = _mm256_set1_ps(d_w * xb.d);
        acc_v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod32), scale_v, acc_v);
        // Subtract bias term in lane 0 via scalar? Better: accumulate bias separately or adjust!
        // Wait: (sum_lanes(prod32) - sum8) * (d_w * xb.d) = sum_lanes(prod32 * d_w * xb.d) - sum8 * d_w * xb.d!
        // Fold -sum8 into lane 0 of acc_v after loop? No, d_w varies per block, so subtract bias directly:
        let bias = (-(xb.sum8 as f32)) * (d_w * xb.d);
        acc_v = _mm256_add_ps(acc_v, _mm256_castsi256_ps(_mm256_set_epi32(0, 0, 0, 0, 0, 0, 0, bias.to_bits() as i32)));
        ptr = ptr.add(18);
    }
    // Horizontal sum of acc_v ONCE at end of row!
    let hi = _mm256_extractf128_ps(acc_v, 1);
    let lo = _mm256_castps256_ps128(acc_v);
    let s128 = _mm_add_ps(lo, hi);
    let s64 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
    let s32 = _mm_add_ss(s64, _mm_shuffle_ps(s64, s64, 1));
    _mm_cvtss_f32(s32)
}

/// 4-row simultaneous AVX2+FMA+F16C Q4_0 dot product: loads each activation
/// `Q8Block` ONCE into registers and dots against 4 consecutive weight rows
/// in parallel, converting all 4 FP16 scales in ONE `_mm_cvtph_ps` instruction
/// and avoiding horizontal reductions inside the inner loop!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot4_q40_q8_avx2_f16c(r0: *const u8, r1: *const u8, r2: *const u8, r3: *const u8, xq: &[Q8Block]) -> [f32; 4] {
    use std::arch::x86_64::*;

    let mask_lo = _mm256_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut b_acc = _mm_setzero_ps();

    let (mut p0, mut p1, mut p2, mut p3) = (r0, r1, r2, r3);
    for xb in xq {
        let x_vec = _mm256_load_si256(xb.q.as_ptr() as *const __m256i);

        // Convert all 4 rows' f16 scales in ONE single F16C instruction!
        let d0 = (p0 as *const u16).read_unaligned() as u64;
        let d1 = (p1 as *const u16).read_unaligned() as u64;
        let d2 = (p2 as *const u16).read_unaligned() as u64;
        let d3 = (p3 as *const u16).read_unaligned() as u64;
        let packed_h = _mm_cvtsi64_si128((d0 | (d1 << 16) | (d2 << 32) | (d3 << 48)) as i64);
        let d_f32 = _mm_mul_ps(_mm_cvtph_ps(packed_h), _mm_set1_ps(xb.d));

        // Accumulate bias = sum(xb.sum8 * d_f32) across all 4 rows in ONE FMA!
        b_acc = _mm_fmadd_ps(_mm_set1_ps(xb.sum8 as f32), d_f32, b_acc);

        let s0 = _mm256_broadcastss_ps(d_f32);
        let s1 = _mm256_broadcastss_ps(_mm_shuffle_ps(d_f32, d_f32, 0x55));
        let s2 = _mm256_broadcastss_ps(_mm_shuffle_ps(d_f32, d_f32, 0xAA));
        let s3 = _mm256_broadcastss_ps(_mm_shuffle_ps(d_f32, d_f32, 0xFF));

        let q0 = _mm_loadu_si128(p0.add(2) as *const __m128i);
        let u0 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q0, 4), q0), mask_lo);
        a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u0, x_vec), ones_16)), s0, a0);

        let q1 = _mm_loadu_si128(p1.add(2) as *const __m128i);
        let u1 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q1, 4), q1), mask_lo);
        a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u1, x_vec), ones_16)), s1, a1);

        let q2 = _mm_loadu_si128(p2.add(2) as *const __m128i);
        let u2 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q2, 4), q2), mask_lo);
        a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u2, x_vec), ones_16)), s2, a2);

        let q3 = _mm_loadu_si128(p3.add(2) as *const __m128i);
        let u3 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q3, 4), q3), mask_lo);
        a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(u3, x_vec), ones_16)), s3, a3);

        p0 = p0.add(18);
        p1 = p1.add(18);
        p2 = p2.add(18);
        p3 = p3.add(18);
    }

    // Horizontal sum of 4 x __m256 -> 1 x __m128, then subtract b_acc!
    let h01 = _mm256_hadd_ps(a0, a1);
    let h23 = _mm256_hadd_ps(a2, a3);
    let h0123 = _mm256_hadd_ps(h01, h23);
    let sum4 = _mm_add_ps(_mm256_castps256_ps128(h0123), _mm256_extractf128_ps(h0123, 1));
    let res = _mm_sub_ps(sum4, b_acc);
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), res);
    out
}

#[inline]
pub fn dot_q40_q8(row: &[u8], xq: &[Q8Block]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") {
            return unsafe { dot_q40_q8_avx2_f16c(row, xq) };
        }
    }
    dot_q40_q8_scalar(row, xq)
}

#[inline]
fn dot4_rows(base: &[u8], row_bytes: usize, r0: usize, xq: &[Q8Block]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") {
            unsafe {
                let ptr = base.as_ptr().add(r0 * row_bytes);
                return dot4_q40_q8_avx2_f16c(ptr, ptr.add(row_bytes), ptr.add(2 * row_bytes), ptr.add(3 * row_bytes), xq);
            }
        }
    }
    [
        dot_q40_q8_scalar(&base[r0 * row_bytes..(r0 + 1) * row_bytes], xq),
        dot_q40_q8_scalar(&base[(r0 + 1) * row_bytes..(r0 + 2) * row_bytes], xq),
        dot_q40_q8_scalar(&base[(r0 + 2) * row_bytes..(r0 + 3) * row_bytes], xq),
        dot_q40_q8_scalar(&base[(r0 + 3) * row_bytes..(r0 + 4) * row_bytes], xq),
    ]
}

/// Host-resident raw Q4_0 weights for one MoE layer's 128 experts.
pub struct CpuMoeLayer {
    pub gate_up: Vec<u8>,
    pub down: Vec<u8>,
    pub down_scale: Vec<f32>,
    pub n_embd: usize,
    pub nff_exp: usize,
    pub gu_row_bytes: usize,
    pub gu_mat_bytes: usize,
    pub dn_row_bytes: usize,
    pub dn_mat_bytes: usize,
}

impl CpuMoeLayer {
    pub fn new(gate_up: Vec<u8>, down: Vec<u8>, down_scale: Vec<f32>, n_embd: usize, nff_exp: usize) -> Self {
        let gu_row_bytes = (n_embd / 32) * 18;
        let gu_mat_bytes = (2 * nff_exp) * gu_row_bytes;
        let dn_row_bytes = (nff_exp / 32) * 18;
        let dn_mat_bytes = n_embd * dn_row_bytes;
        Self { gate_up, down, down_scale, n_embd, nff_exp, gu_row_bytes, gu_mat_bytes, dn_row_bytes, dn_mat_bytes }
    }

    /// Evaluate a subset of routed experts `pairs: &[(expert_id, weight)]` for one
    /// token `x_moe: &[f32]` (`[n_embd]`), writing their weighted sum into `out`.
    pub fn eval_token_subset(&self, x_moe: &[f32], pairs: &[(usize, f32)], out: &mut [f32]) {
        out.fill(0.0);
        if pairs.is_empty() {
            return;
        }
        let xq = quantize_q8_blocks(x_moe);
        let nff = self.nff_exp;
        let np = pairs.len();

        // 1. Gate/Up + GeGLU in 4-row SIMD tiles across all active pairs
        let mut acts = vec![0.0f32; np * nff];
        let tile = 32usize; // 32 rows/task = 22 * np tasks -> crisp load balance on 16 cores
        acts.par_chunks_mut(tile).enumerate().for_each(|(ci, chunk)| {
            let start = ci * tile;
            let p = start / nff;
            let r_base = start % nff;
            let e = pairs[p].0;
            let mat = &self.gate_up[e * self.gu_mat_bytes..(e + 1) * self.gu_mat_bytes];
            let mut j = 0usize;
            while j + 4 <= chunk.len() {
                let r = r_base + j;
                let gs = dot4_rows(mat, self.gu_row_bytes, r, &xq);
                let us = dot4_rows(mat, self.gu_row_bytes, nff + r, &xq);
                chunk[j] = geglu(gs[0], us[0]);
                chunk[j + 1] = geglu(gs[1], us[1]);
                chunk[j + 2] = geglu(gs[2], us[2]);
                chunk[j + 3] = geglu(gs[3], us[3]);
                j += 4;
            }
            while j < chunk.len() {
                let r = r_base + j;
                let g = dot_q40_q8(&mat[r * self.gu_row_bytes..(r + 1) * self.gu_row_bytes], &xq);
                let u = dot_q40_q8(&mat[(nff + r) * self.gu_row_bytes..(nff + r + 1) * self.gu_row_bytes], &xq);
                chunk[j] = geglu(g, u);
                j += 1;
            }
        });

        let act_q: Vec<Vec<Q8Block>> = acts.chunks_exact(nff).map(quantize_q8_blocks).collect();

        // 2. Down projection in 4-row SIMD tiles, weighted sum across all active pairs
        out.par_chunks_mut(64).enumerate().for_each(|(ci, chunk)| {
            let r_base = ci * 64;
            for (p, &(e, wt)) in pairs.iter().enumerate() {
                let w_eff = wt * self.down_scale[e];
                let mat = &self.down[e * self.dn_mat_bytes..(e + 1) * self.dn_mat_bytes];
                let aq = &act_q[p];
                let mut j = 0usize;
                while j + 4 <= chunk.len() {
                    let vs = dot4_rows(mat, self.dn_row_bytes, r_base + j, aq);
                    chunk[j] = vs[0].mul_add(w_eff, chunk[j]);
                    chunk[j + 1] = vs[1].mul_add(w_eff, chunk[j + 1]);
                    chunk[j + 2] = vs[2].mul_add(w_eff, chunk[j + 2]);
                    chunk[j + 3] = vs[3].mul_add(w_eff, chunk[j + 3]);
                    j += 4;
                }
            }
        });
    }

    /// Multi-token prefill helper: groups tokens by expert ID so each expert's
    /// 3.345 MB weight matrix stays hot in L2/L3 across all tokens routed to it!
    pub fn eval_batch_subsets(&self, x_moe: &[f32], per_tok_pairs: &[Vec<(usize, f32)>], out: &mut [f32]) {
        let nt = per_tok_pairs.len();
        if nt == 1 {
            return self.eval_token_subset(x_moe, &per_tok_pairs[0], out);
        }
        out.fill(0.0);
        let ne = self.n_embd;
        let nff = self.nff_exp;
        let xqs: Vec<Vec<Q8Block>> = (0..nt).map(|t| quantize_q8_blocks(&x_moe[t * ne..(t + 1) * ne])).collect();

        // Group (tok, weight) by expert id
        let mut by_exp: Vec<Vec<(usize, f32)>> = vec![Vec::new(); self.down_scale.len()];
        for (t, pairs) in per_tok_pairs.iter().enumerate() {
            for &(e, wt) in pairs {
                by_exp[e].push((t, wt));
            }
        }
        let active: Vec<(usize, &[(usize, f32)])> = by_exp
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.is_empty())
            .map(|(e, v)| (e, v.as_slice()))
            .collect();
        if active.is_empty() {
            return;
        }

        // Parallelize across active experts! Each thread processes ONE expert across all its tokens
        // (expert weights read once into L2/L3 for all tokens routed to it -> huge prefill speedup!).
        let partials: Vec<Vec<(usize, Vec<f32>)>> = active
            .par_iter()
            .map(|&(e, users)| {
                let gu_mat = &self.gate_up[e * self.gu_mat_bytes..(e + 1) * self.gu_mat_bytes];
                let dn_mat = &self.down[e * self.dn_mat_bytes..(e + 1) * self.dn_mat_bytes];
                let sc = self.down_scale[e];
                let mut res = Vec::with_capacity(users.len());
                let mut act = vec![0.0f32; nff];
                for &(t, wt) in users {
                    let xq = &xqs[t];
                    let mut r = 0;
                    while r + 4 <= nff {
                        let gs = dot4_rows(gu_mat, self.gu_row_bytes, r, xq);
                        let us = dot4_rows(gu_mat, self.gu_row_bytes, nff + r, xq);
                        act[r] = geglu(gs[0], us[0]);
                        act[r + 1] = geglu(gs[1], us[1]);
                        act[r + 2] = geglu(gs[2], us[2]);
                        act[r + 3] = geglu(gs[3], us[3]);
                        r += 4;
                    }
                    let aq = quantize_q8_blocks(&act);
                    let w_eff = wt * sc;
                    let mut y = vec![0.0f32; ne];
                    let mut r = 0;
                    while r + 4 <= ne {
                        let vs = dot4_rows(dn_mat, self.dn_row_bytes, r, &aq);
                        y[r] = vs[0] * w_eff;
                        y[r + 1] = vs[1] * w_eff;
                        y[r + 2] = vs[2] * w_eff;
                        y[r + 3] = vs[3] * w_eff;
                        r += 4;
                    }
                    res.push((t, y));
                }
                res
            })
            .collect();

        for exp_res in partials {
            for (t, y) in exp_res {
                let dst = &mut out[t * ne..(t + 1) * ne];
                for i in 0..ne {
                    dst[i] += y[i];
                }
            }
        }
    }
}
