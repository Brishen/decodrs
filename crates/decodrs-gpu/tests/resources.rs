//! Resource gate: registers per thread, shared memory per CTA and stack use
//! of every kernel, read back from the assembled cubins that are embedded in
//! the library, must stay within the budgets declared here.
//!
//! Why this matters on the RTX 3080: an SM has 65536 registers, 100 KiB of
//! shared memory and room for 48 warps. Registers/thread and shared/CTA
//! decide how many CTAs are resident per SM, i.e. how much DRAM latency the
//! kernel can hide. A careless edit that pushes ptq_matvec from 40 to 43
//! registers silently drops it from 3 to 2 resident CTAs per SM.
//!
//! The numbers come from our own ELF reader (`nv::cubin`); when
//! `cuobjdump` is installed (`CUOBJDUMP`, default /opt/cuda/bin/cuobjdump)
//! its `-res-usage` report must agree with it.

use decodrs_gpu::nv::cubin::{resource_usage, KernelRes};
use decodrs_gpu::nv::MODULES;
use std::process::Command;

/// (kernel, max registers/thread, max static shared bytes/CTA). Stack must be 0 everywhere.
const BUDGETS: &[(&str, u32, u32)] = &[
    // --- hot kernels: budgets are occupancy cliffs, not "current value + slack" ---
    // decode mat-vec: 3 CTAs x 512 threads per SM need <= 42 regs (65536/1536)
    // and <= 33 KiB shared each (3 x 31.6 KiB < 100 KiB)
    ("ptq_matvec", 42, 32 * 1024),
    // tensor-core batch kernel: 4 CTAs x 256 threads per SM need <= 64 regs
    // (65536/1024) and <= 24 KiB shared each
    ("ptq_mma", 64, 16 * 1024),
    // integer tensor-core batch kernel: one CTA per SM of up to 24 warps
    // (22 compute + 2 copiers) needs <= 80 regs (65536 / 768, allocated in
    // eights); its shared
    // memory is dynamic (ring: two plane records + the CTA's weights, 55 KiB
    // for P = 4).
    ("ptq_s4_p3", 80, 0),
    ("ptq_s4_p4", 80, 0),
    ("act_s4_p3", 42, 0),
    ("act_s4_p4", 42, 0),
    // two-column decode mat-vec: its 63 KiB of (dynamic) shared memory allow
    // one CTA per SM whatever the registers; 85 keeps CTAs of up to 768
    // threads legal (the plans use 256 and 512)
    ("ptq_matvec2", 85, 0),
    ("ptq_reduce_n", 42, 0),
    // speculative-tail gdn / conv: same budgets as the kernels they mirror
    ("gdn_delta_spec", 64, 0),
    ("conv_silu_spec", 42, 0),
    // MTP head 6-bit mat-vec, 256-thread CTAs: 5 per SM need <= 51 regs for
    // one and two columns; the 8-column (prefill) variant is compute bound
    // and may use 85 (3 per SM)
    ("q6_matvec1", 51, 0),
    ("q6_matvec2", 51, 0),
    ("q6_matvec8", 85, 0),
    ("argmax_part", 42, 512),
    ("argmax_final", 42, 512),
    ("select_ge", 42, 0),
    // attention: 256-thread CTAs at full 48-warp occupancy need <= 42 regs
    ("attention", 42, 2048),
    // K/V-sharing variant: 6 accumulators and 16 K/V elements per thread;
    // full occupancy (6 CTAs x 256 threads per SM) needs <= 42 regs and
    // <= 16 KiB shared each (6 x 14.3 KiB < 100 KiB)
    ("attention_g", 42, 16 * 1024),
    // tensor-core attention: one CTA of up to 7 warps per SM (its shared
    // memory, ~96 KiB, is dynamic); 128 f32 accumulators per thread, and the
    // copier holds a block of K and V rows in registers. 7 x 32 threads fit
    // an SM up to 292 registers each, i.e. always.
    ("attn_mma", 255, 0),
    ("attn_mma_pg", 255, 0),
    ("attn_mma_ck", 255, 0),
    ("attn_merge_ns", 42, 0),
    // Inkling attention (128-thread CTAs, 20 KiB of shared memory: 4 per
    // SM by shared memory) at <= 168 regs runs 3 per SM; the prep
    // (one CTA per 8 rows and KV head) runs 6 CTAs per SM at <= 80
    ("ink_attn", 168, 21 * 1024),
    // its one-row tiles (decode): 6 KiB of shared memory, 5 CTAs per SM at <= 96 regs
    ("ink_attn_r1", 96, 6 * 1024),
    ("ink_prep", 96, 256),
    // Qwen3: the Inkling attention in its plain mode (G = 2: 8 query vectors
    // per 4-row tile, fewer accumulators than ink_attn), the same residency
    ("q3_attn", 136, 14 * 1024 + 64),
    ("q3_attn_r1", 80, 4352),
    // Qwen3 glue: one warp per head / one CTA per row, latency-bound
    ("q3_prep", 40, 0),
    // decode attention: 64 query and 64 accumulator registers per thread
    ("q3_attn_dec", 176, 4224),
    ("q3_attn_dec_merge", 40, 0),
    // prompt attention on the tensor cores: 64 f32 output and 32 score
    // accumulators, 2 x 32 query fragments (high and low f16 parts) per
    // thread: 2 CTAs per SM by registers (at 255 as at 176), K and V blocks
    // of 64 keys in 32 KiB of static shared memory
    ("q3_attn_pf", 255, 32768),
    // decode attention on the tensor cores: 64 output and 8 score
    // accumulators, 2 x 32 query fragments; 33 KiB static shared memory
    // (K and V blocks, reused for the warps' states): 3 CTAs per SM by
    // shared memory, and by registers while <= 168
    ("q3_attn_dm", 168, 33280),
    ("q3_attn_dmf", 168, 0),
    ("q3_attn_dm_k256", 168, 33280),
    ("q3_attn_dmf_k256", 168, 0),
    ("q3_attn_dm_k128", 168, 33280),
    ("q3_attn_dmf_k128", 168, 0),
    ("q3_attn_dm_k256s", 168, 33280),
    ("q3_attn_dm_k128s", 218, 33280),
    ("q3_rms_rows", 32, 64),
    ("q3_embed_h", 24, 0),
    // Qwen3 16-bit tensor-core linears (q3_gemm.ptx; shared memory is
    // dynamic, the stages set the residency; GLU variants hold two sets of
    // accumulators and running totals; the small variants also carry the
    // fused input path: 8 f32 inputs and weights per staged chunk in
    // registers). Budgets keep the residency the stages allow: t/t2/t3 (1-3
    // warps, 24-45 KiB: 2-4 per SM) <= 176; s (4 warps, 36 / 60 KiB) <= 128;
    // n (4 warps, 32 / 48 KiB: 3 / 2 per SM) <= 168;
    // n2 (8 warps, 48 KiB: 2 per SM) <= 128, n3 (12 warps, 72 KiB: 1 per SM)
    // <= 168; w (4 warps, 48 / 80 KiB) <= 168; m (4 warps, 32 KiB: 3 per SM)
    // <= 168, its GLU (48 KiB: 2 per SM) and l (8 warps, 96 KiB: 1 per SM) <= 255
    ("q3_xprep", 32, 0),
    ("q3_gemm_t_bf", 176, 0),
    ("q3_gemm_t_bf_glu", 176, 0),
    ("q3_gemm_t_h", 176, 0),
    ("q3_gemm_t_h_glu", 176, 0),
    ("q3_gemm_s_bf", 128, 0),
    ("q3_gemm_s_bf_glu", 128, 0),
    ("q3_gemm_s_h", 128, 0),
    ("q3_gemm_s_h_glu", 128, 0),
    ("q3_gemm_n_bf", 168, 0),
    ("q3_gemm_n_bf_glu", 168, 0),
    ("q3_gemm_n_h", 168, 0),
    ("q3_gemm_n_h_glu", 168, 0),
    ("q3_gemm_w_bf", 168, 0),
    ("q3_gemm_w_bf_glu", 168, 0),
    ("q3_gemm_w_h", 168, 0),
    ("q3_gemm_w_h_glu", 168, 0),
    ("q3_gemm_m_bf", 168, 0),
    ("q3_gemm_m_bf_glu", 255, 0),
    ("q3_gemm_m_h", 168, 0),
    ("q3_gemm_m_h_glu", 255, 0),
    ("q3_gemm_l_bf", 255, 0),
    ("q3_gemm_l_bf_glu", 255, 0),
    ("q3_gemm_l_h", 255, 0),
    ("q3_gemm_l_h_glu", 255, 0),
    ("q3_gemm_t2_bf", 176, 0),
    ("q3_gemm_t2_h", 176, 0),
    ("q3_gemm_t3_bf", 176, 0),
    ("q3_gemm_t3_h", 176, 0),
    ("q3_gemm_n2_bf", 128, 0),
    ("q3_gemm_n2_h", 128, 0),
    ("q3_gemm_n3_bf", 168, 0),
    ("q3_gemm_n3_h", 168, 0),
    // Qwen3.8 attention (128-thread CTAs, 12 query heads x 8 dims of
    // accumulators per thread): at <= 255 regs 2 CTAs per SM; 19.2 KiB shared
    ("q4_attn", 255, 32 * 1024),
    ("q4_attn_g2", 255, 20 * 1024),
    ("q4_attn_h6", 255, 20 * 1024),
    ("q4_attn_g8", 255, 28 * 1024),
    ("q4_attn_h4", 255, 16 * 1024),
    ("q4_attn_q4_g2", 255, 20 * 1024),
    ("q4_attn_q4_h4", 255, 16 * 1024),
    ("q4_attn_q4_h6", 255, 20 * 1024),
    ("q4_attn_tc", 168, 32 * 1024),
    // DFlash2 speculative drafter (kernels/dflash.ptx)
    ("dflash_rms_norm", 42, 64),
    ("dflash_grouped_conv", 42, 0),
    ("dflash_kv_write", 64, 1024),
    ("dflash_qkv_prep", 64, 1024),
    ("dflash_attn", 64, 64),
    ("dflash_topk16_part", 64, 9 * 1024),
    ("dflash_cap_feat", 42, 0),
    ("q4_attn_merge", 64, 0),
    // prep: a CTA per (row, head job), 4 f64 warp sums
    ("q4_prep", 64, 64),
    ("q4_prep_q4", 64, 64),
    // indexer: a thread per pool (8 rows x 4 dots, a key half in registers) with the
    // tile's 8 x 4 x 128 queries in shared memory; top-k: 512 threads (32 keys each
    // in registers, <= 128 regs), 2048 bins
    ("q4_score", 128, 2 * 1024),
    ("q4_score_t8", 128, 16 * 1024),
    ("q4_score_h2", 128, 8 * 1024),
    ("q4_topk", 128, 9 * 1024),
    // two-query variant: 12 accumulators; its 28.6 KiB of shared memory
    // allow 3 CTAs x 256 threads per SM, which need <= 85 regs
    ("attention_g2", 85, 30 * 1024),
    ("attention_g2_pg", 85, 30 * 1024),
    // gdn: one 128-thread CTA per head (shared memory is dynamic, 66 KiB at
    // launch, so one CTA per SM); anything <= 64 regs keeps it trivially resident
    ("gdn_delta", 64, 0),
    // batched gdn: 4 state rows per warp in registers; 3 CTAs x 256 threads
    // per SM (204 slots for the model's 192 CTAs: one wave) need <= 85 regs
    // and <= 33 KiB shared each
    ("gdn_rows", 85, 21 * 1024),
    ("gdn_prep", 42, 0),
    // --- glue kernels: full occupancy (<= 42 regs), tiny or no shared memory ---
    ("ptq_reduce", 42, 0),
    ("xh_prepare", 42, 0),
    ("attn_merge", 42, 0),
    ("group_norm", 42, 128),
    ("hadamard", 42, 4096),
    // fused norm + fold / gate + fold: block + 32 partial sums in shared memory
    ("norm_hadamard", 42, 4224),
    ("gated_fold", 42, 4224),
    ("embed_ptq1_0", 42, 0),
    ("linear_dense", 42, 128),
    ("linear_dense_b", 42, 1024),
    ("conv_silu", 42, 0),
    // batch glue: no shared memory; conv_silu_b keeps 23 inputs and 8 taps
    // of its 16 tokens in registers (2 CTAs x 128 threads would fit 255)
    ("conv_silu_b", 64, 0),
    ("conv_carry", 42, 0),
    // in-register folds: a block (32 values) and one operand (32) per lane
    ("norm_hadamard_b", 96, 8 * 4224 + 32),
    ("gated_fold_b", 96, 4 * 4224),
    // 512-thread CTAs with a 32 KiB tile and 48 values in registers (a
    // chunk's 16 weights, 16 tokens of x, 16 accumulators): 2 per SM need <= 64
    ("linear_dense_t", 64, 32768),
    ("add_f32", 42, 0),
    ("silu_mul", 42, 0),
    ("sigmoid_mul", 42, 0),
    ("store_f16", 42, 0),
    ("regroup_heads", 42, 0),
    ("rope", 42, 0),
    // --- multi-sequence serving ---
    // exact multi-row mat-vec, one entry per column count (shared memory is
    // dynamic, 14.6 KiB per four columns): a matrix row's NC partial sums,
    // up to 8 block sums and 16 lookups per thread. The plan uses 512-thread
    // CTAs and the kernel saturates an SM from about 16 warps. Up to 5
    // columns: 3 CTAs per SM (<= 42 regs). From 6: two CTAs per SM (8
    // columns, 29 KiB each) or one (44-59 KiB) need <= 64, which also keeps
    // a 1024-thread CTA launchable.
    ("ptq_rows3", 42, 0),
    ("ptq_rows4", 42, 0),
    ("ptq_rows5", 42, 0),
    ("ptq_rows6", 64, 0),
    ("ptq_rows7", 64, 0),
    ("ptq_rows8", 64, 0),
    ("ptq_rows9", 64, 0),
    ("ptq_rows10", 64, 0),
    ("ptq_rows11", 64, 0),
    ("ptq_rows12", 64, 0),
    ("ptq_rows13", 64, 0),
    ("ptq_rows14", 64, 0),
    ("ptq_rows15", 64, 0),
    ("ptq_rows16", 64, 0),
    // per-row glue of a batched decode pass: full occupancy
    ("rope_rows", 42, 0),
    ("argmax_rows_part", 42, 512),
    ("argmax_rows_final", 42, 512),
    ("select_ge_rows", 42, 0),
    // fixed-point small-row linear (shared memory is dynamic: 448 bytes per
    // warp, the staged plane records and the K-split products, up to 99 KiB,
    // so one CTA per SM). The registers bound the warps of that CTA: <= 64
    // lets it have the full 32 (ffn_up+gate is then one wave of 68 CTAs).
    // What costs registers here is register QUADS (128-bit loads and stores
    // and the mma operands need four consecutive ones): the record copy
    // borrows the K loop's instead of having its own.
    ("ptq_fx_f1", 64, 0),
    ("ptq_fx_f2", 64, 0),
    // batched recurrent ops of a multi-sequence pass: the budgets of the
    // one-sequence kernels they mirror
    ("gdn_delta_rows", 64, 0),
    ("conv_silu_rows", 42, 0),
    ("store_f16_rows", 42, 0),
    ("attn_prep", 42, 0),
    // --- Q8_0 / NVFP4 (kernels/qmat.ptx): glue at full occupancy; the plain
    // linears (one thread per output, the correctness baseline) at 64, two
    // 1024-thread CTAs' worth of warps per SM ---
    ("q8_act", 42, 0),
    ("q8_embed", 42, 0),
    ("q8_plain", 64, 0),
    ("fp4_plain", 64, 0),
    // few-row linears: CTAs of up to 16 warps, dynamic shared memory (lists
    // and group sums); <= 80 keeps 24 warps per SM resident (three CTAs of
    // eight, two of nine-twelve): the group's weights (34 / 16 words) and
    // the decoded NVFP4 codes (32 words) are what costs registers
    ("q8_mv", 80, 0),
    ("fp4_mv", 80, 0),
    ("q8_mv_r1", 64, 0),
    ("q8_mv_sk", 80, 0),
    ("fp4_mv_r1", 64, 0),
    ("fp4_mv_situ_r1", 64, 0),
    ("fp4_mv_glu_r1", 64, 0),
    // the same kernels taking up to five products from their parameters
    ("q8_mv_many", 80, 0),
    ("fp4_mv_many", 80, 0),
    // ... and with the SITU epilogue (gate and up tile per CTA, 12 warps:
    // two CTAs per SM need <= 80)
    ("q8_mv_situ", 80, 0),
    ("fp4_mv_situ", 80, 0),
    // ... with dense (F32 / BF16) products in their first CTAs: the dense
    // path (inkg_dot.inc's big variant) holds 8 rows of x; NVFP4 <= 96
    ("q8_mv_many_d", 80, 0),
    ("fp4_mv_many_d", 96, 0),
    // many-row tensor-core linears, 128-thread CTAs, 8 / 16 / 24 / 32 pairs
    // per tile (j1 .. j4): dynamic shared memory of two stages of weights
    // and activations (Q8_0 20-27 KiB, NVFP4 12-19 KiB). j1, j2 <= 96
    // registers (five CTAs per SM); j3, j4 hold up to 48 accumulators plus the
    // staging pointers and its shared memory allows three CTAs (Q8_0)
    // anyway: <= 136
    ("q8_mma_j1", 96, 0),
    ("q8_mma_j2", 96, 0),
    ("q8_mma_j3", 136, 0),
    ("q8_mma_j4", 136, 0),
    ("fp4_mma_j1", 96, 0),
    ("fp4_mma_j2", 96, 0),
    ("fp4_mma_j3", 136, 0),
    ("fp4_mma_j4", 136, 0),
    // the expert sort: one 1024-thread CTA, dynamic shared memory
    ("moe_sort", 32, 0),
    // the two-table sort of the qwen4exp formats' expert prefill
    ("moe_sort2", 32, 0),
    // --- qwen4exp weight formats ---
    // the few-row kernels with the SiLU GLU epilogue (gate and up tile per
    // CTA, as the SITU ones): <= 80
    ("q8_mv_glu", 80, 0),
    ("fp4_mv_glu", 80, 0),
    // Q2_0 few-row (kernels/q2_mv.ptx): the Q8_0 kernel's budget; the
    // group's decoded codes are the same 32 words, the raw codes 8
    ("q2_mv", 80, 0),
    ("q2_mv_many", 80, 0),
    ("q2_mv_glu", 80, 0),
    // Q2_0 tensor cores (kernels/q2_mma.ptx): the Q8_0 budgets
    ("q2_mma_j1", 96, 0),
    ("q2_mma_j2", 96, 0),
    ("q2_mma_j3", 136, 0),
    ("q2_mma_j4", 136, 0),
    // code-plane few-row (kernels/kq_mv.ptx: the K family, Q4_0, Q5_0, IQ4_NL): the Q8_0 kernel's budget; up
    // to 24 raw code words besides the 32 decoded ones (Q6_K)
    ("q3k_mv", 80, 0),
    ("q3k_mv_many", 80, 0),
    ("q3k_mv_glu", 80, 0),
    ("q4k_mv", 80, 0),
    ("q4k_mv_many", 80, 0),
    ("q4k_mv_glu", 80, 0),
    ("q5k_mv", 80, 0),
    ("q5k_mv_many", 80, 0),
    ("q5k_mv_glu", 80, 0),
    ("q6k_mv", 80, 0),
    ("q6k_mv_many", 80, 0),
    ("q6k_mv_glu", 80, 0),
    ("iq4xs_mv", 80, 0),
    ("iq4xs_mv_many", 80, 0),
    ("iq4xs_mv_glu", 80, 0),
    ("q4k_mv_sk", 80, 0),
    ("q5k_mv_sk", 80, 0),
    ("q6k_mv_sk", 80, 0),
    ("iq4xs_mv_sk", 80, 0),
    ("q4_0_mv", 80, 0),
    ("q4_0_mv_many", 80, 0),
    ("q4_0_mv_glu", 80, 0),
    ("q5_0_mv", 80, 0),
    ("q5_0_mv_many", 80, 0),
    ("q5_0_mv_glu", 80, 0),
    ("iq4nl_mv", 80, 0),
    ("iq4nl_mv_many", 80, 0),
    ("iq4nl_mv_glu", 80, 0),
    // code-plane tensor cores (kernels/kq_mma.ptx): j1, j2 the Q8_0 budgets;
    // j3, j4 also hold both rows' unit scales and offsets: <= 168 still
    // keeps three 128-thread CTAs per SM
    ("q3k_mma_j1", 96, 0),
    ("q3k_mma_j2", 96, 0),
    ("q3k_mma_j3", 168, 0),
    ("q3k_mma_j4", 168, 0),
    ("q4k_mma_j1", 96, 0),
    ("q4k_mma_j2", 96, 0),
    ("q4k_mma_j3", 168, 0),
    ("q4k_mma_j4", 168, 0),
    ("q5k_mma_j1", 96, 0),
    ("q5k_mma_j2", 96, 0),
    ("q5k_mma_j3", 168, 0),
    ("q5k_mma_j4", 168, 0),
    ("q6k_mma_j1", 96, 0),
    ("q6k_mma_j2", 96, 0),
    ("q6k_mma_j3", 168, 0),
    ("q6k_mma_j4", 168, 0),
    ("iq4xs_mma_j1", 96, 0),
    ("iq4xs_mma_j2", 96, 0),
    ("iq4xs_mma_j3", 168, 0),
    ("iq4xs_mma_j4", 168, 0),
    ("q4_0_mma_j1", 96, 0),
    ("q4_0_mma_j2", 96, 0),
    ("q4_0_mma_j3", 168, 0),
    ("q4_0_mma_j4", 168, 0),
    ("q5_0_mma_j1", 96, 0),
    ("q5_0_mma_j2", 96, 0),
    ("q5_0_mma_j3", 168, 0),
    ("q5_0_mma_j4", 168, 0),
    ("iq4nl_mma_j1", 96, 0),
    ("iq4nl_mma_j2", 96, 0),
    ("iq4nl_mma_j3", 168, 0),
    ("iq4nl_mma_j4", 168, 0),
    // grid formats (kernels/kg_mv.ptx, kg_mma.ptx; the coder's experts):
    // the code-plane budgets
    ("iq3xxs_mv", 80, 0),
    ("iq3xxs_mv_many", 80, 0),
    ("iq3xxs_mv_glu", 80, 0),
    ("iq3xxs_mma_j1", 96, 0),
    ("iq3xxs_mma_j2", 96, 0),
    ("iq3xxs_mma_j3", 168, 0),
    ("iq3xxs_mma_j4", 168, 0),
    ("iq2s_mv", 80, 0),
    ("iq2s_mv_many", 80, 0),
    ("iq2s_mv_glu", 80, 0),
    ("iq2s_mma_j1", 96, 0),
    ("iq2s_mma_j2", 96, 0),
    ("iq2s_mma_j3", 168, 0),
    ("iq2s_mma_j4", 168, 0),
    ("iq3s_mv", 80, 0),
    ("iq3s_mv_many", 80, 0),
    ("iq3s_mv_glu", 80, 0),
    ("iq3s_mma_j1", 96, 0),
    ("iq3s_mma_j2", 96, 0),
    ("iq3s_mma_j3", 168, 0),
    ("iq3s_mma_j4", 168, 0),
    // products of different formats in one launch (kernels/qmix_mv.ptx):
    // the bodies' budget (and fp4_mv_many_d's for the dense part)
    ("qmix_mv_many_d", 96, 0),
    // few-row kernels reading a gate/up pair through silu_mul (the shared
    // expert's down product): the few-row budget
    ("q2_mv_gin", 80, 0),
    ("q3k_mv_gin", 80, 0),
    ("q4k_mv_gin", 80, 0),
    ("q5k_mv_gin", 80, 0),
    ("q6k_mv_gin", 80, 0),
    ("iq4xs_mv_gin", 80, 0),
    ("q4_0_mv_gin", 80, 0),
    ("q5_0_mv_gin", 80, 0),
    ("iq4nl_mv_gin", 80, 0),
    ("q8_mv_gin", 80, 0),
    // the quantized mixer's products with its glue in the epilogue
    // (kernels/qhc_mv.ptx): the few-row budget
    ("q8_mv_many_hclo", 80, 0),
    ("q5k_mv_many_hclo", 80, 0),
    ("q8_mv_many_hclo_sk", 80, 0),
    ("q5k_mv_many_hclo_sk", 80, 0),
    ("q8_mv_hcpost", 80, 0),
    ("q6k_mv_hcpost", 80, 0),
    ("q5k_mv_hcpost", 80, 0),
    // the shared expert riding in the routed experts' launches
    // (kernels/ride_mv.ptx): the routed body and the shared products'
    // bodies in one entry, qmix_mv_many_d's budget
    ("ride_q2_glu", 96, 0),
    ("ride_q2_down", 96, 0),
    ("ride_iq4xs_glu", 96, 0),
    ("ride_iq4xs_down", 96, 0),
    ("ride_q4k_glu", 96, 0),
    ("ride_q4k_down", 96, 0),
    ("ride_fp4_glu", 96, 0),
    ("ride_fp4_down", 96, 0),
    ("ride_fp4_glu_r1", 64, 0),
    ("ride_fp4_down_r1", 64, 0),
    ("q8_act_glu", 42, 0),
    // 64-pair tensor-core tiles (wide dense calls): 32 accumulators and
    // 32 partial sums per thread plus the decode: one or two 128-thread
    // CTAs per SM
    ("q2_mma_j8", 255, 0),
    ("q3k_mma_j8", 255, 0),
    ("q4k_mma_j8", 255, 0),
    ("q5k_mma_j8", 255, 0),
    ("q6k_mma_j8", 255, 0),
    ("iq4xs_mma_j8", 255, 0),
    ("q4_0_mma_j8", 255, 0),
    ("q5_0_mma_j8", 255, 0),
    ("iq4nl_mma_j8", 255, 0),
    // the GLU of a stacked gate/up product (kernels/qglu.ptx): elementwise
    ("glu_split", 42, 0),
    // --- Inkling-2 glue (kernels/inkg_*.ptx) ---
    // element-wise and the conv: full occupancy
    ("inkg_softcap", 42, 0),
    ("inkg_situ", 42, 0),
    // test only: keeps 96 NaN live to poison registers
    ("inkg_poison", 128, 0),
    ("inkg_conv", 42, 0),
    // small dot variants (kernels/inkg_dot.inc): CTAs of 8 (ctrl_down: 16)
    // warps, one output, 2 rows x 3 steps of loads in flight; <= 64 keeps 4
    // such CTAs per SM. Shared: the slices' lane partials.
    ("inkg_dense_s", 64, 2048),
    ("inkg_router_s", 64, 2048 + 64),
    ("inkg_ctrl_down_s", 64, 8192),
    // ctrl_up_s also holds the selected controller's pointers: <= 80
    ("inkg_ctrl_up_s", 80, 4 * 1024 + 192),
    // big variants: 128-thread CTAs, a warp per output and 8 rows'
    // accumulators (ctrl_down: dots, squares and totals of both halves;
    // ctrl_up: gain and forget of 8 rows); <= 96 keeps five CTAs per SM
    ("inkg_dense", 80, 0),
    ("inkg_router", 80, 64),
    ("inkg_ctrl_down", 96, 0),
    // wide variants (kernels/inkg_dot2.inc): 4 outputs x 4 (router) or 8
    // (ctrl_down, with the cur half's results) rows per warp, their sums,
    // slice chains and both loads in registers. router <= 128: four
    // 128-thread CTAs per SM; ctrl_down: one 256-thread CTA per SM (its
    // 256-row grid is 64 CTAs anyway)
    ("inkg_ctrl_down_w", 255, 0),
    ("inkg_router_w", 128, 64),
    // ctrl_up: plus the selected controller's pointers; <= 112 keeps four CTAs per SM
    ("inkg_ctrl_up", 112, 4 * 1024 + 192),
    // one CTA per row (576 threads at the model's width) holding 8 states,
    // 4 queries and 4 outputs x 4 elements; <= 96 allows rows of 2560.
    // Shared: 40 partial slots x 32 warps, 48 scalars
    ("inkg_mix", 96, 40 * 128 + 192),
    // --- Qwen3.8-Flash-Next glue (kernels/q4g_*.ptx) ---
    // one CTA per row of up to 640 threads (widths <= 2560, 16 values of
    // 4 streams per thread; mix_pre also holds 10 MoE slots in flight,
    // .maxntid 640): <= 96 (65536 / 640 rounded down to 8)
    ("q4g_mix_pre", 96, 512),
    // + the f16 copy of xn for the tiled down (2 more registers)
    ("q4g_mix_pre_h", 96, 512),
    ("q4g_mix_pre4", 96, 512),
    ("q4g_mix_pre_h2", 96, 512),
    ("q4g_ple_gate", 80, 2048),
    // tiled down: 512 threads, 32 (output, row) pairs x (chain + slice sum)
    // per lane: <= 128 (one CTA per SM); shared: two buffers of xn 16 x 128 + W 32 x 128
    ("q4g_down_t", 128, 2 * (16 + 32) * 128 * 4),
    ("q4g_down_t_f", 128, 2 * (16 + 32) * 128 * 4),
    // down: the inkg_dense variants with the mixer's epilogue (same budgets),
    // and the blocked few-row ones (4 outputs x 2 / 4 rows per warp, 8 slice
    // warps; shared: the slices' lane partials): one or two CTAs per SM
    ("q4g_down", 80, 0),
    ("q4g_down_s", 64, 2048),
    // q4g_down_s + the router's selection by the last CTA (a warp per row
    // holding 16 probabilities): one CTA of 8 warps per output
    ("q4g_router1", 80, 2048 + 4),
    // the mixer's projections on tensor cores (kernels/q4g_tc*.ptx). Tiled
    // (65+ rows; down 256 threads: 16 accumulators + 16 group sums + 24
    // raw words, <= 128; up 128 threads: 32 + 32 + 48); shared: two buffers of A and B tiles of 64 x 80
    // f16 (up's g tile aliases the A buffers)
    ("q4g_tc_down", 128, 2 * 2 * 64 * 80 * 2 + 4),
    // the same with xn staged from f16 (q4g_mix_pre_h)
    ("q4g_tc_down_h", 128, 2 * 2 * 64 * 80 * 2 + 4),
    ("q4g_tc_down_hc", 128, 2 * 2 * 64 * 80 * 2 + 4),
    // P1 (two-part activations): + the low parts' mma; A / B / B-low buffers
    // in dynamic shared memory (not counted here), tc_last static
    ("q4g_tc_down_p1", 128, 16),
    ("q4g_tc_down_h_p1", 128, 16),
    ("q4g_tc_up_p1", 168, 0),
    ("q4g_tc_up", 168, 2 * 2 * 64 * 80 * 2),
    // few rows: 16 x 8 NT accumulators and 4 chunks of fragments in flight;
    // shared: the 10 segments' sums (down) or the g tile (up)
    ("q4g_tcv_down1", 96, 10 * 32 * 4 * 4 + 4),
    ("q4g_tcv_down2", 128, 10 * 32 * 8 * 4 + 4),
    ("q4g_tcv_down4", 168, 10 * 32 * 16 * 4 + 4),
    // 1 .. 2 rows with the pre fused: + xn and res of 2 rows of a stream
    ("q4g_tcv_downp", 200, 10 * 32 * 4 * 4 + 16 + 2 * 2 * 2560 * 4 + 24 * 4),
    ("q4g_tcv_down1_p1", 96, 10 * 32 * 4 * 4 + 4),
    ("q4g_tcv_down2_p1", 128, 10 * 32 * 8 * 4 + 4),
    ("q4g_tcv_down4_p1", 168, 10 * 32 * 16 * 4 + 4),
    ("q4g_tcv_downp_p1", 200, 10 * 32 * 4 * 4 + 16 + 2 * 2 * 2560 * 4 + 24 * 4),
    ("q4g_tcv_up1", 128, 8 * 68 * 4),
    ("q4g_tcv_up2", 128, 16 * 68 * 4),
    ("q4g_tcv_up4", 168, 32 * 68 * 4),
    // + the epilogue's 4 NT xn values held across the products
    ("q4g_tcv_up1x", 128, 8 * 68 * 4),
    ("q4g_tcv_up2x", 128, 16 * 68 * 4),
    ("q4g_tcv_up4x", 168, 32 * 68 * 4),
    ("q4g_tcv_up1x_p1", 128, 8 * 68 * 4),
    ("q4g_tcv_up2x_p1", 128, 16 * 68 * 4),
    ("q4g_tcv_up4x_p1", 168, 32 * 68 * 4),
    ("q4g_tcv_up1x_uc10", 168, 8 * 68 * 4),
    ("q4g_tcv_up1x_uc5", 128, 8 * 68 * 4),
    ("q4g_down_w2", 128, 4 * 2 * 8 * 32 * 4),
    ("q4g_down_w4", 128, 4 * 4 * 8 * 32 * 4),
    // a warp per row holding 16 probabilities; a thread per channel and sequence
    ("q4g_topk", 42, 0),
    ("q4g_ple_conv", 42, 0),
    // the quantized mixer's glue (kernels/q4g_hc.ptx): a thread per element
    // (lo) or per (row, channel) holding 4 streams (post); no shared memory
    ("q4g_hc_lo", 42, 0),
    ("q4g_hc_post", 42, 0),
    // fused decode glue: a fold block in shared memory, or the dense role's
    // 32 warp sums
    ("sigmoid_fold", 42, 4096),
    ("reduce_gated_fold", 42, 4096),
    ("gdn_in", 42, 128),
    // qwen4exp gdn (src/nv/q4_gdn.rs): the conv one head of 128 channels per
    // CTA, full occupancy; the recurrence 256 threads holding 32 state rows
    // in registers (16 per thread), 4 CTAs per SM need <= 64 regs; shared:
    // 16 rows of k | q, v (32), gates, outputs (32)
    ("q4g_conv", 42, 32),
    ("q4g_rec", 64, 16 * 1024 + 16 * 128 + 16 * 16 + 16 * 128),
    ("q4g_fused", 64, 16 * 1024 + 16 * 128 + 16 * 16 + 16 * 128 + 64),
    ("q4g_norm", 42, 0),
    ("bench_read", 42, 0),
    ("bench_mma_f16", 64, 0),
    ("bench_mma_s8", 64, 0),
    ("bench_mma_s4", 64, 0),
    // --- Gemma 4 26B A4B QAT custom Q4_0 & MoE kernels ---
    // Native 32x64 Q4_0 GEMV kernels: <= 42 regs (100% occupancy on sm_86, 0 spills)
    ("q40_act_q8", 24, 0),
    ("q40_mv_r1", 42, 1792),
    ("q40_mv_sk", 42, 1792),
    ("q40_mv_geglu_r1", 42, 2816),
    ("q40_mv_batch", 64, 12288),
    ("q40_mv_exp_batch", 64, 4160),
    ("q40_mv_geglu_exp_batch", 64, 8256),
    ("q40_embed_rows", 24, 0),
    // Gemma 4 MoE fused glue (12 KiB shared holds 2816-dim scratch vector)
    ("gemma4_post_attn_dual_norm", 32, 12288),
    ("gemma4_router", 32, 12288),
    ("gemma4_moe_combine", 42, 12288),
    ("gemma4_softcap", 24, 0),
    // Gemma 4 512-dim attention and fused glue (ported from port/gemma4)
    ("attention_g512", 128, 0),
    ("attention_h512", 42, 2112),
    ("attn_mma512", 255, 0),
    ("g4_tail", 42, 256),
    ("g4_attn_prep", 32, 0),
    ("g4_geglu_rows", 24, 0),
    ("g4_round_q8", 24, 0),
    ("g4_xh_prepare_q8", 24, 0),
];

fn embedded() -> Option<Vec<(String, Vec<KernelRes>)>> {
    let mut all = Vec::new();
    for m in MODULES {
        if m.is_ptx {
            eprintln!("resource gate skipped: kernels were embedded as PTX text (no ptxas at build time)");
            return None;
        }
        all.push((m.name.to_string(), resource_usage(m.image).unwrap_or_else(|e| panic!("{}: {}", m.name, e))));
    }
    Some(all)
}

#[test]
fn every_kernel_is_within_its_budget() {
    let Some(all) = embedded() else { return };
    let mut seen = 0;
    for (module, kernels) in &all {
        for k in kernels {
            if k.name.starts_with("bench_ov_") || k.name.starts_with("bench_chain_") || k.name.starts_with("bench_ins_") {
                continue; // tensor-core overhead probes (bench only), 24 generated variants
            }
            let b = BUDGETS.iter().find(|b| b.0 == k.name).unwrap_or_else(|| panic!("kernel `{}` ({}.ptx) has no declared resource budget", k.name, module));
            println!("{:<14} {:<14} regs {:>3}/{:<3} shared {:>6}/{:<6} stack {}", module, k.name, k.regs, b.1, k.shared, b.2, k.stack);
            assert!(k.regs > 0, "{}: register count missing", k.name);
            assert!(k.regs <= b.1, "{}: {} registers/thread exceed the budget of {}", k.name, k.regs, b.1);
            assert!(k.shared <= b.2, "{}: {} bytes of shared memory exceed the budget of {}", k.name, k.shared, b.2);
            assert_eq!(k.stack, 0, "{}: ptxas spilled registers to a {}-byte stack frame", k.name, k.stack);
            seen += 1;
        }
    }
    assert_eq!(seen, BUDGETS.len(), "a budgeted kernel is missing from the embedded modules");
}

#[test]
fn elf_reader_agrees_with_cuobjdump() {
    let Some(all) = embedded() else { return };
    let tool = std::env::var("CUOBJDUMP").unwrap_or_else(|_| "/opt/cuda/bin/cuobjdump".into());
    let dir = std::env::temp_dir().join(format!("decodrs-gpu-res-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (m, (module, ours)) in MODULES.iter().zip(&all) {
        let path = dir.join(format!("{}.cubin", module));
        std::fs::write(&path, m.image).unwrap();
        let out = match Command::new(&tool).arg("-res-usage").arg(&path).output() {
            Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).into_owned(),
            _ => {
                eprintln!("cuobjdump not available ({}): cross-check skipped", tool);
                let _ = std::fs::remove_dir_all(&dir);
                return;
            }
        };
        // " Function NAME:" then "  REG:40 STACK:0 SHARED:31616 LOCAL:0 ..."
        let mut theirs = Vec::new();
        let mut name = None;
        for line in out.lines() {
            let l = line.trim();
            if let Some(n) = l.strip_prefix("Function ") {
                name = Some(n.trim_end_matches(':').to_string());
            } else if l.starts_with("REG:") {
                let field = |key: &str| -> u32 { l.split_whitespace().find_map(|f| f.strip_prefix(key)).and_then(|v| v.parse().ok()).unwrap() };
                theirs.push(KernelRes { name: name.take().unwrap(), regs: field("REG:"), shared: field("SHARED:"), stack: field("STACK:") });
            }
        }
        let mut a = ours.clone();
        a.sort_by(|x, y| x.name.cmp(&y.name));
        theirs.sort_by(|x, y| x.name.cmp(&y.name));
        assert_eq!(a, theirs, "module {}", module);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
