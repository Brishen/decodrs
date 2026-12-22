//! Hyper-parameters and a plain-Rust **CPU reference forward pass** for the
//! `qwen35` architecture as shipped in `Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf`.
//!
//! This crate is the oracle a faster implementation is checked against, and
//! this page is the specification that implementation should be written
//! from. Everything below was transcribed from the llama.cpp fork
//! (`src/models/qwen35.cpp`, `delta-net-base.cpp`, `llama-graph.cpp`,
//! `ggml-cpu/ops.cpp`) and verified against the fork's `llama-server`.
//!
//! ```no_run
//! use decodrs_model::CpuModel;
//! let model = CpuModel::load("Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf").unwrap();
//! let mut state = model.new_state();
//! let logits = model.eval(&mut state, &[9419]);          // positions 0..1
//! let logits = model.eval(&mut state, &[11, 1814]);      // positions 1..3
//! # let _ = logits;
//! ```
//!
//! # Notation and layout
//!
//! * `T` = tokens in one `eval` call, at positions `p = n_past .. n_past + T`.
//! * A batch of `T` vectors of width `n` is a flat `[f32]`, token-major:
//!   `x[t * n + i]`. That is byte-identical to a ggml tensor `[n, T]`.
//!   "`[T][a][b]`" below means index `(t * a + i) * b + j`.
//! * A weight `W` with GGUF dims `[n_in, n_out]` is `n_out` rows of `n_in`;
//!   `W(x)[r] = sum_i W[r][i] x[i]`. **No layer in this model has a bias.**
//! * `rms_norm_n(x; w)`: split `x` into consecutive groups of `n = len(w)`,
//!   `y = x / sqrt(mean(x^2) + eps) * w`, `eps = 1e-6`
//!   (`attention.layer_norm_rms_epsilon`; note eps is *inside* the sqrt).
//! * `silu(x) = x * sigmoid(x)`; `softplus(x) = x > 20 ? x : ln(1 + e^x)`.
//!
//! # Hyper-parameters (this file)
//!
//! | name | value | meaning |
//! |---|---|---|
//! | `n_vocab` | 248320 | |
//! | `n_embd` | 5120 | residual width |
//! | `n_layer` | 64 | trunk layers (`block_count` 65 minus 1 MTP block, see [`mtp`]) |
//! | `n_ff` | 17408 | FFN hidden width |
//! | `n_head` / `n_head_kv` | 24 / 4 | attention heads; query head `h` uses kv head `h / 6` |
//! | head dim (k and v) | 256 | so attention width is `24 * 256 = 6144`, *not* `n_embd` |
//! | `n_rot` | 64 | RoPE rotates only the first 64 of the 256 head dims |
//! | `rope_freq_base` | 1e7 | |
//! | rope sections | `[11, 11, 10, 0]` | interleaved M-RoPE; degenerates to 1-D RoPE for text |
//! | `ssm_d_conv` | 4 | causal conv taps |
//! | `ssm_d_state` | 128 | delta-net head dim `D` (keys and values) |
//! | `ssm_n_group` | 16 | delta-net key/query heads `NK` |
//! | `ssm_dt_rank` | 48 | delta-net value heads `NV` (`= 3 * NK`) |
//! | `ssm_d_inner` | 6144 | `NV * D` |
//! | `full_attention_interval` | 4 | layer `il` is full attention iff `(il + 1) % 4 == 0` |
//!
//! So layers 3, 7, …, 63 (16 of them) are full attention and the other 48 are
//! gated-delta-net ("linear attention", "recurrent") layers.
//!
//! Tensor types: all 2-D projection weights of the trunk plus `token_embd`
//! and `output` are PTQ1_0 (402 tensors, see `decodrs_gguf::quant`);
//! `ssm_alpha` / `ssm_beta` are BF16 (96 tensors); norms, `ssm_conv1d`,
//! `ssm_a`, `ssm_dt.bias` are F32. `blk.64.*` (Q4_K, Q6_K, Q8_0, F32) is
//! the MTP draft head: not part of the forward pass below, see [`mtp`].
//!
//! # Hadamard folding (`prism.hadamard.*`)
//!
//! Every PTQ1_0 projection weight was stored pre-multiplied by an orthogonal
//! transform of its *input* axis, so the activation must be transformed
//! before the mat-vec. For a folded weight `W` of input width `n`:
//!
//! ```text
//! W_folded(x) = W · H( s_n ⊙ P(x) )
//! ```
//!
//! * `P` is the identity, except for `ssm_out` (see the delta-net section).
//! * `s_n` is a ±1 vector that depends only on the width `n`
//!   (`prism.hadamard.sign_values`, concatenated in `sign_widths` order
//!   `[5120, 6144, 17408]`).
//! * `H` applies the normalised Walsh–Hadamard transform independently to
//!   each consecutive block of 1024 elements (`block_size`):
//!   `H[r][c] = (-1)^popcount(r & c) / 32`. It is symmetric and its own inverse.
//!
//! Folded weights (401): `output.weight` and, per layer, `attn_q/k/v`,
//! `attn_output`, `attn_qkv`, `attn_gate`, `ssm_out`, `ffn_gate/up/down`.
//! `ssm_alpha` / `ssm_beta` are **not** folded. Weights that read the same
//! activation share one transform (e.g. `ffn_gate` and `ffn_up`).
//!
//! The embedding table is folded the other way round
//! (`inverse_weight_names`): its rows are latent and the lookup result is
//! un-rotated, signs *after* the transform:
//!
//! ```text
//! embed(tok) = s_5120 ⊙ H( token_embd[tok] )
//! ```
//!
//! # Forward pass
//!
//! ```text
//! x = embed(tokens)                                   [T][5120]
//! for il in 0..64:
//!     h  = rms_norm_5120(x; blk.il.attn_norm)
//!     x  = x + mixer_il(h)                            attention or delta net
//!     h  = rms_norm_5120(x; blk.il.post_attention_norm)
//!     x  = x + ffn_down( silu(ffn_gate(h)) ⊙ ffn_up(h) )
//! x = rms_norm_5120(x; output_norm)
//! logits = output(x[last])                            [248320]
//! ```
//!
//! No BOS token is prepended (`add_bos_token = false`).
//!
//! ## Full-attention mixer (`il % 4 == 3`)
//!
//! ```text
//! qg = attn_q(h)                 [T][24][512]   per head: [query(256) | gate(256)]
//! q  = rms_norm_256(query; attn_q_norm)          [T][24][256]
//! k  = rms_norm_256(attn_k(h); attn_k_norm)      [T][4][256]
//! v  = attn_v(h)                                 [T][4][256]
//! q, k = rope(q, p), rope(k, p)                  per head, position p
//! append k, v to the layer's KV cache
//! for each token t, head hh (kv head g = hh / 6):
//!     w_j = softmax_j( <q[t][hh], K[j][g]> / sqrt(256) )   over j = 0..=p   (causal)
//!     o[t][hh] = sum_j w_j V[j][g]
//! o = o ⊙ sigmoid(gate)                          [T][6144]
//! mixer = attn_output(o)                         [T][5120]
//! ```
//!
//! **RoPE.** For pair index `i` in `0..32`: `θ_i = p · 1e7^(-2i/64)`; rotate
//! the pair `(x[i], x[i + 32])`:
//! `x[i]' = x[i] cos θ_i − x[i+32] sin θ_i`,
//! `x[i+32]' = x[i] sin θ_i + x[i+32] cos θ_i`. Head dims 64..256 are not
//! rotated. (llama.cpp runs this as "IMROPE" with 4 position ids
//! `[p, p, p, 0]`; with sections `[11, 11, 10, 0]` covering all 32 pairs
//! every pair gets angle base `p`, so it equals the above. ggml computes
//! `θ_i` by repeated f32 multiplication by `powf(1e7, -2/64)`, as does
//! [`ops::rope_table`].)
//!
//! ## Gated-delta-net mixer (all other layers)
//!
//! ```text
//! qkv = attn_qkv(h)              [T][10240]     channels: [q 2048 | k 2048 | v 6144]
//! z   = attn_gate(h)             [T][6144]      = [T][48][128]
//! β   = ssm_beta(h)              [T][48]        (raw; sigmoid applied below)
//! α   = ssm_alpha(h)             [T][48]        (raw)
//!
//! # causal depthwise conv, kernel 4, per channel c, over the token axis
//! win_c = [ conv_state_c (3 values) | qkv[0..T][c] ]
//! y[t][c] = silu( sum_{i<4} win_c[t + i] · ssm_conv1d[c][i] )
//! conv_state_c ← last 3 values of win_c          (raw qkv, pre-conv)
//!
//! q = y[..][   0.. 2048]  as [T][16][128];  q ← q / max(‖q‖₂, 1e-6)  per head
//! k = y[..][2048.. 4096]  as [T][16][128];  k ← k / max(‖k‖₂, 1e-6)  per head
//! v = y[..][4096..10240]  as [T][48][128]
//!
//! for each value head hv in 0..48 (key/query head hk = hv mod 16), for t in order:
//!     b = sigmoid(β[t][hv])
//!     g = ssm_a[hv] · softplus(α[t][hv] + ssm_dt.bias[hv])        (g ≤ 0)
//!     S ← S · exp(g)                              S is 128×128, S[j][i]
//!     δ_j = (v[t][hv][j] − sum_i S[j][i] k[t][hk][i]) · b
//!     S[j][i] ← S[j][i] + δ_j · k[t][hk][i]
//!     o[t][hv][j] = (sum_i S[j][i] q[t][hk][i]) / sqrt(128)
//!
//! o = rms_norm_128(o; ssm_norm) ⊙ silu(z)         [T][48][128]
//! mixer = ssm_out(o)                              [T][5120]
//! ```
//!
//! `ssm_conv1d.weight` has GGUF dims `[4, 10240]`: tap `i` of channel `c` is
//! element `c * 4 + i`; tap 3 multiplies the current token. `ssm_a` already
//! holds `−exp(A_log)`.
//!
//! **`ssm_out` input order** (`prism.hadamard.gdn_v_grouped = true`). `o` is
//! in *tiled* head order (value head `hv = hk + 16 r`, `r` in `0..3`). Before
//! the sign/Hadamard fold of `ssm_out`, heads are permuted to *grouped*
//! order: the head at tiled index `hk + 16 r` moves to index `r + 3 hk`
//! (each head's 128 values stay together).
//!
//! # State ([`CpuState`])
//!
//! * `n_past`: tokens seen so far.
//! * per attention layer: `k`, `v` — `[n_past][4][256]` each (K is stored
//!   post-norm, post-RoPE).
//! * per delta-net layer: `conv` — `[10240][3]` (`conv[c * 3 + i]`, oldest
//!   first, zero-initialised); `s` — `[48][128][128]`, `s[(hv * 128 + j) * 128 + i]
//!   = S_hv[j][i]` with `j` the value index and `i` the key index, zero-initialised.
//!   These are the layouts llama.cpp uses for its recurrent-state rows
//!   (`n_embd_r = 30720`, `n_embd_s = 786432`).
//!
//! Evaluating tokens one at a time, in chunks, or as one batch gives the
//! same result up to float rounding.
//!
//! # Trace points
//!
//! [`CpuModel::eval_traced`] hands every checkpoint to a callback as
//! `(layer, name, n_tokens, data)` with `data` laid out `[T][width]`. Names
//! follow llama.cpp's `cb()` names where one exists. In execution order:
//!
//! | scope | name | width | notes |
//! |---|---|---|---|
//! | model | `input_embed` | 5120 | |
//! | layer | `attn_norm` | 5120 | mixer input |
//! | attn | `Qcur_full` | 12288 | raw `attn_q` output |
//! | attn | `Qcur_normed`, `Kcur_normed` | 6144, 1024 | after RMS norm, before RoPE |
//! | attn | `Qcur`, `Kcur`, `Vcur` | 6144, 1024, 1024 | after RoPE (what the cache stores) |
//! | attn | `attn_pregate`, `attn_gated` | 6144 | softmax output; after the sigmoid gate |
//! | attn | `attn_output` | 5120 | mixer output |
//! | gdn | `linear_attn_qkv_mixed`, `z`, `beta`, `alpha` | 10240, 6144, 48, 48 | raw projections |
//! | gdn | `conv_output_raw`, `conv_output_silu` | 10240 | |
//! | gdn | `q_conv_predelta`, `k_conv_predelta`, `v_conv_predelta` | 2048, 2048, 6144 | q, k after L2 norm |
//! | gdn | `gdn_output` | 6144 | delta-rule output `o`, tiled head order |
//! | gdn | `final_output` | 6144 | after gated norm, tiled head order |
//! | gdn | `linear_attn_out` | 5120 | mixer output |
//! | layer | `attn_residual`, `attn_post_norm` | 5120 | |
//! | layer | `ffn_swiglu`, `ffn_out` | 17408, 5120 | |
//! | layer | `l_out` | 5120 | layer output |
//! | model | `result_norm` | 5120 | all tokens |
//! | model | `result_output` | 248320 | last token only (`n_tokens = 1`) |
//!
//! # Numerics
//!
//! [`Numerics::Exact`] (the default, and the oracle) does all of the above
//! in f32.
//!
//! The reference llama.cpp **CPU** backend is not exact: it quantises the
//! activation vector to Q8_0 (8-bit, one f16 scale per 32 values) in front of
//! every PTQ1_0 mat-vec, rounds it to bf16 in front of the BF16
//! `ssm_alpha`/`ssm_beta` mat-vecs, and keeps the KV cache in f16.
//! [`Numerics::GgmlCpu`] reproduces those three steps. It reproduces the
//! *kind and size* of the reference's noise but not its exact realisation:
//! rounding makes the network chaotic at the 1e-2 level (changing only the
//! tie-breaking rule of the Q8_0 rounding moves top-token logprobs by
//! ~0.01), so two implementations agree with each other — and with the
//! reference server — only to about 1e-2 in logprob for confident tokens
//! (more in the tail) unless they are bit-identical in every float op.
//!
//! # The device forward pass
//!
//! [`GpuModel`] ([`gpu`]) runs the same math through the op-level
//! [`decodrs_gpu::Backend`] trait: weights packed on the device, an f16 KV
//! cache for a fixed context, recurrent state with device-side snapshots,
//! and the [`decodrs_api::Forward`] interface an engine drives. It is checked
//! against [`CpuModel`] checkpoint by checkpoint (`tests/gpu_synthetic.rs`
//! in plain `cargo test`, `tests/gpu_reference.rs` on the real model).
//!
//! # Draft head
//!
//! `blk.64` guesses the token after the one about to be evaluated, from the
//! trunk's last hidden state and that token ([`mtp`]: the math and the CPU
//! reference [`CpuMtp`]). [`GpuModel`] runs it on the device and evaluates
//! `[token, guess]` in one pass, bit-identically to two one-token passes
//! (`gpu/draft.rs`, [`decodrs_api::Forward::draft`]): the same output at
//! about 1.3 times the decode speed.
//!
//! # Performance
//!
//! Ternary weights are used packed straight from the mmap (resident memory
//! ≈ the 5.9 GB of trunk weights, shared file pages; a [`CpuState`] is
//! ~150 MB plus 131 KB per cached token); each mat-vec decodes a 128-trit
//! block once and dots it against every token's activation block, parallel
//! over output rows with rayon. On a 16-core / 32-thread Ryzen 5950X: ~0.6 s
//! for a single token, ~3 s for a 17-token batch, ~50 s for a 217-token batch
//! (batches cost ~0.2 s per token). This is a reference, not an inference
//! engine. `GpuModel` on an RTX 3080: ~70 tokens/s decoding (~90 with the
//! draft head), ~740 tokens/s for a 2000-token prompt (`cargo run --release
//! -p decodrs-model --example gpu_eval -- MODEL.gguf`).

// `chunks_exact(N)` + `zip` reads better here than `as_chunks::<N>().0.iter()`.
#![allow(clippy::chunks_exact_to_as_chunks)]

pub mod cpu;
pub mod gpu;
pub mod hparams;
pub mod inkling;
pub mod mtp;
pub mod mtp_spec;
pub mod media;
pub mod ops;
pub mod pair;
pub mod qwen3;
pub mod qwen4;
pub mod vision;

pub use cpu::{CpuModel, CpuState, LayerState, Numerics, TraceItem};
pub use gpu::batch::{Batch, BatchEntry, BatchLayout, BatchOptions};
pub use gpu::{mem_plan, mem_plan_with, GpuModel, GpuOptions, LoadReport, MemPlan, Profile};
pub use hparams::{architecture, Hadamard, Hparams, ModelError, ModelHparams};
pub use inkling::{InklingForward, InklingModel};
pub use mtp::{CpuMtp, MtpState};
pub use mtp_spec::MtpSpec;
pub use media::{MediaForward, MediaTokens};
pub use pair::DraftPair;
pub use qwen4::{Qwen4Forward, Qwen4Model};
