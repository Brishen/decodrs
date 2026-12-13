# Gemma 4 26B A4B QAT Port, Memory Placement Guide, and RTX 5060 Ti (`sm_120`) Rebuild Guide

This document records the `decodrs` port of **Unsloth Gemma 4 26B A4B QAT** (`unsloth/gemma-4-26B-A4B-it-qat-GGUF`, file `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf`, 13.26 GiB), custom native 32×64 `Q4_0` PTX kernels, measured head-to-head benchmarks against `llama.cpp`, a data-backed CPU vs GPU memory placement guide, and a complete guide for rebuilding and tuning these kernels on an **RTX 5060 Ti 16 GB (`sm_120`, Blackwell)** or other RTX 40/50-series GPUs.

> **Measurement vs. projection note:** All benchmark numbers labeled **measured** were recorded on an **RTX 3080 10 GB (`sm_86`, 68 SMs, 675 GB/s measured ceiling)** + **Ryzen 9 5950X (16 cores / 32 threads, DDR4, PCIe Gen4 x16)** on 2026-12-13. RTX 5060 Ti 16 GB figures in Section 6 are clearly labeled as **architectural bandwidth ceilings / projections** until measured directly on `sm_120` hardware.

---

## 1. Model & GGUF Anatomy

Inspecting `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` reveals several architectural traits that directly dictate both kernel design and VRAM placement:

| Property | Value | Implication |
|---|---|---|
| Architecture | `gemma4` sparse MoE | 30 layers, `n_embd = 2816`, `n_vocab = 262144` |
| Experts | 128 experts, top-8 active (`n_ff_exp = 704`) | 3.345 MiB/expert (gate_up + down); 12.85 GiB total MoE |
| Shared dense MLP | `n_ff = 2112` on every layer | Runs in parallel with routed MoE on every token |
| Attention | 25 SWA (`hd=256, n_kv=8, n_swa=1024`) + 5 Full (`[5,11,17,23,29]`, `hd=512, n_kv=2`, `V=K`) | Compacting SWA KV to `1024 + slack` cuts KV VRAM by 63% at 4K ctx and >4.5 GiB at 28K ctx |
| Tied embeddings | `token_embd.weight` = `lm_head` (`262144 × 2816`) | **415 MB read every single token** — never offload to CPU |
| Weight quantisation | **100% of matrices (266 tensors, 13.213 GiB) are pure `Q4_0`** | Plus 40 MiB F32 router weights (`[2816, 128]`) and 3 MiB F32 norms/scales |
| Matrix alignment | Every matrix has `rows % 32 == 0` AND `cols % 64 == 0` | `704` and `2112` are **not** divisible by 128 (`decodrs`'s existing 32×128 `QMat` would pad), so a native 32×64 `Q4_0` cell gives **0% padding** |

### Active Weight Bytes per Generated Token (Single Stream)

| Component | Bytes / token | Share of total |
|---|---:|---:|
| Attention (`wqkv`, `wo`) across 30 layers | 0.654 GB | 29.8% |
| Shared dense MLP (`ffn_gate`, `ffn_up`, `ffn_down`) across 30 layers | 0.281 GB | 12.8% |
| F32 routers (`gate_inp`) across 30 layers | 0.043 GB | 2.0% |
| Tied `lm_head` (`token_embd.weight`, `262144 × 2816`) | 0.415 GB | 18.9% |
| **Subtotal: Non-expert GPU-resident weights** | **1.393 GB** | **63.5%** |
| Routed MoE experts (30 layers × 8 active × 3.345 MB) | 0.803 GB | 36.5% |
| **Total active weights read per single-stream token** | **2.196 GB** | **100.0%** |

---

## 2. Custom Native 32×64 `Q4_0` PTX Kernels

All new kernels live in [`crates/decodrs-gpu/kernels/q40_gemma.ptx`](../crates/decodrs-gpu/kernels/q40_gemma.ptx) and [`crates/decodrs-gpu/kernels/gemma4_moe.ptx`](../crates/decodrs-gpu/kernels/gemma4_moe.ptx), paired with Gemma 4 512-dim attention and glue kernels (`attn_g512.ptx`, `attn_mma512.ptx`, `gemma_fused.ptx`).

### Cell Layout & Arithmetic
Each 32-row × 64-column cell occupies exactly **1,152 bytes** (zero padding on every Gemma 4 26B A4B tensor):
- `[0..512)`: plane 0 (cols 0..31), lane `L` at `+L*16` (4× `u32` loaded with one coalesced `ld.global.nc.v4.u32`)
- `[512..1024)`: plane 1 (cols 32..63), lane `L` at `+L*16`
- `[1024..1152)`: f16 scales, lane `L` at `+L*4` (`d0_f16 | (d1_f16 << 16)`)

Instead of subtracting the Q4_0 nibble bias (`-8`) per nibble, the dot product uses the exact integer identity:

$$\sum_{k=0}^{31} (q_k - 8) x_k = \sum_{k=0}^{31} q_k x_k - 8 \sum_{k=0}^{31} x_k$$

This runs raw unsigned nibbles directly through `dp4a.u32.s32` and subtracts `8 * sum(x_q)` once per 32-weight block, eliminating 24 ALU instructions per block while staying bit-identical.

### Kernel Resource Usage & Micro-Benchmarks (RTX 3080, 675 GB/s ceiling)

Every kernel passes [`crates/decodrs-gpu/tests/gemma4_q40.rs`](../crates/decodrs-gpu/tests/gemma4_q40.rs) against `CpuBackend` and [`crates/decodrs-gpu/tests/resources.rs`](../crates/decodrs-gpu/tests/resources.rs) with **0 stack, 0 spills**:

| Kernel | Regs | Shared (B) | Representative Shape | Time (µs) | Eff. BW (GB/s) | % Ceiling |
|---|---:|---:|---|---:|---:|---:|
| `q40_mv_r1` | 42 | 1,792 | `lm_head 262144×2816` (`n=1`) | 585.6 | 709.1 | 105.1% |
| `q40_mv_r1` | 42 | 1,792 | fused `qkv_swa 8192×2816` (`n=1`) | 21.6 | 601.0 | 89.0% |
| `q40_mv_r1` | 42 | 1,792 | `attn_o_full 2816×8192` (`n=1`) | 21.9 | 592.7 | 87.8% |
| `q40_mv_r1` | 42 | 1,792 | `moe8_down 8×(2816×704)` (`n=1`) | 16.3 | 546.0 | 80.9% |
| `q40_mv_geglu_r1` | 40 | 2,816 | `moe8_geglu 8×(1408×2816)` (`n=1`) | 28.8 | 619.4 | 91.8% |
| `q40_mv_batch` (tuned) | ≤64 | 12,288 | `attn_q 4096×2816` (**`n=9`**, `--parallel 9`) | **18.3** | 354.1 *(3.19 TB/s virtual)* | 1 pass! |
| `q40_mv_geglu_exp_batch` | 56 | 8,256 | grouped MoE `64×8` prefill | **256.7** | 556.0 *(4.45 TB/s virtual)* | 82.4% |
| `q40_mv_exp_batch` | 40 | 4,160 | grouped MoE down `64×8` prefill | **138.5** | 515.0 *(4.12 TB/s virtual)* | 76.3% |
| Pinned PCIe H2D DMA | — | — | 1 expert (`3.35 MB`) over PCIe Gen4 x16 | 143.0 | 23.4 | Gen4 x16 |

### Kernel Tuning Ledger (`kloop.py`)

Recorded with `.claude/skills/gguf-port/scripts/kloop.py` (3 reps, 2% noise band):

| Match | Verdict | Sum (µs) | vs Best | Change |
|---|---|---:|---:|---|
| `q40_batch` | `BASE` | 256.58 | — | 8-token tiles, global `xq` reads (`n=9` needed 2 passes: 60.5 µs) |
| `q40_batch` | `KEEP` | 237.72 | -7.4% | 12-token tiles + cooperative shared-memory `xq` staging |
| `q40_batch` | `KEEP` | **111.48** | **-53.1%** | Branchless `v4.u32` smem staging + 8 warps/CTA (`n=9`: **60.5 → 18.3 µs, 3.3× faster**) |
| `q40_decode` | `BASE` | 705.99 | — | Native 32×64 `dp4a` baseline |
| `q40_decode` | `NOISE` | 705.67 | -0.0% | Extend Split-K to `tiles<=96` (reverted; `ffn_down_sh` dropped 6.38→5.83 µs but dominated by `lm_head`) |
| `q40_exp_batch` | `BASE` | 553.93 | — | 8-token grouped MoE kernels with global `xq` reads |
| `q40_exp_batch` | `KEEP` | **395.18** | **-28.7%** | Branchless `v4.u32` smem `xq` staging reused across both gate & up |

---

## 3. End-to-End Benchmarks: `decodrs` vs `llama.cpp` (RTX 3080 10 GB)

Measured with `.claude/skills/gguf-port/scripts/bench_openai.py` (`--text bench/prompt.md --sizes 64,2048 --gen 200 --runs 3 --salt g4final`, `-c 4096 --reasoning off`, OpenAI SSE streaming timed from client):

| Server / Mode | Total VRAM | Decode @ 92 tok | Decode @ 2076 tok | Prefill @ 92 / 2076 tok | vs `llama -ncmoe 13` (decode) |
|---|---:|---:|---:|---:|---:|
| `llama-server -ngl 99 -ncmoe 12 -ctk q8_0 -ctv q8_0` | >10 GiB | **OOM** | **OOM** | — | fails 315 MiB compute buffer alloc |
| `llama-server -ngl 99 -ncmoe 13 -fa on -t 16` | ~9.1 GiB | 59.4 tok/s | 58.2 tok/s | 191.6 / 719.4 tok/s | 1.00× / 1.00× |
| `llama-server -ngl 99 -ncmoe 13 -ctk q8_0 -ctv q8_0` + MTP (`n_max=1`) | ~9.3 GiB | 70.1 tok/s | 64.7 tok/s | 197.8 / 763.0 tok/s | 1.18× / 1.11× |
| `decodrs` (`hybrid` unprofiled, first correct) | 8.22 GiB | 37.1 tok/s | 36.1 tok/s | 92.4 / 85.6 tok/s | 0.62× / 0.62× |
| **`decodrs` (`paged_opt=74`, no drafting)** | **8.53 GiB** | **81.2 tok/s** | **75.4 tok/s** | **444.8 / 523.1 tok/s** | **1.37× / 1.30×** *(+16% vs llama+MTP)* |
| **`decodrs` (`paged_opt=64`, 8 GB VRAM budget)** | **7.59 GiB** | **77.0 tok/s** | **70.3 tok/s** | **343.7 / 410.7 tok/s** | **1.30× / 1.21×** *(beats 10 GB llama+MTP)* |

*Note on long prefill:* On diverse 2K-token prompts (`bench/prompt.md`), each 256-token prefill chunk touches ~122/128 unique experts (~48 misses × 30 layers × 3.35 MB ≈ 4.8 GB over PCIe), yielding **523.1 tok/s** on `paged_opt=74`; on lower-entropy prompts where fewer unique experts fire per chunk, prefill reaches **880–891 tok/s**.

---

## 4. CPU vs GPU Memory Placement Guide (Data-Backed)

### `llama-bench` Offload Sweep (RTX 3080 10 GB + Ryzen 9 5950X, `-fa 1 -p 256 -n 64`)

| `llama-bench` Config | Prefill (tok/s) | Decode (tok/s) | Takeaway |
|---|---:|---:|---|
| `-ngl 17` (whole-layer offload) | 496.9 | **35.32** | Never offload attention + shared MLP to CPU |
| `-ngl 99 -ncmoe 30 -t 16` | 284.5 | **34.41** | All 30 MoE layers on DDR4 CPU |
| `-ngl 99 -ncmoe 16 -t 16` | 507.4 | **55.22** | Linear scaling as MoE layers move to GPU |
| `-ngl 99 -ncmoe 14 -t 16` | 554.8 | **61.54** | |
| `-ngl 99 -ncmoe 13 -t 8` | — | **59.23** | Under-utilizes 16-core 5950X |
| `-ngl 99 -ncmoe 13 -t 16` | 582.1 | **64.64** | Physical core count is optimal |
| `-ngl 99 -ncmoe 13 -t 24` | — | **63.35** | SMT oversubscription hurts slightly |
| `-ngl 99 -ncmoe 13` (late 13 layers via `-ot`) | — | **64.45** | Early vs. late layer choice is within noise (~0.3%) |
| `-ngl 99 -ncmoe 12 -t 16` (tightest in `llama-bench`) | 615.4 | **68.10** | `-ncmoe 11` OOMs; `llama-server -c 4096` needs `-ncmoe 13` |
| `-ngl 99 -ncmoe 12 -ot token_embd\.weight=CPU` | — | **36.87** | **-46% crash!** Never offload tied `token_embd`/`lm_head` |

### Five Golden Placement Rules for Gemma 4 26B A4B

1. **Always pin `token_embd.weight` (tied `lm_head`) on GPU.** At 415 MB/token, putting it on CPU immediately costs 46% of decode speed.
2. **Always pin all 30 attention blocks, shared dense MLPs, routers, and norms on GPU** (~1.39 GiB total). Whole-layer `-ngl` offloading cuts speed in half.
3. **Compact SWA KV caches.** 25/30 layers only ever attend to the last 1,024 tokens (`n_swa = 1024`). Compacting them shrinks 4K-context KV from 0.86 GiB to 0.32 GiB, and saves >4.5 GiB at 27.6K context.
4. **When 13.26 GiB doesn't fit in VRAM (8–12 GB GPUs), prefer dynamic LRU paged experts (`paged_opt`) over static layer-wise `-ncmoe`.**
   - Profiling 276,000 routing events shows strong Zipfian skew: top-64 experts per layer account for **78.3%–94.5%** of all activations, with Layer 1 most uniform (`eff_exp = 96.7`) and Layer 4 most concentrated (`eff_exp = 50.0`).
   - Static `-ncmoe 13` guarantees **43% CPU execution** (~350 MB/tok on DDR4).
   - Entropy-weighted LRU paging (`paged_opt=74`, 8.21 GiB weights; slots per layer from 60 on Layer 4 up to 103 on Layer 1) achieves **95.4% GPU hit rate**, moving only ~11 missed experts (~37 MB/tok at 23.4 GB/s pinned PCIe Gen4 x16 DMA overlapped on a non-blocking side stream with the GPU shared MLP).
   - Even `paged_opt=64` (7.59 GiB total VRAM — fits 8 GB GPUs) achieves ~93% hit rate and **77.0 tok/s** decode.
5. **When 13.26 GiB DOES fit in VRAM (16 GB+ GPUs like RTX 5060 Ti 16 GB):** use `DECODRS_GEMMA4_MODE=resident` (or `llama.cpp --gpu-layers all`) with quantized/compacted KV cache so zero weights ever cross PCIe.

---

## 5. RTX 5060 Ti 16 GB (`sm_120`, Blackwell) Analysis & Rebuild Guide

### Hardware Comparison: RTX 3080 10 GB vs RTX 5060 Ti 16 GB

| Spec | RTX 3080 10 GB (`sm_86`, measured) | RTX 5060 Ti 16 GB (`sm_120`, Blackwell) |
|---|---|---|
| VRAM | 10 GB GDDR6X (offload required) | **16 GB GDDR7** (all 13.26 GiB weights fit!) |
| Memory bandwidth | 760 GB/s spec / **675 GB/s measured** | **448 GB/s** spec (~390–420 GB/s expected practical) |
| Streaming Multiprocessors | 68 SMs | **36 SMs** |
| Single-stream theoretical ceiling (`2.196 GB/tok`) | 308 tok/s *(if resident)* | **~204 tok/s** spec / **~180–190 tok/s** practical |
| `--parallel 9` aggregate ceiling (`~0.7–0.8 GB/tok` eff.) | — | **~560–640 tok/s** (no MTP) / **~650–800+ tok/s** (with MTP) |

### Why ~450 tok/s on `llama.cpp --parallel 9` + MTP Is Already Strong (and Why Basalt Hit ~100 tok/s)

On an RTX 5060 Ti 16 GB (448 GB/s GDDR7):
- At `--parallel 9`, the **1.39 GB** of dense attention + shared MLP + `lm_head` weights amortize 9× down to **~0.155 GB/tok**, while Zipfian expert overlap reduces unique routed expert loads across the 9 concurrent slots to roughly **~0.55–0.65 GB/tok**.
- Total effective memory traffic is **~0.7–0.8 GB per generated token**, putting the raw GDDR7 ceiling around **~560–640 tok/s** before MTP (and higher with MTP acceptance, offset by 27.6K KV cache reads and verification width).
- Getting **~450 tok/s** in `llama.cpp` therefore represents **~65–75% of hardware memory bandwidth efficiency**.
- Engines without batched `Q4_0` MoE/dense weight reuse across `--parallel 9` and MTP drafting (such as Basalt's ~100 tok/s) remain bottlenecked near single-stream weight reads (~2.2 GB/tok).

### VRAM Budget on RTX 5060 Ti 16 GB (`resident` mode)

| Component | VRAM |
|---|---:|
| All 30 layers + tied `token_embd` + routers (`resident`) | **13.26 GiB** |
| Compacted SWA KV (`f16`, 25 SWA @ 1,280 rows + 5 Full @ 4,096 rows) | **0.32 GiB** |
| Compacted SWA KV (`f16`, 25 SWA @ 1,280 rows + 5 Full @ 27,648 rows) | **0.80 GiB** |
| Activation scratch (`max_batch = 256`) + CUDA context | **~0.35 GiB** |
| **Total (`resident`, 27.6K context, f16 KV!)** | **~14.4 GiB / 16.0 GiB** |

*(With SWA compaction, even unquantised `f16` KV at 27,648 context fits comfortably inside 16 GB VRAM alongside 100% resident weights!)*

### Step-by-Step: Rebuilding & Tuning Kernels on an RTX 5060 Ti 16 GB (`sm_120`)

`crates/decodrs-gpu/build.rs` now honors **`DECODRS_CUDA_ARCH`** (default `sm_86`). You need CUDA Toolkit 12.8+ (for `ptxas -arch=sm_120`), or you can use driver PTX JIT with `PTXAS=none`.

```bash
# 1. Clone and check out this branch
git clone https://github.com/lingster/decodrs.git && cd decodrs
git checkout port/gemma4-26b-a4b

# 2. Download the Unsloth Gemma 4 26B A4B QAT GGUF (13.26 GiB)
mkdir -p models/gemma-4-26B-A4B-it-qat
curl -fL -C - -o models/gemma-4-26B-A4B-it-qat/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
  https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF/resolve/main/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf

# 3. Build native sm_120 SASS kernels (CUDA 12.8+ ptxas):
DECODRS_CUDA_ARCH=sm_120 PTXAS=$(which ptxas) \
  cargo build --release -p decodrs-server -p decodrs-gpu --examples

# (Fallback if your toolkit ptxas is older than 12.8: driver JITs PTX directly to sm_120)
# PTXAS=none cargo build --release -p decodrs-server -p decodrs-gpu --examples

# 4. Run correctness + register/shared-memory gates on your 5060 Ti:
DECODRS_CUDA_ARCH=sm_120 cargo test --release -p decodrs-gpu --test gemma4_q40 --test resources

# 5. Measure your 5060 Ti's true GDDR7 memory bandwidth ceiling and Q4_0 kernel GB/s:
DECODRS_CUDA_ARCH=sm_120 cargo run --release -p decodrs-gpu --example bench -- ceiling
DECODRS_CUDA_ARCH=sm_120 cargo run --release -p decodrs-gpu --example bench_gemma4_q40

# 6. Serve Gemma 4 26B A4B in 100% resident VRAM mode (auto-selected when >=15.5 GB free):
DECODRS_GEMMA4_MODE=resident ./target/release/decodrs-server \
  -m models/gemma-4-26B-A4B-it-qat/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
  -c 27648 --reasoning off --port 8080

# 7. Benchmark head-to-head against llama-server on the exact same prompts:
python3 .claude/skills/gguf-port/scripts/bench_openai.py run http://127.0.0.1:8080 \
  --text bench/prompt.md --label decodrs_5060ti_resident --out target/port/ours_5060ti.json \
  --sizes 64,2048,8192 --gen 200 --runs 3 --salt g4_5060ti
```

### What to Tune Specifically for RTX 5060 Ti (`sm_120`, 36 SMs)

If you want to tune `q40_gemma.ptx` and `src/nv/gemma4.rs` for the 5060 Ti's **36 SMs** (vs. RTX 3080's 68 SMs) and submit a PR:

1. **Warp/CTA heuristics (`crates/decodrs-gpu/src/nv/gemma4.rs`):**
   - Look at `q40_mv_r1` / `q40_mv_geglu_r1` (`tiles * np >= 136` was tuned for `2 × 68 SMs`) and `q40_mv_batch` (`tiles * grid_y < 256`).
   - On 36 SMs, `2 × sm_count = 72` instead of `136`. Switching the threshold to `2 * self.info.sm_count as usize` and testing `warps = 2, 4, 8` with `kloop.py` may eliminate wave-tail stalls on `2816`-row matrices (`88 tiles / 36 SMs = 2.44 waves` -> `ks = 2` gives `176 / 36 = 4.89 waves`, 98% SM fill!).
2. **Use `kloop.py` for 1-change-per-turn tuning:**
   ```bash
   python3 .claude/skills/gguf-port/scripts/kloop.py \
     --ledger target/kloop-5060ti \
     --name "your hypothesis" \
     --match q40_decode \
     --check 'DECODRS_CUDA_ARCH=sm_120 cargo test --release -p decodrs-gpu --test gemma4_q40 --test resources' \
     --bench 'DECODRS_CUDA_ARCH=sm_120 cargo run --release -p decodrs-gpu --example bench_gemma4_q40 -- --json {json}'
   ```
3. **Biggest open wins for beating `llama.cpp --parallel 9` (~450 tok/s) on 5060 Ti 16 GB:**
   - **Wire Gemma 4 into `decodrs-sched` (`-np 9` continuous batching):** `q40_mv_batch` (12-tok tiles, 18.3 µs at `n=9`) and `q40_mv_{exp,geglu_exp}_batch` are already written and verified; wiring `Gemma4Gpu` into multi-slot `decodrs-sched` unlocks full 9-way batched weight sharing end-to-end.
   - **Add MTP speculative drafting (`mtp-gemma-4-26B-A4B-it.gguf`, 241 MiB):** fits easily in the remaining ~1.6 GiB headroom on 16 GB cards and stacks multiplicatively on top of the custom `Q4_0` kernels.
   - **Blackwell native FP4 tensor cores (`sm_120`):** for non-GGUF workloads on 5060 Ti, Blackwell's native `m16n8k64` FP4 tensor cores (e.g., NVFP4 quants in vLLM/SGLang/TensorRT-LLM, or a future `sm_120` NVFP4 port in `decodrs`) are the main hardware path beyond `Q4_0` DP4A kernels at high batch sizes.
