# decodrs - probably the fastest inference engine in town!

Rust inference server (OpenAI-compatible) for GGUF models on NVIDIA cards, with hand-written PTX kernels and no CUDA runtime libraries.

You point it at a model file, and it serves `/v1/chat/completions` to any OpenAI client (opencode,
the OpenAI SDKs, curl). It is built for speed on consumer cards: on one RTX 3090 it decodes
Qwen4-35B-A3B at about 155 tokens per second where llama.cpp reaches 110, and at up to 258 with
speculative drafting ([Measured speed](#measured-speed)).

What to know before you start:

- **It runs a fixed list of models**, not any GGUF: each architecture has its own forward pass and
  kernels. The list is under [Serve a model](#serve-a-model); adding one is a port
  ([Customise for your GPU/model](#customise-for-your-gpumodel)).
- **It targets Linux and NVIDIA RTX 30-series cards** (RTX 3060 / 3080 / 3090). Other cards are not yet ported since I don't have access - but PRs welcome, see below for how to generate your own custom kernels for the gguf/gpu you have!
- **Reading order:** Installation to get a model serving, then Measured speed for what to expect.
  [The gory details](#the-gory-details), Further reading and the Development notes are for people
  working on the engine.

Terms used below: **GGUF** is llama.cpp's model file format. **PTX** is NVIDIA's GPU assembly
language, which the kernels (the GPU routines) are written in. **`sm_86`** is NVIDIA's name for the
RTX 30-series architecture. **Prefill** is reading the prompt and **decode** is generating the
answer, both in tokens per second. **Drafting** (MTP, DFlash2) guesses several tokens ahead and
has the model check them in one pass, which is faster without changing the result.

## Installation

You need:

- Linux with an NVIDIA driver (`libcuda.so.1`) and an `sm_86` card (RTX 3060 / 3080 / 3090).
- Rust (stable).
- Optionally `ptxas`, the PTX assembler from NVIDIA's CUDA toolkit. With it, the kernels in
  `crates/decodrs-gpu/kernels/` are compiled to machine code at build time (`-arch=sm_86 -O3`).
  Without it, the driver compiles them when the server starts (same kernels; start-up was within a
  second of the `ptxas` build when checked, speed was not compared). The build looks for `ptxas`
  in `$PTXAS`, then `/opt/cuda/bin/ptxas`, then your `PATH`.

```bash
# 1. Rust (skip if `cargo --version` already works)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source "$HOME/.cargo/env"

# 2. Build with optimised (ptxas-assembled) kernels: about 40 s on a 32-thread machine
git clone https://github.com/lingster/decodrs.git && cd decodrs
PTXAS=/opt/cuda/bin/ptxas cargo build --release -p decodrs-server
export PATH="$PWD/target/release:$PATH"

# 3. Check the binary without a GPU or a model
decodrs-server --mock --port 8080

# 4. Serve a model you have downloaded ("Get a model" below); it loads in 3 to 80 s, then listens
decodrs-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -c 65536 --spec-type draft-mtp --port 8080

# 5. From a second terminal
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"decodrs","messages":[{"role":"user","content":"Hello"}]}'
```

Set `PTXAS` to wherever your CUDA toolkit put `ptxas` (`which ptxas`); `PTXAS=none` forces the
driver-JIT build. Stop the `--mock` server (Ctrl-C) before step 4: both use port 8080.
`--print-config` prints the effective settings as YAML. `--backend cpu` runs the slow CPU
reference, and the llama-server flags used by the original launch scripts are accepted.

### Get a model

The GGUFs come from Hugging Face (`pip install -U huggingface_hub` gives the `hf` command):

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF --include 'UD-IQ4_XS/*' --local-dir models             # 32 GB
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q4_K_XL.gguf --local-dir models      # 18 GB
hf download ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF --include 'Q2_0/*' --local-dir models  # 66 GB, two cards
```

Qwen3-0.6B has no GGUF in its repository: download `Qwen/Qwen3-0.6B` and convert it with llama.cpp's
`convert_hf_to_gguf.py <dir> --outtype q8_0` (or `bf16`). `hf download` keeps the repository's
folders (`models/UD-IQ4_XS/...`), so give `-m` the full path or run from the folder holding the files.
The Ternary-Bonsai-2-27B file is not on this list: its download location is not recorded here.

### Serve a model

One command per measured setup. Each row matches a row in the speed tables below. For split GGUFs,
pass the first shard. `-c` is the context size in tokens, `-np` the number of requests served at
once, and `--backend gpu2` uses two cards. Add `--port 8080` (the default) or another port.

| Model | Cards | Command |
|---|---|---|
| Qwen4-35B-A3B, built-in MTP (fastest at medium context) | 1x 3090 | `decodrs-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -c 65536 --spec-type draft-mtp --spec-draft-n-max 2` |
| Qwen4-35B-A3B + DFlash2 (fastest short-context coding) | 1x 3090 | `DECODRS_Q4_DFLASH=Qwen4-35B-A3B-Dflash2.gguf decodrs-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -c 65536` |
| Qwen4-35B-A3B, 200K context, `q4_0` KV | 1x 3090 | `decodrs-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -c 200704 -ctk q4_0 -ctv q4_0 --spec-type draft-mtp --spec-draft-n-max 2` |
| Qwen4-35B-A3B, 1M context, paged experts | 1x 3090 | `DECODRS_Q4_EXPERT_CACHE=160 decodrs-server -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -c 1048576 -ctk q4_0 -ctv q4_0 --placement replica` |
| Qwen4-35B-A3B NVFP4 + DFlash2, paged experts | 1x 16 GB | `DECODRS_Q4_EXPERT_CACHE=160 DECODRS_Q4_DFLASH=Qwen4-35B-A3B-Dflash2.gguf decodrs-server -m Qwen4-35B-A3B-NVFP4-00001-of-00002.gguf -c 32768` |
| Inkling-2-Mini, agentic (8 slots) | 1x 3090 | `decodrs-server -m Inkling-2-Mini-UD-Q4_K_XL.gguf -np 8 -c 65536` |
| Qwen3.8-Flash-Next, layers split | 2x 3090 | `decodrs-server -m Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf --backend gpu2 -np 4 -c 65536` |
| Ternary Bonsai 2 27B, MTP drafting | 1x 3080 / 3090 | `decodrs-server -m Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf -c 28672 --snapshots 4` |
| Ternary Bonsai 2 27B, a replica per card | 2x 3090 | `decodrs-server -m Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf --backend gpu2 -np 8 -c 32768` |
| Qwen3-0.6B, many short requests | 1x 3090 | `decodrs-server -m qwen3-0.6b-q8_0.gguf -np 64 -c 4096` |
| Qwen3.5-27B dense, K-quants (e.g. Gliese Q5_K_M), one slot | 1x 3090 | `DECODRS_PASS_REPLAY=1 decodrs-server -m Gliese-Qwen3.5-27B-Abliterated-Caption.Q5_K_M.gguf -c 32768` |
| Qwen3.5-27B dense, K-quants, drafted by its 0.8B sibling (fastest single request) | 2x 3090 | `DECODRS_PASS_REPLAY=1 decodrs-server -m Gliese-Qwen3.5-27B-Abliterated-Caption.Q5_K_M.gguf -md Gliese-Qwen3.5-0.8B-Abliterated-Caption.Q8_0.gguf -c 32768 --backend gpu2` |
| the same with image input (vision projector) | 2x 3090 | add `--mmproj Gliese-Qwen3.5-27B-Abliterated-Caption.mmproj-Q8_0.gguf` |
| Qwen3.5-27B dense, K-quants, 16 requests at once (most throughput) | 2x 3090 | `DECODRS_PASS_REPLAY=1 decodrs-server -m Gliese-Qwen3.5-27B-Abliterated-Caption.Q5_K_M.gguf -c 8192 -np 16 --backend gpu2 --placement replica` |
| Qwen3.5-27B dense, K-quants, with its own MTP head (e.g. VIGOR-27B Q5_K_M; drafts up to 8 per step) | 2x 3090 | `DECODRS_PASS_REPLAY=1 decodrs-server -m VIGOR-27B.Q5_K_M.gguf --mmproj VIGOR-27B.mmproj-bf16.gguf -c 32768 --backend gpu2` |
| Qwen3.5-27B dense, K-quants, layers and FFNs split, no draft model | 2x 3090 | `DECODRS_PASS_REPLAY=1 decodrs-server -m Gliese-Qwen3.5-27B-Abliterated-Caption.Q5_K_M.gguf -c 32768 --backend gpu2` |

The DFlash2 drafter and the NVFP4 weights are converted from their Hugging Face repositories first
(3 s and 2 minutes). The NVFP4 build reuses shard 2 of the UD-IQ4_XS GGUF through a symlink:

```bash
pip install torch safetensors numpy        # in a virtual environment
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir hf/dflash2
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir hf/nvfp4                               # 6.4 GB
python3 tools/convert_dflash2_gguf.py --hf-dir hf/dflash2 --out Qwen4-35B-A3B-Dflash2.gguf
python3 tools/convert_qwen4_nvfp4_gguf.py --hf-dir hf/nvfp4 \
  --meta-gguf Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ple-shard2 Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --out-dir .                      # writes 21 GB
```

All flags: [`docs/serving.md`](docs/serving.md). Running as a systemd service: [Run as a service](#run-as-a-service).

## Run as a service

`decodrs-server` takes its settings from flags (`--host`, `--port`, `-m/--model`, `-a/--alias`, `-c`,
`--backend`, `--parallel`, an optional `--api-key`, and more) or from a `config.yaml` in which every
option is a key of the same name; the command line, then the environment, win over the file. Minimal
`~/.config/decodrs/config.yaml`:

```yaml
host: 127.0.0.1
port: 8080
model: /models/model.gguf
alias: decodrs
ctx: 65536
backend: gpu2
parallel: 8
```

```bash
cargo build --release -p decodrs-server && install -Dm755 target/release/decodrs-server ~/.local/bin/decodrs-server
install -Dm644 contrib/decodrs.service ~/.config/systemd/user/decodrs.service && systemctl --user enable --now decodrs
```

Clients (opencode, the OpenAI SDKs, curl) use `http://127.0.0.1:8080/v1`; `contrib/opencode.example.json`
has the opencode entry. All options, the API key, a connection checklist and troubleshooting:
[`docs/serving.md`](docs/serving.md).

## Customise for your GPU/model
A model that is not in the table above does not load yet: it needs a forward pass for its
architecture and kernels for its weight formats. A coding agent can do that port with the
`gguf-port` skill in this repository. Open a coding agent such as Claude Code in the repository
and give it this prompt (tested with Claude Opus 5.5 and Gemini Neon; smarter models like Fable, or
open-weight models, should work but I've not tested them yet; PRs welcome!):

```
From this Hugging Face URL <insert model URL>, please use the skill /gguf-port and find the best quantised model to use with my NVIDIA GPU setup. Build optimised kernels, update the status tables below, then output the decodrs command line to start serving this model. Open a PR when ready.
```

If you already have the GGUF, run the skill directly: `/gguf-port path/to/model.gguf llama.cpp`
(or `vllm`).

### What the `gguf-port` skill does

The skill (`.claude/skills/gguf-port/`) walks the agent through a port in a fixed order, so every
step is checked against the one before it:

1. **Checks the machine**: your GPUs (model, VRAM, what is already running on them), the build
   tools, and whether llama.cpp or vLLM is installed. If one is missing, it asks before installing.
2. **Picks and inspects the GGUF**: the largest quantisation that fits your VRAM with room for a
   cache, the weight formats that need kernels, and a speed ceiling from memory bandwidth.
3. **Benchmarks the reference server** (llama.cpp or vLLM) and records its outputs as test fixtures.
4. **Builds the forward pass**, on the CPU first and then on the GPU with plain PTX kernels, each
   checked against the reference.
5. **Benchmarks decodrs** with the same script and compares speed and generated text.
6. **Tunes one kernel at a time**: test, measure, keep or revert, logged in a ledger.
7. **Reports** one table: reference, first correct version, tuned version, ceiling.

Prerequisites:

- An NVIDIA GPU and driver. `sm_86` cards (RTX 3060 / 3080 / 3090) are the tested path; later
  cards are untested and the skill says what to expect on them.
- Rust, and the CUDA toolkit's `ptxas` (see [Installation](#installation)).
- A reference server: llama.cpp built with CUDA (preferred, it runs the same GGUF) or vLLM. The
  skill offers to install one into a directory you choose.
- Python 3 (the skill's scripts use only the standard library) and the Hugging Face CLI (`hf`)
  if the model is given as a URL.
- Disk space for the GGUF, and time: a new architecture is hours of agent work, not minutes.

## Contribute to this repo
If you have a GPU other than a 3090/3080/3060, it would be great to get a PR and see what kind of performance you can get from your rig!

## The gory details
decodrs began as a from-scratch replacement for the `bonsai2` llama.cpp fork's
server path on an RTX 3080 and was first called bonsai-rs after that model. Models it runs:

- Ternary-Bonsai-2-27B (GGUF arch `qwen35`, PTQ1_0 ternary weights)
- Inkling-2-Mini (GGUF arch `inkling2_loop`, NVFP4 and Q8_0 weights)
- Qwen3-0.6B, 16-bit and Q8_0 (arch `qwen3`); see [`docs/qwen3-port.md`](docs/qwen3-port.md)
- Qwen3.8-Flash-Next, GSQ-RCO Q2_0 and Coder builds (arch `qwen4exp`; one copy split across two
  cards); see [`docs/qwen4exp-port.md`](docs/qwen4exp-port.md)
- Qwen4-35B-A3B, UD-IQ4_XS and native NVFP4 with built-in NextN/MTP (`--spec-type draft-mtp`),
  optional DFlash2 speculative decoding, and planar `q4_0` sparse QSA KV cache up to 1M context
  on one RTX 3090 (arch `qwen4exp`; one copy per card; see
  [`docs/qwen4-mtp-vs-sudoingx.md`](docs/qwen4-mtp-vs-sudoingx.md) and
  [`docs/qwen4-35b-accuracy.md`](docs/qwen4-35b-accuracy.md))

Crates (`crates/*`):
- `decodrs-api`    shared `Engine` and `Forward` traits
- `decodrs-gguf`   GGUF reader and host dequantisers
- `decodrs-tok`    byte-level BPE tokenizer, bit-exact with llama.cpp
- `decodrs-gpu`    thin GPU adapter trait, CPU oracle, and the NVIDIA `sm_86` backend (PTX kernels, driver API only)
- `decodrs-model`  forward passes for `qwen35`, `qwen3`, `qwen4exp` and `inkling2_loop` (CPU reference + GPU), MTP and DFlash2 drafting
- `decodrs-engine` single-request engine: prompt cache, sampling
- `decodrs-sched`  agentic serving: page allocator, prefix cache, batch scheduler
- `decodrs-chat`   chat template, tool-call/reasoning parsing
- `decodrs-server` OpenAI-compatible HTTP server

## Measured speed

### One request at a time

Tokens per second at prompts of about 90 / 2,000 / 8,200 tokens (`bench_openai.py`, 200 generated
tokens, timed from the client). The reference server is the llama.cpp build that runs the same
GGUF file. The change is decodrs against the reference at each prompt size.

| Model | GPU | Server | Decode tok/s | Change | Prefill tok/s | Change |
|---|---|---|---|---|---|---|
| Ternary Bonsai 2 27B (PTQ1_0) | RTX 3080 | reference: llama.cpp fork, MTP drafting | 91.2 / 89.4 / 85.5 | | 366-454 / 1107-1160 / 1131-1177 | |
| | | decodrs | 93.7 / 92.6 / 89.7 | +3% / +4% / +5% | 850 / 1262 / 1241 | +107% / +11% / +8% |
| Ternary Bonsai 2 27B (PTQ1_0) | RTX 3090 | reference: llama.cpp fork, MTP drafting | 95.8 / 91.7 / 87.5 | | 574 / 1193 / 1200 | |
| | | decodrs | 101.5 / 100.5 / 97.2 | +6% / +10% / +11% | 865 / 1288 / 1248 | +51% / +8% / +4% |
| | 2x RTX 3090, layers split | decodrs `--backend gpu2` (reference not measured) | 100.8 / 99.8 / 96.7 | | 881 / 2254 / 2290 | |
| Inkling-2-Mini (UD-Q4_K_XL) | RTX 3090 | reference: llama.cpp | 78.4 / 75.9 / 74.2 | | 373 / 1386 / 1558 | |
| | | decodrs | 118.6 / 115.6 / 113.6 | +51% / +52% / +53% | 1259 / 2050 / 1892 | +238% / +48% / +21% |
| Qwen3.8-Flash-Next (GSQ-RCO Q2_0) | 2x RTX 3090, layers split | reference: llama.cpp | 77.8 / 75.7 / 73.5 | | 531 / 1751 / 1983 | |
| | | decodrs | 104.2 / 102.5 / 102.8 | +34% / +35% / +40% | 1699 / 3239 / 2254 | +220% / +85% / +14% |
| Qwen3.8-Flash-Next Coder (256 experts) | 2x RTX 3090, layers split | reference: llama.cpp | 70.4 / 69.1 / 68.4 | | 368 / 1615 / 2029 | |
| | | decodrs | 87.7 / 85.3 / 86.3 | +25% / +23% / +26% | 1583 / 2908 / 2073 | +330% / +80% / +2% |
| Qwen4-35B-A3B (UD-IQ4_XS) | RTX 3090 | reference: llama.cpp | 110.3 / 109.0 / 107.1 | | 586 / 2760 / 3358 | |
| | | decodrs (provisional) | 155.7 / 151.4 / 151.3 | +41% / +39% / +41% | 2025 / 3121 / 2948 | +246% / +13% / -12% |
| | | decodrs + built-in MTP `n2` (`--spec-type draft-mtp`) | 257.7 *(probe.py)* / 201.2 *(49K)* / 196.7 *(122K q4_0)* | +38% / +48% / +46% vs llama.cpp MTP `n2` | 3015 / 2663 / 2684 | |
| | | decodrs + DFlash2 (`DECODRS_Q4_DFLASH`, provisional) | 257.8 / 189.7 / 169.4 *(439.5 on probe.py)* | +134% / +74% / +58% | 2053 / 3088 / 2936 | +250% / +12% / -13% |
| Qwen3.5-27B dense, Q5_K_M (Gliese, 2026-12-21) | 2x RTX 3090, layers split | reference: llama.cpp (`-sm layer`, `-ub 1024`) | 41.0 / 40.7 / 39.9 | | 1113 / 1237 / 1825 | |
| | RTX 3090 | decodrs (`DECODRS_PASS_REPLAY=1`) | 37.7 / 37.3 / 36.2 | -8% / -8% / -9% | 1101 / 1092 / 1077 | -1% / -12% / -41% |
| | 2x RTX 3090, layers split, FFN hidden width split for decode | decodrs `--backend gpu2` (`DECODRS_PASS_REPLAY=1`) | 44.2 / 43.7 / 42.0 | +8% / +7% / +5% | 1728 / 1930 / 1870 | +55% / +56% / +3% |
| | RTX 3090 | decodrs + 0.8B draft model (`-md`, 4 per step) | 73.3 / 59.8 / 55.4 | +79% / +47% / +39% | 1064 / 1053 / 1020 | -4% / -15% / -44% |
| | 2x RTX 3090 | decodrs `--backend gpu2` + 0.8B draft model (`-md`, 4 per step) | 84.9 / 73.6 / 63.5 | +107% / +81% / +59% | 1637 / 1808 / 1740 | +47% / +46% / -5% |
| VIGOR-27B, Q5_K_M (Qwen3.5-27B fine-tune with its MTP head, 2026-12-21) | 2x RTX 3090, layers split | reference: llama.cpp (`-sm layer`) | 41.1 / 40.8 / 40.0 | | 338 / 1357 / 2016 | |
| | | reference: llama.cpp `--spec-type draft-mtp` (3 per step) | 90.4 / 91.4 / 78.3 | | 305 / 1240 / 1632 | |
| | RTX 3090 | decodrs (`DECODRS_PASS_REPLAY=1`) | 38.0 / 37.5 / 36.2 | -8% / -8% / -10% | 1099 / 1091 / 1071 | +225% / -20% / -47% |
| | 2x RTX 3090, layers split | decodrs `--backend gpu2` (`DECODRS_PASS_REPLAY=1`) | 44.6 / 43.9 / 42.2 | +9% / +8% / +6% | 1095 / 1869 / 1892 | +224% / +38% / -6% |
| | RTX 3090 | decodrs + MTP head (up to 8 per step, `DECODRS_PASS_REPLAY=1`) | 89.7 / 89.6 / 66.6 | -1% / -2% / -15% vs llama.cpp MTP | 1087 / 1088 / 1068 | +257% / -12% / -35% |
| | 2x RTX 3090, layers split | decodrs `--backend gpu2` + MTP head (up to 8 per step, `DECODRS_PASS_REPLAY=1`) | 99.7 / 100.3 / 78.2 | +10% / +10% / 0% vs llama.cpp MTP | 1082 / 1704 / 1761 | +255% / +37% / +8% |
| Qwen4-35B-A3B (NVFP4) | RTX 3090 | decodrs + DFlash2 (`RadixArk/Qwen4-35B-A3B-NVFP4`, provisional) | 242.3 / 163.3 / 164.7 | +120% / +50% / +54% | 2038 / 3062 / 2907 | +248% / +11% / -13% |

![Decode and prefill speed per model, decodrs against its reference server](docs/speeds.svg)

The chart shows the 2,000-token column. Where the RTX 3080 reference prefill was measured as a
range, the change and the bar use the middle of the range. Bonsai decodes with one drafted token
per pass in both servers; Inkling, Qwen3.8-Flash-Next, and the plain Qwen4-35B-A3B row have no
drafting in either. The DFlash2 rows use `RadixArk/Qwen4-35B-A3B-Dflash2` (7-token block drafting
with O(1) state rollback; character-for-character identical output to plain decodrs on all prompts
tested; NVFP4 change is shown against the llama.cpp UD-IQ4_XS reference because SGLang OOMs on one
24 GB card). Both Qwen3.8-Flash-Next builds pass all real-model gates (17/17 next-token + greedy on
General; 4/4 next-token + greedy on Coder) with strict recorded fingerprints. Qwen4-35B-A3B is
labelled provisional: 17 of 17 next-token prompts pass, while `greedy_a3b` disagrees on 3 of 1,717
teacher-forced steps (`p100_prose` steps 10, 83, 298) against a llama.cpp reference that itself
varies with batching; see [`docs/qwen4-35b-accuracy.md`](docs/qwen4-35b-accuracy.md).
The Qwen3.5-27B K-quant row (prompts of 958 / 2,941 / 9,085 tokens: the model's chat template adds
a long system prompt) runs the `qwen35` forward pass on the existing Q5_K / Q6_K kernels, one
request at a time: no MTP drafting and no `-np` above 1 yet. It passes `tests/gliese27_reference.rs`
(argmax equal on 6 of 6 prompts, 300 of 300 greedy tokens on prose; code diverges at a 0.05 tie).
The draft-model rows use `Gliese-Qwen3.5-0.8B-Abliterated-Caption.Q8_0.gguf` (same tokenizer and chat
template): it guesses 4 tokens per step and the 27B checks them in one pass; every token is still sampled
from the 27B's logits, so the output is the 27B's (`tests/gliese27_draft.rs`). The reference ran without a
draft model (llama.cpp's `-md` with the same 0.8B was not measured). The 2B drafter accepts no more often
than the 0.8B and costs more per guess.
Its reference uses two cards, as does the `--backend gpu2` row, which also splits each FFN's hidden
width between the cards for decode (see [`docs/dual-3090.md`](docs/dual-3090.md); results then differ
from one card's at the rounding-noise level and pass the same gates).

The VIGOR-27B rows (`VIGOR-27B.Q5_K_M.gguf`, prompts of 128 / 2,111 / 8,255 tokens with
`--reasoning-effort default`, which renders the template's own "xhigh" system line as llama.cpp
does) run the same K-quant `qwen35` pass. The file also carries its MTP block (`blk.64`, Q5_K, no
`nextn.embed_tokens`: it reads the trunk's table). decodrs drafts with it on a block-quantised trunk
(`gpu/mtp_kq.rs`, `MtpSpec`): up to 8 chained guesses per step (`--spec-draft-n-max`), the chain
stopping at a guess whose logit leads the head's runner-up by less than 2 (`DECODRS_MTP_GAP`), checked
in one pass of the trunk. The verification pass runs its attention two queries at a time
(`attention_pair`), its recurrent layers in one `gdn_delta_spec` / `conv_silu_spec` launch for any
number of speculative rows, and K-quant products of more rows than the few-row kernel stages at once
on the tensor cores; a recorded pass is replayed in graphs of at most 256 launches. With these the
drafted output equals plain decoding token for token on the reference prompts. Drafts accepted:
129 of 193 on one card, 127 of 167 on two (llama.cpp, 3 per step: 127 of 216). The head costs 336 MiB at `-c 16384` (20.4 GiB in all on one card). Gates:
`tests/vigor27_reference.rs` (CPU and one/two-card device passes against llama.cpp: argmax equal on 6 of 6
prompts, greedy 300 of 300 on chat, code and prose diverging only at reference near-ties),
`tests/vigor27_draft.rs` (drafted greedy decoding within the same gates and equal to plain decoding, 72-76% of drafts accepted), and
`tests/vigor27_vision.rs` (its BF16 projector, kept 16-bit; image prompts with the classifier prompt in
`fixtures/vigor27v/system.txt`, plain and drafted).

### Images (Qwen3.5-27B Q5_K_M with its Qwen3-VL projector, 2026-12-21)

`--mmproj` loads the vision projector (`clip.projector_type = qwen3vl_merger`): chat messages may then
carry `image_url` parts with `data:` URIs, as with llama-server. The image is resized as llama.cpp's mtmd
does it (Pillow bicubic, 32-pixel cells, 8..2116 tokens; `--image-min-tokens`, `--image-max-tokens`),
encoded on the first GPU (the ViT's products on the f16 tensor cores) and enters the prompt as
`<|vision_start|>` embeddings `<|vision_end|>` with the 2D M-RoPE positions of llama.cpp. The rendered
prompts and their token counts are llama-server's; the same image reuses the prompt cache.

Four PNGs (`crates/decodrs-model/tests/fixtures/gliese27v`), "Describe this image.", 200 tokens:

| Image (image tokens) | llama.cpp, 2x 3090: prompt / decode | decodrs, 2x 3090 + 0.8B drafter: first token / decode |
|---|---|---|
| 768x512 (384) | 1.12 s / 39.3 tok/s | 1.14 s / 54.9 tok/s |
| 448x640 (280) | 1.08 s / 39.5 tok/s | 0.99 s / 51.6 tok/s |
| 500x333 (160) | 1.05 s / 39.4 tok/s | 0.83 s / 67.9 tok/s |
| 64x64 (9) | 0.94 s / 39.5 tok/s | 0.64 s / 64.3 tok/s |

The encoder takes 72 ms for 384 image tokens (attention on the tensor cores with two-part f16 operands). Logprobs match llama-server's within its own spread when
only its encoder moves from CUDA to the CPU (`tests/gliese27_vision.rs`); the draft model does not see the
image (it drafts after `<|image_pad|>` tokens) and still speeds captions up. Remote image URLs are not fetched.

Images work with `-np > 1` too: an encoder on every card (`DECODRS_VISION_ENCODERS=1` for one) and one
store of encoded images serve every slot and every card. Clients each sending a new image (128 tokens each,
prompt cache on, `--backend gpu2 --placement replica -np 8 -c 8192`), first token median / max:

| Clients | Aggregate | First token |
|---|---|---|
| 1 | 32 tok/s | 0.55 s |
| 4 | 104 tok/s | 0.88 / 0.99 s |
| 8 | 152 tok/s | 1.30 / 2.48 s |
| 16 | 216 tok/s | 2.11 / 4.11 s |

(One encoder with all-f32 attention, as first written: 175 tok/s and 3.19 / 6.39 s at 16 clients.) Most of
what remains is the language model reading the image tokens; an image sent again skips the encoder and,
with its prompt, the prefill (first token 0.05 - 0.3 s).

### Several requests at once (Qwen3.5-27B Q5_K_M, 2026-12-21)

Aggregate tok/s (and each request's own decode tok/s) with 1 / 4 / 8 / 16 requests in flight, prompts of
256-512 tokens, 128 generated each (`bench/throughput.py`, `-c 8192 -np 16`, `DECODRS_PASS_REPLAY=1`):

| Setup | Aggregate tok/s | Per request |
|---|---|---|
| 1x RTX 3090 | 34 / 109 / 149 / 180 | 38.0 / 32.4 / 20.8 / 12.7 |
| 2x RTX 3090, `--backend gpu2 --placement split` (one engine, layers and FFNs split) | 39 / 121 / 184 / 214 | 44.6 / 36.1 / 30.2 / 15.9 |
| 2x RTX 3090, `--backend gpu2 --placement replica` (a full copy per card) | 34 / 123 / 208 / 276 | 38.0 / 34.1 / 29.0 / 19.2 |

The split engine is fastest for one request; a replica per card serves the most at once (each card keeps
~4.3 GB of sequence pool: 272 pages of 256 positions). The split engine's pool is mirrored on both cards,
so it peaks within ~1.2 GB of the 24 GB (`DECODRS_SPLIT_KEEP_MIB`, default 2048, is what it leaves free).

### Many short requests (Qwen3-0.6B)

`bench/throughput.py`: 256 requests, prompts of 16-512 tokens, 64-256
generated tokens, greedy, over HTTP, on one RTX 3090. Aggregate generated tokens per second by
number of concurrent requests. References: vLLM 0.34 (8.2 GB of VRAM) and SGLang 1.0.0 (about
10 GB) with the same 16-bit weights, and llama.cpp with the same GGUF files, each the mean of two
runs; decodrs used a 6 GiB cache pool. Measured 2026-12-04.

| Server | 1 | 8 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| reference: vLLM, 16-bit | 358 | 2,068 | 3,928 | 5,072 | 6,087 | 5,847 |
| reference: SGLang, 16-bit | 399 | 2,177 | 4,246 | 3,352 | 5,114 | 5,870 |
| reference: llama.cpp, 16-bit | 325 | 1,192 | 1,158 | 1,206 | | |
| decodrs, 16-bit | 399 | 2,203 | 4,647 | 5,906 | 6,553 | 6,401 |
| change against vLLM | +11% | +7% | +18% | +16% | +8% | +9% |
| change against SGLang | 0% | +1% | +9% | +76% | +28% | +9% |
| reference: llama.cpp, Q8_0 | 425 | 1,248 | 1,256 | 1,227 | | |
| decodrs, Q8_0 | 506 | 2,370 | 4,664 | 5,962 | 6,709 | 6,701 |
| reference: vLLM, 1,000-token shared prefix | 335 | 1,465 | 2,442 | 2,784 | 2,985 | 2,812 |
| reference: SGLang, 1,000-token shared prefix | 388 | 1,995 | 3,505 | 3,179 | 4,364 | 4,360 |
| reference: llama.cpp, 16-bit, shared prefix | 310 | 1,031 | 976 | 798 | | |
| decodrs, 16-bit, shared prefix | 364 | 1,913 | 3,486 | 4,223 | 4,562 | 4,476 |
| decodrs, Q8_0, shared prefix | 453 | 2,064 | 3,509 | 4,251 | 4,693 | 4,698 |
| change against vLLM (16-bit) | +9% | +31% | +43% | +52% | +53% | +59% |
| change against SGLang (16-bit) | -6% | -4% | -1% | +33% | +5% | +3% |

The decodrs 16-bit and Q8_0 rows are the build on `main` (2026-12-05: tensor-core decode attention
reading a shared prefix once per group of rows, few-row variant, CUDA-graph pass replay, carried
16-bit outputs, `w`-tile dispatch for 129–256-row `attn_out`/`down`, direct `argmax` fast-path for
greedy `k = 1`, and prefill-first burst scheduling enabled by default on Qwen3 via
`DECODRS_Q3_PREFILL_FIRST`, `=0` turns it off). Without a shared prefix, 16-bit decodrs matches or
beats both vLLM (`+7%` to `+18%`) and SGLang (`0%` to `+76%`) in every concurrency column, while
Q8_0 reaches `506` to `6,709 tok/s` (`5.4x` llama.cpp Q8_0 at `c = 64`). With the 1,000-token
shared prefix, 16-bit decodrs beats vLLM everywhere (`+9%` to `+59%`) and beats SGLang at
`c = 64, 128, 256` (`+33% / +5% / +3%`), while Q8_0 beats SGLang 16-bit in every column (`453` to
`4,698 tok/s`). Median time to first token without prefix at `c = 128 / 256`: SGLang `0.07 / 0.62 s`,
decodrs `0.073 / 0.65 s` (down from `0.16 / 1.77 s` before prefill-first), vLLM `0.11 / 0.71 s`.
With the 1,000-token prefix, decodrs median TTFT at `c = 128 / 256` dropped from `0.24 / 2.43 s` to
`0.118 / 1.01 s`. A 256-key decode chunk (`DECODRS_Q3_DM_CHUNK=256`, a switch, not the default)
lifts `c = 1` and `c = 8` further for about 1% less at `c = 64..256` with the prefix. In process,
decode only, decodrs reached 12,900 tok/s at 256 rows per pass in an earlier build.

### Agentic serving

`bench/agentbench.py`: a lead agent and six subagents sharing a prompt prefix of about 12K tokens,
34 requests, on the RTX 3090s. "Single-request" is decodrs before agentic serving (one request at a
time, with drafting); "agentic" is `-np 8` on the scheduler, with several sequences per pass and
the shared prefix stored once. Best of two runs where two were made; the change is in wall time
against the reference server.

| Model | Server | Wall time | Change | Time to first token p50 / p95 | Decode per stream p50 |
|---|---|---|---|---|---|
| Ternary Bonsai 2 27B | reference: llama.cpp fork `-np 8`, one card, no drafting | 130.0 s | | 5.26 / 51.71 s | 18.0 tok/s |
| | reference with MTP drafting | 147.2 s | | 8.61 / 54.91 s | 21.1 tok/s |
| | decodrs single-request, one card | 76.5 s | -41% | 7.02 / 13.22 s | 89.3 tok/s |
| | decodrs agentic, one card | 52.8 s | -59% | 1.20 / 2.45 s | 28.2 tok/s |
| | decodrs agentic, a replica per card | 43.9 s | -66% | 0.76 / 1.39 s | 43.6 tok/s |
| Inkling-2-Mini | reference: llama.cpp `-np 8`, one card | 100.6 s | | 3.86 / 42.0 s | 27.3 tok/s |
| | decodrs single-request, one card | 69.8 s | -31% | 6.87 / 14.05 s | 106.8 tok/s |
| | decodrs agentic, one card | 38.2 s | -62% | 1.41 / 2.85 s | 50.5 tok/s |
| | decodrs agentic, a replica per card | 31.4 s | -69% | 0.49 / 2.49 s | 75.6 tok/s |
| Qwen3.8-Flash-Next | reference: llama.cpp `-np 8`, split over two cards | 68.2 s | | 2.10 / 21.35 s | 33.8 tok/s |
| | decodrs agentic, split over two cards | 31.3 s | -54% | 0.55 / 1.72 s | 50.0 tok/s |
| Qwen3.8-Flash-Next Coder | reference: llama.cpp `-np 8`, split over two cards | 71.7 s | | 2.30 / 21.88 s | 30.3 tok/s |
| | decodrs agentic, split over two cards | 33.7 s | -53% | 0.56 / 1.91 s | 42.3 tok/s |
| Qwen4-35B-A3B | reference: llama.cpp `-np 8`, one card | 50.1 s | | 1.38 / 12.8 s | 39.8 tok/s |
| | decodrs agentic, one card (provisional) | 26.9 s | -46% | 0.64 / 1.68 s | 79.5 tok/s |
| | decodrs agentic, a copy per card (provisional) | 34.5 s | -31% | not recorded | 88-97 tok/s |

![Wall time of the agent benchmark per model and server](docs/agentic.svg)

The change is against each model's faster reference run (for Bonsai the fork without drafting,
130.0 s; with MTP drafting and eight slots it took 147.2 s). A second run on a server whose cache
is already full can be much slower: Inkling's single-request server took 136.5 s on its second
run, evaluating three times the prompt tokens. The traces are generated per tokenizer, so wall times compare servers on one
model better than they compare models. Everything else measured (several sequences per pass, the
opencode game, two-card serving, how each number was taken, what was not measured) is in
[`docs/model-benchmarks.md`](docs/model-benchmarks.md). Regenerate the charts with
`python3 tools/plot_speeds.py` after adding a row.

### Qwen4 optimizations and repeat-run serving (on `main`, 2026-12-05)

- **Fused GDN + CUDA-graph pass replay (`q4_gdn_fused.ptx`).** Fused the 3-kernel GDN sequence
  (`conv` + `rec` + `norm`) into one self-resetting CUDA-graph-safe launch (61 regs, 0 spills,
  bit-identical) and enabled CUDA-graph pass replay for `<= 16` rows on single- and dual-card
  Qwen4 batches (`+6.4%` to `+8.6%` decode on `q4_bench`; 35B-A3B plain HTTP decode rose from
  `130.2 / 126.9 / 127.1` to `146.6 / 144.4 / 144.0 tok/s` and Flash-Next General from `98.7 / 95.4 / 95.7`
  to `104.2 / 102.5 / 102.8 tok/s`).
- **Opt-in Tensor-Core QSA attention (`DECODRS_Q4_ATTN_TC=1|auto`, `q4_attn_tc.ptx`).** Coalesced
  split-K/V `cp.async.cg` + two-part f16 `m16n8k16` MMA kernel for QSA sparse GQA (154 regs, 32 KiB
  smem, 0 spills): up to `1.50x` faster attention at 16K context and `+14.9%` end-to-end prefill at
  32K context on Qwen4-35B-A3B (`2,783 -> 3,198 tok/s`, `+7.9%` on Flash-Next General). `auto`
  engages `q4_attn_tc` only where it wins (`rows >= 4 || max_kv >= 8192`). Kept opt-in because
  two-part f16 rounding (`~1e-6`) shifts strict bit-exact fingerprints.
- **Native NVFP4 routed experts (`ride_fp4_glu`, `ride_fp4_down`).** Supports per-expert tensor
  scales and fused gate+up NVFP4 mat-vec alongside Q8_0 shared experts, with
  `tools/convert_qwen4_nvfp4_gguf.py` converting `RadixArk/Qwen4-35B-A3B-NVFP4` into GGUF (19.22 GiB
  on GPU, leaving a 2,711 MiB KV/state pool on one 24 GB RTX 3090 — `+434 MiB` over `UD-IQ4_XS`).
- **Low-register batch-1 streaming GEMV (`*_mv_r1`, `ride_fp4_*_r1`) & single-launch Split-K (`*_sk`, 2026-12-06).**
  Streams one quantized plane/block at a time on `rows == 1` (`fp4_mv_r1` / `fp4_mv_situ_r1` at 39
  regs, `q8_mv_r1` at 42 regs, `fp4_mv_glu_r1` at 46 regs, `ride_fp4_down_r1` at 48 regs,
  `ride_fp4_glu_r1` at 56 regs — down from 72–86 regs, lifting `sm_86` occupancy from 42–50% to
  75–100% with zero spills), and adds single-launch self-resetting Split-K with 8-way unrolled L2
  ordered reduction (`q8_mv_many_hclo_sk`, `q5k_mv_many_hclo_sk`, `q8/q4k/q5k/q6k/iq4xs_mv_sk`) for
  SM-starved dense shapes (`tiles <= 24`, `ng >= 16`). Cuts the Qwen4-35B-A3B HC mixer from
  `21.65 -> 17.37 us` at `r = 1` (`+24.6%`) and `34.08 -> 25.52 us` at `r = 8` (`+33.5%`),
  `fp4/exp_down` from `21.4 -> 18.5 us` (`+15.7%`), and boosts bit-exact end-to-end decode:
  NVFP4 plain `145.4 -> 154.3 tok/s` (`+6.1%`), NVFP4 + DFlash2 `214.4 -> 222.8 tok/s` (math
  `260.4 tok/s`, HTTP `242.3 / 163.3 / 164.7`), UD-IQ4_XS plain HTTP `148.4 -> 155.7 tok/s`,
  UD-IQ4_XS + DFlash2 HTTP `245.6 -> 257.8 tok/s` (peak `278.1`, `2.34x` vs llama.cpp), and
  Inkling-2-Mini HTTP `115.8 -> 118.6 tok/s` (`+51%..+53%` vs llama.cpp).
- **Fused quantized HC epilogues (`qhc_mv.ptx`, `q4_hc_epi.rs`).** Fuses `q4_hc_lo` into
  `down`/`inject` (`q8_mv_many_hclo`, `q5k_mv_many_hclo`) and `q4_hc_post` into `up`
  (`q8_mv_hcpost`, `q6k_mv_hcpost`, `q5k_mv_hcpost`), cutting 5 launches to 3 across all 81 HC
  mixers of Qwen4-35B-A3B (`UD-IQ4_XS` and `NVFP4`, 0 spills, bit-identical) and adding
  `p1_smem_once` on Flash-Next two-part tiled mixers (`q4_dflash_bench`: NVFP4 `208.6 -> 214.4 tok/s`,
  math `251.6 tok/s` / `1.76x`; `UD-IQ4_XS` plain `149.4 -> 154.4 tok/s`, DFlash2 `195.5 -> 201.9 tok/s`).
- **DFlash2 speculative decoding (`DECODRS_Q4_DFLASH=<dflash2.gguf>`, `kernels/dflash.ptx`).**
  Converts `RadixArk/Qwen4-35B-A3B-Dflash2` via `tools/convert_dflash2_gguf.py` (287 MiB Q8_0 GPU
  weights + host-resident BF16 `CandidateSelector` codebooks), captures auxiliary hidden states at
  layers `[20, 24, 28, 32, 36]` via graph-safe `dflash_cap_feat`, writes GDN/PLE rollback inputs
  directly into rollback buffers (zero device copies, unbroken 40-layer CUDA-graph verify pass),
  drafts 7 tokens per step via CUDA-graph replay (`~2.3 ms`, single contiguous output download),
  verifies 8 rows (`~12.0 ms`) with batched greedy `argmax_rows`, and rolls back PLE/GDN/KV state
  in O(1) (`~0.25 ms`). Supports **exact speculative rejection sampling** (`temperature > 0`,
  `top_k`/`top_p`/`min_p`/`seed`) and **O(1) multi-turn prefix caching** (`cache_prompt: true`,
  `4,527/4,535` cached tokens cutting 4.5K-token Turn-2 latency from `1,730 ms` to `254 ms`,
  exact match). Verified 100% greedy token-for-token identical across 768 benchmark tokens (NVFP4
  overall `214.4 tok/s`, peak math `251.6 tok/s` / `1.76x`; `UD-IQ4_XS` `201.9 tok/s`) and up to
  `245.6 tok/s` (peak `265.8`, `2.23x` vs llama.cpp) over HTTP on `UD-IQ4_XS`.
- **Host-backed LRU Paged Experts (`DECODRS_Q4_EXPERT_CACHE=<slots>`).** Keeps `slots` routed
  experts per layer in a GPU LRU cache and streams misses from pre-packed host RAM on demand
  (bit-identical to full-VRAM execution). With `DECODRS_Q4_EXPERT_CACHE=160` on
  `Qwen4-35B-A3B-NVFP4 + DFlash2`, total GPU weights drop from `19.23 GiB` to **`12.90 GiB`**
  (+ `287 MiB` DFlash2 = `13.18 GiB`, fitting a **16 GB GPU**) while delivering **`122.1 tok/s`**
  overall (up to **`142.9 tok/s`** on math, `100–112 tok/s` plain) over PCIe Gen4 x8.
- **Host-side data-integrity sidecars (`DECODRS_VERIFY_HOST=1`, `gguf_sums`).** Verifies 4 KiB
  file blocks against `<shard>.sums` sidecars at upload and during host table reads, using
  `O_DIRECT` re-reads on mismatch to distinguish RAM page-cache flips from disk corruption
  ([`docs/data-integrity.md`](docs/data-integrity.md)).
- **Greedy `k = 1` fast-path & Qwen3 prefill-first burst scheduling.** Direct `argmax` /
  `argmax_rows` readback (8 B/row, inside the CUDA graph) replaces `select_ge` scans for greedy
  decoding across all models, and prefill-first scheduling on Qwen3 cuts `c = 128 / 256` median
  TTFT by `2.2-2.7x` while raising aggregate throughput to `6,553 / 6,401 tok/s` (`6,709 / 6,701`
  on Q8_0; `4,562 / 4,476` 16-bit and `4,693 / 4,698` Q8_0 with a 1K shared prefix).
- **Repeat runs on one server.** Rewriting the scheduler's eviction order removed the second-run
  penalty on agentbench: three consecutive Inkling runs on one quiet card took `40.1`, `38.2`, and
  `39.0 s` (`92.2% / 93.1% / 92.8%` prefix cache hit rate; previously `46.3 s` then `60.6 s`).
- **SGLang comparison on other models.** Only Qwen3-0.6B runs head-to-head on these cards:
  `RadixArk/Qwen4-35B-A3B-NVFP4` OOMs on one 24 GB RTX 3090 in SGLang (`22.30 GiB` allocated before
  the `970 MiB` `lm_head`, and `--language-only` rejects `Qwen4ExpForConditionalGeneration`),
  SGLang 1.0.0 lacks `sm_86` attention kernels for Inkling-2-Mini, and Qwen3.8-Flash-Next does not
  fit in 48 GB there.

### Writing a small game with opencode (a sanity check, not a benchmark)

One opencode session per row, same prompt each time (`bench/opencode_game/PROMPT.md`): a lead
agent writes a contract, starts four subagents in parallel that each write one module of a small
canvas game, then integrates and syntax-checks the result. It exercises what real agent work
exercises (long shared prompts, tool calls, several requests at once, long generations) on a
server exactly as you would run it.

| Model | Server | Cards | Wall time | Requests | Tokens generated | Prompt tokens evaluated | Decode per request, median |
|---|---|---|---|---|---|---|---|
| Ternary Bonsai 2 27B | decodrs, `--backend gpu2` | 2 | 2,771 s | 87 | 190,157 | 134,353 | 50.1 tok/s |
| Inkling-2-Mini | reference: llama.cpp, `-np 4` | 1 | 1,567 s | 82 | 98,719 | 245,634 | 48.8 tok/s |
| Inkling-2-Mini | decodrs, `-np 8` | 1 | 381 s | 47 | 39,577 | 50,604 | 64.5 tok/s |
| Inkling-2-Mini | decodrs, `--backend gpu2 -np 8` | 2 | 238 s | 43 | 29,098 | 45,204 | 81.8 tok/s |
| Qwen3.8-Flash-Next | reference: llama.cpp, `-np 4`, split | 2 | did not finish (1,760 s) | 104 | 90,135 | 191,212 | 58.8 tok/s |
| Qwen3.8-Flash-Next | decodrs, `--backend gpu2 -np 4` | 2 | 327 s | 44 | 31,465 | 31,596 | 83.1 tok/s |
| Qwen4-35B-A3B | reference: llama.cpp, `-np 4` | 1 | 588 s | 37 | 21,509 | 57,022 | 38.7 tok/s |
| Qwen4-35B-A3B | decodrs, `-np 4` (provisional) | 1 | 335 s | 49 | 44,235 | 113,295 | 75.4 tok/s |

This is not scientific; read it as a reference for what day-to-day agent work feels like:

- One run per row. An agent takes a different path every time (more or fewer requests, longer or
  shorter answers), so wall time mixes the server's speed with how much work the model chose to
  do. Tokens generated per second over the whole run is the steadier figure: for Qwen4-35B-A3B,
  132 on decodrs against 37 on llama.cpp; for Qwen3.8-Flash-Next, 96 against 51.
- Every run produced a complete game whose files pass `node --check`. No game was opened or
  played, and nothing here says which model writes better code.
- The Qwen4-35B-A3B rows shared the host with other CPU work, and that model's accuracy checks
  on decodrs are not finished, so its decodrs row is provisional.
- The Qwen3.8-Flash-Next run on llama.cpp did not end by itself: its game files were complete
  after 1,147 s, the lead agent went on testing, then tried to read a screenshot, which
  llama-server rejects without a vision projector, and opencode retried until the run was
  stopped. Its figures cover the 1,760 s up to the last completed request.
- Not run: Bonsai on its reference server or on one card, Qwen3-0.6B.

The method and the full table are in [`docs/model-benchmarks.md`](docs/model-benchmarks.md).

### Comparison with Basalt, Gufo, and Strata (2026-12-06)

Several peer local-first inference engines share `decodrs`'s focus on running frontier MoE/hybrid models (Qwen4-35B-A3B, Qwen3.8-Flash-Next, Inkling-2-Mini) on a single workstation:

| Engine | Language & GPU Stack | Target Hardware | Weight Format | Key Differentiator vs. `decodrs` | Runs on RTX 3090 (`sm_86`)? |
|---|---|---|---|---|---|
| **`decodrs`** | Pure Rust + hand-written PTX (`libcuda.so.1` only, zero CUDA runtime/cuBLAS) | NVIDIA `sm_86` (RTX 3080/3090) | GGUF directly | Peak all-in-VRAM throughput, shared-prefix tensor-core attention, CUDA-graph replay, DFlash2, LRU paged experts | **Yes** |
| **[Basalt](https://github.com/jesdga95/basalt)** (`v0.7.0`) | C++20 + CUDA 13 (`cudart`/`cuBLAS`/TMA) + Python server | **Blackwell `sm_120`/`sm_121` only** (+ optional `sm_89` peer) | Custom `.basalt` pack (converted offline) | Tiered VRAM+RAM+SSD MoE offloading up to 1M context, vision/video, Anthropic+OpenAI API, batched drafting | **No** (`cmake/target_arch.cmake` & runtime reject `sm_86`; no `qwen3`) |
| **[Gufo](https://github.com/gufo-org/gufo)** (`v0.40.0`) | C++20 + ROCm/HIP (`hipBLAS`/`rocWMMA`) + Rust C-ABI | **AMD Strix Halo (`gfx1151`) + XDNA NPU only** | GGUF + BF16 safetensors | All-in-one AMD unified-RAM binary (LLM/vision/ASR/TTS/image/video), 2-tier RAM+disk prefix cache, DFlash2 | **No** (explicitly rejects CUDA/NVIDIA at build, link, and runtime) |
| **[Strata](https://github.com/Niko1221/Strata)** (`v0.2.28`) | C++20 + CUDA/HIP/SYCL/Metal + Python server | Multi-vendor GPU + AVX-512/AVX2 CPU | `.strata` packs + GGUF | Hybrid VRAM hot-expert cache + concurrent CPU expert compute + SSD PLE streaming | **Built for `sm_86`**, but canonical `Q2_0` pack requires AVX-512-VNNI/VBMI (rejected on Zen 3 5950X); no `qwen3` |
| **[RustingStrata](https://github.com/RustingStudio/RustingStrata)** (`v1.6.1`) | Pure Rust + dynamic `libnvrtc` CUDA (`cudarc`, zero cuBLAS) + Vulkan/HIP | NVIDIA `sm_70+`, Vulkan 1.3, HIP | GGUF directly | Closest peer: single Rust binary, covers all `decodrs` models, hybrid VRAM+CPU MoE offloading, built-in WebUI | **Yes** (benchmarked head-to-head below) |

#### Head-to-head vs. RustingStrata v1.6.1 (quiet RTX 3090s, same GGUFs, FP16 KV, `ctx=16384`)

Single-stream HTTP (`bench_openai.py`, prompts of ~90 / 2,000 / 8,200 tokens, 200 generated tokens, greedy, median of 3 runs; 100% of experts resident in VRAM on both servers):

| Model | GPU | Server | Decode tok/s | decodrs vs. RS | Prefill tok/s | decodrs vs. RS |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B (`UD-IQ4_XS`) | 1× 3090 | RustingStrata v1.6.1 | 125.4 / 118.8 / 122.0 | | 669 / 3,320 / 3,528 | |
| | | decodrs (plain) | **155.7 / 151.4 / 151.3** | **+24% / +27% / +24%** | 2,025 / 3,121 / 2,948 | +203% / -6% / -16% |
| | | decodrs + DFlash2 | **257.8 / 189.7 / 169.4** | **+106% / +60% / +39%** | 2,053 / 3,088 / 2,936 | +207% / -7% / -17% |
| Inkling-2-Mini (`UD-Q4_K_XL`) | 1× 3090 | RustingStrata v1.6.1 | 84.5 / 83.2 / 77.4 | | 565 / 1,322 / 1,102 | |
| | | decodrs | **118.6 / 115.6 / 113.6** | **+40% / +39% / +47%** | **1,259 / 2,050 / 1,892** | **+123% / +55% / +72%** |
| Qwen3.8-Flash-Next (`Q2_0`) | 2× 3090 | RustingStrata v1.6.1 | 80.2 / 80.3 / 78.2 | | 442 / 1,973 / 2,667 | |
| | | decodrs | **104.2 / 102.5 / 102.8** | **+30% / +28% / +31%** | **1,699 / 3,239 / 2,254** | **+284% / +64% / -15%** |
| Qwen3-0.6B (`BF16`) | 1× 3090 | RustingStrata v1.6.1 | **460.4 / 385.8 / 291.7** | | 2,894 / 11,768 / 9,422 | |
| | | decodrs | 437.2 / 374.2 / 288.9 | -5% / -3% / -1% | **8,137 / 21,984 / 13,078** | **+181% / +87% / +39%** |
| Qwen3-0.6B (`Q8_0`) | 1× 3090 | RustingStrata v1.6.1 | **600.7 / 482.8 / 345.2** | | 3,089 / 9,857 / 8,951 | |
| | | decodrs | 560.0 / 466.2 / 335.3 | -7% / -3% / -3% | **10,295 / 23,006 / 13,528** | **+233% / +133% / +51%** |

Multi-concurrency throughput on Qwen3-0.6B (`BF16`, 1× RTX 3090, `/v1/chat/completions` since RustingStrata does not expose `/v1/completions`, 128 generated tokens per request, `--parallel 64`):

| Server | c = 1 | c = 8 | c = 32 | c = 64 |
|---|---|---|---|---|
| RustingStrata v1.6.1 | 356 tok/s | 1,713 tok/s | 4,887 tok/s | 6,735 tok/s |
| **decodrs** | **448 tok/s** | **3,221 tok/s** | **8,153 tok/s** | **12,091 tok/s** |
| **change** | **+26%** | **+88%** | **+67%** | **+80%** |

Notes: on Qwen4-35B-A3B, RustingStrata accepted `--draft-model Qwen4-35B-A3B-Dflash2.gguf` as a registered socket candidate without active DFlash2 drafting, so its warm `125.4 / 118.8 / 122.0` row is shown as its baseline (its cold first-run plain row was `112.7 / 108.9 / 119.0`). RustingStrata slightly edges `decodrs` on single-stream Qwen3-0.6B decode (`+1%` to `+7%`), while `decodrs` leads by **`+24%` to `+47%`** across all large MoE/hybrid models (up to **`2.06×`** with DFlash2), **`1.4×` to `3.8×`** on short/2K prefill, and **`+67%` to `+88%`** under concurrent batching.

## Further reading

- Every model's measurements side by side, and how to add one: [`docs/model-benchmarks.md`](docs/model-benchmarks.md).
- All server options, API keys and troubleshooting: [`docs/serving.md`](docs/serving.md).
- How the kernels were tuned: [`docs/kernel-optimisation.md`](docs/kernel-optimisation.md). A learner's
  reference to every PTX kernel and the decode and prefill flows: open
  `docs/ptx-kernels/decodrs-ptx-kernels.html` in a browser (regenerate with `python3 docs/ptx-kernels/gen.py`).
- Agentic serving design: [`docs/agentic-serving.md`](docs/agentic-serving.md). Two cards: [`docs/dual-3090.md`](docs/dual-3090.md).
- Comparisons: [`docs/serving-engines-compared.md`](docs/serving-engines-compared.md) and
  [`docs/qwen4-mtp-vs-sudoingx.md`](docs/qwen4-mtp-vs-sudoingx.md) (Qwen4-35B-A3B MTP, planar `q4_0`
  sparse KV, and 1M context against `sudoingX/qwen4-35b-mtp` on one RTX 3090).

## Development notes (dated snapshots)

These are notes written as each milestone landed, oldest first. They record what was true on the
date in the heading; where they disagree with the sections above, the sections above are current.

### First milestone: RTX 3080 10 GB (2026-12-01)

- Greedy output matches the original llama.cpp fork token for token on the prompts tested.
- Measured through the server: decode 62–70 tok/s, prefill about 530–700 tok/s
  (original fork: 85–100 and about 1100).
- One sequence only (`-np` > 1 is not supported); no grammar-constrained output.
- MTP speculative drafting (`--spec-type draft-mtp`, on by default when the model has an MTP block;
  `--spec-type none` / `--no-draft` turns it off): one token drafted and verified per pass, same output.
  Decode with it, 200 tokens after prompts of 83 / 2066 / 8210 tokens: 93 / 92 / 89 tok/s greedy
  (original fork with `--spec-draft-n-max 1`: 91 / 89 / 86).

### Agentic serving as it was built (since merged into `main`)

Serving a coding harness that runs subagents: several sequences per GPU pass, a scheduler, and a
prefix cache shared between requests. Design: `docs/agentic-serving.md`.

- `crates/decodrs-sched`: page allocator, prefix tree of checkpoints, scheduler, and the
  `BatchForward` trait they sit on, tested against a fake model (every request must produce the
  tokens it produces alone, under any interleaving).
- `bench/agentbench.py`: replays a lead agent and a burst of subagents against any
  OpenAI-compatible server and reports the wall time of the whole session.
- Kernels: an exact multi-row ternary mat-vec (`ptq_rows3`..`16`), bit-identical per row to the
  one-row kernel, plus per-row RoPE and arg-max. Measured on the real model (RTX 3080, no
  drafting), tokens per second summed over the sequences in a pass: 72 at one sequence, 140 at
  four, 158 at eight, flat beyond. Exact arithmetic therefore tops out near 2.2x one stream.
- A fixed-point decode regime (`ptq_fx`, selected with `DECODRS_FIXED_POINT=1`; exact stays the
  default): 69 at one sequence, 221 at four, 346 at eight, 430 at sixteen, with every row
  bit-identical to the same sequence alone in that regime. Against exact decode it produced the
  same token at all 5,481 teacher-forced steps tested (greedy, contexts up to about 3,400 tokens),
  and it is as close to the original server's outputs as exact decode is. Single stream: about 4%
  slower without drafting, about 11% faster with it.
- On the RTX 3090s: attention through a page table (reading a
  prefix that sequences share once per pass), the GPU model behind `BatchForward`, and
  `decodrs-server -np N` on the scheduler (`--backend gpu2` runs a replica per card). A lead agent and
  six subagents on a 12.6K-token shared prefix: 76.5 s on the single-request server, 53 s on one
  card, 44 s on two. Greedy output matched the single-request server token for token
  on the 16 prompts tried. No drafting in this path yet, so `-np 1` keeps the single-request
  engine. Section 10 of `docs/agentic-serving.md` has the numbers and what was not measured.
- A real agent on that server (opencode 2.4.3, a lead and four subagents writing a small canvas
  game, `bench/opencode_game/`): completed in 46 minutes with a 16K output cap after failing with
  a 4K one; 67% of that time had one request in flight, at 50-58 tok/s. One run per setting;
  section 11 has the numbers, the bug in the result and what was not checked.

### Inkling-2-Mini (2026-12-03)

`decodrs-server -m Inkling-2-Mini-UD-Q4_K_XL.gguf -np 8 -c 65536` serves Inkling-2-Mini
(`inkling2_loop`: an NVFP4 / Q8_0 MoE with a looped core of 48 layer visits) through the agentic
scheduler on one RTX 3090. `--backend gpu2` runs one replica per card.

* Single stream on one card: prefill 1,260-2,064 tok/s against llama.cpp's 373-1,558; decode
  111-116 tok/s against 74-78.
* Agentbench trace: 40.5 s on one card and 31.4 s on two, against 101-103 s for llama.cpp on
  one card.
* opencode writing the game: 381 s on one card, against 1,567 s for llama.cpp. One run each;
  the work differs between runs.
* Weights are verified after upload. A bit flip in resident weights was seen once on GPU 1 (no
  ECC). See the reliability section of `docs/inkling2-port.md`.
* Built, checked and measured: `docs/inkling2-port.md`. The model itself:
  `docs/inkling2-architecture.md`. No vision input, no drafting.

### RTX 3090s (2026-12-02)

- One 3090 uses its own measured launch geometries: decode 101 / 100 / 97 tok/s with drafting.
- Two 3090s: `--backend gpu2` splits the layers between the cards. Prefill of long prompts runs at
  about 2,300 tok/s (1.8x one card); decode is the same as on one card.
- Details, the comparison table and what was not measured: `docs/dual-3090.md`.

## License

Apache License 2.0; see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Model files are not part of
this repository and carry their own licenses.
