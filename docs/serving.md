# Serving decodrs: build, configure, run as a service, connect clients

`decodrs-server` is one binary that serves an OpenAI-compatible HTTP API (the subset of
`llama-server --jinja` that coding clients such as opencode use).

## 1. Build

Needs Rust, an NVIDIA driver (`libcuda.so.1`), and optionally `ptxas` (set `PTXAS`; default
`/opt/cuda/bin/ptxas`; without it the driver JIT-compiles the PTX). No CUDA runtime libraries are used.

```bash
cargo build --release -p decodrs-server
./target/release/decodrs-server -m /models/model.gguf -c 65536 --port 8080
```

`--mock` serves a scripted fake model and `--backend cpu` the slow CPU reference; neither touches a GPU.

## 2. Options

Every option is a command-line flag and a config-file key of the same name (section 3).

**Network**

| Option | Default | Meaning |
|---|---|---|
| `--host` | `127.0.0.1` | Address to listen on. `0.0.0.0` serves the network; without `--api-key` (or `--tls-client-ca`) a warning is printed. |
| `--port` | `8080` | Port. |
| `--tls-cert FILE` | none | PEM certificate chain for native HTTPS (alias `--ssl-cert-file`; requires `--tls-key`; hot-reloaded on update; section 4a). Env `DECODRS_TLS_CERT`. |
| `--tls-key FILE` | none | PEM private key for native HTTPS (alias `--ssl-key-file`; requires `--tls-cert`; PKCS#8, PKCS#1 RSA, or SEC1 EC). Env `DECODRS_TLS_KEY`. |
| `--tls-client-ca FILE` | none | PEM CA bundle to require and verify client certificates (mutual TLS; requires `--tls-cert` and `--tls-key`). Env `DECODRS_TLS_CLIENT_CA`. |
| `--max-tokens-cap N` | none | Most tokens any request may generate. A larger `max_tokens` is clamped, and a request without one gets the context left, up to N. |
| `--request-timeout SECONDS` | none | Stop a generation after this long (section 6a). Fractions allowed. |
| `--api-key KEY` | none | Require `Authorization: Bearer KEY` or `x-api-key: KEY` (section 4). Accepts `label:secret` or bare `secret`; repeat or comma-separate. Env `DECODRS_API_KEY`. |
| `--api-key-file FILE` | none | Hot-reloadable file of API keys (one `label:secret` or bare `secret` per line, `#` comments ignored). Add or revoke keys without restarting. Env `DECODRS_API_KEY_FILE`. |
| `--generate-api-key` | off | Generate a fresh 256-bit API key (`sk-...`) on startup and print it once to stderr. Can be combined with `--api-key` or `--api-key-file`. |
| `--cors-origin ORIGIN` | none | Allowed CORS origins (`*` or exact origins; repeat or comma-separate). Handles `OPTIONS` preflight before auth. Env `DECODRS_CORS_ORIGIN`. |
| `--rate-limit-rpm N` | none | Per-key sliding-window rate limit (requests per minute; `429` when exceeded). Env `DECODRS_RATE_LIMIT_RPM`. |
| `--max-concurrent-per-key N` | none | Max concurrent in-flight requests per API key (`429` when exceeded; held across SSE streams). Env `DECODRS_MAX_CONCURRENT_PER_KEY`. |

**Model**

| Option | Default | Meaning |
|---|---|---|
| `-m, --model` | none | GGUF path. Required unless `--mock`. |
| `-a, --alias` | file name | Name reported by `/v1/models`; clients put it in the `model` field. |

**Capacity**

| Option | Default | Meaning |
|---|---|---|
| `-c, --ctx` | `4096` | Context in tokens. With `--parallel 1` the one slot's context; with more, the longest sequence. |
| `--parallel`, `-np` | `1` | Slots (section 7). |
| `--backend` | `gpu` | `cpu`, `gpu` (one card), `gpu2` (two cards). |
| `--route` | `balance` | `--parallel` > 1 on two cards: `affinity` or `balance`. |
| `--no-mirror` | off | `--parallel` > 1 on two cards: do not warm the idle card with a long prompt. |
| `--no-shared-attention` | off | `--parallel` > 1: each decode row reads its whole cache. |
| `--mixed-rows` | `128` | `--parallel` > 1: rows per pass while a sequence generates. More rows read prompts faster and slow generating sequences. |

**Sampling defaults** (a request's own fields win)

| Option | Default | Meaning |
|---|---|---|
| `--temp` | `1.0` | Temperature. |
| `--top-p` | `0.95` | Top-p. |
| `--top-k` | `20` | Top-k, 0 = off. |
| `--min-p` | `0.05` | Min-p, 0 = off. |

**Reasoning**

| Option | Default | Meaning |
|---|---|---|
| `--reasoning-effort` | `medium` | Given to the chat template: `low`, `medium`, `xhigh`, or `default` (template default). |
| `--reasoning` | `auto` | Thinking `on`, `off`, `auto`. |
| `--reasoning-format` | `deepseek` | `deepseek`: thinking in `reasoning_content`; `none`: inline in `content`. |

**Prompt cache and drafting**

| Option | Default | Meaning |
|---|---|---|
| `--snapshots` | `8` | Recurrent-state snapshots (about 157 MB of VRAM each) for `--parallel 1`. 0 = reuse only the live state. |
| `--snapshot-interval` | `4096` | Snapshot every N positions during long prefills, 0 = off. |
| `--prefill-chunk` | 512 (4096 on `gpu2`) | Tokens per forward call while reading the prompt. |
| `--spec-type` | `draft-mtp` if the model has the head | `none` turns drafting off. |
| `--spec-draft-n-max` | `1` | Tokens drafted per step; 0 = off; more than one only on `gpu2`. |
| `--no-draft` | off | Same as `--spec-type none`. |

**Configuration and diagnostics**

| Option | Default | Meaning |
|---|---|---|
| `--config FILE` | search path | YAML defaults (section 3). Env `DECODRS_CONFIG`. |
| `--print-config` | off | Print the effective settings as YAML and exit. |
| `--model-load-timeout` | `900` | With `models:` (section 3a): seconds a model may take to load. |
| `--model-idle-timeout` | unset | With `models:` (section 3a): unload the model after this many seconds without requests. |
| `--log-level` | `normal` | `quiet`: start-up lines and errors only. `normal`: also the per-request timing lines (as before). `debug`: also an access line per request and a note per generation. |
| `--log-requests` | off | Log request bodies and rendered prompts to stderr (they contain your code). |
| `--mock`, `--mock-delay-ms` | off, `0` | Fake model, with a per-token delay. |

llama-server flags `-ngl`, `-fa`, `-ctk`, `-ctv`, `--jinja` are accepted and ignored.

## 3. Config file

A flat YAML map; keys are the long option names, with dashes or underscores. Booleans for flags, a
list or `"a,b"` for repeatable options. Start from `contrib/config.example.yaml`, or let the server
write one from what you run now: `decodrs-server -m model.gguf -c 65536 --print-config > config.yaml`.

```yaml
host: 127.0.0.1
port: 8080
model: /models/model.gguf
alias: decodrs
ctx: 65536
backend: gpu2
parallel: 8
```

**Where it is read from**, first match wins: `--config FILE`, env `DECODRS_CONFIG`, `./config.yaml`,
`$XDG_CONFIG_HOME/decodrs/config.yaml` (or `~/.config/decodrs/config.yaml`). No file is fine; a file
named explicitly that does not exist is an error. The start-up log says which file was loaded.

**Precedence:** command line, then environment variables (`DECODRS_CONFIG`, `DECODRS_API_KEY`), then
the config file, then the built-in default. An unknown key is an error naming the key and the file; a
value of the wrong type gets the usual option error. Every option, including ones added later, is
configurable: the file's entries are turned into arguments in front of the real ones before parsing
(`crates/decodrs-server/src/config.rs`). `--print-config` leaves the API key out.

### 3a. Several models: swapping

A `models:` map in the config file makes the server a router for those models, loaded one at a
time. Each model runs in a `decodrs-server` of its own on a free loopback port, and the router passes
requests through to it. Stopping that process is what frees the model's memory, so swapping cannot
leave a model's memory behind for the next one.

```yaml
host: 127.0.0.1
port: 8080
temp: 0.7              # top-level options apply to every model
models:
  vigor:
    model: /models/VIGOR-27B.Q5_K_M.gguf
    mmproj: /models/VIGOR-27B.mmproj-bf16.gguf
    backend: gpu2
    ctx: 32768
  qwen4:
    model: /models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
    backend: gpu2
    parallel: 8
  small: /models/qwen3-0.6b-q8_0.gguf   # just a path: the shared options only
```

Each entry takes any option of a model (section 2). Its own values win over the router's command
line, which wins over the top-level keys. The router's own settings (`host`, `port`, `tls-cert`, `tls-key`, `tls-client-ca`, `api-key`,
`api-key-file`, `generate-api-key`, `cors-origin`, `rate-limit-rpm`, `max-concurrent-per-key`, `alias`,
`model-load-timeout`, `model-idle-timeout`) are not valid
in an entry: the router terminates TLS and checks keys and limits itself, and the name of the entry is the model's
name. The models' servers get no API key or TLS settings, and they listen on loopback only.

- **Choosing a model**: the `model` field of a request (`?model=` for a GET such as `/props`). A
  name that is not one of the entries gets 404. A request without `model` goes to the loaded model,
  or loads the default one: `-m NAME` (`-m` with a path that matches no entry adds that GGUF as one
  more model), else the first entry.
- **Swapping waits for the requests in flight** (streams included) to finish. Requests that arrive
  during a load wait for it, up to `--model-load-timeout` (900 s), after which they get 503.
- `-m` (or a top-level `model:`) is loaded at start-up; without it, nothing is loaded until a
  request asks for a model.
- **Automatic unload**: with `--model-idle-timeout SECONDS` (or `model_idle_timeout:` at the top of
  the file), a model that no request has used for that long is unloaded, freeing the cards for
  other programs. The timer starts again when a response ends (a long stream is not idle time), and
  the next request loads the model again.
- `GET /v1/models` lists every entry with `"status": {"value": "loaded" | "loading" | "unloaded"}`.
- `POST /models/load {"model": "qwen4"}` loads a model ahead of time; `POST /models/unload
  {"model": "qwen4"}` (or `{}`: whatever is loaded) frees the cards. Both answer `{"success": true}`.
- `/metrics` shows the router's request counters, `decodrs_model_loaded{model=...}` and
  `decodrs_model_loads_total`, `decodrs_model_idle_unloads_total`.
- When the router stops (Ctrl-C, SIGTERM) it stops the model's server first; if it is killed outright,
  the model's server notices within half a second and exits.

## 4. API key, CORS, and per-key limits

Without `--api-key` or `--api-key-file` there is no check. With one or more keys (or a key file),
every route except `/health` and `/v1/health` needs `Authorization: Bearer <key>` or
`x-api-key: <key>`, else the answer is `401` with an OpenAI-style error:

```json
{"error":{"message":"Missing API key: send 'Authorization: Bearer <key>' or 'x-api-key: <key>'.","type":"invalid_request_error","param":null,"code":"invalid_api_key"}}
```

- **Ephemeral startup key (`--generate-api-key`):** Generates a fresh 256-bit `sk-...` key from
  `/dev/urandom` on startup and prints it once to stderr (`srv  llama_server: generated API key: sk-...`).
  Great for ad-hoc sharing sessions; tagged `key="generated"` in metrics/logs without ever logging the
  secret on requests.
- **Named keys & hot-reloadable key file (`--api-key-file` / `DECODRS_API_KEY_FILE`):** Put one
  `label:secret` (or bare `secret`) per line in a `chmod 600` file (blank lines and `#` comments
  are ignored). Edits are picked up automatically on the next request without restarting or
  reloading the model; emptying the file revokes all file-based keys without opening the server.
  Authenticated requests are tagged by `label` in `--log-level debug` access logs and in
  `/metrics` (`decodrs_requests_by_key_total{key="alice",status="200"}`) — secrets are never
  logged.
- **CORS (`--cors-origin` / `DECODRS_CORS_ORIGIN`):** Pass `*` or one or more exact origins
  (e.g. `https://chat.example.com`) for browser-based UIs. `OPTIONS` preflight requests return
  `204` before auth, and CORS headers are attached to normal and error (`401`/`429`) responses.
- **Per-key throttling (`--rate-limit-rpm`, `--max-concurrent-per-key`):** Bounds each key's
  requests per minute (60-second sliding window) and simultaneous active requests (held across
  streaming SSE responses). Excess requests receive `429 Too Many Requests` with `Retry-After`
  and `decodrs_rate_limited_total` increments.

Keys are compared in constant time and never logged. Put keys in `DECODRS_API_KEY` or a `chmod 600`
`--api-key-file` rather than a world-readable file. Listening beyond loopback without a key prints
a warning at start-up. The key authenticates, it does not encrypt: for use across a network enable
native TLS below, or put a reverse proxy (nginx, Caddy) or Tailscale/WireGuard with TLS in front.

### 4a. TLS / HTTPS

Pass `--tls-cert` (alias `--ssl-cert-file`) and `--tls-key` (alias `--ssl-key-file`), or set
`tls_cert` / `tls_key` in `config.yaml` (or `DECODRS_TLS_CERT` / `DECODRS_TLS_KEY`), to serve HTTPS
directly with TLS 1.2/1.3 and HTTP/2 + HTTP/1.1 ALPN negotiation:

```bash
decodrs-server -m /models/model.gguf --host 0.0.0.0 --port 8443 \
  --tls-cert /etc/letsencrypt/live/example.com/fullchain.pem \
  --tls-key /etc/letsencrypt/live/example.com/privkey.pem \
  --api-key-file ~/.config/decodrs/keys.txt
```

- **Fail-fast validation:** The certificate chain, private key (PKCS#8, PKCS#1 RSA, or SEC1 EC),
  and key-to-certificate match are checked at start-up before loading the model. A key file with
  group/world permissions (`mode & 0077 != 0`) logs a warning recommending `chmod 600`.
- **Zero-downtime certificate renewal:** Updated certificate and key files on disk (including
  symlink swaps such as Let's Encrypt / certbot renewals) are picked up automatically on the next
  TLS handshake without restarting the server or unloading GPU models. If one file is written
  before the other (causing a brief mismatch), the server keeps serving the previous valid
  certificate until both files match.
- **Mutual TLS (`--tls-client-ca` / `DECODRS_TLS_CLIENT_CA`):** Provide a PEM CA bundle to require
  every TLS client (including `/health` probes) to present a valid certificate signed by one of
  those CAs. Can be used alone or alongside API keys.
- **Model-swap router (`models:`):** TLS is terminated by the router on its public listener; child
  model processes receive plain HTTP over loopback only.

## 5. Run as a systemd user service

```bash
cargo build --release -p decodrs-server
install -Dm755 target/release/decodrs-server ~/.local/bin/decodrs-server
install -Dm644 contrib/config.example.yaml ~/.config/decodrs/config.yaml   # edit model, ctx, parallel
install -Dm644 contrib/decodrs.service ~/.config/systemd/user/decodrs.service
systemctl --user daemon-reload
systemctl --user enable --now decodrs
journalctl --user -u decodrs -f          # logs; the model load takes a while
```

A user service stops at logout; `loginctl enable-linger $USER` keeps it running and starts it at boot.
The unit restarts the server on failure and reads optional environment (for the key) from
`~/.config/decodrs/env`. After editing the config: `systemctl --user restart decodrs`.

## 6. Connect clients

**Endpoints** (`crates/decodrs-server/src/lib.rs`): `GET /health` (also `/v1/health`), `GET /v1/models`
(also `/models`), `POST /v1/chat/completions` (also `/chat/completions`; streaming and not),
`GET /metrics` (section 6b), `GET /props`, `POST /tokenize`, `POST /detokenize`, `POST /apply-template`. There is no
`/v1/completions` and no embeddings endpoint.

### 6a. Request limits

`--max-tokens-cap` bounds the work one request can ask for. `--request-timeout` bounds how long it can
hold a slot: when the time is up the generation is cancelled through the same path as a client that
disconnects, so the slot is free for the next request at once. The answer is not an error: it ends like a
length limit, with `finish_reason: "length"` and the text produced so far (streamed: a normal final chunk and
`[DONE]`; not streamed: a 200 with the partial message). Clients that handle "length" handle a timeout, and the
partial text is not thrown away. `decodrs_request_timeouts_total` counts them. The deadline is checked
each time a token is generated, so the time the server spends reading a very long prompt before the first token
is not interrupted; the timeout runs from the request's arrival.

### 6b. Metrics

`GET /metrics` serves the Prometheus text format. It needs no key when `--api-key` is not set; with a key
it needs `Authorization: Bearer <key>` like every route except `/health`. Requests are counted when the
response starts, so a stream counts as 200 when it begins.

```
# TYPE decodrs_requests_total counter
decodrs_requests_total{endpoint="/v1/chat/completions",status="200"} 12
decodrs_requests_total{endpoint="/v1/models",status="200"} 1
# TYPE decodrs_requests_in_flight gauge
decodrs_requests_in_flight 2
decodrs_requests_awaiting_first_token 1
decodrs_prompt_tokens_evaluated_total 48211
decodrs_prompt_tokens_cached_total 190340
decodrs_generated_tokens_total 5120
decodrs_request_timeouts_total 0
```

Server numbers: `decodrs_requests_total{endpoint,status}`, `decodrs_requests_in_flight`,
`decodrs_requests_awaiting_first_token` (waiting or reading the prompt; the queue depth of the single-request
engine), `decodrs_prompt_tokens_evaluated_total`, `decodrs_prompt_tokens_cached_total`,
`decodrs_generated_tokens_total`, `decodrs_request_timeouts_total`. With `--parallel` above 1 the scheduler adds
`decodrs_sched_live_sequences`, `decodrs_sched_queued_requests`, `decodrs_sched_checkpoints`,
`decodrs_sched_pool_used_bytes`, `decodrs_sched_pool_free_bytes` and the totals `decodrs_sched_passes_total`,
`_prompt_tokens_total`, `_cached_tokens_total`, `_checkpoints_made_total`, `_evictions_total`,
`_preemptions_total`, `_prefix_waits_total` (one series per card, label `card`, on two cards). They are read
from numbers the scheduler publishes after each pass, so a scrape never waits for the scheduler.

```yaml
# prometheus.yml
scrape_configs:
  - job_name: decodrs
    scrape_interval: 15s
    static_configs:
      - targets: ["127.0.0.1:8080"]
    # with --api-key:
    # authorization: { type: Bearer, credentials: sk-change-me }
```

**opencode**: merge `contrib/opencode.example.json` into `~/.config/opencode/opencode.json`. The
`provider.decodrs.models` key must equal the server's `alias`, and `limit.context` the server's `ctx`.
With no `--api-key`, leave `apiKey` out or put any text.

**curl**

```bash
curl -s http://127.0.0.1:8080/v1/models
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"decodrs","messages":[{"role":"user","content":"Say hi"}]}'
# with --api-key:
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer sk-change-me' \
  -d '{"model":"decodrs","messages":[{"role":"user","content":"Say hi"}],"stream":true}'
```

**OpenAI Python SDK**

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="sk-change-me")  # any text if no key is set
r = client.chat.completions.create(model="decodrs", messages=[{"role": "user", "content": "Say hi"}])
print(r.choices[0].message.content)
```

## 7. `--parallel 1` versus `--parallel N`

`-np 1` is the single-request engine: one request at a time (others wait), with MTP drafting when the
model has the head, and a prompt cache of `--snapshots` snapshots. It gives the best single-stream speed.

`-np N` (N > 1, GPU backends) is the scheduler: up to N sequences advance in each forward pass, and a
prefix cache is shared between requests, so subagents that start from the same system prompt and tool
list read it once. Single-stream speed is a little lower; the total throughput of concurrent agents is
much higher. With `--backend gpu2` there is one replica per card. Design and measurements:
`docs/agentic-serving.md`. Some models (Inkling-2) always use the scheduler.

## 8. Choosing `-c` and `--parallel`

Memory is the weights plus, per sequence, the key/value cache (grows with `-c`) and the recurrent state.
With `-np` > 1 the server sizes a sequence pool from the free memory after the weights and prints the plan
at start-up, for example `sequence pool 9000 MiB = N pages ...; a live sequence or checkpoint takes X MiB;
8 sequences at once`. Read that line: if the pool is small, lower `-c` or `--parallel`. Rules of thumb: set `-c` to what your client uses (opencode `limit.context`),
set `--parallel` to the number of subagents you run at once, and leave a gigabyte or two free for the driver.

## 9. Troubleshooting

- **Model does not fit** (`not enough device memory ...`, or a CUDA out-of-memory error at load): lower
  `-c`, lower `--parallel`, use `--backend gpu2`, or free the cards (`nvidia-smi` shows who holds memory).
- **Port in use** (`cannot bind 127.0.0.1:8080: Address already in use`): another server, or a service
  already running (`systemctl --user status decodrs`); change `port` or stop the other one.
- **Reasoning effort rejected**: the template accepts `low`, `medium`, `xhigh`; use one of them or
  `--reasoning-effort default`.
- **401 from a client**: the server has an `--api-key` (look for "API key required" in the log) and the
  client sends none or another; set the client's `apiKey` / `api_key` to a key the server knows. `/health`
  never needs one, which makes it the way to tell a down server from a rejected key.
- **A request ends early with `finish_reason: "length"`**: `--max-tokens-cap` or `--request-timeout` (see
  `decodrs_request_timeouts_total` in `/metrics`), or the context is full.
- **Config not applied**: the start-up line `config file: ...` names the file used (or `none`);
  `--print-config` shows the result. A flag on the command line, or `DECODRS_*` in the environment, beats the file.
- **Service starts then stops after logout**: `loginctl enable-linger $USER`.
