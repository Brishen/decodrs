#!/usr/bin/env python3
"""Capture llama-server reference fixtures for a qwen35 model.

usage: capture_qwen35_fixtures.py URL OUT_DIR --text-from DIR [--images DIR --system FILE --user TEXT] [--no-think]

Text: replays the prompt ids of an existing fixture set (`DIR/next_token_top20.json`
and `DIR/greedy_300.json`, same tokenizer) and writes the same two files to
OUT_DIR with this server's top-20 / greedy-300 continuation.

Images (with --images): one `/v1/chat/completions` request per `*.png` in DIR,
system prompt from --system, the image then --user as the user turn, temperature
0, 64 tokens, and writes OUT_DIR/reference.json in the format
`tests/gliese27_vision.rs` reads (prompt_rendered, prompt_tokens, top20, gen).
"""
import argparse, base64, json, os, sys, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("url")
ap.add_argument("out")
ap.add_argument("--text-from", required=True)
ap.add_argument("--images")
ap.add_argument("--system")
ap.add_argument("--user", default="Classify this image.")
ap.add_argument("--no-think", action="store_true")
a = ap.parse_args()
U = a.url.rstrip("/")


def post(p, b):
    r = urllib.request.Request(U + p, json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=900))


def top(probs):
    return [[t["id"], t["logprob"]] for t in probs]


os.makedirs(a.out, exist_ok=True)
props = json.load(urllib.request.urlopen(U + "/props"))
model = os.path.basename(props.get("model_path", "?"))

src = json.load(open(os.path.join(a.text_from, "next_token_top20.json")))
req = {"n_predict": 1, "temperature": 0, "n_probs": 20, "cache_prompt": False, "post_sampling_probs": False}
cases = {}
for name, c in src["cases"].items():
    ids = c["prompt_ids"]
    d = post("/completion", dict(req, prompt=ids))
    assert d["tokens_evaluated"] == len(ids), f"{name}: {d['tokens_evaluated']} evaluated, {len(ids)} sent (BOS added?)"
    cases[name] = {"n_prompt": len(ids), "prompt_ids": ids, "top20": top(d["completion_probabilities"][0]["top_logprobs"])}
    print(f"next-token {name}: {len(ids)} tokens, top {cases[name]['top20'][0]}", file=sys.stderr)
json.dump({"request": dict(req, prompt="<ids>"), "note": f"llama-server (build-cuda-native) on {model}, -sm layer over 2x RTX 3090. top20 = [[token_id, logprob], ...]", "cases": cases},
          open(os.path.join(a.out, "next_token_top20.json"), "w"), indent=1)

src = json.load(open(os.path.join(a.text_from, "greedy_300.json")))
req = {"n_predict": 300, "temperature": 0, "n_probs": 2, "cache_prompt": False}
cases = {}
for name, c in src["cases"].items():
    ids = c["prompt_ids"]
    d = post("/completion", dict(req, prompt=ids, return_tokens=True))
    cases[name] = {"n_prompt": len(ids), "prompt_ids": ids, "gen": d["tokens"], "text": d["content"],
                   "top2": [top(p["top_logprobs"]) for p in d["completion_probabilities"]],
                   "decode_tok_s": d["timings"]["predicted_per_second"]}
    print(f"greedy {name}: {len(d['tokens'])} tokens, {d['timings']['predicted_per_second']:.1f} tok/s", file=sys.stderr)
json.dump({"request": req, "note": "greedy continuation; top2 per generated token", "cases": cases},
          open(os.path.join(a.out, "greedy_300.json"), "w"), indent=1)

if a.images:
    system = open(a.system).read().strip()
    cases = {}
    for f in sorted(os.listdir(a.images)):
        if not f.endswith(".png"):
            continue
        uri = "data:image/png;base64," + base64.b64encode(open(os.path.join(a.images, f), "rb").read()).decode()
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": a.user}]}]
        kw = {"chat_template_kwargs": {"enable_thinking": False}} if a.no_think else {}
        rendered = post("/apply-template", dict(messages=msgs, **kw))["prompt"]
        d = post("/v1/chat/completions", dict(messages=msgs, temperature=0, max_tokens=64, logprobs=True, top_logprobs=20, cache_prompt=False, **kw))
        lp = d["choices"][0]["logprobs"]["content"]
        cases[f] = {"prompt_rendered": rendered, "prompt_tokens": d["usage"]["prompt_tokens"],
                    "top20": [[t["token"], t["logprob"], t["bytes"]] for t in lp[0]["top_logprobs"]],
                    "gen": [[t["token"], t["logprob"], [[u["token"], u["logprob"]] for u in t["top_logprobs"][:2]]] for t in lp],
                    "content": d["choices"][0]["message"].get("content", ""),
                    "reasoning": d["choices"][0]["message"].get("reasoning_content", ""), "timings": d.get("timings")}
        print(f"image {f}: {d['usage']['prompt_tokens']} prompt tokens: {cases[f]['content'][:80]!r}", file=sys.stderr)
    json.dump({"note": f"llama-server (build-cuda-native) + {os.path.basename(a.images)} images, -sm layer, 2x RTX 3090, default image limits. "
               f"/v1/chat/completions, temperature 0{', thinking off' if a.no_think else ''}. top20 = first generated token's top_logprobs; "
               "gen = 64-token greedy content; prompt_tokens includes the image tokens.", "cases": cases},
              open(os.path.join(a.out, "reference.json"), "w"), indent=1)
