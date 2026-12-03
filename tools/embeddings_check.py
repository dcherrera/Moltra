#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
"""Black-box check of a running serve's POST /v1/embeddings (stdlib only).

  tools/embeddings_check.py http://127.0.0.1:8080 <model> [--key KEY] [--negative]

Checks: one vector per input, documented dimension, unit length; the same text
gives the bit-identical vector alone, inside a batch, and in reversed order;
base64 decodes to the float vector; `dimensions` keeps the first N components,
re-normalised; refusals (empty input, token ids, bad encoding_format,
oversized dimensions, chat on an embedding model) are 4xx with the documented
codes. With --key every request carries the gateway bearer key.
--negative perturbs one returned float before the determinism compare, to show
the compare can fail (expect exit 1). Exit 0 when every check passes.
"""
import argparse
import base64
import json
import math
import struct
import sys
import time
import urllib.error
import urllib.request

TEXTS = [
    "Week 6 of writing my own inference engine in plain C.",
    "Small law office here. We'd pay for a box we plug in.",
    "Ünïcödé, emoji 🚀 and CJK 你好 in one line.",
    "a",
]

failures = []


def check(cond, what):
    print(("ok   " if cond else "FAIL ") + what)
    if not cond:
        failures.append(what)


def post(base, path, body, key):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(base.rstrip("/") + path, json.dumps(body).encode(), headers)
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def embed(a, inputs, **extra):
    status, d = post(a.base, "/v1/embeddings", {"model": a.model, "input": inputs, **extra}, a.key)
    if status != 200:
        raise SystemExit("embeddings returned %d: %s" % (status, d))
    return d


def vectors(d):
    return [e["embedding"] for e in sorted(d["data"], key=lambda e: e["index"])]


def check_shape(a):
    d = embed(a, TEXTS)
    vs = vectors(d)
    dim = len(vs[0])
    check(d["object"] == "list" and len(vs) == len(TEXTS), "one vector per input")
    check(all(len(v) == dim for v in vs), "dimension %d on every vector" % dim)
    check(all(abs(math.sqrt(sum(x * x for x in v)) - 1) < 1e-5 for v in vs), "unit length")
    u = d["usage"]
    check(u["prompt_tokens"] > len(TEXTS) and u["prompt_tokens"] == u["total_tokens"],
          "usage counts tokens (%d)" % u["prompt_tokens"])
    return vs, dim


def check_determinism(a, batch):
    alone = [vectors(embed(a, t))[0] for t in TEXTS]
    rev = list(reversed(vectors(embed(a, list(reversed(TEXTS))))))
    if a.negative:
        rev[0][0] += 1e-6
    check(alone == batch, "alone == in a batch (bit-identical)")
    check(rev == batch, "reversed batch == batch (bit-identical)")


def check_formats(a, batch, dim):
    b64 = vectors(embed(a, TEXTS[:2], encoding_format="base64"))
    dec = [list(struct.unpack("<%df" % dim, base64.b64decode(s))) for s in b64]
    as_f32 = [list(struct.unpack("<%df" % dim, struct.pack("<%df" % dim, *v))) for v in batch[:2]]
    check(dec == as_f32, "base64 decodes to the float vectors (as float32)")
    keep = min(256, dim)
    cut = vectors(embed(a, TEXTS[:1], dimensions=keep))[0]
    full = batch[0][:keep]
    n = math.sqrt(sum(x * x for x in full))
    check(len(cut) == keep and max(abs(x - y / n) for x, y in zip(cut, full)) < 1e-6,
          "dimensions=%d keeps the first %d, re-normalised" % (keep, keep))


def check_refusals(a, dim):
    cases = [
        ({"input": ""}, 400, "invalid_input"),
        ({"input": []}, 400, "invalid_input"),
        ({"input": [1, 2, 3]}, 400, "unsupported_parameter"),
        ({"input": "x", "encoding_format": "int8"}, 400, "unsupported_parameter"),
        ({"input": "x", "dimensions": dim + 1}, 400, "invalid_value"),
        ({}, 400, "missing_required_parameter"),
    ]
    for body, status, code in cases:
        got, d = post(a.base, "/v1/embeddings", {"model": a.model, **body}, a.key)
        err = d.get("error", {})
        check(got == status and err.get("code") == code,
              "refuse %s -> %d %s (got %d %s)" % (json.dumps(body), status, code, got,
                                                   err.get("code")))
    got, d = post(a.base, "/v1/chat/completions",
                  {"model": a.model, "messages": [{"role": "user", "content": "hi"}]}, a.key)
    check(got == 400 and d.get("error", {}).get("code") == "model_not_supported",
          "chat on an embedding model -> 400 model_not_supported (got %d)" % got)


def measure(a):
    posts = [TEXTS[i % 3] + " #%d" % i for i in range(32)]
    t0 = time.time()
    d = embed(a, posts)
    dt = time.time() - t0
    print("measure: %d inputs, %d tokens in %.2f s: %.1f inputs/s, %.0f tok/s" %
          (len(posts), d["usage"]["prompt_tokens"], dt, len(posts) / dt,
           d["usage"]["prompt_tokens"] / dt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("model")
    ap.add_argument("--key")
    ap.add_argument("--negative", action="store_true")
    a = ap.parse_args()
    batch, dim = check_shape(a)
    check_determinism(a, batch)
    check_formats(a, batch, dim)
    check_refusals(a, dim)
    measure(a)
    print("%d failures" % len(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
