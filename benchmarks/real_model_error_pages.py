"""Prune the real LM head with a *proven* rounding-error-aware page bound.

Combines three earlier pieces: exact integer page boxes (real_model_page_bounds.py),
the proven error term of the integer certificate (real_model_rounded_bounds.py), and
the SimHash+Gray ordering (real_model_reorder.py).

For scores s_j = b_j + sum_i W[j,i] h[i], with W = wq/S + ew and h = hq/Sx + eh:

    S*Sx*s_j in [z_j + o_j - E_j, z_j + o_j + E_j],   z_j = wq[j] . hq

For a page (a set of tokens with row box [L, U]):

    max_j (o_j + z_j + E_j) <= bmax + sum_d max(q_d L_d, q_d U_d) + E_page

so a page can be dropped as soon as that bound is below the best token's lower
end. Only opened pages pay for exact scores: the argmax is still *proven*, but
far fewer than V tokens are evaluated.

Measures per prompt: tokens evaluated / V, pages opened, proof margin, ms, and
what the error term costs (the same count with E = 0, which is NOT a valid
proof - an ablation only).

Usage: python benchmarks/real_model_error_pages.py [--json out.json]
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B"
PROMPTS = [
    "The capital of France is",
    "The largest planet in the solar system is",
    "In 1969, humans first landed on",
    "The chemical symbol for gold is",
    "My favorite kind of music is",
    "The quick brown fox jumps over",
    "Once upon a time there was a",
    "The speed of light in a vacuum is",
]
S, Sx = 2 ** 13, 2 ** 10
ap = argparse.ArgumentParser()
ap.add_argument("--page-size", type=int, default=64)
ap.add_argument("--json")
args = ap.parse_args()
PAGE_SIZE = args.page_size

tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.float32)
model.eval()
W = model.lm_head.weight.detach().float().numpy().astype(np.float64)
b = (model.lm_head.bias.detach().float().numpy() if model.lm_head.bias is not None
     else np.zeros(W.shape[0])).astype(np.float64)
V, H = W.shape
wq = np.rint(W * S).astype(np.int64)
bq = np.rint(b * S * Sx).astype(np.int64)
row_abs = np.abs(W).sum(axis=1)

# SimHash + Gray ordering (the best measured order), then fixed-size pages
rng = np.random.default_rng(0)
R = rng.standard_normal((64, H))
key = ((W @ R.T) > 0).astype(np.uint64) @ (np.uint64(1) << np.arange(64, dtype=np.uint64))
order = np.argsort(key ^ (key >> np.uint64(1)))
wq_s, bq_s, ra_s = wq[order], bq[order], row_abs[order]
starts = list(range(0, V, PAGE_SIZE))
L = np.array([wq_s[i:i + PAGE_SIZE].min(axis=0) for i in starts])
U = np.array([wq_s[i:i + PAGE_SIZE].max(axis=0) for i in starts])
bmax = np.array([bq_s[i:i + PAGE_SIZE].max() for i in starts])
ramax = np.array([ra_s[i:i + PAGE_SIZE].max() for i in starts])
pages = [order[i:i + PAGE_SIZE] for i in starts]
print(f"model {MODEL} | V {V} | H {H} | pages {len(pages)} of {PAGE_SIZE} | S*Sx 2^{int(np.log2(S * Sx))}")

hs = []
with torch.no_grad():
    for t in PROMPTS:
        ids = tok(t, return_tensors="pt").input_ids
        o = model(ids, output_hidden_states=True)
        hs.append(o.hidden_states[-1][0, -1].float().numpy().astype(np.float64))
    logits = [model(tok(t, return_tensors="pt").input_ids).logits[0, -1].float().numpy() for t in PROMPTS]

rows = []
for prompt, h, lg in zip(PROMPTS, hs, logits):
    hq = np.rint(h * Sx).astype(np.int64)
    h_abs = np.abs(h).sum()
    q = hq
    t0 = time.perf_counter()
    box = np.maximum(q[None, :] * L, q[None, :] * U).sum(axis=1)
    E_page = np.ceil(ramax * (S / 2) + np.full(len(starts), h_abs * (Sx / 2) + H / 4)).astype(np.int64) + 1
    ub = bmax + box + E_page
    ub_noerr = bmax + box
    porder = np.argsort(-ub)
    # evaluate the first page, then scan in UB order
    evaluated = 0
    opened = 0
    best, a = None, -1
    lo_a = None
    stop = None
    for pi in porder:
        if lo_a is not None and ub[pi] < lo_a - 1:
            stop = pi
            break
        jj = pages[pi]
        z = wq[jj] @ q
        E = np.ceil(row_abs[jj] * (S / 2) + np.full(len(jj), h_abs * (Sx / 2) + H / 4)).astype(np.int64) + 1
        lo = bq[jj] + z - E
        hi = bq[jj] + z + E
        evaluated += len(jj)
        opened += 1
        k = int(np.argmax(bq[jj] + z))
        if best is None or bq[jj][k] + z[k] > best:
            best, a, lo_a = bq[jj][k] + z[k], int(jj[k]), int(lo[k])
    dt = time.perf_counter() - t0
    # final proof: every evaluated token, and every pruned page, clears a
    proven = True
    tightest = None
    for pi in porder:
        if pi == stop:
            break
        jj = pages[pi]
        z = wq[jj] @ q
        E = np.ceil(row_abs[jj] * (S / 2) + np.full(len(jj), h_abs * (Sx / 2) + H / 4)).astype(np.int64) + 1
        hi = bq[jj] + z + E
        others = jj != a
        gaps = lo_a - np.where(jj[others] < a, 1, 0) - hi[others]
        if np.any(gaps < 0):
            proven = False
        if len(gaps):
            g = int(gaps.min())
            tightest = g if tightest is None else min(tightest, g)
    if stop is not None:
        for pi in porder[np.where(porder == stop)[0][0]:]:
            if ub[pi] >= lo_a - 1:
                proven = False
    pruned_noerr = int(np.sum(ub_noerr < lo_a - 1))
    row = {"prompt": prompt[:40], "tokens_evaluated": evaluated, "fraction": round(evaluated / V, 4),
           "pages_opened": opened, "pages": len(starts), "proven": bool(proven),
           "tightest_gap": tightest,
           "winner": a, "float_argmax": int(np.argmax(lg)), "winner_matches_float": a == int(np.argmax(lg)),
           "pages_prunable_without_E": pruned_noerr, "ms": round(1000 * dt, 2)}
    rows.append(row)
    print(json.dumps(row))

fractions = [r["fraction"] for r in rows]
summary = {"mean_fraction": round(statistics.mean(fractions), 4),
           "proven_all": all(r["proven"] for r in rows),
           "winner_matches_float": sum(r["winner_matches_float"] for r in rows),
           "prompts": len(rows),
           "median_ms": round(statistics.median(r["ms"] for r in rows), 2)}
print(json.dumps(summary))
