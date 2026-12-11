"""XPv4-style page bounds on a real LM head: exact integer pruning, measured.

Qwen2.5-0.5B (cached locally), last-position hidden states over several prompts.
The vocabulary is grouped into pages of consecutive tokens after sorting by the
projection on the first weight direction. Each page stores the exact integer box
[L, U] of its token weights, so for a query h the page upper bound is

    UB(page) = max_j b_j + sum_d max(h_d L_d, h_d U_d)

which is an exact integer upper bound of every score in the page (no float, no
epsilon). Pages are scanned by decreasing UB, tokens inside an opened page are
scored exactly, and the scan stops when the next page UB cannot beat the best
exact score. The winner is checked against the dense argmax on every prompt.

Usage: python benchmarks/real_model_page_bounds.py [page_size ...]
"""
import sys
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
    "Paris is known for its",
    "The function that returns the length of a list in Python is",
    "Water boils at a temperature of",
    "The author of Romeo and Juliet is",
    "A neural network is trained by",
    "The largest ocean on Earth is",
    "One plus one equals",
    "The planet closest to the sun is",
]

tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.float32)
model.eval()
W = model.lm_head.weight.detach().float().numpy()
b = (model.lm_head.bias.detach().float().numpy() if model.lm_head.bias is not None else np.zeros(W.shape[0]))
HS, WS = 2 ** 9, 2 ** 11
wq = np.rint(W * WS).astype(np.int64)
bq = np.rint(b * WS).astype(np.int64)
V, H = wq.shape

hs = []
with torch.no_grad():
    for t in PROMPTS:
        ids = tok(t, return_tensors="pt").input_ids
        o = model(ids, output_hidden_states=True)
        hs.append(o.hidden_states[-1][0, -1].float().numpy())
hq = np.rint(np.array(hs) * HS).astype(np.int64)
print(f"model {MODEL} | V {V} | H {H} | prompts {len(PROMPTS)}")

z_all = bq[None] + hq @ wq.T
truth = z_all.argmax(axis=1)

# order tokens by their projection on the dominant weight direction
pc = W.T @ np.ones(V) / V
order = np.argsort(-(W @ pc))
wq_s, bq_s = wq[order], bq[order]

for PS in [int(a) for a in sys.argv[1:]] or [32, 64, 128, 256]:
    pages = [order[i:i + PS] for i in range(0, V, PS)]
    idx = [np.arange(i, min(i + PS, V)) for i in range(0, V, PS)]
    # exact integer box per page, in sorted order
    L = np.array([wq_s[i].min(axis=0) for i in idx])
    U = np.array([wq_s[i].max(axis=0) for i in idx])
    C = (L + U) // 2
    R = np.array([np.ceil(np.sqrt(((U[k] - L[k]).astype(np.float64) ** 2).sum())) for k in range(len(idx))])
    bmax = np.array([bq_s[i].max() for i in idx])
    evaluated = 0
    mism = 0
    t0 = time.perf_counter()
    for q, t in zip(hq, truth):
        box = np.maximum(q[None] * L, q[None] * U).sum(axis=1)
        ball = (C @ q) + (np.abs(q)[None, :] * R[:, None]).sum(axis=1)
        ub = bmax + np.minimum(box, ball)
        porder = np.argsort(-ub)
        best, best_j = -np.inf, -1
        for pi in porder:
            if ub[pi] < best:
                break
            jj = pages[pi]
            sc = bq[jj] + wq[jj] @ q
            evaluated += len(jj)
            m = sc.argmax()
            if sc[m] > best:
                best, best_j = sc[m], jj[m]
        mism += best_j != t
    dt = time.perf_counter() - t0
    print({"page_size": PS, "pages": len(pages), "tokens_evaluated": evaluated, "dense_tokens": V * len(PROMPTS),
           "fraction": round(evaluated / (V * len(PROMPTS)), 4), "mismatches": int(mism), "ms_per_prompt": round(1000 * dt / len(PROMPTS), 2)})
