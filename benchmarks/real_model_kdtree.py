"""XPv4-style hierarchical page bounds (k-d tree) on a real LM head, exact and measured.

Qwen2.5-0.5B (cached locally). Tokens are the points (their output weight vector),
the vocabulary is split recursively along the dimension of largest spread, and
every node stores the exact integer box [L, U] of its tokens. For a query h:
    UB(node) = max b_j + sum_d max(h_d L_d, h_d U_d)
is an exact integer upper bound of every score in the node. The traversal opens
children by decreasing UB and stops a subtree once UB < best exact score, so the
winner is exactly the dense argmax. Compared to flat pages, the hierarchy makes
the boxes tight exactly where the query needs it.

Usage: python benchmarks/real_model_kdtree.py [leaf_size ...]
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
        hs.append(model(ids, output_hidden_states=True).hidden_states[-1][0, -1].float().numpy())
hq = np.rint(np.array(hs) * HS).astype(np.int64)
truth = (bq[None] + hq @ wq.T).argmax(axis=1)
print(f"model {MODEL} | V {V} | H {H} | prompts {len(PROMPTS)}")


def build(idx, leaf, nodes):
    L = wq[idx].min(axis=0)
    U = wq[idx].max(axis=0)
    node = {"id": len(nodes), "idx": idx, "L": L, "U": U, "bmax": bq[idx].max(), "kids": []}
    nodes.append(node)
    if len(idx) <= leaf:
        return node["id"]
    d = int(np.argmax(U - L))
    part = np.argsort(wq[idx][:, d], kind="stable")
    half = len(idx) // 2
    node["kids"] = [build(idx[part[:half]], leaf, nodes), build(idx[part[half:]], leaf, nodes)]
    return node["id"]


for leaf in [int(a) for a in sys.argv[1:]] or [16]:
    nodes = []
    t0 = time.perf_counter()
    build(np.arange(V), leaf, nodes)
    build_s = time.perf_counter() - t0
    evaluated, opened, mism = 0, 0, 0
    t0 = time.perf_counter()
    for q, t in zip(hq, truth):
        stack = [0]
        best = -10 ** 30
        best_j = -1
        while stack:
            ni = stack.pop()
            nd = nodes[ni]
            ub = nd["bmax"] + int(np.maximum(q * nd["L"], q * nd["U"]).sum())
            if ub < best:
                continue
            opened += 1
            if not nd["kids"]:
                jj = nd["idx"]
                sc = bq[jj] + wq[jj] @ q
                evaluated += len(jj)
                m = int(sc.argmax())
                if sc[m] > best:
                    best, best_j = int(sc[m]), int(jj[m])
            else:
                kids = nd["kids"]
                ubs = [nodes[k]["bmax"] + int(np.maximum(q * nodes[k]["L"], q * nodes[k]["U"]).sum()) for k in kids]
                stack.extend([k for _, k in sorted(zip(ubs, kids), reverse=True)])
        mism += best_j != t
    dt = time.perf_counter() - t0
    print({"leaf": leaf, "nodes": len(nodes), "build_s": round(build_s, 2),
           "tokens_evaluated": evaluated, "dense_tokens": V * len(PROMPTS),
           "fraction": round(evaluated / (V * len(PROMPTS)), 4), "nodes_opened": opened,
           "mismatches": int(mism), "ms_per_prompt": round(1000 * dt / len(PROMPTS), 2)})
