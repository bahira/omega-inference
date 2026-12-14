"""cProfile of one expert_argmax call on the real Qwen head (which part costs)."""
import cProfile
import pstats
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from omega_inference.core import expert_argmax  # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B"; HS, WS, D, K = 2 ** 9, 2 ** 11, 1, 8
tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.float32)
model.eval()
W = model.lm_head.weight.detach().float().numpy()
b = model.lm_head.bias.detach().float().numpy() if model.lm_head.bias is not None else np.zeros(W.shape[0])
wq = np.rint(W * WS).astype(np.int64); bq = np.rint(b * WS).astype(np.int64)
V, H = wq.shape; Hs = H // K
ids = tok("The capital of France is", return_tensors="pt").input_ids
with torch.no_grad():
    h = model(ids, output_hidden_states=True).hidden_states[-1][0, -1].float().numpy()
hq = np.rint(h * HS).astype(np.int64)
Wt = np.ascontiguousarray(wq.T)
ra = [np.abs(wq[:, k * Hs:(k + 1) * Hs]).sum(axis=1) for k in range(K)]
lo = np.empty((K, V), np.int64); hi = np.empty((K, V), np.int64)
for k in range(K):
    sl = slice(k * Hs, (k + 1) * Hs); zk = hq[sl] @ Wt[sl]
    lo[k] = zk - D * ra[k]; hi[k] = zk + D * ra[k]
lo[0] += bq; hi[0] += bq
experts = [lambda k=k: hq[k * Hs:(k + 1) * Hs] @ Wt[k * Hs:(k + 1) * Hs] for k in range(K)]
bx = [(lo[k], hi[k]) for k in range(K)]; centers = [(lo[k] + hi[k]) // 2 for k in range(K)]
pr = cProfile.Profile(); pr.enable()
w, cnt = expert_argmax([1] * K, experts, 0, bq, boxes=bx, centers=centers)
pr.disable()
print(f"winner {w} evals {cnt}")
pstats.Stats(pr).sort_stats("cumulative").print_stats(14)
