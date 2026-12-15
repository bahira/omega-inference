"""The exact head matvec through float64 BLAS: same decision, faster kernel.

numpy's int64 matmul is a naive loop; float64 BLAS is blocked and vectorized.
blas_exact.matmul splits both operands into 16-bit limbs, so the product is
exact (asserted bit for bit against the int64 matmul here) while the heavy work
runs in BLAS. Same input, same process, so the comparison is within-run.

Usage: python benchmarks/head_blas.py [--reps 5]
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blas_exact import matmul  # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B"
PROMPT = "The capital of France is"
HS, WS = 2 ** 9, 2 ** 11

ap = argparse.ArgumentParser()
ap.add_argument("--reps", type=int, default=5)
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.float32)
model.eval()
head = model.get_output_embeddings()
W = head.weight.detach().float().numpy()
b = head.bias.detach().float().numpy() if head.bias is not None else np.zeros(W.shape[0])
wq = np.rint(W * WS).astype(np.int64)
bq = np.rint(b * WS).astype(np.int64)
V, H = wq.shape

seq = tok(PROMPT, return_tensors="pt").input_ids
with torch.no_grad():
    mo = model.model(seq, use_cache=False)
hq = np.rint(mo.last_hidden_state[0, -1].numpy() * HS).astype(np.int64)

ref = wq @ hq
got = matmul(wq, hq[:, None])[:, 0]
assert np.array_equal(ref, got), "the BLAS product is not exact"
assert int(np.argmax(bq + ref)) == int(np.argmax(bq + got))
print(f"V {V} | H {H} | exact product, bit for bit, {a.reps} reps each (best of)")


def best(f):
    ts = []
    for _ in range(a.reps):
        t0 = time.perf_counter()
        f()
        ts.append(1000 * (time.perf_counter() - t0))
    return min(ts), statistics.median(ts)


t_int = best(lambda: wq @ hq)
t_blas = best(lambda: matmul(wq, hq[:, None]))
w32, h32 = wq.astype(np.float32), hq.astype(np.float32)
t_f32 = best(lambda: w32 @ h32)
print(f"int64 matmul (numpy)   {t_int[0]:8.1f} ms  (median {t_int[1]:.1f})")
print(f"exact BLAS             {t_blas[0]:8.1f} ms  (median {t_blas[1]:.1f})  -> {t_int[0] / t_blas[0]:.2f}x")
print(f"float32, not exact     {t_f32[0]:8.1f} ms  (the floor the exact path chases)")
