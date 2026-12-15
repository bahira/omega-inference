"""The exact head matvec through one cached float64 GEMM.

numpy's int64 matmul is a naive loop; float64 BLAS is blocked and vectorized.
The int64 product is exact in float64 whenever every partial sum is an integer
below 2^53: |sum w_i h_i| <= max|w| * max|h| * H, checked at runtime here
(2^40 for the Qwen2.5-0.5B head, far below 2^53). Splitting into 16-bit limbs
is only needed past that guard - and splitting a 1 GB weight array on every
call was what made the earlier exact-BLAS attempt 12x slower. Caching the
float64 copy once removes that cost.

Usage: python benchmarks/head_blas_cached.py [--reps 5]
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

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
wq = np.rint(W * 2048).astype(np.int64)
V, H = wq.shape

seq = tok(PROMPT, return_tensors="pt").input_ids
with torch.no_grad():
    mo = model.model(seq, use_cache=False)
hq = np.rint(mo.last_hidden_state[0, -1].numpy() * HS).astype(np.int64)

guard = int(np.abs(wq).max()) * int(np.abs(hq).max()) * H
print(f"V {V} | H {H} | exactness guard max|w|*max|h|*H = {guard:.3e} < 2^53 = {2.0 ** 53:.3e}: {guard < 2 ** 53}")
assert guard < 2 ** 53

w64 = wq.astype(np.float64)   # once; the per-call cost that killed the split version
h64 = hq.astype(np.float64)
ref = wq @ hq
got = w64 @ h64
assert np.array_equal(ref, got.astype(np.int64)), "the float64 product is not exact"
assert int(np.argmax(got)) == int(np.argmax(ref))
print(f"exact product, bit for bit; argmax {int(np.argmax(ref))}, {a.reps} reps each (best of)")


def best(f):
    ts = []
    for _ in range(a.reps):
        t0 = time.perf_counter()
        f()
        ts.append(1000 * (time.perf_counter() - t0))
    return min(ts), statistics.median(ts)


t_int = best(lambda: wq @ hq)
t_f64 = best(lambda: w64 @ h64)
w32, h32 = wq.astype(np.float32), hq.astype(np.float32)
t_f32 = best(lambda: w32 @ h32)
print(f"int64 matmul (numpy)      {t_int[0]:8.1f} ms  (median {t_int[1]:.1f})")
print(f"cached float64 GEMM       {t_f64[0]:8.1f} ms  (median {t_f64[1]:.1f})  -> {t_int[0] / t_f64[0]:.2f}x faster, exact")
print(f"float32, not exact        {t_f32[0]:8.1f} ms  (the floor)")
