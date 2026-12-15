"""Exact int64 matmul through float64 BLAS: does batching amortize the weights?

`certified_topk`'s boxes are one int64 GEMM, (B, H) @ (H, V). numpy's int64
matmul is a naive loop (no BLAS, no blocking), so the B rows do not share the
weight stream and batching bought 1.1x (M29). This experiment computes the SAME
exact integer product with float64 BLAS instead, via the 16-bit split:

    w = wh * 2^16 + wl,  h = hh * 2^16 + hl   (all in [-2^15, 2^15))
    w.h = wh.hh * 2^32 + (wh.hl + wl.hh) * 2^16 + wl.hl

Each partial is a float64 GEMM. Exactness: |partial| <= H * 2^30 (H = 896),
far below 2^53, so every float64 accumulation is exact, and the final combine
is done in int64 (values fit: |w.h| <= H * 2^42 < 2^63).

It asserts equality with the int64 matmul on the real head before timing, and
times both in the same run (only the within-run ratio is meaningful on this
loaded machine).

Usage: python benchmarks/batch_blocked.py [--batch 1 8 32] [--reps 2]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B"
PROMPTS = ["The capital of France is", "In 1969, humans first landed on",
           "def quicksort(a):\n    if len(a) < 2:", "The largest ocean on Earth is",
           "Einstein published his theory of", "The chemical symbol for gold is",
           "Once upon a time in a small", "The square root of 144 is"]
HS, WS = 2 ** 9, 2 ** 11


def split16(a):
    hi = (a >> 16).astype(np.float64)
    lo = (a - (hi.astype(np.int64) << 16)).astype(np.float64)
    return hi, lo


def matmul_blas(a, b):
    """Exact int64 a @ b (both exact in float64 limbs) via 4 float64 GEMMs."""
    ah, al = split16(a)
    bh, bl = split16(b)
    hh = ah @ bh
    hl = ah @ bl + al @ bh
    ll = al @ bl
    # combine: (hh << 32) + (hl << 16) + ll, in int64. A term alone can exceed
    # int64, but the exact sum is |w.h| <= H * 2^20 (fits), and two's-complement
    # addition is exact modulo 2^64, so the wrapped sum is the true value.
    return (hh.astype(np.int64) << 32) + (hl.astype(np.int64) << 16) + ll.astype(np.int64)


def best(fn, reps):
    fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(1000 * (time.perf_counter() - t0))
    return min(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--reps", type=int, default=2)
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
    Wt = np.ascontiguousarray(wq.T)

    hq = []
    for prompt in PROMPTS:
        seq = tok(prompt, return_tensors="pt").input_ids
        with torch.no_grad():
            h = model.model(seq, use_cache=False).last_hidden_state[0, -1].numpy()
        hq.append(np.rint(h * HS).astype(np.int64))
    H0 = np.stack(hq)
    print(f"model {MODEL} | V {V} | H {H} | {len(PROMPTS)} real hidden states")

    rows = []
    for B in a.batch:
        hb = H0[:B] if B <= len(H0) else np.tile(H0, (B // len(H0) + 1, 1))[:B]
        ref = hb @ Wt
        got = matmul_blas(hb, Wt)
        assert np.array_equal(ref, got), "the float64 limb matmul is not exact"
        t_int = best(lambda: hb @ Wt, a.reps)
        t_blas = best(lambda: matmul_blas(hb, Wt), a.reps)
        rows.append((B, t_int, t_blas))
        print(f"B {B:3d}  int64 {t_int:9.1f} ms ({t_int / B:8.1f}/token)  "
              f"blas-limb {t_blas:8.1f} ms ({t_blas / B:7.1f}/token)  {t_int / t_blas:5.2f}x")
    t1 = next(r[1] for r in rows if r[0] == 1)
    t1b = next(r[2] for r in rows if r[0] == 1)
    for B, ti, tb in rows:
        print(f"B {B:3d}: int64 per-token vs B=1 {t1 / (ti / B):5.2f}x | blas-limb {t1b / (tb / B):5.2f}x")
    print("exact: every blas-limb product equals the int64 matmul (asserted)")


if __name__ == "__main__":
    main()
