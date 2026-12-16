"""Certified top-k on the real Qwen2.5-0.5B head.

Runs `certified_topk` on the head split into K shards with the exact per-shard
boxes (the M19 setup) and on the whole head as one expert (K = 1: the per-shard
boxes sum to the whole-head box, M34), and checks that the returned support of
size k contains the dense top-k, for k = 1, 10, 100. Times are the median of
--reps decisions with the boxes included in the timer.

Usage: python benchmarks/topk_real.py [--prompts N] [--reps 3]
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from omega_inference.core import certified_topk  # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B"
PROMPTS = ["The capital of France is", "The largest planet in the solar system is",
           "In 1969, humans first landed on", "The chemical symbol for gold is"]
HS, WS, D, K = 2 ** 9, 2 ** 11, 1, 8


def median_ms(fn, reps):
    fn()  # warm-up: the first BLAS call in the process pays the thread-pool start
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(1000 * (time.perf_counter() - t0))
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=int, default=1)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.float32)
    model.eval()
    W = model.lm_head.weight.detach().float().numpy()
    b = model.lm_head.bias.detach().float().numpy() if model.lm_head.bias is not None else np.zeros(W.shape[0])
    wq = np.rint(W * WS).astype(np.int64); bq = np.rint(b * WS).astype(np.int64)
    V, H = wq.shape; Hs = H // K
    Wt = np.ascontiguousarray(wq.T)
    ra = [np.abs(wq[:, k * Hs:(k + 1) * Hs]).sum(axis=1) for k in range(K)]
    ra_g = np.abs(wq).sum(axis=1)
    W64 = wq.astype(np.float64)  # the cached float64 copy for the exact K=1 GEMM
    print(f"V {V} | H {H} | K {K} | caches: int64 head {wq.nbytes / 2**30:.2f} GiB, "
          f"float64 copy {W64.nbytes / 2**30:.2f} GiB | median of {a.reps} decisions, boxes included")
    for t in PROMPTS[: a.prompts]:
        ids = tok(t, return_tensors="pt").input_ids
        with torch.no_grad():
            h = model(ids, output_hidden_states=True).hidden_states[-1][0, -1].float().numpy()
        hq = np.rint(h * HS).astype(np.int64)
        z = bq + hq @ Wt
        dense = np.argsort(-z, kind="stable")[:100]
        # the float64 GEMM is exact while max|w|*max|h|*H stays below 2^53 (M34)
        fast = int(np.abs(hq).max()) * int(np.abs(wq).max()) * H < 2 ** 53

        def decide_k8(kk):
            lo = np.empty((K, V), np.int64); hi = np.empty((K, V), np.int64)
            for k in range(K):
                sl = slice(k * Hs, (k + 1) * Hs)
                zk = hq[sl] @ Wt[sl]
                lo[k] = zk - D * ra[k]; hi[k] = zk + D * ra[k]
            lo[0] += bq; hi[0] += bq
            experts = [lambda k=k: hq[k * Hs:(k + 1) * Hs] @ Wt[k * Hs:(k + 1) * Hs]
                       for k in range(K)]
            return certified_topk([1] * K, experts, 0, bq, kk, boxes=[(lo[k], hi[k]) for k in range(K)])

        def decide_k1(kk):
            # the box is centred on the exact score, so the single expert returns it
            z0 = (W64 @ hq.astype(np.float64)).astype(np.int64) if fast else hq @ Wt
            return certified_topk([1], [lambda: z0], 0, bq, kk,
                                  boxes=[(z0 - D * ra_g, z0 + D * ra_g)])

        for kk in (1, 10, 100):
            (sup, cnt), ms = decide_k8(kk), median_ms(lambda: decide_k8(kk), a.reps)
            (sup1, cnt1), ms1 = decide_k1(kk), median_ms(lambda: decide_k1(kk), a.reps)
            ok = set(dense[:kk]) <= set(sup)
            same = set(sup) == set(sup1)
            print(f"prompt {t!r} k={kk:3d}: support {len(sup)} evals {cnt}/8 {ms:.0f} ms exact {ok} "
                  f"| K=1: evals {cnt1}/1 {ms1:.0f} ms same support {same}")
            assert ok, "support misses the true top-k"
            assert set(dense[:kk]) <= set(sup1), "the K=1 support misses the true top-k"
            assert same, "the K=1 support differs from the K=8 support"


if __name__ == "__main__":
    main()
