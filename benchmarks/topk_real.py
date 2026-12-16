"""Certified top-k on the real Qwen2.5-0.5B head.

Runs `certified_topk` on the head split into K shards with the exact per-shard
boxes (the M19 setup) and checks that the returned support of size k contains
the dense top-k, for k = 1, 10, 100.

Usage: python benchmarks/topk_real.py [--prompts N]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=int, default=1)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.float32)
    model.eval()
    W = model.lm_head.weight.detach().float().numpy()
    b = model.lm_head.bias.detach().float().numpy() if model.lm_head.bias is not None else np.zeros(W.shape[0])
    wq = np.rint(W * WS).astype(np.int64); bq = np.rint(b * WS).astype(np.int64)
    V, H = wq.shape; Hs = H // K
    for t in PROMPTS[: a.prompts]:
        ids = tok(t, return_tensors="pt").input_ids
        with torch.no_grad():
            h = model(ids, output_hidden_states=True).hidden_states[-1][0, -1].float().numpy()
        hq = np.rint(h * HS).astype(np.int64)
        lo = np.empty((K, V), np.int64); hi = np.empty((K, V), np.int64)
        for k in range(K):
            sl = slice(k * Hs, (k + 1) * Hs)
            zk = hq[sl] @ np.ascontiguousarray(wq[:, sl].T)
            ra = np.abs(wq[:, sl]).sum(axis=1)
            lo[k] = zk - D * ra; hi[k] = zk + D * ra
        lo[0] += bq; hi[0] += bq
        z = bq + hq @ wq.T
        dense = np.argsort(-z, kind="stable")[:100]
        experts = [lambda k=k: hq[k * Hs:(k + 1) * Hs] @ np.ascontiguousarray(wq[:, k * Hs:(k + 1) * Hs].T) for k in range(K)]
        bx = [(lo[k], hi[k]) for k in range(K)]
        # no centers: M30 measured that the ball bound skips nothing the box does
        # not already skip, and it disables the numpy bookkeeping path
        # a dense head is one expert: the per-shard boxes sum exactly to the
        # whole-head box, so the support is identical with 1 expert instead of K
        ra_g = np.abs(wq).sum(axis=1)
        # the exact float64 GEMM (exact while max|w|*max|h|*H < 2^53, M34)
        W64 = wq.astype(np.float64)
        fast = int(np.abs(hq).max()) * int(np.abs(wq).max()) * H < 2 ** 53
        experts1 = [lambda: ((W64 @ hq.astype(np.float64)).astype(np.int64) if fast
                             else hq @ wq.T)]
        for kk in (1, 10, 100):
            t0 = time.perf_counter()
            sup, cnt = certified_topk([1] * K, experts, 0, bq, kk, boxes=bx)
            ms = 1000 * (time.perf_counter() - t0)
            t0 = time.perf_counter()
            sup1, cnt1 = certified_topk([1], experts1, 0, bq, kk,
                                        boxes=[(z - D * ra_g, z + D * ra_g)])
            ms1 = 1000 * (time.perf_counter() - t0)
            ok = set(dense[:kk]) <= set(sup)
            same = set(sup) == set(sup1)
            print(f"prompt {t!r} k={kk:3d}: support {len(sup)} evals {cnt}/8 {ms:.0f} ms exact {ok} "
                  f"| K=1: evals {cnt1}/1 {ms1:.0f} ms same support {same}")
            assert ok, "support misses the true top-k"
            assert set(dense[:kk]) <= set(sup1), "the K=1 support misses the true top-k"


if __name__ == "__main__":
    main()
