"""Does the center ball bound skip more shards than the exact box on the real head?

The certificate's box bound is exact per shard, and the ball bound around an
integer center is the only other bound in `expert_argmax`/`certified_topk`. M19
found the ball never beat the box, but that was `expert_argmax`; this measures
the same question inside `certified_topk` at k = 1 and k = 10, where the
exclusion rule is different (k-th best, not the argmax).

Two calls per prompt and k: boxes only, and boxes + midpoint centers. The
support must contain the dense top-k in both, and the shard count is compared.

Usage: python benchmarks/centers_real.py [--prompts 1]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from omega_inference.core import certified_topk  # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B"
PROMPTS = ["The capital of France is", "In 1969, humans first landed on"]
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
    wq = np.rint(W * WS).astype(np.int64)
    bq = np.rint(b * WS).astype(np.int64)
    V, H = wq.shape
    Hs = H // K
    for t in PROMPTS[: a.prompts]:
        ids = tok(t, return_tensors="pt").input_ids
        with torch.no_grad():
            h = model(ids, output_hidden_states=True).hidden_states[-1][0, -1].float().numpy()
        hq = np.rint(h * HS).astype(np.int64)
        lo = np.empty((K, V), np.int64)
        hi = np.empty((K, V), np.int64)
        for k in range(K):
            sl = slice(k * Hs, (k + 1) * Hs)
            zk = hq[sl] @ np.ascontiguousarray(wq[:, sl].T)
            ra = np.abs(wq[:, sl]).sum(axis=1)
            lo[k] = zk - D * ra
            hi[k] = zk + D * ra
        lo[0] += bq
        hi[0] += bq
        z = bq + hq @ wq.T
        dense = np.argsort(-z, kind="stable")[:100]
        experts = [lambda k=k: hq[k * Hs:(k + 1) * Hs] @ np.ascontiguousarray(wq[:, k * Hs:(k + 1) * Hs].T)
                   for k in range(K)]
        bx = [(lo[k], hi[k]) for k in range(K)]
        centers = [(lo[k] + hi[k]) // 2 for k in range(K)]
        print(f"prompt {t!r}")
        for kk in (1, 10):
            for name, kw in (("box", {}), ("box+ball", {"centers": centers})):
                t0 = time.perf_counter()
                sup, cnt = certified_topk([1] * K, experts, 0, bq, kk, boxes=bx, **kw)
                ms = 1000 * (time.perf_counter() - t0)
                ok = set(dense[:kk]) <= set(sup)
                print(f"  k={kk:3d} {name:8s} evals {cnt}/8 {ms:8.0f} ms exact {ok}")
                assert ok, "support misses the true top-k"


if __name__ == "__main__":
    main()
