"""Speculative decoding: can the certificate verify a draft token cheaper than the dense head?

The acceptance test of greedy speculative decoding is "is the draft token the
argmax?". A perfect draft (the dense argmax itself) isolates the only thing that
matters: the cost of *proving* acceptance. Three verifiers, on the same hidden
state, one after the other:

  dense        - bq + wq @ hq, argmax (the baseline: ~one full integer matvec);
  cert_boxes   - the same matvec, then certified_topk(k=1) on the exact boxes
                 (proves the winner; strictly more work than dense);
  cert_lazy    - certified_topk(k=1, k=0 boxes) with radius bounds only: a shard
                 is scored only when the bound-driven order asks for it, so the
                 question is whether the magnitude bounds can prove the argmax
                 without scoring all 8 shards.

cert_lazy uses per-shard boxes (-r_k, r_k) with
r_k = sum_j |hq_j| * max_t |w_tj| over shard k - a sound bound that needs no
shard score. If even one draft token cannot be proven with fewer than 8 shard
evaluations, the certificate adds nothing to speculative decoding on a dense head.

Usage: python benchmarks/spec_verify.py [--tokens 4]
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
PROMPT = "The capital of France is"
HS, WS, D, K = 2 ** 9, 2 ** 11, 1, 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=4)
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
    Hs = H // K
    Wt = np.ascontiguousarray(wq.T)
    ra = [np.abs(wq[:, k * Hs:(k + 1) * Hs]).sum(axis=1) for k in range(K)]
    maxcol = [np.abs(wq[:, k * Hs:(k + 1) * Hs]).max(axis=0) for k in range(K)]
    seq = tok(PROMPT, return_tensors="pt").input_ids
    print(f"model {MODEL} | V {V} | H {H} | prompt {PROMPT!r} | {a.tokens} draft tokens")

    rows = {"dense": [], "cert_boxes": [], "cert_lazy": []}
    lazy_evals = []
    past = None
    for step in range(a.tokens):
        with torch.no_grad():
            mo = model.model(seq if step == 0 else seq[:, -1:], past_key_values=past, use_cache=True)
            h = mo.last_hidden_state[0, -1].numpy()
            past = mo.past_key_values
        hq = np.rint(h * HS).astype(np.int64)

        t0 = time.perf_counter()
        td = int(np.argmax(bq + wq @ hq))
        rows["dense"].append(1000 * (time.perf_counter() - t0))

        t0 = time.perf_counter()
        lo = np.empty((K, V), np.int64)
        hi = np.empty((K, V), np.int64)
        for k in range(K):
            sl = slice(k * Hs, (k + 1) * Hs)
            zk = hq[sl] @ Wt[sl]
            lo[k] = zk - D * ra[k]
            hi[k] = zk + D * ra[k]
        experts = [lambda k=k: hq[k * Hs:(k + 1) * Hs] @ Wt[k * Hs:(k + 1) * Hs] for k in range(K)]
        sup, _ = certified_topk([1] * K, experts, 0, bq, 1, boxes=[(lo[k], hi[k]) for k in range(K)])
        rows["cert_boxes"].append(1000 * (time.perf_counter() - t0))
        assert sup[0] == td, (sup, td)

        # lazy: magnitude boxes only, no shard score computed up front
        rb = [int((np.abs(hq[k * Hs:(k + 1) * Hs]) * maxcol[k]).sum()) for k in range(K)]
        t0 = time.perf_counter()
        experts = [lambda k=k: hq[k * Hs:(k + 1) * Hs] @ Wt[k * Hs:(k + 1) * Hs] for k in range(K)]
        lo_r = [np.full(V, -rb[k], np.int64) for k in range(K)]
        hi_r = [np.full(V, rb[k], np.int64) for k in range(K)]
        sup, cnt = certified_topk([1] * K, experts, 0, bq, 1,
                                  boxes=[(lo_r[k], hi_r[k]) for k in range(K)])
        rows["cert_lazy"].append(1000 * (time.perf_counter() - t0))
        lazy_evals.append(cnt)
        assert sup[0] == td, (sup, td)
        seq = torch.cat([seq, torch.tensor([[td]])], dim=1)

    print(f"{'verifier':11s} {'ms':>8s}  shards evaluated")
    for name, ts in rows.items():
        m = statistics.mean(ts)
        ev = f"{statistics.mean(lazy_evals):.1f}/{K}" if name == "cert_lazy" else "-"
        print(f"{name:11s} {m:8.1f}  {ev}")
    print(f"per-token lazy evaluations: {lazy_evals}")


if __name__ == "__main__":
    main()
