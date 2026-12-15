"""The batched certificate on the real head: per-token cost vs batch size.

`certified_topk` runs on B hidden states at once. The exact boxes are one int64
GEMM, (B, H) @ (H, V) - the weight stream is shared by the B rows, so its cost per
token should fall with B. What does not fall is the O(B * V log V) bookkeeping,
which is measured here separately, so the sweep says where the amortization stops.

Every batch row is checked against the single-prompt call (identical support,
identical shard evaluations), so the batched run is the same certificate.

Usage: python benchmarks/batch_cert.py [--batch 1 8 32] [--reps 2]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from omega_inference.core import certified_topk  # noqa: E402
from blas_exact import matmul as matmul_blas  # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B"
PROMPTS = ["The capital of France is", "In 1969, humans first landed on",
           "def quicksort(a):\n    if len(a) < 2:", "The largest ocean on Earth is",
           "Einstein published his theory of", "The chemical symbol for gold is",
           "Once upon a time in a small", "The square root of 144 is"]
HS, WS, D, K = 2 ** 9, 2 ** 11, 1, 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--blas", action="store_true",
                    help="compute the shared matvec through float64 BLAS (exact, asserted)")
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

    hq = []
    for prompt in PROMPTS:
        seq = tok(prompt, return_tensors="pt").input_ids
        with torch.no_grad():
            h = model.model(seq, use_cache=False).last_hidden_state[0, -1].numpy()
        hq.append(np.rint(h * HS).astype(np.int64))
    H0 = np.stack(hq)  # (8, 896)
    print(f"model {MODEL} | V {V} | H {H} | {len(PROMPTS)} real hidden states")

    def boxes_and_experts(row):
        lo = np.empty((K, V), np.int64)
        hi = np.empty((K, V), np.int64)
        for k in range(K):
            sl = slice(k * Hs, (k + 1) * Hs)
            zk = row[sl] @ Wt[sl]
            lo[k] = zk - D * ra[k]
            hi[k] = zk + D * ra[k]
        experts = [lambda k=k: row[k * Hs:(k + 1) * Hs] @ Wt[k * Hs:(k + 1) * Hs] for k in range(K)]
        return [(lo[k], hi[k]) for k in range(K)], experts

    ref = []
    for row in H0:
        bx, ex = boxes_and_experts(row)
        ref.append(certified_topk([1] * K, ex, 0, bq, 1, boxes=bx))

    print(f"{'B':>4} {'matvec ms':>10} {'bookkeep ms':>12} {'total ms':>9} {'ms/token':>9} {'per-token vs B=1':>18}")
    base = None
    for B in a.batch:
        rows = [H0[i % len(H0)] for i in range(B)]
        mv, bk = [], []
        for _ in range(a.reps):
            t0 = time.perf_counter()
            Hm = np.stack(rows)                     # (B, H)
            if a.blas:
                Z = matmul_blas(Hm, wq.T)           # exact, via float64 BLAS
                assert np.array_equal(Z, Hm @ wq.T)
            else:
                Z = Hm @ wq.T                      # (B, V): one GEMM, one weight stream
            mv.append(1000 * (time.perf_counter() - t0))
            t0 = time.perf_counter()
            for bi, row in enumerate(rows):
                lo = Z[bi][None, :] - D * np.array(ra)  # exact box, from the shared matvec
                hi = Z[bi][None, :] + D * np.array(ra)
                experts = [lambda k=k: row[k * Hs:(k + 1) * Hs] @ Wt[k * Hs:(k + 1) * Hs] for k in range(K)]
                s, c = certified_topk([1] * K, experts, 0, bq, 1, boxes=[(lo[k], hi[k]) for k in range(K)])
                r = ref[bi % len(ref)]
                assert s == r[0] and c == r[1], (B, bi, s, r)
            bk.append(1000 * (time.perf_counter() - t0))
        m_mv, m_bk = min(mv), min(bk)
        m = m_mv + m_bk
        base = base or m / B
        print(f"{B:4d} {m_mv:10.1f} {m_bk:12.1f} {m:9.1f} {m / B:9.1f} {(base / (m / B)):17.2f}x")

    print("per-token cost = (matvec + bookkeeping) / B; the support and shard count of every "
          "row equal the single-prompt call (asserted)")


if __name__ == "__main__":
    main()
