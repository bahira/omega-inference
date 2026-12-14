"""Where the real-head skipping time goes, with fast evaluators.

Same semantics as real_model_skip2.py (same expert_argmax call), but the
weights are pre-transposed once (H x V, contiguous) so a shard evaluation is a
contiguous int64 matvec, and every prompt-independent quantity is precomputed.

Two bound modes, to separate "the box is exact" from "the box is cheap":

  exact-box  lo_k/hi_k = z_k -/+ D*ra_k, with z_k = hq_shard @ Wt_shard the exact
             shard score and ra_k = sum |wq[:, shard]|. This is the box of
             real_model_skip2.py. Cost: one full matvec over V x H - i.e. the
             dense argmax itself - because every shard's z_k is needed.
  cs         lo_k/hi_k = -/+ ||wq[:, shard]||_2 * (||hq_shard||_2 + D*sqrt(Hs)),
             Cauchy-Schwarz with row norms precomputed once. Cost: O(V) per
             shard, 112x less than the exact score. Whether it is tight enough
             to still skip is the open question this measures.

The expert callables time themselves, so the report separates the shard
evaluations from the bookkeeping inside expert_argmax.

Usage: python benchmarks/skip_fast.py [--prompts N] [--json out.json]
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from omega_inference.core import expert_argmax  # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B"
PROMPTS = [
    "The capital of France is",
    "The largest planet in the solar system is",
    "In 1969, humans first landed on",
    "The chemical symbol for gold is",
    "The quick brown fox jumps over",
    "Once upon a time there was a",
    "The speed of light in a vacuum is",
    "Water boils at a temperature of",
]
HS, WS, D, K = 2 ** 9, 2 ** 11, 1, 8


def timed(fn, reps=3):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=int, default=1)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--json")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, local_files_only=True, dtype=torch.float32)
    model.eval()
    head = model.get_output_embeddings()
    W = head.weight.detach().float().numpy()
    b = head.bias.detach().float().numpy() if head.bias is not None else np.zeros(W.shape[0])
    wq = np.rint(W * WS).astype(np.int64)
    bq = np.rint(b * WS).astype(np.int64)
    V, H = wq.shape
    Hs = H // K
    print(f"model {a.model} | V {V} | H {H} | K {K} shards of {Hs}")

    hidden = []
    with torch.no_grad():
        for t in PROMPTS[: a.prompts]:
            ids = tok(t, return_tensors="pt").input_ids
            hidden.append(model(ids, output_hidden_states=True).hidden_states[-1][0, -1].float().numpy())
    hqs = np.rint(np.array(hidden) * HS).astype(np.int64)

    # one-time preparation, amortized over every prompt
    Wt = np.ascontiguousarray(wq.T)                              # H x V
    ra = [np.abs(wq[:, k * Hs:(k + 1) * Hs]).sum(axis=1) for k in range(K)]   # V each
    rn = [np.linalg.norm(wq[:, k * Hs:(k + 1) * Hs], axis=1) for k in range(K)]  # V each
    print(f"prep: Wt {Wt.shape}, per-shard |wq| sums and row norms ({K} x {V})")

    rows = []
    for n, hq in enumerate(hqs):
        z = hq @ Wt
        zz = bq + z
        dense = int(np.argmax(zz))
        hn = [np.linalg.norm(hq[k * Hs:(k + 1) * Hs]) + D * np.sqrt(Hs) for k in range(K)]

        def boxes_exact():
            lo = np.empty((K, V), np.int64)
            hi = np.empty((K, V), np.int64)
            for k in range(K):
                sl = slice(k * Hs, (k + 1) * Hs)
                zk = hq[sl] @ Wt[sl]
                lo[k] = zk - D * ra[k]
                hi[k] = zk + D * ra[k]
            lo[0] += bq
            hi[0] += bq
            return lo, hi

        def boxes_cs():
            lo = np.empty((K, V), np.int64)
            hi = np.empty((K, V), np.int64)
            for k in range(K):
                b = np.rint(rn[k] * hn[k]).astype(np.int64) + 1
                lo[k] = -b
                hi[k] = b
            lo[0] += bq
            hi[0] += bq
            return lo, hi

        for mode, build in (("exact-box", boxes_exact), ("cs", boxes_cs)):
            box_ms = 1000 * timed(lambda: build(), reps=3)
            lo, hi = build()
            assert (lo.sum(axis=0) <= zz).all() and (zz <= hi.sum(axis=0)).all(), "box is not sound"

            def one_call():
                eval_ms = {"t": 0.0}

                def make(k):
                    def f():
                        t = time.perf_counter()
                        v = hq[k * Hs:(k + 1) * Hs] @ Wt[k * Hs:(k + 1) * Hs]
                        eval_ms["t"] += 1000 * (time.perf_counter() - t)
                        return v
                    return f

                experts = [make(k) for k in range(K)]
                bx = [(lo[k], hi[k]) for k in range(K)]
                centers = [(lo[k] + hi[k]) // 2 for k in range(K)]
                t = time.perf_counter()
                w, cnt = expert_argmax([1] * K, experts, 0, bq, boxes=bx, centers=centers)
                return w, cnt, 1000 * (time.perf_counter() - t), eval_ms["t"]

            calls = [one_call() for _ in range(3)]
            w, cnt, total_ms, eval_t = min(calls, key=lambda c: c[2])
            assert all(c[0] == dense for c in calls), f"winner differs from dense: {[c[0] for c in calls]} vs {dense}"
            book_ms = total_ms - eval_t
            dense_ms = 1000 * timed(lambda: int(np.argmax(bq + wq @ hq)), reps=3)
            print(f"prompt {n} {mode:9s}: winner {w} ({cnt}/8 evals) | box {box_ms:7.0f} ms | "
                  f"evals {eval_t:7.0f} ms | bookkeeping ~{book_ms:7.0f} ms | "
                  f"total {total_ms:7.0f} ms | dense int {dense_ms:.0f} ms")
            rows.append({"prompt": n, "mode": mode, "winner": w, "evals": cnt,
                         "box_ms": round(box_ms, 1), "evals_ms": round(eval_t, 1),
                         "bookkeeping_ms": round(book_ms, 1), "total_ms": round(total_ms, 1),
                         "dense_int_ms": round(dense_ms, 1)})

    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
