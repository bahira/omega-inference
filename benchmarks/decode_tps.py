"""Decode tokens/s on the real head: float head vs dense int argmax vs certified skipping.

For each prompt, times (median of 3):
  - the model forward up to the last hidden state (the head excluded),
  - the float head (W @ h + b, what the model does today),
  - the dense integer argmax (wq @ hq + bq, numpy int64),
  - the certified skipping argmax (exact per-shard boxes + expert_argmax),
and reports tokens/s for the head alone and for a full decode step (forward + head).
The winner of each method is checked against the dense argmax.

Usage: python benchmarks/decode_tps.py [--prompts N] [--json out.json]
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
PROMPTS = ["The capital of France is", "In 1969, humans first landed on"]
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
    ap.add_argument("--prompts", type=int, default=2)
    ap.add_argument("--json")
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
    print(f"model {MODEL} | V {V} | H {H} | K {K} shards of {Hs} | one decode step")

    rows = []
    with torch.no_grad():
        for n, text in enumerate(PROMPTS[: a.prompts]):
            ids = tok(text, return_tensors="pt").input_ids
            hidden = model.model(ids).last_hidden_state[0, -1]
            h = hidden.numpy()
            hq = np.rint(h * HS).astype(np.int64)

            def fwd():
                model.model(ids)

            def float_head():
                head(hidden)

            def dense():
                return int(np.argmax(bq + wq @ hq))

            def boxes():
                lo = np.empty((K, V), np.int64)
                hi = np.empty((K, V), np.int64)
                for k in range(K):
                    sl = slice(k * Hs, (k + 1) * Hs)
                    zk = hq[sl] @ Wt[sl]
                    lo[k] = zk - D * ra[k]
                    hi[k] = zk + D * ra[k]
                return lo, hi

            def certified():
                lo, hi = boxes()
                experts = [lambda k=k: hq[k * Hs:(k + 1) * Hs] @ Wt[k * Hs:(k + 1) * Hs]
                           for k in range(K)]
                return expert_argmax([1] * K, experts, 0, bq,
                                     boxes=[(lo[k], hi[k]) for k in range(K)],
                                     centers=[(lo[k] + hi[k]) // 2 for k in range(K)])

            dense_win = dense()
            cert_win, evals = certified()
            assert cert_win == dense_win, (cert_win, dense_win)

            fwd_s = timed(fwd)
            fh_s = timed(float_head)
            dense_s = timed(dense)
            cert_s = timed(certified)
            r = {"prompt": n, "winner": dense_win, "evals": evals,
                 "forward_ms": round(1000 * fwd_s, 1),
                 "float_head_ms": round(1000 * fh_s, 1),
                 "dense_int_ms": round(1000 * dense_s, 1),
                 "certified_ms": round(1000 * cert_s, 1)}
            for key, s in (("float", fh_s), ("dense", dense_s), ("certified", cert_s)):
                r[f"head_tps_{key}"] = round(1 / s, 1)
                r[f"e2e_tps_{key}"] = round(1 / (fwd_s + s), 1)
            rows.append(r)
            print(f"prompt {n} ({text!r}) winner {dense_win} | forward {r['forward_ms']} ms")
            print(f"  {'method':10s} {'head ms':>8s} {'head tok/s':>10s} {'e2e tok/s':>9s}")
            for key, label, ms_key in (("float", "float", "float_head_ms"),
                                       ("dense", "int dense", "dense_int_ms"),
                                       ("certified", "certified", "certified_ms")):
                print(f"  {label:10s} {r[ms_key]:>8.1f} "
                      f"{r[f'head_tps_{key}']:>10.1f} {r[f'e2e_tps_{key}']:>9.1f}")
            print(f"  certified: {evals}/{K} shards evaluated")

    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
