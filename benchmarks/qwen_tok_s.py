"""Token decoding speed on a real model: Qwen2.5-0.5B, CPU, greedy.

Measures, for one prompt and N new tokens (batch 1):
  A. baseline: end-to-end decode tokens/s (prefill reported separately).
  B. head share: how much of one decode step is the LM head projection - the
     hard ceiling for any head-level optimization (omega-inference included).
  C. omega head: per step, the dense logits are quantized to integers and the
     winner is selected with omega-inference's certified skipping (expert_argmax
     over hidden-dim shards, exact interval bounds) using the compiled C kernel
     from lazy_head.c; the token must equal the dense argmax. Times the
     selection itself and the decode tokens/s with it in the loop.

Honest limits: one prompt, CPU, a loaded machine; tok/s is noisy (median of 3).
The head is a fraction of the step, so skipping it cannot give a large tok/s
gain - B measures that ceiling instead of claiming one.

Usage: python benchmarks/qwen_tok_s.py [--tokens 32] [--json out.json]
"""
import argparse
import ctypes as ct
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

P = Path(__file__).resolve().parent
BUILD = P / "_lazy_build"
BUILD.mkdir(exist_ok=True)
MODEL = "Qwen/Qwen2.5-0.5B"
PROMPT = "The capital of France is"


def load():
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.float32)
    model.eval()
    return tok, model


def build_kernel(K, Hs, V):
    dll = BUILD / "lazy_qwen.dll"
    subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", f"-DK={K}", f"-DH={Hs}", f"-DV={V}",
                    str(P / "lazy_head.c"), "-o", str(dll)], check=True)
    lib = ct.CDLL(str(dll))
    ptr = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
    lib.lazy_argmax.argtypes = [ptr] * 8 + [ct.POINTER(ct.c_int64)]
    lib.lazy_argmax.restype = ct.c_int64
    lib.dense_argmax.argtypes = [ptr] * 4 + [ct.POINTER(ct.c_int64)]
    lib.dense_argmax.restype = ct.c_int64
    return lib


@torch.no_grad()
def decode(model, ids, n):
    """Greedy decode n tokens, returns (new ids, prefill seconds, decode seconds)."""
    t0 = time.perf_counter()
    out = model(ids)
    t1 = time.perf_counter()
    past, logits = out.past_key_values, out.logits[:, -1]
    new = []
    for _ in range(n):
        nxt = int(logits.argmax(-1))
        new.append(nxt)
        out = model(torch.tensor([[nxt]]), past_key_values=past)
        past, logits = out.past_key_values, out.logits[:, -1]
    t2 = time.perf_counter()
    return new, t1 - t0, t2 - t1


@torch.no_grad()
def decode_omega(model, lib, ids, n, K, HS, WS, D):
    """Greedy decode n tokens where the head argmax is omega's certified skipping.

    Returns (new ids, decode seconds, lazy evaluations, dense evaluations, steps
    where the quantized argmax differs from the float argmax)."""
    W = model.lm_head.weight.detach().float().numpy()
    b = model.lm_head.bias.detach().float().numpy() if model.lm_head.bias is not None else np.zeros(len(W))
    V, H = W.shape
    wq = np.rint(W * WS).astype(np.int64)
    bq = np.rint(b * WS).astype(np.int64)
    Hs = H // K
    out = model(ids, output_hidden_states=True)
    past, logits = out.past_key_values, out.logits[:, -1]
    new, evals, quant = [], [0, 0], 0
    t0 = time.perf_counter()
    for _ in range(n):
        h = out.hidden_states[-1][0, -1].float().numpy()
        hq = np.rint(h * HS).astype(np.int64)
        hlo, hhi = hq - D, hq + D
        lo = np.zeros((K, V), np.int64)
        hi = np.zeros((K, V), np.int64)
        for k in range(K):
            sl = slice(k * Hs, (k + 1) * Hs)
            wk = wq[:, sl]
            lo[k] = np.minimum(wk * hlo[sl], wk * hhi[sl]).sum(axis=1)
            hi[k] = np.maximum(wk * hlo[sl], wk * hhi[sl]).sum(axis=1)
        lo[0] += bq
        hi[0] += bq
        ctr = (lo + hi) // 2
        rad = np.array([int(np.ceil(np.sqrt(((hi[k] - lo[k]).astype(np.float64) ** 2).sum()))) for k in range(K)], np.int64)
        h1 = np.ascontiguousarray(hq.reshape(1, K * Hs))
        g1 = np.ascontiguousarray(np.ones(K, np.int64))
        w1 = np.ascontiguousarray(np.concatenate([wq[:, k * Hs:(k + 1) * Hs] for k in range(K)], axis=0).reshape(1, K * V * Hs))
        b1 = np.ascontiguousarray(np.concatenate([bq if k == 0 else np.zeros(V, np.int64) for k in range(K)]).reshape(1, K * V))
        lo1 = np.ascontiguousarray(lo.reshape(1, K * V))
        hi1 = np.ascontiguousarray(hi.reshape(1, K * V))
        c1 = np.ascontiguousarray(ctr.reshape(1, K * V))
        r1 = np.ascontiguousarray(rad)
        r = ct.c_int64(0)
        lazy = lib.lazy_argmax(h1, g1, w1, b1, lo1, hi1, c1, r1, ct.byref(r))
        r2 = ct.c_int64(0)
        dense = lib.dense_argmax(h1, g1, w1, b1, ct.byref(r2))
        assert lazy == dense, (lazy, dense)
        torch_winner = int(logits.argmax(-1))
        if torch_winner != int(lazy):
            quant += 1
        evals[0] += r.value
        evals[1] += r2.value
        new.append(int(lazy))
        out = model(torch.tensor([[int(lazy)]]), past_key_values=past, output_hidden_states=True)
        past, logits = out.past_key_values, out.logits[:, -1]
    t1 = time.perf_counter()
    return new, t1 - t0, evals, quant


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--json")
    a = ap.parse_args()
    tok, model = load()
    ids = tok(PROMPT, return_tensors="pt").input_ids
    n = a.tokens

    # warmup, then 3 timed runs
    decode(model, ids, 4)
    runs = [decode(model, ids, n) for _ in range(3)]
    assert all(r[0] == runs[0][0] for r in runs), "greedy decode is deterministic"
    dec = [r[2] for r in runs]
    pre = [r[1] for r in runs]
    baseline = n / statistics.median(dec)

    # head share of one decode step
    with torch.no_grad():
        out = model(ids, output_hidden_states=True)
        h = out.hidden_states[-1][:, -1]
        step = []
        head = []
        for _ in range(10):
            t0 = time.perf_counter()
            model(torch.tensor([[1]]), past_key_values=out.past_key_values)
            t1 = time.perf_counter()
            model.lm_head(h)
            t2 = time.perf_counter()
            step.append(t1 - t0)
            head.append(t2 - t1)
    share = statistics.median(head) / statistics.median(step)

    # omega head in the decode loop (K shards over the hidden dimension)
    K = 8
    HS, WS, D = 2 ** 9, 2 ** 11, 1
    lib = build_kernel(K, model.config.hidden_size // K, model.config.vocab_size)
    wo, sec, evals, quant = decode_omega(model, lib, ids, min(n, 16), K, HS, WS, D)
    omega_tps = len(wo) / sec

    results = {
        "model": MODEL,
        "tokens": n,
        "baseline_tps": round(baseline, 2),
        "baseline_decode_s": [round(x, 3) for x in dec],
        "prefill_s": round(statistics.median(pre), 3),
        "head_share_of_step": round(share, 4),
        "omega_head_tps": round(omega_tps, 2),
        "omega_tokens": len(wo),
        "omega_evals": evals[0],
        "dense_evals": evals[1],
        "omega_steps_where_quantized_differs_from_float": quant,
    }
    print(json.dumps(results, indent=2))
    print(f"\nbaseline: {baseline:.2f} tok/s | head is {share:.1%} of a decode step "
          f"(ceiling for any head optimization: x{1 / (1 - share):.2f}) | "
          f"omega head in the loop: {omega_tps:.2f} tok/s "
          f"({evals[0]} of {evals[1]} tokens evaluated by the lazy kernel, "
          f"{quant}/{len(wo)} steps where the quantized argmax differs from the float one)")
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
