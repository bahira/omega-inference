"""Exact argmax of a real LM head with NO rounding-error term (Kulisch accumulator).

Every float64 is an exact dyadic rational x = m * 2^e (m, e integers). So a dot product

    s_j = b_j + sum_i W[j, i] * h[i]

can be accumulated EXACTLY: keep a dict {exponent: big integer} and add m_W * m_h at
the exponent e_W + e_h; normalize to one big integer at the end. This is the Kulisch
long accumulator idea, with Python big integers as the (unbounded) register: zero
rounding error, zero error term.

The exact score is then compared with
  * the float64 score (must agree to float rounding), and
  * the proven interval [z + o - E', z + o + E'] of real_model_rounded_bounds.py
    (the exact score must lie inside it - a cross-check of the pessimistic bound),
and the exact argmax of the scanned set is compared with the float argmax.

Default: a subset (top 64 by float score + 100 random tokens). --full scans the whole
vocabulary exactly (its time is measured, not asserted).

Usage: python benchmarks/real_model_kulisch.py [--top-k 64] [--random 100] [--full]
"""
import argparse
import math
import platform
import time
from fractions import Fraction

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B"
PROMPT = "The capital of France is"


def head():
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.float32)
    model.eval()
    ids = tok(PROMPT, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model(ids, output_hidden_states=True)
    h = out.hidden_states[-1][0, -1].float().numpy().astype(np.float64)
    W = model.lm_head.weight.detach().float().numpy().astype(np.float64)
    b = (model.lm_head.bias.detach().float().numpy() if model.lm_head.bias is not None
         else np.zeros(len(W))).astype(np.float64)
    logits = out.logits[0, -1].float().numpy()
    return h, W, b, logits


def decompose(x):
    """Exact x = m * 2^e with m an integer (denominator of as_integer_ratio is 2^k)."""
    m, d = float(x).as_integer_ratio()
    return m, -(d.bit_length() - 1)


def exact_score(Wj, bj, hdec):
    """b_j + sum_i W[j, i] h[i] as an exact dyadic (num, e2) meaning num * 2^e2."""
    acc = {}
    get = acc.get
    for i, (nh, eh) in enumerate(hdec):
        nw, dw = Wj[i].as_integer_ratio()
        if nw:
            e = eh - (dw.bit_length() - 1)
            acc[e] = get(e, 0) + nw * nh
    nb, eb = decompose(bj)
    if not acc:
        return nb, eb
    e_min = min(min(acc), eb)
    total = nb << (eb - e_min)
    for e, v in acc.items():
        if v:
            total += v << (e - e_min)
    return total, e_min


def le(a, b):
    """Exact a <= b for dyadics (num, e)."""
    na, ea = a
    nb, eb = b
    if ea == eb:
        return na <= nb
    if ea < eb:
        return na <= (nb << (eb - ea))
    return (na << (ea - eb)) <= nb


def to_float(a):
    n, e = a
    return float(Fraction(n) * Fraction(2) ** e)


def interval(h, W, b, j, S, Sx):
    """The z + o +/- E' interval of real_model_rounded_bounds.py for token j: (center, E)."""
    H = W.shape[1]
    wq = np.rint(W[j] * S).astype(np.int64)
    hq = np.rint(h * Sx).astype(np.int64)
    z = int(wq @ hq)
    o = int(np.rint(b[j] * S * Sx))
    E = (np.abs(W[j]) @ (np.full(H, 0.5 / Sx) * S * Sx)
         + np.abs(h) @ (np.full(H, 0.5 / S) * S * Sx)
         + H * 0.25 / (S * Sx) * S * Sx)
    return z + o, int(np.ceil(E)) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--random", type=int, default=100)
    ap.add_argument("--full", action="store_true", help="scan the whole vocabulary exactly")
    a = ap.parse_args()

    # self-check: the accumulator is exact against Fraction on a random vector
    chk = np.random.default_rng(1).standard_normal(64)
    cw = np.random.default_rng(2).standard_normal(64) * 0.05
    got = exact_score(cw, 0.37, [decompose(x) for x in chk])
    want = Fraction(0.37) + sum(Fraction(float(cw[i])) * Fraction(float(chk[i])) for i in range(64))
    assert Fraction(got[0]) * Fraction(2) ** got[1] == want, "exact accumulator mismatch"

    h, W, b, logits = head()
    V, H = W.shape
    ref = int(np.argmax(logits))
    print(f"machine {platform.processor() or platform.machine()} | {platform.system()} "
          f"| python {platform.python_version()} | torch {torch.__version__} "
          f"| numpy {np.__version__} | H {H} | V {V} | float argmax {ref}")

    rng = np.random.default_rng(0)
    top = [int(x) for x in np.argsort(-logits)[:a.top_k]]
    rest = np.setdiff1d(np.arange(V), np.array(top))
    rand = [int(x) for x in rng.choice(rest, a.random, replace=False)]
    subset = top + rand

    hdec = [decompose(x) for x in h]

    # exact scores of the subset, timed
    t0 = time.perf_counter()
    exact = [exact_score(W[j], b[j], hdec) for j in subset]
    dt = time.perf_counter() - t0
    n = len(subset)
    tps = n / dt

    # exact argmax of the subset (first-max tie rule, like np.argmax)
    win = 0
    for k in range(1, n):
        if le(exact[win], exact[k]):
            win = k
    exact_winner = subset[win]
    float_winner = subset[int(np.argmax(logits[subset]))]

    # exact vs float64 dot (same inputs as the exact score) and vs the model's float32 logit
    f64 = W[subset] @ h + b[subset]
    rel64 = max(abs(to_float(exact[k]) - f64[k]) / max(1e-300, abs(f64[k]))
                for k in range(n))
    rel32 = max(abs(to_float(exact[k]) - logits[subset[k]]) / max(1e-300, abs(logits[subset[k]]))
                for k in range(n))

    # exact vs the proven interval, at the smallest scale and the proven one
    rows = []
    for S, Sx in [(2 ** 12, 2 ** 9), (2 ** 14, 2 ** 10)]:
        viol = 0
        worst = None
        use = 0.0
        for k, j in enumerate(subset):
            center, E = interval(h, W, b, j, S, Sx)
            scaled = (exact[k][0] * S * Sx, exact[k][1])
            inside = le((center - E, 0), scaled) and le(scaled, (center + E, 0))
            if not inside:
                viol += 1
            use = max(use, abs(to_float(scaled) - center) / E)
            if worst is None or E > worst[0]:
                worst = (E, j)
        rows.append((S, Sx, viol, worst, use))

    print(f"subset {n} tokens (top {a.top_k} + {a.random} random) | exact {dt:.3f} s "
          f"| {tps:.0f} tokens/s")
    print(f"exact subset argmax {exact_winner} | float subset argmax {float_winner} "
          f"| equal {exact_winner == float_winner}")
    print(f"max relative |exact - float64 dot| {rel64:.3e} "
          f"| |exact - model float32 logit| {rel32:.3e}")
    for S, Sx, viol, worst, use in rows:
        print(f"interval S=2^{int(math.log2(S))} Sx=2^{int(math.log2(Sx))}: "
              f"violations {viol}/{n} | max E {worst[0]:.3e} (token {worst[1]}) "
              f"| max |exact-center|/E {use:.3f}")

    # exponent range of the exact scores
    es = [exact[k][1] for k in range(n)]
    bl = max(abs(exact[k][0]).bit_length() for k in range(n))
    print(f"exact scores: 2^{min(es)} <= 2^e2 <= 2^{max(es)} | max numerator bits {bl}")

    if a.full:
        t0 = time.perf_counter()
        best = None
        best_j = -1
        for j in range(V):
            s = exact_score(W[j], b[j], hdec)
            if best is None or le(best, s):
                best, best_j = s, j
        dt_full = time.perf_counter() - t0
        print(f"FULL scan V {V}: {dt_full:.1f} s | exact argmax {best_j} "
              f"| float argmax {ref} | equal {best_j == ref}")

    # extrapolate the full scan honestly
    print(f"extrapolated full scan at {tps:.0f} tokens/s: {V / tps:.0f} s")


if __name__ == "__main__":
    main()
