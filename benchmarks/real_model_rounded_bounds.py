"""Proven argmax of a real float LM head with integer-only arithmetic.

Idea (combining the exact-integer certificates with the rounding-error discipline of
XPv4's page bounds and the Kulisch accumulators): a float dot product can be bounded
exactly by an integer dot product plus a *proven* error term, because every float is an
exact rational.

For x_i in an exact box and scores s_j = b_j + sum_i W[j,i] h[i]:

  W[j,i] = wq[j,i]/S + ew,  |ew| <= 1/(2S)
  h[i]   = hq[i]/Sx + eh,   |eh| <= 1/(2Sx)

so the integer score z_j = sum_i wq[j,i] hq[i] satisfies

  |s_j - b_j - z_j/(S*Sx)| <= E_j = sum_i (|W[j,i]|/(2Sx) + |h[i]|/(2S) + 1/(4*S*Sx))

and with o_j = round(b_j*S*Sx), |o_j - b_j*S*Sx| <= 1/2, the scaled true score
S*Sx*s_j lies in [z_j + o_j - E'_j, z_j + o_j + E'_j] with E'_j = ceil(E_j*S*Sx) + 1.

If for the candidate a (integer argmax, same tie rule) the lower end of a's interval
exceeds the upper end of every other j's interval (strictly, with the tie rule), then a
is *proven* to be the float argmax - no floating-point assumption anywhere in the
decision.

Also reports the Qwen2.5-0.5B head: is the float argmax provable, at which scales, and
what the certificate costs against the dense float head (one int64 matmul plus O(V)
work per query, after a one-time quantization of the weights).

Usage: python benchmarks/real_model_rounded_bounds.py [--json out.json]
"""
import argparse
import json
import math
import statistics
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B"
PROMPT = "The capital of France is"


def head(model_id=MODEL):
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True, dtype=torch.float32)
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


class HeadProver:
    """The integer certificate for one head and one hidden state, at scale (S, Sx).

    Everything that depends only on the weights is computed once in __init__
    (the quantization, the rounded bias, the |W| row sums); certify() is then one
    int64 matmul plus O(V) work.
    """

    def __init__(self, h, W, b, S, Sx):
        self.S, self.Sx = S, Sx
        self.V, self.H = W.shape
        self.wq = np.rint(W * S).astype(np.int64)
        self.hq = np.rint(h * Sx).astype(np.int64)
        self.o = np.rint(b * S * Sx).astype(np.int64)
        self.row_abs = np.abs(W).sum(axis=1)
        self.h_abs = np.abs(h).sum()

    def certify(self):
        S, Sx, V, H = self.S, self.Sx, self.V, self.H
        z = self.wq @ self.hq
        # E'_j = ceil( (row_abs[j]/(2Sx) + h_abs/(2S) + H/(4 S Sx)) * S Sx ) + 1
        E = np.ceil(self.row_abs * (S / 2) + np.full(V, self.h_abs * (Sx / 2) + H / 4)).astype(np.int64) + 1
        score_lo = z + self.o - E
        score_hi = z + self.o + E
        a = int(np.argmax(z + self.o))
        worst = None
        proven = True
        for j in range(V):
            if j == a:
                continue
            gap = int(score_lo[a]) - int(j < a) - int(score_hi[j])
            if worst is None or gap < worst[0]:
                worst = (gap, j)
            if gap < 0:
                proven = False
        rivals = int(np.sum(score_hi > score_lo[a]))
        return {"proven": proven, "winner": a, "tightest_gap": worst[0],
                "tightest_rival": worst[1], "rivals_above_lo_a": rivals,
                "max_E": int(E.max()), "median_E": int(np.median(E)), "scale": S * Sx}


def exact_check(h, W, b, S, Sx, sample):
    """The interval must contain the exact rational score of each sampled token."""
    V, H = W.shape
    wq = np.rint(W * S).astype(np.int64)
    hq = np.rint(h * Sx).astype(np.int64)
    o = np.rint(b * S * Sx).astype(np.int64)
    z = wq @ hq
    E = (np.abs(W) @ (np.full(H, 0.5 / Sx) * S * Sx)
         + np.abs(h) @ (np.full(H, 0.5 / S) * S * Sx)
         + np.full(V, H * 0.25 / (S * Sx) * S * Sx))
    E = np.ceil(E).astype(np.int64) + 1
    bad = 0
    for j in sample:
        exact = Fraction(float(b[j])) + sum(Fraction(float(W[j, i])) * Fraction(float(h[i])) for i in range(H))
        scaled = exact * S * Sx
        if not (Fraction(int(z[j] + o[j] - E[j])) <= scaled <= Fraction(int(z[j] + o[j] + E[j]))):
            bad += 1
    return bad


def median_ms(fn, repeat=5):
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--model", default=MODEL, help="a locally cached causal LM")
    ap.add_argument("--quick", action="store_true", help="only the 2^21 and 2^22 scales")
    a = ap.parse_args()
    h, W, b, logits = head(a.model)
    V, H = W.shape
    ref = int(np.argmax(logits))
    print(f"model {a.model} | V {V} | H {H} | float argmax {ref}")
    results = {"model": a.model, "V": V, "H": H, "float_argmax": ref, "scales": []}
    scales = [(2 ** 12, 2 ** 9), (2 ** 13, 2 ** 9)] if a.quick else [
        (2 ** 12, 2 ** 9), (2 ** 13, 2 ** 10), (2 ** 14, 2 ** 10),
        (2 ** 14, 2 ** 11), (2 ** 16, 2 ** 12)]
    for S, Sx in scales:
        prover = HeadProver(h, W, b, S, Sx)
        r = prover.certify()
        r["S"] = S
        r["Sx"] = Sx
        r["winner_is_float_argmax"] = r["winner"] == ref
        sample = [ref] + [int(x) for x in np.random.default_rng(0).choice(V, 20)]
        r["exact_violations"] = exact_check(h, W, b, S, Sx, sample) if (r["proven"] or S == 2 ** 12) else None
        r["certify_ms"] = round(median_ms(prover.certify), 2)
        results["scales"].append(r)
        print(f"S=2^{int(math.log2(S))} Sx=2^{int(math.log2(Sx))}: winner {r['winner']} "
              f"({'== float' if r['winner_is_float_argmax'] else '!= float'}) | proven {r['proven']} "
              f"| tightest gap {r['tightest_gap']} | rivals above lo_a {r['rivals_above_lo_a']} "
              f"| E max {r['max_E']:.3e} | exact-interval violations {r['exact_violations']} "
              f"| certify {r['certify_ms']} ms")
    # cost against the dense float head (the baseline this certificate is about)
    dense = median_ms(lambda: W @ h)
    results["dense_head_ms"] = round(dense, 2)
    results["certify_vs_dense"] = round(results["scales"][-1]["certify_ms"] / dense, 2)
    print(f"\ndense float head {dense:.2f} ms | certificate at 2^28 {results['scales'][-1]['certify_ms']} ms "
          f"({results['certify_vs_dense']}x the dense head): a proof, not a speedup")
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
