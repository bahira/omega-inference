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

Also reports the Qwen2.5-0.5B head: is the float argmax provable, and at which scales?
And checks the interval against exact rational scores (Fraction) on a sample of tokens.

Usage: python benchmarks/real_model_rounded_bounds.py [--json out.json]
"""
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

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


def certify_head(h, W, b, S, Sx):
    """Returns the integer certificate data and the verdict."""
    V, H = W.shape
    wq = np.rint(W * S).astype(np.int64)
    hq = np.rint(h * Sx).astype(np.int64)
    z = wq @ hq
    o = np.rint(b * S * Sx).astype(np.int64)
    # E'_j = ceil(E_j * S * Sx) + 1, E_j = sum_i |W|/(2Sx) + |h|/(2S) + 1/(4 S Sx)
    E = (np.abs(W) @ (np.full(H, 0.5 / Sx) * S * Sx)
         + np.abs(h) @ (np.full(H, 0.5 / S) * S * Sx)
         + np.full(V, H * 0.25 / (S * Sx) * S * Sx))
    E = np.ceil(E).astype(np.int64) + 1
    score_lo = z + o - E
    score_hi = z + o + E
    a = int(np.argmax(z + o))
    # the exact winner test with the fixed tie rule: a is proven iff
    # lo[a] - int(j<a) >= hi[j] for every j != a
    worst = None
    proven = True
    for j in range(V):
        if j == a:
            continue
        need = int(j < a)
        gap = int(score_lo[a]) - need - int(score_hi[j])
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    h, W, b, logits = head()
    V, H = W.shape
    ref = int(np.argmax(logits))
    print(f"model {MODEL} | V {V} | H {H} | float argmax {ref}")
    results = {"model": MODEL, "V": V, "H": H, "float_argmax": ref, "scales": []}
    for S, Sx in [(2 ** 12, 2 ** 9), (2 ** 13, 2 ** 10), (2 ** 14, 2 ** 10),
                  (2 ** 14, 2 ** 11), (2 ** 16, 2 ** 12)]:
        r = certify_head(h, W, b, S, Sx)
        r["S"] = S
        r["Sx"] = Sx
        r["winner_is_float_argmax"] = r["winner"] == ref
        sample = [ref] + [int(x) for x in np.random.default_rng(0).choice(V, 20)]
        r["exact_violations"] = exact_check(h, W, b, S, Sx, sample) if (r["proven"] or S == 2 ** 12) else None
        results["scales"].append(r)
        print(f"S=2^{int(math.log2(S))} Sx=2^{int(math.log2(Sx))}: winner {r['winner']} "
              f"({'== float' if r['winner_is_float_argmax'] else '!= float'}) | proven {r['proven']} "
              f"| tightest gap {r['tightest_gap']} | rivals above lo_a {r['rivals_above_lo_a']} "
              f"| E max {r['max_E']:.3e} | exact-interval violations {r['exact_violations']}")
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
