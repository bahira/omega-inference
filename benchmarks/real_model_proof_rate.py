"""When does the integer certificate prove the float argmax on a real LM head?

Hypothesis: on Qwen2.5-0.5B (CPU, float32 weights and activations) the proven
integer certificate of `real_model_rounded_bounds.HeadProver` succeeds for most
prompts when the top-2 float64 score gap exceeds twice the error term E, and
fails when the distribution is flat (gap of the order of E).

Method: 24 prompts (the 16 of real_model_page_bounds.py plus 8 new ones), the
last-position hidden state of each, the lm_head as W, b. For every prompt and
(S, Sx) in {(2^13, 2^9), (2^14, 2^10)} run HeadProver.certify() and record
proven / tightest gap / rivals above the winner's lower end / max E, together
with the exact float64 top-2 score gap of W @ h + b. Then a split sweep on the
most marginal proved prompt (S*Sx from 2^20 to 2^24), a float32-vs-float64 argmax
comparison, and the cost of one certificate against the dense float head.

Every number comes from this run on this machine (shared, loaded, CPU, no GPU);
timings are noisy under load.

Usage: python benchmarks/real_model_proof_rate.py [--json out.json]
"""
import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from real_model_rounded_bounds import MODEL, HeadProver, head

PROMPTS = [
    # the 16 prompts of real_model_page_bounds.py
    "The capital of France is",
    "The largest planet in the solar system is",
    "In 1969, humans first landed on",
    "The chemical symbol for gold is",
    "My favorite kind of music is",
    "The quick brown fox jumps over",
    "Once upon a time there was a",
    "The speed of light in a vacuum is",
    "Paris is known for its",
    "The function that returns the length of a list in Python is",
    "Water boils at a temperature of",
    "The author of Romeo and Juliet is",
    "A neural network is trained by",
    "The largest ocean on Earth is",
    "One plus one equals",
    "The planet closest to the sun is",
    # 8 new prompts
    "The square root of 144 is",
    "The first president of the United States was",
    "A triangle with three equal sides is called",
    "The currency used in Japan is",
    "The chemical formula for table salt is",
    "The largest mammal on Earth is",
    "If today is Monday, tomorrow is",
    "The opposite of hot is",
]

SCALES = [(2 ** 13, 2 ** 9), (2 ** 14, 2 ** 10)]


class CachedProver(HeadProver):
    """HeadProver with the weight-only quantization shared across prompts.

    Same math: wq, o and row_abs depend only on W, b and the scales, so they are
    computed once per (S, Sx) instead of once per prompt. certify() is unchanged.
    """

    _wq, _o, _row_abs = {}, {}, {}

    def __init__(self, h, W, b, S, Sx):
        self.S, self.Sx = S, Sx
        self.V, self.H = W.shape
        if S not in CachedProver._wq:
            CachedProver._wq[S] = np.rint(W * S).astype(np.int64)
            CachedProver._row_abs = np.abs(W).sum(axis=1)
        if (S, Sx) not in CachedProver._o:
            CachedProver._o[(S, Sx)] = np.rint(b * S * Sx).astype(np.int64)
        self.wq = CachedProver._wq[S]
        self.o = CachedProver._o[(S, Sx)]
        self.row_abs = CachedProver._row_abs
        self.hq = np.rint(h * Sx).astype(np.int64)
        self.h_abs = np.abs(h).sum()


def load_all(prompts):
    """Last-position hidden state and float32 logits of every prompt, plus W, b."""
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.float32)
    model.eval()
    hs, logits32 = [], []
    with torch.no_grad():
        for t in prompts:
            ids = tok(t, return_tensors="pt").input_ids
            out = model(ids, output_hidden_states=True)
            hs.append(out.hidden_states[-1][0, -1].float().numpy().astype(np.float64))
            logits32.append(out.logits[0, -1].float().numpy())
    W = model.lm_head.weight.detach().float().numpy().astype(np.float64)
    b = (model.lm_head.bias.detach().float().numpy() if model.lm_head.bias is not None
         else np.zeros(len(W))).astype(np.float64)
    return np.array(hs), W, b, np.array(logits32)


def median_ms(fn, repeat=7):
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1e3


def top2(s):
    """Exact top-2 of a float64 score vector: (winner, runner-up, gap)."""
    idx = np.argsort(-s)[:2]
    return int(idx[0]), int(idx[1]), float(s[idx[0]] - s[idx[1]])


def phi(table):
    """Phi coefficient of a 2x2 table [[a, b], [c, d]]."""
    (a, b), (c, d) = table
    den = math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    return 0.0 if den == 0 else (a * d - b * c) / den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    args = ap.parse_args()

    hs, W, b, logits32 = load_all(PROMPTS)
    V, H = W.shape
    print(f"model {MODEL} | V {V} | H {H} | prompts {len(PROMPTS)}")
    # the single-prompt reference path must agree with this multi-prompt loader
    h0, W0, b0, l0 = head()
    agree = (np.array_equal(hs[0], h0) and np.array_equal(W, W0)
             and np.array_equal(b, b0) and np.array_equal(logits32[0], l0))
    print(f"cross-check against real_model_rounded_bounds.head(): h/W/b/logits identical {agree}")

    results = {"model": MODEL, "V": V, "H": H, "prompts": PROMPTS,
               "head_cross_check_identical": bool(agree), "scales": {}, "per_prompt": [],
               "top2_vs_2E": {}, "sweep": {}, "float32_vs_float64": {}, "cost": {}}

    # (a) proof rate over 24 prompts at two scales
    for S, Sx in SCALES:
        key = f"2^{int(math.log2(S * Sx))}"
        rows = []
        for p, h in enumerate(hs):
            s64 = b + W @ h
            w64 = int(np.argmax(s64))
            w32 = int(np.argmax(logits32[p]))
            t1, t2, gap = top2(s64)
            r = CachedProver(h, W, b, S, Sx).certify()
            row = {"prompt": p, "S": S, "Sx": Sx, "proven": bool(r["proven"]),
                   "winner": r["winner"], "winner_is_float64_argmax": r["winner"] == w64,
                   "winner_is_float32_argmax": r["winner"] == w32,
                   "tightest_gap": r["tightest_gap"], "tightest_rival": r["tightest_rival"],
                   "rivals_above_lo_a": r["rivals_above_lo_a"],
                   "max_E": r["max_E"], "median_E": r["median_E"],
                   "top2_gap": gap, "top2_winner": t1, "top2_runner_up": t2,
                   # E is in scaled integer units, the gap in float64 score units
                   "gap_over_2E": gap * S * Sx > 2 * r["max_E"]}
            rows.append(row)
            results["per_prompt"].append(row)
        proven = [x for x in rows if x["proven"]]
        table = [[sum(1 for x in rows if x["gap_over_2E"] and x["proven"]),
                  sum(1 for x in rows if x["gap_over_2E"] and not x["proven"])],
                 [sum(1 for x in rows if not x["gap_over_2E"] and x["proven"]),
                  sum(1 for x in rows if not x["gap_over_2E"] and not x["proven"])]]
        agg = {"proven": len(proven), "of": len(rows),
               "median_tightest_gap": statistics.median(x["tightest_gap"] for x in rows),
               "min_tightest_gap_proven": min((x["tightest_gap"] for x in proven), default=None),
               "median_rivals_above_lo_a": statistics.median(x["rivals_above_lo_a"] for x in rows),
               "max_E": max(x["max_E"] for x in rows),
               "median_E": statistics.median(x["median_E"] for x in rows),
               "median_top2_gap": statistics.median(x["top2_gap"] for x in rows),
               "winner_matches_float64": sum(x["winner_is_float64_argmax"] for x in rows),
               "winner_matches_float32": sum(x["winner_is_float32_argmax"] for x in rows)}
        results["scales"][key] = agg
        results["top2_vs_2E"][key] = {"table_rows_gap_gt_2E": table,
                                     "phi": phi(table)}
        print(f"\n[{key}] proven {agg['proven']}/{agg['of']} | median tightest gap "
              f"{agg['median_tightest_gap']} | median rivals {agg['median_rivals_above_lo_a']} "
              f"| E max {agg['max_E']:.3e} | median top-2 gap {agg['median_top2_gap']:.3e} "
              f"| winner == float64 {agg['winner_matches_float64']}/{agg['of']} "
              f"| joint (gap>2E, proven) {table} phi {phi(table):.2f}")

    print("\nper-prompt (P=proven, g=tightest gap, r=rivals, E=max_E, d=top2 float64 gap):")
    by = {(x["prompt"], x["S"]): x for x in results["per_prompt"]}
    for p in range(len(PROMPTS)):
        a = by[(p, SCALES[0][0])]
        c = by[(p, SCALES[1][0])]
        print(f"{p:2d} {PROMPTS[p][:44]:44s} | 2^22 {'P' if a['proven'] else '-'} g={a['tightest_gap']:>8d} "
              f"r={a['rivals_above_lo_a']:>3d} E={a['max_E']:.2e} | 2^24 {'P' if c['proven'] else '-'} "
              f"g={c['tightest_gap']:>8d} r={c['rivals_above_lo_a']:>3d} E={c['max_E']:.2e} | d={a['top2_gap']:.3e}")

    # (b) split sweep on the most marginal proved prompt (smallest gap at 2^22)
    base = [x for x in results["per_prompt"] if x["S"] * x["Sx"] == SCALES[0][0] * SCALES[0][1] and x["proven"]]
    marginal = min(base, key=lambda x: x["tightest_gap"]) if base else None
    if marginal is not None:
        p = marginal["prompt"]
        h = hs[p]
        results["sweep"]["prompt"] = p
        results["sweep"]["rows"] = []
        print(f"\nsplit sweep on the most marginal proved prompt ({p}: {PROMPTS[p]!r}):")
        for k in range(20, 25):
            for a in range(max(8, k - 14), min(17, k - 5) + 1, 2):
                S, Sx = 2 ** a, 2 ** (k - a)
                r = CachedProver(h, W, b, S, Sx).certify()
                row = {"product_log2": k, "S_log2": a, "Sx_log2": k - a,
                       "proven": bool(r["proven"]), "tightest_gap": r["tightest_gap"],
                       "rivals_above_lo_a": r["rivals_above_lo_a"], "max_E": r["max_E"]}
                results["sweep"]["rows"].append(row)
                print(f"  S*Sx=2^{k} S=2^{a} Sx=2^{k - a}: {'P' if r['proven'] else '-'} "
                      f"gap={r['tightest_gap']:>8d} rivals={r['rivals_above_lo_a']:>3d} E={r['max_E']:.2e}")

    # (c) float32 (torch logits) vs float64 argmax of W @ h + b
    dis = []
    for p, h in enumerate(hs):
        w32 = int(np.argmax(logits32[p]))
        s64 = b + W @ h
        w64 = int(np.argmax(s64))
        if w32 != w64:
            t1, t2, gap = top2(s64)
            dis.append({"prompt": p, "float32": w32, "float64": w64,
                        "top2_gap": gap,
                        "float32_score_of_64": float(logits32[p][w64]),
                        "float64_score_of_32": float(s64[w32])})
    results["float32_vs_float64"] = {"disagreements": len(dis), "of": len(hs), "rows": dis}
    print(f"\nfloat32 (torch logits) vs float64 (W @ h + b) argmax: {len(dis)}/{len(hs)} disagreements")
    for x in dis:
        print(f"  prompt {x['prompt']} {PROMPTS[x['prompt']][:40]!r}: float32 {x['float32']} vs "
              f"float64 {x['float64']}, top-2 float64 gap {x['top2_gap']:.3e}")

    # (d) cost of one certificate vs the dense float head
    h = hs[0]
    dense64 = median_ms(lambda: W @ h)
    W32, h32 = W.astype(np.float32), h.astype(np.float32)
    dense32 = median_ms(lambda: W32 @ h32)
    cert = {}
    for S, Sx in SCALES:
        prover = CachedProver(h, W, b, S, Sx)
        cert[f"2^{int(math.log2(S * Sx))}"] = median_ms(prover.certify, repeat=5)
    results["cost"] = {"dense_float64_ms": dense64, "dense_float32_ms": dense32,
                       "certify_ms": cert,
                       "certify_over_dense64": {k: v / dense64 for k, v in cert.items()}}
    print(f"\ndense float head: float64 {dense64:.2f} ms, float32 {dense32:.2f} ms")
    for k, v in cert.items():
        print(f"certificate at {k}: {v:.2f} ms ({v / dense64:.1f}x the dense float64 head)")

    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
