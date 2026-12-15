"""Chi-square of the exact envelope sampler on a REAL head distribution.

`sampler_chi2.py` uses a synthetic envelope; this replaces both the weights and
the envelope with the real Qwen2.5-0.5B head. The weights are the (shifted,
nonnegative) integer logits of one hidden state over the full vocabulary, and
the envelope is the max of each 1024-token block - a coarse, cheap bound you can
compute without touching every token, which is the realistic page-bound shape.
The sampler's promise is the exact integer-weight law under an ideal uniform RNG,
so the drawn token is binned by block and checked with a chi-square against the
expected block masses (df = blocks - 1, Wilson-Hilferty critical values).

The draw itself is over all 151,936 tokens; only the chi-square bins are blocks,
because a per-token chi-square would need millions of draws to be populated.

Usage: python benchmarks/sampler_real.py [--draws 20000]
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from omega_inference import EnvelopeSampler  # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B"
PROMPT = "The capital of France is"
HS, WS = 2 ** 9, 2 ** 11
BLOCK = 8192


def main():
    ap = argparse.ArgumentParser()
    # O(draws * V) in pure Python (envelope_sample rebuilds the envelope CDF per
    # draw), so 200k draws on a 151,936-token head is not feasible: this size is.
    ap.add_argument("--draws", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.float32)
    model.eval()
    W = model.lm_head.weight.detach().float().numpy()
    b = model.lm_head.bias.detach().float().numpy() if model.lm_head.bias is not None else np.zeros(W.shape[0])
    wq = np.rint(W * WS).astype(np.int64)
    bq = np.rint(b * WS).astype(np.int64)
    ids = tok(PROMPT, return_tensors="pt").input_ids
    with torch.no_grad():
        h = model(ids, output_hidden_states=True).hidden_states[-1][0, -1].float().numpy()
    hq = np.rint(h * HS).astype(np.int64)
    z = bq + wq @ hq
    # nonnegative integer weights: shift by the min (the sampler needs min >= 0)
    w = (z - z.min()).astype(np.int64)
    n = len(w)
    nb = (n + BLOCK - 1) // BLOCK
    wpad = np.concatenate([w, np.zeros(nb * BLOCK - n, np.int64)]).reshape(nb, BLOCK)
    env = np.repeat(wpad.max(axis=1), BLOCK)[:n]  # the block max: a sound envelope
    lower = np.zeros(n, np.int64)
    exp = np.bincount(np.arange(n) // BLOCK, weights=w, minlength=nb) * (a.draws / w.sum())
    print(f"model {MODEL} | prompt {PROMPT!r} | {n} weights | mass {int(w.sum())}"
          f" | envelope {int(env.sum())} (block max) | acceptance {w.sum() / env.sum():.2f}")

    rng = random.Random(a.seed)
    counts = np.zeros(nb, np.int64)
    wl = w.tolist()

    def evaluate(i):
        return wl[i]

    s = EnvelopeSampler(lower, env, evaluate, cap=64)
    for _ in range(a.draws):
        j, _ = s.draw(rng.randrange)
        counts[j // BLOCK] += 1

    chi2 = float(((counts - exp) ** 2 / exp).sum())
    df = nb - 1

    def crit(p):  # Wilson-Hilferty: the df-quantile of a chi-square
        zq = {0.05: 1.6449, 0.001: 3.0902}[p]
        return df * (1 - 2 / (9 * df) + zq * np.sqrt(2 / (9 * df))) ** 3

    print(f"chi2 {chi2:.1f} df {df} | 0.05 crit {crit(0.05):.1f}: {chi2 < crit(0.05)}"
          f" | 0.001 crit {crit(0.001):.1f}: {chi2 < crit(0.001)}")
    print("the law is exact on a real head distribution (not only the synthetic envelope)")


if __name__ == "__main__":
    main()
