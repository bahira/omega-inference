"""How many tokens must the certified head actually dot-product?

A weight-only envelope, precomputed once from the head, gives a cheap upper
bound on every token's score: |w.h| <= ||w||_2 ||h||_2 per shard (summed), or
||w||_1 ||h||_inf. Every token whose upper bound is below the k-th best exact
score is proven out with no dot product at all.

This measures, on the real Qwen2.5-0.5B head and a real hidden state, how many
tokens survive that round for k = 1 and k = 10 - i.e. the true size of the
certified decision once the envelopes are stored next to the weights. Counts,
not timings: deterministic and independent of the machine's load.

Usage: python benchmarks/prune_real.py
"""
from math import isqrt

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B"
PROMPT = "The capital of France is"
HS, WS, K = 2 ** 9, 2 ** 11, 8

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

seq = tok(PROMPT, return_tensors="pt").input_ids
with torch.no_grad():
    mo = model.model(seq, use_cache=False)
h = mo.last_hidden_state[0, -1].numpy()
hq = np.rint(h * HS).astype(np.int64)

s = bq + wq @ hq                     # the exact integer scores (ground truth)
win = int(np.argmax(s))
order = np.argsort(-s, kind="stable")

# --- the weight-only envelopes, precomputed once ---------------------------
l2w = np.empty((K, V), np.int64)
l1w = np.empty((K, V), np.int64)
l2h = np.empty(K, np.int64)
lih = np.empty(K, np.int64)
for k in range(K):
    sl = slice(k * Hs, (k + 1) * Hs)
    Wk = wq[:, sl]
    sq = (Wk * Wk).sum(1)
    # floor(sqrt) + 1 >= the true norm for any float sqrt (error << 1 below 2^53)
    l2w[k] = np.floor(np.sqrt(sq.astype(np.float64))).astype(np.int64) + 1
    l1w[k] = np.abs(Wk).sum(1)
    hk = hq[sl]
    l2h[k] = isqrt(int((hk * hk).sum())) + 1
    lih[k] = int(np.abs(hk).max())

up_cs = bq + (l2w * l2h[:, None]).sum(0)     # rigorous upper bound on every score
up_l1 = bq + (l1w * lih[:, None]).sum(0)     # a second, different bound


def survivors(up, k):
    """Tokens not excluded after proving the k-th best exact score (tie rule)."""
    thr = s[order[k - 1]]
    t = order[k - 1]
    excluded = (up < thr) | ((up == thr) & (t < np.arange(V)))
    return int(V - excluded.sum()), thr


print(f"model {MODEL} | V {V} | H {H} | K {K} shards | prompt {PROMPT!r}")
print(f"exact scores: winner {win}, best {s[win]}, 10th {s[order[9]]}, "
      f"median {int(np.median(s))}, min {int(s.min())}")
print(f"per-token work today: V*H = {V * H:,} multiply-adds (the matvec)")
print()
for k in (1, 10):
    ncs, thr = survivors(up_cs, k)
    nl1, _ = survivors(up_l1, k)
    print(f"k={k:2d}: threshold (exact {k}-th best) {thr}")
    print(f"      Cauchy-Schwarz   survivors {ncs:7,} / {V:,}  ({100 * ncs / V:6.2f}%)"
          f"  -> work V*K + survivors*H = {V * K + ncs * H:,}")
    print(f"      L1 * Linf        survivors {nl1:7,} / {V:,}  ({100 * nl1 / V:6.2f}%)"
          f"  -> work V*K + survivors*H = {V * K + nl1 * H:,}")
print()
print(f"the bound round costs V*K = {V * K:,} mul-adds, {H // K}x less than the matvec")

# --- the dyadic format: exact float dequantisation, exact comparison --------
# a power-of-two scale makes m * 2**e exact in float64, so a head written as
# int8 mantissas with power-of-two scales IS the float head - the certificate
# decides its argmax exactly by cross-shifted integer comparison.
m = np.array([127, -64, 31], np.int64)
e = np.array([3, 3, 3], np.int64)
assert np.all(m * 2.0 ** e == (m << e).astype(np.float64)), "power-of-two dequant is not exact"
# across rows, float64 can still tie where the exact product differs (constructed
# case: 2^53 needs 54 bits) - real per-row scales span ~10 bits, so this is a
# guarantee, not an observed failure.
a, ee = [2 ** 52, 2 ** 53 + 1], [1, 0]
exact_win = max(range(2), key=lambda i: ((a[i] << ee[i], -i)))
float_win = int(np.argmax(np.array([a[i] * 2.0 ** ee[i] for i in range(2)])))
print(f"dyadic demo: exact winner {exact_win}, float64 winner {float_win} "
      f"(identical dequant values, different comparison)")
