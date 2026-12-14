"""Exact expert skipping on the real Qwen2.5-0.5B LM head, corrected center bound.

The head (V outputs, H hidden) is split into K=8 experts over hidden-dimension
shards. Each expert's score vector is bounded exactly by an integer box [lo, hi]
derived from the query hidden state known to +/-1 integer step (hq at HS=2**9,
weights at WS=2**11, bias folded into shard 0). expert_argmax then evaluates
shards lazily and must return the exact dense argmax. Three bound setups:
  boxes          per-shard integer box only
  boxes+midpoint box plus the Euclidean ball bound around the box midpoint
  boxes+corner   box plus the ball bound around a box corner (lo)

Every winner is checked against the dense integer argmax of bq + wq @ hq; a
mismatch is a bug and is reported, never hidden. The per-shard boxes are also
checked to contain the exact integer scores.

Head-only throughput: dense float LM head (torch Linear) vs dense integer
argmax (wq @ hq) vs expert_argmax (pure-Python core, numpy experts), wall time
per token, batch 1 and batch 8 hidden states, median of 5.

Run: python benchmarks/real_model_skip2.py [smoke]
Honest limits: one 0.5B model, CPU, loaded machine, 8 prompts; the core here is
the Python implementation (no C kernel); this times the LM head only, not
decoding, and skip rates on this head do not imply skip rates elsewhere.
"""
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omega_inference import expert_argmax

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
REPEATS = 5
SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"
if SMOKE:  # exercises every code path with one prompt and one repeat
    PROMPTS, REPEATS = PROMPTS[:1], 1

tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.float32)
model.eval()
W = model.lm_head.weight.detach().float().numpy()
b = model.lm_head.bias.detach().float().numpy() if model.lm_head.bias is not None else np.zeros(W.shape[0])
wq = np.rint(W * WS).astype(np.int64)
bq = np.rint(b * WS).astype(np.int64)
V, H = wq.shape
Hs = H // K
assert Hs * K == H
print(f"model {MODEL} | V {V} | H {H} | K {K} shards of {Hs} | HS {HS} | WS {WS} | D {D}", flush=True)

hidden = []
with torch.no_grad():
    for t in PROMPTS:
        ids = tok(t, return_tensors="pt").input_ids
        hidden.append(model(ids, output_hidden_states=True).hidden_states[-1][0, -1].float().numpy())
hqs = np.rint(np.array(hidden) * HS).astype(np.int64)


def shard_boxes(hq):
    """Exact integer box of each shard's score vector for hidden in hq +/- D."""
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
    return lo, hi


def shard_experts(hq):
    return [lambda k=k: wq[:, k * Hs:(k + 1) * Hs] @ hq[k * Hs:(k + 1) * Hs] for k in range(K)]


def timed(fn, reps=REPEATS):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


# ---- a) exact skipping on the prompts ---------------------------------------
gates = [1] * K
boxes = []
evals = {"boxes": [], "boxes+midpoint": [], "boxes+corner": []}
winners = {k: [] for k in evals}
dense_winners = []
mismatches = 0
box_s = []
for n, hq in enumerate(hqs):
    t0 = time.perf_counter()
    lo, hi = shard_boxes(hq)
    box_s.append(time.perf_counter() - t0)
    boxes.append((lo, hi))
    z = bq + wq @ hq
    dense = int(np.argmax(z))
    dense_winners.append(dense)
    assert (lo.sum(axis=0) <= z).all() and (z <= hi.sum(axis=0)).all(), "box is not sound"
    experts = shard_experts(hq)
    bx = [(lo[k], hi[k]) for k in range(K)]
    setups = {
        "boxes": dict(boxes=bx),
        "boxes+midpoint": dict(boxes=bx, centers=[(lo[k] + hi[k]) // 2 for k in range(K)]),
        "boxes+corner": dict(boxes=bx, centers=[lo[k] for k in range(K)]),
    }
    for name, kw in setups.items():
        w, cnt = expert_argmax(gates, experts, 0, bq, **kw)
        evals[name].append(cnt)
        winners[name].append(w)
        mismatches += w != dense
    print(f"prompt {n} done: dense {dense} | " + " | ".join(f"{k} {winners[k][n]} ({evals[k][n]})" for k in evals), flush=True)

print("\n== a) exact skipping (K=8 shards) ==")
print(f"{'#':>2} {'dense':>6} {'boxes':>10} {'box+mid':>10} {'box+crn':>10}  all==dense")
for n in range(len(hqs)):
    ws = [winners[k][n] for k in evals]
    print(f"{n:>2} {dense_winners[n]:>6} " + " ".join(f"{w:>6} ({evals[k][n]})" for w, k in zip(ws, evals)) +
          f"  {all(w == dense_winners[n] for w in ws)}")
print(f"mismatches vs dense integer argmax: {mismatches}")
assert mismatches == 0, "BUG: a skipped winner differs from the dense argmax"

# ---- b) head-only throughput ------------------------------------------------
def dense_float(batch):
    hb = torch.from_numpy(np.stack(hidden[:batch])).float()
    with torch.no_grad():
        model.lm_head(hb)


def dense_int(batch):
    for n in range(batch):
        int(np.argmax(bq + wq @ hqs[n]))


def skip(batch):
    for n in range(batch):
        hq = hqs[n]
        lo, hi = boxes[n]
        expert_argmax(gates, shard_experts(hq), 0, bq,
                      boxes=[(lo[k], hi[k]) for k in range(K)],
                      centers=[(lo[k] + hi[k]) // 2 for k in range(K)])


print("\n== b) head-only throughput, median of repeats (loaded machine) ==", flush=True)
timing = {}
for batch in [b for b in (1, 8) if b <= len(hidden)]:
    row = {}
    for name, fn in (("dense_float_head", dense_float), ("dense_int_argmax", dense_int), ("skip_box_mid", skip)):
        ms = 1000 * timed(lambda: fn(batch))
        row[name] = {"total_ms": round(ms, 2), "per_token_ms": round(ms / batch, 2)}
    row["skip_over_dense_float_per_token"] = round(row["skip_box_mid"]["per_token_ms"] / row["dense_float_head"]["per_token_ms"], 3)
    row["skip_over_dense_int_per_token"] = round(row["skip_box_mid"]["per_token_ms"] / row["dense_int_argmax"]["per_token_ms"], 3)
    timing[f"batch{batch}"] = row
    print(f"batch {batch}: " + " | ".join(
        f"{n} {r['total_ms']:.1f} ms total, {r['per_token_ms']:.2f} ms/token"
        for n, r in row.items() if isinstance(r, dict)))
    print(f"          skip / dense-float = {row['skip_over_dense_float_per_token']}x, "
          f"skip / dense-int = {row['skip_over_dense_int_per_token']}x (per token)", flush=True)

# ---- c) shards evaluated ----------------------------------------------------
print("\n== c) shards evaluated of K=8 (mean over prompts) ==")
shard_stats = {}
for name, xs in evals.items():
    shard_stats[name] = {"mean": round(statistics.mean(xs), 3), "min": min(xs), "max": max(xs)}
    print(f"{name:>14}: mean {statistics.mean(xs):.3f}  min {min(xs)}  max {max(xs)}")
print(f"box build per prompt: median {1000 * statistics.median(box_s):.1f} ms")

print("\n== json ==")
print(json.dumps({"prompts": len(PROMPTS), "K": K, "HS": HS, "WS": WS, "D": D,
                  "dense_winners": dense_winners, "winners": winners, "evals": evals,
                  "mismatches": mismatches, "shard_stats": shard_stats,
                  "timing_ms": timing,
                  "box_build_ms_median": round(1000 * statistics.median(box_s), 1)}, indent=1))
