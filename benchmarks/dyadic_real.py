"""The dyadic head on the real Qwen2.5-0.5B head: exactness and the decision.

Writes the real head as OCH1 (int16 mantissas, an exponent per row), checks
that dequantising is exactly the stored float64 values, and compares the three
decisions on a real hidden state:
  float     - the model's own float head;
  quantized - the existing int head (WS = 2**11 uniform scale);
  dyadic    - certified_topk_dyadic on the OCH1 head: the certificate's
              support, asserted to contain the exact dyadic argmax.
Also times the certified decision on the quantized and dyadic heads (same
process, within-run ratio only).

Usage: python benchmarks/dyadic_real.py [--reps 3]
"""
import argparse
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from omega_inference import (certified_topk, certified_topk_dyadic, dequant_head,  # noqa: E402
                             read_head, write_head)

MODEL = "Qwen/Qwen2.5-0.5B"
PROMPT = "The capital of France is"
HS, WS, D, K = 2 ** 9, 2 ** 11, 1, 8

ap = argparse.ArgumentParser()
ap.add_argument("--reps", type=int, default=3)
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.float32)
model.eval()
head = model.get_output_embeddings()
W = head.weight.detach().float().numpy()
b = head.bias.detach().float().numpy() if head.bias is not None else np.zeros(W.shape[0])
V, H = W.shape
Hs = H // K

with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "head.och1"
    write_head(path, W, b)
    m, e, mb = read_head(path)
Dq = dequant_head(m, e)
assert np.array_equal(Dq, np.ldexp(m.astype(np.float64), e[:, None]))
assert np.array_equal(np.ldexp(mb.astype(np.float64), e), mb * 2.0 ** e)
# float64 norm: norm() of a float32 array accumulates in single precision and
# moved the printed value by ~0.2% between runner CPUs (8.06e-6 vs 8.04e-6)
nW = np.linalg.norm(W.astype(np.float64))
rel = np.linalg.norm(Dq - W) / nW
wq = np.rint(W * WS).astype(np.int64)
bq = np.rint(b * WS).astype(np.int64)
rel_q = np.linalg.norm(wq / WS - W) / nW
print(f"V {V} | H {H} | K {K}")
print(f"relative L2: quantized (2**{WS.bit_length() - 1} scale) {rel_q:.2e} | dyadic {rel:.2e}")
print(f"exponents e: min {int(e.min())}, max {int(e.max())}, span {int(e.max() - e.min())} bits")

seq = tok(PROMPT, return_tensors="pt").input_ids
with torch.no_grad():
    mo = model.model(seq, use_cache=False)
h = mo.last_hidden_state[0, -1].numpy()
hq = np.rint(h * HS).astype(np.int64)

t_float = int(torch.argmax(head(torch.from_numpy(h))).item())
t_quant = int(np.argmax(bq + wq @ hq))
s_dy = np.ldexp(mb + m @ hq, e)
t_dy = int(np.argmax(s_dy))
print(f"token: float {t_float} | quantized {t_quant} | dyadic {t_dy}")
print(f"dyadic agrees with float: {t_dy == t_float} | quantized agrees: {t_quant == t_float}")

# --- the certified decision on both heads, same process --------------------
Mt = np.ascontiguousarray(m.T.astype(np.int64))
ra_d = [np.abs(m[:, k * Hs:(k + 1) * Hs]).sum(axis=1) for k in range(K)]
Wt = np.ascontiguousarray(wq.T)
ra_q = [np.abs(wq[:, k * Hs:(k + 1) * Hs]).sum(axis=1) for k in range(K)]


def boxes(ra, Wt_):
    lo = np.empty((K, V), np.int64)
    hi = np.empty((K, V), np.int64)
    for k in range(K):
        sl = slice(k * Hs, (k + 1) * Hs)
        z = hq[sl] @ Wt_[sl]
        lo[k] = z - D * ra[k]
        hi[k] = z + D * ra[k]
    return lo, hi


lo_q, hi_q = boxes(ra_q, Wt)
lo_d, hi_d = boxes(ra_d, Mt)
experts_q = [lambda k=k: hq[k * Hs:(k + 1) * Hs] @ Wt[k * Hs:(k + 1) * Hs] for k in range(K)]
experts_d = [lambda k=k: hq[k * Hs:(k + 1) * Hs] @ Mt[k * Hs:(k + 1) * Hs] for k in range(K)]


def timed(f):
    ts = []
    out = None
    for _ in range(a.reps):
        t0 = time.perf_counter()
        out = f()
        ts.append(1000 * (time.perf_counter() - t0))
    return out, min(ts), statistics.median(ts)


res_q, tq, mq = timed(lambda: certified_topk([1] * K, experts_q, 0, bq, 1,
                                            boxes=[(lo_q[k], hi_q[k]) for k in range(K)]))
res_d, td, md = timed(lambda: certified_topk_dyadic([1] * K, experts_d, 0, mb, 1, e,
                                                   boxes=[(lo_d[k], hi_d[k]) for k in range(K)]))
sup_q, cnt_q = res_q
sup_d, cnt_d = res_d
assert sup_q[0] == t_quant, (sup_q, t_quant)
assert sup_d[0] == t_dy, (sup_d, t_dy)
print(f"certified quantized: support {sup_q}, {cnt_q} evaluations, "
      f"best {tq:.1f} ms (median {mq:.1f})")
print(f"certified dyadic:    support {sup_d}, {cnt_d} evaluations, "
      f"best {td:.1f} ms (median {md:.1f})")
print("both supports contain their head's exact argmax (asserted)")
