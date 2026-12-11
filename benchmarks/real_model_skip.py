"""Real model test: Qwen2.5-0.5B (cached locally), vocabulary-horizon style.

Runs the LM head densely on a short prompt, takes the integer hidden state and
logits, derives true per-token bounds by exact interval arithmetic on the integer
formula, then checks that the lazy exact argmax (bounded skipping) returns the
same token as the dense integer argmax while evaluating fewer tokens.

Scales are chosen so the integer score stays inside the kernel's +/-4S clip.
Honest limits: 0.5B LM on CPU, one prompt; this measures the skipping mechanism
on a real head, not model quality. Quantization rounding is reported, not hidden.
"""
import ctypes as ct
import subprocess
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

P = Path(__file__).resolve().parent
BUILD = P / "_lazy_build"
BUILD.mkdir(exist_ok=True)
MODEL = "Qwen/Qwen2.5-0.5B"

tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.float32)
model.eval()
text = "The capital of France is"
ids = tok(text, return_tensors="pt").input_ids

with torch.no_grad():
    out = model(ids, output_hidden_states=True)
    hidden = out.hidden_states[-1][0, -1].float().numpy()
    logits = out.logits[0, -1].float().numpy()
V, H = logits.shape[0], hidden.shape[0]
float_winner = int(np.argmax(logits))
print("model", MODEL, "| V", V, "| H", H, "| float argmax", float_winner, repr(tok.decode([float_winner])))

HS, WS = 2 ** 9, 2 ** 11
hq = np.rint(hidden * HS).astype(np.int64)
W = model.lm_head.weight.detach().float().numpy()
b = model.lm_head.bias.detach().float().numpy() if model.lm_head.bias is not None else np.zeros(V)
wq = np.rint(W * WS).astype(np.int64)
bq = np.rint(b * WS).astype(np.int64)
int_winner = int(np.argmax(bq + wq @ hq))
print("integer argmax", int_winner, "| equals float argmax:", int_winner == float_winner,
      "| max |z|", int(np.abs(bq + wq @ hq).max()), "clip 4S", 4 * 16777216)

# true bounds: hidden is only known to +/-1 integer step
D = 1
hlo, hhi = hq - D, hq + D

# the head as an ensemble of K experts over hidden-dimension shards, so the
# bounded skip has something to work on (this is the ensemble structure it targets)
K = 8
Hs = H // K
assert Hs * K == H
lo = np.zeros((K, V), np.int64)
hi = np.zeros((K, V), np.int64)
for k in range(K):
    sl = slice(k * Hs, (k + 1) * Hs)
    wk = wq[:, sl]
    lo[k] = np.minimum(wk * hlo[sl], wk * hhi[sl]).sum(axis=1)
    hi[k] = np.maximum(wk * hlo[sl], wk * hhi[sl]).sum(axis=1)
lo[0] += bq
hi[0] += bq
z_exact = bq + wq @ hq
assert (lo.sum(axis=0) <= z_exact).all() and (z_exact <= hi.sum(axis=0)).all()
ctr = (lo + hi) // 2
rad = np.array([int(np.ceil(np.sqrt(((hi[k] - lo[k]).astype(np.float64) ** 2).sum()))) for k in range(K)], np.int64)
rad = np.ascontiguousarray(rad)

subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", f"-DK={K}", f"-DH={Hs}", f"-DV={V}",
                str(P / "lazy_head.c"), "-o", str(BUILD / "lazy_real.dll")], check=True)
lib = ct.CDLL(str(BUILD / "lazy_real.dll"))
ptr = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
lib.lazy_argmax.argtypes = [ptr] * 8 + [ct.POINTER(ct.c_int64)]
lib.lazy_argmax.restype = ct.c_int64
lib.dense_argmax.argtypes = [ptr] * 4 + [ct.POINTER(ct.c_int64)]
lib.dense_argmax.restype = ct.c_int64

h1 = np.ascontiguousarray(hq.reshape(1, K * Hs))
g1 = np.ascontiguousarray(np.ones(K, np.int64))
w1 = np.ascontiguousarray(np.concatenate([wq[:, k * Hs:(k + 1) * Hs] for k in range(K)], axis=0).reshape(1, K * V * Hs))
b1 = np.ascontiguousarray(np.concatenate([bq if k == 0 else np.zeros(V, np.int64) for k in range(K)]).reshape(1, K * V))
lo1 = np.ascontiguousarray(lo.reshape(1, K * V))
hi1 = np.ascontiguousarray(hi.reshape(1, K * V))
c1 = np.ascontiguousarray(ctr.reshape(1, K * V))
r1 = np.ascontiguousarray(rad)

r = ct.c_int64(0)
lazy_winner = lib.lazy_argmax(h1, g1, w1, b1, lo1, hi1, c1, r1, ct.byref(r))
r2 = ct.c_int64(0)
dense_k = lib.dense_argmax(h1, g1, w1, b1, ct.byref(r2))
print("kernel dense", dense_k, "| kernel lazy", lazy_winner, "| evals lazy", r.value, "of", r2.value)
print("dense kernel matches integer argmax:", dense_k == int_winner)
print("lazy kernel matches integer argmax:", lazy_winner == int_winner)
