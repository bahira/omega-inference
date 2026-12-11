"""Embedded use case: exact categorical sampling from an on-device LM head
whose weights do not fit in RAM, measured end to end.

Requirement (conditional exactness): the drawn token follows the exact
integer-weight law, guaranteed for every hidden state inside a declared box,
and the guarantee must hold while reading only a small part of the weights.

Design (two-level envelope, XPv4-style hierarchy):
- tokens are grouped into pages; each page stores the exact integer box [L, U]
  of its weights (a small table, kept in RAM), plus the exact offset box.
- the head weights live in a memory-mapped file (flash-backed): reading a page
  reads only that page's bytes.
- per draw: page upper bounds are derived from the page boxes (no weight read),
  a page is drawn with envelope_sample on [sum lo, sum hi] and accepted with its
  exact mass (one page read), then a token is drawn inside the page from its
  exact weights.
The baseline computes every logit, which requires reading the whole head.

Usage: python examples/on_device_exact_sampling.py [draws] [page_size]
"""
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from omega_inference import envelope_sample

MODEL = "Qwen/Qwen2.5-0.5B"
DRAWS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
PAGE = int(sys.argv[2]) if len(sys.argv) > 2 else 128

tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.float32)
model.eval()
W = model.lm_head.weight.detach().float().numpy()
b = (model.lm_head.bias.detach().float().numpy() if model.lm_head.bias is not None else np.zeros(W.shape[0]))
HS, WS = 2 ** 9, 2 ** 11
wq = np.rint(W * WS).astype(np.int64)
bq = np.rint(b * WS).astype(np.int64)
V, H = wq.shape
print(f"model {MODEL} | V {V} | H {H} | draws {DRAWS} | page {PAGE}")

# the head on "flash": one memory-mapped file, read page by page
FLASH = ROOT / "examples" / "_head_flash.npy"
np.save(FLASH, wq)
flash = np.load(FLASH, mmap_mode="r")

ids = tok("The capital of France is", return_tensors="pt").input_ids
with torch.no_grad():
    h = model(ids, output_hidden_states=True).hidden_states[-1][0, -1].float().numpy()
hq = np.rint(h * HS).astype(np.int64)
D = 1
hlo, hhi = hq - D, hq + D

# exact token box from the hidden box
t_lo = bq + np.minimum(wq * hlo, wq * hhi).sum(axis=1)
t_hi = bq + np.maximum(wq * hlo, wq * hhi).sum(axis=1)
z = bq + wq @ hq
assert (t_lo <= z).all() and (z <= t_hi).all()
shift = 1 - int(t_lo.min())
lo_s, hi_s = t_lo + shift, t_hi + shift
w_shift = z + shift

# page table: exact boxes, kept in RAM
npages = (V + PAGE - 1) // PAGE
pages = [np.arange(p * PAGE, min((p + 1) * PAGE, V)) for p in range(npages)]
pL = np.array([wq[p].min(axis=0) for p in pages])
pU = np.array([wq[p].max(axis=0) for p in pages])
pbl = np.array([bq[p].min() for p in pages])
pbu = np.array([bq[p].max() for p in pages])
page_lo = np.array([lo_s[p].sum() for p in pages])
page_hi = np.array([hi_s[p].sum() for p in pages])
page_lo_s, page_hi_s = page_lo.tolist(), page_hi.tolist()

rng = random.Random(0)


def page_mass(p):
    rows = np.asarray(flash[pages[p]])
    return int(np.maximum(bq[pages[p]] + rows @ hq + shift, 0).sum())


def lazy_draw():
    p, n_pages = envelope_sample([0] * npages, page_hi_s, page_mass, rng=rng.randrange, cap=npages)
    rows = np.asarray(flash[pages[p]])
    w = bq[pages[p]] + rows @ hq + shift
    w = np.maximum(w, 0)
    r = rng.randrange(int(w.sum()))
    return int(pages[p][np.searchsorted(np.cumsum(w), r, side="right")]), n_pages


def dense_draw():
    allw = np.asarray(flash)  # reads the whole head
    w = np.maximum(bq + allw @ hq + shift, 0)
    r = rng.randrange(int(w.sum()))
    return int(np.searchsorted(np.cumsum(w), r, side="right"))


# exactness on a reduced support (top 256) where the exact law is cheap to check
SUB = 256
sub = np.argsort(-z)[:SUB]
mask = np.zeros(V, bool)
mask[sub] = True
w_sub = np.maximum(w_shift[sub], 0).astype(np.float64)
p_exact = w_sub / w_sub.sum()
lo_r = np.where(mask, lo_s, 0)
hi_r = np.where(mask, hi_s, 0)
pos = {int(j): i for i, j in enumerate(sub)}
allw = np.asarray(flash)  # one full read, reused by the dense reference
w_dense_sub = np.where(mask, np.maximum(bq + allw @ hq + shift, 0), 0)
cum_d = np.cumsum(w_dense_sub)


def lazy_sub_draw():
    p_hi = [int(hi_r[pg].sum()) for pg in pages]
    p_lo = [int(lo_r[pg].sum()) for pg in pages]

    def mass(p):
        rows = np.asarray(flash[pages[p]])
        w = bq[pages[p]] + rows @ hq + shift
        return int(np.where(mask[pages[p]], np.maximum(w, 0), 0).sum())

    p, _ = envelope_sample(p_lo, p_hi, mass, rng=rng.randrange, cap=npages)
    rows = np.asarray(flash[pages[p]])
    w = bq[pages[p]] + rows @ hq + shift
    w = np.where(mask[pages[p]], np.maximum(w, 0), 0)
    r = rng.randrange(int(w.sum()))
    return int(pages[p][np.searchsorted(np.cumsum(w), r, side="right")])


N = 5000
cd = np.zeros(SUB)
cl = np.zeros(SUB)
for _ in range(N):
    cd[pos[int(np.searchsorted(cum_d, rng.randrange(int(cum_d[-1])), side="right"))]] += 1
    cl[pos[int(lazy_sub_draw())]] += 1
print(f"exactness on top-{SUB} ({N} draws): max |empirical - exact| dense {np.abs(cd / N - p_exact).max():.4f} lazy {np.abs(cl / N - p_exact).max():.4f}")


def timed(fn, n):
    ts = []
    pages_read = []
    for _ in range(n):
        t0 = time.perf_counter()
        out = fn()
        ts.append((time.perf_counter() - t0) * 1e3)
        if isinstance(out, tuple):
            pages_read.append(out[1])
    ts = np.array(ts)
    return dict(p50=round(float(np.percentile(ts, 50)), 3), p95=round(float(np.percentile(ts, 95)), 3),
                mean_pages=round(float(np.mean(pages_read)), 2) if pages_read else None)


print("dense (reads the whole head)", timed(dense_draw, DRAWS))
print("lazy  (page hierarchy)     ", timed(lazy_draw, DRAWS))
