"""Batched exact kernel vs dense on the real trained heads.

Both kernels return the exact argmax of the integer score; the lazy one skips
experts using sound bounds and is checked row by row against the dense one.
Bounds are true per (expert, token) ranges over the whole model, plus the
L1-ball radius of each expert's range (computed in float64 to avoid int64
overflow, rounded up so the ball is never too small).
Usage: python benchmarks/lazy_head_batch_bench.py [data_dir]
"""
import ctypes as ct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parent
D = Path(sys.argv[1]) if len(sys.argv) > 1 else P / "data"
ROWS = int(sys.argv[2]) if len(sys.argv) > 2 else None
BUILD = P / "_lazy_build"
BUILD.mkdir(exist_ok=True)
subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(P / "lazy_head_batch.c"), "-o", str(BUILD / "lazy_head_batch.dll")], check=True)
lib = ct.CDLL(str(BUILD / "lazy_head_batch.dll"))
ptr = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
i32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
for fn in ("lazy_argmax_batch", "dense_argmax_batch"):
    f = getattr(lib, fn)
    f.argtypes = ([ct.c_int] + [ptr] * (8 if fn.startswith("lazy") else 4) + [i32, i32])
    f.restype = None

S = 256 ** 3
rows = []
for f in sorted(D.glob("char*.npz")):
    a = np.load(f)
    x, g, w1, b1, w, b = [np.ascontiguousarray(a[k], dtype=np.int64) for k in ("x", "g", "w1", "b1", "w2", "b2")]
    h = np.ascontiguousarray(np.clip(np.einsum("nd,khd->nkh", x, w1) + b1, 0, 2 * 256 ** 2))
    g = np.ascontiguousarray(g)
    n = len(x)
    if ROWS:
        h, g, n = h[:ROWS], g[:ROWS], min(n, ROWS)
    raw = np.clip(np.einsum("nkh,kch->nkc", h, w) + b[None], -4 * S, 4 * S) * g[:, :, None]
    truth = raw.sum(axis=1).argmax(axis=1)
    lo = np.ascontiguousarray(raw.min(axis=0))
    hi = np.ascontiguousarray(raw.max(axis=0))
    ctr = np.ascontiguousarray((lo + hi) // 2)
    rad = np.ascontiguousarray(np.array([np.ceil(np.sqrt(((hi[k] - lo[k]).astype(np.float64) ** 2).sum())) for k in range(8)]).astype(np.int64))

    out_l = np.zeros(n, np.int32)
    ev_l = np.zeros(n, np.int32)
    out_d = np.zeros(n, np.int32)
    ev_d = np.zeros(n, np.int32)

    def run_lazy():
        lib.lazy_argmax_batch(n, h, g, w, b, lo, hi, ctr, rad, out_l, ev_l)

    def run_dense():
        lib.dense_argmax_batch(n, h, g, w, b, out_d, ev_d)

    for fn in (run_lazy, run_dense):
        fn()
        assert np.array_equal(out_l if fn is run_lazy else out_d, truth)

    def bench(fn, reps=30):
        fn()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        return round(1000 * (time.perf_counter() - t0) / reps, 2)

    tl, td = bench(run_lazy), bench(run_dense)
    row = dict(model=f.stem, rows=n, mismatches=int((out_l != truth).sum()),
               evals=dict(lazy=int(ev_l.sum()), dense=int(ev_d.sum())),
               ms=dict(lazy=tl, dense=td), speedup=round(td / tl, 3))
    rows.append(row)
    print(row, flush=True)
