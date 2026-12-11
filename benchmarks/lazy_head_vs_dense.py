"""Kernel C exact du skip borné, validé contre le C dense existant, sur les vrais heads.

Deux choix de bornes, tous les deux sûrs par construction:
- global: lo/hi par (expert, token) = vraie enveloppe sur toutes les lignes.
- per-row: le vecteur d'entrée h est dans [0, 2*256^2] par construction (ReLU
  borné), donc s[k][j] = clip(b + <h, w>, -4S, 4S)*g est dans
  [clip(b + gs, ...), clip(b + gs, ...)] avec gs = sum_d min/max(h_d*w_d, 0)
  pour h_d in [0, HMAX]. Ces bornes dépendent de la ligne et restent exactes.

Le gagnant du kernel lazy borné est comparé au gagnant exact argmax z (z = somme
des scores par expert), et on reporte les évaluations d'experts économisées.
Usage: python benchmarks/lazy_head_vs_dense.py [data_dir]
"""
import ctypes as ct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parent
D = Path(sys.argv[1]) if len(sys.argv) > 1 else P / "data"
BUILD = P / "_lazy_build"
BUILD.mkdir(exist_ok=True)

subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(P / "lazy_head.c"), "-o", str(BUILD / "lazy_head.dll")], check=True)
lazy_lib = ct.CDLL(str(BUILD / "lazy_head.dll"))
ptr = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
lazy_lib.lazy_argmax.argtypes = [ptr] * 8 + [ct.POINTER(ct.c_int64)]
lazy_lib.lazy_argmax.restype = ct.c_int64
lazy_lib.dense_argmax.argtypes = [ptr] * 4 + [ct.POINTER(ct.c_int64)]
lazy_lib.dense_argmax.restype = ct.c_int64

S = 256 ** 3
HMAX = 2 * 256 ** 2
rows = []
for f in sorted(D.glob("char*.npz")):
    a = np.load(f)
    x, g, w1, b1, w, b = [np.ascontiguousarray(a[k], dtype=np.int64) for k in ("x", "g", "w1", "b1", "w2", "b2")]
    h = np.ascontiguousarray(np.clip(np.einsum("nd,khd->nkh", x, w1) + b1, 0, HMAX))
    n = len(x)
    assert h.shape == (n, 8, 32) and w.shape == (8, 96, 32) and np.all(g >= 0)

    raw = np.clip(np.einsum("nkh,kch->nkc", h, w) + b[None], -4 * S, 4 * S) * g[:, :, None]
    z = raw.sum(axis=1)
    winners = z.argmax(axis=1)

    lo_g = np.ascontiguousarray(raw.min(axis=0))
    hi_g = np.ascontiguousarray(raw.max(axis=0))
    ctr_g = np.ascontiguousarray((lo_g + hi_g) // 2)
    rad_g = np.ascontiguousarray(np.array([np.ceil(np.sqrt((((hi_g - lo_g)[k]).astype(np.float64) ** 2).sum())) for k in range(8)]).astype(np.int64))

    res = {}
    for name, (lo, hi, ctr, rad) in {
            "global": (lo_g, hi_g, ctr_g, rad_g),
            "per-row": (None, None, None, None)}.items():
        mism = 0
        lazy_reads = 0
        t0 = time.perf_counter()
        for i in range(n):
            if name == "per-row":
                # h_d in [0, HMAX], so min_d h_d*w_d is w_d<0 ? HMAX*w_d : 0, max is w_d>0 ? HMAX*w_d : 0
                mn = np.where(w < 0, HMAX * w, 0).sum(-1)
                mx = np.where(w > 0, HMAX * w, 0).sum(-1)
                lo_r = np.clip(b[None] + mn, -4 * S, 4 * S) * g[i][:, None]
                hi_r = np.clip(b[None] + mx, -4 * S, 4 * S) * g[i][:, None]
                lo = np.ascontiguousarray(lo_r[0])
                hi = np.ascontiguousarray(hi_r[0])
                ctr = np.ascontiguousarray((lo + hi) // 2)
                rad = np.ascontiguousarray(np.array([np.ceil(np.sqrt((((hi - lo)[k]).astype(np.float64) ** 2).sum())) for k in range(8)]).astype(np.int64))
            r = ct.c_int64(0)
            a1 = lazy_lib.lazy_argmax(np.ascontiguousarray(h[i]), np.ascontiguousarray(g[i]), w, b, lo, hi, ctr, rad, ct.byref(r))
            lazy_reads += r.value
            mism += a1 != winners[i]
        res[name] = dict(mismatches=int(mism), evals=int(lazy_reads), ms=round(1000 * (time.perf_counter() - t0), 2))

    t0 = time.perf_counter()
    dense_reads = 0
    for i in range(n):
        r = ct.c_int64(0)
        lazy_lib.dense_argmax(np.ascontiguousarray(h[i]), np.ascontiguousarray(g[i]), w, b, ct.byref(r))
        dense_reads += r.value
    dense_ms = round(1000 * (time.perf_counter() - t0), 2)

    row = dict(model=f.stem, rows=n, dense=dict(evals=int(dense_reads), ms=dense_ms), **res)
    rows.append(row)
    print(row, flush=True)
