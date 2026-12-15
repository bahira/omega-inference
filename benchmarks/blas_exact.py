"""The exact int64 matmul through float64 BLAS (16-bit limbs).

    w = wh * 2^16 + wl,  h = hh * 2^16 + hl   (all in [-2^15, 2^15))
    w.h = wh.hh * 2^32 + (wh.hl + wl.hh) * 2^16 + wl.hl

Each partial is a float64 GEMM. Exactness: |partial| <= H * 2^30, far below
2^53, so every float64 accumulation is exact; the combine wraps modulo 2^64 but
the exact sum fits int64, so the result is the true integer product. Callers
assert it against the int64 matmul.

numpy's int64 matmul is a naive loop (no BLAS, no blocking): the B rows of a
batch do not share the weight stream. This one does.
"""
import numpy as np


def split16(a):
    hi = (a >> 16).astype(np.float64)
    lo = (a - (hi.astype(np.int64) << 16)).astype(np.float64)
    return hi, lo


def matmul(a, b):
    ah, al = split16(a)
    bh, bl = split16(b)
    hh = ah @ bh
    hl = ah @ bl + al @ bh
    ll = al @ bl
    return (hh.astype(np.int64) << 32) + (hl.astype(np.int64) << 16) + ll.astype(np.int64)
