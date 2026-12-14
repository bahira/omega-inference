"""ctypes binding for the XL top-k kernels (benchmarks/xl/topk_pass.xl).

Builds the XL kernel into a shared library with a xeno-lang checkout and gcc,
then exposes the certified_topk loop to Python with numpy arrays. Every array
must be C-contiguous: int64 for the data, uint8 for the masks.

Usage from another benchmark:
  kernels = TopkKernels(build(xeno_lang, work))
  res = kernels.run_loop(lo, hi, zz, bq, g, p, low, up, out, k)
  # res = [expert evaluations, status, alive count], out = support mask
"""
import ctypes
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def build(xeno_lang, work):
    """Compile topk_pass.xl into a shared library; returns its path."""
    work = Path(work)
    subprocess.run([sys.executable, str(Path(xeno_lang) / "xlc.py"), str(HERE / "topk_pass.xl"),
                    "-o", str(work / "topk_pass.c"), "--manifest", str(work / "topk_pass.json")],
                   check=True, cwd=work)
    dll = work / ("topk_pass.dll" if sys.platform == "win32" else "topk_pass.so")
    subprocess.run(["gcc", "-std=c11", "-O3", "-mavx2", "-mfma", "-ffast-math", "-fopenmp-simd",
                    "-shared", "-I", str(Path(xeno_lang) / "runtime"),
                    str(work / "topk_pass.c"), "-lm", "-o", str(dll)],
                   check=True, cwd=work)
    return dll


class TopkKernels:
    def __init__(self, dll):
        self.lib = ctypes.CDLL(str(dll))
        self.loop = self.lib.xl_topk_loop_8_151936
        self.loop.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_size_t, ctypes.c_void_p]
        self.loop.restype = None
        self.head = self.lib.xl_head_topk_8_151936
        self.head.argtypes = ([ctypes.c_void_p] * 5 + [ctypes.c_int64] + [ctypes.c_void_p] * 7
                              + [ctypes.c_size_t, ctypes.c_void_p])
        self.head.restype = None

    def run_loop(self, lo, hi, zz, bq, g, p, low, up, out, k):
        res = np.zeros(3, np.int64)
        self.loop(lo.ctypes.data, hi.ctypes.data, zz.ctypes.data, bq.ctypes.data, g.ctypes.data,
                  p.ctypes.data, low.ctypes.data, up.ctypes.data, out.ctypes.data,
                  ctypes.c_size_t(k), res.ctypes.data)
        return res

    def run_head(self, w, hq, bq, g, ra, radius, p, low, up, lo, hi, zz, out, k):
        res = np.zeros(3, np.int64)
        self.head(w.ctypes.data, hq.ctypes.data, bq.ctypes.data, g.ctypes.data, ra.ctypes.data,
                  ctypes.c_int64(radius), p.ctypes.data, low.ctypes.data, up.ctypes.data,
                  lo.ctypes.data, hi.ctypes.data, zz.ctypes.data, out.ctypes.data,
                  ctypes.c_size_t(k), res.ctypes.data)
        return res
