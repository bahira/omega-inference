"""Float-domain XL kernels: generate, build, run, compare.

Usage:
  python benchmarks/xl/run_float_bench.py --xeno-lang C:\\path\\to\\xeno-lang [--json out.json]

What it does, in order:
  1. compiles benchmarks/xl/float_kernel.xl with xlc.py (manifest included),
  2. reports, per exported kernel, whether the generated C contains an
     AVX2 body (`_mm256`) emitted by XL's SIMD pattern matcher,
  3. builds the XL C three ways - `-mavx2`, plain (gcc may auto-vectorize the
     scalar fallback) and `-fno-tree-vectorize` (truly scalar) - and links each
     with float_driver.c, which is always compiled without -mavx2 and without
     auto-vectorization so its C reference stays a scalar loop,
  4. runs the three binaries and compares the XL kernels with the C reference
     (the run fails on any mismatch),
  5. times numpy and a pure-Python loop on the exact same f32 inputs the
     driver dumped, and prints one table.

Requirements: a xeno-lang checkout, gcc, numpy (the pure-Python rows always run).
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KERNELS = ["vmax", "vsum", "vdot", "vscale", "vaxpy", "vexp"]


def best_ms(fn, repeat=5):
    """Fastest of `repeat` runs: on a loaded machine the min is the least
    interfered estimate of the kernel's own cost."""
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return min(ts) * 1e3


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def compile_xl(xeno_lang, work):
    """xlc.py on float_kernel.xl; returns the generated C source."""
    run([sys.executable, str(xeno_lang / "xlc.py"), str(HERE / "float_kernel.xl"),
         "-o", str(work / "float_kernel.c"),
         "--manifest", str(work / "float_kernel.json")], cwd=work)
    return (work / "float_kernel.c").read_text()


def avx2_report(csrc):
    """Which exported kernels got an XL-emitted AVX2 body (per-function _mm256)."""
    starts = [(m.group(1), m.start()) for m in
              re.finditer(r"^XL_EXPORT [^\n]*\bxl_(\w+)\([^\n]*\)\s*\{", csrc, re.M)]
    out = {}
    for k, (name, pos) in enumerate(starts):
        end = starts[k + 1][1] if k + 1 < len(starts) else len(csrc)
        out[name] = "_mm256" in csrc[pos:end]
    return out


def build(work, xeno_lang):
    """driver + three XL kernel objects; returns {build name: exe path}."""
    inc = ["-I", str(xeno_lang / "runtime")]
    run(["gcc", "-O2", "-fno-tree-vectorize", "-c", str(HERE / "float_driver.c"),
         "-o", str(work / "float_driver.o")], cwd=work)
    variants = {
        "avx2": ["-O3", "-ffast-math", "-mavx2", "-mfma"],
        "scalar": ["-O3", "-ffast-math"],
        "novec": ["-O3", "-ffast-math", "-fno-tree-vectorize"],
    }
    exes = {}
    for name, flags in variants.items():
        obj = work / f"k_{name}.o"
        run(["gcc", *flags, *inc, "-c", str(work / "float_kernel.c"), "-o", str(obj)], cwd=work)
        exe = work / f"bench_{name}.exe"
        run(["gcc", str(work / "float_driver.o"), str(obj), "-lm", "-o", str(exe)], cwd=work)
        exes[name] = exe
    return exes


def run_driver(name, exe, work):
    p = run([str(exe)], cwd=work)
    rows = [json.loads(ln) for ln in p.stdout.splitlines() if ln.startswith("{")]
    for r in rows:
        if r["mismatch"]:
            raise SystemExit(f"{name}: {r['name']} differs from the C reference")
    xl = {r["name"]: r["median_ms"] for r in rows if r["kind"] == "xl"}
    ref = {f"v{r['name']}": r["median_ms"] for r in rows if r["kind"] == "ref"}
    return xl, ref


def python_rows(w, x, s, m):
    """numpy and pure-Python timings on the same inputs (f64 in pure Python)."""
    def np_axpy():
        o = np.empty_like(x)
        np.add(o, w * x, out=o)

    def py_axpy():
        return [a + b * c for a, b, c in zip(xl, wl, xl)]

    npr = {
        "vmax": best_ms(lambda: x.max()),
        "vsum": best_ms(lambda: x.sum(dtype=np.float32)),
        "vdot": best_ms(lambda: np.dot(w, x)),
        "vscale": best_ms(lambda: np.multiply(x, s, out=np.empty_like(x))),
        "vaxpy": best_ms(np_axpy),
        "vexp": best_ms(lambda: np.exp(x - m).sum()),
    }
    wl, xl = w.tolist(), x.tolist()
    from math import exp
    pyr = {
        "vmax": best_ms(lambda: max(xl), 3),
        "vsum": best_ms(lambda: sum(xl), 3),
        "vdot": best_ms(lambda: sum(a * b for a, b in zip(wl, xl)), 3),
        "vscale": best_ms(lambda: [v * s for v in xl], 3),
        "vaxpy": best_ms(py_axpy, 3),
        "vexp": best_ms(lambda: sum(exp(v - m) for v in xl), 3),
    }
    return npr, pyr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xeno-lang", required=True, help="path to a xeno-lang checkout")
    ap.add_argument("--json", help="write the raw results here")
    a = ap.parse_args()
    xeno_lang = Path(a.xeno_lang)
    work = Path(tempfile.mkdtemp(prefix="xl_float_"))

    csrc = compile_xl(xeno_lang, work)
    simd = avx2_report(csrc)
    exes = build(work, xeno_lang)

    xl, spread, refs = {}, {}, []
    for name, exe in exes.items():
        runs = []
        for _ in range(3):
            x, r = run_driver(name, exe, work)
            runs.append(x)
            refs.append(r)
        xl[name] = {k: min(r[k] for r in runs) for k in runs[0]}
        spread[name] = {k: max(r[k] for r in runs) for k in runs[0]}
    # the C reference is the same code in every binary: best of all its runs
    ref = {k: min(r[k] for r in refs) for k in refs[0]}

    raw = np.fromfile(work / "xl_float_inputs.bin", dtype=np.float32)
    w, x = raw[: raw.size // 2], raw[raw.size // 2:]
    n = w.size
    declared = int(re.search(r"const N: usize = (\d+)", (HERE / "float_kernel.xl").read_text()).group(1))
    if n != declared:
        raise SystemExit(f"driver dumped {n} elements, float_kernel.xl declares N={declared}")
    s, m = 0.5, float(x.max())
    npr, pyr = python_rows(w, x, s, m)

    print(f"\nXL build in {work}")
    print(f"n = 2^20 = {n} f32 elements; machine is shared, treat ratios as orders of magnitude\n")
    print("AVX2 body emitted by XL's matcher (per kernel):")
    print("| kernel | XL `_mm256` |")
    print("|---|---|")
    for k in KERNELS:
        print(f"| {k} | {'yes' if simd.get(k) else 'no'} |")

    print("\nbest-of-3 process runs, each the median of 5 batches (min ms):")
    print("the max of the 3 runs is in the JSON; the machine is shared, so the")
    print("spread between runs is large and the ratios are orders of magnitude\n")
    print("| kernel | XL -mavx2 | XL scalar (gcc autovec) | XL scalar (-fno-tree-vectorize) "
          "| C ref (no AVX2) | numpy | pure Python |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for k in KERNELS:
        print(f"| {k} | {xl['avx2'][k]:.4f} | {xl['scalar'][k]:.4f} | {xl['novec'][k]:.4f} "
              f"| {ref[k]:.4f} | {npr[k]:.4f} | {pyr[k]:.1f} |")

    print("\nspeedup of the XL AVX2 build")
    print("| kernel | vs XL scalar | vs XL novec | vs C ref | vs numpy | vs pure Python |")
    print("|---|---:|---:|---:|---:|---:|")
    for k in KERNELS:
        h = xl["avx2"][k]
        print(f"| {k} | {xl['scalar'][k] / h:.2f}x | {xl['novec'][k] / h:.2f}x | "
              f"{ref[k] / h:.2f}x | {npr[k] / h:.2f}x | {pyr[k] / h:.1f}x |")

    if a.json:
        Path(a.json).write_text(json.dumps(
            {"n": n, "simd": simd, "xl": xl, "xl_max_of_3": spread, "ref": ref,
             "numpy": npr, "python": pyr}, indent=2))
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
