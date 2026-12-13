"""i64 XL kernels: generate, build, run, compare.

Usage:
  python benchmarks/xl/run_int64_bench.py --xeno-lang C:\\path\\to\\xeno-lang [--json out.json]

What it does, in order:
  1. compiles benchmarks/xl/int64_kernel.xl with xlc.py (manifest included),
  2. reports, per exported kernel, whether the generated C contains an AVX2
     body (`_mm256`) emitted by XL's SIMD pattern matcher,
  3. recompiles the generated C with -fopt-info-vec-optimized/-missed and
     keeps gcc's vectorizer report (does gcc auto-vectorize what XL emitted?),
  4. builds the XL C three ways - `-mavx2 -mfma`, plain (gcc may
     auto-vectorize) and `-fno-tree-vectorize` (truly scalar) - and links each
     with int64_driver.c, which is always compiled without -mavx2 and without
     auto-vectorization so its C reference stays a scalar loop,
  5. runs the three binaries and checks exact parity with the C reference,
  6. times numpy and pure Python on the exact same i64 inputs the driver
     dumped, and prints one table.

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
KERNELS = ["dot", "max", "proj"]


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
    """xlc.py on int64_kernel.xl; returns the generated C source."""
    run([sys.executable, str(xeno_lang / "xlc.py"), str(HERE / "int64_kernel.xl"),
         "-o", str(work / "int64_kernel.c"),
         "--manifest", str(work / "int64_kernel.json")], cwd=work)
    return (work / "int64_kernel.c").read_text()


def avx2_report(csrc):
    """Which exported kernels got an XL-emitted AVX2 body (per-function _mm256)."""
    starts = [(m.group(1), m.start()) for m in
              re.finditer(r"^XL_EXPORT [^\n]*\bxl_(\w+)\([^\n]*\)\s*\{", csrc, re.M)]
    out = {}
    for k, (name, pos) in enumerate(starts):
        end = starts[k + 1][1] if k + 1 < len(starts) else len(csrc)
        out[name] = "_mm256" in csrc[pos:end]
    return out


def vec_report(work, xeno_lang, name, flags):
    """gcc's -fopt-info-vec report for one build; returns the stderr lines."""
    p = subprocess.run(
        ["gcc", *flags, "-fopt-info-vec-optimized", "-fopt-info-vec-missed",
         "-I", str(xeno_lang / "runtime"), "-c", str(work / "int64_kernel.c"),
         "-o", str(work / f"vec_{name}.o")],
        cwd=work, capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(p.stderr)
    lines = [ln for ln in p.stderr.splitlines() if ln.strip()]
    (work / f"vec_{name}.txt").write_text("\n".join(lines) + "\n")
    return lines


def summarize_vec(lines):
    """Counts plus the 'optimized' lines, for the table and the doc."""
    opt = [ln for ln in lines if ": optimized:" in ln]
    missed = [ln for ln in lines if ": missed:" in ln]
    loops_opt = [ln for ln in opt if "loop vectorized" in ln]
    loops_missed = [ln for ln in missed if "couldn't vectorize loop" in ln
                    or "not vectorized" in ln]
    return {"optimized_lines": opt, "vectorized_loops": len(loops_opt),
            "missed_loops": len(loops_missed), "missed_lines": loops_missed}


def build(work, xeno_lang):
    """driver + three XL kernel objects; returns {build name: exe path}."""
    inc = ["-I", str(xeno_lang / "runtime")]
    run(["gcc", "-O2", "-fno-tree-vectorize", "-c", str(HERE / "int64_driver.c"),
         "-o", str(work / "int64_driver.o")], cwd=work)
    variants = {
        "avx2": ["-O3", "-mavx2", "-mfma"],
        "scalar": ["-O3"],
        "novec": ["-O3", "-fno-tree-vectorize"],
    }
    exes = {}
    for name, flags in variants.items():
        obj = work / f"k_{name}.o"
        run(["gcc", *flags, *inc, "-c", str(work / "int64_kernel.c"), "-o", str(obj)], cwd=work)
        exe = work / f"bench_{name}.exe"
        run(["gcc", str(work / "int64_driver.o"), str(obj), "-o", str(exe)], cwd=work)
        exes[name] = exe
    return exes


def run_driver(name, exe, work):
    p = run([str(exe)], cwd=work)
    rows = [json.loads(ln) for ln in p.stdout.splitlines() if ln.startswith("{")]
    for r in rows:
        if r["mismatch"]:
            raise SystemExit(f"{name}: {r['name']} differs from the C reference")
    xl = {r["name"]: r["median_ms"] for r in rows if r["kind"] == "xl"}
    ref = {r["name"]: r["median_ms"] for r in rows if r["kind"] == "ref"}
    return xl, ref


def python_rows(w, x, T, r):
    """numpy and pure-Python timings on the same inputs."""
    npr = {
        "dot": best_ms(lambda: np.dot(w, x)),
        "max": best_ms(lambda: x.max()),
        "proj": best_ms(lambda: T @ r),
    }
    wl, xl, Tl, rl = w.tolist(), x.tolist(), T.tolist(), r.tolist()
    pyr = {
        "dot": best_ms(lambda: sum(a * b for a, b in zip(wl, xl)), 3),
        "max": best_ms(lambda: max(xl), 3),
        "proj": best_ms(lambda: [sum(a * b for a, b in zip(row, rl)) for row in Tl], 3),
    }
    return npr, pyr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xeno-lang", required=True, help="path to a xeno-lang checkout")
    ap.add_argument("--json", help="write the raw results here")
    a = ap.parse_args()
    xeno_lang = Path(a.xeno_lang)
    work = Path(tempfile.mkdtemp(prefix="xl_int64_"))

    csrc = compile_xl(xeno_lang, work)
    simd = avx2_report(csrc)
    vec = {name: summarize_vec(vec_report(work, xeno_lang, name, flags))
           for name, flags in {"avx2": ["-O3", "-mavx2", "-mfma"],
                               "scalar": ["-O3"]}.items()}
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

    raw = np.fromfile(work / "xl_int64_inputs.bin", dtype=np.int64)
    n = int(re.search(r"const N: usize = (\d+)", (HERE / "int64_kernel.xl").read_text()).group(1))
    c = int(re.search(r"const C: usize = (\d+)", (HERE / "int64_kernel.xl").read_text()).group(1))
    if raw.size != 2 * n + c * c + c:
        raise SystemExit(f"driver dumped {raw.size} i64 values, kernel declares N={n}, C={c}")
    w, x = raw[:n], raw[n:2 * n]
    T = raw[2 * n:2 * n + c * c].reshape(c, c)
    r = raw[2 * n + c * c:]
    npr, pyr = python_rows(w, x, T, r)

    print(f"\nXL build in {work}")
    print(f"n = 2^18 = {n} i64 elements; projection C = {c}; machine is shared, "
          f"treat ratios as orders of magnitude\n")
    print("AVX2 body emitted by XL's matcher (per kernel):")
    print("| kernel | XL `_mm256` |")
    print("|---|---|")
    for k in KERNELS:
        print(f"| {k} | {'yes' if simd.get(f'i64_{k}') else 'no'} |")

    for name, s in vec.items():
        print(f"\ngcc -fopt-info-vec ({name} build): {s['vectorized_loops']} loop(s) "
              f"vectorized, {s['missed_loops']} loop(s) missed")
        for ln in s["optimized_lines"]:
            print(f"  {ln}")

    print("\nbest-of-3 process runs, each the median of 5 batches (min ms):")
    print("the max of the 3 runs is in the JSON; the machine is shared, so the")
    print("spread between runs is large\n")
    print("| kernel | XL -mavx2 | XL scalar (gcc autovec) | XL scalar (-fno-tree-vectorize) "
          "| C ref (no AVX2) | numpy | pure Python |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for k in KERNELS:
        print(f"| {k} | {xl['avx2'][k]:.4f} | {xl['scalar'][k]:.4f} | {xl['novec'][k]:.4f} "
              f"| {ref[k]:.4f} | {npr[k]:.4f} | {pyr[k]:.1f} |")

    print("\nspeedup of the best XL build")
    print("| kernel | vs XL scalar | vs XL novec | vs C ref | vs numpy | vs pure Python |")
    print("|---|---:|---:|---:|---:|---:|")
    for k in KERNELS:
        best = min(xl[b][k] for b in xl)
        print(f"| {k} | {xl['scalar'][k] / best:.2f}x | {xl['novec'][k] / best:.2f}x | "
              f"{ref[k] / best:.2f}x | {npr[k] / best:.2f}x | {pyr[k] / best:.1f}x |")

    if a.json:
        Path(a.json).write_text(json.dumps(
            {"n": n, "c": c, "simd": simd,
             "gcc_vec": {k: {"vectorized_loops": v["vectorized_loops"],
                             "missed_loops": v["missed_loops"],
                             "optimized_lines": v["optimized_lines"]}
                         for k, v in vec.items()},
             "xl": xl, "xl_max_of_3": spread, "ref": ref,
             "numpy": npr, "python": pyr}, indent=2))
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
