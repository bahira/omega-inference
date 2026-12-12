"""Compile the XL margin-table kernel, run it, and compare it with omega-inference.

Usage:
  python benchmarks/xl/run_xl_bench.py --xeno-lang C:\\path\\to\\xeno-lang [--json out.json]

Requirements: a xeno-lang checkout (for xlc.py and runtime/xl_runtime.h), gcc,
and numpy for the numpy row (the pure-Python row always runs). The gcc flags
target x86-64 with AVX2, the same flags XL's own benchmark uses.

The XL numbers and the Python numbers are measured in the same process session on
the same machine, but they are different languages: read the ratios as an order of
magnitude, not as a precise claim.
"""

import argparse
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from omega_inference import AffineModel  # noqa: E402
import omega_inference.core as core  # noqa: E402

SHAPES = [(64, 32), (128, 64), (256, 128)]


def python_certify_ms(d, C, reps=3):
    """Median-ish timing of certify() through the pure and the numpy path."""
    r = random.Random(d + C)
    W = [[r.randint(-5, 5) for _ in range(d)] for _ in range(C)]
    b = [r.randrange(-3, 4) for _ in range(C)]
    model = AffineModel(W, b, [0] * d, [2] * d)
    obs = {i: r.randrange(3) for i in range(d) if r.random() < 0.5}

    def run():
        t0 = time.perf_counter()
        for _ in range(reps):
            model.certify(obs)
        return (time.perf_counter() - t0) / reps * 1000

    fast = run()
    saved, core._np = core._np, None
    try:
        pure = run()
    finally:
        core._np = saved
    return pure, fast


def build_and_run(xeno_lang):
    work = Path(tempfile.mkdtemp(prefix="xl_bench_"))
    subprocess.run(
        [sys.executable, str(xeno_lang / "xlc.py"), str(HERE / "margin_table.xl"),
         "-o", str(work / "margin_table.c"), "--manifest", str(work / "margin_table.json")],
        check=True, cwd=work,
    )
    exe = work / ("xl_bench.exe" if sys.platform == "win32" else "xl_bench")
    subprocess.run(
        ["gcc", "-std=c11", "-O3", "-mavx2", "-mfma", "-ffast-math", "-fopenmp-simd",
         "-I", str(xeno_lang / "runtime"), str(work / "margin_table.c"),
         str(HERE / "driver.c"), "-lm", "-o", str(exe)],
        check=True, cwd=work,
    )
    out = subprocess.run([str(exe)], check=True, cwd=work, capture_output=True, text=True).stdout
    xl = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
    subprocess.run([sys.executable, str(HERE / "check_against_python.py"), "xl_case_d64.txt"],
                   check=True, cwd=work)
    return xl, work


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xeno-lang", required=True, help="path to a xeno-lang checkout")
    ap.add_argument("--json", help="write the raw results here")
    a = ap.parse_args()

    xl, work = build_and_run(Path(a.xeno_lang))
    by_shape = {(r["d"], r["C"]): r for r in xl if not r["dominant"]}
    results = {"xl": xl, "python": {}}
    for d, C in SHAPES:
        pure, fast = python_certify_ms(d, C)
        results["python"][f"{d}x{C}"] = {"pure_ms": round(pure, 4), "numpy_ms": round(fast, 4)}

    print(f"\nXL build in {work}")
    print("| d | C | pure Python certify | numpy certify | XL kernel | XL vs pure | XL vs numpy |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for d, C in SHAPES:
        py = results["python"][f"{d}x{C}"]
        x = by_shape[(d, C)]["median_ms"]
        print(f"| {d} | {C} | {py['pure_ms']:.2f} ms | {py['numpy_ms']:.2f} ms | {x:.4f} ms | "
              f"{py['pure_ms'] / x:.1f}x | {py['numpy_ms'] / x:.1f}x |")
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=2))
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
