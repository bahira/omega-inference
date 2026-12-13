"""Compile the XL kernels, run them, and compare them with omega-inference.

Usage:
  python benchmarks/xl/run_xl_bench.py --xeno-lang C:\\path\\to\\xeno-lang [--json out.json]

Requirements: a xeno-lang checkout (for xlc.py and runtime/xl_runtime.h), gcc,
and numpy for the numpy rows (the pure-Python rows always run). The gcc flags
target x86-64 with AVX2, the same flags XL's own benchmark uses.

The XL numbers and the Python numbers are measured in the same session on the
same machine, but they are different languages: read the ratios as an order of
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

from omega_inference import AffineModel, acquire, envelope_sample  # noqa: E402
import omega_inference.core as core  # noqa: E402
from check_against_python import SplitMix64, parse  # noqa: E402

CERTIFY_SHAPES = [(64, 32), (128, 64), (256, 128)]
ACQUIRE_SHAPES = [(64, 32), (128, 64)]
STRATEGIES = ("fixed", "impact", "greedy")


def make_case(d, C, seed):
    r = random.Random(seed)
    W = [[r.randint(-5, 5) for _ in range(d)] for _ in range(C)]
    b = [r.randrange(-3, 4) for _ in range(C)]
    obs = {i: r.randrange(3) for i in range(d) if r.random() < 0.5}
    return AffineModel(W, b, [0] * d, [2] * d), obs


def median_ms(fn, repeat=3):
    t = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        t.append(time.perf_counter() - t0)
    return sorted(t)[len(t) // 2] * 1000


def python_certify_ms(d, C):
    """certify() through the pure and the numpy path, same case for both."""
    model, obs = make_case(d, C, d + C)
    fast = median_ms(lambda: model.certify(obs))
    saved, core._np = core._np, None
    try:
        pure = median_ms(lambda: model.certify(obs))
    finally:
        core._np = saved
    return pure, fast


def python_acquire_ms(model, obs, strategy):
    """acquire() on the exact case the XL driver dumped (same inputs, same reads)."""

    def run():
        cert, reads = acquire(model, obs.__getitem__, strategy=strategy)
        assert model.verify(cert)
        return reads

    reads = run()
    return median_ms(run), reads


def python_sampler_ms(work):
    """Envelope draws per second for the exact same 64 draws as the XL sampler."""
    lines = [ln.split() for ln in (work / "xl_sampler.txt").read_text().splitlines() if ln.strip()]
    head = [ln for ln in lines if ln[0] != "draw"]
    seeds = [int(ln[1]) for ln in lines if ln[0] == "draw"]
    lo = [int(x[0]) for x in head]
    hi = [int(x[1]) for x in head]
    w = [int(x[2]) for x in head]

    def run():
        for seed in seeds:
            envelope_sample(lo, hi, w.__getitem__, rng=SplitMix64(seed), cap=64)

    return median_ms(run) / len(seeds)


def build_and_run(xeno_lang):
    work = Path(tempfile.mkdtemp(prefix="xl_bench_"))
    sources = []
    for name in ("margin_table", "margin_table_i128"):
        subprocess.run(
            [sys.executable, str(xeno_lang / "xlc.py"), str(HERE / f"{name}.xl"),
             "-o", str(work / f"{name}.c"), "--manifest", str(work / f"{name}.json")],
            check=True, cwd=work,
        )
        sources.append(str(work / f"{name}.c"))
    exe = work / ("xl_bench.exe" if sys.platform == "win32" else "xl_bench")
    subprocess.run(
        ["gcc", "-std=c11", "-O3", "-mavx2", "-mfma", "-ffast-math", "-fopenmp-simd",
         "-I", str(xeno_lang / "runtime"), *sources,
         str(HERE / "driver.c"), "-lm", "-o", str(exe)],
        check=True, cwd=work,
    )
    out = subprocess.run([str(exe)], check=True, cwd=work, capture_output=True, text=True).stdout
    xl = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
    check = subprocess.run([sys.executable, str(HERE / "check_against_python.py")],
                           cwd=work, capture_output=True, text=True)
    if check.returncode != 0:
        sys.stderr.write(check.stdout + check.stderr)
        raise SystemExit("XL kernels differ from omega-inference")
    print(check.stdout.strip())
    return xl, work


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xeno-lang", required=True, help="path to a xeno-lang checkout")
    ap.add_argument("--json", help="write the raw results here")
    a = ap.parse_args()

    xl, work = build_and_run(Path(a.xeno_lang))
    certify = {(r["d"], r["C"]): r["median_ms"] for r in xl if r["kind"] == "certify"}
    acq = {(r["d"], r["C"], r["strategy"]): r for r in xl if r["kind"] == "acquire"}
    results = {"xl": xl, "python": {"certify": {}, "acquire": {}}}
    for d, C in CERTIFY_SHAPES:
        pure, fast = python_certify_ms(d, C)
        results["python"]["certify"][f"{d}x{C}"] = {"pure_ms": round(pure, 4), "numpy_ms": round(fast, 4)}
    for d, C in ACQUIRE_SHAPES:
        _, _, W, b, values, _ = parse(work / f"xl_acquire_{d}_{C}.txt")
        model = AffineModel(W, b, values["lo"], values["hi"])
        for s, strategy in enumerate(STRATEGIES):
            ms, reads = python_acquire_ms(model, values["obs"], strategy)
            results["python"]["acquire"][f"{d}x{C}:{strategy}"] = {"ms": round(ms, 4), "reads": reads}

    print(f"\nXL build in {work}")
    print("certify (full margin table + winner)")
    print("| d | C | pure Python | numpy | XL kernel | XL vs pure | XL vs numpy |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for d, C in CERTIFY_SHAPES:
        py = results["python"]["certify"][f"{d}x{C}"]
        x = certify[(d, C)]
        print(f"| {d} | {C} | {py['pure_ms']:.2f} ms | {py['numpy_ms']:.2f} ms | {x:.4f} ms | "
              f"{py['pure_ms'] / x:.1f}x | {py['numpy_ms'] / x:.1f}x |")
    print("\nacquire (adaptive reads until certified)")
    print("| d | C | strategy | Python reads | XL reads | Python | XL | XL vs Python |")
    print("|---|---:|---|---:|---:|---:|---:|---:|")
    for d, C in ACQUIRE_SHAPES:
        for s, strategy in enumerate(STRATEGIES):
            py = results["python"]["acquire"][f"{d}x{C}:{strategy}"]
            x = acq[(d, C, s)]
            assert py["reads"] == x["reads"], (py, x)
            print(f"| {d} | {C} | {strategy} | {py['reads']} | {x['reads']} | {py['ms']:.2f} ms | "
                  f"{x['median_ms']:.4f} ms | {py['ms'] / x['median_ms']:.1f}x |")
    print("\nsampler (exact envelope draws, n=64, cap=64, same 64 draws)")
    print("| n | Python | XL | XL vs Python |")
    print("|---:|---:|---:|---:|")
    py_draw = python_sampler_ms(work)
    xl_draw = next(r["median_ms_per_draw"] for r in xl if r["kind"] == "sampler")
    print(f"| 64 | {1e3 / py_draw:.0f} draws/s | {1e3 / xl_draw:.0f} draws/s | {py_draw / xl_draw:.1f}x |")
    results["python"]["sampler"] = {"draws_per_s": round(1e3 / py_draw)}
    i128 = next(r["median_ms"] for r in xl if r["kind"] == "i128")
    i64 = certify[(64, 32)]
    print("\n128-bit integer table (hand-written I128, weights scaled by 2^59: the i64 table overflows)")
    print(f"| d | C | i64 table | I128 table | cost |")
    print("|---:|---:|---:|---:|---:|")
    print(f"| 64 | 32 | {i64:.4f} ms | {i128:.4f} ms | {i128 / i64:.1f}x slower |")
    results["i128"] = {"d": 64, "C": 32, "xl_i64_ms": round(i64, 4), "xl_i128_ms": round(i128, 4),
                       "cost_vs_i64": round(i128 / i64, 2)}
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=2))
        print(f"\nwrote {a.json}")


if __name__ == "__main__":
    main()
