"""Microbenchmark of the pure-Python core: acquire, table/margins, sampling.

Deterministic inputs (fixed seeds), so read counts are reproducible across runs.
Timings are reported as the median of repeated runs; they vary with machine load.

Usage: python benchmarks/core_microbench.py [--json out.json] [--baseline base.json]
"""
import argparse
import json
import random
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from omega_inference import AffineModel, acquire, envelope_sample  # noqa: E402


def make_model(r, d, C):
    return AffineModel([[r.randint(-5, 5) for _ in range(d)] for _ in range(C)],
                       [r.randrange(-3, 4) for _ in range(C)], [0] * d, [2] * d)


def timeit(fn, repeat=3):
    best = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best.append(time.perf_counter() - t0)
    return statistics.median(best)


def bench_acquire():
    out = {}
    for d, C, n in [(32, 8, 30), (64, 32, 10), (128, 64, 2)]:
        r = random.Random(d * 1000 + C)
        models = [make_model(r, d, C) for _ in range(n)]
        xs = [[r.randrange(3) for _ in range(d)] for _ in range(n)]
        for strategy in ("fixed", "impact", "greedy"):
            def run():
                tot = 0
                for m, x in zip(models, xs):
                    cert, reads = acquire(m, x.__getitem__, strategy=strategy)
                    assert m.verify(cert), "certificate must verify"
                    tot += reads
                return tot
            reads = run()
            ms = timeit(run) * 1000
            out[f"acquire_{strategy}_d{d}_C{C}"] = {"ms": round(ms, 3), "reads": reads}
    return out


def bench_table():
    import omega_inference.core as core
    out = {}
    for d, C in [(64, 32), (128, 64), (256, 128)]:
        r = random.Random(d + C)
        m = make_model(r, d, C)
        obs = {i: r.randrange(3) for i in range(0, d, 2)}
        ms = timeit(lambda: m._table(obs)) * 1000
        out[f"table_d{d}_C{C}"] = {"ms": round(ms, 3)}
        if core._np is not None:
            saved, core._np = core._np, None
            try:
                ms = timeit(lambda: m._table(obs)) * 1000
            finally:
                core._np = saved
            out[f"table_pure_d{d}_C{C}"] = {"ms": round(ms, 3)}
        ms = timeit(lambda: m.certify(obs)) * 1000
        out[f"certify_d{d}_C{C}"] = {"ms": round(ms, 3)}
    return out


def bench_memory():
    out = {}
    for C, d in [(64, 64), (128, 64)]:
        r = random.Random(C)
        m = make_model(r, d, C)
        tracemalloc.start()
        T = m._table({})
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        out[f"table_peak_MB_C{C}_d{d}"] = round(peak / 2**20, 2)
        assert len(T) == C
    return out


def bench_sampler():
    r = random.Random(7)
    n = 4096
    h = [r.randrange(1, 1000) for _ in range(n)]
    l = [max(0, v - 3) for v in h]
    w = [r.randrange(a, b + 1) for a, b in zip(l, h)]
    def run():
        for _ in range(500):
            envelope_sample(l, h, w.__getitem__, rng=r.randrange, cap=8)
    ms = timeit(run, repeat=3) * 1000
    return {"sample_n4096_500draws": {"ms": round(ms, 3)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--baseline")
    ap.add_argument("--check", action="store_true", help="exit 1 if a deterministic read count regressed vs --baseline")
    a = ap.parse_args()
    results = {}
    for part in (bench_acquire, bench_table, bench_memory, bench_sampler):
        results.update(part())
    print(json.dumps(results, indent=2))
    if a.baseline:
        base = json.loads(Path(a.baseline).read_text())
        print("\nvs baseline:")
        regressed = []
        for k, v in results.items():
            if not isinstance(v, dict):
                continue
            if k in base and "ms" in v:
                b = base[k]["ms"]
                print(f"  {k:34s} {b:9.3f} -> {v['ms']:9.3f} ms  ({b / v['ms']:5.2f}x)")
            elif k in base and "reads" in v:
                same = base[k]["reads"] == v["reads"]
                print(f"  {k:34s} reads {base[k]['reads']} -> {v['reads']}{'' if same else '  REGRESSED'}")
                if v["reads"] > base[k]["reads"]:
                    regressed.append(k)
        if a.check and regressed:
            print("\nread-count regression:", ", ".join(regressed))
            raise SystemExit(1)
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=2))
        print("wrote", a.json)


if __name__ == "__main__":
    main()
