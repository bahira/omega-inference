#!/usr/bin/env python3
"""Cross-synergy CI benchmark for omega-inference (S3 SuperPage + certify + envelope_sample)."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from omega_inference import AffineModel, envelope_sample  # noqa: E402
from omega_inference.superpage import build_superpages, certified_superpage_topk  # noqa: E402


def _make_clustered_bounds(rng: random.Random, n: int, spread: float = 0.05) -> tuple[list[float], list[float], list[float]]:
    exact = []
    lo = []
    hi = []
    peak_page = rng.randrange(max(1, n // 32))
    for i in range(n):
        page = i // 32
        base = 10.0 if page == peak_page else -2.0 + 0.001 * (page % 17)
        s = base + rng.uniform(-spread, spread)
        slack = rng.uniform(0.01, 0.25)
        exact.append(s)
        lo.append(s - slack)
        hi.append(s + slack)
    return exact, lo, hi


def _make_uniform_bounds(rng: random.Random, n: int) -> tuple[list[float], list[float], list[float]]:
    exact = [rng.uniform(-1.0, 1.0) for _ in range(n)]
    lo = [s - 0.5 for s in exact]
    hi = [s + 0.5 for s in exact]
    return exact, lo, hi


def bench_superpage(n_items: int = 1024, page_size: int = 32, k: int = 8) -> dict:
    results = {}
    for dist_name, builder in (("clustered", _make_clustered_bounds), ("uniform", _make_uniform_bounds)):
        rng = random.Random(20261225 + n_items)
        exact, lo, hi = builder(rng, n_items)
        oracle_topk = tuple(sorted(range(n_items), key=lambda i: (-exact[i], i))[:k])
        pages = build_superpages(lo, hi, page_size=page_size)
        t0 = time.perf_counter()
        got, evals_used, pages_pruned = certified_superpage_topk(pages, lambda idx: exact[idx], k=k)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert got == oracle_topk, f"Mismatch on {dist_name}: {got} != {oracle_topk}"
        results[dist_name] = {
            "n": n_items,
            "page_size": page_size,
            "k": k,
            "pages_total": len(pages),
            "pages_pruned": pages_pruned,
            "prune_pct": round(100.0 * pages_pruned / len(pages), 2),
            "evals_used": evals_used,
            "exact_match": True,
            "ms": round(dt_ms, 3),
        }
    return results


def bench_certify_and_sample() -> dict:
    rng = random.Random(42)
    rows = {}
    for d, c in ((64, 32), (128, 64)):
        W = [[rng.randint(-5, 5) for _ in range(d)] for _ in range(c)]
        b = [rng.randrange(-3, 4) for _ in range(c)]
        m = AffineModel(W, b, [0] * d, [2] * d)
        x = [rng.randrange(3) for _ in range(d)]
        from omega_inference import acquire
        t0 = time.perf_counter()
        cert, reads = acquire(m, x.__getitem__, strategy="greedy")
        ms = (time.perf_counter() - t0) * 1000.0
        rows[f"d{d}_C{c}"] = {"ms": round(ms, 3), "reads": reads, "verified": bool(cert is not None and m.verify(cert))}

    rng2 = random.Random(7)
    lo = [rng2.randint(1, 5) for _ in range(64)]
    hi = [v + rng2.randint(1, 4) for v in lo]
    weights = [rng2.randint(a, b) for a, b in zip(lo, hi)]
    t0 = time.perf_counter()
    draws = 64
    for _ in range(draws):
        envelope_sample(lo, hi, weights.__getitem__, rng=rng2.randrange)
    dt = max(time.perf_counter() - t0, 1e-9)
    rows["envelope_sample"] = {"draws": draws, "draws_per_s": round(draws / dt, 1)}
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="Write JSON report")
    ap.add_argument("--markdown", help="Write Markdown summary")
    args = ap.parse_args()

    sp = bench_superpage(1024, 32, 8)
    cs = bench_certify_and_sample()
    report = {"repo": "omega-inference", "superpage_s3": sp, "certify_and_sample": cs}

    md = "\n".join([
        "### `omega-inference` Synergy CI Benchmark (`S3` SuperPage + Exact Cert)",
        "",
        "| Distribution / Check | Pruned / Verified | Evals / Speed |",
        "| :--- | ---: | ---: |",
        f"| S3 clustered (N=1024, K=8) | `{sp['clustered']['prune_pct']}%` (`{sp['clustered']['pages_pruned']}/{sp['clustered']['pages_total']}`) | `{sp['clustered']['evals_used']}` evals, exact=`True` |",
        f"| S3 uniform (N=1024, K=8) | `{sp['uniform']['prune_pct']}%` (`{sp['uniform']['pages_pruned']}/{sp['uniform']['pages_total']}`) | `{sp['uniform']['evals_used']}` evals, exact=`True` |",
        f"| `certify` d64/C32 | verified=`{cs['d64_C32']['verified']}` | `{cs['d64_C32']['ms']:.3f} ms` |",
        f"| `certify` d128/C64 | verified=`{cs['d128_C64']['verified']}` | `{cs['d128_C64']['ms']:.3f} ms` |",
        f"| `envelope_sample` | 64 draws | `{cs['envelope_sample']['draws_per_s']:.1f} draws/s` |",
    ]) + "\n"

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.markdown:
        Path(args.markdown).parent.mkdir(parents=True, exist_ok=True)
        Path(args.markdown).write_text(md, encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
