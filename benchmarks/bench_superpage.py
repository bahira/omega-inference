"""Benchmark S3 OMEGA-XPV4-ROUTER: clustered needles vs flat uniform bounds."""
import random
import time

from omega_inference import build_superpages, certified_superpage_topk


def run_case(label: str, n: int, page_size: int, k: int, mode: str) -> None:
    rng = random.Random(42)
    scores = [rng.randint(-50, 50) for _ in range(n)]
    lo = [s - 10 for s in scores]
    hi = [s + 10 for s in scores]
    if mode == "needles":
        for idx in (n // 3, n // 3 + 1, n // 3 + 2, n // 3 + 3, n // 3 + 4):
            scores[idx] = 500 + (idx % 5) * 10
            lo[idx] = scores[idx] - 5
            hi[idx] = scores[idx] + 5
    elif mode == "uniform":
        lo = [-60] * n
        hi = [60] * n

    pages = build_superpages(lo, hi, page_size=page_size)
    t0 = time.perf_counter()
    topk, evals, pruned = certified_superpage_topk(pages, scores.__getitem__, k=k)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    ref = tuple(sorted(range(n), key=lambda i: (-scores[i], i))[:k])
    dt_ref = (time.perf_counter() - t1) * 1000.0
    assert topk == ref, f"{label}: mismatch {topk} != {ref}"
    saved = 100.0 * (1.0 - evals / n)
    print(f"{label:20s} n={n} k={k} evals={evals}/{n} ({saved:5.1f}% saved) pages_pruned={pruned}/{len(pages)} {dt_ms:.3f} ms vs {dt_ref:.3f} ms brute")


if __name__ == "__main__":
    run_case("needles-4096", 4096, 32, 5, "needles")
    run_case("needles-16384", 16384, 64, 5, "needles")
    run_case("uniform-4096", 4096, 32, 5, "uniform")
