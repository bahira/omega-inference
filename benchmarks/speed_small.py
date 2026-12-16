"""Where does the certified head's time go? A small synthetic integer head.

Small on purpose: V=16384, H=128, K=8 shards - it runs in seconds, so every push
in CI gives a speed breakdown. It measures the certified numpy path piece by
piece on the same data:

  dense      - wq @ hq + bq, argmax (what it is compared against);
  boxes      - the exact per-shard boxes (one matvec, lo = z - ra, hi = z + ra);
  split      - the first global lower/upper bound inside certified_topk;
  pass       - _topk_pass on those bounds (the k-th best + the excluded set);
  certified  - certified_topk(k) end to end.

The support is asserted to contain the dense top-k, so a "fast" number can never
come from a wrong certificate. Synthetic weights with a real spread (not ones),
fixed seed, min of several reps.

Usage: python benchmarks/speed_small.py [--json out.json]
"""
import argparse
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from omega_inference.core import _topk_pass, certified_topk  # noqa: E402

V, H, K, D = 16384, 128, 8, 1
HS, WS = 2 ** 9, 2 ** 11
REPS = 7


def best(fn):
    fn()
    ts = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return min(ts) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    wq = rng.integers(-WS // 4, WS // 4, (V, H), dtype=np.int64)
    bq = rng.integers(-WS, WS, V, dtype=np.int64)
    hq = rng.integers(-HS // 4, HS // 4, H, dtype=np.int64)
    Hs = H // K
    Wt = np.ascontiguousarray(wq.T)
    ra = [np.abs(wq[:, k * Hs:(k + 1) * Hs]).sum(axis=1) for k in range(K)]
    z = bq + hq @ wq.T
    dense_order = np.argsort(-z, kind="stable")[:100]

    lo = np.empty((K, V), np.int64)
    hi = np.empty((K, V), np.int64)

    def boxes():
        for k in range(K):
            sl = slice(k * Hs, (k + 1) * Hs)
            zk = hq[sl] @ Wt[sl]
            lo[k] = zk - D * ra[k]
            hi[k] = zk + D * ra[k]

    boxes()
    lo[0] += bq
    hi[0] += bq

    def split():
        low = bq.copy()
        up = bq.copy()
        for k in range(K):
            low += lo[k]
            up += hi[k]
        return low, up

    low, up = split()

    # record what the BLAS calls depend on: a 2 -> 70 ms swing on the runner with
    # no code change is an environment change until this stamp says otherwise
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        np.show_config()
    cfg = buf.getvalue().lower()
    blas = next((name for name in ("openblas", "mkl", "blis", "accelerate") if name in cfg), "unknown")
    res = {"V": V, "H": H, "K": K, "numpy": np.__version__, "blas": blas,
           "threads": os.environ.get("OMP_NUM_THREADS") or os.environ.get("OPENBLAS_NUM_THREADS") or "unset",
           "dense": round(best(lambda: int(np.argmax(bq + hq @ wq.T))), 2),
           "boxes": round(best(boxes), 2), "split": round(best(split), 2)}
    for k in (1, 10):
        res[f"pass_k{k}"] = round(best(lambda: _topk_pass(low, up, k)), 2)
        experts = [lambda k=k: hq[k * Hs:(k + 1) * Hs] @ Wt[k * Hs:(k + 1) * Hs] for k in range(K)]
        t0 = time.perf_counter()
        sup, cnt = certified_topk([1] * K, experts, 0, bq, k, boxes=[(lo[i], hi[i]) for i in range(K)])
        res[f"certified_k{k}"] = round(1000 * (time.perf_counter() - t0), 2)
        res[f"evals_k{k}"] = cnt
        assert set(dense_order[:k]) <= set(sup), "support misses the dense top-k"
    print(json.dumps(res, indent=2))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
