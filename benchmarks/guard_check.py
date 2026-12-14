"""Cross-check expert_argmax's numpy path against the pure-Python path at the
int64 guard: random instances with huge bounds/offsets (near the limit), and
instances just above it (numpy must be declined, the result must stay correct).

Run: python benchmarks/guard_check.py
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from omega_inference import core  # noqa: E402
from omega_inference.core import expert_argmax  # noqa: E402


def run(g, e, r, o, boxes=None, centers=None):
    a, cnt = expert_argmax(g, [lambda v=v: v for v in e], r, o, boxes=boxes, centers=centers)
    saved = core._np
    core._np = None
    try:
        a2, cnt2 = expert_argmax(g, [lambda v=v: v for v in e], r, o, boxes=boxes, centers=centers)
    finally:
        core._np = saved
    dense = max(range(len(o)), key=lambda j: o[j] + sum(w * v[j] for w, v in zip(g, e)))
    assert a == a2 == dense, (a, a2, dense)


rng = random.Random(7)
below = above = 0
for scale in (10 ** 6, 10 ** 9, 10 ** 12, 10 ** 15):
    for _ in range(300):
        n = rng.randrange(2, 6); K = rng.randrange(1, 4)
        lo = [rng.randrange(-scale, scale // 2) for _ in range(n)]
        hi = [x + rng.randrange(1, scale) for x in lo]
        e = [[rng.randrange(l, h + 1) for l, h in zip(lo, hi)] for _ in range(K)]
        g = [rng.randrange(1, 4) for _ in range(K)]
        o = [rng.randrange(-scale, scale) for _ in range(n)]
        c = [rng.randrange(l, h + 1) for l, h in zip(lo, hi)]
        run(g, e, 0, o, boxes=[(lo, hi)] * K, centers=[c] * K)
        run(g, e, 0, o, boxes=[(lo, hi)] * K)
# far above the guard (2^62): only the exact Python path is possible, and it is exact
for _ in range(100):
    n = rng.randrange(2, 5)
    s = 2 ** 31
    lo = [-s] * n; hi = [s] * n
    e = [[rng.randrange(lo[t], hi[t] + 1) for t in range(n)] for _ in range(2)]
    g = [1, 1]; o = [rng.randrange(-s, s) for _ in range(n)]
    assert core._np is not None
    a, _ = expert_argmax(g, [lambda v=v: v for v in e], 0, o, boxes=[(lo, hi)] * 2)
    dense = max(range(n), key=lambda j: o[j] + sum(w * v[j] for w, v in zip(g, e)))
    assert a == dense
# many tokens, wide boxes: the regime where the numpy bookkeeping is actually used
for _ in range(20):
    n = rng.randrange(20, 120); K = rng.randrange(2, 6)
    lo = [rng.randrange(-10 ** 6, 0) for _ in range(n)]; hi = [x + rng.randrange(1, 10 ** 6) for x in lo]
    e = [[rng.randrange(l, h + 1) for l, h in zip(lo, hi)] for _ in range(K)]
    g = [rng.randrange(1, 4) for _ in range(K)]; o = [rng.randrange(-10 ** 6, 10 ** 6) for _ in range(n)]
    c = [[rng.randrange(l, h + 1) for l, h in zip(lo, hi)] for _ in range(K)]
    run(g, e, 0, o, boxes=[(lo, hi)] * K, centers=c)
    run(g, e, 0, o, boxes=[(lo, hi)] * K)
print("guard check: numpy and pure paths agree at and above the int64 guard")
