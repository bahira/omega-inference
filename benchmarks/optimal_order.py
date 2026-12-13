"""How far is `acquire`'s greedy order from the optimal adaptive strategy?

On small instances the minimal worst-case number of reads can be computed
exactly by minimax dynamic programming over (observed set, observed values):

    f(obs) = 0                                   if obs certifies a winner
    f(obs) = min_i max_{x_i in [lo_i, hi_i]} 1 + f(obs + {i: x_i})   otherwise

(same recursion for `fixed` / `impact` once the order is fixed: then only the i
chosen by the order is allowed). The DP explores every value of every read, so
it is exact, not a heuristic.

Compares, per instance: fixed order, impact, greedy (from `acquire`) and the
optimal DP, plus the average-case optimum (uniform x over the box).

Usage: python benchmarks/optimal_order.py
"""
import itertools
import random
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omega_inference import AffineModel, acquire  # noqa: E402


def worst_case_dp(model, order=None):
    """Exact minimal worst-case reads; order=None means fully adaptive."""
    d = len(model.lower)
    lo, hi = model.lower, model.upper

    @lru_cache(maxsize=None)
    def f(obs_items):
        obs = dict(obs_items)
        if model.certify(obs) is not None:
            return 0
        unread = [i for i in range(d) if i not in obs]
        if not unread:
            return float("inf")
        if order is not None:
            unread = [next(i for i in order if i not in obs)]
        best = float("inf")
        for i in unread:
            worst = max(1 + f(tuple(sorted(list(obs.items()) + [(i, x)]))) for x in range(lo[i], hi[i] + 1))
            best = min(best, worst)
        return best

    v = f(())
    f.cache_clear()
    return v


def mean_case_dp(model, order=None):
    """Exact expected reads for x uniform over the box."""
    d = len(model.lower)
    lo, hi = model.lower, model.upper

    @lru_cache(maxsize=None)
    def f(obs_items):
        obs = dict(obs_items)
        if model.certify(obs) is not None:
            return 0.0
        unread = [i for i in range(d) if i not in obs]
        if not unread:
            return float("inf")
        if order is not None:
            unread = [next(i for i in order if i not in obs)]
        best = float("inf")
        for i in unread:
            vals = list(range(lo[i], hi[i] + 1))
            exp = sum(1 + f(tuple(sorted(list(obs.items()) + [(i, x)]))) for x in vals) / len(vals)
            best = min(best, exp)
        return best

    v = f(())
    f.cache_clear()
    return v


def strategy_stats(model, strategy):
    """Reads of `acquire` over every x in the box: (mean, worst)."""
    d = len(model.lower)
    all_reads = []
    for x in itertools.product(*(range(a, b + 1) for a, b in zip(model.lower, model.upper))):
        cert, reads = acquire(model, x.__getitem__, strategy=strategy)
        assert model.verify(cert)
        all_reads.append(reads)
    return sum(all_reads) / len(all_reads), max(all_reads)


def main():
    r = random.Random(3)
    rows = []
    for _ in range(12):
        d, C = r.randrange(4, 6), r.randrange(2, 4)
        m = AffineModel([[r.randint(-3, 3) for _ in range(d)] for _ in range(C)],
                        [r.randrange(-2, 3) for _ in range(C)], [0] * d, [2] * d)
        per = {}
        for s in ("fixed", "impact", "greedy"):
            mean, worst = strategy_stats(m, s)
            per[s + "_mean"] = round(mean, 2)
            per[s + "_worst"] = worst
        per["optimal_mean"] = round(mean_case_dp(m), 2)
        per["optimal_worst"] = worst_case_dp(m)
        rows.append(per)
        print({"d": d, "C": C, **per})
    n = len(rows)
    print("\nmean reads: fixed %.2f | impact %.2f | greedy %.2f | optimal %.2f" % (
        sum(r["fixed_mean"] for r in rows) / n, sum(r["impact_mean"] for r in rows) / n,
        sum(r["greedy_mean"] for r in rows) / n, sum(r["optimal_mean"] for r in rows) / n))
    print("worst reads: fixed %d | impact %d | greedy %d | optimal %d" % (
        max(r["fixed_worst"] for r in rows), max(r["impact_worst"] for r in rows),
        max(r["greedy_worst"] for r in rows), max(r["optimal_worst"] for r in rows)))
    print("greedy above the optimal mean on %d/%d instances" % (
        sum(r["greedy_mean"] > r["optimal_mean"] + 1e-9 for r in rows), n))


if __name__ == "__main__":
    main()
