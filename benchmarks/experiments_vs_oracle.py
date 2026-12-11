"""Measured experiments: new expert skipping and acquisition strategies.

Run: python benchmarks/experiments_vs_oracle.py
Every winner is cross-checked against a dense oracle; the printed numbers feed
docs/goal/experiments.md and are never edited by hand.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omega_inference import AffineModel, acquire, expert_argmax


def baseline_expert_argmax(gates, experts, radius, offsets):
    """Previous behaviour: shared radius, gate order, no per-expert boxes."""
    p = list(offsets)
    remaining = sum(gates)
    count = 0
    for i in sorted(range(len(gates)), key=gates.__getitem__, reverse=True):
        a = max(range(len(p)), key=p.__getitem__)
        if all(p[a] - v >= 2 * radius * remaining + int(j < a) for j, v in enumerate(p) if j != a):
            return a, count
        if not gates[i]:
            continue
        v = experts[i]()
        p = [x + gates[i] * y for x, y in zip(p, v)]
        remaining -= gates[i]
        count += 1
    return max(range(len(p)), key=p.__getitem__), count


def experts_experiment(trials=2000, gate_max=5, n=5, k=7, radius=4, seed=20):
    r = random.Random(seed)
    base = new = centered = mismatches = 0
    for _ in range(trials):
        e = [[r.randint(-radius, radius) for _ in range(n)] for _ in range(k)]
        g = [r.randrange(gate_max) for _ in e]
        o = [r.randrange(-10, 11) for _ in range(n)]
        dense = max(range(n), key=lambda j: o[j] + sum(w * v[j] for w, v in zip(g, e)))
        a, nb = baseline_expert_argmax(g, [lambda v=v: v for v in e], radius, o)
        lo = [min(v[j] for v in e) for j in range(n)]
        hi = [max(v[j] for v in e) for j in range(n)]
        b, nn = expert_argmax(g, [lambda v=v: v for v in e], radius, o, boxes=[(lo, hi)] * len(e))
        c = [(x + y) // 2 for x, y in zip(lo, hi)]
        cc, nc = expert_argmax(g, [lambda v=v: v for v in e], radius, o, boxes=[(lo, hi)] * len(e), centers=[c] * len(e))
        mismatches += (a != dense) + (b != dense) + (cc != dense)
        base += nb
        new += nn
        centered += nc
    return {"trials": trials, "baseline_evals": base, "box_evals": new, "box_plus_center_evals": centered,
            "oracle_mismatches": mismatches}


def acquire_experiment(trials=500, d=8, classes=4, width=3, wmax=5, seed=21):
    r = random.Random(seed)
    tot = {"fixed": 0, "impact": 0, "greedy": 0}
    worst = {"fixed": 0, "impact": 0, "greedy": 0}
    mismatches = 0
    for _ in range(trials):
        m = AffineModel([[r.randint(-wmax, wmax) for _ in range(d)] for _ in range(classes)],
                        [r.randrange(-3, 4) for _ in range(classes)], [0] * d, [width - 1] * d)
        x = [r.randrange(width) for _ in range(d)]
        pred = max(range(classes), key=lambda j: sum(a * b for a, b in zip(m.weights[j], x)) + m.bias[j])
        for s in tot:
            c, n = acquire(m, x.__getitem__, strategy=s)
            mismatches += c.winner != pred
            tot[s] += n
            worst[s] = max(worst[s], n)
    return {"trials": trials, "d": d, "classes": classes, "total_reads": tot, "worst_case_reads": worst,
            "oracle_mismatches": mismatches}


def baseline_acquire(model, read):
    """Original behaviour: call certify, which recomputes all margins after each read."""
    obs = {}
    T = model._table(obs)
    reads = 0
    def win(T):
        for a, row in enumerate(T):
            if all(m >= int(j < a) for j, m in enumerate(row)):
                return a
        return None
    while win(T) is None and len(obs) < len(model.lower):
        i = len(obs)
        obs[i] = read(i)
        reads += 1
        T = model._table(obs)
    return win(T), reads


def timing_experiment(trials=50, d=64, classes=32, width=4, wmax=5, seed=23):
    """Wall-clock of acquire (incremental margin table) across strategies."""
    import time
    r = random.Random(seed)
    models, xs = [], []
    for _ in range(trials):
        models.append(AffineModel([[r.randint(-wmax, wmax) for _ in range(d)] for _ in range(classes)],
                                  [r.randrange(-3, 4) for _ in range(classes)], [0] * d, [width - 1] * d))
        xs.append([r.randrange(width) for _ in range(d)])
    out = {"d": d, "classes": classes, "trials": trials}
    t0 = time.perf_counter()
    base_reads = 0
    for m, x in zip(models, xs):
        _, n = baseline_acquire(m, x.__getitem__)
        base_reads += n
    out["baseline_recompute_ms"] = round(1000 * (time.perf_counter() - t0), 1)
    out["baseline_reads"] = base_reads
    for s in ("fixed", "impact", "greedy"):
        t0 = time.perf_counter()
        reads = 0
        for m, x in zip(models, xs):
            _, n = acquire(m, x.__getitem__, strategy=s)
            reads += n
        out[s + "_ms"] = round(1000 * (time.perf_counter() - t0), 1)
        out[s + "_reads"] = reads
    return out


if __name__ == "__main__":
    print("expert skipping (per-expert boxes + priority order):")
    print(experts_experiment())
    print("adaptive acquisition (fixed vs impact vs greedy):")
    print(acquire_experiment())
    print("timing (incremental margin table):")
    print(timing_experiment())
