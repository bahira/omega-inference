"""Freivalds-style verification of an affine margin table.

For a fully observed input x the margin table is T = s 1^T - 1 s^T with
s = b + W x (in AffineModel._table every los == his == x_i when obs is
complete, so T[a][j] = s[a] - s[j]). Recomputing T costs O(d*C^2); checking a
claimed T costs O(d*C) for s plus O(C^2) for the structural checks
(T[a][a] == 0 and T skew-symmetric) and one random projection

    T r == s*sum(r) - 1*(s.r),   r uniform in [0, q)^C.

If T is wrong, let E be its nonzero error. Condition on all coordinates of r
but one where some row e of E has e_k != 0: r_k is uniform in [0, q) and at
most one value solves e.r = 0, so P(accept) <= 1/q (Freivalds 1977).
A single wrong entry is accepted with probability exactly 1/q; a wrong
skew pair (+1 at [a][j], -1 at [j][a]) with exactly 1/q^2.

Only complete observation vectors are supported: with partial observations
T[a][j] uses lower[i] or upper[i] depending on the sign of W[a][i]-W[j][i],
so T is not s 1^T - 1 s^T for a single score vector s.

Correction to the brief: T 1 == 0 is NOT an invariant of this table. Row a
sums to C*s[a] - sum(s), which is nonzero unless s is constant (measured in
exp_accept). The exact invariants are T[a][a] == 0 and T[a][j] == -T[j][a];
structure_ok checks those, never T 1 == 0.

Entries must be plain ints (numpy integer scalars are rejected). Python ints
never overflow; with numpy int64 the projection needs |T|max*(q-1)*C < 2**63
(the model's own _np_state guard already keeps |T| below 2**62).

Multi-round (exp_multi_round): k independent projections accept a wrong table
only with probability q^-k (measured against the prediction). Cost at d=128,
C=64, q=2^16, k=8: within noise of one recompute in pure Python, 0.7-0.9 ms
with the numpy projection.

Usage: python benchmarks/freivalds_verify.py
"""
import json
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from omega_inference import AffineModel, Certificate  # noqa: E402
from omega_inference.core import _winner  # noqa: E402

try:  # optional, only for the numpy projection timing
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


def _scores_np(model, xs):
    """int64 s = b + W x, or None when a value could overflow (scores falls back)."""
    try:
        W = np.array(model.weights, dtype=np.int64)
        b = np.array(model.bias, dtype=np.int64)
        x = np.array(xs, dtype=np.int64)
    except OverflowError:  # an entry does not fit int64
        return None
    # exact |.| bound without a Python scan: max(v) and -min(v) as Python ints
    wmax = max(int(W.max()), -int(W.min()))
    xmax = max(int(x.max()), -int(x.min()))
    bmax = max(int(b.max()), -int(b.min()))
    if len(xs) * wmax * xmax + bmax >= 2 ** 62:
        return None
    return (b + W @ x).tolist()


def scores(model, obs, use_numpy=False):
    """s = b + W x in O(d*C); obs must cover every feature.

    use_numpy takes the int64 fast path only when numpy is installed and every
    intermediate fits int64; the exact Python path is the default and fallback.
    """
    obs = model._observations(obs)
    d = len(model.lower)
    if len(obs) != d:
        raise ValueError("scores needs every feature observed")
    xs = [obs[i] for i in range(d)]
    if use_numpy and np is not None:
        fast = _scores_np(model, xs)
        if fast is not None:
            return fast
    return [b + sum(w * x for w, x in zip(row, xs)) for row, b in zip(model.weights, model.bias)]


def structure_ok(T, C):
    """O(C^2): the exact structural invariants of a margin table.

    Zero diagonal and skew-symmetry. Row sums are NOT zero: row a sums to
    C*s[a] - sum(s)."""
    if len(T) != C:
        return False
    for a, row in enumerate(T):
        if len(row) != C or any(type(v) is not int for v in row):
            return False
        if row[a] != 0:
            return False
        if any(row[j] != -T[j][a] for j in range(a + 1, C)):
            return False
    return True


def projection_ok(T, s, r):
    """O(C^2): T r == s*sum(r) - 1*(s.r), the Freivalds identity."""
    total, dot = sum(r), sum(v * w for v, w in zip(s, r))
    return all(sum(t * rj for t, rj in zip(row, r)) == sa * total - dot for row, sa in zip(T, s))


def verify_table(model, obs, T, r, q, use_numpy=False):
    """Probabilistic check of a claimed margin table.

    True is certain for a correct T; for a wrong T it returns False with
    probability >= 1 - 1/q. r must have C entries in [0, q). use_numpy only
    selects the int64 score path (see scores); the check itself is unchanged.
    """
    C = len(model.bias)
    r = list(r)
    if q < 2 or len(r) != C or any(not 0 <= v < q for v in r):
        raise ValueError("bad r/q")
    if not structure_ok(T, C):
        return False
    return projection_ok(T, scores(model, obs, use_numpy=use_numpy), r)


def make_model(rng, d, C):
    return AffineModel([[rng.randint(-5, 5) for _ in range(d)] for _ in range(C)],
                       [rng.randrange(-3, 4) for _ in range(C)], [0] * d, [2] * d)


def timeit(fn, repeat=3, number=1):
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        for _ in range(number):
            fn()
        ts.append((time.perf_counter() - t0) / number)
    return statistics.median(ts)


def ms(t):
    return round(t * 1e3, 3)


def exp_accept():
    """True tables are accepted for every r (one-sided error: no false rejects)."""
    rng = random.Random(1)
    out = {}
    for d, C in [(8, 4), (32, 16), (128, 64)]:
        m = make_model(rng, d, C)
        obs = {i: rng.randrange(3) for i in range(d)}
        T = m._table(obs)
        trials = 100
        acc = {
            q: sum(verify_table(m, obs, T, [rng.randrange(q) for _ in range(C)], q) for _ in range(trials))
            for q in (2, 1 << 16)
        }
        assert all(v == trials for v in acc.values()), "a correct table must always be accepted"
        s = scores(m, obs)
        out[f"d{d}_C{C}"] = {
            "trials": trials,
            **{f"accepted_q{q}": v for q, v in acc.items()},
            "nonzero_row_sums": sum(1 for row in T if sum(row) != 0),
            "row_sum_equals_C_s_a_minus_sum_s": all(sum(T[a]) == C * s[a] - sum(s) for a in range(C)),
        }
    return out


def exp_rejection(trials=1000):
    """Corrupted tables: measured rejection rate vs the Freivalds prediction."""
    rng = random.Random(2)
    d, C = 32, 16
    m = make_model(rng, d, C)
    obs = {i: rng.randrange(3) for i in range(d)}
    T = m._table(obs)
    s = scores(m, obs)
    a, j = 3, 7
    single = [row[:] for row in T]
    single[a][j] += 1
    skew = [row[:] for row in T]
    skew[a][j] += 1
    skew[j][a] -= 1
    out = {}
    for q in (2, 3, 1 << 16):
        for name, Tc, pred_proj in (("one_entry_plus_1", single, 1 - 1 / q),
                                   ("skew_pair_pm_1", skew, 1 - 1 / q ** 2)):
            full = proj = 0
            for _ in range(trials):
                r = [rng.randrange(q) for _ in range(C)]
                full += not verify_table(m, obs, Tc, r, q)
                proj += not projection_ok(Tc, s, r)
            struct = not structure_ok(Tc, C)
            out[f"{name}_q{q}"] = {
                "trials": trials,
                "structural_reject": struct,
                "predicted_full_reject": 1.0 if struct else round(pred_proj, 4),
                "measured_full_reject": round(full / trials, 4),
                "predicted_projection_reject": round(pred_proj, 4),
                "measured_projection_reject": round(proj / trials, 4),
            }
    return out


def exp_timing():
    """verify_table vs full recomputation, pure Python and numpy paths.

    Each sample is the mean of number calls (20 for the verifier and scores,
    5 for the numpy recompute, 1 for the pure recompute); the reported value
    is the median of 3 samples.
    """
    import omega_inference.core as core
    out = {}
    q = 1 << 16
    for d, C in [(64, 32), (128, 64), (256, 128)]:
        rng = random.Random(d + C)
        m = make_model(rng, d, C)
        obs = {i: rng.randrange(3) for i in range(d)}
        T = m._table(obs)
        r = [rng.randrange(q) for _ in range(C)]
        assert verify_table(m, obs, T, r, q)
        if np is not None:
            assert scores(m, obs, use_numpy=True) == scores(m, obs)
            assert verify_table(m, obs, T, r, q, use_numpy=True)
        m._table(obs)  # warm the model's caches
        row = {
            "verify_ms": ms(timeit(lambda: verify_table(m, obs, T, r, q), number=20)),
            "recompute_ms": ms(timeit(lambda: m._table(obs), number=5)),
        }
        if np is not None:
            row["verify_np_scores_ms"] = ms(timeit(lambda: verify_table(m, obs, T, r, q, use_numpy=True), number=20))
        row["scores_ms"] = ms(timeit(lambda: scores(m, obs), number=20))
        if np is not None:
            row["scores_np_ms"] = ms(timeit(lambda: scores(m, obs, use_numpy=True), number=20))
        saved, core._np = core._np, None
        try:
            row["recompute_pure_ms"] = ms(timeit(lambda: m._table(obs)))
        finally:
            core._np = saved
        row["speedup_vs_pure"] = round(row["recompute_pure_ms"] / row["verify_ms"], 1)
        row["speedup_vs_numpy"] = round(row["recompute_ms"] / row["verify_ms"], 2)
        row["theory_speedup_dC_over_d_plus_C"] = round(d * C / (d + C), 1)
        if np is not None:
            Ta, ra = np.array(T, dtype=np.int64), np.array(r, dtype=np.int64)
            row["np_projection_us"] = round(timeit(lambda: Ta @ ra, number=1000) * 1e6, 1)
            row["np_scores_speedup"] = round(row["verify_ms"] / row["verify_np_scores_ms"], 2)
            row["verify_np_vs_pure"] = round(row["recompute_pure_ms"] / row["verify_np_scores_ms"], 1)
            row["verify_np_vs_numpy"] = round(row["recompute_ms"] / row["verify_np_scores_ms"], 2)
        out[f"d{d}_C{C}"] = row
    # the int64 guard must fall back to the exact path instead of overflowing
    if np is not None:
        big = AffineModel([[2 ** 62, -2 ** 62]], [0], [0, 0], [1, 1])
        assert scores(big, {0: 1, 1: 1}, use_numpy=True) == scores(big, {0: 1, 1: 1}) == [0]
    return out


def exp_certificate():
    """End to end: winner from T, certificate from it, m.verify equivalence."""
    rng = random.Random(4)
    out = {}
    for d, C in [(32, 16), (128, 64)]:
        m = make_model(rng, d, C)
        obs = {i: rng.randrange(3) for i in range(d)}
        T = m._table(obs)
        s = scores(m, obs)
        a = _winner(T)
        ref = m.certify(obs)
        cert = Certificate(a, tuple(sorted(obs.items())))
        others = rejected = 0
        for j in range(C):  # negate score j: row/col j flip keeps T skew, winner may change
            Tc = [[-v if (i == j or k == j) else v for k, v in enumerate(row)] for i, row in enumerate(T)]
            w = _winner(Tc)
            if w is not None and w != ref.winner:
                others += 1
                rejected += not m.verify(Certificate(w, cert.observations))
        out[f"d{d}_C{C}"] = {
            "winner_from_T": a,
            "winner_from_certify": ref.winner,
            "T_winner_matches_certify": a == ref.winner,
            "T_winner_is_first_argmax_of_s": a == s.index(max(s)),
            "cert_verifies": m.verify(cert),
            "corrupted_tables_with_other_winner": others,
            "those_certs_rejected": rejected,
        }
    return out


def exp_multi_round(trials=2000):
    """k independent projections: a wrong table survives only if all k pass.

    With one wrong entry each round rejects with probability 1 - 1/q, and the
    rounds are independent given the table, so P(accept all k) = q^-k."""
    rng = random.Random(5)
    d, C = 32, 16
    m = make_model(rng, d, C)
    obs = {i: rng.randrange(3) for i in range(d)}
    T = m._table(obs)
    s = scores(m, obs)
    a, j = 3, 7
    single = [row[:] for row in T]
    single[a][j] += 1
    out = {}
    for q in (2, 3):
        for k in (1, 2, 4):
            acc = 0
            for _ in range(trials):
                acc += all(projection_ok(single, s, [rng.randrange(q) for _ in range(C)])
                           for _ in range(k))
            out[f"q{q}_k{k}"] = {"trials": trials,
                                 "predicted_accept": round((1 / q) ** k, 6),
                                 "measured_accept": round(acc / trials, 6)}
    # cost: k rounds at q=2^16 still beats a full recompute on a real shape
    m2 = make_model(rng, 128, 64)
    obs2 = {i: rng.randrange(3) for i in range(128)}
    T2 = m2._table(obs2)
    s2 = scores(m2, obs2)
    q, k = 1 << 16, 8

    def k_rounds():
        for _ in range(k):
            projection_ok(T2, s2, [rng.randrange(q) for _ in range(64)])

    row = {
        "k": k,
        "k_rounds_ms": ms(timeit(k_rounds, number=20)),
        "scores_ms": ms(timeit(lambda: scores(m2, obs2), number=20)),
        "recompute_ms": ms(timeit(lambda: m2._table(obs2), number=5)),
    }
    if np is not None:
        Ta, sa = np.array(T2, dtype=np.int64), np.array(s2, dtype=np.int64)
        rs = np.array([[rng.randrange(q) for _ in range(64)] for _ in range(k)], dtype=np.int64)

        def k_rounds_np():
            for r in rs:
                Ta @ r == sa * r.sum() - int(sa @ r)

        row["k_rounds_np_ms"] = ms(timeit(k_rounds_np, number=20))
    out["cost_d128_C64"] = row
    return out


def main():
    out = {"accept": exp_accept(), "rejection": exp_rejection(),
           "multi_round": exp_multi_round(),
           "timing": exp_timing(), "certificate": exp_certificate()}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
