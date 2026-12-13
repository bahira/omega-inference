"""Certified argmax of a non-affine (polynomial-activation) score.

A token's score is s_j = p(<w_j, h>) where p is a polynomial approximation of
tanh on a bounded interval and h is only known to lie in an integer box.  We
certify that one token wins the argmax for *every* h in the box using interval
arithmetic on p plus a rigorous Taylor-Lagrange remainder bound, and we check
the certificate against an exact oracle that enumerates the whole box.

Everything that decides a claim is computed with fractions.Fraction (exact
rational arithmetic); no float ever gates a verdict.  Run:

    python benchmarks/certified_activation.py

The script prints its measured table and exits non-zero if any self-check
fails (a false proof, an interval-containment violation, or a remainder
violation).
"""
from fractions import Fraction as F
from itertools import product
from math import factorial
import random
import sys
import time

try:  # high precision tanh for the (non-gating) cross-check oracle
    from mpmath import mp, tanh as _mp_tanh

    mp.dps = 50

    def tanh_ref(x):
        return float(_mp_tanh(mp.mpf(x)))
    REF = "mpmath.tanh @ 50 dps"

except ImportError:  # pragma: no cover - exercised only where mpmath is absent
    from math import tanh as _math_tanh

    def tanh_ref(x):
        return _math_tanh(x)
    REF = "math.tanh (double)"


# --------------------------------------------------------------------------- #
# Activation: Taylor polynomial of tanh on [-A, A] with a rigorous remainder.
# --------------------------------------------------------------------------- #
A = F(1)          # approximation interval is [-A, A]
DEG = 9           # Taylor degree (odd terms only are non-zero)
SEED = 20240613
ACCEPTED = 400    # valid random instances to measure
MAX_ATTEMPTS = 400000


def _poly_deriv(p):
    return [p[k] * k for k in range(1, len(p))]


def _poly_mul(a, b):
    r = [F(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                r[i + j] += x * y
    return r


def _trim(p):
    while len(p) > 1 and p[-1] == 0:
        p = p[:-1]
    return p


def _derivative_polys(nmax):
    """P_k with tanh^(k)(x) = P_k(tanh(x)); P_0(t)=t, P_{k+1}=P_k'(t)(1-t^2)."""
    polys = [[F(0), F(1)]]
    for _ in range(nmax):
        polys.append(_trim(_poly_mul(_poly_deriv(polys[-1]), [F(1), F(0), F(-1)])))
    return polys


_DERIV = _derivative_polys(DEG + 1)


def _taylor_coeffs():
    """c_k = tanh^(k)(0)/k! = P_k(0)/k! (exact rationals)."""
    return tuple(_DERIV[k][0] / factorial(k) for k in range(DEG + 1))


COEFFS = _taylor_coeffs()


def p(x):
    """Exact polynomial value at rational x (Horner, Fraction)."""
    x = F(x)
    acc = F(0)
    for c in reversed(COEFFS):
        acc = acc * x + c
    return acc


def _ia_horner(poly, lo, hi):
    """Rigorous interval enclosure of poly over [lo, hi] (exact rationals)."""
    a_lo = a_hi = F(0)
    for c in reversed(poly):
        prods = (a_lo * lo, a_lo * hi, a_hi * lo, a_hi * hi)
        a_lo, a_hi = min(prods) + c, max(prods) + c
    return a_lo, a_hi


def _max_abs_on_interval(poly, lo, hi, pieces=1024):
    """Rigorous upper bound on max |poly(t)| for t in [lo, hi].

    Subdivide and take the interval-Horner enclosure on each piece; the union
    of enclosures contains the true range, so the max of |endpoints| bounds it.
    """
    best = F(0)
    step = (hi - lo) / pieces
    for i in range(pieces):
        l, u = _ia_horner(poly, lo + step * i, lo + step * (i + 1))
        best = max(best, -l, u)
    return best


def _remainder():
    """Taylor-Lagrange bound for |tanh(x) - p(x)| on |x| <= A.

    For |x| <= A the Lagrange remainder is  f^(n+1)(xi) x^(n+1) / (n+1)!  with
    |xi| <= A.  Since |tanh(xi)| <= |xi| <= A, we have
        |tanh^(n+1)(xi)| = |P_{n+1}(tanh xi)| <= max_{t in [-A,A]} |P_{n+1}(t)|,
    and that maximum is bounded above by subdivision interval arithmetic.
    """
    bound = _max_abs_on_interval(_DERIV[DEG + 1], -A, A)
    return bound * A ** (DEG + 1) / factorial(DEG + 1)


REMAINDER = _remainder()


def score_interval(xlo, xhi):
    """[p(x) - rem, p(x) + rem] over x in [xlo, xhi]: polynomial image + remainder."""
    q_lo, q_hi = _ia_horner(COEFFS, F(xlo), F(xhi))
    return q_lo - REMAINDER, q_hi + REMAINDER


# --------------------------------------------------------------------------- #
# Winner rule: same fixed tie rule as omega_inference.core._winner.
# --------------------------------------------------------------------------- #
def margins(s):
    return [[s[a] - s[j] for j in range(len(s))] for a in range(len(s))]


def winner(T):
    """First a with T[a][j] >= (j < a) for all j."""
    for a, row in enumerate(T):
        if all(m >= int(j < a) for j, m in enumerate(row)):
            return a
    return None


def first_argmax(s):
    """Lowest-index argmax (what _winner reduces to on a real margin table)."""
    return s.index(max(s))


def certified(a, intervals):
    """Token a is proven iff lo(a) - [j<a] >= hi(j) for every j != a."""
    lo_a = intervals[a][0]
    return all(lo_a - int(j < a) >= intervals[j][1]
               for j in range(len(intervals)) if j != a)


# --------------------------------------------------------------------------- #
# Instances
# --------------------------------------------------------------------------- #
def token_range(w, box):
    xs = [sum(wi * hi for wi, hi in zip(w, h)) for h in box]
    return min(xs), max(xs)


def random_instance(rng):
    """Small integer instance with every <w_j,h> inside [-A, A]."""
    H = rng.choice((2, 3))
    V = rng.choice((3, 4))
    lo = [rng.randint(-1, 0) for _ in range(H)]
    hi = [l + rng.randint(0, 1) for l in lo]
    box = list(product(*[range(lo[k], hi[k] + 1) for k in range(H)]))
    W = [[rng.randint(-1, 1) for _ in range(H)] for _ in range(V)]
    ranges = [token_range(w, box) for w in W]
    if any(abs(v) > A for r in ranges for v in r):
        return None
    if len(set(ranges)) < 2:  # all tokens identical: nothing to certify
        return None
    return W, box, ranges


def instance_scores(W, h):
    return [p(sum(w[k] * h[k] for k in range(len(h)))) for w in W]


# --------------------------------------------------------------------------- #
# Self-checks on the interval / remainder machinery
# --------------------------------------------------------------------------- #
def check_dense_interval(points=4000):
    """(a) p(x) in [q_lo,q_hi] over [-A,A]; (b) tanh(x) in [q_lo-rem,q_hi+rem]."""
    q_lo, q_hi = _ia_horner(COEFFS, -A, A)
    poly_viol = act_viol = 0
    true_err = 0.0
    for i in range(points + 1):
        x = -A + 2 * A * i / points
        v = p(x)
        if not (q_lo <= v <= q_hi):
            poly_viol += 1
        if not (q_lo - REMAINDER <= F(tanh_ref(float(x))) <= q_hi + REMAINDER):
            act_viol += 1
        true_err = max(true_err, abs(float(v) - tanh_ref(float(x))))
    return poly_viol, act_viol, true_err, (q_lo, q_hi)


# --------------------------------------------------------------------------- #
# Main measurement
# --------------------------------------------------------------------------- #
def run():
    rng = random.Random(SEED)
    t0 = time.perf_counter()

    stats = dict(n=0, proven=0, false_proof=0, constant=0, proven_when_constant=0,
                 tanh_winner_differs=0)
    for _ in range(MAX_ATTEMPTS):
        if stats["n"] >= ACCEPTED:
            break
        inst = random_instance(rng)
        if inst is None:
            continue
        W, box, ranges = inst
        stats["n"] += 1

        intervals = [score_interval(*r) for r in ranges]

        h0 = box[0]
        a = first_argmax(instance_scores(W, h0))
        proven = certified(a, intervals)

        # exact oracle over the whole box (polynomial score, Fraction)
        poly_wins = [first_argmax(instance_scores(W, h)) for h in box]
        const = len(set(poly_wins)) == 1
        stats["constant"] += const
        if const:
            stats["proven_when_constant"] += proven

        # non-gating cross-check: does the true tanh winner ever differ?
        tanh_wins = [first_argmax([tanh_ref(float(x))
                                   for x in instance_scores(W, h)]) for h in box]
        if tanh_wins != poly_wins:
            stats["tanh_winner_differs"] += 1

        if proven:
            stats["proven"] += 1
            # a false proof is a certificate for a token the exact oracle never picks
            if any(w != a for w in poly_wins):
                stats["false_proof"] += 1

    elapsed = time.perf_counter() - t0
    poly_viol, act_viol, true_err, q_iv = check_dense_interval()

    print(f"activation   : tanh Taylor degree {DEG} on [-{float(A):g}, {float(A):g}]")
    print(f"reference    : {REF}")
    print(f"remainder    : {float(REMAINDER):.6e}   (Taylor-Lagrange, derivative max "
          f"{float(_max_abs_on_interval(_DERIV[DEG + 1], -A, A)):.4e})")
    print(f"observed err : {true_err:.6e}   max |tanh-p| on the dense grid")
    print(f"poly image   : [{float(q_iv[0]):+.4f}, {float(q_iv[1]):+.4f}] over [-A, A]")
    print()
    print(f"instances    : {stats['n']}   (H in 2..3, V in 3..4, seed {SEED})")
    print(f"proof rate   : {stats['proven']}/{stats['n']} = "
          f"{100.0 * stats['proven'] / stats['n']:.1f}%")
    print(f"const winner : {stats['constant']}  -> proven "
          f"{stats['proven_when_constant']} "
          f"({100.0 * stats['proven_when_constant'] / max(1, stats['constant']):.1f}%)")
    print(f"false proofs : {stats['false_proof']}   (must be 0)")
    print(f"tanh != poly : {stats['tanh_winner_differs']} instances "
          f"(cross-check only)")
    print(f"interval     : {poly_viol} poly violations, {act_viol} activation violations")
    print(f"runtime      : {elapsed:.2f} s "
          f"({1000.0 * elapsed / max(1, stats['n']):.2f} ms/instance)")

    ok = (stats["false_proof"] == 0 and poly_viol == 0 and act_viol == 0
          and F(true_err) <= REMAINDER)
    print(f"\nself-check   : {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(run())
