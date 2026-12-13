"""Fast exact (Kulisch) dot product of float64 values with numpy int64 exponent buckets.

Every float64 x is an exact dyadic rational x = m * 2^e with m an integer,
|m| < 2^53. So a dot product

    s = b + sum_i w_i * h_i

is exact if we accumulate m_w * m_h per exponent bucket e = e_w + e_h and
combine the buckets with Python ints at the end. `exact_dot_py` is that reference:
one dict {e: big int} and one big-int multiply per term (the M9 accumulator).

`exact_dot_np` does the same sum in numpy:

  * mantissas and exponents come from np.frexp / np.ldexp, which are exact:
    frac in [0.5, 1) has 53 significant bits, so m = frac * 2^53 is an integer
    and x = m * 2^(exp - 53);
  * each 53-bit mantissa splits into two 27-bit limbs, m = hi*2^27 + lo, so a
    product is three int64 limb products
        L2 = hi_w*hi_h,  L1 = hi_w*lo_h + lo_w*hi_h,  L0 = lo_w*lo_h
    with m_w*m_h = L2*2^54 + L1*2^27 + L0 and |L0|, |L1| < 2^54, |L2| < 2^52;
  * per exponent bucket the limb products are summed in int64, chunked so that
    no bucket sum can overflow: a chunk of CHUNK terms has at most
    CHUNK * 2^54 < 2^63 (CHUNK = 256 -> 2^62). The actual per-bucket term
    counts are computed first, so a row that fits (count * 2^54 < 2^63) is done
    in one shot;
  * each chunk's per-bucket limb sums are folded, exactly, into a Python-int
    dict: acc[e] += (L2_sum << 54) + (L1_sum << 27) + L0_sum;
  * the dict is normalized once: total = sum_e acc[e] << (e - e_min).

Exactness is checked against fractions.Fraction on a sample, against
exact_dot_py on 200 adversarial random rows, and on the real Qwen2.5-0.5B head.

Usage:
    python benchmarks/kulisch_numpy.py            # random exactness + speed
    python benchmarks/kulisch_numpy.py --real     # also the real Qwen2.5-0.5B head
"""
import argparse
import platform
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

BASE = 27                 # mantissa limb width
MASK = (1 << BASE) - 1
CHUNK = 256               # 256 * 2^54 = 2^62 < 2^63: int64 bucket sums cannot overflow


# --------------------------------------------------------------------------- #
# exact dyadic helpers
# --------------------------------------------------------------------------- #
def _canon(num, e):
    """Canonical (num, e): strip common factors of 2 so equal values compare equal."""
    if num == 0:
        return (0, 0)
    tz = (num & -num).bit_length() - 1
    return (num >> tz, e + tz)


def _decompose(x):
    """Exact x = m * 2^e with m an integer (the slow as_integer_ratio path)."""
    m, d = float(x).as_integer_ratio()
    return m, -(d.bit_length() - 1)


def _split(x):
    """Exact (mantissa int64, exponent int64) with x = m * 2^e, via frexp/ldexp."""
    frac, exp = np.frexp(np.asarray(x, dtype=np.float64))
    m = np.ldexp(frac, 53).astype(np.int64)          # frac * 2^53 is an exact integer
    return m, (exp.astype(np.int64) - 53)


# --------------------------------------------------------------------------- #
# reference: Python big-int dict accumulator (the M9 scheme)
# --------------------------------------------------------------------------- #
def exact_dot_py(w_row, h, b=0.0):
    acc = {}
    get = acc.get
    for wi, hi in zip(w_row, h):
        nw, ew = _decompose(wi)
        nh, eh = _decompose(hi)
        if nw and nh:
            e = ew + eh
            acc[e] = get(e, 0) + nw * nh
    nb, eb = _decompose(b)
    if not acc:
        return _canon(nb, eb)
    e_min = min(min(acc), eb)
    total = nb << (eb - e_min)
    for e, v in acc.items():
        if v:
            total += v << (e - e_min)
    return _canon(total, e_min)


# --------------------------------------------------------------------------- #
# numpy int64 exponent buckets
# --------------------------------------------------------------------------- #
def exact_dot_np(w_row, h, b=0.0):
    w = np.asarray(w_row, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    nb_b, eb = _decompose(b)
    if w.size == 0:
        return _canon(nb_b, eb)

    mw, ew = _split(w)
    mh, eh = _split(h)

    aw, bw = mw >> BASE, mw & MASK
    ah, bh = mh >> BASE, mh & MASK
    L0 = bw * bh                 # |L0| < 2^54
    L1 = aw * bh + bw * ah       # |L1| < 2^54
    L2 = aw * ah                # |L2| < 2^52

    buckets = ew + eh
    e_off = int(buckets.min())
    idx = (buckets - e_off).astype(np.int64)
    counts = np.bincount(idx)

    # safe chunk length: every term adds < 2^54 to a limb sum, int64 holds < 2^63
    max_count = int(counts.max())
    step = len(w) if max_count << 54 < 1 << 63 else CHUNK

    acc = {}
    for start in range(0, len(w), step):
        sl = slice(start, start + step)
        ii = idx[sl]
        order = np.argsort(ii, kind="stable")
        si = ii[order]
        starts = np.flatnonzero(np.r_[True, si[1:] != si[:-1]])
        s0 = np.add.reduceat(L0[sl][order], starts)
        s1 = np.add.reduceat(L1[sl][order], starts)
        s2 = np.add.reduceat(L2[sl][order], starts)
        for k, a, c, d in zip((si[starts] + e_off).tolist(), s0.tolist(),
                             s1.tolist(), s2.tolist()):
            acc[k] = acc.get(k, 0) + (d << 54) + (c << 27) + a

    if not acc:
        return _canon(nb_b, eb)
    e_min = min(min(acc), eb)
    total = nb_b << (eb - e_min)
    for e, v in acc.items():
        if v:
            total += v << (e - e_min)
    return _canon(total, e_min)


# --------------------------------------------------------------------------- #
# verification
# --------------------------------------------------------------------------- #
def _rand_pair(rng, n, adversarial):
    """Random w, h with signs, zeros, subnormals and a wide exponent range."""
    if adversarial:
        mw = rng.standard_normal(n)
        mh = rng.standard_normal(n)
        ew = rng.integers(-1060, 1000, n)
        eh = rng.integers(-1060, 1000, n)
    else:
        mw = rng.standard_normal(n)
        mh = rng.standard_normal(n)
        ew = rng.integers(-40, 40, n)
        eh = rng.integers(-40, 40, n)
    w = np.ldexp(mw, ew)
    h = np.ldexp(mh, eh)
    # sparse zeros
    w[rng.random(n) < 0.1] = 0.0
    h[rng.random(n) < 0.1] = 0.0
    # force exact subnormals on a few entries
    if n >= 8:
        w[:2] = np.ldexp(rng.standard_normal(2), -1070)
        h[:2] = np.ldexp(rng.standard_normal(2), -1070)
    for a in (w, h):
        bad = ~np.isfinite(a)
        a[bad] = 0.0
    return w, h


def check_random(trials=200, seed=0, results=None):
    rng = np.random.default_rng(seed)
    mism = 0
    frac_checked = 0
    frac_mism = 0
    t_py = t_np = 0.0
    lens = []
    for t in range(trials):
        n = int(rng.integers(1, 400))
        lens.append(n)
        w, h = _rand_pair(rng, n, adversarial=True)
        b = float(np.ldexp(rng.standard_normal(), int(rng.integers(-60, 60))))
        t0 = time.perf_counter()
        ref = exact_dot_py(w, h, b)
        t_py += time.perf_counter() - t0
        t0 = time.perf_counter()
        got = exact_dot_np(w, h, b)
        t_np += time.perf_counter() - t0
        if ref != got:
            mism += 1
        if t < 20:  # Fraction cross-check on a sample
            want = Fraction(b) + sum(Fraction(float(w[i])) * Fraction(float(h[i]))
                                     for i in range(n))
            have = Fraction(got[0]) * Fraction(2) ** got[1]
            frac_checked += 1
            if want != have:
                frac_mism += 1
    print(f"[random] {trials} adversarial rows | np-vs-py mismatches {mism} "
          f"| Fraction checked {frac_checked}, mismatches {frac_mism}")
    print(f"[random] exact_dot_py {t_py:.3f} s | exact_dot_np {t_np:.3f} s "
          f"| speedup {t_py / t_np:.1f}x")
    assert mism == 0 and frac_mism == 0, "exactness check failed"

    # force the chunked path: every term lands in one bucket (max count > 511)
    w = np.ldexp(rng.standard_normal(600), 3)
    h = np.ldexp(rng.standard_normal(600), 5)
    ref = exact_dot_py(w, h, 0.1)
    got = exact_dot_np(w, h, 0.1)
    print(f"[random] single-bucket 600 terms (chunked path) | equal {ref == got}")
    assert ref == got, "chunked path mismatch"

    if results is not None:
        results["random"] = dict(trials=trials, mismatches=mism,
                                 frac_checked=frac_checked, frac_mismatches=frac_mism,
                                 t_py=t_py, t_np=t_np,
                                 terms=int(np.sum(lens)),
                                 chunked_path_equal=bool(ref == got))


def check_real(top_k=64, n_random=100, seed=0, results=None):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import real_model_kulisch as rmk

    t0 = time.perf_counter()
    h, W, b, logits = rmk.head()
    load = time.perf_counter() - t0
    V, H = W.shape
    hdec = [rmk.decompose(x) for x in h]

    rng = np.random.default_rng(seed)
    top = [int(x) for x in np.argsort(-logits)[:top_k]]
    rest = np.setdiff1d(np.arange(V), np.array(top))
    rand = [int(x) for x in rng.choice(rest, n_random, replace=False)]
    subset = top + rand
    n = len(subset)

    t0 = time.perf_counter()
    ref = [exact_dot_py(W[j], h, b[j]) for j in subset]
    dt_py = time.perf_counter() - t0

    # warm up, then time
    exact_dot_np(W[subset[0]], h, b[subset[0]])
    t0 = time.perf_counter()
    got = [exact_dot_np(W[j], h, b[j]) for j in subset]
    dt_np = time.perf_counter() - t0

    mism = sum(1 for a, c in zip(ref, got) if a != c)

    # bit-for-bit against the M9 big-int exact_score, as exact rational values
    mism_m9 = 0
    for k, j in enumerate(subset):
        s = rmk.exact_score(W[j], b[j], hdec)
        if Fraction(s[0]) * Fraction(2) ** s[1] != Fraction(got[k][0]) * Fraction(2) ** got[k][1]:
            mism_m9 += 1

    # exact argmax of the subset, both ways (first-max tie rule)
    win_py = win_np = 0
    for k in range(1, n):
        if rmk.le(ref[win_py], ref[k]):
            win_py = k
        if rmk.le(got[win_np], got[k]):
            win_np = k

    print(f"\n[real] Qwen2.5-0.5B head | V {V} H {H} | load {load:.1f} s "
          f"| float argmax {int(np.argmax(logits))}")
    print(f"[real] subset {n} tokens (top {top_k} + {n_random} random)")
    print(f"[real] exact_dot_py {dt_py:.3f} s -> {n / dt_py:.0f} tokens/s "
          f"| extrapolated full vocab {V / (n / dt_py):.0f} s")
    print(f"[real] exact_dot_np {dt_np:.3f} s -> {n / dt_np:.0f} tokens/s "
          f"| extrapolated full vocab {V / (n / dt_np):.0f} s")
    print(f"[real] speedup {dt_py / dt_np:.1f}x")
    print(f"[real] np-vs-py mismatches {mism} | np-vs-M9-exact_score mismatches {mism_m9}")
    print(f"[real] subset exact argmax py {subset[win_py]} | np {subset[win_np]} "
          f"| agree {subset[win_py] == subset[win_np]}")
    assert mism == 0 and mism_m9 == 0, "real-model exactness check failed"

    if results is not None:
        results["real"] = dict(V=int(V), H=int(H), load_s=load, subset=n,
                               dt_py=dt_py, dt_np=dt_np, mismatches=mism,
                               mismatches_m9=mism_m9,
                               argmax_py=subset[win_py], argmax_np=subset[win_np],
                               float_argmax=int(np.argmax(logits)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="also verify on the Qwen2.5-0.5B head")
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--json", help="also write the raw measurements to this JSON file")
    a = ap.parse_args()

    print(f"machine {platform.processor() or platform.machine()} | {platform.system()} "
          f"| python {platform.python_version()} | numpy {np.__version__}")
    results = {"numpy": np.__version__, "python": platform.python_version()}
    check_random(trials=a.trials, results=results)
    if a.real:
        check_real(results=results)
    if a.json:
        import json
        Path(a.json).write_text(json.dumps(results, indent=2))
        print(f"[json] raw measurements written to {a.json}")


if __name__ == "__main__":
    main()
