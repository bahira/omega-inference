# M10: Freivalds verification of the margin table

Status: experiment, not merged into the library.
Script: `benchmarks/freivalds_verify.py` (`python benchmarks/freivalds_verify.py`, JSON on stdout).
All numbers below are from one real run on the development machine; timings on a
shared machine move between runs, so ratios matter more than absolute ms.

## Hypothesis

A claimed margin table `T` of an affine model can be verified in
`O(d*C + C^2)` instead of being recomputed in `O(d*C^2)`, with one-sided error
probability at most `1/q`.

## Setup and derivation

For `AffineModel` with weights `W` (`C x d`), bias `b` (`C`) and a *complete*
observation vector `x` (`d` entries),

```
s[a] = b[a] + sum_i W[a][i] * x_i            # O(d*C)
T[a][j] = s[a] - s[j]                        # exactly AffineModel._table(obs)
```

because with every feature observed `los == his == x_i` in `_table`. So
`T = s 1^T - 1 s^T`, and for any `r`:

```
T r = s (1.r) - 1 (s.r) = s * sum(r) - 1 * (s.r)
```

The verifier `verify_table(model, obs, T, r, q)` checks this identity for
`r` uniform in `[0, q)^C`, plus the structural invariants.

**Error bound.** Let `E = T - (s 1^T - 1 s^T)` be nonzero and pick a row `e`
with `e_k != 0`. Condition on all coordinates of `r` except `r_k`: at most one
value of `r_k` solves `e.r = 0` (the map `t -> e_k * t` is injective on the
integers), so `P(E r = 0) <= 1/q`. No union bound over rows is needed: `E r = 0`
implies `e.r = 0` for that row. This holds for every `q >= 2`, prime or not.

For the corruptions measured below the probability is exact:
a single wrong entry `delta` at `[a][j]` gives `(E r)[a] = delta * r_j`, accepted
iff `r_j = 0`, i.e. exactly `1/q`; a wrong skew pair (`+1` at `[a][j]`, `-1` at
`[j][a]`) is accepted iff `r_a = r_j = 0`, i.e. exactly `1/q^2`.

**Cost.** `s`: `O(d*C)`. `sum(r)` and `s.r`: `O(C)`. `T r`: `O(C^2)`.
Structure: `O(C^2)`. Total `O(d*C + C^2)`.

## Correction: `T 1 == 0` is not an invariant

The brief suggested checking `T 1 == 0`. Row `a` of this `T` sums to
`C*s[a] - sum(s)`, which is zero only when `s` is constant. Measured for
`d in {8, 32, 128}`: all `C` rows are nonzero, and `sum(T[a]) == C*s[a] - sum(s)`
for every row (`true` in the run output). Checking `T 1 == 0` would therefore
reject every true table. The exact invariants are

```
T[a][a] == 0      and      T[a][j] == -T[j][a]     (skew-symmetric)
```

and `structure_ok` checks those (plus shape and integer entries).

## Results

### 1. Completeness: true tables are always accepted

`T = m._table(obs)` for random models, 100 random `r` per row, `q in {2, 65536}`:
`accepted = 100/100` for `(d, C) = (8, 4)`, `(32, 16)`, `(128, 64)` and both `q`.
No false rejections, as expected: for a correct `T` the identity is exact.

### 2. Soundness: corrupted tables (`d=32, C=16`, 1000 random `r` per row)

`one entry +1` breaks skew-symmetry, so the structural check alone rejects it;
the projection column is the probabilistic check alone.

| corruption | q | structural reject | predicted projection reject | measured projection reject | measured full reject |
|---|---:|---:|---:|---:|---:|
| one entry +1 | 2 | yes | 0.5 | 0.508 | 1.0 |
| one entry +1 | 3 | yes | 0.6667 | 0.662 | 1.0 |
| one entry +1 | 65536 | yes | 1.0 | 1.0 | 1.0 |
| skew pair ±1 | 2 | no | 0.75 | 0.764 | 0.764 |
| skew pair ±1 | 3 | no | 0.8889 | 0.882 | 0.882 |
| skew pair ±1 | 65536 | no | 1.0 | 1.0 | 1.0 |

Measured rates agree with the prediction within binomial noise
(standard deviation at most `sqrt(p(1-p)/1000) = 0.016`). At `q = 65536` no
wrong table was accepted in 1000 trials.

### 3. Cost: verification vs full recomputation

One complete observation per model, model caches warmed. Each sample is the mean
of 20 calls (5 for the numpy recompute, 1 for the pure recompute); the reported
value is the median of 3 samples. "pure" forces the library's pure-Python table
(`core._np = None`); "numpy" is the library default. `verify + np s` is
`verify_table(..., use_numpy=True)`: the same check with `s` computed by an int64
`W @ x` (the exact Python path stays the default and the fallback).

| d | C | verify pure (ms) | verify + np s (ms) | recompute pure (ms) | recompute numpy (ms) | v+np vs pure | v+np vs numpy | theory `d*C/(d+C)` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 32 | 7.319 | 6.784 | 275.977 | 18.015 | **40.7x** | **2.66x** | 21.3 |
| 128 | 64 | 15.092 | 10.220 | 738.036 | 56.067 | **72.2x** | **5.49x** | 42.7 |
| 256 | 128 | 81.697 | 62.649 | 14194.410 | 372.133 | **226.6x** | **5.94x** | 85.3 |

Pure verifier alone, for comparison: 37.7x / 2.46x, 48.9x / 3.72x and 173.7x /
4.56x against the pure and numpy recompute. The score call in isolation,
`2.650 -> 1.497`, `8.119 -> 5.547`, `35.191 -> 25.722` ms (pure -> numpy,
1.77x / 1.46x / 1.37x here; 1.2x-3.6x across runs). numpy projection `Ta @ ra`
alone, arrays pre-built: 16.0 / 34.9 / 121.4 us.

Reading: against the pure-Python table the verifier wins by roughly the predicted
asymptotic factor (a bit more, because the table's inner loop does more work per
term: a sign branch and two list updates). Against the numpy table it wins by
2.7x-5.9x. The numpy score path is a modest further win (1.08x-1.48x inside the
verifier here): it is faster than the Python loop, but converting `W` to an int64
array costs `O(d*C)` on every call and eats most of it (with prebuilt arrays the
matmul is microseconds). The asymptotic advantage is in `d`; the constant is in
the backend and in that conversion. Absolute timings on this shared machine swing
several-fold between runs; ratios are the stable quantity.

### 4. Multi-round: `q^-k` failure probability

`k` independent projections are accepted for a wrong table only if every one of them
passes; the rounds are independent given the table, so `P(accept) = q^-k`. 2000 trials per
cell, one wrong entry (`T[3][7] += 1`), `d=32, C=16`:

| q | k | predicted accept | measured accept |
|---:|---:|---:|---:|
| 2 | 1 | 0.5 | 0.507 |
| 2 | 2 | 0.25 | 0.2465 |
| 2 | 4 | 0.0625 | 0.0665 |
| 3 | 1 | 0.3333 | 0.3465 |
| 3 | 2 | 0.1111 | 0.114 |
| 3 | 4 | 0.0123 | 0.013 |

The measured rates match `q^-k` within sampling noise (2000 trials, so ~±0.01 at 0.06).
With `q=2^16`, `k=8` rounds give a `2^-128` failure bound.

Cost at `d=128, C=64, q=2^16, k=8`: the pure-Python rounds took 56 ms in one run and 88 ms
in another, against a recompute of 50 ms and 110 ms - i.e. *no stable advantage in pure
Python*, the machine load decides. With the numpy projection (`Ta @ r`, arrays prebuilt)
the same 8 rounds cost **0.73-0.87 ms**, ~60-130x less than the recompute. So multi-round
is free in practice only on the numpy path.

### 5. Argmax certificate path, end to end

| d | C | winner from T | winner from `certify` | first argmax of s | `m.verify(cert)` | corrupted T with other winner | those certs rejected |
|---:|---:|---:|---:|---|---:|---:|
| 32 | 16 | 6 | 6 | true | true | 2 | 2 |
| 128 | 64 | 35 | 35 | true | true | 2 | 2 |

`_winner(T)` equals the lowest-index argmax of `s` (the fixed tie rule),
`m.certify(obs)` returns the same winner, and `m.verify(cert)` accepts the
certificate built from `T`. Flipping row and column `j` (which keeps `T` skew and
corresponds to negating `s[j]`) changes the winner for 2 of `C` values; every such
certificate is rejected by `m.verify`.

## Limits (honest)

- **Probabilistic, one-sided.** A wrong table is accepted with probability at
  most `1/q` (never a false reject). `q = 2^16` gives `1.5e-5` per draw; `k`
  independent draws give `q^-k`. It is not a proof. `r` must be **unpredictable
  to whoever produced T**: a prover who sees `r` first can choose `E = u v^T`
  with `v.r = 0` and pass. In this experiment T is corrupted independently of r.
- **What it proves.** Only that the claimed `T` is the table of *this* model at
  *this* observation. It says nothing about the model's validity, and it does
  not cover partial observations: with unobserved features `T[a][j]` uses
  `lower[i]` or `upper[i]` depending on the sign of `W[a][i] - W[j][i]`, so `T`
  is not `s 1^T - 1 s^T` for a single `s` (the verifier raises `ValueError`).
- **Structural checks are incomplete.** Zero diagonal plus skew-symmetry does
  not make a matrix a margin table; the projection is what catches the rest
  (with probability `>= 1 - 1/q`).
- **Integer overflow.** The reference path uses Python ints, which never
  overflow, and `r` entries are small (`r < q`). The optional numpy score path
  only runs when `d*max|W|*max|x| + max|b| < 2^62` (checked from int64
  reductions) and otherwise falls back to Python; the guard is conservative, so
  it can decline a case that would not actually overflow. A numpy `int64`
  projection needs `|T|max * (q-1) * C < 2^63`: for `d=256, C=128, q=2^16`,
  `|T| <= 5126` gives about `4.3e10`, far below `2^63`. Larger weights or `q`
  must stay in Python.
- **The end-to-end fast path** is `verify_table` + `_winner(T)`; `m.verify(cert)`
  itself recomputes the full table, so it is the baseline being beaten, not the
  fast path. The natural fit is `acquire`, which already maintains `T` in
  `O(C^2)` per read.
- **Not checked:** adversarial `T` chosen after seeing `r`; partial observations;
  other tie rules; `C = 1` (the only table is `[[0]]`, trivially accepted);
  caching the int64 `W` array between calls (the conversion is paid every call).
