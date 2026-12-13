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

One complete observation per model, median of 3 runs, model caches warmed.
"pure" forces the library's pure-Python table (`core._np = None`); "numpy" is
the library default.

| d | C | verify (pure, ms) | recompute pure (ms) | recompute numpy (ms) | speedup vs pure | speedup vs numpy | theory `d*C/(d+C)` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 32 | 4.697 | 174.490 | 25.944 | **37.1x** | **5.52x** | 21.3 |
| 128 | 64 | 31.649 | 1951.417 | 84.771 | **61.7x** | **2.68x** | 42.7 |
| 256 | 128 | 183.525 | 9863.565 | 462.869 | **53.7x** | **2.52x** | 85.3 |

numpy projection `Ta @ ra` alone, arrays pre-built: 30.4 / 88.9 / 197.7 us.

Reading: against the pure-Python table the verifier wins by roughly the predicted
asymptotic factor (a bit more, because the table's inner loop does more work per
term: a sign branch and two list updates). Against the numpy table the win is
only ~2.5x: `_table` is already vectorized per feature, and verification's
`O(d*C)` score computation is still pure Python, so it now dominates the
`O(C^2)` projection. The asymptotic advantage is in `d`; the constant is in the
backend.

### 4. Argmax certificate path, end to end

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
- **Integer overflow.** The reference verifier uses Python ints, which never
  overflow, and `r` entries are small (`r < q`). A numpy `int64` projection needs
  `|T|max * (q-1) * C < 2^63`: for `d=256, C=128, q=2^16`, `|T| <= 5126` gives
  about `4.3e10`, far below `2^63`. Larger weights or `q` must stay in Python.
- **The end-to-end fast path** is `verify_table` + `_winner(T)`; `m.verify(cert)`
  itself recomputes the full table, so it is the baseline being beaten, not the
  fast path. The natural fit is `acquire`, which already maintains `T` in
  `O(C^2)` per read.
- **Not checked:** adversarial `T` chosen after seeing `r`; partial observations;
  numpy-accelerated score computation (only the projection was timed in numpy);
  other tie rules; `C = 1` (the only table is `[[0]]`, trivially accepted).
