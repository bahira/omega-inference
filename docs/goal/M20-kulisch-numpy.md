# M20 - Kulisch dot product in numpy int64 exponent buckets

`benchmarks/kulisch_numpy.py` (this milestone's artifact).

## Hypothesis

The exact (Kulisch) dot product of float64 values can be made much faster than the
per-term Python big-int accumulator of M9 by doing the mantissa arithmetic in numpy
`int64`, bucketing terms by exponent, and combining the buckets with Python ints
only at the end - while staying **bit-exact**.

M9 (`benchmarks/real_model_kulisch.py`) accumulates `{exponent: big int}` with one
big-int multiply per term and reaches ~62-102 tokens/s on the Qwen2.5-0.5B head
(896-dim rows), i.e. ~41 min for the full vocabulary. The bottleneck is the Python
loop with a big-int multiply and a dict update per term. Numpy can multiply whole
vectors at once; the only obstacle is that a product of two 53-bit mantissas needs
up to 106 bits and does not fit in `int64`.

## Derivation

### Exact dyadics

Every float64 `x` is `x = m * 2^e` with `m` an integer, `|m| < 2^53`. `np.frexp`
gives `x = frac * 2^exp` with `frac` in `[0.5, 1)`, and `frac` has at most 53
significant bits, so `m = frac * 2^53` is an exact integer (`np.ldexp(frac, 53)`)
and `e = exp - 53`. No rounding happens in this step. For the dot product

```
s_j = b_j + sum_i W[j,i] * h[i]
```

each term is `m_W * m_h * 2^(e_W + e_h)`, so the exact sum is obtained by
accumulating `m_W * m_h` into the bucket `e = e_W + e_h` and normalizing once.

### Splitting the mantissa product

A 53-bit mantissa splits into two 27-bit limbs, `m = hi*2^27 + lo` with
`lo = m & (2^27-1)` in `[0, 2^27)` and `hi = m >> 27` in `[-2^26, 2^26)`. Then

```
m_W * m_h = L2*2^54 + L1*2^27 + L0
L2 = hi_W*hi_h            |L2| < 2^52
L1 = hi_W*lo_h + lo_W*hi_h  |L1| < 2^54
L0 = lo_W*lo_h            |L0| < 2^54
```

Each limb product fits comfortably in `int64`, and the identity holds for
negative mantissas too (the floor decomposition `m = (m>>27)*2^27 + (m & mask)`
is exact in two's-complement arithmetic).

### Overflow bound and chunking

For a bucket, the int64 accumulator sums the limb products over all terms in that
bucket. With `H` terms in one bucket the worst case is `H * 2^54`. `int64` holds
up to `2^63 - 1`, so a chunk of `CHUNK` terms is safe iff

```
CHUNK * 2^54 < 2^63   <=>   CHUNK < 2^9 = 512.
```

The implementation uses `CHUNK = 256`, i.e. `256 * 2^54 = 2^62 < 2^63`: at most
half the int64 range, so even a bucket that receives every term of the chunk
cannot overflow. `|L2| < 2^52` is far below this bound.

### Why chunking is exact

Addition of integers is associative and exact as long as no intermediate sum
leaves the int64 range, which the bound above guarantees. For each chunk and each
bucket, the three int64 limb sums `S0, S1, S2` satisfy

```
sum_terms (m_W * m_h) = S2*2^54 + S1*2^27 + S0
```

exactly (the identity is linear, and `S2*2^54 + S1*2^27 + S0` is evaluated as a
Python int, so overlapping carries between limbs are handled without loss). Each
chunk's contribution is added to the Python-int dict `acc[e]`, and the final
normalization

```
e_min = min(acc);  total = sum_e acc[e] << (e - e_min)
```

is again exact - Python ints are unbounded. Hence the result is the exact dyadic
value; there is no epsilon anywhere.

## Method

- Reference `exact_dot_py`: the M9 scheme - `as_integer_ratio` per term, one
  big-int multiply, one dict update.
- Fast `exact_dot_np`: `frexp/ldexp` mantissas, 27-bit limb split, int64 bucket
  sums in chunks of 256, Python-int fold.
- Both return a canonical dyadic `(num, e)` with common factors of 2 stripped, so
  two equal values compare as equal tuples regardless of representation.
- Random exactness: 200 adversarial rows (random length 1-400, signs, sparse
  zeros, exact subnormals, exponents in `[-1060, 1000]`), `exact_dot_np` vs
  `exact_dot_py` on every row; a `fractions.Fraction` sum on the first 20 rows.
- Real head: `Qwen/Qwen2.5-0.5B` (cached, `local_files_only=True`), prompt
  `"The capital of France is"`, `h` (H = 896) and the LM head `W` (V = 151936);
  164 tokens = top 64 by float logit + 100 random. For each token the numpy exact
  score is compared with `exact_dot_py` and with M9's `exact_score`, as exact
  rational values.
- Speed: wall time of the 164 exact scores for both implementations on the same
  machine, extrapolated to the full vocabulary - then the full scan itself, all V
  tokens with `exact_dot_np` and an exact dyadic comparison for the argmax
  (script kept outside the repo, at `%TEMP%\opencode\kulisch_full_np.py`).

Reproduce:

```
python benchmarks/kulisch_numpy.py
python benchmarks/kulisch_numpy.py --real
```

## Measured (this machine)

Machine: Intel64 Family 6 Model 142, Windows, Python 3.10.4, numpy 2.2.6,
torch 2.9.1+cpu, transformers 5.15.0. CPU only, and **many other jobs were running
on the same machine** (several python benchmarks, model loads), so absolute
timings varied by a factor of several between runs; the py/np ratio below comes
from one single run on the same load.

Random exactness (200 rows, 40195 terms total):

| quantity | value |
|---|---|
| np-vs-py mismatches | 0 / 200 |
| Fraction cross-check | 20 rows, 0 mismatches |
| forced chunked path (600 terms, one bucket) | equal |
| exact_dot_py | 1.531 s |
| exact_dot_np | 1.408 s |

Real head (Qwen2.5-0.5B, V = 151936, H = 896, 164 tokens = top 64 + 100 random):

| quantity | exact_dot_py | exact_dot_np |
|---|---|---|
| time for 164 tokens | 1.753 s | 0.328 s |
| tokens/s | 94 | 500 |
| extrapolated full vocabulary | 1624 s (~27 min) | 304 s (~5 min) |
| **full vocabulary (run)** | 2133 s (M9) | **449.6 s, 338 tokens/s** |

| check | value |
|---|---|
| np-vs-py mismatches | 0 / 164 |
| np-vs-M9 `exact_score` mismatches | 0 / 164 |
| subset exact argmax (py / np / float) | 12095 / 12095 / 12095 |
| full-vocabulary exact argmax (np) | **12095 = float argmax** |
| full-vocabulary np-vs-py agreement | 21 / 21 (winner + 20 random) |

Reading: the numpy bucket accumulator is **5.3x** faster than the Python big-int
accumulator on the 896-dim head, with bit-identical exact scores (0 mismatches
against both the reference and M9's independent implementation). On short random
rows (average 200 terms) there is no gain - numpy's fixed per-call overhead is
of the same order as the whole Python loop - so the win is specific to the long
rows that matter here. The full-vocabulary exact scan drops from ~27 min to
~5 min by extrapolation - and when run, it took **449.6 s (338 tokens/s)** for all
151,936 tokens, with the exact argmax 12095 equal to the float argmax (and 21/21
agreement with the Python big-int reference on the winner plus 20 random tokens).
Its first run reported a wrong argmax (894): the script compared the dyadic
`(numerator, exponent)` pairs lexicographically instead of aligning exponents. The
bug was in the comparison, not in `exact_dot_np`; with an exact comparison the
result matches.

## Honest limits

- **Loaded machine.** Timings are wall-clock on a shared CPU; absolute tokens/s
  move with machine load. Only the ratio on the same run is meaningful.
- **Same `h`.** Exactness is over the float64 values the model produced; the
  float32 forward pass that computed `h` is unchanged. A different prompt or `h`
  changes the answer.
- **The full scan is now run, not just extrapolated.** `449.6 s` on the loaded
  machine, exact argmax 12095 = float argmax; the extrapolation (~5 min) was close.
  The exactness comparison covers the 21 cross-checked tokens (the scan itself
  covers all V with `exact_dot_np`).
- **Speed of the reference.** `exact_dot_py` is the M9 algorithm measured in this
  script; M9's own run reported ~62-102 tokens/s under different load.
- **Exponent span.** The bucket array has one slot per distinct exponent value in
  a row; for pathological spans (thousands of bits, subnormals) the arrays are
  larger but still exact. The int64 chunk bound does not depend on the span.
- 0.5B head; cost is linear in V for fixed H.
