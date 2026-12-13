# M11: XL float kernels - does the SIMD matcher actually fire?

Short answer: **yes, for every loop that is one recognized float pattern, and
no for the one loop that is not.** 5 of the 6 kernels below got an AVX2 body
emitted by XL itself (`_mm256` in the generated C); the softmax `exp` pass did
not. The AVX2 body buys 1.6-2.2x over GCC's own SSE auto-vectorization of the
same loop, 4.7-6.0x over a truly scalar build, and 1.2-4.9x over a scalar C
reference. The store kernels are memory-bound and gain almost nothing.

Raw data: the runner's `--json` output (not committed; regenerate it with the
command at the end of this page). Machine: Intel Core i7-7660U (2 cores / 4
threads, 2.5 GHz, 4 MB L3), Windows, gcc 15.2.0 (MinGW-w64), Python 3.10.4,
numpy 2.2.6. The machine was shared and heavily loaded during the runs, so
absolute times are pessimistic and only the ratios measured back to back are
meaningful.

## Hypothesis (stated before measuring)

The earlier omega XL kernels (`margin_table.xl`, integer table updates) got
**no** XL-emitted intrinsics: the survey's verdict was "the pattern matcher
targets float map/reduction loops". So write exactly such a loop and XL should
vectorize it:

- `acc += f(i)` over `x[i]` / `w[i] * x[i]` -> a vector reduction,
- `if x[i] > m { m = x[i] }` -> a vector running max,
- `out[i] = x[i] * s` / `out[i] += w[i] * x[i]` -> vector stores,
- `acc += exp(x[i] - m)` -> **not** vectorized: `exp` is a libm call and the
  matcher only knows `fabs`, `round` and `clamp` (xlc.py `vexpr`).

## The kernel

`benchmarks/xl/float_kernel.xl`, N = 2^20 f32 (one float per vocabulary entry),
these are the passes of a softmax over a vocabulary and the sums built on it:

| kernel | formula | omega use |
|---|---|---|
| `vmax` | `m = max_i x[i]` | max pass of a numerically stable softmax |
| `vsum` | `sum_i x[i]` | denominator with `x` already exponentiated |
| `vdot` | `sum_i w[i] * x[i]` | expected value / weighted score over candidates |
| `vscale` | `out[i] = x[i] * s` | renormalize probabilities by `1/Z` |
| `vaxpy` | `out[i] += w[i] * x[i]` | accumulate a weighted value |
| `vexp` | `sum_i exp(x[i] - m)` | the real softmax denominator (control) |

Each loop starts at 0 and its whole body is one pattern, which is exactly the
matcher's precondition (`gen_vec_for`).

## What XL generated

Per exported kernel, `_mm256` present in that function's generated body:

| kernel | XL-emitted AVX2 | why |
|---|---|---|
| `vmax` | **yes** | running-max pattern |
| `vsum` | **yes** | float reduction |
| `vdot` | **yes** | float reduction |
| `vscale` | **yes** | vector store (4x unrolled) |
| `vaxpy` | **yes** | vector accumulate store (4x unrolled) |
| `vexp` | no | `exp` is a call outside the whitelist |

The reduction (`xl_vdot`, generated; `acc += w[i] * x[i]`):

```c
__m256 _vacc_4 = _mm256_set1_ps(0);
const size_t _vn_4 = _end_2 & ~(size_t)7;
for (; i < _vn_4; i += 8) {
    _vacc_4 = _mm256_add_ps(_vacc_4, _mm256_mul_ps(_mm256_loadu_ps((w) + i), _mm256_loadu_ps((x) + i)));
}
float _lane_4[8];
_mm256_storeu_ps(_lane_4, _vacc_4);
acc += _lane_4[0]; ... acc += _lane_4[7];
for (; i < _end_2; ++i) { acc += ((w)[i] * (x)[i]); }
```

The running max (`xl_vmax`):

```c
__m256 _vacc = _mm256_set1_ps(-INFINITY);
for (; i < _vn; i += 8) {
    _vacc = _mm256_max_ps(_mm256_loadu_ps((x) + i), _vacc);
}
```

The store loop (`xl_vscale`) is unrolled four vectors wide:

```c
for (; i < _vns; i += 32) {
    _mm256_storeu_ps((out) + i, _mm256_mul_ps(_mm256_loadu_ps((x) + i), _mm256_set1_ps(s)));
    _mm256_storeu_ps(((out) + (8)) + i, _mm256_mul_ps(_mm256_loadu_ps(((x) + (8)) + i), _mm256_set1_ps(s)));
    ...  /* +16, +24 */
}
```

And the control, `xl_vexp` - no guard, no intrinsics, plain scalar C:

```c
for (size_t i = (size_t)(0); i < _end_5; ++i) {
    acc += expf(((x)[i] - m));
}
```

## Measured

n = 2^20 f32 per array (4 MB each). Four XL/C builds of the same code:

- **XL -mavx2**: `-O3 -ffast-math -mavx2 -mfma` - the XL AVX2 body runs.
- **XL scalar (gcc autovec)**: `-O3 -ffast-math` - XL's scalar fallback, which
  GCC then auto-vectorizes with SSE (4 lanes).
- **XL scalar (-fno-tree-vectorize)**: same, with GCC's vectorizer off - the
  truly scalar XL loop.
- **C ref (no AVX2)**: a hand-written scalar loop in `float_driver.c`, compiled
  without `-mavx2` and with `-fno-tree-vectorize`.

Best of 3 process runs, each the median of 5 batches (min ms; longer bars were
run between interference spikes):

| kernel | XL -mavx2 | XL scalar (gcc autovec) | XL scalar novec | C ref (no AVX2) | numpy | pure Python |
|---|---:|---:|---:|---:|---:|---:|
| `vmax` | 1.05 | 1.74 | 6.23 | 5.15 | **0.62** | 174 |
| `vsum` | 1.20 | 1.99 | 5.59 | 5.76 | 1.84 | 25 |
| `vdot` | 1.30 | 2.85 | 7.84 | 6.07 | **0.88** | 1474 |
| `vscale` | 2.62 | 2.57 | 3.88 | 4.19 | 4.62 | 937 |
| `vaxpy` | 4.49 | **3.23** | 13.97 | 5.53 | 8.83 | 2192 |
| `vexp` | 53.7 | 77.4 | 90.1 | 55.5 | 20.1 | 2800 |

Speedup of the XL AVX2 body:

| kernel | vs XL scalar | vs XL novec | vs C ref | vs numpy | vs pure Python |
|---|---:|---:|---:|---:|---:|
| `vmax` | 1.65x | 5.91x | 4.88x | 0.59x | 165x |
| `vsum` | 1.66x | 4.66x | 4.80x | 1.54x | 21x |
| `vdot` | 2.20x | 6.04x | 4.67x | 0.68x | 1136x |
| `vscale` | 0.98x | 1.48x | 1.60x | 1.76x | 357x |
| `vaxpy` | 0.72x | 3.11x | 1.23x | 1.97x | 488x |
| `vexp` | 1.44x | 1.68x | 1.03x | 0.38x | 52x |

## Did the SIMD path contribute?

**Yes for the reductions, no for the stores.** Comparing the *same source* built
with and without `-mavx2` (the only difference is which `#if` branch runs):

- Reductions (`vmax`, `vsum`, `vdot`): the XL AVX2 body is 1.65-2.20x faster
  than GCC's SSE auto-vectorization and 4.7-6.0x faster than the scalar loop.
  The gain is 8 lanes instead of 4, plus the horizontal fold of the XL form.
- Store kernels (`vscale`, `vaxpy`): within noise of the gcc-autovec build
  (0.98x, 0.72x). At 12 MB of traffic per call these are memory-bound, and
  `vaxpy` is *slower* with the XL AVX2 body than with GCC's simple SSE loop
  (0.72x, reproduced across runs). A plausible cause is that XL unrolls the
  read-modify-write store 4x (four interleaved load/mul/add/store streams),
  which does not stream better here - hypothesis, not proven.
- `vexp` is the control: its code is identical in every build (XL does not
  vectorize it), so its 1.44x "speedup" over the scalar column is measurement
  noise, not SIMD.

numpy wins on `vmax` and `vdot` (0.6-0.7x of numpy's time): its reductions use
multiple accumulators, while XL's generated reduction keeps a **single**
`_vacc`, so the add chain is latency-bound. XL wins on `vsum`, `vscale` and
`vaxpy`. Pure Python is 21-1136x slower, an order of magnitude only.

## What this means for omega-inference

- The float domain is where XL's SIMD backend applies. A kernel written as one
  pattern per loop gets real intrinsics; the integer table kernel of the
  earlier benchmark does not, and that is a property of the pattern matcher,
  not of the language.
- The stable softmax **denominator** is only partly covered: `vmax` (1.05 ms) +
  `vsum` (1.20 ms) vectorize, but the `exp` pass (53.7 ms) is 24x the rest and
  stays scalar. If the exp pass matters, XL is not the tool for it (or one
  writes a polynomial exp out of `+ - * /`, which the matcher would accept).

## Honest limits

- **Fast-math reordering**: the sums differ from the sequential ones in the
  last digits. `vdot` = -276.197632 (AVX2), -276.204651 (gcc autovec),
  -276.199341 (no vectorize): ~6e-6 relative. `vmax`, `vsum` and `vexp` agreed
  bit for bit across the three builds in this run. The parity check in the
  driver accepts 1e-4 relative error for the reductions and requires the
  stored arrays to match elementwise; every kernel passed.
- **The scalar tail is not exercised**: N = 2^20 is a multiple of 8 (and of
  32), so the tail loops that XL emits for exactness never ran.
- **x86 only**: the NEON branch was not tested (the machine has no ARM).
- **Synthetic data**: uniform f32 in [-1, 1), not real model logits or weights;
  2^20 is a plausible vocabulary size but the real workload's array sizes and
  access patterns differ.
- **Loaded machine**: absolute times are 5-10x worse than the chip's nominal
  throughput; the min-of-runs minimizes interference but does not remove it.
  Even the identical `vexp` code varies by 1.5x between builds.
- gcc may contract `mul`+`add` into FMA in the AVX2 build (`-mfma`,
  `-ffp-contract=fast` default); this was not inspected in the assembly.
- Whether the 4x unroll is what makes `vaxpy` slower was not investigated.

## Reproduce

```sh
python benchmarks/xl/run_float_bench.py --xeno-lang <path to a xeno-lang checkout> --json out.json
```

The runner compiles `float_kernel.xl` with `xlc.py`, reports the per-kernel
`_mm256` check, builds the three XL variants plus the fixed scalar driver, runs
them (parity first, timing second), then times numpy and pure Python on the
exact same f32 inputs the driver dumped.
