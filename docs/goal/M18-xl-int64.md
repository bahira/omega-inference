# M18: XL i64 kernels - does the integer SIMD path exist, and what does gcc do with it?

Short answer: **XL itself emits no SIMD for i64.** All three i64 kernels
(dot product, running max, Freivalds projection) come out as plain scalar C
loops, with zero `_mm256` in the generated source. **gcc then vectorizes
them anyway** when `-mavx2` is on: `-fopt-info-vec` reports all three loops
vectorized with 32-byte vectors (V4DI, 4 x i64 per vector). So an i64 XL
kernel gets its speed from gcc's auto-vectorizer, not from XL's matcher.

The measured gains are small and partly inside the noise on this loaded
machine: the `-mavx2` build of the same XL source is consistently faster on
`max` (1.17-2.29x over three runs), flips sign on `dot` (0.49-1.62x), and is
mildly faster on the projection (1.05-1.52x). numpy is still 1.3-4x faster on
dot and max.

Raw data: the runner's `--json` output (three runs, not committed; regenerate
with the command at the end of this page). Machine: Intel Core i7-7660U
(2 cores / 4 threads, 2.5 GHz, 4 MB L3), Windows, gcc 15.2.0 (MinGW-w64),
Python 3.10.4, numpy 2.2.6. The machine was shared and loaded during the runs,
so absolute times are pessimistic and only back-to-back ratios are meaningful.

## Hypothesis (stated before measuring)

Earlier integer table kernels (`margin_table.xl`) got no XL-emitted
intrinsics. Reading `xlc.py` says why, and predicts the same for i64:

- `vtype`, `vload`, `vbin` only know the `f32` and `i32` vector kinds
  (`i64` is not in any of them),
- a reduction or a running max is only accepted when the vector kind is
  exactly `f32` (`vplan`: `v[0] != "f32" -> None`).

So an i64 loop, however simple, should **not** be vectorized by XL - but the
scalar C it emits is ordinary C, and gcc `-O3 -mavx2` should auto-vectorize
it.

## The kernels

`benchmarks/xl/int64_kernel.xl`, N = 2^18 i64 (2 MB per array), C = 128:

| kernel | formula | omega use |
|---|---|---|
| `i64_dot` | `acc += w[i] * x[i]` | integer score / inner product |
| `i64_max` | `if x[i] > m { m = x[i] }` | max pass over integer scores |
| `i64_proj` | `out[a] = sum_j T[a][j] * r[j]` | Freivalds projection of the C x C certificate matrix |

`i64_proj` is a nested loop: the outer loop is not a pattern, and the inner
reduction is over `T[a, j] * r[j]`, an i64 reduction.

## Generated-C evidence

Per exported kernel, `_mm256` present in that function's generated body:

| kernel | XL-emitted AVX2 | why |
|---|---|---|
| `i64_dot` | **no** | i64 vector kind does not exist in `vtype`/`vload`/`vbin` |
| `i64_max` | **no** | running max requires the f32 vector kind |
| `i64_proj` | **no** | same, inside the inner reduction |

The whole generated dot product (identical shape for the others):

```c
XL_EXPORT int64_t xl_i64_dot(int64_t *restrict w, int64_t *restrict x) {
    int64_t acc = 0;
    const size_t _end = (size_t)(262144);
    for (size_t i = (size_t)(0); i < _end; ++i) {
        acc += ((w)[i] * (x)[i]);
    }
    return acc;
}
```

No guard, no `__m256i`, no tail split - XL did not touch the loop.

What gcc then does with that C (`-fopt-info-vec`, `-O3 -mavx2 -mfma`):

```
int64_kernel.c:11:36: optimized: loop vectorized using 32 byte vectors   /* dot */
int64_kernel.c:20:36: optimized: loop vectorized using 32 byte vectors   /* max */
int64_kernel.c:33:40: optimized: loop vectorized using 32 byte vectors   /* proj inner */
int64_kernel.c:30:36: missed: couldn't vectorize loop                    /* proj outer */
int64_kernel.c:34:24: missed: not vectorized: complicated access pattern.
```

The vector mode in `-fopt-info-vec-all` is `V4DI` (4 x i64 = 256 bit): every
loop is vectorized, the outer `proj` loop is not (it is the loop-carried `out[a]`
store around the inner one). Without `-mavx2` gcc reports **0** loops
vectorized and 8 missed, with `not vectorized: no vectype for stmt: _3 = *_2;
scalar_type: int64_t` on each: the SSE2 baseline has no 128-bit i64 vector type
gcc will use here, so it gives up on all three loops.

## Measured

n = 2^18 i64 per array (2 MB each), projection 128 x 128. Four XL/C builds of
the same code:

- **XL -mavx2**: `-O3 -mavx2 -mfma` - gcc auto-vectorizes XL's scalar C to V4DI.
- **XL scalar (gcc autovec)**: `-O3` - same source, SSE only, gcc reports no
  vectorization for these loops.
- **XL scalar (-fno-tree-vectorize)**: `-O3 -fno-tree-vectorize` - truly scalar.
- **C ref (no AVX2)**: the hand-written scalar loop in `int64_driver.c`,
  compiled `-O2 -fno-tree-vectorize` without `-mavx2`.

Best of 3 process runs, each the median of 5 batches (min ms), from one run
of the runner:

| kernel | XL -mavx2 | XL scalar (gcc autovec) | XL scalar novec | C ref (no AVX2) | numpy | pure Python |
|---|---:|---:|---:|---:|---:|---:|
| `dot` | 0.82 | **0.92** | 0.97 | 0.98 | 0.57 | 384 |
| `max` | **0.75** | 0.88 | 1.04 | 0.76 | 0.19 | 20 |
| `proj` | **0.045** | 0.062 | 0.048 | 0.054 | 0.063 | 11.4 |

Across three independent runs of the runner, the `-mavx2` build versus the
plain `-O3` build was:

| kernel | run 1 | run 2 | run 3 |
|---|---:|---:|---:|
| `dot` | 0.49x | 1.12x | 1.62x |
| `max` | 1.61x | 1.17x | 2.29x |
| `proj` | 1.05x | 1.36x | 1.52x |

Only `max` is consistently above 1 across runs (1.17-2.29x, i.e. the AVX2 build
is always the faster one). `dot` flips sign between runs - it is a 2 MB-streaming
reduction and the machine's interference dominates. `proj` (128 x 128, all in
cache) is 1.05-1.5x, mildly positive.

## Did the SIMD path contribute?

- **From XL: no.** XL emitted no intrinsics, so any gain comes from gcc.
- **From gcc: yes, the vectorizer fired** for all three loops when `-mavx2`
  is on, and on `max` the measured gain reproduces (1.2-2.3x). The dot-product
  gain does not reproduce reliably, which is consistent with it being memory
  bound at 2 MB per array on a shared machine; the projection gains are small
  but consistent in sign.

numpy wins clearly on `max` (0.19-0.24 ms against 0.67-0.76 ms). Its kernel is
a tight loop with several accumulators, while gcc's vectorized reduction of
the XL form folds 4 lanes into one accumulator at the end (the exact numpy
instruction sequence was not inspected). On `dot`, numpy's `np.dot`
(0.57-0.62 ms) is ahead of every XL build; whether it dispatches to BLAS was
not checked. On `proj`, XL and numpy are both ~0.05-0.07 ms, within noise of
each other.

## What this means for omega-inference

- i64 is the domain where XL's SIMD backend does **not** apply: the matcher
  knows only f32/i32 vectors, and its reductions only f32. An i64 kernel in XL
  is portable scalar C, nothing more.
- That scalar C is still good enough for gcc to vectorize it to AVX2 i64
  (V4DI) when `-mavx2` is passed - so the practical recipe for an integer XL
  kernel is "write it straight and let gcc do it", not "hope XL emits
  intrinsics".
- The margin: XL's float SIMD path bought 1.65-2.20x over GCC SSE on reductions
  (`M11-xl-float.md`). For i64 there is no such XL margin - the best you get is
  gcc's own auto-vectorization, which you would get from equivalent C too.

## Honest limits

- **No overflow check**: inputs are uniform in [-2^20, 2^20). Products are
  below 2^41 and a 2^18-term dot stays far below 2^63, and the projection's
  C = 128 terms likewise. The driver's parity check is exact (`==`), so any
  wrapping would have shown as a mismatch.
- **The scalar tail is not exercised**: N = 2^18 and C = 128 are multiples of
  the vector width.
- **x86 only**: the NEON branch was not tested (no ARM machine).
- **Synthetic data**: random i64 arrays, not real model scores or certificate
  matrices.
- **Loaded machine**: `dot`'s gain flips between runs; only `max`'s direction
  is stable. The absolute times are 3-10x worse than the chip's nominal
  throughput.
- The `-mavx2` build enables `-mfma`, irrelevant for integers; and gcc's
  vectorizer decision was checked with `-fopt-info-vec`, not by reading the
  assembly.
- What exactly numpy does in each kernel (BLAS dispatch, accumulator count)
  was not inspected.

## Reproduce

```sh
python benchmarks/xl/run_int64_bench.py --xeno-lang <path to a xeno-lang checkout> --json out.json
```

The runner compiles `int64_kernel.xl` with `xlc.py`, reports the per-kernel
`_mm256` check and gcc's `-fopt-info-vec` report, builds the three XL variants
plus the fixed scalar driver, runs them (exact parity first, timing second),
then times numpy and pure Python on the exact same i64 inputs the driver
dumped.
