# XL kernels: benchmark

The margin table and `acquire` were ported to XL and measured against the pure
Python and numpy paths of omega-inference 0.2.0, same machine, same session,
same inputs for each pair. Raw data: `benchmarks/xl/results.json` (2 runs, all
entries kept).

## certify (full margin table + winner)

| d | C | pure Python | numpy | XL kernel | XL vs pure | XL vs numpy |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 32 | 66.2 ms | 8.53 ms | **0.162 ms** | **408x** | **53x** |
| 128 | 64 | 1,539 ms | 46.6 ms | **2.536 ms** | **607x** | **18x** |
| 256 | 128 | 4,455 ms | 331 ms | **16.74 ms** | **266x** | **20x** |

## acquire (adaptive reads until certified)

Reads are identical in Python and XL for every row (asserted by the runner), so
this compares only the cost of the same read sequence.

| d | C | strategy | reads | Python | XL | XL vs Python |
|---:|---:|---|---:|---:|---:|---:|
| 64 | 32 | fixed | 62 | 100.8 ms | **3.355 ms** | **30x** |
| 64 | 32 | impact | 61 | 131.2 ms | **2.634 ms** | **50x** |
| 64 | 32 | greedy | 56 | 254.9 ms | **4.351 ms** | **59x** |
| 128 | 64 | fixed | 122 | 1,155 ms | **12.73 ms** | **91x** |
| 128 | 64 | impact | 122 | 1,082 ms | **14.73 ms** | **74x** |
| 128 | 64 | greedy | 113 | 1,175 ms | **19.39 ms** | **61x** |

## Why the numbers move between runs

The machine was loaded (other jobs), and the Python numbers swing by up to 3x
between runs; the XL kernel is far more stable. Run-to-run ranges over the 2
runs (min-max):

| case | XL | Python |
|---|---:|---:|
| certify 64x32 | 0.150 - 0.162 ms | 56 - 66 ms (pure), 5.9 - 8.5 ms (numpy) |
| certify 128x64 | 1.18 - 2.54 ms | 422 - 1,539 ms (pure), 23 - 47 ms (numpy) |
| certify 256x128 | 14.7 - 16.7 ms | 3,606 - 4,455 ms (pure), 95 - 331 ms (numpy) |
| acquire 128x64 fixed | 10.8 - 12.7 ms | 838 - 1,155 ms |

Read the ratios as orders of magnitude, not as precise claims.

## What is compared, and what is verified

- **XL**: `certify_*` / `acquire_*` from `benchmarks/xl/margin_table.xl`,
  compiled with `-O3 -mavx2 -mfma -ffast-math -fopenmp-simd` (the flags XL's own
  benchmark uses), timed over batched repetitions, median of 5 batches.
- **Python**: `AffineModel.certify` / `acquire` on the exact same model and
  observation vector for each case.
- **Correctness before timing**: the XL margin table is compared with a plain C
  reference of the same formula on every shape, and with
  `AffineModel._table`/`certify` bit for bit; `acquire`'s reads and winner are
  compared with the Python `acquire` for all three strategies. Any mismatch
  fails the run (`check_against_python.py`).

## Caveats

- Different languages and call overheads: the Python number includes
  interpreter and object overhead per call, the XL number does not. That is the
  point of the comparison, but it is not a claim that a Python program using XL
  would be 408x faster end to end.
- The XL SIMD pattern matcher does **not** vectorize these kernels (no `_mm256`
  in the generated C): they are integer loops, outside its recognized float
  patterns. GCC auto-vectorizes the emitted C instead. The speedup is "C
  compiler + static shapes", not "XL's SIMD backend".
- i64 only: the same overflow contract as the numpy path. XL has no
  arbitrary-precision integers, so the pure-Python path remains the reference.
- `acquire` in XL has no dictionary and no lazy floor cache: it recomputes the
  floor term inline on each read, and a `[D][C][C]` cache does not fit on the
  stack at d=128, C=64.
- `expert_argmax` and the sampler are not ported (they need callbacks and an
  RNG): see `xl-applicability.md`.

## Reproduce

```sh
python benchmarks/xl/run_xl_bench.py --xeno-lang <path to a xeno-lang checkout> --json out.json
```

The runner compiles the kernels with `xlc.py`, links them with `gcc`, runs the
driver, checks the results against omega-inference, then times the Python paths.
