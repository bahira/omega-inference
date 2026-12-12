# XL margin-table kernel: benchmark

The XL port of `AffineModel.certify` (margin table + winner) was measured
against the pure-Python and numpy paths of omega-inference 0.2.0, same machine,
same session, same shapes. Raw data: `benchmarks/xl/results.json` (3 runs, all
entries kept).

## Results (median of 3 runs per cell)

| d | C | pure Python `certify` | numpy `certify` | XL kernel | XL vs pure | XL vs numpy |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 32 | 99.11 ms | 7.90 ms | **0.106 ms** | **936x** | **75x** |
| 128 | 64 | 419.27 ms | 23.25 ms | **1.015 ms** | **413x** | **23x** |
| 256 | 128 | 3,638.10 ms | 114.20 ms | **13.263 ms** | **274x** | **8.6x** |

Run-to-run ranges on this loaded machine (min-max over the 3 runs):

| d | C | XL kernel | pure Python | numpy |
|---:|---:|---:|---:|---:|
| 64 | 32 | 0.096 - 0.128 ms | 94.4 - 109.9 ms | 7.4 - 16.9 ms |
| 128 | 64 | 0.728 - 1.099 ms | 296 - 959 ms | 19.7 - 29.3 ms |
| 256 | 128 | 6.83 - 23.47 ms | 2,616 - 6,543 ms | 106 - 280 ms |

The XL kernel is the most stable of the three (a compiled loop); the Python
numbers swing by up to 3x depending on what else runs on the machine. Read the
ratios as orders of magnitude, not as precise claims.

## What is compared

- **XL**: `xl_certify_<D>_<C>` from `benchmarks/xl/margin_table.xl`, compiled
  with `-O3 -mavx2 -mfma -ffast-math -fopenmp-simd` (the flags XL's own benchmark
  uses), timed over batched repetitions, median of 5 batches.
- **Python**: `AffineModel.certify(obs)` on the same shapes, pure path (numpy
  disabled) and numpy path. The Python inputs use the same distributions
  (`W` in [-5, 5], `b` in [-3, 3], bounds [0, 2], about half the features
  observed) but its own RNG - this is a workload comparison, not an identical
  input set.
- The XL table and winner are checked against a C reference of the same formula
  **before** timing, on every shape and both winner outcomes; the d=64 case is
  also checked bit for bit against `AffineModel._table` / `certify` by
  `check_against_python.py`.

## Caveats

- Different languages and different call overheads: the Python number includes
  interpreter and object overhead per call, the XL number does not. That is the
  point of the comparison (what the same primitive costs in each), but it is not
  a claim that a Python program using XL would be 936x faster end to end.
- The XL SIMD pattern matcher did **not** vectorize this kernel (no `_mm256` in
  the generated C); GCC auto-vectorizes the emitted C instead. So the speedup is
  "C compiler + static shapes", not "XL's SIMD backend".
- i64 only: the same overflow contract as the numpy path. XL has no
  arbitrary-precision integers.
- Only the batch margin table is ported. `acquire`'s incremental loop,
  `expert_argmax` and the sampler are not (see `xl-applicability.md`).

## Reproduce

```sh
python benchmarks/xl/run_xl_bench.py --xeno-lang <path to a xeno-lang checkout> --json out.json
```

The runner compiles the kernel with `xlc.py`, links it with `gcc`, runs the
driver, checks it against Python, then times the Python paths.
