# XL kernels: benchmark

The margin table, `acquire` and the envelope sampler were ported to XL and
measured against omega-inference 0.2.0, same machine, same session, same inputs
for each pair. Raw data: `benchmarks/xl/results.json` (one full run; an earlier
run on a more loaded machine is summarized in the ranges below).

## certify (full margin table + winner)

| d | C | pure Python | numpy | XL kernel | XL vs pure | XL vs numpy |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 32 | 29.2 ms | 2.53 ms | **0.059 ms** | **493x** | **43x** |
| 128 | 64 | 278 ms | 9.13 ms | **0.531 ms** | **524x** | **17x** |
| 256 | 128 | 1,830 ms | 69.5 ms | **4.22 ms** | **434x** | **16x** |

## acquire (adaptive reads until certified)

Reads are identical in Python and XL for every row (asserted by the runner), so
this compares only the cost of the same read sequence.

| d | C | strategy | reads | Python | XL | XL vs Python |
|---:|---:|---|---:|---:|---:|---:|
| 64 | 32 | fixed | 62 | 57.5 ms | **0.532 ms** | **108x** |
| 64 | 32 | impact | 61 | 66.6 ms | **0.706 ms** | **94x** |
| 64 | 32 | greedy | 56 | 68.5 ms | **0.777 ms** | **88x** |
| 128 | 64 | fixed | 122 | 1,353 ms | **4.27 ms** | **317x** |
| 128 | 64 | impact | 122 | 963 ms | **4.80 ms** | **201x** |
| 128 | 64 | greedy | 113 | 1,260 ms | **5.91 ms** | **213x** |

## envelope sampler (exact draws, n=64, cap=64, same RNG stream)

| n | Python | XL | XL vs Python |
|---:|---:|---:|---:|
| 64 | 19,772 draws/s | **4.75M draws/s** | **241x** |

All 64 draws return the same index and the same number of weight reads as
`envelope_sample` with a splitmix64 RNG (`check_against_python.py`).

## Why the numbers move between runs

The machine is shared, and the Python numbers swing by up to 3x between runs
(the XL kernels are far more stable). Across three runs: `certify` 64x32 was
346x-493x vs pure Python, `acquire` 30x-317x, sampler ~241x. Read the ratios as
orders of magnitude, not as precise claims.

## What is compared, and what is verified

- **XL**: the kernels in `benchmarks/xl/margin_table.xl`, compiled with
  `-O3 -mavx2 -mfma -ffast-math -fopenmp-simd` (the flags XL's own benchmark
  uses), timed over batched repetitions, median of 5 batches.
- **Python**: `AffineModel.certify`, `acquire` and `envelope_sample` on the
  exact same inputs (same model, observation vector, weights and RNG seed).
- **Correctness before timing**: the margin table against a plain C reference
  and bit for bit against `AffineModel._table`/`certify`; `acquire`'s reads and
  winner for all three strategies; the sampler's draws and weight reads. Any
  mismatch fails the run (`check_against_python.py`).

## Caveats

- Different languages and call overheads: the Python number includes
  interpreter and object overhead per call, the XL number does not. That is the
  point of the comparison, but it is not a claim that a Python program using XL
  would be Nx faster end to end.
- The XL SIMD pattern matcher does **not** vectorize these kernels (no `_mm256`
  in the generated C): they are integer loops, outside its recognized float
  patterns. GCC auto-vectorizes the emitted C instead. The speedup is "C
  compiler + static shapes", not "XL's SIMD backend".
- i64 only: the same overflow contract as the numpy path. XL has no
  arbitrary-precision integers, so the pure-Python path remains the reference.
- The sampler kernel takes the weights as an array and counts the reads it
  would do lazily: XL has no closures, so the callback is simulated.
- `expert_argmax` is not ported (it needs expert callbacks): see
  `xl-applicability.md`.

## Reproduce

```sh
python benchmarks/xl/run_xl_bench.py --xeno-lang <path to a xeno-lang checkout> --json out.json
```

The runner compiles the kernels with `xlc.py`, links them with `gcc`, runs the
driver, checks the results against omega-inference, then times the Python paths.
