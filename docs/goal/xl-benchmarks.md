# XL kernels: benchmark

The margin table, `acquire` and the envelope sampler were ported to XL and
measured against omega-inference 0.2.0, same machine, same session, same inputs
for each pair. Raw data: `benchmarks/xl/results.json` (one full run; an earlier
run on a more loaded machine is summarized in the ranges below).

GitHub runner values (`bench-results/xl/run_xl_bench.txt`, authoritative, latest
run): the margin table is **180x / 172x / 165x** faster than pure Python at
d = 64 / 128 / 256 (28x / 13x / 11x numpy), `acquire` is **52-121x**, and the
sampler reaches **19.6M draws/s (173x)**. The absolute times differ from the
local run below; the ordering does not.

## certify (full margin table + winner)

| d | C | pure Python | numpy | XL kernel | XL vs pure | XL vs numpy |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 32 | 79.7 ms | 9.50 ms | **0.194 ms** | **410x** | **49x** |
| 128 | 64 | 676 ms | 29.2 ms | **1.235 ms** | **548x** | **24x** |
| 256 | 128 | 7,254 ms | 185 ms | **18.04 ms** | **402x** | **10x** |

## acquire (adaptive reads until certified)

Reads are identical in Python and XL for every row (asserted by the runner), so
this compares only the cost of the same read sequence.

| d | C | strategy | reads | Python | XL | XL vs Python |
|---:|---:|---|---:|---:|---:|---:|
| 64 | 32 | fixed | 62 | 210 ms | **2.21 ms** | **95x** |
| 64 | 32 | impact | 61 | 221 ms | **1.95 ms** | **114x** |
| 64 | 32 | greedy | 56 | 353 ms | **2.72 ms** | **130x** |
| 128 | 64 | fixed | 122 | 1,279 ms | **16.26 ms** | **79x** |
| 128 | 64 | impact | 122 | 1,537 ms | **13.21 ms** | **116x** |
| 128 | 64 | greedy | 113 | 2,293 ms | **12.27 ms** | **187x** |

## envelope sampler (exact draws, n=64, cap=64, same RNG stream)

| n | Python | XL | XL vs Python |
|---:|---:|---:|---:|
| 64 | 5,410 draws/s | **1.87M draws/s** | **345x** |

All 64 draws return the same index and the same number of weight reads as
`envelope_sample` with a splitmix64 RNG (`check_against_python.py`).


## certified_topk's bookkeeping pass (the real Qwen2.5-0.5B head)

`benchmarks/xl/topk_pass.xl` ports the pass that dominates `certified_topk`'s
time (`docs/goal/M24-topk-real.md`): the split over K shards, the k-th best lower
bound (ties by lowest index) and the exclusion test. Unlike `expert_argmax` it
needs no callback - the boxes come in as plain arrays - so the whole pass is a
pure integer loop.

Input: the exact per-shard boxes of the real head (V = 151936, H = 896, K = 8
shards of 112, one prompt "The capital of France is", no shard done), dumped once
and given to both sides. The XL result is checked against Python before timing:
the k-th best value, its index and the excluded count must be identical.

| k | XL kernel | Python | XL vs Python | excluded tokens |
|---:|---:|---:|---:|---:|
| 1 | 6.7 ms | 3,331 ms | 499x | 151935 |
| 10 | 6.4 ms | 12,528 ms | 1946x | 151925 |
| 100 | 7.2 ms | 4,083 ms | 569x | 151828 |

The Python column swings with the machine load (k = 100 faster than k = 1 is
load, not k), so read the ratio as orders of magnitude, not as one exact factor;
the XL column is 6-16 ms across runs.

Then the whole `certified_topk` loop (same boxes, same shard scores, no centers,
k = 10): **XL 82-315 ms vs Python 4.9-109 s across runs**, with the support (10
tokens) and the number of shard evaluations (8) identical. Read the ratio
carefully: the Python side is the numpy bookkeeping path now (M24), so 60x is
against the fastest Python implementation; against the pure path (94-109 s) it
was 350-580x. As a head-only decode rate the XL loop is 3-12 tok/s against
~0.01-0.2 for Python - and, from `M26-decode-tps.md`, 1.2 tok/s for the dense
integer argmax and 14.1 for the float head on the same kind of loaded machine.

Finally the whole head in one XL kernel (`head_topk_8_151936`: the int32 shard
scores with int64 accumulation, the exact boxes, the loop): **XL 220-320 ms
after interchanging the loops (648-894 ms before) vs Python + numpy 1.46-4.46 s
(up to 6.6x across runs)**, identical support and evaluation count. The
interchange makes the token index outer: each row of `w` is read once,
sequentially, instead of the same 545 MB with a 3584-byte stride eight times,
and the eight independent i64 accumulators let gcc vectorize the i32-to-i64
widening multiply (confirmed in the compile log). Each accumulator sums the
same 112 products in the same order in i64, so the result is bit-identical by
construction. The Python side got 3x faster when `certified_topk` went int64
end to end (`322b98c`), so the XL ratio shrank with it. The remaining time is
still the weight stream (545 MB per call): closer to the memory bound, above
it.

The loop is exact by the same check as the pass: `run_topk_bench.py` runs
`core.certified_topk` on the same boxes and shard scores and asserts the support
set and the evaluation count.

GitHub runner values (`bench-results/xl/topk_bench.txt`, authoritative, latest
run): the pass takes **0.90 ms** against Python's 235-237 ms (257-263x); the full
loop **9.0 ms (111.6 tok/s) against 0.1 s (16x)**; the whole head **97.6 ms
against Python + numpy's 138 ms (1.4x)** - read that last one with its
asymmetry: the XL kernel computes the int32 matvec and the boxes itself, while
the Python column receives the boxes precomputed, so 1.4x understates XL (the
matvec alone is ~60-70 ms in numpy). And in the real greedy generation on the
same runner (`bench-results/xl/generate_xl.txt`), the XL whole certified head
reaches **6.193 tok/s against the dense integer head's 5.192** and the Python
certified head's 4.343 (the float head is 12.428) - the certified decision is
faster than the uncertified integer one, with zero shard evaluations.

This check earned its keep: the first version of the kernel had an inverted
sift-down comparison in the top-k heap - invisible at k = 1, wrong from k = 10 -
and the (v, i, excluded) equality against Python is what caught it.

Honest limits: one prompt, one model, one quantisation, loaded CPU machine; the
kernel computes the split and the exclusion count but not the alive list; k <= 128
(fixed heap); i64 only (same overflow contract as the numpy path). It is still
a research artifact: the Python library is what ships, this is what the pass
would cost natively.

## 128-bit integers: is i64 really a wall? (`margin_table_i128.xl`)



XL has no bigint type, but nothing stops a library from building one from
`i64`/`u64` words, the same move as the Kulisch accumulator in XL's own
`bench/kernels.xl`. `I128 = { hi: i64, lo: u64 }` implements from-i64, add, neg,
exact i64*i64 (32-bit split), and compare; the margin table and the winner are
computed entirely in I128.

| d | C | i64 table | I128 table | cost |
|---:|---:|---:|---:|---:|
| 64 | 32 | 0.194 ms | 1.303 ms | 6.7x slower |

With weights scaled by 2^59 the i64 table overflows (max |T| = 1.20e20, 13.1x above 2^63)
while the I128 table matches the exact Python integers bit for bit (13.1x above 2^63, winner identical). So the limit is the *width of the library*, not the
language: a fixed-width bigint costs ~7x here, and arbitrary precision would be
a variable-width version of the same struct.

## Why the numbers move between runs

The machine is shared, and the Python numbers swing by up to 3x between runs
(the XL kernels are far more stable). Across four runs: `certify` 64x32 was
346x-493x vs pure Python, `acquire` 79x-317x, sampler 241x-345x. Read the ratios as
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
