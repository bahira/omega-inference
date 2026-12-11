# Measured experiments: expert skipping, acquisition ordering, incremental margins, C kernel

All numbers come from the scripts named under each table (Windows, Python 3.10.4,
CPython, one machine, 2026-12-11). `mismatches = 0` means the new code returned
the same winner as the exact dense reference on every instance. Instances are
random integers or the repository's trained heads; timings vary with machine
load, read/evaluation counts are deterministic.

## 1. Pure-Python expert skipping (`expert_argmax`) - `benchmarks/experiments_vs_oracle.py`

Baseline = shared L_inf radius + gate order. "box" = per-expert `(lo, hi)` +
most-threatening-first. "box+center" adds the L1 ball bound.

| K | n | trials | baseline evals | box | box+center | mismatches |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 5 | 2000 | 9,958 | 9,560 | 9,559 | 0 |

4% fewer expert evaluations. The ball bound adds essentially nothing on uniform
data, and the gain shrinks with the output dimension (0.1% at n=64, 0% at n=128).

## 2. Adaptive acquisition (`acquire`) - same script

| d | classes | trials | fixed | impact | greedy | greedy vs fixed | mismatches |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 4 | 500 | 3,107 | 2,785 | 2,503 | **-19.4%** | 0 |
| 12 | 8 | 300 | 3,151 | 3,000 | 2,666 | **-15.4%** | 0 |
| 16 | 16 | 300 | 4,381 | 4,324 | 3,904 | **-10.9%** | 0 |
| 23 | 10 | 300 | 6,292 | 6,076 | 5,484 | **-12.8%** | 0 |

## 3. Incremental margin table - same script

d=64, C=32, 10 models, identical read sequence:

| path | reads | time |
|---|---:|---:|
| recompute every margin | 614 | 59,696 ms |
| incremental table | 614 | 3,316 ms |

**~18x** faster for the same reads; greedy order adds 6% fewer reads.

## 4. Exact C kernel on the real trained heads - `benchmarks/lazy_head_vs_dense.py`

`learned_head.c` architecture (K=8 experts, V=96 tokens, H=32), exact int64 math.
The lazy kernel certifies the exact argmax of the integer score with sound
per-expert bounds; the dense kernel reads every expert. Bounds:
"global" = true range per (expert, token) over the whole model;
"per-row" = derived from the input box `h in [0, 2*256^2]` for that row.

| model | rows | dense evals | global evals | per-row evals | mismatches |
|---|---:|---:|---:|---:|---:|
| char_balanced_entropy | 1024 | 533,664 | 524,352 | 236,832 | 0 |
| char_standard | 1024 | 784,992 | 784,416 | 673,920 | 0 |

Work saved: **55.6%** and **14.2%** fewer expert evaluations with per-row bounds
(1.7% and 0.1% with global bounds). Wall-clock on this machine (Python ctypes per
row, bounds precomputed) is **at parity or slower** for the lazy kernel (~0.95x,
0.25-0.6x), because a Python-loop C call per row is dominated by call and setup
overhead and each certify pass costs O(K*V).

## Honest verdict

- Exactness holds everywhere (0 mismatches across all runs).
- Pure-Python improvements are solid: adaptive acquisition (-11 to -19% reads)
  and the incremental table (~18x faster).
- The C skip is worth it only when an expert evaluation is expensive (it saves
  up to 56% of them); for this small in-memory head on one CPU, the dense kernel
  is as fast or faster.
- Not measured: a real LLM, a batched kernel, or a compiled certify pass. Those
  are the next steps, not claims.
