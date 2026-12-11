# Measured experiments: expert skipping, acquisition ordering, incremental margins

All numbers come from `python benchmarks/experiments_vs_oracle.py` (Windows,
Python 3.10.4, CPython, one machine, 2026-12-11). `oracle_mismatches = 0` means the
new code returned the same winner as the dense brute-force reference on every
instance. Instances are random uniform integers; they are not a model. Timings
vary with machine load; read counts are deterministic.

## 1. Expert skipping (`expert_argmax`)

Baseline = previous behaviour (shared L_inf radius, gate order). "box" = per-expert
`(lo, hi)` bounds + most-threatening-first order. "box+center" adds the ball
bound `<c,q>+|q|*R` with an integer centroid. `evals` = experts actually
evaluated, summed over instances.

| experts K | outputs n | trials | baseline | box | box+center | oracle mismatches |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 5 | 2000 | 9,958 | 9,560 | 9,559 | 0 |

Reading: 4% fewer expert evaluations. The ball bound adds essentially nothing on
uniform data (one evaluation over 2000 instances): with a box-shaped range the
box bound is already almost as tight as the ball. The gain shrinks as the output
dimension grows (measured earlier: 0.1% at n=64, 0% at n=128): with many outputs
the leader is usually ahead by more than the slack, so few experts are evaluated
anyway.

## 2. Adaptive acquisition (`acquire` strategies)

`classes` affine scores, `d` features in `[0, width-1]`, random instances.
`fixed` = identity order (previous behaviour), `impact` = static worst-case swing
order, `greedy` = each read shrinks the tightest margin of the best candidate.

| d | classes | trials | fixed | impact | greedy | greedy vs fixed | oracle mismatches |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 4 | 500 | 3,107 | 2,785 | 2,503 | **-19.4%** | 0 |
| 12 | 8 | 300 | 3,151 | 3,000 | 2,666 | **-15.4%** | 0 |
| 16 | 16 | 300 | 4,381 | 4,324 | 3,904 | **-10.9%** | 0 |
| 23 | 10 | 300 | 6,292 | 6,076 | 5,484 | **-12.8%** | 0 |

Worst case per instance is `d` for all strategies; the gain is in the mean.

## 3. Incremental margin table (wall-clock)

Same read sequence, `d=64`, `classes=32`, 10 random models. Baseline recomputes
every pairwise margin (`O(C^2 d)`) after each read; the incremental path updates
only the changed column (`O(C^2)`).

| path | reads | time | 
|---|---:|---:|
| baseline recompute | 614 | 59,696 ms |
| incremental, fixed order | 614 | 3,316 ms |
| incremental, impact order | 614 | 2,534 ms |
| incremental, greedy order | 577 | 1,868 ms |

**~18x faster for the identical read sequence** (rows 1-2 share 614 reads), plus
6% fewer reads with greedy. A second run gave the same ranking (68.7 s vs 4.3 s,
~16x). This is Python-level speed on one CPU; no claim about compiled kernels.

## Caveats (read before quoting)

- Uniform random instances only. Real models with correlated weights may gain
  more or less; not measured.
- The expert experiment supplies the data-derived box, the best case for the
  bound. A wider true range shrinks the gain.
- `greedy` recomputes the selection each step; it wins on reads and, in these
  measurements, also on time, but for very cheap features `impact` is the safe
  middle ground.
- Exactness is verified against dense oracles on these instances, not proved for
  all inputs. The algorithms are exact by construction (sound integer bounds);
  the tests are the evidence.
