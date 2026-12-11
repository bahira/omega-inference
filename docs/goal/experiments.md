# Measured experiments: expert skipping and acquisition ordering

All numbers come from `python benchmarks/experiments_vs_oracle.py` (Windows,
Python 3.10.4, one machine, 2026-12-11). `oracle_mismatches = 0` in every table
means the new code returned the same winner as the dense brute-force reference
on every instance. Instances are random uniform integers; they are not a model.

## 1. Expert skipping (`expert_argmax`)

Baseline = previous behaviour (shared L_inf radius, gate order). New = per-expert
boxes `(lo, hi)` taken from the data + most-threatening-first order.
`evals` = number of experts actually evaluated, summed over instances.

| experts K | outputs n | trials | baseline evals | new evals | saved | oracle mismatches |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 5 | 500 | 2,497 | 2,399 | 3.9% | 0 |
| 16 | 32 | 500 | 6,036 | 5,997 | 0.6% | 0 |
| 32 | 64 | 500 | 12,164 | 12,146 | 0.1% | 0 |
| 64 | 128 | 500 | 24,787 | 24,787 | 0% | 0 |

Reading: the gain shrinks as the output dimension grows. With many outputs the
max offset is almost always ahead by more than the bounded slack, so few experts
are evaluated anyway and there is little left to skip. The gain is real but
small with these uniform random boxes.

## 2. Adaptive acquisition (`acquire` strategies)

Same model class: `classes` affine scores, `d` features in `[0, width-1]`,
`trials` random instances. `fixed` = identity order (previous behaviour),
`impact` = static worst-case swing order, `greedy` = choose each read to shrink
the tightest margin of the current best candidate.

| d | classes | trials | fixed reads | impact reads | greedy reads | greedy vs fixed | oracle mismatches |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 4 | 500 | 3,107 | 2,785 | 2,503 | **-19.4%** | 0 |
| 12 | 8 | 300 | 3,151 | 3,000 | 2,666 | **-15.4%** | 0 |
| 16 | 16 | 300 | 4,381 | 4,324 | 3,904 | **-10.9%** | 0 |
| 23 | 10 | 300 | 6,292 | 6,076 | 5,484 | **-12.8%** | 0 |

(`impact` saves 2-10%.) Worst case per instance is `d` for all strategies (when
nothing can be certified early), so the gain is in the mean, not the tail.

## Caveats (read before quoting)

- Uniform random instances only. Real models with correlated weights may
  gain more or less; not measured.
- The expert experiment supplies the *data-derived* box `(lo, hi)`, which is the
  best case for the bound. If the true range is wider, the gain shrinks.
- Wall-clock is not measured here: fewer reads means fewer expert calls, and
  each saved call is worth whatever your expert costs. `greedy` recomputes
  margins each step, so for cheap features the extra Python may cost more than
  it saves; `impact` is the cheap middle ground.
- The exactness claims are verified against dense oracles on these instances,
  not proved for all inputs. The algorithms are exact by construction (sound
  integer bounds), and the tests are the evidence.
