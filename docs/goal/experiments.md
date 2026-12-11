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

## 4. Exact C kernels on the real trained heads

`learned_head.c` architecture (K=8 experts, V=96 tokens, H=32), exact int64 math.
The lazy kernel certifies the exact argmax of the integer score with sound
per-expert bounds (box + L1 ball, two-sided margin bound); the dense kernel reads
every expert. Bounds are true per (expert, token) ranges over the whole model.

Single row, per-call (`benchmarks/lazy_head_vs_dense.py`):

| model | rows | dense evals | lazy evals | mismatches |
|---|---:|---:|---:|---:|
| char_balanced_entropy | 1024 | 533,664 | 524,352 | 0 |
| char_standard | 1024 | 784,992 | 784,416 | 0 |

Batched, incremental bounds (`benchmarks/lazy_head_batch_bench.py`):

| model | rows | dense evals | lazy evals | dense ms | lazy ms | mismatches |
|---|---:|---:|---:|---:|---:|---:|
| char_balanced_entropy | 1024 | 533,664 | 5,515 | 21.3 | 37.4 | 0 |
| char_standard | 1024 | 784,992 | 8,177 | 21.8 | 32.1 | 0 |

Work saved is **97-99%** of expert evaluations, but wall-clock is **0.6-0.7x**:
the head is small and in memory, so reading a few experts is nearly free and the
bound bookkeeping is not. The skip pays when an expert evaluation is expensive,
not for a tiny local head.

## 5. Real LM head: Qwen2.5-0.5B (cached locally) - `benchmarks/real_model_skip.py`

V=151,936 tokens, H=896 hidden, prompt "The capital of France is".
Integer argmax equals the float argmax (' Paris', token 12095), 0 error.

| bound | margin top-2 | certified? |
|---|---:|---|
| hidden +/-1 step, head split in K=8 shards | 964,256 | no: one slack term exceeds the margin |

The bound is exact but far too loose here: 896 hidden dimensions with int64
weights make a single dimension's worst-case contribution larger than the
margin between the best two tokens. The skip certified 0 of 8 shards. This is
the honest limit: bounded skipping on a full dense LM head needs much tighter
bounds (or a structured sparsity), not a wider box.

## 6. XPv4-style page bounds on the real LM head - `benchmarks/real_model_page_bounds.py`

Same Qwen2.5-0.5B head, 16 prompts. Vocabulary sorted by projection on the mean
weight direction, grouped into pages; each page has an exact integer box `[L,U]`,
centroid `c` and L1 radius `R`, upper bound `max b + min(box, <q,c>+sum |q_d| R)`.
Pages are scanned by decreasing bound and the scan stops when the next bound
cannot beat the best exact score. 0 mismatches for every page size.

| page size | pages | tokens evaluated | fraction of dense |
|---:|---:|---:|---:|
| 32 | 4748 | 2,395,136 | 98.5% |
| 64 | 2374 | 2,396,160 | 98.6% |
| 128 | 1187 | 2,398,208 | 98.7% |
| 256 | 594 | 2,402,304 | 98.8% |

The exact bound prunes almost nothing on a dense random head: the top page
contains thousands of tokens, and its bound is far above the best exact score,
so nearly everything is opened. This reproduces the XPv4 lesson: exact
pruning pays when the data has structure (a planted needle, a sparse index), not
on a fully dense weight matrix.

## 7. XPv4-style k-d tree hierarchy - `benchmarks/real_model_kdtree.py`

Same head and prompts, but the vocabulary is split recursively along the widest
dimension, every node stores its exact integer box, and the traversal is a
bound-driven branch-and-bound (children opened by decreasing upper bound, subtree
abandoned once its bound is below the best exact score). 0 mismatches.

| leaf size | nodes | tokens evaluated | fraction of dense | ms per prompt |
|---:|---:|---:|---:|---:|
| 16 | 32,767 | 2,420,614 | 99.6% | 5,363 |

Worse than flat pages (98.5%) and much slower: on a dense random head the top
subtree still contains almost everything, and the tree adds traversal cost. This
closes the loop: exact bound pruning works when the data is structured (the
trained heads: 97-99% of expert evaluations saved) and does nothing on a dense
matrix, with pages or with a hierarchy.

## Honest verdict

- Exactness holds everywhere (0 mismatches across all runs).
- Pure-Python improvements are solid: adaptive acquisition (-11 to -19% reads)
  and the incremental table (~18x faster).
- The batched C skip cuts 97-99% of expert evaluations on the trained heads,
  but is slower in wall-clock there.
- On a real 0.5B LM head, neither the expert bound nor the XPv4 page bound prunes
  meaningfully. The mechanism is exact and measured, not a speed win there.
- Not measured: a tighter (learned or structured) bound, a batched GPU kernel, or
  a real LLM benchmark with structured/sparse weights. Those are next steps, not claims.


