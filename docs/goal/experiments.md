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

## 8. Embedded use case: exact sampling with the head on flash - `examples/on_device_exact_sampling.py`

Qwen2.5-0.5B head (V=151,936, H=896) written to one memory-mapped file and read
page by page (page of 128 tokens). Two-level envelope: page bounds from the exact
integer page boxes, one page opened, then the token drawn from that page's exact
weights. The hidden state is known to +/-1 integer step, so the box is provable.
Exactness checked on the top-256 support over 5000 draws against the exact law.

| path | p50 | p95 | pages read per draw |
|---|---:|---:|---:|
| dense: every logit, whole head read | 613.9 ms | 1,076.7 ms | - |
| lazy: page hierarchy | 2.8 ms | 7.3 ms | 1.0 |

**~220x faster at p50, with the exact same law** (max |empirical - exact| 0.0029
dense, 0.0025 lazy, i.e. sampling noise at N=5000). This is where exact laziness
pays: sampling needs a tight *envelope* (sum hi / sum w ~ 1), not a tight bound
around the maximum, so the dense random head that defeats argmax pruning is fine
here. The dense baseline must read the whole head and do one int64 matmul per
draw; the lazy path reads one page.

Caveats: the OS page cache is warm after the first pass, so this measures
flash-backed access with cache hits, not cold I/O (the gap only grows when
colder). Bytes read per draw are deterministic: dense 545 MB, lazy one page
(0.9 MB). An unbuffered cold read was attempted but the read hung on this
machine, so no cold number is reported rather than a guessed one. The dense
float32 BLAS shortcut would be faster than the int64 dense path but would
sample from a different, non-exact law. One prompt, one head.

## 9. GPU (Colab T4) - measured by the user's run of `notebooks/colab_t4_full.ipynb`

Python 3.13, torch 2.14.1+cu130, Tesla T4. torch has no int64 matmul on CUDA, so
the device baseline is float64 (exact for these values, all < 2^53) and the
device argmax is asserted equal to the exact integer reference (0 mismatches).

| operation | CPU | T4 | speedup |
|---|---:|---:|---:|
| dense head matmul (V=151,936, H=896) | 124.7 ms | 5.0 ms | 24.8x |
| page upper bounds (1187 pages, bit-equal to numpy) | 4.57 ms | 0.32 ms | 14.2x |
| dense exact draw (matmul+clamp+cumsum+search) | 85.4 ms | 5.3 ms | 16.0x |

The same T4 run measured the lazy exact draw (page hierarchy, one page read) at
0.807 ms p50 on the CPU host: not reading the head beats reading it fast
(~6.6x faster than the dense GPU draw). Different implementations, so this is an
order-of-magnitude comparison, not a like-for-like benchmark.

The GPU accelerates the dense baseline (up to 25x), as expected, but it does not
change the conclusion: exact laziness wins by reading one page instead of the
head, and the GPU has nothing to skip.

## 10. Core optimization pass (Python + optional numpy) - `benchmarks/core_microbench.py`

Same machine, same day, heavily loaded (other jobs running), so absolute times are
inflated and run-to-run noise is high; **read counts are deterministic and identical
before/after** (`--check` compares them). Baseline = commit `540ead4`, after = the
optimized core. `pip install numpy` is optional: without it the pure-Python path is used.

| workload | before | after (pure) | after (+numpy) | speedup |
|---|---:|---:|---:|---:|
| `_table` d=64 C=32 | 96.8 ms | 45.2 ms | 4.9 ms | 2.1x / **19.7x** |
| `_table` d=128 C=64 | 817.9 ms | 368.7 ms | 18.6 ms | 2.2x / **43.9x** |
| `certify` d=128 C=64 | 798.8 ms | 416.5 ms | 18.1 ms | 1.9x / **44.0x** |
| `acquire` fixed d=32 C=8 | 4,969 ms | - | 229 ms | **21.7x** |
| `acquire` fixed d=64 C=32 | 17,296 ms | - | 1,622 ms | **10.7x** |
| `acquire` fixed d=128 C=64 | 13,047 ms | - | 1,840 ms | **7.1x** |
| `acquire` greedy d=128 C=64 | 12,008 ms | - | 2,633 ms | **4.6x** |
| `envelope_sample` n=4096, 500 draws | 3,513 ms | - | 2,863 ms | 1.2x |

What changed (all exact, all covered by the same property tests against dense oracles):

- `acquire` builds its final certificate from the margin table it already maintains
  instead of recomputing the whole table (`certify`) at the end.
- `acquire` computes each feature's worst-case floor column only when that feature is
  first read, instead of all `d` columns upfront.
- `_table` is feature-major with cached transposed weights, no per-inner-iteration dict
  lookup, and no `zip` per pair.
- `tighten` uses one `zip` list comprehension per row.
- Optional numpy path for `_table`: int64 arrays, guarded by a conservative magnitude
  bound; any model whose values could overflow int64 falls back to arbitrary precision.
  A test asserts both paths are bit-identical, including the overflow fallback.
- `expert_argmax`: per-expert bounds are materialized lazily and the slack matrix is
  maintained incrementally (one O(n) pass per evaluated expert instead of an O(n*K)
  rescan per round, and no full rebuild when the leader changes).
- `envelope_sample`: no closure allocation per draw.

Honest verdict: the 100x target is **not** reachable in this pure-Python reference
without a compiled kernel (the ceiling measured here is ~44x on `_table`, and the
remaining pure-Python gains are marginal). The 100x-class results in this project are
elsewhere and already measured: ~220x for exact sampling from a flash-backed head
(section 8) and 97-99% fewer expert evaluations with the C kernel (section 4).
No claim of 99.9% CPU/RAM/storage reduction is made: the head weights dominate storage
and bandwidth in the real workload, and only the bytes actually read are saved.

## 11. Token decoding on a real model: Qwen2.5-0.5B - `benchmarks/qwen_tok_s.py`

CPU (no CUDA on this machine), fp32, batch 1, greedy, prompt "The capital of
France is", 16 new tokens, median of 3 runs after a warmup. Machine loaded, so
the absolute tok/s is a floor, not a best case.

| measurement | value |
|---|---:|
| baseline decode | **3.58 tok/s** (3.77-4.49 s for 16 tokens) |
| prefill | 0.66 s |
| LM head share of one decode step | **18.5%** |
| ceiling for any head-only optimization | **x1.23 tok/s** |
| decode loop with the certified head (lazy C kernel, K=8 shards, integer bounds) | **0.15 tok/s** |
| head token evaluations skipped | 10,939,392 of 19,447,808 (44%) |
| steps where the quantized argmax differs from the float argmax | 2 of 16 |

Verdict: on this model the LM head is a minority of the decode step, so even a
free head caps the gain at 1.23x - there is no tok/s win to claim from expert
skipping here, and the certified loop is 24x *slower* than baseline because
deriving the exact per-token bounds (a K x V x H integer pass) costs more than
the dense head it replaces. The skipping itself works (44% of head evaluations
avoided, exact winner every step) but that is not where decoding time goes.

Found while running it: `lazy_head.c` / `lazy_head_batch.c` used an unsound
ball bound (`c[j] + (R - |c[j]|)`, which can fall below the true score); it is
now `c[j] + R`, and the same class of error in `expert_argmax`'s center bound
(`csum - 2*cg[a] + g*rad`) was fixed in `core.py` and covered by
`test_center_ball_bound_is_sound`.

## 12. Proven argmax of a real float LM head with integer-only arithmetic - `benchmarks/real_model_rounded_bounds.py`

Hypothesis: an affine certificate computed on a *rounded integer* model is valid for the
float model whenever the integer margin exceeds the accumulated rounding error, because
every float is an exact rational. Then exact integer machinery can certify a float neural
network decision without any floating-point interval arithmetic.

For scores `s_j = b_j + sum_i W[j,i] h[i]`, with `W = wq/S + ew` (`|ew| <= 1/(2S)`) and
`h = hq/Sx + eh` (`|eh| <= 1/(2Sx)`), the integer score `z_j = sum_i wq[j,i] hq[i]`
satisfies `|s_j - b_j - z_j/(S*Sx)| <= E_j = sum_i (|W[j,i]|/(2Sx) + |h[i]|/(2S) + 1/(4 S Sx))`.
With `o_j = round(b_j S Sx)`, the true scaled score lies in
`[z_j + o_j - E'_j, z_j + o_j + E'_j]`, `E'_j = ceil(E_j S Sx) + 1`. The candidate `a`
(integer argmax, same tie rule) is **proven** when its lower end clears every other
token's upper end.

Measured on Qwen2.5-0.5B's head (V = 151,936, H = 896), prompt "The capital of France is":

| S | Sx | proven | tightest gap | rivals above a's lower end | max E' | exact-interval violations |
|---:|---:|---|---:|---:|---:|---:|
| 2^12 | 2^9 | no | -146,079 | 2 | 1.09e6 | 0/21 |
| 2^13 | 2^10 | **yes** | +4,266,664 | 1 | 2.17e6 | 0/21 |
| 2^14 | 2^10 | **yes** | +12,609,164 | 1 | 2.25e6 | 0/21 |
| 2^14 | 2^11 | **yes** | +25,384,615 | 1 | 4.35e6 | 0/21 |
| 2^16 | 2^12 | **yes** | +254,506,038 | 1 | 9.01e6 | 0/21 |

The float argmax (token 12095) is *proved* from S*Sx = 2^22 on, by integer comparisons
only, and the interval is checked to contain the exact rational score (computed with
`Fraction`) on 21 sampled tokens at every scale. Below that the error term swallows the
margin: the answer is still right, but only empirically. A finer probe shows the split
matters, not only the product: at S*Sx = 2^22, (S, Sx) = (2^13, 2^9) proves (gap
+2,093,215) while (2^12, 2^10) does not (gap -251,816), and 2^21 fails either way.

Cost: after a one-time quantization of the weights, one certificate is an int64 matmul
plus O(V) work: 1.44-1.68 s per query, against **114 ms** for the dense float head
(13.8x slower) - int64 matmul gets no BLAS. So the certificate is a *proof*, not a
speedup; what it buys is a decision with no floating-point assumption.

`--model` runs the same certificate on another cached head. On Qwen2-0.5B-Instruct the
same scales do **not** prove: at S*Sx = 2^21 the tightest gap is -1,313,571 (3 rivals)
and at 2^22 it is -691,782 (2 rivals) - the winner matches the float argmax but is not
certified. The margin, not the implementation, decides.

Inspired by `xeno-exact-numerics` (Kulisch accumulation, exact dot products),
`xpv4` (proven AABB page bound including rounding error) and `xeno-photon`
(signed-interval pruning): the point is that the error bound is *proven*, not measured.

Honest limits: one prompt, one head, CPU; the certificate proves the argmax of the
quantized metric with a proven error term, not that torch's float forward is itself
correctly rounded; the bound is pessimistic (a Kulisch exact dot product would certify
with no error term at all).

## Honest verdict

- Exactness holds everywhere (0 mismatches across all runs).
- Pure-Python improvements are solid: adaptive acquisition (-11 to -19% reads)
  and the incremental table (~18x faster).
- The embedded use case works: exact sampling from a flash-backed head is ~220x
  faster than dense at p50, with the exact law verified.
- The batched C skip cuts 97-99% of expert evaluations on the trained heads,
  but is slower in wall-clock there.
- On a real 0.5B LM head, neither the expert bound nor the XPv4 page bound prunes
  meaningfully. The mechanism is exact and measured, not a speed win there.
- On a T4 the dense baseline is 15-25x faster than CPU, but the lazy draw (one
  page) is still ~6.6x faster than the dense GPU draw.
- Not measured: a tighter (learned or structured) bound, a batched GPU kernel, or
  a real LLM benchmark with structured/sparse weights. Those are next steps, not claims.


