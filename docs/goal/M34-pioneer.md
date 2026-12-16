# M34 - Pioneer directions: exact float formats, and what the head cannot outrun

Goal: be radical on the head - a float XL path, a new format, "9000x faster".
This documents what was measured, what is arithmetically impossible, and the
one direction that survives with a real payoff.

## The x9000 target, decomposed first

End-to-end, `tok/s = 1000 / (forward_ms + head_ms) <= 1000 / forward_ms`. The
runner's forward is 63-157 ms/token, so the ceiling is **6.4-15.9 tok/s** and
the float head already sits at 7.8-12.4. Even a free head buys at most ~1.3x:
x9000 end-to-end is arithmetically impossible on this model shape, and so is
10x. Only the head decision can be attacked.

On the head alone the XL pass is 0.90 ms against Python's 235-237 ms (~260x).
x9000 would need 0.026 ms - i.e. dropping the O(V) scan entirely. That is the
question the two experiments below test.

## 1. Weight-only envelopes cannot prune the real head (negative)

`benchmarks/prune_real.py`: per-shard row norms of the head (precomputed once,
weight-only), upper bounds `|w.h| <= ||w||_2 ||h||_2` summed over shards and
`||w||_1 ||h||_inf`, on the real Qwen2.5-0.5B head and a real hidden state, with
the exact integer scores as ground truth.

| k | threshold (exact k-th best) | survivors, Cauchy-Schwarz | survivors, L1*Linf |
|---:|---:|---:|---:|
| 1 | 18,685,326 | **151,936 / 151,936** | **151,936 / 151,936** |
| 10 | 15,685,635 | **151,936 / 151,936** | **151,936 / 151,936** |

Nothing is pruned. At d = 896 the cosine between a weight row and the hidden
state is ~0.03, so `||w|| ||h||` is 10-30x the real score - the bound is far
too loose to exclude anything. The bound round itself is cheap (V*K =
1,215,488 mul-adds, 112x less than the V*H matvec), but cheap and useless
changes nothing: an index that stores only weight norms cannot shrink the
certified decision. A tighter index (low-rank sketch, hierarchical descent)
might, but there is no measured evidence for one here.

## 2. The exact BLAS head at B = 1 (negative)

`benchmarks/head_blas.py`: the same head matvec through `blas_exact.matmul`
(16-bit limbs, float64 BLAS) against numpy's int64 matmul, bit-exact equality
asserted, same input, same process (loaded 2-core machine: within-run ratios
only).

| kernel | best ms | median ms |
|---|---:|---:|
| int64 matmul (numpy) | 629.5 | 743.1 |
| exact BLAS (float64 limbs) | 7,528.5 | 15,042.9 |
| float32 matmul (not exact) | **47.6** | - |

Exact BLAS is **0.08x** here - 12x slower. At B = 1 the two 1 GB int64 to
float64 limb conversions dominate, and BLAS has no second row to share the
weight stream with. This is consistent with the batch result (7.77x at B = 32
on the runner): the trick pays only when B rows amortize the stream. The
single-token head stays on the int64 path; the float32 floor (47.6 ms) shows
how much of the gap is exactness, not kernel quality.

## 3. The dyadic format: exactness where the certificate currently approximates

Today's known limit: the integer head is exact for the *quantized* head, not
the float head - the generated text differs because quantizing the weights
moves values by 0.55% L2.

A head written as `w = m * 2**e` (m int8, e integer per row or block) has an
exact float dequantisation: multiplying by a power of two is exact in float64,
so `m * 2.0**e == m << e` for every entry (asserted). The float head IS the
quantized head, by construction - the certificate then certifies the model's
actual head, not a proxy.

Across rows with different exponents, the comparison `2^{e_j} a_j` vs
`2^{e_t} a_t` is exact by cross-shifted integer comparison (Python big ints).
float64 can still tie where the exact product differs: with values `2^53` and
`2^53+1`, identical after dequantisation, the exact comparison picks index 1
and float64's argmax picks 0 (constructed case, 54 bits needed). Real per-row
spans are ~10 bits, so float64 would agree today - the exact comparison is a
guarantee, not an observed fix.

What it buys: the quantization gap stops being a source of divergence between
the certified decision and the model. What it costs: the head must be written
in the format (or rounded to it once), and the activation side keeps the
existing `D` error bound. It fixes exactness, not speed.

Implemented (`src/omega_inference/dyadic.py`): `write_head` / `read_head`
(OCH1: int16 mantissas, int32 bias and exponent per row), `dequant_head`, and
`certified_topk_dyadic` - `certified_topk` on the shifted problem, where token
j's values are scaled by `2**(e[j] - min(e))`. The shift is positive and per
token, so the argmax and the first-index tie rule are unchanged, and every
shifted value is checked against int64 (`ValueError`, never a silent wrap).
`tests/test_dyadic.py` checks the round trip, the exactness against
`fractions.Fraction` scores (argmax and top-2 support), that equal exponents
reduce exactly to `certified_topk`, a tie across two exponents (index 0 wins
on 2*2^0 = 1*2^1), and the overflow refusal.

On the real Qwen2.5-0.5B head (`benchmarks/dyadic_real.py`, runner output
committed at `bench-results/real/dyadic_real.txt`): the OCH1 head is
**8.04e-6** relative L2 against the float head (the 11-bit uniform head:
9.36e-3 - 1,164x closer), the exponents span only 3 bits (min -20, max -17),
and the float, quantized and dyadic decisions agree on the prompt's hidden
state (token 12095). Both certified decisions are exact with **0 shard
evaluations**; the dyadic path costs 70.6-114.6 ms against 3.1-7.7 ms for the
quantized one (median of 3, two runner runs) - the shift buys exactness, not
speed.

The first committed run printed 8.06e-6 / 9.38e-3, the next 8.04e-6 / 9.37e-3:
a 0.2% swing on the same code. Cause: `np.linalg.norm(W)` where W is float32
accumulates the denominator in single precision, so the value followed the
runner CPU's BLAS kernel. The norm is taken in float64 now (8.04e-6 / 9.36e-3
on the laptop too) and the manifest check compares it exactly.

End to end in the chat (`examples/chat_compare.py --dyadic`, Qwen2.5-0.5B,
greedy, 12 tokens): the dyadic head picks the same 12 tokens as the float
head, with 0 shard evaluations and its own exact reference asserted every
step (the dyadic head's argmax, computed with Python ints on `(mb + z) << sh`).
It costs ~589 ms/token on the loaded machine against ~84-167 for the
quantized certificate: once the shifted values approach 2^62 the incremental
sum guard refuses and the exact Python path takes over - the overflow check
doing its job, not a bug.

Writing that exposed a real one: `sh = [e - min(exps) for e in exps]`
recomputed `min(exps)` per token, O(V^2) - 10.8 s for a 16,000-token head.
Hoisted to one `min`, it is linear (67 ms at V = 16,000, 3.2 ms at V = 1,000).

## 4. The exact product through a cached float64 GEMM (positive)

The earlier exact-BLAS attempt (§2) lost because it split 1 GB of weights into
16-bit limbs on every call. But the split is not needed in the common case:
`w.h` is exact in float64 whenever `sum |w_i h_i| <= max|w| * max|h| * H <
2^53` - every partial sum is then an integer below 2^53, whatever order BLAS
accumulates in. For the Qwen2.5-0.5B head the guard is 3.2e10, a thousand
times below 2^53.

`benchmarks/head_blas_cached.py` (bit-exact equality asserted against the
int64 matmul, same process, loaded machine):

| kernel | best ms | median ms |
|---|---:|---:|
| int64 matmul (numpy) | 486.9 | 510.0 |
| cached float64 GEMM | **62.6** | 66.1 |
| float32 (not exact) | 46.2 | - |

**7.78x** faster than int64 and exact, within 1.4x of the inexact float32
floor. The cost that killed the limb version - converting the weights per
call - is paid once. Past the guard, the limb split (or the int64 path) is
still the exact fallback.

## 5. A dense head is one expert (positive)

`certified_topk` splits a head into K shards so it can skip shards
independently. On a dense head the per-shard boxes `z_k +- D*ra_k` sum exactly
to the whole-head box `z +- D*ra`, so the certificate at K = 1 is identical
while one BLAS GEMM reads the weight stream instead of K small ones (8 small
GEMMs are far from BLAS's blocking sweet spot). Measured on the loaded
machine: **127 ms against 320 ms** per decision, same support, 0 shard
evaluations. `certified_topk` also stopped converting an integer offsets
array through Python ints when the numpy path runs, and refuses to wrap a
uint64 array above int64.

In `examples/chat_compare.py` the certified head went **1634 -> 535 -> 125
ms/token** across these changes, with the same tokens as the float head; the
XL whole-head kernel stays at 8 shards because it is compiled for that shape.

The same additivity is worth much more for k > 1 (runner, Qwen2.5-0.5B head,
`bench-results/real/topk_real.txt`, median of 3 decisions with the boxes
included in the timer): on 8 shards the certificate evaluates 0/8 shards at
k = 1, all of them at k = 10 (8/8) and 6/8 at k = 100, taking
**190 / 468 / 400 ms**; at K = 1 it takes **22 / 31 / 31 ms** and returns the
identical support (asserted) - 8.6x, 15x and 13x. The previous runner run
measured 215 / 528 / 475 ms against 37 / 54 / 56 ms (5.8x / 9.8x / 8.5x); an
earlier single-shot run with the boxes outside the timer measured 3.3 s /
2.5 s at K = 8 against 171 / 173 ms at K = 1. Runner instances differ by
~2.5x on absolute times; the ratios are the stable part. Exact top-k is no
longer the k = 1 special case's slow cousin.

Ported to the decode benchmarks (`decode_tps.py`, `generate_real.py`), where
the timer covers boxes, GEMM and certificate. Latest runner (`generate_real`,
forward 119 ms): certified **22.4 ms/token** against 50.9 ms for the dense
int64 head and 24.7 ms for the float head (greedy, 8 tokens: **7.09 vs 5.90
vs 6.98 tok/s**); decode on two prompts gives 21.7 / 21.8 ms/token with
**0 expert evaluations** - the box alone separates the winner. Previous runner
(forward 123 ms): certified 38.0 ms against 146.5 dense int and 18.2 float
(6.23 vs 3.72 vs 7.10 tok/s); in its same-process XL run (forward 70 ms) the
ordered list was float 18.2, certified K = 1 41.8, XL whole head 101.6, dense
int 148.0, XL shard loop 263.6 ms (latest XL run, forward 73 ms: 25.3, 27.1,
25.6, 53.1, 167.1 ms). Across the two instances certified is 2.3-3.9x faster
than dense int64 and 0.9-2.1x the float head: the certified/float ordering is
not stable across runner CPUs.

First attempt regressed to 240-307 ms/token: `int(np.abs(wq).max())` inside
the timed closure allocated a 1 GiB temporary per token. Caught by the runner
output, hoisted to setup (`wmax`), back to 38 ms (22 ms on the next runner).

## Verdicts

| direction | measured | verdict |
|---|---|---|
| weight-only envelopes for pruning | 0 of 151,936 pruned, both bounds, k=1 and 10 | dead |
| exact BLAS by splitting limbs on every call | 0.08x (batch only: 7.77x at B=32) | dead |
| exact product with the float64 copy cached | **7.78x** vs int64, bit-exact, 1.4x from the float32 floor | wins |
| a dense head as K shards | same box, 8 small GEMMs: runner 190/468/400 ms (K=8) vs 22/31/31 ms (K=1) for k=1/10/100; decode 22 vs 51 ms (dense int) | wins for the dense head |
| x9000 (or 10x) end-to-end | ceiling 1000/forward = 6.4-15.9 tok/s | impossible |
| dyadic head format | exactness argument + a constructed float64 counterexample | the open pioneer direction, exactness not speed |

Residual risk: the pruning result is one hidden state and one prompt; the
conclusion follows from the dimension (cos ~ 1/sqrt(d)), not from that sample,
but it is one sample. The K=1 and decode numbers are runner outputs committed
under `bench-results/real/`; absolute times still swing up to 2.7x between
runner instances (int64 matmul 53-146 ms, certified 22-38 ms, forward
70-126 ms), so the within-run ratios are the quotable part.
