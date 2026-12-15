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

On the real Qwen2.5-0.5B head (`benchmarks/dyadic_real.py`): the OCH1 head is
**8.06e-6** relative L2 against the float head (the 11-bit uniform head:
9.38e-3 - 1,160x closer), the exponents span only 3 bits (min -20, max -17),
and the float, quantized and dyadic decisions agree on the prompt's hidden
state (token 12095). Both certified decisions are exact with **0 shard
evaluations**; the dyadic path costs 472 ms against 131 ms for the quantized
one (best of 3, loaded machine) - the shift buys exactness, not speed.

## Verdicts

| direction | measured | verdict |
|---|---|---|
| weight-only envelopes for pruning | 0 of 151,936 pruned, both bounds, k=1 and 10 | dead |
| exact BLAS for the single-token head | 0.08x (batch only: 7.77x at B=32) | dead at B=1 |
| x9000 (or 10x) end-to-end | ceiling 1000/forward = 6.4-15.9 tok/s | impossible |
| dyadic head format | exactness argument + a constructed float64 counterexample | the open pioneer direction, exactness not speed |

Residual risk: the pruning result is one hidden state and one prompt; the
conclusion follows from the dimension (cos ~ 1/sqrt(d)), not from that sample,
but it is one sample. The BLAS numbers are a loaded machine's within-run
ratios, not runner-authoritative.
