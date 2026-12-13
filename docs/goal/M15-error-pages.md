# M15: error-aware page pruning of a real LM head

Status: benchmark implemented and measured (`benchmarks/real_model_error_pages.py`).

## Hypothesis

Combining an exact integer page box with the *proven* rounding-error term of the
integer certificate should let a branch-and-bound open only the pages that can
still contain the winner - so the Qwen2.5-0.5B head argmax is proven while
evaluating far fewer than V tokens.

## Derivation

With `W = wq/S + ew`, `h = hq/Sx + eh` (`|ew| <= 1/(2S)`, `|eh| <= 1/(2Sx)`),
the scaled score of token j obeys

```
S*Sx*s_j in [z_j + o_j - E_j, z_j + o_j + E_j],   z_j = wq[j].hq
E_j = ceil( row_abs[j]*S/2 + |h|_1*Sx/2 + H/4 ) + 1
```

For a page (tokens with row box `[L, U]`), `max_j z_j <= sum_d max(q_d L_d, q_d U_d)`,
hence

```
UB(page) = max o_j + sum_d max(q_d L_d, q_d U_d) + max E_j
```

is an upper bound on every `hi_j` in the page. Once a candidate `a` is evaluated
with lower end `lo_a`, a page with `UB(page) < lo_a - 1` is dropped: for any token
in it, `hi_j <= lo_a - 2 <= lo_a - [j < a]`. The proof is still exact; only the
number of evaluated tokens changes.

## Method

Qwen2.5-0.5B LM head, 8 prompts, hidden state quantized at `Sx = 2^9` and the head
at `S = 2^13` (`S*Sx = 2^23`), rows ordered by SimHash+Gray (M13) and cut into
pages. Pages are scanned by decreasing `UB`; each opened page is scored exactly
(`z_j`, `E_j`, `hi_j`). Recorded per prompt: tokens evaluated, pages opened,
whether the argmax is proven, the tightest final gap, whether the winner equals the
float argmax, and how many pages the same bound would prune with `E = 0` (an
ablation, NOT a valid proof).

## Measured (page size 64, 2374 pages)

| prompt | tokens evaluated | fraction | pages opened | proven | tightest gap | winner = float |
|---|---:|---:|---:|---|---:|---|
| The capital of France is | 148,288 | 0.9760 | 2317 | yes | +4,266,664 | yes |
| The largest planet ... | 148,608 | 0.9781 | 2322 | yes | +14,279,933 | yes |
| In 1969, humans first landed on | 148,416 | 0.9768 | 2319 | yes | +30,160,543 | yes |
| The chemical symbol for gold is | 148,288 | 0.9760 | 2317 | yes | +896,058 | yes |
| My favorite kind of music is | 148,288 | 0.9760 | 2317 | **no** | **-3,363,892** | yes |
| The quick brown fox jumps over | 148,288 | 0.9760 | 2317 | yes | +33,076,370 | yes |
| Once upon a time there was a | 148,352 | 0.9764 | 2318 | **no** | **-3,104,410** | yes |
| The speed of light in a vacuum is | 148,288 | 0.9760 | 2317 | yes | +5,633,797 | yes |

Mean fraction **97.6%**; 6/8 prompts proven; the winner equals the float argmax on
8/8 (empirically - the 2 unproven ones are not certified). Median **3587 ms** per
prompt.

Page size does not rescue it (8 prompts each):

| page size | pages | mean fraction | median ms/prompt |
|---:|---:|---:|---:|
| 16 | 9,496 | 0.9737 | 12,451 |
| 64 | 2,374 | 0.9764 | 3,587 |
| 256 | 594 | not measured (the run hit the 30 min limit) | - |

Smaller pages prune slightly more (251 pages at size 16 vs 57 at 64) but cost far
more time: the page-bound pass is `O(pages*H)`, and the exact scoring of ~97% of
the tokens dominates anyway.

## Verdict: the pruning does not pay, and the reason is quantified

- Only **~2.4%** of the pages are pruned (2317 of 2374 opened), so the certificate
  still evaluates ~97.6% of the head. The page bound is dominated by the error term:
  `E_j` is about `(S/2) * |W[j]|_1 ~ 1.1e6`, while the whole spread of page box widths
  is ~1e5 (M13). A page can only be dropped when its UB falls below `lo_a`, and the
  error alone pushes it above.
- It is also slower than the plain dense certificate (3.6 s vs ~1.5 s): computing
  every page's UB (`O(pages*H)`) plus scoring 97.6% of the tokens costs more than
  one dense int64 matmul.
- The `E = 0` ablation prunes the same 52-57 pages, so the box bound, not the error
  term, is what prunes here - and it barely prunes.

What would change it: a much tighter error bound relative to the score spread, or
a head whose top-1 margin is large compared to `|W[j]|_1 * S`. Neither holds for a
dense 0.5B head. This is a negative result with a measured cause, not a bug.

## Honest limits

- 8 prompts, one model, CPU; ms are load-dependent (the counts are deterministic).
- The proof is about the quantized integer metric plus the proven error term; it
  does not prove torch's float forward is correctly rounded (M8's limit).
- The unproven prompts show that the interval can fail to separate even when the
  answer is right - which is exactly what "proven" is supposed to mean.
