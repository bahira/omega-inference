# M13: vocabulary reordering before paging - SimHash + Gray code

Survey candidate #4 (`xpv4-xenosort-d128`). Script:
`benchmarks/real_model_reorder.py` (`python benchmarks/real_model_reorder.py`).

## Hypothesis and falsifier

The exact page bound of `real_model_page_bounds.py` prunes a page only when its
integer box `[L, U]` is tight enough. A projection sort groups tokens by one
direction; a SimHash (64 random hyperplanes) followed by a Gray-code sort groups
near-duplicate rows in all directions, so page boxes should shrink. The survey's
falsifier: *if the mean page box width does not shrink, reordering cannot help*.

## Method

Qwen2.5-0.5B head, 16 prompts, the same exact integer page bound as the earlier
experiment (per-page box, `UB = max bias + sum_d max(h_d L_d, h_d U_d)`, pages
scanned by decreasing UB, stop when the next UB cannot beat the best exact
score). Three orders: projection (baseline), SimHash+Gray, random (control).
Page sizes 32/64/128/256. Counts are deterministic; ms are noisy (loaded machine).

## Measured

Fraction of tokens evaluated (lower is better); every order has 0 mismatches
against the dense argmax at every page size.

| page size | projection | SimHash+Gray | random |
|---:|---:|---:|---:|
| 32 | 0.9853 | **0.9752** | 1.0 |
| 64 | 0.9857 | **0.9767** | 1.0 |
| 128 | 0.9865 | **0.9779** | 1.0 |
| 256 | 0.9882 | **0.9788** | 1.0 |

Mean / max page box width `sum(U-L)`:

| page size | projection mean | SimHash mean | projection max | SimHash max |
|---:|---:|---:|---:|---:|
| 32 | 108,439.7 | 108,481.2 | 132,933 | **122,897** |
| 64 | 124,153.9 | 124,292.6 | 151,584 | **136,207** |
| 128 | 138,931.4 | 139,295.9 | 171,527 | **150,926** |
| 256 | 153,030.4 | 153,727.4 | 190,880 | **165,337** |

## Verdict

- The **mean box width does not shrink** (it is marginally larger), so the
  survey's falsifier would say "no gain". But the measured skip fraction does
  improve: **1.0-1.1 percentage points fewer tokens evaluated** at every page
  size, and the **maximum** page width drops by 8-13%. The falsifier was too
  simple: pruning depends on the UB ordering across pages, not only on the mean
  width, and SimHash removes the few very wide pages that dominate.
- The absolute gain is small: still **97.5-97.9% of tokens evaluated** - a dense
  head still defeats page pruning. This confirms the earlier conclusion and does
  not change it.
- Random order evaluates everything (1.0), so the ordering does matter, and
  both structured orders are far better than no order.

Honest limits: one model, 16 prompts, one SimHash draw (64 hyperplanes, seed 0);
ms per prompt is too noisy on this loaded machine to attribute; only the LM head
is paged, not a full inference pipeline.
