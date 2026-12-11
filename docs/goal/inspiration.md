# Inspiration survey: bahira repositories that matter for omega-inference

Surveyed the public `bahira` repos (`gh repo list`) and read the READMEs of the
most relevant ones. A technique is kept only if it can improve omega-inference
*exactly* (same answer) and is measurable here.

## Retained

| Repo | Technique | Where it landed |
|---|---|---|
| `xpv4-moe-d128`, `xpv4-d128`, `xpv4-exact-vec-d128` | Interval box `[L,U]` per block + bound-driven branch-and-bound: compute an upper bound, skip a block once the bound is below the best exact score, scan by decreasing bound. Exactness checked against a brute-force oracle. | `expert_argmax`: per-expert boxes `(lo, hi)` and most-threatening-first evaluation order. |
| `xpv4-avx512` | The box bound is the same integer sum, only vectorised wider: no precision change. | Confirms the bound must stay integer-exact; no float shortcut added. |
| `xeno-exact-numerics` | Exact integer accumulation, order-independent, verified against a reference. | Reinforces the integer-only rule; every new path is cross-checked against a dense oracle in the tests. |
| `proof-elasticity` (same author, companion) | Decision certificates under costly observations, erasure resistance. | Framework already used by `acquire`; guided the acquisition-ordering improvement. |

## Not retained (and why)

- GPU/CUDA ports (`xpv4-cuda-d128`, `xeno-gpu`): omega-inference is a pure-Python
  reference; a GPU path would not be exact-by-construction nor verifiable here.
- Compression stacks (`xenocodec`, `xeno-osfs`): a different problem (storage), not decision work.
- `xeno-lang`, games, private repos: no transferable inference technique.
- Float approximations (any pruning with `dlogZ` tolerance): omega-inference
  promises exact answers, so only sound bounds are allowed.

## What the survey changed

Before this pass: `expert_argmax` used a shared L_inf radius and gate order;
`acquire` read features in a fixed order. After: box bounds + priority order,
and `impact`/`greedy` acquisition strategies. Both are exact and measured in
`docs/goal/experiments.md`.
