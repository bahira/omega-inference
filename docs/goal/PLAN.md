# GOAL: what XL brings to omega-inference (survey, XL kernel, benchmark, docs)

## Objective (restated)

XL (`bahira/xeno-lang`) is a small AI-native language compiled to C99 with static
tensor shapes, an AVX2/FMA backend and a parity-checked benchmark suite. Question:
what in XL is interesting, could omega-inference's exact-integer core actually be
written in XL, and what does it cost? Deliver a measured XL kernel of the margin
table, benchmarks against the pure-Python and numpy paths, and the results on the
READMEs and GitHub Pages. Every number must come from a run; limits are stated.

## Milestones

| # | Milestone | Done criterion | Status |
|---|---|---|---|
| M1 | Survey what XL offers (quick win) | `docs/goal/xl-survey.md` lists the language/compiler/runtime/benchmark features with file references | done |
| M2 | Applicability analysis | `docs/goal/xl-applicability.md`: each XL feature marked usable / usable with a limit / not applicable for omega-inference, with the reason | done |
| M3 | Margin table, acquire and sampler as XL kernels | `benchmarks/xl/margin_table.xl` compiles with `xlc.py`; the margin table is bit-identical to the Python `_table`, `acquire` returns the same reads and winner as Python for all three strategies, and the sampler returns the same draws and reads for the same RNG stream | done |
| M4 | Benchmark XL vs pure Python vs numpy | `docs/goal/xl-benchmarks.md` + committed raw JSON for the three primitives; same inputs for each pair, machine load stated | done |
| M5 | README (quick win) | omega-inference README has a short XL section with the measured table and its limits | done |
| M6 | GitHub Pages | `https://bahira.github.io/omega-inference/` serves a page with the benchmark (docs/index.html + Pages workflow, deployed and verified 200) | done |
| M7 | Verify and ship | full test suite green, all links 200, PLAN.md ticked, committed and pushed | done |
| M8 | Precursor experiment: proven float argmax | `benchmarks/real_model_rounded_bounds.py`: the Qwen2.5-0.5B head argmax is *proven* by integer comparisons from S*Sx = 2^23, with the interval checked against exact rational scores | done |
| M9 | Kulisch exact head scores | `benchmarks/real_model_kulisch.py`: exact scores confirm the interval (0/164 violations, 6-12% of it used) and the subset argmax; full scan extrapolated at ~41 min | done |
| M10 | Freivalds verification | `benchmarks/freivalds_verify.py`: O(dC+C^2) check, one-sided 1/q error, measured rejection rates match theory, 37-62x faster than pure recompute | done (follow-up: numpy score path) |
| M11 | XL float SIMD kernel | `benchmarks/xl/float_kernel.xl`: XL emits AVX2 for 5 of 6 float loops; 1.65-2.20x over GCC SSE on reductions, 4.7-6.0x over scalar | done |
| M12 | Survey the bahira repos for untapped ideas | `docs/goal/M12-repos-survey.md` ranks 5 candidates with evidence tags and falsifiers; the Hölder bound was tested and rejected | done |
| M13 | Vocabulary reordering before paging | `benchmarks/real_model_reorder.py`: SimHash+Gray evaluates 1.0-1.1 points fewer tokens and cuts the widest page by 8-13% | done |
| M14 | Certified polynomial activations | `benchmarks/certified_activation.py`: interval image of a polynomial activation with a rigorous remainder; 0 false proofs vs the oracle | in progress |
| M15 | Error-aware page pruning of the real head | `benchmarks/real_model_error_pages.py`: proven page bound (box + rounding error), tokens evaluated far below V, 0 unproven prompts | in progress |

All milestones are done. Verified: 10/10 unit tests green, CI green (4 jobs), Pages
deployed and served (200), the XL kernels bit-identical to Python (margin table,
and acquire's reads/winners for fixed/impact/greedy), the xeno-lang README and
showcase linking back (both commits pushed, Pages redeployed).

The milestones are also mirrored as GitHub issues #3-#9, each closed with its
deliverable.

Quick wins first: M1 (survey) and M2 (analysis) are cheap and unblock the rest.

## Ground rules

- Numbers in docs come only from a run, never from the text.
- XL has i64 integers only: any kernel is valid only where the int64 overflow
  guard holds; the pure-Python arbitrary-precision path stays the reference.
- No push / publish without approval; the user asked for README and Pages updates.
