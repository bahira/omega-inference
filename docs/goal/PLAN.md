# GOAL: drastically improve omega-inference's inference system

## Objective (restated)

Borrow the strongest ideas from the most relevant `bahira` repositories (XPv4 page
hierarchy and box bounds, ZeroCopy-MoE routing, exact integer numerics) and turn
them into measurable improvements of omega-inference's core algorithms: fewer
expert evaluations, fewer adaptive reads, same exact answers, verified against
dense oracles. No unverified speed claims.

## Milestones

| # | Milestone | Done criterion | Status |
|---|---|---|---|
| M1 | Survey of relevant bahira repos (quick win) | `docs/goal/inspiration.md` lists the retained techniques and where each applies | done |
| M2 | Tighter expert skipping in `expert_argmax`: per-expert boxes + most-threatening-first ordering | New tests pass; on 10k random instances winners identical to the dense oracle and evaluations <= radius-only baseline | done |
| M3 | Adaptive acquisition ordering in `acquire`: `impact` (static swing) and `greedy` (dynamic margin shrink) strategies | Winners identical to dense oracle for every strategy; measured reads <= fixed order on random instances | done |
| M4 | Verification (quick win) | Full test suite green; experiment script reproduces docs numbers | done |
| M5 | Documentation + experiments report (quick win) | `docs/goal/experiments.md` with measured tables and caveats; README updated; local commit | done |
| M6 | Exact C kernel for the learned head | `benchmarks/lazy_head.c` + `lazy_head_vs_dense.py`: 0 mismatches vs the exact dense argmax on both trained heads | done |
| M7 | Batched kernel + real LM head test | `lazy_head_batch_bench.py`: 0 mismatches, 97-99% fewer evals; `real_model_skip.py` on Qwen2.5-0.5B: exact argmax, bound too loose to skip (documented) | done |
| M8 | Embedded use case: exact sampling, head on flash | `examples/on_device_exact_sampling.py`: exact law verified (top-256, 5000 draws), ~220x faster than dense at p50, 1 page read per draw | done |
| M9 | One-run Colab T4 notebook | `notebooks/colab_t4_full.ipynb`: all sections, executed locally end to end with `FULL=False` (CPU fallback), GPU cells measured on the T4 at run time | done |

Quick wins done first: M1 (survey) and M5 (docs) start early and are cheap.

## Results (verified)

- M2: 0 oracle mismatches; 4% fewer expert evaluations (K=7, n=5, 2000 trials); the ball bound adds ~nothing on uniform data. See `experiments.md`.
- M3: `greedy` cuts 11-19% of reads, `impact` 2-10%, 0 oracle mismatches. Worst case unchanged at `d`.
- M4 extension: incremental margin table is ~18x faster than recompute for the same read sequence (d=64, C=32).
- M6: exact C kernel on the two trained heads, 0 mismatches vs the exact dense argmax; 55.6% / 14.2% fewer expert evaluations with per-row bounds, but no wall-clock win on this machine (documented).
- 9/9 unit tests green, including new tests against dense oracles.

## Swarm decision
Per the working protocol, a swarm is only warranted for wide, independent work.
Here the change touches one file (`src/omega_inference/core.py`) plus tests and
one experiment script, so subagents would add coordination cost without value.
Work is done directly; this is recorded instead of silently ignored.

## Ground rules

- Exactness first: every improvement is cross-checked against a dense oracle.
- Numbers in docs come only from a run, never from the text.
- No push / publish without the user's approval; issues are allowed by GOAL mode.
