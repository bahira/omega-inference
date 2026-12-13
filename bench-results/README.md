# Benchmarks in CI

`.github/workflows/benchmarks.yml` runs the deterministic benchmarks on a free
ubuntu runner and commits the raw output to `bench-results/`, one file per
benchmark, named after the script. The workflow summary shows the same files.

What runs: `sampler_chi2.py` (the sampler's law), `optimal_order.py` (the exact
DP against the ordering heuristics), `core_microbench.py` (read counts) and
`freivalds_verify.py`. These report counts and exactness checks, which are
identical on any machine.

What does not run: the real-model scripts (`real_model_*.py`), which need the
Qwen weights (a multi-GB download) and whose timings swing with machine load -
their measured numbers live in `docs/goal/`. Timings of any kind are not
committed from CI: a shared runner is not a stable clock.

To refresh: push to `main` touching `benchmarks/`, `src/` or the workflow, or
run the workflow manually (Actions -> benchmarks -> Run workflow). The bot
commit carries `[skip ci]`, so it does not retrigger the workflow.
