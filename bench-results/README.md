# Benchmarks in CI

`.github/workflows/benchmarks.yml` runs the benchmarks on a free ubuntu runner
and commits the raw output to `bench-results/`, one file per benchmark, named
after the script. The workflow summary shows the same files, and the results
commit carries `[skip ci]`.

Every push touching `benchmarks/`, `src/`, `README.md`, `docs/` or the workflow
runs the deterministic set: `sampler_chi2.py` (the sampler's law),
`optimal_order.py` (the exact DP against the ordering heuristics),
`core_microbench.py` (read counts), `freivalds_verify.py`, `speed_small.py`
(small synthetic head, with its numpy/BLAS/thread environment stamped in the
JSON) and the unit tests. `repro_manifest.py` then checks every headline the
docs cite against these files: it exits 1 on any mismatch (the step runs with
`pipefail`), so a stale number in a doc fails CI.

A manual run (`workflow_dispatch` with `real_model=true`) adds the real
Qwen2.5-0.5B head: `cert_c.py`, `real_model_skip2.py`, `topk_real.py`,
`decode_tps.py`, `generate_real.py`, `batch_cert.py` (int64 and BLAS),
`head_blas_cached.py`, `centers_real.py`, `sampler_real.py`, `dyadic_real.py`,
`gguf_head.py`; with `xl=true` it also builds xeno-lang and runs
`benchmarks/xl/` (`run_xl_bench.py`, `run_topk_bench.py`, and `generate_real.py`
with the XL head). Those timings are
committed too, and they are the only timings the docs quote - a shared runner
swings up to ~2.7x between instances, so the docs quote within-run ratios and
ranges, never a single absolute time as a speedup.

To refresh: push to `main` touching one of the paths above, or run the workflow
manually (Actions -> benchmarks -> Run workflow). `bench-results/repro_manifest.json`
is the machine-readable record of the last manifest run.
