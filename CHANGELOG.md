# Changelog

All notable changes to omega-inference. This project follows
[Semantic Versioning](https://semver.org/) and the format of
[Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

## [0.3.3] - 2026-12-16

### Changed
- `certified_topk` runs its final top-k selection with `argpartition` instead of
  a full stable argsort; the "every expert evaluated" exit is checked before the
  exclusion mask is built; the integer offsets array is copied, not converted
  through Python ints on the numpy path (a uint64 array above int64 is refused).
- A dense head is one expert (M34): `decode_tps.py`, `generate_real.py` and
  `topk_real.py` run the certified decision at K = 1 - one exact float64 GEMM
  (exact while max|w|*max|h|*H < 2^53), the box centred on that score, and the
  single expert returns the cached score. The generation benchmarks no longer
  evaluate shards.

### Fixed
- `benchmarks/dyadic_real.py` takes the relative-L2 denominator in float64:
  `np.linalg.norm` of a float32 array accumulated in single precision and moved
  the printed value 0.2% between runner CPUs (8.06e-6 vs 8.04e-6).
- The reproducibility manifest step now fails the workflow (`pipefail`).

### Added
- `benchmarks/repro_manifest.py` checks the real-head artifacts: the top-k
  booleans in `bench-results/real/topk_real.txt`, the dyadic relative L2 in
  `bench-results/real/dyadic_real.txt`, and the certified generation line in
  `bench-results/real/generate_real.txt`.
- `benchmarks/dyadic_real.py` runs in CI (real-model dispatch) and commits its
  raw output.
- `benchmarks/speed_small.py` records numpy version, BLAS backend and thread
  settings next to the timings.
- Python 3.13 in the test matrix; `CITATION.cff` at 0.3.3.

## [0.3.2] - 2026-12-15

### Fixed
- `import omega_inference` failed without the optional numpy (0.3.1):
  `dyadic.py` now guards the import like `core.py` and every dyadic function
  has a pure-Python path with the same values. Caught by a fresh-venv install
  from PyPI; a subprocess test now imports the package with numpy blocked.

## [0.3.1] - 2026-12-15

### Changed
- The one-line summary now names bounded ensemble early stopping
  ("Exact-integer decision certificates, bounded ensemble early stopping and
  adaptive categorical sampling") - the 0.3.0 metadata omitted it and PyPI
  metadata is immutable per version.

### Added
- The dyadic head format (OCH1) and its certified decision:
  `write_head` / `read_head` (int16 mantissas, an exponent and an int32 bias
  per row), `dequant_head`, and `certified_topk_dyadic` - `certified_topk` on
  the shifted problem, so the certificate proves the *float* head exactly
  instead of a proxy: `m * 2**e` dequantises exactly in float64. Overflow of
  the shift raises (never wraps). 5 unit tests, incl. an exact
  `fractions.Fraction` oracle.

## [0.3.0] - 2026-12-15

### Added
- `EnvelopeSampler`: `envelope_sample` with the O(V) setup (envelope CDF,
  weight cache) built once, so N draws cost one CDF build instead of N - the
  exact same law and RNG stream per draw (a real-scale chi-square on 151936
  tokens was infeasible without it).
- `benchmarks/blas_exact.py`: the exact int64 matmul through float64 BLAS
  (16-bit limbs; every partial below 2^53, asserted equal to the int64 matmul).
  At B=32 it amortizes the weight stream 2.95x where numpy's int64 matmul does
  not amortize at all (M29).
- `benchmarks/batch_blocked.py`, `benchmarks/speed_small.py`: the BLAS-vs-int64
  and the certified-path speed breakdowns (the latter runs in CI on every push).
- `certified_topk(gates, experts, radius, offsets, k, boxes=..., centers=...)`:
  a support of `k` tokens that provably contains the true top-k under the same
  bounds as `expert_argmax` (the certificate for beam search / sampling), with
  the number of expert evaluations it took.
- `certified_topk`'s bookkeeping is vectorized with numpy under the same int64
  magnitude guard as `expert_argmax` (pure-Python fallback above it): on the real
  Qwen2.5-0.5B head, 109 s -> 3.8-5.4 s (M24).
- `expert_argmax`'s skipping bookkeeping is vectorized with numpy (kept as int64
  arrays end to end, exact Python fallback above the overflow guard): on the real
  Qwen2.5-0.5B head, 4-8x faster than the pure-Python bookkeeping (M23).
- `benchmarks/guard_check.py`: cross-checks the numpy and pure-Python paths of
  `expert_argmax` at and above the int64 guard.
- `benchmarks/real_model_rounded_bounds.py`: the Qwen2.5-0.5B head argmax is
  *proven* by integer-only comparisons from `S*Sx = 2^22` (favorable split;
  `2^21` fails), with a proven rounding-error term checked against exact
  rational scores (13.8x the cost of the dense head: a proof, not a speedup).
- `benchmarks/qwen_tok_s.py`: decode tokens/s on Qwen2.5-0.5B (CPU), the head's
  share of a step, and the certified head in the decode loop.
- XL port of the exact envelope sampler (same draws and reads with the same RNG
  stream) and a hand-written 128-bit integer margin table that is exact beyond
  2^63 (6.7x the i64 cost).
- CI matrix extended to Windows and macOS.
- `publish.yml`: PyPI trusted publishing (OIDC), no stored token.

### Performance
- `certified_topk`'s numpy path stays int64 end to end, the split keeps its
  live-shard sum incrementally (O(V) per iteration, not O(K V)), and
  `_topk_mask` uses `argmax` at k=1: the certified head on a small head went
  from 277 ms to 12.6 ms on the runner (M32).
- The XL whole-head kernel reads each row of the weights once (token-outer loop,
  eight independent i64 accumulators, gcc vectorizes the widening multiply):
  487 -> 220 ms, bit-identical by construction (asserted). In real generation
  on the runner the XL certified head decodes 5.5-7.0 tok/s against the dense
  integer head's 5.4-6.5 and the Python certified head's 3.1-4.3 (three runs).
- The exact single-token head matvec runs as one cached float64 GEMM (exact
  while max|w|*max|h|*H < 2^53, checked): 25.7 ms against numpy's int64 99.5 ms
  on the runner (3.87x, bit-exact asserted). A dense head is one expert, so the
  certificate at K=1 is identical with one GEMM instead of K small ones.
- `envelope_sample` on the real head: 20k draws went from a 1 h timeout to 46 s
  with `EnvelopeSampler`; 200k draws now run in 138 s.

## [0.2.1] - 2026-12-13

### Fixed
- `expert_argmax`'s center (ball) bound could be smaller than the true maximum
  score when the center was not the midpoint (it subtracted the center twice),
  which could certify a wrong winner. It now uses the sound bound
  `g*(c_j - c_a) + g*floor(sqrt(2)*R2)`, covered by
  `test_center_ball_bound_is_sound`.
- `benchmarks/lazy_head.c` and `lazy_head_batch.c`: the same unsound ball bound
  (`c[j] + (R - |c[j]|)`) is now `c[j] + R`.

### Added
- Tests for the `acquire` API edges and for forged certificates.

## [0.2.0] - 2026-12-12

### Added
- `benchmarks/core_microbench.py`, with a committed baseline and a `--check`
  mode that fails on a read-count regression.
- CI (`.github/workflows/tests.yml`): unit tests on Python 3.10 and 3.12, with
  and without numpy, plus the read-count regression guard.
- XL (xeno-lang) port of the margin table and `acquire` in `benchmarks/xl/`,
  checked bit for bit against the Python implementation, with a measured
  comparison (see `docs/goal/xl-benchmarks.md`).
- GitHub Pages site and a Pages workflow.
- Tests for the `acquire` API edges and for forged certificates.

### Changed
- `acquire` builds its final certificate from the margin table it already
  maintains instead of recomputing it.
- `acquire` computes a feature's worst-case floor column only when that feature
  is first read.
- `_table` is feature-major with cached transposed weights.
- `expert_argmax` materializes per-expert bounds lazily and maintains the slack
  matrix incrementally.
- `envelope_sample` no longer allocates a closure per draw.

### Performance
Medians on a loaded machine; read counts identical before/after.

| workload | before | after | speedup |
|---|---:|---:|---:|
| `_table` d=128 C=64 | 817.9 ms | 18.6 ms | 43.9x (numpy) |
| `_table` d=128 C=64 (pure) | 817.9 ms | 368.7 ms | 2.2x |
| `acquire` fixed d=32 C=8 | 4,969 ms | 229 ms | 21.7x |
| `acquire` greedy d=128 C=64 | 12,008 ms | 2,633 ms | 4.6x |
| `envelope_sample` n=4096, 500 draws | 3,513 ms | 2,863 ms | 1.2x |

### Notes
- numpy is optional: when installed, the margin table takes an exact int64 fast
  path (overflow-checked, falls back to arbitrary precision, identical results).

## [0.1.0] - 2026-12-11

### Added
- First public release: `AffineModel` with `certify` / `verify` / `margins`,
  `acquire`, `erasure_resistant`, `expert_argmax`, `cdf_cert`, `support_cert`
  and `envelope_sample`, with property-based tests against dense oracles.

[Unreleased]: https://github.com/bahira/omega-inference/compare/v0.2.0...main
[0.2.0]: https://github.com/bahira/omega-inference/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/bahira/omega-inference/releases/tag/v0.1.0
