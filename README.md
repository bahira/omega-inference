# omega-inference

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25119791.svg)](https://zenodo.org/doi/10.5281/zenodo.25119791)
[![PyPI](https://img.shields.io/pypi/v/omega-inference)](https://pypi.org/project/omega-inference/)
[![benchmarks](https://github.com/bahira/omega-inference/actions/workflows/benchmarks.yml/badge.svg)](https://github.com/bahira/omega-inference/actions/workflows/benchmarks.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![tests](https://img.shields.io/badge/tests-23%20pass-brightgreen.svg)](tests/test_core.py)
[![manifest](https://img.shields.io/badge/manifest-25%2F25-brightgreen.svg)](benchmarks/repro_manifest.py)

<p align="center">
 <img src="docs/readme-hero.svg" alt="omega-inference: measured results" width="100%">
</p>

Research preview. Reference implementations of **exact integer decision certificates**, **bounded ensemble early stopping**, and **adaptive categorical sampling** - with machine-checkable guarantees instead of empirical speed claims. No claim of production LLM acceleration; native kernels and historical benchmarks are separate research artifacts.

## Quick start

```sh
pip install omega-inference          # or: python -m pip install --no-build-isolation -e .
```

```python
from omega_inference import AffineModel, acquire, certified_topk, expert_argmax, envelope_sample

# Certify the argmax of 2 affine scores over x in [0, 10]^2, reading as few inputs as possible
m = AffineModel([[2, 0], [-1, 1]], [0, 0], [0, 0], [10, 10])
cert, reads = acquire(m, [9, 2].__getitem__)
assert m.verify(cert)          # certificate re-checks itself against the model

# Exact ensemble argmax with bounded expert outputs, evaluating experts lazily
winner, evaluated = expert_argmax([3, 1], [lambda: (1, 0), lambda: (0, 1)], 1, [5, 5])

# The top-2 is provably inside this support (same bounds, k of them)
support, evaluated = certified_topk([3, 1], [lambda: (1, 0), lambda: (0, 1)], 1, [5, 5], 2)

# Exact categorical sampling under weight envelopes [0, 8]
idx, weights_seen = envelope_sample([0, 0, 0], [8, 8, 8], [1, 3, 6].__getitem__)
```

Python 3.10+. Tests: `python -m unittest discover -s tests -v`. Read-count regression guard:
`python benchmarks/core_microbench.py --baseline benchmarks/core_baseline.json --check`.
Optional extras: `pip install "omega-inference[numpy]"` for the exact numpy fast path,
`pip install "omega-inference[dev]"` for the test and release tooling. Changes are in
[CHANGELOG.md](CHANGELOG.md); how to report a security issue is in [SECURITY.md](SECURITY.md).

## Dashboard

Every number below is produced by a script in [`benchmarks/`](benchmarks/) and most are re-run in CI, which commits its raw output to [`bench-results/`](bench-results/). The full ledger of speed experiments is [`docs/goal/M33-speed-summary.md`](docs/goal/M33-speed-summary.md).

| Metric | Value |
|---|---|
| Unit tests | **23**, all pass |
| Reproducibility manifest (docs vs raw CI output) | **25/25** |
| Certified top-1 on the real Qwen2.5-0.5B head | exact, **0 expert** evaluations (K = 1), 22 ms/token, runner (previous runner: 38 ms) |
| Certified top-k on the same head (k = 1 / 10 / 100) | exact, **22 / 31 / 31 ms** at K = 1 (190 / 468 / 400 ms at K = 8), median of 3, boxes included, runner |
| The dyadic head (OCH1) on the same head | **8.04e-6** relative L2 (the 11-bit head: 9.36e-3), exact certificate, 0 evaluations |
| Exact sampler law on the real head (df 18) | chi2 **14.9** (runner) / **18.7** at 200k draws, crit 28.9 |
| GGUF (Q8_0) head | exact, 0 evaluations, 0.55 % relative L2 vs the float head |
| Decode tok/s, runner: float / certified K=1 / dense int | **6.98 / 7.09 / 5.90** (earlier runner: 7.10 / 6.23 / 3.72; XL whole head 4.17) |

## What's inside

Pure Python (stdlib only, Python ≥ 3.10), arbitrary-precision integers throughout; if [`numpy`](https://numpy.org) is installed, the margin table takes an exact int64 fast path (guarded by an overflow check, identical results, ~20-44x faster). The public API in [`src/omega_inference/`](src/omega_inference/):

| API | What it guarantees |
|---|---|
| `AffineModel` / `certify` / `verify` | Certified argmax of an affine score model over integer input boxes - a winner is proven correct for *every* completion of the unobserved inputs. |
| `acquire` | Adaptive observation via callback: reads inputs only until the winner is certified; supports retained observations and invalidation. `strategy="impact"` or `"greedy"` reorders the reads (greedy measured at 11-19% fewer reads on random instances). |
| `erasure_resistant` | Checks a certificate survives up to `t` erased observations. |
| `expert_argmax` | Exact winner of `sum(gᵢ·expertᵢ) + offsets` without evaluating all experts - skips experts while a bounded margin holds. Pass per-expert `boxes=(lo, hi)` (and optional integer `centers` for a tighter ball bound) instead of the shared radius. |
| `certified_topk` | A support of `k` tokens that provably contains the true top-k (the certificate for beam search / sampling), under the same bounds as `expert_argmax`, plus how many experts it evaluated. |
| `certified_topk_dyadic` / `write_head` / `read_head` / `dequant_head` | The same certificate for a head written in OCH1 (`m·2^e` per row: int16 mantissas, an integer exponent, an int32 bias): `m·2^e` dequantises exactly in float64, so the certificate proves the float head itself, and the per-token shift keeps the argmax and the tie rule exact. |
| `cdf_cert` / `support_cert` / `envelope_sample` / `EnvelopeSampler` | Rejection sampling against weight *envelopes* `[lo, hi]` that preserves the exact integer-weight law under an ideal uniform RNG (the class shares the envelope CDF across draws), plus certificates for top-k / rational top-p support. |

## Speed

The exact decision is not free, but the Python cost is now dominated by one unavoidable integer matvec. On Qwen2.5-0.5B (V = 151,936, H = 896), 8-token greedy generation with a KV cache, GitHub runner - the certified head picks the dense integer head's token every step (asserted):

| method | head ms/token | tokens/s end-to-end |
|---|---:|---:|
| float head (what the model does today) | 24.7 | **6.98** |
| certified head (Python + numpy, K = 1) | 22.4 | **7.09** |
| dense integer head | 50.9 | **5.90** |

(Forward is 119 ms/token, GitHub runner, `bench-results/real/generate_real.txt`. The previous runner run, same code on a slower CPU: 18.2 / 38.0 / 146.5 ms, 7.10 / 6.23 / 3.72 tok/s; in its same-process XL run with a 70 ms forward: certified_xl whole head 167.1-263.6 ms, 3.00-4.17 tok/s, certified_head_xl 25.6-101.6 ms, 5.84-10.17 tok/s.) The certified decision at K = 1 costs one exact float64 GEMM plus the certificate bookkeeping: 2.3-3.9x faster than the dense integer head it certifies, and between 2.1x slower and 1.1x faster than the float head across the two runner instances (the certified/float ordering is not stable). The forward is 70-126 ms of every token, so no head optimization can make the *whole* model 10x faster - the head decision itself is where the 10x lives:

| head decision | time | against |
|---|---:|---|
| certified top-k, K = 1 whole head (runner, 2 runs) | **22-37 / 31-54 / 31-56 ms** for k = 1 / 10 / 100, median of 3, boxes included | K = 8 shards: 190-215 / 468-528 / 400-475 ms (5.8-8.6x / 9.8-15x / 8.5-13x) |
| XL certified pass (runner, 2 runs) | **0.019-0.036 / 0.15-0.29 / 1.19-2.27 ms** | 135-177x the Python pass |
| XL certified loop (runner, 2 runs) | **6.5-11.7 ms** | 13-14x the Python loop (0.1 s) |
| XL whole head - matvec + boxes + loop (runner, 2 runs) | 31.9-105.7 ms (k = 10) | 1.3-2.5x Python+numpy at K = 8; 1.0-2.0x the Python K = 1 top-k (31-54 ms) |
| exact head matvec, cached float64 GEMM (runner, 2 runs) | **20.6-32.8 ms** | 2.58-4.41x numpy's int64 (53.0-144.6 ms), bit-exact; the float32 floor is 10.8-16.2 ms |

The small synthetic head's breakdown (`speed_small.py`) is not cited as a comparison: its numbers moved 11-35x between runner runs with no code change to the measured path (the same numpy boxes code: 2.04 ms, then 70-72 ms, then 45.78 ms, then 2.47 ms), so they are an environment sample, not a measure of the library. Since 0.3.3 the JSON records numpy version, BLAS backend and thread settings next to the timings (all four runs: numpy 2.5.5, openblas, threads unset).

Batching: numpy's int64 matmul does not block, so the B rows never share the weight stream (1.10-1.14x per token at B = 8/32). The same exact product through float64 BLAS (16-bit limbs, asserted equal) drops from 821 to 106 ms/token at B = 32 on the runner - 7.77x, where int64 is flat: the kernel, not the algorithm, was the ceiling.

The single-token head gets the same treatment without the limb split: `w.h` is exact in float64 while `max|w| * max|h| * H < 2^53` (checked per token; 3.2e10 for this head), so one cached float64 copy of the weights and one BLAS GEMM are exact - **20.6-32.8 ms against 53.0-144.6 ms** for numpy's int64 matmul on the runner (**2.58-4.41x**, bit-exact asserted, the float32 floor is 10.8-16.2 ms). A dense head also needs no shard split: the per-shard boxes sum to the whole-head box, so `certified_topk` at K = 1 decides identically with one GEMM instead of K small ones.

## Verified results, and what they cost

The honest scoreboard, including the experiments that lose (full index: [`docs/research.md`](docs/research.md)):

| Experiment | Result | Status |
|---|---|---|
| Certified top-1, real head, decode | same token as dense int; 21.7-38.0 ms/token (K = 1), 0 expert evaluations | exact, 2.3-3.8x faster than dense int; float head within 0.9-2.1x |
| Certified top-k, real head | support exact at k = 1 / 10 / 100; 22 / 31 / 31 ms at K = 1 vs 190 / 468 / 400 ms at K = 8 (previous run: 37 / 54 / 56 vs 215 / 528 / 475) | exact, 5.8-15x faster at K = 1 |
| XL whole head vs Python K = 1 | 31.9-105.7 ms vs 31-54 ms per top-k decision (k = 10), runner | Python K = 1 wins (1.0-2.0x) |
| Center-ball bound instead of the exact box | no shard gained, 6-30x the time | loses |
| Speculative decoding with the lazy verifier | the verifier evaluates every shard per draft | rejected |
| Batching (int64) | 1.10-1.14x per token at B = 8/32 | marginal |
| Batching through exact BLAS | 7.77x per token at B = 32 (runner) | wins |
| GGUF Q8_0 head drives the certificate | exact, 0 evaluations | works |
| Exact sampler law, real head | chi2 14.9 (df 18) at 20k, 18.7 at 200k | consistent |
| `envelope_sample` before `EnvelopeSampler` | 20k draws did not finish in an hour | fixed: 46 s |
| XL certified_topk loop (k = 10, boxes given) | 6.5-11.7 ms vs 0.1 s in Python (13-14x), same support and evaluations | exact |
| XL whole-head kernel | 2.2x after the loop interchange; 10.17 vs 10.21 tok/s end-to-end on the runner (previous instance: 5.84 vs 5.52), support identical | exact |
| Exact head matvec, cached float64 GEMM | 20.6-32.8 ms vs int64's 53.0-144.6 ms (runner, 2 runs), bit-exact | wins, 2.58-4.41x |

What the certificate buys is exactness, not throughput: the support is provably right, and the price is stated above.

## XL experiment: the core primitives as compiled kernels

The margin table (the hot primitive behind `certify`/`verify`), `acquire` (all three
strategies), the envelope sampler and now the whole `certified_topk` head were ported to
[XL](https://github.com/bahira/xeno-lang), a small AI-native language that compiles to C99,
in [`benchmarks/xl/`](benchmarks/xl/). All are identical to the Python results
(same reads, same winners, same draws, same support) and much faster (runner runs;
absolute times move up to 3x with the runner CPU, the ordering does not; full method and
caveats in [`docs/goal/xl-benchmarks.md`](docs/goal/xl-benchmarks.md)):

| d | C | pure Python | numpy | XL kernel | XL vs pure | XL vs numpy |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 32 | 3.36 ms | 0.56 ms | **0.0190 ms** | 177x | 29x |
| 128 | 64 | 25.72 ms | 2.08 ms | **0.1529 ms** | 168x | 14x |
| 256 | 128 | 197.94 ms | 12.87 ms | **1.1879 ms** | 167x | 11x |

(GitHub runner, `bench-results/xl/run_xl_bench.txt`; earlier runner runs gave the same ordering with different absolute times - e.g. 135-228x against pure Python on the same code.)

`acquire` (same read sequence as Python, 56-122 reads): XL is 51-118x faster than
Python on the runner. Envelope sampler (64 draws, same RNG stream): 128k draws/s in
Python vs 23.3M draws/s in XL (182x). A hand-written 128-bit integer table (`I128`, exact
beyond 2^63) matches Python bit for bit at 5.4x the cost of the i64 table.

The margin table and `acquire` use i64 (XL has no built-in bigint, but
`margin_table_i128.xl` shows a 128-bit integer built from i64 words);
`expert_argmax` stays in Python (it needs expert callbacks).
What XL offers and what does not transfer is in
[`docs/goal/xl-applicability.md`](docs/goal/xl-applicability.md). Reproduce with:

```sh
python benchmarks/xl/run_xl_bench.py --xeno-lang <path to a xeno-lang checkout>
python benchmarks/xl/run_topk_bench.py --xeno-lang <path to a xeno-lang checkout>
```

The XL top-k bench now runs in CI too (`workflow_dispatch` with `real_model=true` and `xl=true`), so its numbers are runner-authoritative.

## Research notes

[`docs/research.md`](docs/research.md) indexes every experiment with its measured headline. On the real Qwen2.5-0.5B head (CPU):

- the full-vocabulary argmax (151,936 tokens) is *proven* exactly with a Kulisch accumulator in 2,133 s - no error term, exact rational arithmetic - and 450 s with the numpy-bucket version;
- a proven rounding-error certificate decides the same argmax by integer comparisons alone from `S*Sx = 2^22`, at 13.8x the cost of the dense head (a proof, not a speedup);
- the exact sampler's law passes a chi-square test (200k draws per run, max 8.37 against the 11.07 critical value at df 5).

CI runs the deterministic benchmarks on a free runner and commits the raw output to [`bench-results/`](bench-results/); the real-model runs are manual dispatches. Runner timings swing up to ~2.7x between instances, so the docs quote within-run ratios and ranges - what runs where is in [Reproducibility and CI](#reproducibility-and-ci).

## Guarantees, and what they rest on

All guarantees are conditional on truthful inputs; the library checks what a skipping algorithm *can* check:

- Bounds must be correct - invalid bounds on unqueried experts/weights cannot be detected by a skipping algorithm.
- `expert_argmax` preserves the dense perturbed argmax (fixed tie rule), not a floating-point sampler; a quantized exponential LUT is not real softmax.
- `envelope_sample` preserves the integer-weight law under an ideal independent uniform integer RNG (default: `secrets.randbelow`); exceeding `cap` falls back to a fresh dense draw.
- `cdf_cert` checks fixed-index CDF membership, not top-p membership.
- `acquire` trusts the caller for a consistent snapshot and complete invalidation notifications.

The test suite asserts these properties exhaustively on small domains and by randomized cross-check against dense references (`tests/test_core.py`).

## Known limits

- The integer head is exact for the *quantized* head, not the float head: generated texts differ (`' Paris. It is the seat of the'` vs `' Paris. It is the largest of the'`).
- The machine is a shared 2-core laptop: absolute timings swing 2-3x between runs; only within-run ratios and runner numbers are quoted.
- The certified Python head at K = 1 costs one exact float64 GEMM plus bookkeeping: 2.3-3.9x faster than the dense int64 head, and 0.9-2.1x the float head across runner runs. Exactness of the GEMM holds while `max|w| * max|h| * H < 2^53` (checked per token; 3.2e10 for this head), with an int64 fallback beyond it.
- Memory: the K = 1 path keeps the int64 head and a float64 copy of it - 2 x 1.01 GiB for this head.
- Weight-only envelopes cannot shrink the O(V) scan: on this head they prune 0 of 151,936 tokens at k = 1 and k = 10 (cos ~ 0.03 at H = 896).
- One model, one quantisation, CPU only - no GPU path, no production inference claim. The wheel is pure Python; the XL kernels are benchmark artifacts.
- The certificate on a larger model is not measured: the LFM3-1.7B weights are cached (head 128000 x 2048, bf16) but their custom modeling code raises `KeyError: 'linear_attention'` with transformers 5.15.

## Reproducibility and CI

Every number in this file is produced by a script under [`benchmarks/`](benchmarks/), re-run in CI, and committed raw under [`bench-results/`](bench-results/). [`repro_manifest.py`](benchmarks/repro_manifest.py) re-checks 25 headline claims (sampler law, optimal order, core read counts, Freivalds, top-k support and evaluation counts, the dyadic relative L2 cited in the docs, certified generation, unit tests) against those files and exits 1 on any mismatch - a stale number in a doc fails CI.

- `tests.yml` - unit tests on Python 3.10 / 3.12 / 3.13, with and without numpy, plus Windows and macOS at 3.12.
- `benchmarks.yml` - deterministic benchmarks on every push touching code, docs or the workflow; `workflow_dispatch` with `real_model=true` adds the Qwen2.5-0.5B runs, `xl=true` adds the XL kernels. The results commit carries `[skip ci]`.
- `publish.yml` - PyPI trusted publishing (OIDC, no token stored) on a GitHub release. The PyPI-side publisher still has to be configured; 0.3.3 was uploaded with `twine`.

What runs where, and how to refresh it: [`bench-results/README.md`](bench-results/README.md).

## Repository layout

- `src/omega_inference/` - the reference library
- `tests/` - property-based / exhaustive tests
- `benchmarks/` - CPU comparisons and the external-model protocol; `learned_head.{c,py}` is fixed to one 8-expert, 96-token head architecture
- `bench-results/` - raw CI output, the files the documented numbers are checked against
- `docs/` - the static site (`index.html`), the research ledger (`research.md`) and per-experiment notes under `goal/`
- `demo/` - browser WASM CDF verifier: serve with `python -m http.server 8000`, open `/demo/`
- `examples/` - end-to-end use cases: exact sampling from a flash-backed LM head (`on_device_exact_sampling.py`), and a chat comparison of the standard head against the certified one on a real CPU model (`chat_compare.py`)
- `notebooks/` - Colab notebooks: a GPU one-run of the whole project (`colab_t4_full.ipynb`) and a lightweight GPU tour (`omega_inference_colab_gpu.ipynb`)
- `papers/` - LaTeX sources of the accompanying notes

No pretrained checkpoint is bundled; see [`benchmarks/EXTERNAL_MODEL_PROTOCOL.md`](benchmarks/EXTERNAL_MODEL_PROTOCOL.md) to run against a local licensed model.

## License & citation

Apache-2.0 for newly authored code (see [`NOTICE`](NOTICE) for third-party rights). For citation metadata see [`CITATION.cff`](CITATION.cff). The XL port of these kernels lives in [xeno-lang](https://github.com/bahira/xeno-lang); [xeno-u](https://github.com/bahira/xeno-u) is the C99/AVX2 pruning engine of the same family.

## S3 `OMEGA-XPV4-ROUTER` (`2026-12-21`)

Pure-Python (**zero NumPy required**) super-page branch-and-bound top-k router (`src/omega_inference/superpage.py`, exported from `omega_inference`):
- `needles-4096` (`k=5`): **`32/4 096` evals (`99.2%` saved, `127/128` pages pruned)**, `0.120 ms` vs `4.051 ms` brute (**`33.8×`**).
- `needles-16384` (`k=5`): **`64/16 384` evals (`99.6%` saved, `255/256` pages pruned)**, `0.264 ms` vs `14.652 ms` brute (**`55.5×`**).
- `uniform-4096` (loose `[-60, 60]` bounds): `4 096/4 096` (`0.0%` saved, `1.466 ms` vs `2.760 ms` brute, exact).
- Unit tests: **`27/27 OK`** (`2` optional NumPy tests skipped when NumPy is absent); read-count regression check PASS; stray `prof2.out` removed.
- Interactive page: **[bahira.github.io/omega-inference](https://bahira.github.io/omega-inference/)**.

## XENO 13-Site Ecosystem Observatory

| Repository | Layer | Live GitHub Pages |
| :--- | :--- | :--- |
| **[`bahira/bahira.github.io`](https://github.com/bahira/bahira.github.io)** | Central Hub (`M1`–`M10` & `S1`–`S10` + Fanfare) | **[bahira.github.io](https://bahira.github.io/)** |
| **[`bahira/xeno`](https://github.com/bahira/xeno)** | Lossless `BF16`, `XENO-PTE`, `XENO-LAZARUS`, `XPv4-ADAPTIVE`, CUDA | **[bahira.github.io/xeno](https://bahira.github.io/xeno/)** |
| **[`bahira/xeno-lang`](https://github.com/bahira/xeno-lang)** | `XL` v1.6.0 compiler (C99 / AVX-512 `vpternlogd` / CUDA `lop3` / WGSL) | **[bahira.github.io/xeno-lang](https://bahira.github.io/xeno-lang/)** |
| **[`bahira/xeno-osfs`](https://github.com/bahira/xeno-osfs)** | Transparent compressed VFS (`LD_PRELOAD` / Win32 IAT) & `XVM` | **[bahira.github.io/xeno-osfs](https://bahira.github.io/xeno-osfs/)** |
| **[`bahira/SpearVM`](https://github.com/bahira/SpearVM)** | CPU SIMD math, `SPUR-TERNLOG` W^X JIT (`299.38 GG/s`), `SPUR-KAN` | **[bahira.github.io/SpearVM](https://bahira.github.io/SpearVM/)** |
| **[`bahira/xeno-browser`](https://github.com/bahira/xeno-browser)** | Auto-hybrid browser, `PDF-SHIELD`, `GSUB-SHIELD`, `XMVP`, `H264-CNN` | **[bahira.github.io/xeno-browser](https://bahira.github.io/xeno-browser/)** |
| **[`bahira/kernel-forge`](https://github.com/bahira/kernel-forge)** | Exact Bernstein minimax proofs, `KILO-PDF`, `S1 VAEKTOR-CERTIFIED` | **[bahira.github.io/kernel-forge](https://bahira.github.io/kernel-forge/)** |
| **[`bahira/xeno-kernel`](https://github.com/bahira/xeno-kernel)** | Bare-metal UEFI x86-64 microkernel (QEMU/OVMF CI boot) + `XENO-BARE-BRAIN` (`B11`+`B12`) | **[bahira.github.io/xeno-kernel](https://bahira.github.io/xeno-kernel/)** |
| **[`bahira/Vaektor`](https://github.com/bahira/Vaektor)** | SE(3) `exp`/`log`/6×6 Jacobian (JS/C99/WASM) + `S2` branch-and-bound | **[bahira.github.io/Vaektor](https://bahira.github.io/Vaektor/)** |
| **[`bahira/omega-inference`](https://github.com/bahira/omega-inference)** | Exact integer decision certificates + `S3` super-page router | **[bahira.github.io/omega-inference](https://bahira.github.io/omega-inference/)** |
| **[`bahira/xeno-jepa`](https://github.com/bahira/xeno-jepa)** | BF16 JEPA + `S4` block-SO(3) Lie transport + `S5` certified rollouts | **[bahira.github.io/xeno-jepa](https://bahira.github.io/xeno-jepa/)** |
| **[`bahira/xeno-video`](https://github.com/bahira/xeno-video)** | Lossless screen-capture codec + `S6` CRC32C GF(2) tile self-healing | **[bahira.github.io/xeno-video](https://bahira.github.io/xeno-video/)** |
| **[`bahira/xeno-db`](https://github.com/bahira/xeno-db)** | Compressed columnar OLAP + `S7` certified exact `TOP-K` + `S8 PLATO-DB` + CRC32C | **[bahira.github.io/xeno-db](https://bahira.github.io/xeno-db/)** |

## DGX Spark CUDA (`OMEGA-LMHEAD` SuperPage on `GB10 sm_121`)

Zero-dependency CUDA C++17 `S3` SuperPage ball-bound pruned LM Head (`cuda/omega_lmhead_cuda.cu`, `SP_PAGE=32`) with exact Top-1 parity against dense baseline across `V=32768×D=1024` and `V=152064×D=4096`:

```bash
git pull && bash cuda/dgx_spark_bench.sh
```

CI compiles with real `nvcc` (`nvidia/cuda:12.4.0-devel-ubuntu22.04`) across `sm_80`, `sm_90`, and PTX `compute_90` (`.github/workflows/cuda-compile.yml`).
