<div align="center">

# `omega-inference`

**Exact Integer Decision Certificates, Bounded Ensemble Early Stopping, `S3` Super-Page Router & Adaptive Categorical Sampling**

[![tests](https://github.com/bahira/omega-inference/actions/workflows/tests.yml/badge.svg)](https://github.com/bahira/omega-inference/actions/workflows/tests.yml)
[![benchmarks](https://github.com/bahira/omega-inference/actions/workflows/benchmarks.yml/badge.svg)](https://github.com/bahira/omega-inference/actions/workflows/benchmarks.yml)
[![CUDA Compile](https://github.com/bahira/omega-inference/actions/workflows/cuda-compile.yml/badge.svg)](https://github.com/bahira/omega-inference/actions/workflows/cuda-compile.yml)
[![Shift-Left](https://github.com/bahira/omega-inference/actions/workflows/shift-left.yml/badge.svg)](https://github.com/bahira/omega-inference/actions/workflows/shift-left.yml)
[![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-Live%20Demo-22c55e?logo=github)](https://bahira.github.io/omega-inference/)
[![PyPI](https://img.shields.io/pypi/v/omega-inference)](https://pypi.org/project/omega-inference/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25119791.svg)](https://zenodo.org/doi/10.5281/zenodo.25119791)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![manifest](https://img.shields.io/badge/manifest-25%2F25-brightgreen.svg)](benchmarks/repro_manifest.py)
[![Ko-fi](https://img.shields.io/badge/Ko--fi-Sponsor-FF5E5B?logo=ko-fi&logoColor=white)](https://ko-fi.com/bahira)

**[Live Pages (`bahira.github.io/omega-inference`)](https://bahira.github.io/omega-inference/)** · **[Quickstart](#quick-start)** · **[Architecture](#architecture)** · **[Dashboard](#dashboard)** · **[Speed & Honest Scoreboard](#speed)** · **[Honest Limits](#honest-limits)**

<img src="docs/readme-hero.svg" alt="omega-inference: measured results" width="100%">

</div>

---

Research preview. Reference implementations of **exact integer decision certificates**, **bounded ensemble early stopping**, **adaptive categorical sampling**, and the **`S3` super-page router** — with machine-checkable guarantees instead of empirical speed claims. No claim of production LLM acceleration; native kernels and historical benchmarks are separate research artifacts.

## Architecture

```mermaid
flowchart LR
    IN["Bounded Boxes [lo, hi]<br/>+ AffineModel / Experts / OCH1"] --> CERT["certify() / acquire()<br/>Exact Integer Margins"]
    CERT --> TOPK["expert_argmax() / certified_topk()<br/>S3 Super-Page Branch & Bound"]
    CERT --> SAMP["envelope_sample() / cdf_cert()<br/>Exact Integer-Weight Law"]
    TOPK --> OUT["Verified Winner / Support<br/>(0 Recall Misses · 25/25 Manifest)"]
    SAMP --> OUT
```

## Quick Start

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

Python `3.10+`. Tests: `python -m unittest discover -s tests -v`. Read-count regression guard: `python benchmarks/core_microbench.py --baseline benchmarks/core_baseline.json --check`. Optional extras: `pip install "omega-inference[numpy]"`, `pip install "omega-inference[dev]"`. See [CHANGELOG.md](CHANGELOG.md) and [SECURITY.md](SECURITY.md).

## Dashboard

Every number below is produced by [`benchmarks/`](benchmarks/), mostly re-run in CI and committed raw to [`bench-results/`](bench-results/). Speed ledger: [`docs/goal/M33-speed-summary.md`](docs/goal/M33-speed-summary.md).

| Metric | Value |
| :--- | :--- |
| Unit tests | **`27/27 OK`** (`2` optional NumPy tests skipped without NumPy; legacy core: `23` pass) |
| Reproducibility manifest (docs vs raw CI output) | **`25/25`** |
| Certified top-1 on real `Qwen2.5-0.5B` head | exact, **`0` expert** evals (`K = 1`), `22 ms/token`, runner (prev: `38 ms`) |
| Certified top-k on same head (`k = 1 / 10 / 100`) | exact, **`22 / 31 / 31 ms`** at `K = 1` (`190 / 468 / 400 ms` at `K = 8`), median of 3, runner |
| Dyadic head (`OCH1`) on same head | **`8.04e-6`** relative L2 (`11`-bit head: `9.36e-3`), exact cert, `0` evals |
| Exact sampler law on real head (`df 18`) | `chi2` **`14.9`** (runner) / **`18.7`** at `200k` draws, crit `28.9` |
| `GGUF` (`Q8_0`) head | exact, `0` evals, `0.55%` relative L2 vs float head |
| Decode tok/s, runner: float / certified `K=1` / dense int | **`6.98 / 7.09 / 5.90`** (earlier: `7.10 / 6.23 / 3.72`; XL whole head `4.17`) |

## What's Inside

Pure Python (stdlib only, Python ≥ `3.10`), arbitrary-precision integers throughout; optional `numpy` enables an exact `int64` fast path (overflow-guarded, identical results, ~`20–44×` faster). Public API in [`src/omega_inference/`](src/omega_inference/):

| API | Guarantee |
| :--- | :--- |
| `AffineModel` / `certify` / `verify` | Certified argmax of affine scores over integer boxes — proven for *every* completion of unobserved inputs. |
| `acquire` | Adaptive observation via callback (`strategy="impact"` or `"greedy"`, `11–19%` fewer reads on random instances). |
| `erasure_resistant` | Checks a certificate survives up to `t` erased observations. |
| `expert_argmax` | Exact winner of `sum(gᵢ·expertᵢ) + offsets` skipping bounded experts; supports per-expert `boxes=(lo, hi)` + integer `centers`. |
| `certified_topk` | Support of `k` tokens provably containing the true top-k plus evaluation count. |
| `certified_topk_dyadic` / `write_head` / `read_head` / `dequant_head` | Exact certificate over `OCH1` (`m·2^e` per row, exact in `float64`). |
| `cdf_cert` / `support_cert` / `envelope_sample` / `EnvelopeSampler` | Rejection sampling against `[lo, hi]` preserving exact integer-weight law under ideal uniform RNG. |

## Speed

On `Qwen2.5-0.5B` (`V = 151,936`, `H = 896`), 8-token greedy generation with KV cache, GitHub runner (certified head picks the dense integer head's token every step, asserted):

| Method | Head ms/token | Tokens/s end-to-end |
| :--- | ---: | ---: |
| Float head (baseline) | `24.7` | **`6.98`** |
| Certified head (Python + numpy, `K = 1`) | `22.4` | **`7.09`** |
| Dense integer head | `50.9` | **`5.90`** |

*(Forward is `119 ms/token`, `bench-results/real/generate_real.txt`. Previous runner: `18.2 / 38.0 / 146.5 ms`, `7.10 / 6.23 / 3.72 tok/s`; XL whole head `167.1–263.6 ms`, `3.00–4.17 tok/s`, `certified_head_xl` `25.6–101.6 ms`, `5.84–10.17 tok/s`.)*

| Head Decision | Time | Against |
| :--- | :--- | :--- |
| Certified top-k, `K = 1` whole head (2 runs) | **`22–37 / 31–54 / 31–56 ms`** (`k = 1 / 10 / 100`) | `K = 8`: `190–215 / 468–528 / 400–475 ms` (`5.8–8.6× / 9.8–15× / 8.5–13×`) |
| XL certified pass (2 runs) | **`0.019–0.036 / 0.15–0.29 / 1.19–2.27 ms`** | `135–177×` Python pass |
| XL certified loop (2 runs) | **`6.5–11.7 ms`** | `13–14×` Python loop (`0.1 s`) |
| XL whole head (2 runs) | `31.9–105.7 ms` (`k = 10`) | `1.3–2.5×` Python+numpy `K = 8`; `1.0–2.0×` Python `K = 1` (`31–54 ms`) |
| Exact head matvec, cached `float64` GEMM | **`20.6–32.8 ms`** | `2.58–4.41×` numpy `int64` (`53.0–144.6 ms`); `float32` floor `10.8–16.2 ms` |

Batching: `int64` matmul is flat (`1.10–1.14×` at `B = 8/32`); exact `float64` BLAS with 16-bit limbs drops `821 → 106 ms/token` at `B = 32` (**`7.77×`**). Single-token `w.h` is exact in `float64` while `max|w| * max|h| * H < 2^53` (checked per token; `3.2e10` here).

### Verified Scoreboard (Including Negatives)

Full index: [`docs/research.md`](docs/research.md).

| Experiment | Result | Status |
| :--- | :--- | :--- |
| Certified top-1, real head, decode | same token as dense int; `21.7–38.0 ms/token` (`K = 1`), `0` expert evals | exact, `2.3–3.8×` vs dense int; float `0.9–2.1×` |
| Certified top-k, real head | exact at `k = 1 / 10 / 100`; `22 / 31 / 31 ms` (`K = 1`) vs `190 / 468 / 400 ms` (`K = 8`) | exact, `5.8–15×` faster at `K = 1` |
| XL whole head vs Python `K = 1` | `31.9–105.7 ms` vs `31–54 ms` (`k = 10`) | Python `K = 1` wins (`1.0–2.0×`) |
| Center-ball bound vs exact box | no shard gained, `6–30×` the time | **loses** |
| Speculative decoding with lazy verifier | verifier evaluates every shard per draft | **rejected** |
| Batching (`int64`) / exact BLAS | `1.10–1.14×` (`int64`) / **`7.77×`** (`B = 32`, BLAS) | marginal / wins |
| `GGUF Q8_0` head / sampler law | exact, `0` evals / `chi2 14.9` (`df 18`), `18.7` at `200k` | works / consistent |
| `envelope_sample` before `EnvelopeSampler` | `20k` draws did not finish in an hour | fixed: `46 s` |
| Exact head matvec, cached `float64` GEMM | `20.6–32.8 ms` vs `int64` `53.0–144.6 ms` | wins, `2.58–4.41×` |

## XL Port (`benchmarks/xl/`)

| `d` | `C` | Pure Python | NumPy | XL Kernel | XL vs Pure | XL vs NumPy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `64` | `32` | `3.36 ms` | `0.56 ms` | **`0.0190 ms`** | `177×` | `29×` |
| `128` | `64` | `25.72 ms` | `2.08 ms` | **`0.1529 ms`** | `168×` | `14×` |
| `256` | `128` | `197.94 ms` | `12.87 ms` | **`1.1879 ms`** | `167×` | `11×` |

`acquire` (`56–122` reads): XL `51–118×` vs Python. Envelope sampler (`64` draws): `128k` vs `23.3M draws/s` (`182×`). Hand-written `I128` matches Python bit-for-bit at `5.4×` cost of `i64`. Reproduce:

```sh
python benchmarks/xl/run_xl_bench.py --xeno-lang <path to xeno-lang>
python benchmarks/xl/run_topk_bench.py --xeno-lang <path to xeno-lang>
```

## S3 `OMEGA-XPV4-ROUTER` (`2026-12-21`)

Pure-Python (**zero NumPy required**) super-page branch-and-bound top-k router (`src/omega_inference/superpage.py`, exported from `omega_inference`):

- `needles-4096` (`k=5`): **`32/4 096` evals (`99.2%` saved, `127/128` pages pruned)**, `0.120 ms` vs `4.051 ms` brute (**`33.8×`**).
- `needles-16384` (`k=5`): **`64/16 384` evals (`99.6%` saved, `255/256` pages pruned)**, `0.264 ms` vs `14.652 ms` brute (**`55.5×`**).
- `uniform-4096` (loose `[-60, 60]` bounds): `4 096/4 096` (`0.0%` saved, `1.466 ms` vs `2.760 ms` brute, exact).
- Unit tests: **`27/27 OK`** (`2` optional NumPy tests skipped without NumPy); read-count regression check PASS.

### DGX Spark CUDA (`OMEGA-LMHEAD` SuperPage on `GB10 sm_121`)

Zero-dependency CUDA C++17 `S3` SuperPage ball-bound pruned LM Head (`cuda/omega_lmhead_cuda.cu`, `SP_PAGE=32`, shapes `V=32768×D=1024` and `V=152064×D=4096`). CI compiles with real `nvcc` (`nvidia/cuda:12.4.0-devel-ubuntu22.04`) across `sm_80`, `sm_90`, and PTX `compute_90` (`.github/workflows/cuda-compile.yml`).

```bash
git pull && bash cuda/dgx_spark_bench.sh
```

## Research Notes & Guarantees

On the real `Qwen2.5-0.5B` head (CPU): full-vocab argmax (`151,936` tokens) proven exactly with a Kulisch accumulator in `2,133 s` (`450 s` numpy-bucket); proven rounding-error certificate from `S*Sx = 2^22` at `13.8×` dense head cost (proof, not speedup); sampler law passes `chi2` (`max 8.37` vs `11.07` at `df 5`, `200k` draws).

All guarantees assume truthful inputs: invalid bounds on unqueried experts/weights cannot be detected by a skipping algorithm; `expert_argmax` preserves the dense perturbed argmax (fixed tie rule); `envelope_sample` relies on an ideal uniform integer RNG (default `secrets.randbelow`); `cdf_cert` checks fixed-index CDF membership, not top-p; `acquire` trusts caller snapshot consistency.

## Honest Limits

- The integer head is exact for the *quantized* head, not the float head (`' Paris. It is the seat of the'` vs `' Paris. It is the largest of the'`).
- Shared 2-core laptop timings swing `2–3×` between runs; `speed_small.py` swung `11–35×` without code change (not cited as a comparison).
- Memory at `K = 1` keeps both `int64` and `float64` copies (`2 × 1.01 GiB` for this head).
- Weight-only envelopes prune `0 / 151,936` tokens at `k = 1` and `k = 10` (`cos ~ 0.03` at `H = 896`).
- One model, one quantisation, CPU only for the Python wheel; `LFM3-1.7B` custom modeling code raises `KeyError: 'linear_attention'` with `transformers 5.15`.
- Note: `xeno-u` is archived and consolidated into [`bahira/xeno`](https://github.com/bahira/xeno).

## Reproducibility, CI & Layout

- [`benchmarks/repro_manifest.py`](benchmarks/repro_manifest.py) re-checks `25` headline claims against raw [`bench-results/`](bench-results/) CI outputs.
- Workflows: `tests.yml` (Py `3.10/3.12/3.13`, with/without numpy, Win/macOS), `benchmarks.yml`, `cuda-compile.yml`, `pages.yml`, `shift-left.yml`, `publish.yml`.
- Layout: `src/omega_inference/`, `tests/`, `benchmarks/`, `bench-results/`, `docs/`, `demo/` (WASM CDF verifier), `examples/`, `notebooks/`, `papers/`.

## License & Citation

`Apache-2.0` (see [`NOTICE`](NOTICE) and [`CITATION.cff`](CITATION.cff)).

## XENO 20-Site Ecosystem Observatory

| Repository | Layer | Live GitHub Pages |
| :--- | :--- | :--- |
| **[`bahira/bahira.github.io`](https://github.com/bahira/bahira.github.io)** | Central Silicon Studio Hub (14 zero-import WASMs) | **[bahira.github.io](https://bahira.github.io/)** |
| **[`bahira/xeno`](https://github.com/bahira/xeno)** | Lossless `BF16`, `DS41-Fast`, `SimpleLoop` `LoopKV`, CUDA | **[bahira.github.io/xeno](https://bahira.github.io/xeno/)** |
| **[`bahira/xeno-lang`](https://github.com/bahira/xeno-lang)** | `XL v1.6.0` (`@packed`, `@warp_reduce`, `@kulisch`, `--cuda-graph`, `wasm32`) | **[bahira.github.io/xeno-lang](https://bahira.github.io/xeno-lang/)** |
| **[`bahira/xeno-osfs`](https://github.com/bahira/xeno-osfs)** | Transparent VFS (`LD_PRELOAD` / Win32 IAT) & `XVM v1`–`v6` | **[bahira.github.io/xeno-osfs](https://bahira.github.io/xeno-osfs/)** |
| **[`bahira/SpearVM`](https://github.com/bahira/SpearVM)** | CPU SIMD math, `SPUR-TERNLOG` W^X JIT, DFlash2 & LFlash | **[bahira.github.io/SpearVM](https://bahira.github.io/SpearVM/)** |
| **[`bahira/xeno-browser`](https://github.com/bahira/xeno-browser)** | Auto-hybrid browser, `PDF-SHIELD`, `GSUB-SHIELD`, `XMVP` | **[bahira.github.io/xeno-browser](https://bahira.github.io/xeno-browser/)** |
| **[`bahira/kernel-forge`](https://github.com/bahira/kernel-forge)** | Exact Bernstein minimax proofs, `KILO-PDF`, `S1` | **[bahira.github.io/kernel-forge](https://bahira.github.io/kernel-forge/)** |
| **[`bahira/xeno-kernel`](https://github.com/bahira/xeno-kernel)** | Bare-metal UEFI x86-64 microkernel (QEMU/OVMF) | **[bahira.github.io/xeno-kernel](https://bahira.github.io/xeno-kernel/)** |
| **[`bahira/Vaektor`](https://github.com/bahira/Vaektor)** | SE(3) `exp`/`log`/6×6 Jacobian (`AGPL-3.0-only`) | **[bahira.github.io/Vaektor](https://bahira.github.io/Vaektor/)** |
| **[`bahira/omega-inference`](https://github.com/bahira/omega-inference)** | Exact integer decision certs + `S3` router (`Apache-2.0`) | **[bahira.github.io/omega-inference](https://bahira.github.io/omega-inference/)** |
| **[`bahira/xeno-jepa`](https://github.com/bahira/xeno-jepa)** | BF16 JEPA + `S4` block-SO(3) + `S5` certified rollouts | **[bahira.github.io/xeno-jepa](https://bahira.github.io/xeno-jepa/)** |
| **[`bahira/xeno-video`](https://github.com/bahira/xeno-video)** | `.xv v2` (`I-LZ`/`P-LZ`), `XSV1 v2`, `S6` GF(2) self-healing | **[bahira.github.io/xeno-video](https://bahira.github.io/xeno-video/)** |
| **[`bahira/xeno-db`](https://github.com/bahira/xeno-db)** | Columnar OLAP + `S7` exact `TOP-K` + `S8 PLATO-DB` | **[bahira.github.io/xeno-db](https://bahira.github.io/xeno-db/)** |
| **[`bahira/superspear`](https://github.com/bahira/superspear)** | Symbolic regression (`143` kernels / `90` fast slots) + PULSE v2 | **[bahira.github.io/superspear](https://bahira.github.io/superspear/)** |
| **[`bahira/experiments`](https://github.com/bahira/experiments)** | Open lab & Paper 1 track (`TMLR`/`ICML 2027`) | **[bahira.github.io/experiments](https://bahira.github.io/experiments/)** |
| **[`bahira/xeno-showcase`](https://github.com/bahira/xeno-showcase)** | Public showcase — every claim with raw command/stdout | **[bahira.github.io/xeno-showcase](https://bahira.github.io/xeno-showcase/)** |
| **[`bahira/xeno-audit-cli`](https://github.com/bahira/xeno-audit-cli)** | Readiness audit & receipt-grounding hard-veto CLI | **[bahira.github.io/xeno-audit-cli](https://bahira.github.io/xeno-audit-cli/)** |
| **[`bahira/xeno-arch`](https://github.com/bahira/xeno-arch)** | `XIB-v4` breakthroughs B1–B9 (`AGPL-3.0-only`) | **[bahira.github.io/xeno-arch](https://bahira.github.io/xeno-arch/)** |
| **[`bahira/xeno-olap-wasm`](https://github.com/bahira/xeno-olap-wasm)** | Browser-native compressed columnar OLAP WASM | **[bahira.github.io/xeno-olap-wasm](https://bahira.github.io/xeno-olap-wasm/)** |
| **[`bahira/xpv4-quantum-d128`](https://github.com/bahira/xpv4-quantum-d128)** | Exact Pauli-Z ground state & Gibbs (`AGPL-3.0-only`) | **[bahira.github.io/xpv4-quantum-d128](https://bahira.github.io/xpv4-quantum-d128/)** |
