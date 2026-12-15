# omega-inference

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25119791.svg)](https://zenodo.org/doi/10.5281/zenodo.25119791) [![PyPI](https://img.shields.io/pypi/v/omega-inference)](https://pypi.org/project/omega-inference/)

Research preview. Reference implementations of **exact integer decision certificates**, **bounded ensemble early stopping**, and **adaptive categorical sampling** — with machine-checkable guarantees instead of empirical speed claims. No claim of production LLM acceleration; native kernels and historical benchmarks are separate research artifacts.

## What's inside

Pure Python (stdlib only, Python ≥ 3.10), arbitrary-precision integers throughout; if [`numpy`](https://numpy.org) is installed, the margin table takes an exact int64 fast path (guarded by an overflow check, identical results, ~20-44x faster). Five public algorithms in [`src/omega_inference/core.py`](src/omega_inference/core.py):

| API | What it guarantees |
|---|---|
| `AffineModel` / `certify` / `verify` | Certified argmax of an affine score model over integer input boxes — a winner is proven correct for *every* completion of the unobserved inputs. |
| `acquire` | Adaptive observation via callback: reads inputs only until the winner is certified; supports retained observations and invalidation. `strategy="impact"` or `"greedy"` reorders the reads (greedy measured at 11-19% fewer reads on random instances). |
| `erasure_resistant` | Checks a certificate survives up to `t` erased observations. |
| `expert_argmax` | Exact winner of `sum(gᵢ·expertᵢ) + offsets` without evaluating all experts — skips experts while a bounded margin holds. Pass per-expert `boxes=(lo, hi)` (and optional integer `centers` for a tighter ball bound) instead of the shared radius. |
| `certified_topk` | A support of `k` tokens that provably contains the true top-k (the certificate for beam search / sampling), under the same bounds as `expert_argmax`, plus how many experts it evaluated. |
| `cdf_cert` / `support_cert` / `envelope_sample` / `EnvelopeSampler` | Rejection sampling against weight *envelopes* `[lo, hi]` that preserves the exact integer-weight law under an ideal uniform RNG (the class shares the envelope CDF across draws), plus certificates for top-k / rational top-p support. |

## Install & test

```sh
python -m pip install --no-build-isolation -e .
python -m unittest discover -s tests -v
python benchmarks/core_microbench.py --baseline benchmarks/core_baseline.json --check   # no regression in read counts
```

Optional extras: `pip install "omega-inference[numpy]"` for the exact numpy fast path,
`pip install "omega-inference[dev]"` for the test and release tooling. Changes are in
[CHANGELOG.md](CHANGELOG.md); how to report a security issue is in [SECURITY.md](SECURITY.md).

## Quickstart

```python
from omega_inference import AffineModel, acquire, expert_argmax, envelope_sample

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

## XL experiment: the core primitives as compiled kernels

The margin table (the hot primitive behind `certify`/`verify`), `acquire` (all three
strategies) and the envelope sampler were ported to
[XL](https://github.com/bahira/xeno-lang), a small AI-native language that compiles to C99,
in [`benchmarks/xl/`](benchmarks/xl/). All three are identical to the Python results
(same reads, same winners, same draws) and much faster (one full run on a loaded machine,
ratios move up to 3x with the load; full method and caveats in
[`docs/goal/xl-benchmarks.md`](docs/goal/xl-benchmarks.md)):

| d | C | pure Python | numpy | XL kernel | XL vs pure | XL vs numpy |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 32 | 79.7 ms | 9.50 ms | **0.194 ms** | 410x | 49x |
| 128 | 64 | 676 ms | 29.2 ms | **1.235 ms** | 548x | 24x |
| 256 | 128 | 7,254 ms | 185 ms | **18.04 ms** | 402x | 10x |

`acquire` (same read sequence as Python, 56-122 reads): XL is 79-187x faster than
Python. Envelope sampler (64 draws, same RNG stream): 5,410 draws/s in Python vs
1.87M draws/s in XL (345x). A hand-written 128-bit integer table (`I128`, exact
beyond 2^63) matches Python bit for bit at 6.7x the cost of the i64 table.

The margin table and `acquire` use i64 (XL has no built-in bigint, but
`margin_table_i128.xl` shows a 128-bit integer built from i64 words);
`expert_argmax` stays in Python (it needs expert callbacks).
What XL offers and what does not transfer is in
[`docs/goal/xl-applicability.md`](docs/goal/xl-applicability.md). Reproduce with:

```sh
python benchmarks/xl/run_xl_bench.py --xeno-lang <path to a xeno-lang checkout>
```

## Research notes

[`docs/research.md`](docs/research.md) indexes every experiment with its measured headline. On the real Qwen2.5-0.5B head (CPU):

- the full-vocabulary argmax (151,936 tokens) is *proven* exactly with a Kulisch accumulator in 2,133 s - no error term, exact rational arithmetic - and 450 s with the numpy-bucket version;
- a proven rounding-error certificate decides the same argmax by integer comparisons alone from `S*Sx = 2^22`, at 13.8x the cost of the dense head (a proof, not a speedup);
- the exact sampler's law passes a chi-square test (200k draws per run, max 8.37 against the 11.07 critical value at df 5).

CI runs the deterministic benchmarks on a free runner and commits the raw output to [`bench-results/`](bench-results/) (counts and exactness only - timings from a shared runner are not stable).

## Guarantees, and what they rest on

All guarantees are conditional on truthful inputs; the library checks what a skipping algorithm *can* check:

- Bounds must be correct — invalid bounds on unqueried experts/weights cannot be detected by a skipping algorithm.
- `expert_argmax` preserves the dense perturbed argmax (fixed tie rule), not a floating-point sampler; a quantized exponential LUT is not real softmax.
- `envelope_sample` preserves the integer-weight law under an ideal independent uniform integer RNG (default: `secrets.randbelow`); exceeding `cap` falls back to a fresh dense draw.
- `cdf_cert` checks fixed-index CDF membership, not top-p membership.
- `acquire` trusts the caller for a consistent snapshot and complete invalidation notifications.

The test suite asserts these properties exhaustively on small domains and by randomized cross-check against dense references (`tests/test_core.py`).

## Repository layout

- `src/omega_inference/` — the reference library
- `tests/` — property-based / exhaustive tests
- `benchmarks/` — CPU comparisons and the external-model protocol; `learned_head.{c,py}` is fixed to one 8-expert, 96-token head architecture
- `demo/` — browser WASM CDF verifier: serve with `python -m http.server 8000`, open `/demo/`
- `examples/` — end-to-end embedded use case: exact sampling from a flash-backed LM head (`on_device_exact_sampling.py`)
- `notebooks/` — Colab notebooks: a GPU one-run of the whole project (`colab_t4_full.ipynb`) and a lightweight GPU tour (`omega_inference_colab_gpu.ipynb`)
- `papers/` — LaTeX sources of the accompanying notes

No pretrained checkpoint is bundled; see [`benchmarks/EXTERNAL_MODEL_PROTOCOL.md`](benchmarks/EXTERNAL_MODEL_PROTOCOL.md) to run against a local licensed model.

## License & citation

Apache-2.0 for newly authored code (see [`NOTICE`](NOTICE) for third-party rights). For citation metadata see [`CITATION.cff`](CITATION.cff).
