# Release readiness

Status of omega-inference 0.2.0 (2026-12-12). Every "done" item was verified by a run,
not by reading the code.

## Done

| Gate | Evidence |
|---|---|
| Public repository | https://github.com/bahira/omega-inference |
| Unit tests | 12/12 green locally; CI matrix green (Python 3.10/3.12 x with/without numpy) |
| Coverage | 99%+ of `src/omega_inference` (`python -m coverage run -m unittest discover -s tests`) |
| Read-count regression guard | `benchmarks/core_microbench.py --check` against the committed baseline |
| Wheel + sdist | built, `twine check` PASSED, installed in a clean venv and exercised |
| PyPI | 0.1.0 and 0.2.0 published (https://pypi.org/project/omega-inference/) |
| GitHub release | v0.2.0 with wheel and sdist attached |
| Zenodo archive + DOI | https://zenodo.org/records/25246575 (concept DOI 10.5281/zenodo.25119791) |
| Docs site | https://bahira.github.io/omega-inference/ |
| XL kernel experiment | `benchmarks/xl/`, bit-identical to Python, benchmarked (`docs/goal/xl-benchmarks.md`) |

## Limits (not gates, but do not overclaim)

- The guarantees are conditional on truthful inputs (bounds, expert outputs,
  snapshots); a skipping algorithm cannot detect false bounds. Documented in the README.
- No external pretrained LLM was bundled; the learned-head benchmarks use trained
  checkpoints, and `benchmarks/EXTERNAL_MODEL_PROTOCOL.md` covers real models.
- The browser demo's WASM kernel is validated with Node (`demo/test_wasm.js`); the
  browser UI itself is not covered by an automated test.
- `expert_argmax` and the sampler have no XL port (they need callbacks and an RNG).
- Performance numbers are medians on a loaded machine; read counts are deterministic,
  timings are not.
- Version 0.2.0 on PyPI predates the packaging metadata cleanup (classifiers, project
  URLs, extras); it takes effect with the next release.
