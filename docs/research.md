# Research index

Every experiment in this project, with its measured headline and its write-up.
Only numbers that come from a run are listed; the full method and caveats are in
each linked document.

| # | Experiment | Headline (measured) | Where |
|---|---|---|---|
| 1 | Adaptive acquisition ordering (`impact`, `greedy`) | `greedy` reads 11-19% fewer inputs than a fixed order, `impact` 2-10%, same winners | [`goal/experiments.md`](goal/experiments.md) |
| 2 | Per-expert boxes and centers in `expert_argmax` | 4% fewer expert evaluations; the ball bound adds ~nothing on uniform data | [`goal/experiments.md`](goal/experiments.md) |
| 3 | Incremental margin table | ~18x faster than recomputing the table for the same read sequence (d=64, C=32) | [`goal/experiments.md`](goal/experiments.md) |
| 4 | Exact C kernel for the learned head | 97-99% fewer expert evaluations, 0 mismatches against the exact dense argmax | [`goal/experiments.md`](goal/experiments.md) |
| 5 | Real Qwen2.5-0.5B head | exact argmax with bounded skipping; the bound is too loose to skip much on a real head | [`goal/experiments.md`](goal/experiments.md) |
| 6 | Exact sampling from a flash-backed head | ~220x faster than dense at p50, 1 page read per draw, exact law verified over 5000 draws | [`goal/experiments.md`](goal/experiments.md) |
| 7 | Core optimization pass (Python + optional numpy) | margin table 2.1x pure Python / 19.7-44x with numpy; `acquire` 4.6-21.7x; read counts unchanged | [`goal/experiments.md`](goal/experiments.md) section 10 |
| 8 | XL (xeno-lang) kernels | margin table 402-548x vs pure Python (10-49x vs numpy), `acquire` 79-187x with identical reads, exact sampler 345x (same draws); a hand-written 128-bit integer table is exact 13x beyond 2^63 at 6.7x the i64 cost | [`goal/xl-benchmarks.md`](goal/xl-benchmarks.md) |
| 9 | Token decoding on Qwen2.5-0.5B | 3.58 tok/s baseline on CPU; the head is 18.5% of a step (ceiling x1.23); the certified head loop is 0.15 tok/s | [`goal/experiments.md`](goal/experiments.md) section 11 |
| 10 | Proven float argmax with integer-only arithmetic | the Qwen2.5-0.5B head argmax is *proven* from S*Sx = 2^23 with a proven rounding-error term; 0 interval violations vs exact rational scores | [`goal/experiments.md`](goal/experiments.md) section 12 |
| 11 | Freivalds verification of a margin table | O(dC + C^2) check with one-sided error 1/q: 37-62x faster than pure-Python recompute, 2.5-5.5x vs numpy; measured rejection rates match the predictions | [`goal/M10-freivalds.md`](goal/M10-freivalds.md) |

## Supporting documents

- [`goal/inspiration.md`](goal/inspiration.md): which ideas from the other `bahira`
  repositories were retained, and where each applies.
- [`goal/xl-survey.md`](goal/xl-survey.md): what XL offers (language, compiler,
  runtime, benchmark methodology).
- [`goal/xl-applicability.md`](goal/xl-applicability.md): what transfers to
  omega-inference and what does not.
- [`PUBLICATION.md`](PUBLICATION.md): the public artifacts (PyPI, DOI, releases).

## Reproduce

```sh
python -m pip install --no-build-isolation -e .
python -m unittest discover -s tests -v
python benchmarks/core_microbench.py --baseline benchmarks/core_baseline.json --check
python benchmarks/xl/run_xl_bench.py --xeno-lang <path to a xeno-lang checkout>
```
