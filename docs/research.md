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
| 10 | Proven float argmax with integer-only arithmetic | the Qwen2.5-0.5B head argmax is *proven* from S*Sx = 2^22 with a proven rounding-error term; 0 interval violations vs exact rational scores | [`goal/experiments.md`](goal/experiments.md) section 12 |
| 11 | Freivalds verification of a margin table | O(dC + C^2) check with one-sided error 1/q: 37-62x faster than pure-Python recompute, 2.5-5.5x vs numpy; measured rejection rates match the predictions; k rounds give q^-k (measured) and cost 0.7-0.9 ms with the numpy projection | [`goal/M10-freivalds.md`](goal/M10-freivalds.md) |
| 12 | Kulisch exact LM-head scores | exact scores (no error term) confirm the M8 interval with 0/164 violations and use only 6-12% of it; the full 151,936-token scan ran in 36 min and the exact argmax equals the float argmax | [`goal/M9-kulisch.md`](goal/M9-kulisch.md) |
| 13 | XL float kernels | XL's SIMD matcher fires on 5 of 6 float loops: 1.65-2.20x over GCC's SSE on reductions, 4.7-6.0x over scalar; the softmax `exp` pass is not vectorized | [`goal/M11-xl-float.md`](goal/M11-xl-float.md) |
| 14 | Vocabulary reordering before paging | SimHash+Gray order evaluates 1.0-1.1 points fewer tokens than a projection sort (97.5% vs 98.5% at page size 32) and cuts the widest page by 8-13%, though the mean page width does not shrink | [`goal/M13-reorder.md`](goal/M13-reorder.md) |
| 15 | Optimal adaptive read order | exact minimax DP on small instances: `greedy` is within 2.5% of the optimal expected reads (1.98 vs 1.93) and equal in the worst case (5), so scheduling has little left | [`goal/M21-optimal-order.md`](goal/M21-optimal-order.md) |
| 16 | Exact sampler law (chi-square) | 200k draws per run, 5 seeds, caps 64/2/0 (the fallback included): every chi-square below the 0.05 critical value (max 8.37 vs 11.07, df 5) | [`../benchmarks/sampler_chi2.py`](../benchmarks/sampler_chi2.py) |
| 17 | XL int64 kernels | XL emits no i64 SIMD (its backend only knows f32/i32); gcc's auto-vectorizer gives 1.17-2.29x on the max, and the dot is memory-bound | [`goal/M18-xl-int64.md`](goal/M18-xl-int64.md) |
| 18 | Numpy-bucket Kulisch exact dot | 5.3x faster (94 to 500 tokens/s), 0 mismatches on 200 adversarial rows and on the real head; the full-vocabulary scan then ran in 450 s with the exact argmax = the float argmax | [`goal/M20-kulisch-numpy.md`](goal/M20-kulisch-numpy.md) |
| 19 | Certificate proof rate | 15/24 prompts proven at S*Sx=2^22, 18/24 at 2^24, winner = float64 argmax 24/24; every failure is flat (top-2 gap <= 0.34 vs >= 0.63 for proofs), and a split sweep shows the budget belongs in S, not Sx | [`goal/M17-proof-rate.md`](goal/M17-proof-rate.md) |
| 20 | Certificate compiled in C | identical certificate fields to Python (a non-proving case included), ~10x faster (1360 -> 129 ms), 1.7-2.1x the dense float head with int64; with int32 operands (exact int64 accumulation) 0.91-1.17x the dense head on the laptop (1.29x on a clean CI runner) and `-mavx2` gives 1.7-2.5x over the plain build there only | [`goal/M22-cert-c.md`](goal/M22-cert-c.md) |
| 21 | Real-head expert skipping | K=8 shards of the Qwen head, corrected center bound: 24/24 winners exact on all 8 prompts (CI runner), 42% of shards skipped on average; the ball bound never beat the box; wall time 110x the dense float head, exactness does not yet buy speed | [`goal/M19-skip-real.md`](goal/M19-skip-real.md) |
| 22 | Where the skipping time goes | with a fast contiguous evaluator: shard evals are 0.3-1.3 s of a 23-57 s total (~99% is the pure-Python slack bookkeeping in `expert_argmax`); a cheap Cauchy-Schwarz box is ~20x faster to build but too loose (0 shards skipped) | [`goal/M23-skip-fast.md`](goal/M23-skip-fast.md) |
| 23 | Numpy bookkeeping in `expert_argmax` | int64 arrays end to end under a proven overflow guard: bookkeeping 22-56 s -> 1.6-6.5 s on the real head (3-20x, load-dependent), same winners; three real bugs found (late-bound box, inverted skip test, quadratic guard) | [`goal/M23-skip-fast.md`](goal/M23-skip-fast.md) |
| 24 | Certified top-k on the real head | `certified_topk`: the support always contains the dense top-k (k = 1, 10, 100); 0/8 shards evaluated at k=1, 6/8 at k=100, 8/8 at k=10; 1.3-9.6 s on a GitHub runner | [`goal/M24-topk-real.md`](goal/M24-topk-real.md) |
| 25 | The certificate on another architecture | OPT-125M through the same benchmark: exact winner, sound boxes, **1/8** shards evaluated with the exact box (Cauchy-Schwarz again skips nothing) - nothing in the method is Qwen-specific | [`goal/M25-cross-model.md`](goal/M25-cross-model.md) |
| 26 | certified_topk's bookkeeping in XL | the pass (split + k-th best + exclusion) as an XL kernel: 6-16 ms vs 3-13 s in Python, identical (v, i, excluded) on the real head; the whole loop: 82-315 ms vs 4.9-109 s (60-580x, depending on the Python baseline), same support and evaluation count; the whole head (int32 matvec + boxes + loop) in one kernel: 648 ms vs 4.46 s (6.9x). The check caught a real heap bug | [`goal/xl-benchmarks.md`](goal/xl-benchmarks.md) |
| 27 | Decode tokens/s: float vs dense int vs certified | real greedy generation with a KV cache: the certified head picks the dense integer head's token every step (0 shard evaluations at k=1). GitHub runner tok/s, two runs: float 12.43 / 7.81, XL whole certified head **6.19 / 7.02**, dense int 5.19 / 6.47, Python certified 4.34 / 3.13 - the certified decision through XL beats the uncertified integer head in both | [`goal/M26-decode-tps.md`](goal/M26-decode-tps.md) |
| 28 | Numpy bookkeeping in certified_topk | int64 arrays under the magnitude guard: 109 s -> 3.8-5.4 s on the real head (20-29x), same support and evaluation count as the pure path (asserted) | [`goal/M24-topk-real.md`](goal/M24-topk-real.md) |
| 29 | Speculative decoding: does the certificate pay? | no, on a dense head: the magnitude-only lazy verifier evaluates **8/8 shards at every draft token** (the bound never proves the argmax without a shard score), 23.4 s against 2.8 s dense and 7.8 s with exact boxes. A MoE head (one expert per shard) is the shape that would fit; none is runnable here | [`goal/M27-speculative.md`](goal/M27-speculative.md) |
| 30 | The certified head on a real GGUF head | a minimal GGUF v3 reader extracts `output.weight` (Q8_0) from a llama.cpp quantized file: 0.55% relative L2 vs the transformers lm_head, and the certificate is exact (0 shard evaluations) on it. No float checkpoint needed to build the integer head | [`goal/M28-gguf.md`](goal/M28-gguf.md) |
| 31 | The batched certificate: per-token cost vs B | GitHub runner: 106.1 ms/token at B=1, 96.5 at B=8 (1.10x), 93.2 at B=32 (1.14x) - the weight stream is NOT shared because numpy's integer matmul is not a blocked BLAS, and the O(B V log V) bookkeeping grows with B. Support and shard count identical to the single call (asserted). The same exact product via float64 BLAS (16-bit limbs, asserted equal): 2.95x at B=32 (596 -> 202 ms/token), flat in int64 - the ceiling was the kernel, not the algorithm | [`goal/M29-batch.md`](goal/M29-batch.md) |
| 32 | Center ball vs exact box in certified_topk | no shard gained: 0/8 and 8/8 with or without the ball, at 6-30x the time (1.3 s vs 43 ms at k=1, 7.4 s vs 1.2 s at k=10, GitHub runner). The geometry does not buy skipping on a dense head | [`goal/M30-centers.md`](goal/M30-centers.md) |
| 33 | Exact sampler law on a real head | block-max envelope, df 18: chi2 **14.9** at 20k draws (runner; 14.7 locally) and **18.7** at 200k (138 s, local) against 28.9 / 42.4 critical values - the exact law holds on a real distribution, not only the synthetic envelope. `EnvelopeSampler` shares the envelope CDF: 20k draws in 46 s instead of a 1 h timeout, identical chi2 | [`goal/M31-sampler-real.md`](goal/M31-sampler-real.md) |
| 34 | The certified head's speed: numpy end to end, argmax at k=1, incremental split | runner, small head (V=16384): certified k=1 **5.2 ms** and k=10 14.2 ms against a 0.97 ms dense argmax (277 ms before, locally). `p` stays int64, the exclusion is a boolean mask, the live-shard sum is maintained, the guard falls back to the exact Python path once; real head top-k 22 ms / 3.2 s / 2.4 s for k = 1 / 10 / 100 | [`goal/M32-certified-speed.md`](goal/M32-certified-speed.md) |
| 35 | Can weight-only envelopes prune the certified head? | no: on the real Qwen2.5-0.5B head, Cauchy-Schwarz and L1*Linf bounds exclude **0 of 151,936** tokens at k=1 and k=10 (cos ~ 0.03 at d=896 makes the bound 10-30x the score). The bound round is 112x cheaper than the matvec but prunes nothing, so a norm-only index cannot shrink the O(V) scan | [`goal/M34-pioneer.md`](goal/M34-pioneer.md) |
| 36 | The exact BLAS head at B=1 | **0.08x**: 7,528 ms vs the int64 matmul's 629 ms on the real head (bit-exact, asserted) - the 1 GB limb conversions dominate when no second row shares the stream; BLAS stays for batches (7.77x at B=32). The single-token head stays on int64 | [`goal/M34-pioneer.md`](goal/M34-pioneer.md) |
| 37 | A dyadic head format: exact float dequantisation | `w = m*2**e` is exact in float64, so a head written this way makes the float head the certified head (the quantization gap disappears by construction); on the real head it is **8.06e-6** relative L2 vs the float head (the 11-bit uniform head: 9.38e-3), exponents spanning 3 bits, and the certificate is exact with 0 shard evaluations (472 ms vs 131 ms for the quantized path, loaded machine - exactness, not speed). Implemented: `write_head`/`read_head` (OCH1), `dequant_head`, `certified_topk_dyadic`, 5 unit tests incl. a `fractions.Fraction` oracle | [`goal/M34-pioneer.md`](goal/M34-pioneer.md) |
| 38 | The exact head matvec through a cached float64 GEMM | **7.78x**: 62.6 ms against numpy's int64 matmul 486.9 ms on the real head, bit-exact (asserted), within 1.4x of the inexact float32 floor (46.2). Exact while max|w|*max|h|*H < 2^53 (3.2e10 for this head, checked per token); the limb split stays for the rest. The float64 copy is built once - the per-call split was the 0.08x failure | [`goal/M34-pioneer.md`](goal/M34-pioneer.md) |
| 39 | A dense head is one expert | the per-shard boxes sum to the whole-head box, so `certified_topk` at K=1 decides identically while one BLAS GEMM replaces 8 small ones: **127 ms vs 320 ms** per decision (loaded), same support, 0 evaluations. Plus: no Python-int round trip of an integer offsets array on the numpy path, and a uint64 array above int64 is refused, not wrapped. The chat's certified head: 1634 -> 535 -> **125 ms/token** | [`goal/M34-pioneer.md`](goal/M34-pioneer.md) |

## Supporting documents

- [`goal/inspiration.md`](goal/inspiration.md): which ideas from the other `bahira`
  repositories were retained, and where each applies.
- [`goal/xl-survey.md`](goal/xl-survey.md): what XL offers (language, compiler,
  runtime, benchmark methodology).
- [`goal/xl-applicability.md`](goal/xl-applicability.md): what transfers to
  omega-inference and what does not.
- [`goal/M12-repos-survey.md`](goal/M12-repos-survey.md): techniques from the other
  `bahira` repositories, ranked, with the ones tested and rejected.
- [`PUBLICATION.md`](PUBLICATION.md): the public artifacts (PyPI, DOI, releases).

## Reproduce

```sh
python -m pip install --no-build-isolation -e .
python -m unittest discover -s tests -v
python benchmarks/core_microbench.py --baseline benchmarks/core_baseline.json --check
python benchmarks/xl/run_xl_bench.py --xeno-lang <path to a xeno-lang checkout>
```
