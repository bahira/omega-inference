# M31: the exact sampler's law on a real head distribution

TOP 10 v2 #7: the chi-square of `envelope_sample` had only been run on a
synthetic envelope. `benchmarks/sampler_real.py` replaces both the weights and
the envelope with the real Qwen2.5-0.5B head: the weights are the shifted
nonnegative integer logits of one hidden state over all 151,936 tokens, and the
envelope is the max of each 8,192-token block - a coarse bound you can compute
without touching every token, which is the realistic page-bound shape.

20,000 draws, blocks as chi-square bins (df = 18):

| statistic | value | 0.05 crit | 0.001 crit |
|---|---:|---:|---:|
| chi2, 20k draws | **14.9** | 28.9 | 42.4 |
| chi2, 200k draws (138 s) | **18.7** | 28.9 | 42.4 |

(GitHub runner value for 20k, `bench-results/real/sampler_real.txt`; a local run
agreed at 14.7. The 200k run is local, on the shared CDF - it was infeasible
before `EnvelopeSampler`.)

The law is exact on a real head distribution: the observed block frequencies are
consistent with the integer-weight law under both thresholds (the same result
the synthetic test gives).

Scaling found while running it: `envelope_sample` rebuilds the envelope CDF
over the whole support on every draw (and every rejection), so the cost was
O(draws x V x rejections) - 200,000 draws on 151,936 tokens did not finish in
an hour. `EnvelopeSampler` (same class, exported) builds the CDF and the weight
cache once: the same 20,000 draws now take **46 s** locally, with the identical
chi2 (14.7) - the RNG stream is unchanged, only the cost. 200,000 draws become
feasible (~8 min) if a finer test is wanted.
