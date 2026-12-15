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
| chi2 | **14.9** | 28.9 | 42.4 |

(GitHub runner value, `bench-results/real/sampler_real.txt`; a local run agreed
at 14.7.)

The law is exact on a real head distribution: the observed block frequencies are
consistent with the integer-weight law under both thresholds (the same result
the synthetic test gives).

Scaling limit found while running it: `envelope_sample` rebuilds the envelope CDF
over the whole support on every draw (and every rejection), so the cost is
O(draws x V x rejections). At 200,000 draws on 151,936 tokens it did not finish in
an hour; 20,000 draws is what is feasible. The exact sampler is correct, but a
real-scale chi-square needs a sampler whose envelope CDF is built once (or a
page-level envelope), which is the next lever if this path matters.
