# Publication record

All public artifacts of omega-inference, verified on 2026-12-12.

| Artifact | Where | Status |
|---|---|---|
| Source + history | https://github.com/bahira/omega-inference | public, `main` |
| Release | https://github.com/bahira/omega-inference/releases/tag/v0.1.0 (wheel attached) | published |
| Release v0.2.0 | https://github.com/bahira/omega-inference/releases/tag/v0.2.0 (wheel attached) | published |
| Release v0.3.0 | https://github.com/bahira/omega-inference/releases/tag/v0.3.0 | published |
| Release v0.3.2 | https://github.com/bahira/omega-inference/releases/tag/v0.3.2 | published (v0.3.1 has no tag: its code state was never committed - it was superseded by 0.3.2, which fixes its import without numpy) |
| Release v0.3.3 | https://github.com/bahira/omega-inference/releases/tag/v0.3.3 | published (wheel + sdist attached) |
| Package | https://pypi.org/project/omega-inference/ (`pip install omega-inference`) | published, verified: 0.1.0, 0.2.0 and 0.3.3 (https://pypi.org/project/omega-inference/0.3.3/) |
| Archive + DOI | https://zenodo.org/records/25283593 - **DOI 10.5281/zenodo.25283593** (concept DOI 10.5281/zenodo.25119791; previous version: records/25248017) | published (source tarball + wheel, Apache-2.0) |
| One-run notebook | https://colab.research.google.com/github/bahira/omega-inference/blob/main/notebooks/colab_t4_full.ipynb | executed on T4 (13/13 cells) |
| Papers (sources) | `papers/` (Certified Stochastic Inference, Learning to Prove, Vocabulary Horizon) | in repo |

## X: posted

Thread live: https://x.com/RomainAbdelAal/status/2131741101455278278 (root + 3 replies: acquisition, expert evals, incremental margins)

**Reply to add (amplification, post yourself):**

> And the most concrete number: exact sampling from a 0.5B LM head that lives on flash - 0.8 ms instead of 146 ms, the same exact law, one page read instead of 545 MB.
> Papers: https://github.com/bahira/omega-inference/tree/main/papers
> Honest limit: on dense weights, exact bounds prune almost nothing for argmax.

## Cross-post drafts

**Reddit r/MachineLearning** (link post or text post)

Title: `omega-inference: certified early stopping for bounded neural ensembles (exact integer decisions, not approximate early exits)`

> We released a research preview of omega-inference: given bounded experts (or bounded features), it computes the argmax exactly while evaluating only what is needed to prove it - the answer is certified for every completion of the unobserved inputs.
>
> What is measured in the repo: adaptive acquisition cuts 11-19% of feature reads versus fixed order with 0 mismatches against a dense oracle; the exact C kernel skips 97-99% of expert evaluations on trained heads; exact sampling from a flash-backed 0.5B head runs in ~0.8 ms at p50 versus ~146 ms dense on the same page.
>
> Honest limit: on dense weights, exact bounds prune almost nothing for argmax - the win comes from structure (sparsity, bounded experts, flash-backed heads).
>
> Code: https://github.com/bahira/omega-inference - pip install omega-inference - DOI 10.5281/zenodo.25119791

**Reddit r/LocalLLaMA**

Title: `Exact sampling from a 0.5B LM head on flash: 0.8 ms vs 146 ms, same exact distribution`

> Short version: if the head lives on flash-backed storage, you do not need to read 545 MB to draw one token. With bounds on the logits you read one page, prove the remaining mass cannot change the draw, and sample exactly.
>
> Code + notebook (Colab T4, one run): https://github.com/bahira/omega-inference
> Not a production accelerator - dense weights still need the full pass.

**Show HN**

Title: `Show HN: Omega-inference - exact decisions without evaluating everything`

> Pure-Python reference + exact C kernels for certified early stopping over bounded experts, plus exact integer categorical sampling. Tests are checked against dense oracles; the notebook runs the full experiment set on a T4. Limits are documented in docs/goal/experiments.md.

**LinkedIn**

> Exact decisions without evaluating everything.
> We published omega-inference: certified early stopping for bounded neural ensembles (the argmax is proven for all unobserved inputs), exact integer sampling, and measured results on real models.
> - 11-19% fewer feature reads with adaptive ordering, same exact answer
> - 97-99% fewer expert evaluations with the exact C kernel on trained heads
> - exact sampling from a 0.5B LM head on flash: 0.8 ms instead of 146 ms
> Code: https://github.com/bahira/omega-inference | DOI 10.5281/zenodo.25119791

## X post drafts (used for the thread above)

**A - general**

> Exact decisions without evaluating everything. Certified early stopping for bounded neural ensembles: the argmax is proven for all unobserved inputs, plus exact integer sampling.
> pip install omega-inference
> https://github.com/bahira/omega-inference
> DOI 10.5281/zenodo.25119791

**B - Learning to Prove paper**

> Don't just predict early - prove it. Certificate-aware training cuts sensor reads 59 to 22 of 64 on Digits and makes certificates survive erasures 4.5x better. Exact integer certificates, not approximate early exits.
> Paper + code: https://github.com/bahira/omega-inference

**C - the measured use case**

> Exact sampling from a 0.5B LM head that lives on flash: 0.8 ms instead of 146 ms, same exact law, one page read instead of 545 MB.
> https://github.com/bahira/omega-inference
> pip install omega-inference
