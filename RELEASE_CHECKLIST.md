# Release readiness and remaining gates

## Completed locally
- ZIP CRC checks for all source archives available in the instance; original copies retained.
- Consolidated three candidate repositories and four English preprints (one existing and three new).
- Focused bibliographic audit and novelty boundaries.
- Pure Python reference library: affine certification/repair, erasure resistance, bounded expert skipping, support and CDF certificates, envelope sampler; built wheel and tested installed wheel.
- New trained-head C vs NumPy integer, NumPy BLAS and PyTorch BLAS benchmark, RNG included, one CPU thread. Paired rejection-tape and dense weight comparisons.
- Rerun V6–V10 independent audits and V11 nucleus audit; Node BigInt check of WASM.
- HTML demo with embedded WASM; browser launch timed out, so browser UI not verified. Node validates the actual kernel.
- Apache-2.0 text for proposed code licensing, CITATION.cff and draft Zenodo metadata. No GitHub Actions added.

## Not completed / release gates
- No public repository created, no push, no external publication or Zenodo DOI. Local candidate packages only. Author should confirm names, attribution, code license and third-party model/dataset/corpus terms before public distribution.
- No external pretrained LLM: Transformers is not installed, HF cache is absent and DNS failed fetching a public model config. The new benchmark uses V10 checkpoints trained in this programme, not an industrial LLM. A protocol is included.
- No GPU, formal Lean/Coq proof, exhaustive novelty survey or independent peer review. All mathematical statements are conditional on their declared reference and bounds.
- Original training and every historical benchmark not rerun. Historical artifacts are preserved and some have exploratory or speculative language. Do not distribute as production claims.
- CPU results exclude the encoder and preparation unless explicitly stated. Baseline BLAS paths evaluate zero-gate experts; sparse-aware optimized BLAS and batch-1 comparisons remain future work.
- Package names, author name, version and Apache-2.0 are proposed choices, not a claim of trademark availability or rights clearance.

## Suggested public order
1. Publish `proof-elasticity` after author review; attach PDF, source and reproducibility archive.
2. Publish `omega-inference` as v0.1.0 research preview after rights review; attach wheel and new paper results.
3. Keep `grounded-research` private until legacy manuscripts and license provenance have been audited individually. Zenodo metadata is a draft; mint DOI only after a reviewed release.
