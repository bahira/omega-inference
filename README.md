# OMEGA Inference (research preview)
Exact integer decision certificates, bounded ensemble early stopping, and adaptive categorical sampling. No claim of production LLM acceleration. Pure Python reference API; native kernels and historical benchmarks are separate research artifacts.

```sh
python -m pip install --no-build-isolation -e .
python -m unittest discover -s tests -v
```

```python
from omega_inference import AffineModel, acquire, expert_argmax
m = AffineModel([[2, 0], [-1, 1]], [0, 0], [0, 0], [10, 10])
cert, reads = acquire(m, [9, 2].__getitem__)
assert m.verify(cert)
```

All integer operations use Python arbitrary precision. Guarantees depend on correct bounds, deterministic experts, fixed tie rules, authenticated snapshot data and complete invalidation notifications. `expert_argmax` preserves the dense perturbed argmax, not an arbitrary floating-point sampler. `envelope_sample` preserves integer-weight law under an ideal independent uniform integer RNG; the default uses `secrets.randbelow`. A quantized exponential lookup table is not real softmax. Invalid bounds on unqueried experts cannot be detected by a skipping algorithm. `cdf_cert` checks fixed-index CDF, not top-p membership.

The `demo/` contains a browser WASM CDF verifier; serve locally with `python -m http.server 8000` and open `/demo/`. `benchmarks/` contains current CPU comparisons; see the accompanying papers and research archive for full context. No external pretrained checkpoint is bundled.

Apache-2.0 proposed for newly authored code, subject to owner confirmation; historical third-party datasets, libraries and model/corpus rights are not relicensed by this package.
