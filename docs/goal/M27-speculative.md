# M27: Is the certificate worth it for speculative decoding?

The question: in speculative decoding the draft token is accepted when it is the
argmax, so a verifier that *proves* the argmax could in principle be cheaper
than scoring every shard. This is the one use case that would give the
certificate an argument beyond "exact but slower", so it was measured before any
investment.

`benchmarks/spec_verify.py`, Qwen2.5-0.5B, 4 draft tokens, the same hidden
state per step, three verifiers one after the other:

| verifier | ms | shards evaluated |
|---|---:|---:|
| dense (bq + wq @ hq, argmax) | 2,789 | - |
| certified, exact boxes | 7,818 | - |
| certified, magnitude boxes only (lazy) | 23,391 | **8.0 / 8** |

`cert_lazy` is the interesting one: each shard's box is `(-r_k, r_k)` with
`r_k = sum_j |hq_j| * max_t |w_tj|` over that shard, so no shard score is
computed up front and the shard is only scored when the bound-driven order asks
for it. The per-token shard count was `[8, 8, 8, 8]`: the magnitude bound never
proves the winner without scoring every shard - the same finding as M19/M23
(Cauchy-Schwarz skips nothing on the real head), now on the decisive question.

Verdict: no win for speculative decoding on a dense head. The exact box is a
full matvec, and without a shard score there is no usable bound. The certificate
would only pay on a head where a shard is cheap relative to its bound - a MoE
head with one expert per shard is the shape that fits, and none is runnable here.

Honest limits: 4 tokens, one prompt, one loaded machine - the absolute ms swing,
but the 8/8 evaluation count is deterministic and is the whole argument. The
numbers were measured on a loaded 2-core machine; a clean runner would shrink the
ms, not the shard count.
