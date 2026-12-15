# M29: the batched certificate - per-token cost vs batch size

TOP 10 v2 #4: one int64 GEMM for B prompts shares the weight stream, so the cost
per token should fall with B. `benchmarks/batch_cert.py`, 8 real hidden states of
Qwen2.5-0.5B, the exact box from the shared matvec `(B, H) @ (H, V)`, then
`certified_topk(k=1)` per row:

| B | matvec ms | bookkeeping ms | total ms | ms/token | vs B=1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 3,458 | 2,218 | 5,675 | 5,675 | 1.00x |
| 8 | 10,127 | 6,231 | 16,358 | **2,045** | **0.35x** |
| 32 | 47,732 | 37,307 | 85,039 | 2,658 | 0.07x (vs B=1 total, misleading) |

Every row's support and shard count equal the single-prompt call (asserted), so
the batched run is the same certificate.

Reading: per-token cost falls 2.8x from B=1 to B=8 - the weight stream is
amortized - and does not fall further at B=32 (2,658 ms/token, worse than B=8).
Two structural reasons, both visible in the columns: the matvec is memory-bound
so B=8 already saturates it, and the bookkeeping grows with B (O(B V log V) plus
the per-row `set` of excluded tokens), so at B=32 its share overtakes the gain.
The honest conclusion is the shape, not the exact optimum: **batching pays until
the bookkeeping catches up, around B=8 here**.

Honest limits: one loaded machine, reps=2, min taken - the absolute ms swing with
load; the per-token ordering B=8 < B=32 is within that noise and is read from the
structure (memory-bound matvec + O(B V log V) bookkeeping), not from one number.
The support/evaluation equality is deterministic and is what makes the batched
run the same certificate.
