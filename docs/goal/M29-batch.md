# M29: the batched certificate - per-token cost vs batch size

TOP 10 v2 #4: one int64 GEMM for B prompts shares the weight stream, so the cost
per token should fall with B. `benchmarks/batch_cert.py`, 8 real hidden states of
Qwen2.5-0.5B, the exact box from the matvec `(B, H) @ (H, V)`, then
`certified_topk(k=1)` per row. GitHub runner (`bench-results/real/batch_cert.txt`):

| B | matvec ms | bookkeeping ms | total ms | ms/token | per-token vs B=1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 68.6 | 37.6 | 106.1 | 106.1 | 1.00x |
| 8 | 479.1 | 292.9 | 772.0 | **96.5** | 1.10x |
| 32 | 1,927.8 | 1,055.2 | 2,983.0 | 93.2 | 1.14x |

Every row's support and shard count equal the single-prompt call (asserted), so
the batched run is the same certificate.

Reading: batching barely helps - 1.10x per token at B=8, 1.14x at B=32 - because
the weight stream is not shared: numpy's integer matmul is not a blocked BLAS, so
each row sweeps the whole head again (the matvec per token is flat at ~60 ms).
The bookkeeping also grows with B (O(B V log V) plus the per-row exclusion set).
An earlier run on the loaded local machine showed 2.8x at B=8; that was load
noise, and this runner run is the authoritative one.

The shape is therefore: batching is nearly free but nearly useless in int64
numpy; a blocked (cache-tiled) integer matmul, which reuses each weight tile for
all B rows, is what would turn the batch into real amortization - not measured
here.
