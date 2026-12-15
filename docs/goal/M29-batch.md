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

## Measured: the exact int64 matmul through float64 BLAS

`benchmarks/batch_blocked.py` computes the SAME exact integer product with
float64 BLAS via the 16-bit split (w = wh*2^16 + wl, h = hh*2^16 + hl, four
GEMMs, each partial <= H*2^30 << 2^53 so every accumulation is exact, combined
in int64). Equality with the int64 matmul is asserted on the real head. Local,
same run (the ratio is what is stable):

| B | int64 ms/token | blas-limb ms/token | blas-limb vs int64 |
|---:|---:|---:|---:|
| 1 | 592.7 | 4,779.2 | 0.12x |
| 8 | 596.7 | 638.3 | 0.93x |
| 32 | 595.5 | **202.2** | **2.95x** |

The int64 per-token cost is flat (1.00x) at every B - no amortization - while
the BLAS path drops 23.6x per token from B=1 to B=32. So the weights DO get
shared once the matmul is a real BLAS: the batch ceiling was numpy's naive
integer kernel, not the algorithm. At B=1 BLAS is 8x slower (four float64 GEMMs
for a matvec); it wins from B~8-32 on, which is exactly the batch regime.

Integrated in the certificate (`batch_cert.py --blas`, local, one rep): the
per-token total falls **11.2x from B=1 to B=32** (12,292 -> 1,099 ms) while the
int64 path stays flat - with the same support and shard count on every row
(asserted). Read it with the B=1 caveat: the ratio counts from BLAS's worst
point, and the bookkeeping does not amortize (198 -> 7,481 ms at B=32).

On the GitHub runner (`bench-results/real/batch_cert_blas.txt`) the same
integrated run gives 821 -> 106 ms/token, **7.77x**, against the int64 path's
1.1x.
