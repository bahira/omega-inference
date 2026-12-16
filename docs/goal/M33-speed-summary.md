# M33: the speed summary - every lever, measured

One question: how fast can the exact decision be, and where does the time go?
Every row is a measured A/B (same run, same machine) or a runner value; the
per-experiment docs hold the raw outputs.

## The levers

| lever | before | after | factor | source |
|---|---:|---:|---:|---|
| certified_topk numpy path, int64 end to end (small head, runner) | 277 ms | 5.2-14.2 ms | ~20x | M32 |
| _topk_mask at k=1: argmax instead of a sort | O(n log n) | O(n) | - | M32 |
| XL pass kernel (runner, 2 runs) | 235-384 ms (Python) | **0.019-0.036 / 0.15-0.29 / 1.19-2.27 ms** (d = 64/128/256) | 135-177x | xl-benchmarks |
| XL certified loop (runner, 2 runs) | 0.1 s (Python) | **6.5-11.7 ms** | 13-14x | xl-benchmarks |
| XL whole head, loop interchange (local) | 487 ms | **220 ms** | 2.2x | xl-benchmarks |
| real-head sampler, 20k draws | 1 h timeout | **46 s** | >78x | M31 |
| real-head sampler, 200k draws | infeasible | **138 s** (chi2 18.7) | - | M31 |
| exact BLAS matmul, B=32 | 596 ms/token (int64, flat) | **202 ms/token** | 2.95x | M29 |
| the certificate with it, B=32 vs B=1 (runner) | 821 ms/token | **106 ms/token** | 7.77x | M29 |
| the exact head matvec, cached float64 GEMM (runner, 2 runs) | 53.0-144.6 ms (int64) | **20.6-32.8 ms** | 2.58-4.41x | M34 |
| a dense head as one expert instead of 8 shards (runner, 2 runs) | 190-215 / 468-528 / 400-475 ms (K=8, k=1/10/100) | **22-37 / 31-54 / 31-56 ms** (K=1) | 5.8-15x | M34 |

## The end-to-end picture (runner, 8 greedy tokens)

Latest `generate_real.txt` (forward 119 ms/token):

| method | head ms/token | tok/s |
|---|---:|---:|
| certified Python+numpy (K = 1) | 22.4 | **7.09** |
| float head | 24.7 | 6.98 |
| dense int head | 50.9 | 5.90 |

Same-process XL run (`generate_xl.txt`, forward 73 ms/token):

| method | head ms/token | tok/s |
|---|---:|---:|
| float head | 25.3 | **10.21** |
| XL whole certified head | 25.6 | 10.17 |
| certified Python+numpy (K = 1) | 27.1 | 10.02 |
| dense int head | 53.1 | 7.95 |
| XL certified shard loop (8 shards) | 167.1 | 4.17 |

(The previous runner instance ran ~2.5x slower on the head: float 18.2,
certified 38.0-41.8, XL whole head 101.6, dense int 146.5-148.0 ms, forward
70-123 ms; the certified K = 1 path beats the dense int head 2.3-3.9x on both,
while against the float head it ranged 2.1x slower to 1.1x faster. The first
version of the certified Python head was 208.4 ms/token against a 27.1 ms
float head; the K = 1 float64 GEMM and the pre-mask exit replaced that.)

## Is 10x end-to-end reachable from the head?

No, and the arithmetic is the proof: the forward is 61-157 ms per token, the
float head is 17 ms. Even an infinitely fast head caps the speedup at
(forward + head) / forward = 1.28x against the float head and ~2x against the
dense integer head. 10x only makes sense on the head decision itself - and
there the XL kernel is already 13x the Python loop and 236x the Python pass.
The end-to-end time is dominated by the model's forward, which no head
optimization can touch.

## What is left

The remaining head cost is the weight stream (545 MB per call, both integer
paths must read it) and, in Python, the O(V) bookkeeping per iteration. A
mixture-of-experts head is the only shape where skipping entire experts could
save a real share of the stream - no runnable MoE model is available here.

Honest limits: the machine is shared, so absolute times swing 2-3x between
runs; only within-run ratios and runner values are quoted. One model, one
quantisation, CPU only.
