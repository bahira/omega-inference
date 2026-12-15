# M33: the speed summary - every lever, measured

One question: how fast can the exact decision be, and where does the time go?
Every row is a measured A/B (same run, same machine) or a runner value; the
per-experiment docs hold the raw outputs.

## The levers

| lever | before | after | factor | source |
|---|---:|---:|---:|---|
| certified_topk numpy path, int64 end to end (small head, runner) | 277 ms | 5.2-14.2 ms | ~20x | M32 |
| _topk_mask at k=1: argmax instead of a sort | O(n log n) | O(n) | - | M32 |
| XL pass kernel (runner) | 235-237 ms (Python) | **0.90 ms** | 257-263x | xl-benchmarks |
| XL certified loop (runner) | 0.1 s (Python) | **9.0 ms** (111.6 tok/s) | 16x | xl-benchmarks |
| XL whole head, loop interchange (local) | 487 ms | **220 ms** | 2.2x | xl-benchmarks |
| real-head sampler, 20k draws | 1 h timeout | **46 s** | >78x | M31 |
| real-head sampler, 200k draws | infeasible | **138 s** (chi2 18.7) | - | M31 |
| exact BLAS matmul, B=32 | 596 ms/token (int64, flat) | **202 ms/token** | 2.95x | M29 |
| the certificate with it, B=32 vs B=1 (runner) | 821 ms/token | **106 ms/token** | 7.77x | M29 |

## The end-to-end picture (runner, 8 greedy tokens)

| method | head ms/token | tok/s |
|---|---:|---:|
| float head | 32.7 | **7.81** |
| XL whole certified head | 47.1 | **7.02** |
| dense int head | 59.2 | **6.47** |
| XL certified loop (head only) | 9.0 | 111.6 |
| certified Python+numpy | 223.7 | **3.13** |

(GitHub runner, latest run; the previous run kept the ordering - 12.43 / 6.19 /
5.19 / 4.34 - the absolute times swing 2-3x with the runner's load.)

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
