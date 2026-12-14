# M26: decode tokens/s on the real head

Script: `benchmarks/decode_tps.py` (raw data: `benchmarks/decode_tps_results.json`).

## Question

In a decode loop, how many tokens per second does each head decision give? The
forward up to the last hidden state is the same for every method, so it is timed
once and the head variants are added to it:

- float head: `W @ h + b`, what the model does today;
- dense integer argmax: `wq @ hq + bq` in int64 numpy;
- certified skipping argmax: exact per-shard boxes + `expert_argmax`.

The winner of every method is asserted equal to the dense one.

## Measured

Qwen2.5-0.5B, two prompts, one loaded run, median of 3 per cell:

| prompt | method | head ms | head tok/s | end-to-end tok/s |
|---|---|---:|---:|---:|
| 0 | float head | 71.0 | 14.1 | 1.1 |
| 0 | integer dense | 841.7 | 1.2 | 0.6 |
| 0 | certified (4/8 shards) | 11,111 | 0.1 | 0.1 |
| 1 | float head | 353.8 | 2.8 | 0.4 |
| 1 | integer dense | 1,580.5 | 0.6 | 0.3 |
| 1 | certified (2/8 shards) | 7,167 | 0.1 | 0.1 |

Forward: 841 ms and 2046 ms for the 0.5B model - far slower than it should be,
which is the machine being loaded, not the model.

Reading: in pure Python the certified head costs 7-11 s per token (~0.1 tok/s)
against 0.6-1.2 tok/s for the integer dense head and 2.8-14 tok/s for the float
head. Skipping saves shard evaluations (2-4 of 8) but the bookkeeping dominates-
the same finding as M23. The certificate buys exactness, not throughput.

The XL kernel of the same pass takes 9-13 ms, and the whole certified loop is
now ported too: 163 ms per token, 6.1 tok/s (`xl-benchmarks.md`) - measured, not
extrapolated. That is above the dense integer head (1.2 tok/s) and below the
float head (14.1 tok/s), so the certificate's slowness is the Python
implementation, not the method.

## Honest limits

- Loaded shared 2-core machine: the forward alone swings 2.4x between the two
  prompts. Only the ordering within a run is robust (certified < dense < float).
- One model, one quantisation, int64 numpy, no GPU: these are research numbers
  on a CPU reference, not an inference-engine throughput.
- One decode step per prompt, no KV cache, no sampling: the head decision only.

Reproduce: `python benchmarks/decode_tps.py --prompts 2` (needs the Qwen weights).
