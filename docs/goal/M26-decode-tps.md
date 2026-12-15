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

GitHub runner (committed under `bench-results/real/decode_tps.txt`), two prompts,
one decode step each:

| prompt | method | head ms | head tok/s | end-to-end tok/s |
|---|---|---:|---:|---:|
| 0 | float head | 35.6 | 28.1 | 5.9 |
| 0 | integer dense | 86.2 | 11.6 | 4.5 |
| 0 | certified (4/8 shards) | 642 | 1.6 | 1.3 |
| 1 | float head | 35.0 | 28.6 | 4.9 |
| 1 | integer dense | 85.2 | 11.7 | 3.9 |
| 1 | certified (2/8 shards) | 605 | 1.7 | 1.3 |

Forward: 134-168 ms per step on the runner.

Reading: the certified head costs 7-8x the dense integer head and 17-18x the
float head; skipping saves shard evaluations (2-4 of 8) but the bookkeeping
dominates - the same finding as M23. The certificate buys exactness, not
throughput. An earlier local run on a loaded 2-core machine gave the same
ordering with much worse absolute numbers (0.1-0.8 tok/s).

The XL kernel of the same pass takes 6-16 ms (`xl-benchmarks.md`) and the whole
head 648 ms on the same data - the XL path is the one that changes the ordering.

## Honest limits

- Loaded shared 2-core machine: the forward alone swings 2.4x between the two
  prompts. Only the ordering within a run is robust (certified < dense < float).
- One model, one quantisation, int64 numpy, no GPU: these are research numbers
  on a CPU reference, not an inference-engine throughput.
- One decode step per prompt, no KV cache, no sampling: the head decision only.

Reproduce: `python benchmarks/decode_tps.py --prompts 2` (needs the Qwen weights).

## Real generation

`benchmarks/generate_real.py`: one greedy loop of 8 tokens on Qwen2.5-0.5B with a
KV cache, the forward shared, every head timed on the same hidden state. GitHub
runner (`bench-results/real/generate_real.txt`):

| method | head ms/token | tokens/s (forward + head) |
|---|---:|---:|
| float head | 35.8 | 7.310 |
| dense integer | 85.9 | 5.350 |
| certified (python + numpy) | 191.0 | 3.425 |

Forward: 101 ms/token. On this clean runner the certified head is 2.2x the dense
integer head and 5.3x the float head - the same ordering as the local run, with
much smaller absolute costs.

Exactness: for all 8 tokens the certified head chose the same token as the dense
integer head (asserted), with **zero shard evaluations** - the boxes alone decide
at k = 1. The integer head generated `' Paris. It is the seat of the'`; the float
head generated `' Paris. It is the largest of the'` - the quantised head is not
the float head.

Locally, binding the whole head in XL (int32 shard scores + boxes + loop) beat
the dense integer head in the same run (0.949 vs 0.818 tok/s) - see
`xl-benchmarks.md`; the CI job does not build the XL kernels.

Honest limits: 8 tokens, one prompt; the tok/s say nothing about an accelerated
model, only about the cost of the decision.

Decomposition, by subtraction of the two head rows (an inference, not a separate
measurement): the exact box construction is one full integer matvec - the same
work as the dense integer head, ~86 ms - and the bookkeeping is the larger share,
~556 ms. The XL kernel attacks exactly that share (`xl-benchmarks.md`: the pass
is 6-16 ms, the whole head 648 ms on the same data).
