# M25: the certificate on another architecture (OPT-125M)

Script: `benchmarks/skip_fast.py --model <hf id> [--prompts N]` (the head is read
through `get_output_embeddings()`, so any causal LM with a linear head works).

## Hypothesis

Nothing in the certificate is Qwen-specific: it only needs an integer head
`z = bq + wq @ hq` and per-shard boxes. Running the same benchmark on a different
architecture should give the same guarantees - exact winner, sound boxes - with a
different skip count.

## Measured

`facebook/opt-125m` (cached locally, float32, CPU), one prompt ("The capital of
France is"), last-position hidden state, H = 768, V = 50272, HS = 2^9, WS = 2^11,
D = 1, K = 8 shards of 96:

| mode | evals | winner | box | evals | bookkeeping | total | dense int argmax |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact-box | **1/8** | 5 | 231 ms | 25 ms | 624 ms | 649 ms | 137 ms |
| cs | 8/8 | 5 | 19 ms | 259 ms | 661 ms | 920 ms | 160 ms |

The winner equals the dense integer argmax in both modes (asserted in the
script), the boxes were asserted sound, and the Cauchy-Schwarz box again skips
nothing.

## Honest limits

- One model, one prompt, one loaded run: the skip count (1/8) is the only number
  worth quoting, the times swing with the machine load.
- OPT-125M is tiny; the point is architecture transfer, not speed.
- Same conclusion as M23: exact, but the pure-Python bookkeeping still costs more
  than the dense argmax.

Reproduce: `python benchmarks/skip_fast.py --model facebook/opt-125m --prompts 1`.
