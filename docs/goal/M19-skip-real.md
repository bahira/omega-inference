# M19: exact expert skipping on the real Qwen2.5-0.5B head (corrected center bound)

Script: `benchmarks/real_model_skip2.py` (`python benchmarks/real_model_skip2.py`,
`python benchmarks/real_model_skip2.py smoke` for a one-prompt check).
This supersedes the kernel-only head run of `benchmarks/real_model_skip.py`: it
uses the pure-Python `expert_argmax` from `src/omega_inference/core.py` (no C
kernel) and exercises the center (ball) bound, which was recently corrected.

## Hypothesis

The LM head of Qwen2.5-0.5B, split into K = 8 experts over hidden-dimension
shards, can be evaluated lazily: with an exact integer box per shard (and,
optionally, the Euclidean ball bound around a center), `expert_argmax` returns
the same winner as the dense integer argmax after evaluating fewer than K
shards. The ball bound must never change the winner: it only tightens the
upper bound, and a wrong winner would be a soundness bug.

## Method

- Model `Qwen/Qwen2.5-0.5B` (cached, `local_files_only=True`, float32, CPU),
  8 prompts, last-position hidden state, H = 896, V = 151936.
- Quantize the hidden state at `HS = 2**9` and the head weights at `WS = 2**11`
  (`wq = rint(W * WS)`, `bq = rint(b * WS)`), hidden known to `D = 1` integer
  step, exactly as `real_model_skip.py` does.
- Split the head into `K = 8` shards of `Hs = H / K = 112` hidden dimensions.
  Shard `k`'s score vector is `wq[:, shard_k] @ hq[shard_k]`; the bias is folded
  into shard 0. Per-shard integer box `[lo_k, hi_k]` is the exact min/max of that
  score over `hq -/+ D` (interval arithmetic), asserted to contain the exact
  integer scores.
- Run `expert_argmax(gates=[1]*K, experts, radius=0, offsets=bq, ...)` in three
  setups:
  - `boxes`: per-shard `(lo, hi)` only;
  - `boxes+midpoint`: plus `centers = [(lo_k + hi_k) // 2]` (per-shard midpoint);
  - `boxes+corner`: plus `centers = [lo_k]` (a corner of each box).
- Every winner is asserted equal to the dense integer argmax of `bq + wq @ hq`.
  A mismatch is a bug and is reported, never hidden.
- Head-only throughput: dense float head (`model.lm_head(h)`), dense integer
  argmax (`bq + wq @ hq`), and `expert_argmax` (boxes+midpoint), wall time per
  token for batch 1 and batch 8 hidden states, median of 5.

## Measured

**Full run, 8 prompts, on a GitHub Actions runner** (ubuntu-latest, 4 vCPU), raw output
committed to `bench-results/real/skip_real.txt` (workflow dispatch with
`real_model=true`). The local 2-core machine had been stopped after 6 of 8 prompts;
the runner finished all 8:

| prompt | dense winner | boxes | boxes+midpoint | boxes+corner |
|---|---|---|---|---|
| 0 The capital of France is | 12095 | 12095 (4 shards) | 12095 (4) | 12095 (4) |
| 1 The largest planet in the solar system is | 49689 | 49689 (5) | 49689 (5) | 49689 (5) |
| 2 In 1969, humans first landed on | 279 | 279 (2) | 279 (2) | 279 (2) |
| 3 The chemical symbol for gold is | 30743 | 30743 (7) | 30743 (7) | 30743 (7) |
| 4 The quick brown fox jumps over | 279 | 279 (4) | 279 (4) | 279 (4) |
| 5 Once upon a time there was a | 883 | 883 (8) | 883 (8) | 883 (8) |
| 6 The speed of light in a vacuum is | 13187 | 13187 (4) | 13187 (4) | 13187 (4) |
| 7 Water boils at a temperature of | 220 | 220 (3) | 220 (3) | 220 (3) |

- 24/24 winners equal to the dense integer argmax (8 prompts x 3 setups), 0 mismatches.
- Shards evaluated of K = 8: mean **4.625**, range 2-8 (so 42% of shards skipped on average).
- The three bound setups evaluated the **same** number of shards: the ball bound never
  tightened the decision, the box already decided.
- The per-shard boxes were asserted to contain the exact integer scores on every prompt.
- Wall time per token (median of 5, batch 1): dense float head 37.7 ms, dense integer
  argmax 86.2 ms, skipping (boxes+midpoint) **4159.5 ms** - 110x the dense float head
  and 48x the dense integer argmax. At batch 8: 9.0 / 86.6 / 4522.2 ms per token.
  Box build: median 1371 ms per prompt.

So skipping is *exact* but does not pay off in wall time in the pure-Python core: the
per-shard box evaluation costs far more than the 42% of shards it avoids. The skip rate
is a property of the bounds; the speed is a property of the implementation.

## Honest limits

- One model (0.5B), one quantisation (HS = 2^9, WS = 2^11, D = 1), CPU, Python core -
  no C kernel. Skip rates on this head do not imply skip rates elsewhere.
- The timing says the bounds save 42% of shard matmuls but the Python overhead dominates;
  a C/numpy shard evaluator would be needed to turn the skip rate into a speedup
  (the certificate kernel, M22, is the first piece of that).
- The ball bound showing no gain is 8 prompts, not a general statement.

Reproduce: `python benchmarks/real_model_skip2.py` (needs the Qwen weights; on this
2-core machine it takes over an hour, the CI dispatch in `.github/workflows/benchmarks.yml`
is the practical way to run it).
