# M23: does the skipping save time once the bounds are cheap?

Script: `benchmarks/skip_fast.py` (`python benchmarks/skip_fast.py --prompts N`).

## Hypothesis

M19 established that expert skipping on the real Qwen head is exact (42% of the
K = 8 shards skipped) but 110x slower than the dense float head in wall time.
The suspicion was that the *box* and the *bookkeeping* dominate, not the shard
evaluations - and that a fast evaluator (contiguous weights, precomputed
prompt-independent quantities) would turn the skip rate into a speedup.

## Method

Same `expert_argmax` call as M19 (same boxes, same experts), on Qwen2.5-0.5B
(HS = 2^9, WS = 2^11, D = 1, K = 8 shards of 112), but:

- the weights are transposed once (`Wt`, 896 x 151936, contiguous), so a shard
  evaluation is a contiguous int64 matvec;
- `|wq|` sums and row norms are precomputed once (prompt-independent);
- the expert callables time themselves, so the report separates the shard
  evaluations from the `expert_argmax` bookkeeping, in the same call.

Two bound modes:

- **exact-box**: `lo_k/hi_k = z_k -/+ D*ra_k` with `z_k = hq_k @ Wt_k` the exact
  shard score and `ra_k = sum |wq[:, shard k]|` (the M19 box);
- **cs**: `lo_k/hi_k = -/+ ||wq_k||_2 * (||hq_k||_2 + D*sqrt(Hs))`, Cauchy-Schwarz
  with precomputed row norms - O(V) per shard instead of a V x Hs matvec.

## Measured

Local 2-core machine, one run (loaded: the dense int argmax swings 488-1021 ms
between prompts, so compare within a row):

| prompt | mode | winner (dense?) | evals | box | shard evals | bookkeeping | total |
|---|---|---|---:|---:|---:|---:|---:|
| 0 | exact-box | 12095 (yes) | 4/8 | 1104 ms | 505 ms | **32628 ms** | 33133 ms |
| 0 | cs | 12095 (yes) | 8/8 | **47 ms** | 686 ms | **25649 ms** | 26335 ms |
| 1 | exact-box | 49689 (yes) | 5/8 | 708 ms | 400 ms | **27342 ms** | 27742 ms |
| 1 | cs | 49689 (yes) | 8/8 | **47 ms** | 682 ms | **42322 ms** | 43004 ms |

Every winner equals the dense integer argmax, and every box was asserted sound.

Reading, honestly:

- **The shard evaluations were never the cost.** They are 0.4-0.8 s of the 26-43 s
  total. A faster evaluator changes little: the matvec was already cheap relative
  to the rest.
- **The bookkeeping inside `expert_argmax` is the cost**: ~99% of the time. It is
  the pure-Python loops over V = 151936 (`slack[j] += bound(i, j, a)` for every
  unused expert and every j on each leader change, plus the O(V) check).
- **A cheap bound does not keep the skipping.** The Cauchy-Schwarz box costs 47 ms
  (23x less than the exact box) but is so loose that all 8 shards get evaluated:
  the skip is gone. The exact box is what makes skipping possible, and it costs a
  full V x H matvec - one dense argmax - to build.
- So the honest conclusion is: skipping is exact, but in the pure-Python core it
  is ~50-100x slower than the dense integer argmax whatever the evaluator, because
  the cost is the per-token bookkeeping, not the matmuls.

## What would change it

Vectorizing the slack bookkeeping (numpy per-expert arrays instead of per-j Python
loops) is the only lever the numbers point to. That is a change inside
`core.expert_argmax`, not in the benchmark - it is the natural follow-up.

## Honest limits

- One model (0.5B), one quantisation, CPU, one loaded 2-core machine; the ms
  numbers swing by 2x between prompts, only the split (evals vs bookkeeping) is
  robust, and it is robust because the gap is two orders of magnitude.
- Two prompts with full accounting (two bound modes each), not the full 8-prompt set -
  a wider run is in flight but the machine is slow, and the split does not depend
  on the prompt.
- The `cs` bound uses `rint(rn*hn)+1` (one unit of safety); any sound box would
  do, the point is its cost, not its exact form.

Reproduce: `python benchmarks/skip_fast.py --prompts 2` (needs the Qwen weights).
