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

Local 2-core machine, 4 prompts x 2 modes, one run (loaded: the dense int argmax
swings 501-1819 ms between prompts, so compare within a row):

| prompt | dense | exact-box: evals | box | shard evals | bookkeeping | total |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 12095 | 4/8 | 680 ms | 312 ms | **22560 ms** | 22872 ms |
| 1 | 49689 | 5/8 | 1136 ms | 588 ms | **39607 ms** | 40195 ms |
| 2 | 279 | 2/8 | 1367 ms | 269 ms | **35060 ms** | 35329 ms |
| 3 | 30743 | 7/8 | 964 ms | 862 ms | **48190 ms** | 49052 ms |

The `cs` mode, same prompts: box 48-95 ms (14-28x less than the exact box), but
**8/8 shards evaluated on every prompt** - no skipping - and bookkeeping
45-56 s. Every winner equals the dense integer argmax, in both modes, on all
4 prompts, and every box was asserted sound.

Reading, honestly:

- **The shard evaluations were never the cost.** 0.27-1.25 s of a 23-57 s total
  (about 1-2%). A faster evaluator changes little.
- **The bookkeeping inside `expert_argmax` is the cost**: ~98-99% of the time. It
  is the pure-Python loops over V = 151936 (`slack[j] += bound(i, j, a)` for every
  unused expert and every j on each leader change, plus the O(V) check).
- **A cheap bound does not keep the skipping.** The Cauchy-Schwarz box is ~20x
  cheaper to build but too loose: all 8 shards get evaluated. The exact box is
  what makes skipping possible, and it costs a full V x H matvec - one dense
  argmax - to build.
- So skipping is exact, but in the pure-Python core it is 50-110x slower than the
  dense integer argmax whatever the evaluator, because the cost is the per-token
  bookkeeping, not the matmuls.

## What would change it

Vectorizing the slack bookkeeping (numpy per-expert arrays instead of per-j Python
loops) is the only lever the numbers point to. That is a change inside
`core.expert_argmax`, not in the benchmark - it is the natural follow-up.

## Follow-up: the numpy bookkeeping, done

`expert_argmax` now keeps the per-expert bounds, the slack and the running scores
as int64 arrays when numpy is present and an overflow guard proves every
intermediate fits (the guard is a magnitude bound, cross-checked in
`benchmarks/guard_check.py` against the pure-Python path at and above the limit).
The Python path is kept verbatim as the fallback.

Measured with the same benchmark, before vs after (one loaded run each, so read
the columns within a row, not across rows):

| prompt | mode | evals | bookkeeping before | bookkeeping after | dense int argmax |
|---|---|---:|---:|---:|---:|
| 0 | exact-box | 4/8 | 22.6 s | 6.5 s | 0.96 s |
| 0 | cs | 8/8 | 45.1 s | 3.4 s | 0.63 s |
| 1 | exact-box | 5/8 | 39.6 s | 2.6 s | 0.46 s |
| 1 | cs | 8/8 | 50.5 s | 1.6 s | 0.54 s |

All winners are still exact, and the boxes were asserted sound. Across runs the
load moves every number by up to 3x, so the honest claim is a **3-20x cut of the
bookkeeping**, not one exact factor. Skipping still loses against the dense
integer argmax (total 2.1-7.0 s vs 0.5-1.0 s), so the conclusion above does not
change - but the core function is no longer dominated by a Python loop.

Bugs this pass found and fixed (each with a regression test): the numpy path
used a box after its loop (late binding), its skip test had the comparison
inverted, and the overflow guard was quadratic in the magnitude (so numpy was
silently never used on the real head).

## Honest limits

- One model (0.5B), one quantisation, CPU, one loaded 2-core machine; the ms
  numbers swing by 2x between prompts, only the split (evals vs bookkeeping) is
  robust, and it is robust because the gap is two orders of magnitude.
- 4 prompts x 2 bound modes, not the full 8-prompt set; the split does not depend
  on the prompt.
- The `cs` bound uses `rint(rn*hn)+1` (one unit of safety); any sound box would
  do, the point is its cost, not its exact form.

Reproduce: `python benchmarks/skip_fast.py --prompts 2` (needs the Qwen weights).
