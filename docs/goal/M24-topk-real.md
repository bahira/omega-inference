# M24: certified top-k on the real Qwen2.5-0.5B head

Script: `benchmarks/topk_real.py` (`python benchmarks/topk_real.py [--prompts N]`).

## Hypothesis

The top-k support certificate (`certified_topk` in the library) proves that a
support of k tokens contains the true top-k under the same bounds as
`expert_argmax` - the certificate beam search and sampling need. On the real head
it should stay exact and skip shards the way the argmax certificate does (M19).

## Method

- Model `Qwen/Qwen2.5-0.5B` (cached, float32, CPU), last-position hidden state,
  H = 896, V = 151936, HS = 2^9, WS = 2^11, D = 1, K = 8 shards.
- Per-shard exact integer boxes (the M19 construction), centers = box midpoints.
- `certified_topk(gates=[1]*K, experts, radius=0, offsets=bq, k, boxes, centers)`
  for k in {1, 10, 100}; the returned support is checked to contain the dense
  top-k of `bq + wq @ hq` (first-index tie rule).

## Measured

One prompt ("The capital of France is"), one loaded run:

| k | support | shards evaluated | time |
|---:|---:|---:|---:|
| 1 | 1 | **0/8** | 1.3-1.7 s |
| 10 | 10 | 8/8 | 7.4-9.6 s |
| 100 | 100 | **6/8** | 6.4-8.4 s |

(GitHub runner, `bench-results/real/topk_real.txt`; the support contained the
dense top-k in every case. A loaded local machine gave the same counts at
16-102 s.)

Reading: the support is exact in all three cases. Shard skipping survives for
k = 100 (6 of 8) and is trivial at k = 1 (no shard needed), while k = 10
evaluates every shard - the bound is not tight enough to exclude a token from a
10-wide support on this head. The times are dominated by the pure-Python O(K*V)
bound pass per iteration, the same bookkeeping cost M23 measured, not by the
expert evaluations.

## Honest limits

- One prompt, one model, one quantisation, CPU, loaded 2-core machine: the times
  swing by 3x with the load and say nothing about throughput.
- The support is a superset guarantee of size exactly k; it is the true top-k only
  when every useful expert has been evaluated (k = 100 here, and k = 1).
- `certified_topk` has no numpy bookkeeping yet: the scalar path is the one
  measured, and it is slow for the reason M23 documented.

Reproduce: `python benchmarks/topk_real.py --prompts 1` (needs the Qwen weights).

## Follow-up: numpy bookkeeping (the shippable fast path)

`certified_topk` now uses int64 numpy arrays for the split, the k-th best and
exclusion pass, the shard choice, the box normalisation and the final support
sort, under the same magnitude guard as `expert_argmax` (it falls back to the
pure path whenever an intermediate could overflow). Measured on the real head,
same dumped boxes: **109 s pure -> 3.8-5.4 s numpy** (20-29x, depends on the load). The profile drove every
step of it: the shard choice alone was 194 s of 231 before being vectorised, the
split 9 s, the box `bounds()` conversion 7.7 s, the expert-bound check 10 s. What
is left is the expert output conversion, which is why the whole loop in XL is
315 ms - 12x under the numpy path.

Cross-checked, not assumed: the test asserts the numpy path returns exactly the
pure path's (support, count) on every random case, plus a case at 2^61
magnitudes where the guard declines and the pure path runs.

## Follow-up: the pass in XL

The bookkeeping pass (split + k-th best + exclusion) is ported to XL in
`benchmarks/xl/topk_pass.xl` and measured on the same real head: 9-13 ms
against 5-8 s in Python, identical (k-th best, index, excluded count) -
`docs/goal/xl-benchmarks.md`. The whole `certified_topk` loop is ported too
(163 ms vs 93.8 s, same support and evaluation count), so the 16-102 s above is
the cost of the Python implementation, not of the method.
