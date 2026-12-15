# M32: the certified head's speed - numpy end to end, argmax at k = 1

Goal: close the gap between the certificate's cost and the dense integer head on
CPU, without weakening the proof. Two changes, both in `src/omega_inference/core.py`:

1. `certified_topk` keeps its running score `p` as an int64 array on the numpy
   path. Before, `p` was a Python list converted to and from an array at every
   iteration, and the excluded set was a Python `set` - on a real head
   (V = 151936) those conversions were most of the certified time. The guard is
   still the single decision point: if `p + sum of magnitudes` could overflow
   int64, `split()` syncs `p` once and the exact Python path takes over; offsets
   beyond int64 keep the pure path from the start (the tests cover both).
2. `_topk_mask` uses `argmax` at k = 1 (the decode case): numpy returns the
   first occurrence on ties, so the rival and the exclusion mask are exactly the
   ones the stable argsort gives, in O(n) instead of O(n log n).
3. The numpy split maintains the live-shard bound sum incrementally: a shard is
   evaluated once and then leaves the sum, so each iteration is O(V) instead of
   O(K V). The guard reads the maintained magnitude sum; the outputs are
   identical (the pure-vs-numpy cross-checks and the overflow fallbacks pass).

The support is unchanged in every test (16/16, including the pure-vs-numpy
cross-checks and the overflow cases).

## Numbers

`benchmarks/speed_small.py` (V = 16384, H = 128, K = 8, asserted exact),
GitHub runner (`bench-results/speed_small.json`):

| piece | ms |
|---|---:|
| dense argmax (the reference) | 0.97 |
| boxes | 2.04 |
| split | 0.07 |
| _topk_pass (k = 1) | 0.35 |
| certified_topk k = 1 (7 evals) | **5.19** |
| certified_topk k = 10 (8 evals) | **14.15** |

(That runner run, with the incremental split; an earlier runner run without
it: 12.56 / 14.08 ms.) Before the first change the same script measured 277 ms
for `certified_topk` on this machine (the pieces summed to ~25 ms - the
difference was the list<->array bookkeeping).

**These numbers are not comparable across runner runs**: two later runs, with
no code change to the measured path, gave `boxes` 72.28 and 70.15 ms (vs 2.04)
and `certified_topk` k = 1 56.45 / 71.73 ms (vs 5.19) - the same script, the
same runner image, a 35x move in a numpy-only piece. `boxes` never calls
omega_inference, so this is an environment sample (the runner installs numpy
fresh each run), not a measure of the library: only ratios inside one run are
used, and the README no longer cites this script as a comparison.

Real head (`bench-results/real/topk_real.txt`, runner): certified top-k in
18 ms / 1.1 s / 0.8 s for k = 1 / 10 / 100, exact in every case - k = 1 fell
from 1289 ms with the argmax fast path (it does no shard evaluation).

## Residual

The certified head is still ~13x the dense argmax on the small head: the exact
boxes are the dense matvec itself (unavoidable - they are a full integer
matvec), and the exclusion bookkeeping is O(V) array work per iteration. The XL
kernels (`xl-benchmarks.md`) are what removes the Python loop entirely.
