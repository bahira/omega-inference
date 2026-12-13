# M21: how far is `acquire` from the optimal adaptive strategy?

Script: `benchmarks/optimal_order.py` (`python benchmarks/optimal_order.py`).

## Hypothesis

`greedy` (choose the read that shrinks the tightest margin) is a heuristic. On
small instances the optimal adaptive strategy can be computed exactly and the
gap measured: is there anything left to win?

## Method

Minimax / expectation DP over (observed set, observed values):

```
f(obs) = 0                                                    if obs certifies a winner
f(obs) = min_i  max_{x_i in [lo_i, hi_i]} 1 + f(obs + {i: x_i})   otherwise
```

and the expected variant averages uniformly over `x_i`. Each strategy
(`fixed`, `impact`, `greedy`) is measured over **every** x in the box (so mean
and worst are exact for the strategy, not one sample), on 12 random instances
with d in 4..5, C in 2..3, integer box [0,2]^d.

## Measured

| strategy | mean reads (over instances) | worst reads |
|---|---:|---:|
| fixed | 2.56 | 5 |
| impact | 2.01 | 5 |
| greedy | 1.98 | 5 |
| optimal (DP) | 1.93 | 5 |

`greedy` is above the optimal mean on 3 of 12 instances, and the aggregate gap
is **2.5%** (1.98 vs 1.93); `impact` is at 4.1%. The worst case is the same (5)
for every strategy, which is expected: an adversarial x can force reading
everything before the winner separates.

## Verdict

The ordering heuristics are close to optimal on these instances: there is at
most a few percent of expected reads left, and none in the worst case. Further
work on ordering should therefore target *bounds* (a tighter certificate), not
scheduling - consistent with the real-head results, where the error term, not
the order, is what limits pruning.

## Honest limits

- Small instances only (the DP is exponential in d and in the box volume); the
  gap could be larger at d = 128.
- Uniform x for the expectation; real observations are not uniform.
- One model family (random weights in [-3, 3]).
