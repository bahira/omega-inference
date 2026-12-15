# M30: does the center ball bound skip more shards than the exact box?

TOP 10 v2 #6 / the one experiment derived from the 360-JEPA idea (use the data
geometry to tighten the bound, without breaking soundness). `certified_topk`
already accepts `centers` (an integer point of each expert's range, tightening the
box bound with a ball bound); it had only been used in unit tests. This measures
it on the real Qwen2.5-0.5B head, at k = 1 and k = 10, one prompt,
`benchmarks/centers_real.py`:

| k | bound | shards evaluated | time | exact |
|---:|---|---:|---:|---|
| 1 | box | 0/8 | 3,109 ms | yes |
| 1 | box + ball | 0/8 | 27,309 ms | yes |
| 10 | box | 8/8 | 23,904 ms | yes |
| 10 | box + ball | 8/8 | 525,988 ms | yes |

Verdict: the ball bound skips nothing the box does not already skip, and it costs
9-22x more (the per-token ball terms are O(V) Python arithmetic on the pure path,
and centers disable the numpy bookkeeping by construction). The support is exact
in every row (it contains the dense top-k) - the ball is sound, just useless on
this head, the same finding as M19 for `expert_argmax`, now confirmed inside
`certified_topk`.

Honest limits: one prompt, one loaded machine (the ms are indicative; the 0/8 and
8/8 counts are deterministic). This closes the "does the geometry buy skipping"
question for a dense head; a MoE head, where each expert is a narrow shard, is
still the untested shape.
