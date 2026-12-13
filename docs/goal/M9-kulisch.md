# M9 - Kulisch accumulator: the LM-head argmax with no rounding-error term

`benchmarks/real_model_kulisch.py` (this milestone's artifact).

## Hypothesis

The argmax of the Qwen2.5-0.5B LM head can be decided with **zero** rounding-error
term: every float64 is an exact dyadic rational, so each logit can be accumulated
exactly in a Kulisch-style register (a `{exponent: big integer}` dict, normalized to
one big integer). The exact scores must
(a) agree with the float64 dot product to its own rounding,
(b) lie inside the *proven* interval `[z + o - E', z + o + E']` of
`benchmarks/real_model_rounded_bounds.py` (the pessimistic bound of M8), and
(c) give the same argmax as the float head on the scanned set.

## Derivation

For a float64 `x`, `x.as_integer_ratio()` returns `(m, d)` with `d = 2^k`, so
`x = m * 2^(-k)` exactly (`m` an integer, `k >= 0`). For the logit of token `j`

```
s_j = b_j + sum_i W[j,i] * h[i]
```

each term is `m_W * m_h * 2^(e_W + e_h)`. Accumulate `acc[e_W + e_h] += m_W * m_h`
(a big integer per exponent), then normalize with `e_min = min(acc)`:

```
s_j = (b_j_num << (b_j_exp - e_min) + sum_e acc[e] << (e - e_min)) * 2^e_min
```

which is exact - the register is unbounded, so no term is ever dropped or rounded.
Comparing two dyadics `(n, e)` is exact by aligning exponents (`le` in the script).
The error term is identically zero; there is no `epsilon` anywhere.

## Method

- Load `Qwen/Qwen2.5-0.5B` (`local_files_only=True`, float32, CPU), prompt
  `"The capital of France is"`, last-position hidden state `h` (H = 896), and the
  LM head `W` (V = 151936). Verified at load: the head is tied to the embeddings and
  has no bias (`lm_head.bias is None`); the bias path is still kept general.
- Scan a subset: the top 64 tokens by float logit plus 100 random tokens
  (`numpy` seed 0), 164 in total.
- For each token: exact score (timed), float64 dot, the model's float32 logit, and
  the M8 interval at `(S, Sx) = (2^12, 2^9)` (S*Sx = 2^21) and `(2^14, 2^10)`
  (S*Sx = 2^24, the scale where M8 proves the full-vocabulary argmax).
- Exact argmax of the subset with the first-max tie rule, compared to `np.argmax`.
- Self-check: the accumulator is asserted equal to a `Fraction` sum on a random
  64-vector (this check caught a real bug during development: using the denominator
  of `as_integer_ratio` as an exponent).

Reproduce: `python benchmarks/real_model_kulisch.py`.

## Measured (this machine)

Machine: Intel64 Family 6 Model 142, Windows, Python 3.10.4, torch 2.9.1+cpu,
transformers 5.15.0, numpy 2.2.6. CPU only. The machine was also loading models in
parallel, so the speed below varied by run (see limits).

| quantity | value |
|---|---|
| V, H | 151936, 896 |
| float argmax | 12095 |
| subset | 164 tokens (top 64 + 100 random) |
| exact accumulation | 2.642 s -> 62 tokens/s (an unloaded earlier run: 102 tokens/s) |
| exact subset argmax | 12095 = float subset argmax |
| max relative \|exact - float64 dot\| | 0 (they coincide on all 164 tokens) |
| max relative \|exact - model float32 logit\| | 1.835e-05 |
| interval S=2^12, Sx=2^9: violations | 0/164; max E 1.076e+06; max \|exact-center\|/E 0.119 |
| interval S=2^14, Sx=2^10: violations | 0/164; max E 2.213e+06; max \|exact-center\|/E 0.064 |
| exact scores | 2^-60 <= 2^e2 <= 2^-44; max numerator 64 bits |
| extrapolated full scan | V/62 = 2448 s (~41 min); at 102 tokens/s: 1485 s |
| **full scan (run)** | **2,132.8 s at 86 tokens/s: exact argmax 12095 = float argmax** |

Reading: the exact value uses at most 12% (at 2^21) and 6% (at 2^24) of the proven
error term `E` - the M8 bound is sound but pessimistic by roughly 8x / 16x on this
sample. The 1.8e-05 gap to the model's logit is consistent with the float32 forward
pass, not with the exact arithmetic: against a float64 dot the exact score is
bit-identical.

## Honest limits

- **The full scan is done, not asserted by default.** `--full` over all 151,936
  tokens ran in **2,132.8 s (~36 min)** at 86 tokens/s: the exact argmax is
  **12095, equal to the float argmax** - the whole-vocabulary argmax is now
  proven exactly, with no error term, not only on the subset. It is a timed run,
  not part of the default command (the default scans the 164-token subset).
- **Speed.** Pure-Python big-integer accumulation, ~62-102 tokens/s on this loaded
  CPU; a whole-vocabulary exact scan is feasible but slow. The speeds differ
  only because of machine load, not because of the algorithm.
- **Same `h`.** Exactness is over the float64 values the model produced; it does not
  change the float32 forward pass that computed `h`. A different prompt or a
  different `h` changes the answer.
- **Exponent range.** Big integers have no exponent limit (float64 spans down to
  2^-1074 for subnormals); here the exact sums spanned 2^-60..2^-44.
- **Interval cross-check** covers the 164 sampled tokens, not all V.
- 0.5B head; the cost is linear in V for a fixed H.
