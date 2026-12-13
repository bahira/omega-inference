# M17 - proof rate of the integer certificate on a real head

**Question.** When does the proven integer certificate of the float LM head actually succeed?
The certificate (`HeadProver` in `benchmarks/real_model_rounded_bounds.py`) is exact: it proves
the argmax when the lower end of the winner's interval clears every rival's upper end. It is not
a predictor of a float argmax - it either separates the intervals or it does not.

**Answer, measured.** On Qwen2.5-0.5B, 24 prompts, CPU: **15/24 proven at S*Sx=2^22, 18/24 at
2^24**. Every failure is a *flat* prompt (top-2 float64 gap < 0.35); every success has a gap
> 0.6. The certificate never picked a wrong winner (24/24 against the float64 argmax at both
scales), and float32 and float64 agreed on all 24 prompts.

Run: `python benchmarks/real_model_proof_rate.py --json proof_rate.json` (Windows, 2-core
Intel i7-7660U, torch 2.9.1 CPU, transformers 5.15.0, numpy 2.2.6, shared and loaded machine -
all timings below are noisy).

## Hypothesis

For a prompt whose top-1 and top-2 scores are far apart relative to the error term E, the
interval certificate separates and proves the argmax; for a flat prompt (gap of the order of E)
it cannot. Joint counts of "top-2 gap > 2E" against "proven" are the test.

## Method

- Model `Qwen/Qwen2.5-0.5B`, cached locally, weights and activations in float32, last-position
  hidden state `h` (896), lm_head `W` (151936 x 896), bias `b`.
- 24 prompts: the 16 of `real_model_page_bounds.py` plus 8 new ones.
- For each prompt and each (S, Sx): `HeadProver(h, W, b, S, Sx).certify()` - the quantization is
  `W = wq/S + ew`, `h = hq/Sx + eh`, the integer score is `z = wq @ hq`, the scaled error term
  `E_j = ceil(row_abs[j]*S/2 + h_abs*Sx/2 + H/4) + 1` (integer units of `1/(S*Sx)`).
- The exact top-2 gap is `s = b + W @ h` in float64, `gap = s[1st] - s[2nd]`.
- E is in scaled integer units and the gap in score units, so "gap > 2E" is tested as
  `gap * S * Sx > 2 * max_E`.
- The benchmark cross-checks its own prompt-0 tensors against `real_model_rounded_bounds.head()`:
  h, W, b and the logits are **identical (True)**.

## (a) 24 prompts at two scales

| S*Sx | proven | median tightest gap | median rivals above lo_a | max E | median top-2 gap | winner = float64 argmax |
|---|---|---|---|---|---|---|
| 2^22 (S=2^13, Sx=2^9) | **15/24** | 774,826 | 1 | 1.344e6 | 6.983e-1 | 24/24 |
| 2^24 (S=2^14, Sx=2^10) | **18/24** | 7,370,316 | 1 | 2.688e6 | 6.983e-1 | 24/24 |

`rivals above lo_a` counts the tokens (the winner included, since its own upper end is above its
own lower end) whose upper end exceeds the winner's lower end; a median of 1 means "only the
winner itself" for proven prompts.

Joint counts of (top-2 gap > 2E) x (proven):

| S*Sx | both | gap only | proven only | neither | phi |
|---|---|---|---|---|---|
| 2^22 | 15 | 0 | 0 | 9 | **1.00** |
| 2^24 | 18 | 0 | 0 | 6 | **1.00** |

A perfect separation on 24 points: at 2^22 every proven prompt has gap*2^22 > 2E and every
unproven one has gap*2^22 < 2E. Raw gaps separate them too (proven: d >= 0.628, unproven:
d <= 0.341). This is a correlation of two thresholds on 24 prompts of one head, not a law.

Per prompt (P = proven, g = tightest gap in scaled units, r = rivals above lo_a, E = max_E,
d = top-2 float64 gap):

| # | prompt | 2^22 | 2^24 | d |
|---|---|---|---|---|
| 0 | The capital of France is | P g=2093215 r=1 | P g=12609164 r=1 | 1.013 |
| 1 | The largest planet in the solar system is | P g=7099586 r=1 | P g=33542811 r=1 | 2.311 |
| 2 | In 1969, humans first landed on | P g=15040494 r=1 | P g=65138594 r=1 | 4.172 |
| 3 | The chemical symbol for gold is | P g=402462 r=1 | P g=6009877 r=1 | 0.628 |
| 4 | My favorite kind of music is | - g=-1724995 r=5 | - g=-3307578 r=3 | 0.038 |
| 5 | The quick brown fox jumps over | P g=16491424 r=1 | P g=71316401 r=1 | 4.546 |
| 6 | Once upon a time there was a | - g=-1597565 r=3 | - g=-2252213 r=2 | 0.103 |
| 7 | The speed of light in a vacuum is | P g=2775106 r=1 | P g=15836777 r=1 | 1.227 |
| 8 | Paris is known for its | - g=-848560 r=3 | P g=1298676 r=1 | 0.341 |
| 9 | The function that returns the length of a list in Python is | - g=-1617394 r=2 | - g=-2047834 r=2 | 0.141 |
| 10 | Water boils at a temperature of | P g=17505687 r=1 | P g=75329028 r=1 | 4.805 |
| 11 | The author of Romeo and Juliet is | - g=-1793457 r=4 | - g=-2756537 r=4 | 0.090 |
| 12 | A neural network is trained by | - g=-1771501 r=2 | - g=-2171342 r=2 | 0.165 |
| 13 | The largest ocean on Earth is | P g=508192 r=1 | P g=6621318 r=1 | 0.651 |
| 14 | One plus one equals | P g=7087417 r=1 | P g=32256625 r=1 | 2.148 |
| 15 | The planet closest to the sun is | - g=-2256508 r=2 | - g=-3703029 r=2 | 0.076 |
| 16 | The square root of 144 is | - g=-881097 r=3 | P g=1297403 r=1 | 0.371 |
| 17 | The first president of the United States was | - g=-538513 r=4 | P g=2388044 r=1 | 0.410 |
| 18 | A triangle with three equal sides is called | P g=3363991 r=1 | P g=18133715 r=1 | 1.363 |
| 19 | The currency used in Japan is | P g=457044 r=1 | P g=6611187 r=1 | 0.662 |
| 20 | The chemical formula for table salt is | P g=9520515 r=1 | P g=43310831 r=1 | 2.880 |
| 21 | The largest mammal on Earth is | P g=5637879 r=1 | P g=27133313 r=1 | 1.895 |
| 22 | If today is Monday, tomorrow is | P g=1041460 r=1 | P g=8119313 r=1 | 0.735 |
| 23 | The opposite of hot is | P g=1474808 r=1 | P g=10102346 r=1 | 0.857 |

## (b) Split sweep on the most marginal proved prompt

Prompt 3, "The chemical symbol for gold is" (smallest tightest gap among the 2^22 proofs,
402,462). At a fixed product the *split* decides, not the product alone:

| S*Sx | S, Sx | proven | tightest gap | rivals | max E |
|---|---|---|---|---|---|
| 2^20 | 2^8, 2^12 | - | -15,694,986 | 7363 | 8.55e6 |
| 2^20 | 2^10, 2^10 | - | -3,588,918 | 15 | 2.15e6 |
| 2^20 | 2^12, 2^8 | - | -424,287 | 2 | 5.74e5 |
| 2^20 | **2^14, 2^6** | **P** | 202,328 | 1 | 2.93e5 |
| 2^21 | 2^8, 2^13 | - | -31,386,548 | 7359 | 1.71e7 |
| 2^21 | 2^10, 2^11 | - | -7,166,076 | 15 | 4.28e6 |
| 2^21 | 2^12, 2^9 | - | -801,392 | 2 | 1.11e6 |
| 2^21 | **2^14, 2^7** | **P** | 588,285 | 1 | 4.27e5 |
| 2^21 | **2^16, 2^5** | **P** | 448,767 | 1 | 7.04e5 |
| 2^22 | 2^8, 2^14 | - | -62,769,807 | 7356 | 3.42e7 |
| 2^22 | 2^10, 2^12 | - | -14,320,395 | 15 | 8.56e6 |
| 2^22 | 2^12, 2^10 | - | -1,556,987 | 2 | 2.18e6 |
| 2^22 | **2^14, 2^8** | **P** | 1,363,310 | 1 | 6.94e5 |
| 2^22 | **2^16, 2^6** | **P** | 1,629,753 | 1 | 7.71e5 |
| 2^23 | 2^9, 2^14 | - | -63,049,532 | 136 | 3.42e7 |
| 2^23 | 2^11, 2^12 | - | -12,004,942 | 4 | 8.57e6 |
| 2^23 | **2^13, 2^10** | **P** | 896,058 | 1 | 2.22e6 |
| 2^23 | **2^15, 2^8** | **P** | 3,808,913 | 1 | 8.53e5 |
| 2^23 | **2^17, 2^6** | **P** | 3,528,784 | 1 | 1.41e6 |
| 2^24 | 2^10, 2^14 | - | -57,245,036 | 15 | 3.42e7 |
| 2^24 | 2^12, 2^12 | - | -6,090,844 | 2 | 8.59e6 |
| 2^24 | **2^14, 2^10** | **P** | 6,009,877 | 1 | 2.30e6 |
| 2^24 | **2^16, 2^8** | **P** | 8,730,919 | 1 | 1.17e6 |

9 of 23 splits prove. Small S (2^8..2^12) never proves, whatever the product: the hidden-state
quantization error `h_abs/(2S)` dominates E. The best splits here put most of the budget in S.

## (c) float32 vs float64 argmax

torch's float32 logits (`out.logits`, the model's own float32 head) against the float64 argmax
of `W @ h + b`: **0/24 disagreements**, at both scales the certified winner equals both. This is
a different question from the certificate: it says the float32 head itself is not the source of
ambiguity on these prompts (the top-2 gaps are >= 0.038, i.e. 7-8 orders of magnitude above
float32 resolution), it does not prove anything.

## (d) Cost

| | ms (median) |
|---|---|
| dense float head, float64 | 134.63 |
| dense float head, float32 | 82.22 |
| certificate at 2^22 | 3506.17 (**26.0x** the dense float64 head) |
| certificate at 2^24 | 2159.34 (**16.0x**) |

The certificate is a proof, not a speedup: one int64 matmul plus a Python loop over 151,936
tokens, versus a BLAS float matmul. An earlier run of the same script measured 156.09 / 82.91 /
4189.20 / 3523.71 ms, so these numbers move by tens of percent under load - and the 2^24
certificate being *faster* than the 2^22 one is noise (the matmul has the same shape at both
scales; only the Python loop's cost varies).

## Honest limits

- **One head, one model, one machine.** Qwen2.5-0.5B, 896 hidden dims, 151,936 tokens, CPU
  float32, shared and loaded machine. Nothing here is a statement about larger models or GPUs.
- **"Proven" means exactly one thing**: the winner's interval lower end clears every rival's
  upper end under the stated quantization bound. It does not mean the winner is a *good* token,
  and it says nothing about the rest of the ranking (a proven top-1 can still have a badly wrong
  top-10).
- The error bound is a worst case over the row: `max_E` is the largest per-token E, while the
  separation that matters is against the tightest rival's own interval. The 2E correlation is
  therefore indicative, fitted on 24 prompts.
- Timings are noisy under machine load; treat (d) as order of magnitude.
- int64 headroom was not stressed here (the products are far below 2^63 at these scales); the
  overflow guard is covered by the existing fuzz test, not by this benchmark.

## Verified / not checked

Verified (from the run): h/W/b/logits identical to `head()`; 15/24 and 18/24 proofs; winners
equal to the float64 argmax 24/24 at both scales; 0/24 float32-vs-float64 disagreements; the
sweep table; the joint counts.
Not checked: other models, top-k certificates, batched prompts, GPU behaviour, and whether the
same split preference (S over Sx) holds on a head with a different weight/activation magnitude
balance.
