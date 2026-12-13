# M14 — Certified argmax of a non-affine activation

**Status:** benchmark implemented and measured (`benchmarks/certified_activation.py`).

## Hypothesis

If a token score is `s_j = p(<w_j, h>)` for a polynomial activation `p` and an
unknown `h` in an integer box, then one token's argmax can be *proved* for the
whole box with interval arithmetic, provided `p` comes with a rigorous bound on
`|tanh - p|`. The proof must never certify a token that the exact oracle does not
pick, and the remainder bound must be derived, not quoted.

## Activation and remainder bound

`p` is the degree-9 Taylor polynomial of `tanh` at 0 on `[-1, 1]`
(`A = 1`, only odd coefficients are non-zero, all exact rationals).

The derivatives of `tanh` are polynomials in `tanh` itself:

```
P_0(t) = t,        P_{k+1}(t) = P_k'(t) * (1 - t^2),        tanh^(k)(x) = P_k(tanh x)
```

so the Taylor coefficient is `c_k = P_k(0)/k!` and the Lagrange remainder for
`|x| <= A` is

```
|tanh(x) - p(x)| <= B_{n+1} * A^(n+1) / (n+1)!,   B_{n+1} = sup_{|x|<=A} |P_{n+1}(tanh x)|
```

Because `|tanh x| <= |x| <= A`, it suffices to bound `P_{n+1}` on `[-A, A]`. That
maximum is bounded **rigorously** by subdividing `[-A, A]` into 1024 pieces and
running interval Horner (exact `Fraction`s) on each piece: the union of the
enclosures contains the true range, so the largest endpoint magnitude bounds the
maximum. This is a real derivation in exact arithmetic; no repository's
"documented error" is trusted as proof.

Measured: derivative max `5.0323e+04`, so

```
REMAINDER = 5.0323e4 * 1^10 / 10! = 1.386775e-02
```

The actual `max |tanh - p|` on a 4001-point dense grid is `6.307079e-03`,
comfortably inside the bound (the bound is conservative by ~2.2x, as expected from
using `[-A, A]` instead of `[-tanh A, tanh A]`).

## Method

- **Score interval.** For token `j`, `x = <w_j, h>` ranges over an integer
  interval `[xlo, xhi]` (exact min/max over the box). Interval Horner on `p` gives
  `p(x) in [q_lo, q_hi]`; adding the remainder gives the activation interval
  `[q_lo - R, q_hi + R]`.
- **Certificate.** With the same fixed tie rule as
  `omega_inference.core._winner` (`T[a][j] >= (j < a)`, first index wins ties),
  token `a` is proven iff `lo(a) - [j < a] >= hi(j)` for every `j != a`. Then for
  every `h`, `tanh(x_a) - [j<a] >= tanh(x_j)`, i.e. `a` is the winner under the
  margin rule.
- **Oracle.** Enumerate every `h` in the box and compute `s_j = p(<w_j,h>)`
  exactly with `fractions.Fraction`; the winner is the lowest-index argmax. A
  *false proof* is a certificate for a token the oracle never picks. A non-gating
  cross-check repeats the argmax with `mpmath.tanh` at 50 dps.
- **Instances.** `H in {2,3}`, `V in {3,4}`, weights in `{-1,0,1}`, box dims with
  `lo in {-1,0}`, `hi = lo + {0,1}`, rejecting any instance with `|<w_j,h>| > A`.
  Seed `20240613`, 400 accepted instances.

## Measured (this machine)

| quantity | value |
|---|---|
| remainder `R` (derived) | `1.386775e-02` |
| observed `max |tanh-p|` (dense) | `6.307079e-03` |
| polynomial image over `[-1,1]` | `[-1.5425, +1.5425]` |
| instances | 400 |
| proof rate | `29/400 = 7.2%` |
| constant-winner instances | 220 |
| proven when winner is constant | `29/220 = 13.2%` |
| **false proofs** | **0** |
| tanh winner != poly winner | 0 instances |
| interval containment violations | 0 (poly), 0 (activation) |
| runtime | `12.67 s` total, `31.67 ms/instance` |

Runtime was measured on a loaded machine (other processes running), so wall time
is indicative only; the exact-arithmetic work is what dominates.

## Honest limits

- **What the oracle proves.** It proves, exactly and exhaustively over the box,
  the argmax of the *polynomial* score `p(<w_j,h>)`. It does not by itself prove
  anything about `tanh`. The link to `tanh` is the remainder bound: the
  certificate uses `[q_lo - R, q_hi + R]`, so a proof is a proof about the true
  `tanh` scores *given* that bound. The `mpmath` tanh oracle is a cross-check
  only (it agreed on all 400 instances, but it gates nothing).
- **What the remainder bound assumes.** That the derivative recurrence
  `P_{k+1} = P_k'(1-t^2)` and the interval-Horner enclosure are correct, and that
  `|tanh x| <= |x|`. All are elementary; the arithmetic is exact rational, so no
  rounding assumption enters. It bounds `tanh` on `[-1,1]`, not outside.
- **The domain is small.** `A = 1` forces integer scores into `{-1,0,1}`, so score
  gaps are coarse and the `>= 1` margin for earlier tokens is hard to meet; hence
  the modest 7.2% proof rate. This is an honest property of the setup, not a bug.
- **Alternatives that would be tighter.** (1) Bound `P_{n+1}` on
  `[-tanh A, tanh A]` (with a rational upper bound for `tanh A`) instead of
  `[-A, A]`; (2) a minimax/Chebyshev polynomial with a certified error bound,
  which would allow a larger domain (e.g. `[-3,3]`) and much better separation;
  (3) higher degree does *not* help near `A = 1` much because `tanh`'s nearest
  singularity is at `i*pi/2`.
- **Not done.** The optional comparison against the SPEAR/superspear repos'
  claimed error via `gh` was not performed in this run.
