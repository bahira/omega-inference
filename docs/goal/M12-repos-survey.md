# M12 - Survey of `bahira` public repos: techniques omega-inference does not use yet

Survey method: `gh repo list bahira --limit 60` (59 repos), then README/usecase
docs read through `gh repo view` / `gh api` for the relevant ones. Tree listings
checked for `xeno-exact-numerics`, `xeno-kv`, `experiments`. Nothing was cloned.

**Evidence legend.** `[V]` = verified from repo content I read (README, usecase
README, or file listing). `[D]` = only from the repo description, not checked in
code.

**What omega-inference already does** (from `docs/goal/experiments.md` and
`src/omega_inference/core.py`): affine box margins, per-expert box + L1 ball,
adaptive acquisition, exact envelope sampling, CDF/support certs, XPv4 flat pages
and k-d tree, a rounding-error certificate for a float head, a C kernel. The
grep of `core.py` finds no Kulisch, no Freivalds, no Hölder bound.

## Ranked candidates

### 1. Kulisch exact accumulation for the float-head certificate - `xeno-exact-numerics` `[V]`

- **Repo / evidence:** `xeno-exact-numerics`, `usecases/xeno_bucket/bucket1.c`
  (#02 "Zero-Cancellation Kulisch-Bucket"), `README.md` ("Group weights by
  exponent and a dot product becomes a sum of exact int64 bucket terms",
  associativity `1T == 8T`, `memcmp == 0`). Shared engine
  `usecases/xeno_bucket/xeno_bucket_common.h`.
- **What it does:** a BF16 value is an exact 9-bit integer times a power of two,
  so a dot product split by exponent bucket is an exact int64 sum, order
  independent, with no cancellation error.
- **Why relevant:** `experiments.md` section 12 proves a float-head argmax only
  from `S*Sx = 2^23` because the error term `E'_j` is pessimistic and it says
  explicitly that "a Kulisch exact dot product would certify with no error term
  at all". This is the named next step, from the user's own repo.
- **Experiment:** add `exact_dot(w_row, h)` in `benchmarks/real_model_rounded_bounds.py`
  that decomposes the quantized weights and hidden state into exponent buckets
  and accumulates in Python ints (arbitrary precision, exact by construction).
  Keep the existing interval certificate as the baseline. Measure: (a) proven /
  not proven at S = 2^9..2^13, (b) tightest gap, (c) max error term (must be
  exactly 0), (d) runtime vs the current path. Check against `Fraction` on the
  same 21 sampled tokens.
- **Falsifier:** if the exact score still fails to prove the argmax below 2^23,
  the error term was not the blocker (the margin itself is too small) and the
  hypothesis is false.
- **Effort / signal:** low (one function, one script) / high. This is the only
  candidate that directly closes a limit documented in the project.

### 2. Freivalds verification in GF(2^61-1) of a remote certificate - `xeno-exact-numerics` `[V]`

- **Repo / evidence:** `usecases/xeno_plusultra/plus_ultra1.c` (#02 "Freivalds
  GF(2^61-1) Proof": `Honest=VERIFIED | 1-Bit Server Cheat Caught=100% |
  Pr_miss <= 2^-61`), `usecases/xeno_plusultra/README.md`.
- **What it does:** the verifier checks a claimed matmul result with one random
  GF(2^61-1) inner product instead of recomputing it, with failure probability
  2^-61 against any cheating prover.
- **Why relevant:** `AffineModel.verify(cert)` in `core.py` checks a certificate
  the local prover built. `xpv4-kv-router` `[V]` and the dual-blind matmul idea
  `[V]` both move the computation to another party. omega has no probabilistic
  check for a prover it does not trust.
- **Experiment:** implement `freivalds_verify(model, obs, claimed_table, rng)`:
  draw a random vector `r` mod `p = 2^61-1`, compare `r^T T` with the cheap
  `(r^T W) h + (r^T b)` recomputation. Test: honest table passes; a table with
  one flipped entry is rejected, measured over many seeds; compare cost with
  recomputing `_table` fully. `tests/test_core.py` already has
  `test_verify_rejects_forged_certificates`, so a forger case exists.
- **Falsifier:** if a single-entry forgery survives with non-negligible rate
  across seeds, the reduction is wrong for this matrix shape.
- **Effort / signal:** medium / medium. Adds a new API surface, not a speed win
  on local work.

### 3. Hölder exponent bound as a third upper bound - `xeno-kv` `[V]`

- **Repo / evidence:** `xeno-kv` `README.md` ("Why Hölder pruning is exact":
  `|<Q,K>| < sum_d |Q_d| * 2^(e_d+1)` with per-coordinate max unbiased exponent
  `e_d`, "zero false negatives"), `xeno_system.c`.
- **What it does:** bounds an inner product from the per-coordinate magnitude
  exponent of the data instead of a global L1 radius, so it is tight when the
  coordinates have very different scales.
- **Why relevant:** `expert_argmax` and the page bound use a box and an L1 ball.
  The mean-weight-direction page sort in `real_model_page_bounds.py` assumes a
  uniform radius; a per-dimension exponent bound is a third, cheap, sound term
  `max b + min(box, ball, holder)`.
- **Experiment:** in `benchmarks/real_model_page_bounds.py`, precompute `e_d`
  per page from the integer weight range, add the Hölder bound to the existing
  `min(...)`, and measure tokens evaluated / fraction of dense and pages opened
  on the Qwen2.5-0.5B head across page sizes 32..256, plus assert 0 mismatches
  against the dense argmax on 16 prompts.
- **Falsifier:** if the fraction of dense stays within noise of 98.5-98.8% for
  every page size, the bound adds nothing on a dense head and should be dropped.
- **Effort / signal:** low / medium. The honest expectation is small, given
  sections 6-7, but it is a cheap, exact test of a bound omega does not have.

### 4. Vocabulary reordering (SimHash + Gray + radix) before paging - `xpv4-xenosort-d128` `[D]`

- **Repo / evidence:** description only: "SimHash + Gray + radix reordering of
  2^20 keys, measured against the XPv4 dual AABB/ball page hierarchy at D=128".
  Not checked in code.
- **Why relevant:** sections 6-7 show a dense head defeats page pruning because
  pages are built on a projection sort. A Gray/radix order groups near-duplicate
  rows, which should shrink the exact integer box of each page.
- **Experiment:** reorder the Qwen head rows by SimHash then Gray code, rebuild
  pages, and compare page box widths (`sum(hi - lo)`) and tokens evaluated with
  the same 16 prompts. Same oracle check.
- **Falsifier:** if the mean page box width does not shrink, reordering cannot
  help and the claim stays a description.
- **Effort / signal:** low / low-medium (ordering cost is one-time, per head).

### 5. Certified polynomial activations for non-affine heads - `SpearVM` / `superspear` `[V]`

- **Repo / evidence:** `SpearVM` `README.md` (certified SPEAR approximations of
  gelu/erf/tanh, "fused GELU approximation has documented maximum error around
  2e-5"); `superspear` `README.md` (`kernels.*.meta`, MISRA-C export, parity
  audits). `[V]` that the error bound exists, but I did not read where it is
  proven.
- **Why relevant:** omega is affine-only, so a head with an activation cannot be
  certified. A polynomial plus a rigorous remainder bound gives an exact
  interval image over an integer box.
- **Experiment:** take one SPEAR kernel and its `meta` error, lift it to an
  interval extension, and certify `argmax` of `gelu(W h)` on a small trained
  head against a dense `Fraction` oracle.
- **Falsifier:** if the documented 2e-5 error is larger than the top-2 margin
  (plausible, given section 12), no certificate exists and this is a dead end
  without a tighter bound.
- **Effort / signal:** medium-high / uncertain. Needs the error bound to be
  proven, not measured, which is the open question.

### Not pursued, and why

- `xeno-moe`, `xpv4-moe-d128` `[V]/[D]`: Top-2 exact routing is already what
  `expert_argmax` does; the zero-copy speedup did not reproduce in
  `xeno-moe`'s own README (0.73x to ~0.93x on 2 cores).
- `xeno-photon` `[V]`: 3-tier INT8 BVH and signed-interval pruning overlap the
  existing k-d tree and box bounds; the paper's numbers were not re-run there.
- `xeno-kv` semantic eviction `[V]`: a recall heuristic, not an exact
  certificate, so it does not fit omega's exactness contract.
- `xpv4-sharpe-d128`, `xpv4-rocs-d128` `[D]`: Dinkelbach ratio maximization, no
  connection to certification.
- `experiments` Plato's Key `[V]`: cross-model latent transfer; its
  blind-isometry result (argmax invariant) is interesting but there is no
  concrete certificate experiment yet.

## Top 3 follow-ups

1. **Kulisch exact accumulation** (#1): zero error term, closes the limit stated
   in `experiments.md` section 12. Cheapest and highest signal.
2. **Freivalds GF(2^61-1) verification** (#2): lets `verify` check a prover it
   does not trust, which no current omega path can do.
3. **Hölder exponent bound** (#3): a third sound bound for `expert_argmax` and
   pages, low effort, exact, with an explicit falsifier.

Residual risk: #4-#5 rest on repo descriptions or docs I did not trace to code;
only #1-#3 were checked against file paths I read. No numbers here were
re-measured - all quoted figures come from the repos' own READMEs.

## Outcome (measured, after the survey)

### 3. Hölder exponent bound - tested and rejected

Implemented as a third sound bound in `expert_argmax` (`|<q,x-c>| <= min(2|g|*Rinf, |g|*R1)`,
q = g*(e_j - e_a)), then measured against the box+ball bounds on 2000 random instances
(n=6, K=8) and 1000 anisotropic ones (half-widths 1 except 40 on one axis):
**identical expert-evaluation counts in both settings** (11,092 vs 11,092 and
5,602 vs 5,602), 0 oracle mismatches. The falsifier set in the design ("no gain over the
current bounds means drop it") was hit, so the change was reverted. Reason: with these
boxes the plain box bound `hi[j]-lo[a]` already dominates both the L2 ball and the
Hölder bound.

### 1. Kulisch exact accumulation and 2. Freivalds verification

Freivalds verification is done and measured in `M10-freivalds.md` (one-sided
error `1/q`, 37-62x faster than recomputing in pure Python). Kulisch exact
accumulation is being implemented and measured in parallel (`M9-kulisch.md`).
