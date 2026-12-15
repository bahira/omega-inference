# M22: the certificate compiled in C - is the 14x cost just "int64 matmul gets no BLAS"?

Script: `benchmarks/cert_c.py` (`python benchmarks/cert_c.py [--model MODEL]`), kernel
`benchmarks/cert_kernel.c`.

## Hypothesis

The proven head certificate costs 14-23x the dense float head because `wq @ hq` is one
int64 matmul that gets no BLAS. In C with `-O3` (and `-mavx2`, which lets gcc
auto-vectorize the int64 reduction, per M18), the same certificate should be far cheaper.

## Method

- `cert_kernel.c` recomputes exactly `HeadProver.certify()`: `z = wq @ hq`, the per-token
  `E_j = ceil(row_abs[j]*S/2 + h_abs*Sx/2 + H/4) + 1`, `lo/hi`, the first-index argmax of
  `z + o`, the tightest gap against every rival (`lo_a - (j<a) - hi_j`), the rival count.
- The 4-row-blocked reduction reads `hq` once per 4 tokens; the inner loop is what gcc
  vectorizes (`-fopt-info-vec`: "loop vectorized using 32 byte vectors" with `-mavx2`,
  nothing without it).
- `cert_c.py` dumps `HeadProver`'s own quantization (`wq`, `hq`, `o`, `row_abs`, `h_abs`)
  to a binary file, builds the kernel twice (with and without `-mavx2`), and checks every
  returned field against `HeadProver.certify()`.
- The kernel times its own compute (matmul + O(V) pass), best of 3, file read excluded;
  the Python side is the median of 5. Same prompt ("The capital of France is").

## Measured

Qwen2.5-0.5B, V = 151936, H = 896:

| S*Sx | proven | winner | gap | identical to Python | HeadProver | C -mavx2 | C plain | dense float |
|---|---|---|---|---|---|---|---|---|
| 2^22 | yes | 12095 | 2,093,215 | **yes** | 1360 ms | **129 ms** | 123 ms | 77.4 ms |
| 2^24 | yes | 12095 | 12,609,164 | **yes** | 1593 ms | **163 ms** | 171 ms | 77.4 ms |

Qwen2-0.5B-Instruct (a case that does not prove at 2^22, to check parity on `proven = false`):

| S*Sx | proven | winner | gap | identical | HeadProver | C -mavx2 | C plain | dense float |
|---|---|---|---|---|---|---|---|---|
| 2^22 | no | 32671 | -691,782 | **yes** | 1100 ms | 180 ms | 235 ms | 59.4 ms |
| 2^24 | yes | 32671 | 1,481,291 | **yes** | 1104 ms | 191 ms | 217 ms | 59.4 ms |

Reading: the C certificate is **~10x faster than `HeadProver`** (1360 -> 129 ms) and now
costs **1.7-2.1x the dense float head** on Qwen2.5-0.5B (vs 14-23x in Python) - the TOP 10
#1 target was "under ~2x". Every field matches the Python certificate, including a
non-proving case.

`-mavx2` does **not** consistently help (129 vs 123, 163 vs 171, 180 vs 235, 191 vs 217:
the winner flips between runs). The matmul streams ~1 GB of int64 weights once per query,
so it is bandwidth-bound, not compute-bound: vectorizing the reduction cannot fix that.
This is the same lesson as M18, measured end to end.

## int32 operands (the bandwidth fix)

The weights and the query are stored as int32 instead of int64 (half the bytes
streamed), with int64 accumulation. The product is exact (`32x32 -> 64`) and the
sum is exact while `H * max|wq| * max|hq| < 2^63` - checked by the driver before
the dump (it also checks that both operands fit int32). `z` is checked
bit-identical to numpy's int64 matmul, and every certificate field against
`HeadProver`.

Qwen2.5-0.5B, same prompt, one loaded run (the dense head was 180.5 ms here, vs
77.4 ms in the table above - compare ratios within this run only):

| S*Sx | proven | winner | gap | identical (fields + z) | HeadProver | C int32 avx2 | C int32 plain | dense float |
|---|---|---|---|---|---|---|---|---|
| 2^22 | yes | 12095 | 2,093,215 | **yes** | 3832 ms | **164 ms** | 410 ms | 180.5 ms |
| 2^24 | yes | 12095 | 12,609,164 | **yes** | 3898 ms | **212 ms** | 366 ms | 180.5 ms |

Reading: the certificate now costs **0.91x / 1.17x the dense float head** (it was
1.7-2.1x with int64), i.e. at 2^22 it is cheaper than one dense float matmul. And
`-mavx2` now matters: 2.5x and 1.7x over the plain build, because gcc can use
`vpmuldq` (32x32 -> 64) on int32 operands where the int64 reduction only got the
non-AVX2 code path. Halving the streamed bytes is the win; the vectorization is a
bonus that only exists in this form.

### On a clean CI runner

Same prompt on a GitHub Actions ubuntu-latest runner (raw output in
`bench-results/real/cert_c.txt`): dense float head **29.5 ms**, HeadProver 133 ms,
C int32 avx2 **38 ms**, C plain 39 ms, at both scales, every field identical.

Reading: the certificate costs **1.29-1.35x the dense head** there across CI runs (0.91-1.17x locally)
and is 3.5x faster than `HeadProver` - the absolute numbers are far better than on
the loaded 2-core laptop, but the ratio to the dense head is worse, because the
runner's float matmul is relatively faster. `-mavx2` did **not** help there
(38 vs 39 ms): that CPU has enough memory bandwidth that halving the reduction
work buys nothing, so the vectorization gain is machine-dependent, measured on the
laptop only. The `tightest_gap` integer also differs from the local run
(2,093,315 vs 2,093,215 at 2^22): the quantization derives from a float forward
pass whose low bits depend on the platform's BLAS, so each certificate is exact
for its own quantization (identical to Python in both runs, same winner, same
`proven` verdict) but the gap integer is not bit-reproducible across machines.

## Honest limits

- One prompt per model, one machine (2-core i7-7660U, loaded): the ms numbers swing by
  tens of percent, only the ~10x and the parity are solid.
- The kernel is a benchmark artifact, not part of the package: the library stays pure
  Python + optional numpy, and no compiled extension is shipped.
- The kernel has no overflow guard of its own: `cert_c.py` asserts `H * max|wq| * max|hq| < 2^63`
  and that both operands fit int32 before dumping, but a hand-written input could overflow.
  The library path stays pure Python + optional numpy, no compiled extension is shipped.
- 0.5B head only; cost is linear in V for a fixed H.
