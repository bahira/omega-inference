# Could omega-inference be written in XL? (applicability)

Short answer: **partly.** The batch margin table plus the winner test - the hot
primitive behind `certify`/`verify` - ports cleanly to XL in the int64-safe
regime and is measured much faster than both Python paths
(`docs/goal/xl-benchmarks.md`). The rest of the library does not port as-is:
omega-inference is built on arbitrary-precision integers, dict-based
observations and callback-driven incremental acquisition, none of which XL
expresses today.

## What was actually built

`benchmarks/xl/margin_table.xl`:

- `table<D: usize, C: usize>` - the exact margin table
  `T[a][j] = b[a]-b[j] + sum_i (W[a][i]-W[j][i]) * x_i`, with `x_i` the
  observation when known and the box bound otherwise. `WT` is `W` transposed so
  the inner loop is contiguous.
- `pick<C: usize>` - the same fixed tie rule as `_winner` (`T[a][j] >= j<a`).
- `certify_64_32`, `certify_128_64`, `certify_256_128` - `@export` wrappers that
  instantiate the shape generics at the three sizes used by the Python benchmark.
- `acquire<D: usize, C: usize>` - `acquire` with the three strategies of
  `core.py` (fixed order, static swing impact order, greedy), reading one input
  at a time and updating the margins incrementally; `acquire_64_32` and
  `acquire_128_64` export it.
- `sm_next` / `envelope_sample_64` - the exact envelope sampler of `core.py`
  with a splitmix64 RNG (XL has no closures, so the weight callback is an array
  and the kernel counts the reads it would do lazily).

`benchmarks/xl/topk_pass.xl`:

- `pass<K, V>` / `run_loop<K, V>` / `head_topk_8_151936` - the bookkeeping pass
  (split, k-th best via a 128-entry min-heap, exclusion), the whole
  `certified_topk` loop (widest-box shard first, exact scores accumulated, the
  same two stop conditions), and the whole head in one kernel (the int32 shard
  dot products with int64 accumulation, the boxes, the loop).
  `topk_pass_8_151936` and `topk_loop_8_151936` export the first two.
  They port where `expert_argmax` cannot because the boxes and the expert scores
  are arrays, not callbacks. Checked against `core._topk_pass`,
  `core.certified_topk` and the numpy head on the real head (identical k-th
  best, excluded count, support and evaluation count): the pass is 6-16 ms
  against 3-13 s in Python, the loop 82-315 ms against 4.9-109 s, the whole head
  648 ms against 4.46 s (`docs/goal/xl-benchmarks.md`). The pass check also
  caught a real heap bug in the first version.

Checked bit for bit against `AffineModel._table` / `certify` on every shape
(`check_against_python.py`), against a plain C reference of the same formula in
the driver, `acquire`'s reads and winner against the Python `acquire` for all
three strategies, and the sampler's draws and weight reads against
`envelope_sample` for the same 64 RNG seeds.

The sampler is also the one kernel where XL's SIMD domain (float loops) could
have mattered: it does not, because the exact sampler is integer arithmetic, and
XL's pattern matcher only vectorizes float map/reduction loops. Measured: the XL
integer kernel is 241x faster than Python, and the generated C has no XL-emitted
intrinsics - GCC auto-vectorizes what it can.

## Feature by feature

| XL feature | Verdict for omega-inference | Why |
|---|---|---|
| Static array shapes + shape generics (`f32[S][S]`, monomorphization) | **usable** | one source kernel for d/C = 64/32, 128/64, 256/128; the C symbol is generated per shape |
| `i64` integer arithmetic | **usable with a limit, improvable** | same contract as the numpy fast path in `core.py`: the caller must keep values below 2^63. XL has no builtin bigint, but `margin_table_i128.xl` builds a 128-bit integer from i64 words and reproduces the exact Python table 13x beyond 2^63 (6.7x the i64 cost); a variable-width bigint would be the same struct with more words. The pure-Python path stays the reference |
| Compiles to C99, `@export` manifest | **usable** | a C driver (or a Python `ctypes` binding) can call the kernel; `benchmarks/xl/driver.c` does |
| AVX2/FMA SIMD codegen | **does not apply to this kernel** | the generated C contains no `_mm256` intrinsics from XL: its pattern matcher targets float map/reduction loops, not an integer table update. GCC still auto-vectorizes the emitted C (`-fopt-info-vec`: inner loop vectorized with 32-byte vectors), and that is where the speed comes from |
| `@align(n)` struct-of-arrays | **usable later** | would give cache-line-aligned planes if the table ever becomes a struct-based state |
| Parity-before-timing benchmark methodology | **usable now** | already adopted here: `driver.c` compares the XL table to the C reference before timing; omega's own suite compares to dense oracles |
| Exact fixed-width accumulators (Kulisch / bf16 buckets) | **interesting, not needed yet** | relevant to exact float sampling, not to integer margins |
| `lib/xpv4.xl` proven AABB bound | **conceptually relevant** | a bound that includes rounding error is the same certificate template as the affine margin bound |
| Arbitrary-precision integers | **not builtin, but buildable** | widest XL scalar is `u64/i64`; `benchmarks/xl/margin_table_i128.xl` implements an exact 128-bit integer from i64 words (add, neg, mul, compare) and matches Python beyond 2^63. True arbitrary precision needs a variable-width representation |
| Dict-based observations (`obs: dict[int, int]`) | **not available** | the kernel takes flat arrays plus a `known` mask; the caller converts |
| Closures / first-class functions | **not available** | `expert_argmax` takes expert callbacks, so it cannot be ported without changing its interface (eager arrays lose the skipping); XL has no function pointers. `certified_topk`'s bookkeeping pass does port (`topk_pass.xl`) because its bounds are plain arrays |
| Dynamic shapes | **not available** | every shape is a compile-time constant: one instantiation per (d, C), which is fine for a benchmark but not for a general library |
| Incremental acquisition (`acquire`) | **ported** | the three strategies are reimplemented in XL and match Python's reads and winner; no dict and no lazy floor cache (the floor is recomputed inline, a `[D][C][C]` cache would not fit on the stack at d=128, C=64) |

## What this means

- The **confidence primitive** (`certify`/`verify`) and the **adaptive reads**
  (`acquire`, all three strategies) have XL kernels today, with the same overflow
  caveat as the numpy path.
- The **expert skipping** (`expert_argmax`) stays in Python for now: it depends
  on expert callbacks that XL cannot express.
- Shipping the XL kernel inside the Python package would need a compiled
  extension (ctypes/cffi plus a per-platform build), which would break the
  "stdlib only, pure Python" property. That is a deliberate product decision, not
  a missing experiment; it is not done here.

## Reproduce

```sh
python benchmarks/xl/run_xl_bench.py --xeno-lang <path to a xeno-lang checkout>
```

Needs `xlc.py` (xeno-lang), `gcc` and, for the numpy row, `numpy`.
