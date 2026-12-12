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

Checked bit for bit against `AffineModel._table` / `certify` on a random case
(`check_against_python.py`), and against a plain C reference of the same formula
on every shape and on both winner outcomes (a certified winner and no winner).

## Feature by feature

| XL feature | Verdict for omega-inference | Why |
|---|---|---|
| Static array shapes + shape generics (`f32[S][S]`, monomorphization) | **usable** | one source kernel for d/C = 64/32, 128/64, 256/128; the C symbol is generated per shape |
| `i64` integer arithmetic | **usable with a limit** | same contract as the numpy fast path in `core.py`: the caller must keep values below 2^63. XL has no arbitrary precision, so the pure-Python path stays the reference |
| Compiles to C99, `@export` manifest | **usable** | a C driver (or a Python `ctypes` binding) can call the kernel; `benchmarks/xl/driver.c` does |
| AVX2/FMA SIMD codegen | **does not apply to this kernel** | the generated C contains no `_mm256` intrinsics from XL: its pattern matcher targets float map/reduction loops, not an integer table update. GCC still auto-vectorizes the emitted C (`-fopt-info-vec`: inner loop vectorized with 32-byte vectors), and that is where the speed comes from |
| `@align(n)` struct-of-arrays | **usable later** | would give cache-line-aligned planes if the table ever becomes a struct-based state |
| Parity-before-timing benchmark methodology | **usable now** | already adopted here: `driver.c` compares the XL table to the C reference before timing; omega's own suite compares to dense oracles |
| Exact fixed-width accumulators (Kulisch / bf16 buckets) | **interesting, not needed yet** | relevant to exact float sampling, not to integer margins |
| `lib/xpv4.xl` proven AABB bound | **conceptually relevant** | a bound that includes rounding error is the same certificate template as the affine margin bound |
| Arbitrary-precision integers | **not available** | widest XL scalar is `u64/i64`; a bigint margin table would need a hand-written multi-word integer layer |
| Dict-based observations (`obs: dict[int, int]`) | **not available** | the kernel takes flat arrays plus a `known` mask; the caller converts |
| Closures / first-class functions | **not available** | `expert_argmax` takes expert callbacks, so it cannot be ported without restructuring |
| Dynamic shapes | **not available** | every shape is a compile-time constant: one instantiation per (d, C), which is fine for a benchmark but not for a general library |
| Incremental acquisition (`acquire`) | **not ported** | it is a stateful loop over dict-backed observations and per-feature lazy floors; XL has no dict, no closures and no dynamic allocation of records. It would need a full data-structure redesign |

## What this means

- The **confidence primitive** (`certify`/`verify`) can be an XL kernel today,
  with the same overflow caveat as the numpy path.
- The **adaptive part** (`acquire`), the **expert skipping** (`expert_argmax`)
  and the **sampler** (`envelope_sample`) stay in Python for now: they depend on
  dicts, callbacks and an ideal RNG that XL does not provide.
- Shipping the XL kernel inside the Python package would need a compiled
  extension (ctypes/cffi plus a per-platform build), which would break the
  "stdlib only, pure Python" property. That is a deliberate product decision, not
  a missing experiment; it is not done here.

## Reproduce

```sh
python benchmarks/xl/run_xl_bench.py --xeno-lang <path to a xeno-lang checkout>
```

Needs `xlc.py` (xeno-lang), `gcc` and, for the numpy row, `numpy`.
