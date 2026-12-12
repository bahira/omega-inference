# XL (Xeno-AI Language) - repository survey

Clone surveyed: `C:\Users\Yuri\AppData\Local\Temp\opencode\xeno-lang` (v0.1, MIT).
All paths below are relative to that clone. Numbers from `docs/RESULTS_50.md` are marked
"from the XL docs" - none were re-measured here.

## 1. What XL is

XL is a small, statically shaped, "AI-native" language that compiles to C99
(`README.md:16-19`). Tensor shapes are compile-time facts in the type system, AI
primitives (activations, softmax, bf16 packing, ...) are builtins or runtime helpers, and
one backend specializes the same source for scalar or AVX2+FMA (plus an AArch64 NEON path)
targets (`README.md:16-19`, `docs/DESIGN.md:5-18`). It ships a real compiler (`xlc.py`), a
header-only runtime, a standard-library set (`lib/`), and a 73-kernel benchmark. The
project calls itself v0.1 and explicitly "not yet a production language"
(`README.md:19`, `docs/RELEASE_v0.1.md:52`).

## 2. Language features worth knowing

**Types** (`docs/LANGUAGE.md` §2):
- Scalars `f32 f64 i8 i16 i32 i64 u8 u16 u32 u64 usize bool void`, plus the immutable
  byte-slice `str` (`LANGUAGE.md:57-58`). No wider integer than 64 bits.
- Arrays `base[d0][d1]...`; every dimension is a compile-time constant expression
  over `const` declarations. Row-major and flat in C; indexing is lowered to
  `base[i*128 + j]` with no bounds check in the hot loop (`LANGUAGE.md:60-61`,
  `DESIGN.md:8-10`).
- Structs: named fixed-size records, nested records and array fields allowed, declared
  before use. No struct literals, methods, generic structs, unions or inheritance
  (`LANGUAGE.md:83-115`).
- Shape generics on functions only: `fn sum<S: usize>(x: f32[S])`, `usize` is the only
  bound; calls are monomorphized and a generic is only checked/emitted where called
  (`LANGUAGE.md:141-179`).

**Statements/expressions** (`LANGUAGE.md` §3-4): `let`, assignment and compound
assignment, `for i in a..b` (usize, ascending, end evaluated once, loop var read-only),
`while`, `if/else`, `return`, `break`, `continue` (`LANGUAGE.md:223-232`); full
arithmetic/comparison/logic/bitwise/ternary expressions, calls, indexing with prefix
sub-array pointers, field access with auto-deref through `&T`, `&lvalue`, numeric casts
and hex/float literals (`LANGUAGE.md:234-247`).

**Builtins** (`LANGUAGE.md:249-273`): libm math (`f32` maps to `*f`), `fma`, `clamp`,
`min`/`max` (arguments evaluated twice), `select`, `bits_f32`/`from_bits_f32`, `lcg_next`,
`popcount`, SuperSpear-derived primitives (`mish`, `swiglu`, `normcdf`, `huber`, ... with
exact `f64` forms), `print`, `alloc`/`free`, `str_*`.

**Memory model**: no GC, lifetimes or borrow checker; `alloc(n)` is a byte buffer
(`&u8`) and ownership is manual. The checker rejects double free and use-after-free inside
one block, but does not track aliases (`LANGUAGE.md:198-221`).

**Modules**: `import name` merges every file into one flat namespace (no qualified names,
no private declarations), imports are transitive, cycles are rejected, and the whole graph
is one C translation unit (`LANGUAGE.md:35-53`).

**Numeric contract**: default flags `-O3 -mavx2 -mfma -ffast-math -fopenmp-simd`; integer
arithmetic wraps like C; float reductions may be reordered (`LANGUAGE.md:281-288`).

## 3. Compiler and codegen (`xlc.py`)

- Pipeline: lexer -> recursive-descent parser -> shape checker (constant folding, array
  dims, call-shape unification) -> C99 codegen -> `module.c` + `manifest.json`
  (`DESIGN.md:20-29`).
- CLI: `python xlc.py module.xl -o module.c --manifest module.json`
  (`xlc.py:2689-2718`, `LANGUAGE.md` §7).
- `@export` emits `xl_<name>` with external linkage and a manifest entry
  (`LANGUAGE.md:29-30`). Manifest entries carry `name`, `ret`, `ret_base`, and per
  argument `name/type/base/dims/len/array`, plus `module` (`xlc.py:2578-2593`); the
  benchmark driver is generated from it so XL and C cannot drift (`DESIGN.md:31-34`).
- Shape generics are emitted as `xl_<fn>__gen_S4`-style C functions, one per shape
  (`LANGUAGE.md:164-167`, `xlc.py:1795-1796`).
- SIMD pattern recognition: a `for` loop is vectorized only when its whole body is one
  recognized pattern - reduction (`acc += f(i)`), running max, store/accumulate
  (`out[...+i] = f(i)`) - with loads at `... + i` and elementwise ops
  (`xlc.py:2007-2013`, `LANGUAGE.md:384-415`). Map loops are unrolled 4x
  (`xlc.py:2318-2325`, `docs/goal/M11-simd.md:50`).
- Emitted C is guarded `#if defined(__AVX2__)` / `#elif defined(__ARM_NEON)` / `#else`
  scalar, and the original scalar loop stays as the vector tail
  (`LANGUAGE.md:390-404`, `xlc.py:2308-2405`).
- `@align(n)` on a struct puts `__attribute__((aligned(n)))` on every field, giving SoA
  cache-line-aligned planes with no heap allocation (`LANGUAGE.md:116-122`).
- `@stream` uses `_mm256_stream_ps` non-temporal stores for full-array writes and an
  `_mm_sfence()` at exit; the caller must pass 32-byte-aligned, write-only buffers
  (`LANGUAGE.md:31-33`, `xlc.py:2050-2062`). No shipped `bench/kernels.xl` kernel uses
  `@stream` or `@align`; both are exercised in `tests/test_gpu_and_simd.py` and
  `tests/test_simd_codegen.py`.

## 4. Runtime and libraries

- `runtime/xl_runtime.h` is header-only C99 (`LANGUAGE.md:358-360`,
  `RELEASE_v0.1.md:23-25`): bit reinterpretation, deterministic IEEE-754 phi32/phi16
  bijections, LCG, popcount, clamp, heap strings, activations, SuperSpear primitives in
  f32 and f64, fast `exp/tanh/sigmoid/silu/gelu`, compensated summation
  (Neumaier/Kahan plus a fast-math-safe double accumulator), an exact bucket-factored
  bf16 dot, and flat tensor data movement (fill/copy/move/transpose/gather/scatter,
  strided copy/dot, pad, concat, ND gather/scatter) (`runtime/xl_runtime.h:30-508`).
- The exact bf16 dot is a 640-bit fixed-point accumulator (20 x u32 buckets, one per
  sign); integer addition makes it order-independent and mergeable, then a single
  round-to-nearest-even to f32 (`runtime/xl_runtime.h:279-419`).
- `libxl`: `lib/xl.h` is the public header with version macros; `libxl.a` carries the
  non-inline entry points and is built by `lib/build_libxl.py` with only `gcc` and `ar`
  (`LANGUAGE.md:356-370`).
- `lib/tensor.xl`: two layers - shape-generic kernels (`tadd<S>`, `tmatmul<M,K,N>`, ...)
  and a `Tensor` record with fixed capacity `TCAP = 256` for runtime shapes; f32 sums and
  matmuls accumulate in f64 so the f32 result is correctly rounded even under
  `-ffast-math` (`lib/tensor.xl:1-26`, `83-90`, `207-216`).
- `lib/autodiff.xl`: reverse-mode AD over the tensor stdlib, with the tape as a
  fixed-capacity array of records (`ADCAP = 64`) because there is no heap array of
  records; ops are add, mul, matmul, sum, relu, softmax, and failures return `ADNONE`
  rather than corrupting the tape (`lib/autodiff.xl:1-25`, `157-240`).
- `lib/xpv4.xl`: exact top-k retrieval with branch-and-bound page pruning. `page_ub`
  computes the AABB corner bound in f64 and adds a *proven* bound on the f32 dot
  rounding error (`gamma_n` with `u = 2^-24`, Higham Thm 3.1, plus the f64 term at
  `2^-53`) (`lib/xpv4.xl:114-144`). It also has a Hamming sign-bit sketch and M61
  (2^61-1) hashing with a shift-and-add multiply, since XL has no 128-bit type
  (`lib/xpv4.xl:21-78`), and IVF reorder/mapped-top-k helpers (`lib/xpv4.xl:203-224`).
- `lib/spear.xl`: stable softmax, log-sum-exp and the Pareto exp surrogate, shape-generic
  over the row (`lib/spear.xl:1-31`). `lib/xeno.xl`: bf16 pack/unpack plus a 9-bit
  block codec with a shared exponent (`lib/xeno.xl:1-9`).

## 5. Benchmark methodology

- 73 exported kernels in `bench/kernels.xl` (`README.md:27-28`, `docs/RESULTS_50.md:104`),
  each `@export` so the manifest drives the driver (`bench/kernels.xl:2`), with C
  references in `bench/cref.c`.
- The driver is generated from the manifest (`bench/run_bench.py:4-6`, `373`,
  `622-634`); inputs are deterministic `splitmix64` streams (`run_bench.py:217-224`).
- Parity is checked *before* timing, in a separate `VERIFY` binary that links the XL code
  built at the timed flags against the C reference at `-O2` (`run_bench.py:643-651`,
  `RESULTS_50.md:119`). Per-element rule: `abs <= 1e-5` or `rel <= tol`
  (`run_bench.py:457`, `RESULTS_50.md:119`); `DEFAULT_TOL = 1e-5` with per-kernel
  overrides up to `1e-3` (`run_bench.py:41-56`); integer kernels must match exactly
  (`DESIGN.md:42`). A special-value pass (0, -0, inf, -inf, nan, denormals) runs per
  kernel where defined (`RESULTS_50.md:106`, `121`).
- Timing: batched repetitions sized to ~200 us per call, median of 15 trials after 5
  warmups, min across 3 process rounds (`run_bench.py:510-543`, `607-608`, `688-706`;
  `RESULTS_50.md:14`). All rounds are kept to report run-to-run spread
  (`run_bench.py:688-702`, `736`).
- Geomean is `exp(mean(log(speedup)))` over the kernels that have a baseline
  (`run_bench.py:756-757`).
- From the XL docs (`RESULTS_50.md:107-112`): geomean **5.75x** vs C `-O2`, **2.48x**
  vs C at equal flags, **2.05x** vs C++, **1.02x** vs hand-written AVX2 asm (3 kernels),
  **5.36x** vs the native control; parity failures **0**, special-value failures **0**.
- Machine-noise caveats: median run-to-run spread is **57%** on the 2-core laptop
  (`RESULTS_50.md:10`, `112`); near-ties below 1.05x are treated as noise, the native
  control has autovectorization disabled on purpose, and several kernels with non-zero
  relative error use fast-math approximations instead of libm (`RESULTS_50.md:114-122`).

## 6. Five things most relevant to omega-inference

1. **Order-independent exact accumulation** (`bench/kernels.xl:1241`, the 352-bit
   Kulisch accumulator; `runtime/xl_runtime.h:279-419`, the 640-bit bf16 bucket dot) -
   it shows a fixed-width integer accumulator that makes a float sum exact and
   mergeable across chunks, the same shape of argument an exact-integer envelope
   sampler needs for reproducibility.
2. **A proven AABB upper bound that includes rounding error** (`lib/xpv4.xl:114-144`) -
   the bound is `f64` max-corner plus `gamma_n * sum|q_d| max|x_d|`, which is an affine
   certificate template directly comparable to omega's affine argmax certificates.
3. **Branch-and-bound with prepared bounds and IVF layout** (`lib/xpv4.xl:148-201`;
   `docs/XPv4_CONTEXT.md:60-87`) - exactness is preserved while visited pages drop by
   65% after clustering (from the XL docs), and the doc is blunt that tight pages, not a
   tighter bound, are what makes pruning pay - the same lesson for adaptive acquisition.
4. **Manifest-driven ABI plus parity-before-timing harness** (`xlc.py:2578-2593`,
   `bench/run_bench.py:41-56`, `643-651`) - kernel declaration, generated driver,
   per-kernel tolerance and special-value pass are a transferable certification
   methodology for exact kernels.
5. **Exact modular arithmetic without a 128-bit type** (`lib/xpv4.xl:21-53`) - M61
   reduction and a shift-and-add multiply built only from u64 ops, with the invariant
   "every intermediate stays below 2^62" - useful precedent for exact-integer sampling
   in a language (or Python port) without wide integers.

## 7. Hard limits today

- **No arbitrary-precision integers.** Widest scalar is `u64/i64` (`LANGUAGE.md:57`);
  M61 multiplication needs a manual shift-and-add loop because there is no 128-bit type
  (`lib/xpv4.xl:36-37`); Kulisch accumulation is hand-built from `u32[11]` arrays
  (`bench/kernels.xl:1248-1251`).
- **No dynamic shapes / dynamic rank.** Dimensions are compile-time constants
  (`LANGUAGE.md:60-61`); tensors with runtime shapes are faked with a fixed-capacity
  record (`lib/tensor.xl:11-26`); dynamic shapes are a "later" roadmap item
  (`DESIGN.md:79`).
- **No first-class views, slices or reshape.** A "view" is a `(pointer, stride)` pair
  passed to helper functions; no pointer arithmetic and no address-of a sub-array
  (`LANGUAGE.md:343-354`).
- **No closures, exceptions, unions or GC** (`LANGUAGE.md:5-6`, `RELEASE_v0.1.md:47-52`);
  no array return and no global mutable state (`LANGUAGE.md:79-81`).
- **No generic structs, methods or struct literals** (`LANGUAGE.md:110-113`).
- **No `const` in the type system**, which is why runtime helpers declare non-const
  pointers (`LANGUAGE.md:302-304`).
- **Flat module namespace**: no qualified names or private declarations
  (`LANGUAGE.md:43-47`).
- **No heap array of records / pointer casts**, hence the fixed-capacity AD tape
  (`lib/autodiff.xl:3-5`).
- **Recursion only at the same shape** (a different shape would monomorphize forever)
  (`LANGUAGE.md:174-175`).
- **Use-after-free is tracked only linearly inside a block** (`RELEASE_v0.1.md:51-52`).
- Codegen limits: `max`/`min` calls are not vectorized, and the NEON path assumes
  AArch64 (`LANGUAGE.md:406-410`).
