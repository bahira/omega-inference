// Benchmark driver for the XL i64 kernels (benchmarks/xl/int64_kernel.xl).
//
// Times each XL kernel and a plain scalar C reference of the same formula,
// checks exact integer parity before timing, dumps the i64 inputs once (so the
// Python side can run numpy / pure Python on the exact same data), and prints
// one JSON line per measurement.
//
// The XL side is linked in from int64_kernel.c, built three ways: with -mavx2,
// plain (-O3, gcc may auto-vectorize), and -fno-tree-vectorize. This driver is
// always compiled with -O2 -fno-tree-vectorize and *without* -mavx2, so its C
// reference stays a truly scalar loop in every build and the only thing that
// changes between builds is the XL kernel object.
//
// Build (runner: benchmarks/xl/run_int64_bench.py):
//   gcc -O2 -fno-tree-vectorize -c int64_driver.c -o int64_driver.o
//   gcc -O3 -mavx2 -mfma -I <xeno-lang>/runtime -c int64_kernel.c -o k_avx2.o
//   gcc -O3              -I <xeno-lang>/runtime -c int64_kernel.c -o k_scalar.o
//   gcc -O3 -fno-tree-vectorize -I <xeno-lang>/runtime -c int64_kernel.c -o k_novec.o
//   gcc int64_driver.o k_avx2.o -o bench_avx2
//   ...

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N 262144 /* 2^18, must match the const in int64_kernel.xl */
#define C 128    /* rows/cols of the Freivalds projection matrix */

// XL exports (xl_<name>, array args become int64_t *restrict).
extern int64_t xl_i64_dot(int64_t *w, int64_t *x);
extern int64_t xl_i64_max(int64_t *x);
extern void xl_i64_proj(int64_t *out, int64_t *T, int64_t *r);

static double now_ms(void) {
  struct timespec ts;
  timespec_get(&ts, TIME_UTC);
  return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static int cmp_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

// median of 5 batches, repetitions sized so one batch takes >= MINMS
static double time_median_ms;
#define TIME(MINMS, CALL)                                                    \
  do {                                                                       \
    int reps = 1;                                                            \
    double t0 = now_ms();                                                    \
    CALL;                                                                    \
    double t1 = now_ms();                                                    \
    while (t1 - t0 < (MINMS) && reps < 100000) {                              \
      reps *= 2;                                                             \
      t0 = now_ms();                                                         \
      for (int _r = 0; _r < reps; _r++) { CALL; }                                \
      t1 = now_ms();                                                         \
    }                                                                        \
    double samples[5];                                                       \
    for (int s = 0; s < 5; s++) {                                             \
      double s0 = now_ms();                                                  \
      for (int _r = 0; _r < reps; _r++) { CALL; }                                \
      samples[s] = (now_ms() - s0) / reps;                                    \
    }                                                                        \
    qsort(samples, 5, sizeof(double), cmp_double);                            \
    time_median_ms = samples[2];                                              \
  } while (0)

// keeps a timed call whose result is otherwise unused from being eliminated
static volatile int64_t sink;

static uint64_t rng_state = 0x243F6A8885A308D3ull;
static uint64_t rnd_u64(void) {
  uint64_t x = rng_state;
  x ^= x << 13;
  x ^= x >> 7;
  x ^= x << 17;
  return rng_state = x;
}
// uniform in [-2^20, 2^20): products stay below 2^41, so a 2^18-term dot or a
// 128-term projection cannot overflow i64
static int64_t rnd_i64(void) { return (int64_t)(rnd_u64() & 0x1FFFFF) - 0x100000; }

// ---- scalar C references, same formulas, no intrinsics ----
static int64_t ref_dot(const int64_t *w, const int64_t *x) {
  int64_t a = 0;
  for (int i = 0; i < N; i++) a += w[i] * x[i];
  return a;
}
static int64_t ref_max(const int64_t *x) {
  int64_t m = x[0];
  for (int i = 0; i < N; i++)
    if (x[i] > m) m = x[i];
  return m;
}
static void ref_proj(int64_t *out, const int64_t *T, const int64_t *r) {
  for (int a = 0; a < C; a++) {
    int64_t acc = 0;
    for (int j = 0; j < C; j++) acc += T[a * C + j] * r[j];
    out[a] = acc;
  }
}

static int eq_arr(const int64_t *a, const int64_t *b) {
  for (int i = 0; i < C; i++)
    if (a[i] != b[i]) return 0;
  return 1;
}

#define REPORT(KIND, NAME, MS, BAD)                                          \
  printf("{\"kind\": \"%s\", \"name\": \"%s\", \"median_ms\": %.6f, "       \
         "\"mismatch\": %d}\n",                                              \
         (KIND), (NAME), (MS), (BAD))

int main(void) {
  int64_t *w = (int64_t *)malloc(N * sizeof(int64_t));
  int64_t *x = (int64_t *)malloc(N * sizeof(int64_t));
  int64_t *T = (int64_t *)malloc(C * C * sizeof(int64_t));
  int64_t *r = (int64_t *)malloc(C * sizeof(int64_t));
  int64_t *out = (int64_t *)malloc(C * sizeof(int64_t));
  int64_t *ref = (int64_t *)malloc(C * sizeof(int64_t));
  if (!w || !x || !T || !r || !out || !ref) return 1;

  for (int i = 0; i < N; i++) {
    w[i] = rnd_i64();
    x[i] = rnd_i64();
  }
  for (int i = 0; i < C * C; i++) T[i] = rnd_i64();
  for (int i = 0; i < C; i++) r[i] = rnd_i64();

  // dump the inputs once: the Python side reads the exact same arrays
  FILE *f = fopen("xl_int64_inputs.bin", "wb");
  if (!f) return 1;
  fwrite(w, sizeof(int64_t), N, f);
  fwrite(x, sizeof(int64_t), N, f);
  fwrite(T, sizeof(int64_t), C * C, f);
  fwrite(r, sizeof(int64_t), C, f);
  fclose(f);

  // ---- parity before timing (exact: integer arithmetic) ----
  int64_t xl_dot = xl_i64_dot(w, x);
  int bad_dot = xl_dot != ref_dot(w, x);
  int64_t xl_max = xl_i64_max(x);
  int bad_max = xl_max != ref_max(x);
  xl_i64_proj(out, T, r);
  ref_proj(ref, T, r);
  int bad_proj = !eq_arr(out, ref);

  TIME(100.0, (sink = xl_i64_dot(w, x)));
  REPORT("xl", "dot", time_median_ms, bad_dot);
  TIME(100.0, (sink = xl_i64_max(x)));
  REPORT("xl", "max", time_median_ms, bad_max);
  TIME(100.0, xl_i64_proj(out, T, r));
  REPORT("xl", "proj", time_median_ms, bad_proj);

  // ---- the scalar C reference, same TU, always without AVX2 ----
  TIME(100.0, (sink = ref_dot(w, x)));
  REPORT("ref", "dot", time_median_ms, 0);
  TIME(100.0, (sink = ref_max(x)));
  REPORT("ref", "max", time_median_ms, 0);
  TIME(100.0, ref_proj(ref, T, r));
  REPORT("ref", "proj", time_median_ms, 0);

  // values for the doc / cross-check
  fprintf(stderr, "values dot=%lld max=%lld proj0=%lld\n",
          (long long)xl_dot, (long long)xl_max, (long long)out[0]);
  free(w); free(x); free(T); free(r); free(out); free(ref);
  return 0;
}
