// Benchmark driver for the XL float kernels (benchmarks/xl/float_kernel.xl).
//
// Times each XL kernel and a plain scalar C reference of the same formula,
// checks the two agree before timing, dumps the f32 inputs once (so the Python
// side can run numpy / pure Python on the exact same data), and prints one
// JSON line per measurement.
//
// The XL side is linked in from float_kernel.c, built twice: with -mavx2 (the
// XL-emitted AVX2 body) and without (the XL scalar fallback). This driver is
// always compiled with -O2 -fno-tree-vectorize, *without* -mavx2, so the C
// reference stays a truly scalar loop in both builds and the only thing that
// changes between the two runs is the XL kernel object.
//
// Build (runner: benchmarks/xl/run_float_bench.py):
//   gcc -O2 -fno-tree-vectorize -c float_driver.c -o float_driver.o
//   gcc -O3 -ffast-math -mavx2 -mfma -I <xeno-lang>/runtime -c float_kernel.c -o k_avx2.o
//   gcc -O3 -ffast-math              -I <xeno-lang>/runtime -c float_kernel.c -o k_scalar.o
//   gcc float_driver.o k_avx2.o -lm -o bench_avx2
//   gcc float_driver.o k_scalar.o -lm -o bench_scalar

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define N 1048576 /* 2^20, must match the const in float_kernel.xl */

// XL exports (xl_<name>, array args become float *restrict).
extern float xl_vmax(float *x);
extern float xl_vsum(float *x);
extern float xl_vdot(float *w, float *x);
extern void xl_vscale(float *out, float *x, float s);
extern void xl_vaxpy(float *out, float *w, float *x);
extern float xl_vexp(float *x, float m);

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
      for (int r = 0; r < reps; r++) { CALL; }                                \
      t1 = now_ms();                                                         \
    }                                                                        \
    double samples[5];                                                       \
    for (int s = 0; s < 5; s++) {                                             \
      double s0 = now_ms();                                                  \
      for (int r = 0; r < reps; r++) { CALL; }                                \
      samples[s] = (now_ms() - s0) / reps;                                    \
    }                                                                        \
    qsort(samples, 5, sizeof(double), cmp_double);                            \
    time_median_ms = samples[2];                                              \
  } while (0)

// keeps a timed call whose result is otherwise unused from being eliminated
static volatile float sink;

static uint64_t rng_state = 0x243F6A8885A308D3ull;
static uint64_t rnd_u64(void) {
  uint64_t x = rng_state;
  x ^= x << 13;
  x ^= x >> 7;
  x ^= x << 17;
  return rng_state = x;
}
// uniform in [-1, 1)
static float rnd_f32(void) { return (float)(int32_t)(rnd_u64() & 0xFFFF) / 32768.0f - 1.0f; }

// ---- scalar C references, same formulas, no intrinsics ----
static float ref_max(const float *x) {
  float m = -3.402823466e38f;
  for (int i = 0; i < N; i++)
    if (x[i] > m) m = x[i];
  return m;
}
static float ref_sum(const float *x) {
  float a = 0.0f;
  for (int i = 0; i < N; i++) a += x[i];
  return a;
}
static float ref_dot(const float *w, const float *x) {
  float a = 0.0f;
  for (int i = 0; i < N; i++) a += w[i] * x[i];
  return a;
}
static void ref_scale(float *out, const float *x, float s) {
  for (int i = 0; i < N; i++) out[i] = x[i] * s;
}
static void ref_axpy(float *out, const float *w, const float *x) {
  for (int i = 0; i < N; i++) out[i] += w[i] * x[i];
}
static float ref_exp(const float *x, float m) {
  float a = 0.0f;
  for (int i = 0; i < N; i++) a += expf(x[i] - m);
  return a;
}

static int close_rel(float got, float want) {
  float d = fabsf(got - want), s = fabsf(want) > 1e-30f ? fabsf(want) : 1e-30f;
  return d / s <= 1e-4f || d <= 1e-6f;
}
static int close_arr(const float *a, const float *b) {
  for (int i = 0; i < N; i++)
    if (!close_rel(a[i], b[i])) return 0;
  return 1;
}

#define REPORT(KIND, NAME, MS, BAD)                                          \
  printf("{\"kind\": \"%s\", \"name\": \"%s\", \"median_ms\": %.6f, "       \
         "\"mismatch\": %d}\n",                                              \
         (KIND), (NAME), (MS), (BAD))

int main(void) {
  float *w = (float *)malloc(N * sizeof(float));
  float *x = (float *)malloc(N * sizeof(float));
  float *out = (float *)malloc(N * sizeof(float));
  float *out2 = (float *)malloc(N * sizeof(float));
  float *ref = (float *)malloc(N * sizeof(float));
  if (!w || !x || !out || !out2 || !ref) return 1;

  for (int i = 0; i < N; i++) {
    w[i] = rnd_f32();
    x[i] = rnd_f32();
  }
  for (int i = 0; i < N; i++) out[i] = rnd_f32();

  // dump the inputs once: the Python side reads the exact same arrays
  FILE *f = fopen("xl_float_inputs.bin", "wb");
  if (!f) return 1;
  fwrite(w, sizeof(float), N, f);
  fwrite(x, sizeof(float), N, f);
  fclose(f);

  float s = 0.5f;
  float m = ref_max(x);

  // ---- parity before timing ----
  float xl_max = xl_vmax(x);
  int bad_max = !(xl_max == m);
  float xl_sum = xl_vsum(x);
  int bad_sum = !close_rel(xl_sum, ref_sum(x));
  float xl_dot = xl_vdot(w, x);
  int bad_dot = !close_rel(xl_dot, ref_dot(w, x));
  xl_vscale(out, x, s);
  ref_scale(ref, x, s);
  int bad_scale = !close_arr(out, ref);
  // both sides start from the same base, then each adds w[i]*x[i] once
  memcpy(out2, out, N * sizeof(float));
  memcpy(ref, out, N * sizeof(float));
  ref_axpy(ref, w, x);
  xl_vaxpy(out2, w, x);
  int bad_axpy = !close_arr(out2, ref);
  float xl_exp = xl_vexp(x, m);
  int bad_exp = !close_rel(xl_exp, ref_exp(x, m));

  TIME(100.0, (sink = xl_vmax(x)));
  REPORT("xl", "vmax", time_median_ms, bad_max);
  TIME(100.0, (sink = xl_vsum(x)));
  REPORT("xl", "vsum", time_median_ms, bad_sum);
  TIME(100.0, (sink = xl_vdot(w, x)));
  REPORT("xl", "vdot", time_median_ms, bad_dot);
  TIME(100.0, xl_vscale(out, x, s));
  REPORT("xl", "vscale", time_median_ms, bad_scale);
  TIME(100.0, xl_vaxpy(out2, w, x));
  REPORT("xl", "vaxpy", time_median_ms, bad_axpy);
  TIME(100.0, (sink = xl_vexp(x, m)));
  REPORT("xl", "vexp", time_median_ms, bad_exp);

  // ---- the scalar C reference, same TU, always without AVX2 ----
  TIME(100.0, (sink = ref_max(x)));
  REPORT("ref", "max", time_median_ms, 0);
  TIME(100.0, (sink = ref_sum(x)));
  REPORT("ref", "sum", time_median_ms, 0);
  TIME(100.0, (sink = ref_dot(w, x)));
  REPORT("ref", "dot", time_median_ms, 0);
  TIME(100.0, ref_scale(ref, x, s));
  REPORT("ref", "scale", time_median_ms, 0);
  TIME(100.0, ref_axpy(out, w, x));
  REPORT("ref", "axpy", time_median_ms, 0);
  TIME(100.0, (sink = ref_exp(x, m)));
  REPORT("ref", "exp", time_median_ms, 0);

  // values for the doc / cross-check
  fprintf(stderr, "values max=%.9g sum=%.9g dot=%.9g exp=%.9g\n", xl_max, xl_sum, xl_dot, xl_exp);
  free(w); free(x); free(out); free(ref); free(out2);
  return 0;
}
