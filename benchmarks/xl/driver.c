// Benchmark driver for the XL margin-table kernel.
//
// For each shape: fill a random model, run the XL kernel and a plain C reference
// of the same formula, require the two tables (and winners) to be bit-identical,
// then time the kernel (median of 5 batches). The d=64 case is also dumped to a
// text file so check_against_python.py can compare it with omega-inference.
//
// Build (from the repo root, with a xeno-lang checkout):
//   python <xeno-lang>/xlc.py benchmarks/xl/margin_table.xl -o <tmp>/margin_table.c
//   gcc -std=c11 -O3 -mavx2 -mfma -ffast-math -fopenmp-simd \
//       -I <xeno-lang>/runtime <tmp>/margin_table.c benchmarks/xl/driver.c -lm -o <tmp>/xl_bench

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
  struct timespec ts;
  timespec_get(&ts, TIME_UTC);
  return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static uint64_t rng_state = 0x243F6A8885A308D3ull;

static uint64_t rnd_u64(void) {
  uint64_t x = rng_state;
  x ^= x << 13;
  x ^= x >> 7;
  x ^= x << 17;
  return rng_state = x;
}

static int64_t rnd_range(int64_t lo, int64_t hi) {
  return lo + (int64_t)(rnd_u64() % (uint64_t)(hi - lo + 1));
}

typedef int32_t (*kernel_fn)(int64_t *, int64_t *, int64_t *, int64_t *,
                             int64_t *, int64_t *, uint8_t *);

extern int32_t xl_certify_64_32(int64_t *, int64_t *, int64_t *, int64_t *,
                               int64_t *, int64_t *, uint8_t *);
extern int32_t xl_certify_128_64(int64_t *, int64_t *, int64_t *, int64_t *,
                                int64_t *, int64_t *, uint8_t *);
extern int32_t xl_certify_256_128(int64_t *, int64_t *, int64_t *, int64_t *,
                                 int64_t *, int64_t *, uint8_t *);

// Same formula as core.py's AffineModel._table + _winner, in plain C.
static int32_t ref_certify(int d, int C, const int64_t *WT, const int64_t *b,
                          const int64_t *lo, const int64_t *hi,
                          const int64_t *obs, const uint8_t *known,
                          int64_t *T) {
  for (int a = 0; a < C; a++)
    for (int j = 0; j < C; j++) T[a * C + j] = b[a] - b[j];
  for (int i = 0; i < d; i++) {
    int64_t xlo = known[i] ? obs[i] : lo[i];
    int64_t xhi = known[i] ? obs[i] : hi[i];
    for (int a = 0; a < C; a++) {
      int64_t wa = WT[i * C + a];
      for (int j = 0; j < C; j++) {
        int64_t dd = wa - WT[i * C + j];
        T[a * C + j] += dd >= 0 ? dd * xlo : dd * xhi;
      }
    }
  }
  for (int a = 0; a < C; a++) {
    int ok = 1;
    for (int j = 0; j < C; j++)
      if (T[a * C + j] < (int64_t)(j < a)) { ok = 0; break; }
    if (ok) return a;
  }
  return -1;
}

static int cmp_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

static void dump_case(int d, int C, const int64_t *WT, const int64_t *b,
                      const int64_t *lo, const int64_t *hi, const int64_t *obs,
                      const uint8_t *known, int32_t winner, const int64_t *T,
                      const char *path) {
  FILE *f = fopen(path, "w");
  if (!f) { perror("fopen"); exit(1); }
  fprintf(f, "d %d\nC %d\nW\n", d, C);
  for (int a = 0; a < C; a++) {
    for (int i = 0; i < d; i++) fprintf(f, "%lld ", (long long)WT[i * C + a]);
    fputc('\n', f);
  }
  fprintf(f, "b\n");
  for (int a = 0; a < C; a++) fprintf(f, "%lld ", (long long)b[a]);
  fprintf(f, "\nlo\n");
  for (int i = 0; i < d; i++) fprintf(f, "%lld ", (long long)lo[i]);
  fprintf(f, "\nhi\n");
  for (int i = 0; i < d; i++) fprintf(f, "%lld ", (long long)hi[i]);
  fprintf(f, "\nobs\n");
  for (int i = 0; i < d; i++) fprintf(f, "%lld ", (long long)obs[i]);
  fprintf(f, "\nknown\n");
  for (int i = 0; i < d; i++) fprintf(f, "%d ", (int)known[i]);
  fprintf(f, "\nwinner %d\nT\n", (int)winner);
  for (int a = 0; a < C; a++) {
    for (int j = 0; j < C; j++) fprintf(f, "%lld ", (long long)T[a * C + j]);
    fputc('\n', f);
  }
  fclose(f);
}

#define BENCH(D, C, FN, DOM)                                                  \
  do {                                                                       \
    int64_t WT[D][C], b[C], lo[D], hi[D], obs[D];                             \
    uint8_t known[D];                                                        \
    int64_t Tk[C][C], Tr[C][C];                                               \
    for (int i = 0; i < (D); i++) {                                           \
      lo[i] = 0;                                                             \
      hi[i] = 2;                                                             \
      obs[i] = rnd_range(0, 2);                                               \
      known[i] = (uint8_t)(rnd_u64() & 1);                                    \
      for (int a = 0; a < (C); a++) WT[i][a] = rnd_range(-5, 5);              \
    }                                                                        \
    for (int a = 0; a < (C); a++) b[a] = rnd_range(-3, 3);                    \
    if (DOM) b[0] += 1000000;  /* force a certified winner: expert 0 */       \
    kernel_fn fn = (kernel_fn)FN;                                             \
    int32_t wk = fn(&Tk[0][0], &WT[0][0], b, lo, hi, obs, known);             \
    int32_t wr = ref_certify((D), (C), &WT[0][0], b, lo, hi, obs, known,      \
                            &Tr[0][0]);                                      \
    int mismatch = (wk != wr) || memcmp(Tk, Tr, sizeof(Tk)) != 0;             \
    int reps = 1;                                                            \
    double t0 = now_ms();                                                    \
    fn(&Tk[0][0], &WT[0][0], b, lo, hi, obs, known);                          \
    double t1 = now_ms();                                                    \
    while (t1 - t0 < 50.0 && reps < 100000) {                                 \
      reps *= 2;                                                             \
      t0 = now_ms();                                                         \
      for (int r = 0; r < reps; r++)                                          \
        fn(&Tk[0][0], &WT[0][0], b, lo, hi, obs, known);                      \
      t1 = now_ms();                                                         \
    }                                                                        \
    double samples[5];                                                       \
    for (int s = 0; s < 5; s++) {                                             \
      double s0 = now_ms();                                                  \
      for (int r = 0; r < reps; r++)                                          \
        fn(&Tk[0][0], &WT[0][0], b, lo, hi, obs, known);                      \
      samples[s] = (now_ms() - s0) / reps;                                    \
    }                                                                        \
    qsort(samples, 5, sizeof(double), cmp_double);                            \
    printf("{\"d\": %d, \"C\": %d, \"median_ms\": %.4f, \"reps\": %d, "       \
           "\"mismatch\": %d, \"winner\": %d, \"dominant\": %d}\n",           \
           (D), (C), samples[2], reps, mismatch, (int)wk, (DOM));             \
    if ((D) == 64 && (DOM))                                                   \
      dump_case((D), (C), &WT[0][0], b, lo, hi, obs, known, wk, &Tk[0][0],   \
                "xl_case_d64.txt");                                          \
  } while (0)

int main(void) {
  BENCH(64, 32, xl_certify_64_32, 0);
  BENCH(128, 64, xl_certify_128_64, 0);
  BENCH(256, 128, xl_certify_256_128, 0);
  BENCH(64, 32, xl_certify_64_32, 1);
  return 0;
}
