// Benchmark driver for the XL kernels.
//
// certify: fill a random model, run the XL kernel and a plain C reference of the
// same formula, require the two tables (and winners) to be bit-identical, then
// time the kernel (median of 5 batches).
// acquire: time the XL kernel for each strategy (fixed / impact / greedy) and
// dump the inputs and the kernel's (reads, winner) so check_against_python.py can
// compare them with omega-inference's acquire.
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

// Deterministic workload shared by every kernel group (same distributions as
// benchmarks/core_microbench.py: W in [-5, 5], b in [-3, 3], x in [0, 2]).
// b is centred near 0 so most instances need many reads before a winner exists.
#define FILL(D, C)                                                           \
  int64_t WT[D][C], b[C], lo[D], hi[D], obs[D];                               \
  uint8_t known[D];                                                          \
  for (int i = 0; i < (D); i++) {                                             \
    lo[i] = 0;                                                               \
    hi[i] = 2;                                                               \
    obs[i] = rnd_range(0, 2);                                                 \
    known[i] = 0;                                                            \
    for (int a = 0; a < (C); a++) WT[i][a] = rnd_range(-5, 5);                \
  }                                                                          \
  for (int a = 0; a < (C); a++) b[a] = rnd_range(-3, 3)

static int cmp_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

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

static double time_median_ms;  // set by TIME()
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

typedef int32_t (*certify_fn)(int64_t *, int64_t *, int64_t *, int64_t *,
                              int64_t *, int64_t *, uint8_t *);
typedef void (*acquire_fn)(int64_t *, int64_t *, int64_t *, int64_t *,
                           int64_t *, uint8_t *, int32_t, int32_t *);

extern void xl_envelope_sample_64(int64_t *, int64_t *, int64_t *, size_t,
                                  uint64_t, size_t, int64_t *);
extern int32_t xl_table_i128_64_32(int64_t *, uint64_t *, int64_t *, int64_t *,
                                  int64_t *, int64_t *, int64_t *, uint8_t *);

extern int32_t xl_certify_64_32(int64_t *, int64_t *, int64_t *, int64_t *,
                               int64_t *, int64_t *, uint8_t *);
extern int32_t xl_certify_128_64(int64_t *, int64_t *, int64_t *, int64_t *,
                                int64_t *, int64_t *, uint8_t *);
extern int32_t xl_certify_256_128(int64_t *, int64_t *, int64_t *, int64_t *,
                                 int64_t *, int64_t *, uint8_t *);
extern void xl_acquire_64_32(int64_t *, int64_t *, int64_t *, int64_t *,
                            int64_t *, uint8_t *, int32_t, int32_t *);
extern void xl_acquire_128_64(int64_t *, int64_t *, int64_t *, int64_t *,
                             int64_t *, uint8_t *, int32_t, int32_t *);

static void dump_header(FILE *f, int d, int C, const int64_t *WT,
                        const int64_t *b, const int64_t *lo, const int64_t *hi,
                        const int64_t *obs, const uint8_t *known) {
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
  fputc('\n', f);
}

#define BENCH(D, C, FN)                                                     \
  do {                                                                       \
    FILL(D, C);                                                              \
    int64_t Tk[C][C], Tr[C][C];                                               \
    certify_fn fn = (certify_fn)FN;                                           \
    int32_t wk = fn(&Tk[0][0], &WT[0][0], b, lo, hi, obs, known);             \
    int32_t wr = ref_certify((D), (C), &WT[0][0], b, lo, hi, obs, known,      \
                            &Tr[0][0]);                                      \
    int mismatch = (wk != wr) || memcmp(Tk, Tr, sizeof(Tk)) != 0;             \
    TIME(50.0, fn(&Tk[0][0], &WT[0][0], b, lo, hi, obs, known));              \
    printf("{\"kind\": \"certify\", \"d\": %d, \"C\": %d, \"median_ms\": %.4f, " \
           "\"mismatch\": %d, \"winner\": %d}\n",                             \
           (D), (C), time_median_ms, mismatch, (int)wk);                      \
    char path[64];                                                           \
    snprintf(path, sizeof(path), "xl_case_%d_%d.txt", (D), (C));              \
    FILE *f = fopen(path, "w");                                               \
    dump_header(f, (D), (C), &WT[0][0], b, lo, hi, obs, known);               \
    fprintf(f, "winner %d\nT\n", (int)wk);                                    \
    for (int a = 0; a < (C); a++) {                                           \
      for (int j = 0; j < (C); j++) fprintf(f, "%lld ", (long long)Tk[a][j]); \
      fputc('\n', f);                                                        \
    }                                                                        \
    fclose(f);                                                               \
  } while (0)

#define BENCH_ACQ(D, C, FN)                                                   \
  do {                                                                       \
    FILL(D, C);                                                              \
    acquire_fn fn = (acquire_fn)FN;                                          \
    uint8_t known0[D];                                                       \
    memcpy(known0, known, sizeof(known0));                                    \
    int32_t res[3][2];                                                        \
    char path[64];                                                           \
    snprintf(path, sizeof(path), "xl_acquire_%d_%d.txt", (D), (C));           \
    FILE *f = fopen(path, "w");                                               \
    dump_header(f, (D), (C), &WT[0][0], b, lo, hi, obs, known0);              \
    for (int s = 0; s < 3; s++) {                                             \
      memcpy(known, known0, sizeof(known));                                   \
      int32_t out[2];                                                        \
      fn(&WT[0][0], b, lo, hi, obs, known, s, out);                           \
      res[s][0] = out[0];                                                     \
      res[s][1] = out[1];                                                     \
      fprintf(f, "strategy %d reads %d winner %d\n", s, (int)out[0], (int)out[1]); \
    }                                                                        \
    fclose(f);                                                               \
    for (int s = 0; s < 3; s++) {                                             \
      int32_t out[2];                                                        \
      TIME(20.0, (memcpy(known, known0, sizeof(known)),                      \
                 fn(&WT[0][0], b, lo, hi, obs, known, s, out)));              \
      printf("{\"kind\": \"acquire\", \"d\": %d, \"C\": %d, \"strategy\": %d, " \
             "\"median_ms\": %.4f, \"reads\": %d, \"winner\": %d}\n",         \
             (D), (C), s, time_median_ms, (int)res[s][0], (int)res[s][1]);    \
    }                                                                        \
  } while (0)

// envelope sampler: 64 vocabulary entries, 64 draws with seeds 0..63. The draws
// are dumped so check_against_python.py can replay the same RNG stream.
#define BENCH_SAMPLER(N, DRAWS, CAP)                                          \
  do {                                                                       \
    int64_t lo[N], hi[N], w[N];                                               \
    for (int i = 0; i < (N); i++) {                                           \
      hi[i] = rnd_range(1, 8);                                                \
      lo[i] = rnd_range(0, (int)hi[i]);                                       \
      w[i] = rnd_range((int)lo[i], (int)hi[i]);                               \
    }                                                                        \
    FILE *f = fopen("xl_sampler.txt", "w");                                   \
    for (int i = 0; i < (N); i++) fprintf(f, "%lld %lld %lld\n", (long long)lo[i], (long long)hi[i], (long long)w[i]); \
    int64_t res[4];                                                          \
    for (int s = 0; s < (DRAWS); s++) {                                       \
      xl_envelope_sample_64(lo, hi, w, (N), (uint64_t)s, (CAP), res);         \
      fprintf(f, "draw %d j %lld reads %lld attempts %lld dense %lld\n", s,   \
              (long long)res[0], (long long)res[1], (long long)res[2], (long long)res[3]); \
    }                                                                        \
    fclose(f);                                                               \
    TIME(20.0,                                                               \
         for (int s = 0; s < (DRAWS); s++)                                    \
           xl_envelope_sample_64(lo, hi, w, (N), (uint64_t)s, (CAP), res));   \
    double per = time_median_ms / (DRAWS);                                    \
    printf("{\"kind\": \"sampler\", \"n\": %d, \"draws\": %d, \"cap\": %d, "  \
           "\"median_ms_per_draw\": %.6f, \"draws_per_s\": %.0f}\n",          \
           (N), (DRAWS), (CAP), per, 1000.0 / per);                           \
  } while (0)

// 128-bit margin table: weights scaled by 2^60 so the i64 table would overflow.
// The table is dumped as (hi, lo) pairs for check_against_python.py.
#define BENCH_I128(D, C)                                                     \
  do {                                                                       \
    int64_t WT[D][C], b[C], lo[D], hi[D], obs[D];                             \
    uint8_t known[D];                                                        \
    int64_t hout[C][C];                                                      \
    uint64_t lout[C][C];                                                      \
    for (int i = 0; i < (D); i++) {                                           \
      lo[i] = 0;                                                             \
      hi[i] = 2;                                                             \
      obs[i] = rnd_range(0, 2);                                               \
      known[i] = (uint8_t)(rnd_u64() & 1);                                    \
      for (int a = 0; a < (C); a++) WT[i][a] = rnd_range(-5, 5) << 59;        \
    }                                                                        \
    for (int a = 0; a < (C); a++) b[a] = rnd_range(-3, 3) << 59;              \
    int32_t w = xl_table_i128_64_32(&hout[0][0], &lout[0][0], &WT[0][0], b,   \
                                   lo, hi, obs, known);                      \
    FILE *f = fopen("xl_i128.txt", "w");                                      \
    dump_header(f, (D), (C), &WT[0][0], b, lo, hi, obs, known);               \
    fprintf(f, "winner %d\nT\n", (int)w);                                     \
    for (int a = 0; a < (C); a++) {                                           \
      for (int j = 0; j < (C); j++)                                           \
        fprintf(f, "%lld %llu ", (long long)hout[a][j], (unsigned long long)lout[a][j]); \
      fputc('\n', f);                                                        \
    }                                                                        \
    fclose(f);                                                               \
    TIME(50.0, xl_table_i128_64_32(&hout[0][0], &lout[0][0], &WT[0][0], b,    \
                                   lo, hi, obs, known));                     \
    printf("{\"kind\": \"i128\", \"d\": %d, \"C\": %d, \"median_ms\": %.4f, " \
           "\"winner\": %d}\n", (D), (C), time_median_ms, (int)w);            \
  } while (0)

int main(void) {
  BENCH(64, 32, xl_certify_64_32);
  BENCH(128, 64, xl_certify_128_64);
  BENCH(256, 128, xl_certify_256_128);
  BENCH_ACQ(64, 32, xl_acquire_64_32);
  BENCH_ACQ(128, 64, xl_acquire_128_64);
  BENCH_SAMPLER(64, 64, 64);
  BENCH_I128(64, 32);
  return 0;
}

