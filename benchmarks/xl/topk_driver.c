// Driver for the XL top-k bookkeeping pass (benchmarks/xl/topk_pass.xl).
//
// Reads the integer boxes dumped by run_topk_bench.py (lo.bin, hi.bin, bq.bin,
// raw little-endian int64, K x V, V and K x 8), times one pass for k = 1, 10 and
// 100 (median of 9 calls), and prints one JSON line per k. run_topk_bench.py
// recomputes the same pass in Python and checks (v, i, excluded) against these.
//
// Build: see run_topk_bench.py (xlc.py then gcc, same flags as driver.c).

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define K 8
#define V 151936
#define KS 3

extern void xl_topk_pass_8_151936(int64_t *lo, int64_t *hi, int64_t *bq,
                                  uint8_t *done, int64_t *g, int64_t *low,
                                  int64_t *up, uint8_t *out, size_t k,
                                  int64_t *res);

static double now_ms(void) {
  struct timespec ts;
  timespec_get(&ts, TIME_UTC);
  return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static void read_i64(const char *dir, const char *name, int64_t *dst, size_t n) {
  char path[4096];
  snprintf(path, sizeof path, "%s/%s", dir, name);
  FILE *f = fopen(path, "rb");
  if (!f) { perror(path); exit(1); }
  if (fread(dst, sizeof(int64_t), n, f) != n) { fprintf(stderr, "%s: short read\n", path); exit(1); }
  fclose(f);
}

int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s <dir with lo.bin hi.bin bq.bin>\n", argv[0]); return 2; }
  static int64_t lo[K * V], hi[K * V], bq[V], g[K], low[V], up[V], res[3];
  static uint8_t done[K], out[V];
  read_i64(argv[1], "lo.bin", lo, (size_t)K * V);
  read_i64(argv[1], "hi.bin", hi, (size_t)K * V);
  read_i64(argv[1], "bq.bin", bq, V);
  for (int i = 0; i < K; i++) { done[i] = 0; g[i] = 1; }

  const size_t ks[KS] = {1, 10, 100};
  for (int s = 0; s < KS; s++) {
    double t[9];
    for (int r = 0; r < 9; r++) {
      double t0 = now_ms();
      xl_topk_pass_8_151936(lo, hi, bq, done, g, low, up, out, ks[s], res);
      t[r] = now_ms() - t0;
    }
    for (int a = 0; a < 9; a++)  // insertion sort: 9 samples
      for (int b = a + 1; b < 9; b++)
        if (t[b] < t[a]) { double tmp = t[a]; t[a] = t[b]; t[b] = tmp; }
    printf("{\"k\": %zu, \"median_ms\": %.4f, \"excluded\": %lld, \"v\": %lld, \"i\": %lld}\n",
           ks[s], t[4], (long long)res[0], (long long)res[1], (long long)res[2]);
  }
  return 0;
}
