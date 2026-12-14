/* Integer certificate of the LM head, in C (the #1 experiment: is the 14x cost
 * of the certificate just "int64 matmul gets no BLAS"?).
 *
 * Same semantics as HeadProver.certify() in benchmarks/real_model_rounded_bounds.py:
 *   z_j     = wq[j] . hq                       (int64)
 *   E_j     = ceil(row_abs[j]*(S/2) + h_abs*(Sx/2) + H/4) + 1
 *   lo_j    = z_j + o_j - E_j,  hi_j = z_j + o_j + E_j
 *   a       = argmax_j (z_j + o_j)              (first index on ties)
 *   gap_a   = min_{j != a} lo_a - (j < a) - hi_j
 *   proven  = all gaps >= 0
 *   rivals  = #{j : hi_j > lo_a}
 *
 * Inputs are read from the file given on argv[1] (written by cert_c.py):
 *   V H S Sx h_abs  o[V] row_abs[V] hq[H] wq[V*H]
 * as little-endian int64 / double fields, with hq and wq as int32 (the weight
 * stream is half the bytes of int64; the product 32x32 -> 64 is exact and the
 * accumulation is int64, exact while H*max|wq|*max|hq| < 2^63, checked by the
 * driver). argv[2] is the repeat count, argv[3] an optional z output file.
 *
 * Build: gcc -O3 -mavx2 -o cert_kernel cert_kernel.c
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static void *read_all(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *p = NULL;
    /* plain malloc: AVX loads are unaligned-safe, and this keeps the build
     * portable (MinGW has no posix_memalign). */
    p = malloc((size_t)size);
    if (!p) { fprintf(stderr, "oom\n"); exit(1); }
    if (fread(p, 1, (size_t)size, f) != (size_t)size) { fprintf(stderr, "short read\n"); exit(1); }
    fclose(f);
    *n = (size_t)size;
    return p;
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 4) { fprintf(stderr, "usage: %s data.bin [repeats] [z_out|-]\n", argv[0]); return 2; }
    int repeats = argc == 3 ? atoi(argv[2]) : 1;
    size_t n;
    unsigned char *raw = read_all(argv[1], &n);
    size_t off = 0;
#define NEXT(T, count) ({ T *p = (T *)(raw + off); off += sizeof(T) * (size_t)(count); p; })
    int64_t V = *NEXT(int64_t, 1), H = *NEXT(int64_t, 1);
    int64_t S = *NEXT(int64_t, 1), Sx = *NEXT(int64_t, 1);
    double h_abs = *NEXT(double, 1);
    int64_t *o = NEXT(int64_t, V);
    double *row_abs = NEXT(double, V);
    int32_t *hq = NEXT(int32_t, H);
    int32_t *wq = NEXT(int32_t, V * H);
    if (off != n) { fprintf(stderr, "size mismatch: %zu vs %zu\n", off, n); return 1; }

    int64_t *z = malloc(sizeof(int64_t) * (size_t)V);
    if (!z) { fprintf(stderr, "oom\n"); return 1; }

    /* Time the compute (matmul + O(V) pass), not the file read: the whole
     * block runs `repeats` times and the best time is reported. */
    int64_t a = 0, gap = 0, rival = -1, rivals = 0, max_E = 0;
    int proven = 1;
    double best_ms = -1;
    for (int rep = 0; rep < repeats; rep++) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    /* z = wq @ hq with int32 operands and int64 accumulation, 4 rows at a time
     * so hq is read once per 4 tokens. gcc turns (int64)w * h into AVX2
     * vpmuldq (32x32 -> 64) - the form the int64 operands could not use. */
    for (int64_t j = 0; j + 4 <= V; j += 4) {
        int64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        const int32_t *r0 = wq + j * H, *r1 = r0 + H, *r2 = r1 + H, *r3 = r2 + H;
        for (int64_t i = 0; i < H; i++) {
            int64_t hi = hq[i];
            s0 += (int64_t)r0[i] * hi;
            s1 += (int64_t)r1[i] * hi;
            s2 += (int64_t)r2[i] * hi;
            s3 += (int64_t)r3[i] * hi;
        }
        z[j] = s0; z[j + 1] = s1; z[j + 2] = s2; z[j + 3] = s3;
    }
    for (int64_t j = V - V % 4; j < V; j++) {
        int64_t s = 0;
        for (int64_t i = 0; i < H; i++) s += (int64_t)wq[j * H + i] * hq[i];
        z[j] = s;
    }

    /* a = argmax(z + o), first index on ties (same as np.argmax). */
    a = 0;
    int64_t best = z[0] + o[0];
    for (int64_t j = 1; j < V; j++) {
        int64_t v = z[j] + o[j];
        if (v > best) { best = v; a = j; }
    }

    int64_t lo_a = z[a] + o[a] - (int64_t)(ceil(row_abs[a] * ((double)S / 2) + h_abs * ((double)Sx / 2) + (double)H / 4) + 1);
    gap = INT64_MAX; rival = -1; rivals = 0;
    proven = 1;
    int64_t max_E_ll = 0;
    for (int64_t j = 0; j < V; j++) {
        int64_t E = (int64_t)(ceil(row_abs[j] * ((double)S / 2) + h_abs * ((double)Sx / 2) + (double)H / 4) + 1);
        int64_t hi = z[j] + o[j] + E;
        if (E > max_E_ll) max_E_ll = E;
        if (hi > lo_a) rivals++;
        if (j == a) continue;
        int64_t g = lo_a - (j < a) - hi;
        if (g < gap) { gap = g; rival = j; }
        if (g < 0) proven = 0;
    }
    max_E = max_E_ll;

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
    if (best_ms < 0 || ms < best_ms) best_ms = ms;
    }

    printf("{\"proven\": %s, \"winner\": %lld, \"tightest_gap\": %lld, "
           "\"tightest_rival\": %lld, \"rivals_above_lo_a\": %lld, \"max_E\": %lld, \"ms\": %.2f}\n",
           proven ? "true" : "false", (long long)a, (long long)gap,
           (long long)rival, (long long)rivals, (long long)max_E, best_ms);
    if (argc >= 4 && argv[3][0] != '-') {
        FILE *f = fopen(argv[3], "wb");
        if (!f) { perror(argv[3]); return 1; }
        fwrite(z, sizeof(int64_t), (size_t)V, f);
        fclose(f);
    }
    free(z);
    free(raw);
    return 0;
}
