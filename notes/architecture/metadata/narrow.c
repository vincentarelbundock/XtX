/* Standalone storage experiment. See NARROW.md. */
#include "xtx_arithmetic.h"
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { N = 5000000, K = 3, BLOCK = 1024, REPS = 7 };
typedef struct { const void *data; int bytes; } codes;

static void check(int ok)
{
    if (!ok) { fprintf(stderr, "narrow: allocation, thread or correctness check failed\n"); exit(1); }
}

static void *allocate(size_t bytes)
{
    void *p = malloc(bytes);
    check(p != NULL);
    return p;
}

/* Never infer the width from observed rows. Check before conversion. */
static int pack(void *dst, int bytes, const int32_t *src, int n, int groups, int omit)
{
    if (groups < 1 || (bytes == 1 ? groups > UINT8_MAX : bytes != 2 || groups > UINT16_MAX)) return 0;
    for (int i = 0; i < n; i++) {
        int g = src[i];
        if (g < !omit || g > groups) return 0;
        if (bytes == 1) ((uint8_t *)dst)[i] = (uint8_t)g;
        else ((uint16_t *)dst)[i] = (uint16_t)g;
    }
    return 1;
}

static inline unsigned load(codes c, int i)
{
    if (c.bytes == 1) return ((const uint8_t *)c.data)[i];
    if (c.bytes == 2) return ((const uint16_t *)c.data)[i];
    return (unsigned)((const int32_t *)c.data)[i];
}

/* Like reduce.c's grouped DENSE_SCORE, check once per tile and read
   membership directly for each column. No widened array, even per tile. */
static int score(codes c, int n, int groups, int omit, int k, const double *x,
                 const double *w, int threads, xtx_dot *partial, double *out)
{
    int size = groups*k, bad = 0;
    memset(partial,0,(size_t)threads*size*sizeof(*partial));
#pragma omp parallel num_threads(threads) reduction(|:bad)
    {
        int t = omp_get_thread_num();
        bad |= omp_get_num_threads() != threads;
        xtx_dot *local = partial + t*size;
#pragma omp for schedule(static)
        for (int start = 0; start < n; start += BLOCK) {
            int end = start + BLOCK < n ? start + BLOCK : n;
            int invalid = 0;
            for (int i = start; i < end; i++) {
                unsigned g = load(c,i);
                invalid |= g > (unsigned)groups || (!omit && !g);
            }
            if (invalid) { bad = 1; continue; }
            for (int j = 0; j < k; j++) {
                xtx_dot *cells = local + j*groups;
                const double *column = x + j*n;
                for (int i = start; i < end; i++) {
                    unsigned g = load(c,i);
                    if (omit && !g) continue;
                    xtx_dot_pair(cells+(g-1),w[i],column[i]);
                }
            }
        }
    }
    if (bad) return 0;
    long double scale = xtx_dot_error_scale(n);
    for (int j = 0; j < size; j++) {
        xtx_dot s = partial[j];
        for (int t = 1; t < threads; t++) xtx_dot_merge(&s,partial+t*size+j);
        out[j] = xtx_dot_value(&s,scale);
        if (!isfinite(out[j])) return 0;
    }
    return 1;
}

static void boundaries(void)
{
    for (int b = 1; b <= 2; b++) {
        int g = b == 1 ? UINT8_MAX : UINT16_MAX;
        int32_t raw[] = {1,g,0,g};
        double x[] = {2,3,4,5}, w[] = {1,1,1,1};
        void *buf = allocate(4*b);
        xtx_dot *scratch = allocate(g*sizeof(*scratch));
        double *out = allocate(g*sizeof(*out));
        check(!pack(buf,b,raw,4,g,0));
        check(!pack(buf,b,raw,4,g+1,1));
        check(pack(buf,b,raw,4,g,1));
        codes c = {buf,b};
        check(!score(c,4,g,0,1,x,w,1,scratch,out));
        check(!score(c,4,g-1,1,1,x,w,1,scratch,out));
        check(score(c,4,g,1,1,x,w,1,scratch,out));
        check(out[0] == 2 && out[1] == 0 && out[g-1] == 8);
        raw[2] = INT32_MIN;
        check(!pack(buf,b,raw,4,g,1));
        raw[2] = g+1;
        check(!pack(buf,b,raw,4,g,1));
        free(out); free(scratch); free(buf);
    }
}

static uint32_t next(uint32_t *state)
{
    *state = *state * UINT32_C(1664525) + UINT32_C(1013904223);
    return *state;
}

static double median(double *a)
{
    for (int i = 1; i < REPS; i++) {
        double x = a[i];
        int j = i;
        while (j && a[j-1] > x) { a[j] = a[j-1]; j--; }
        a[j] = x;
    }
    return a[REPS/2];
}

static void panel(int groups, int threads)
{
    int32_t *src = allocate(N*sizeof(*src));
    double *x = allocate(K*N*sizeof(*x)), *w = allocate(N*sizeof(*w));
    double *ref = allocate(K*groups*sizeof(*ref)), *out = allocate(K*groups*sizeof(*out));
    xtx_dot *partial = allocate(threads*K*groups*sizeof(*partial));
    uint32_t seed = 4601;
    memset(ref,0,K*groups*sizeof(*ref));
    for (int i = 0; i < N; i++) {
        src[i] = 1 + (int)(((uint64_t)next(&seed)*groups) >> 32);
        w[i] = (1 + (next(&seed) >> 24))/256.;
        for (int j = 0; j < K; j++) {
            x[j*N+i] = ((int)(next(&seed) >> 23)-256)/128.;
            ref[j*groups+src[i]-1] += w[i]*x[j*N+i];
        }
    }
    int count = groups <= UINT8_MAX ? 3 : 2;
    codes variants[] = {{src,4},{NULL,2},{NULL,1}};
    double packing[3][REPS] = {{0}}, pack_ms[3] = {0};
    for (int h = 1; h < count; h++) {
        int b = variants[h].bytes;
        for (int r = 0; r < REPS; r++) {
            double t = omp_get_wtime();
            void *buf = allocate(N*b);
            check(pack(buf,b,src,N,groups,0));
            packing[h][r] = 1000*(omp_get_wtime()-t);
            variants[h].data = buf;
            for (int i = 0; i < N; i++) check(load(variants[h],i) == (unsigned)src[i]);
            if (r+1 < REPS) free(buf);
        }
        pack_ms[h] = median(packing[h]);
    }
    for (int k = 1; k <= K; k += 2) {
        double ms[3][REPS], gain[REPS];
        for (int r = -1; r < REPS; r++) for (int a = 0; a < count; a++) {
            int h = (a+r+count)%count;
            double t = omp_get_wtime();
            check(score(variants[h],N,groups,0,k,x,w,threads,partial,out));
            if (r >= 0) ms[h][r] = 1000*(omp_get_wtime()-t);
            for (int j = 0; j < groups*k; j++) check(out[j] == ref[j]);
        }
        for (int h = 0; h < count; h++) {
            int b = variants[h].bytes;
            for (int r = 0; r < REPS; r++) gain[r] = ms[0][r]-ms[h][r];
            double delta = median(gain);
            double copy[REPS];
            memcpy(copy,ms[h],sizeof(copy));
            printf("%d\t%d\t%d\t%d\t%d\t%d\t%d\t%.6f\t%.6f\t%.6f\t",
                   threads,N,groups,k,8*b,N*b,N*(h ? 4+b : 4),pack_ms[h],median(copy),delta);
            if (h && delta > 0) printf("%.0f\n",ceil(pack_ms[h]/delta));
            else puts("NA");
        }
    }
    for (int h = 1; h < count; h++) free((void *)variants[h].data);
    free(partial); free(ref); free(out); free(w); free(x); free(src);
}

int main(int argc, char **argv)
{
    if (argc != 2 || (strcmp(argv[1],"1") && strcmp(argv[1],"4"))) {
        fprintf(stderr,"Usage: narrow 1|4\n");
        return 2;
    }
    omp_set_dynamic(0);
    boundaries();
    puts("threads\tn\tgroups\tcolumns\tbits\tretained_bytes\tpacking_peak_bytes\tpack_ms\tscore_ms\tpaired_gain_ms\tbreak_even_calls");
    panel(64,atoi(argv[1]));
    panel(1024,atoi(argv[1]));
    return 0;
}
