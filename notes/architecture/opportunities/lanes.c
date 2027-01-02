/* Small single-threaded comparison for SPEC-algos 6 and 11.
   From the repository root on an x86-64-v3 host, run
   cc -O3 -march=x86-64-v3 -ffp-contract=off -DXTX_NO_CONTRACTION=1 \
      -Ic/include notes/architecture/opportunities/lanes.c -lm -o /tmp/xtx-lanes
   /tmp/xtx-lanes
   Omit -march on other processors. This measures one column pair
   with four weight vectors, excluding binding, BLAS and replay. */
#include "xtx_arithmetic.h"
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { N = 4099, B = 4 };
static double x[N], y[N], w[B][N];
static xtx_dot out[B], ref[B];

/* Give the optimizer the dimensions at compile time. Each output keeps
   its own compensation and error accounting, including the short tail. */
#define PROBE(name, batch, lanes) \
static void name(int first) \
{ \
    xtx_dot sum[batch][lanes] = {0}; \
    for (int i = 0; i < N; i++) \
        for (int j = 0; j < batch; j++) \
            xtx_dot_add(&sum[j][i % lanes], w[first+j][i], x[i], y[i]); \
    for (int j = 0; j < batch; j++) { \
        out[first+j] = (xtx_dot){0}; \
        for (int k = 0; k < lanes; k++) xtx_dot_merge(out+first+j, &sum[j][k]); \
    } \
}
PROBE(single, 1, 4)
PROBE(wide, 1, 8)
PROBE(pair, 2, 4)
PROBE(together, 4, 4)

int main(void)
{
    for (int i = 0; i < N; i++) {
        x[i] = (i % 17 - 7) / 15.;
        y[i] = (i*3 % 59 - 21) / 9.;
        for (int j = 0; j < B; j++) w[j][i] = ((i*274 + j*97) % 311 - 129) / 101.;
    }
    for (int j = 0; j < B; j++) single(j);
    memcpy(ref, out, sizeof out);
    void (*run[])(int) = {single, wide, pair, together};
    int step[] = {1, 1, 2, 4};
    puts("batch\tlanes\tmicroseconds\tsame_accumulators");
    for (int op = 0; op < 4; op++) {
        clock_t start = clock();
        for (int iter = 0; iter < 300; iter++)
            for (int j = 0; j < B; j += step[op]) run[op](j);
        double us = (clock() - start) * 1e6 / CLOCKS_PER_SEC / 300;
        int same = memcmp(ref, out, sizeof out) == 0;
        printf("%d\t%d\t%.3f\t%d\n", step[op], op == 1 ? 8 : 4, us, same);
        if (op != 1 && !same) return 1;
    }
    return 0;
}
