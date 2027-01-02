/* Acceptance probe only. Build from repo root per blocks.md. */
#include "xtx_arithmetic.h"
#include <stdio.h>
#include <stdlib.h>
enum { N = 32768, TRIALS = 256, LANES = 8 };
typedef struct { double z, a; } pair;
static double x[N], y[N];
static uint64_t seed = 113;
static int64_t draw(void)
{
    seed = seed * UINT64_C(6364136223846793005) + 1;
    return (int64_t)(seed >> 32) - INT64_C(2147483648);
}

/* Integer products up to 2^62 need not round exactly. Use an exact integer
   reference and subtract the net sum in two representable terms. */
static __int128 inputs(int kind, int trial)
{
    __int128 sum = 0;
    for (int i = 0; i < N; i++) {
        int64_t a = draw(), b = draw();
        if (kind == 0) { a = llabs(a); b = llabs(b); }
        if (kind >= 2 && i >= N-2) a = b = 0;
        x[i] = a; y[i] = b;
        sum += (__int128)a*b;
    }
    if (kind >= 2) {
        __int128 target = kind == 2 ? (__int128)1 << (40 + trial%24) : kind == 3 ? 0 : 1;
        __int128 delta = target - sum;
        x[N-2] = (double)delta;
        x[N-1] = (double)(delta - (__int128)x[N-2]);
        y[N-2] = y[N-1] = 1;
        sum += (__int128)x[N-2] + (__int128)x[N-1];
        if (sum != target) abort();
    }
    return sum;
}

static pair reduce(int b)
{
    pair partial[N/LANES];
    for (int base = 0; base < N; base += b) {
        pair s[LANES] = {0};
        for (int i = base; i < base+b; i += LANES)
            for (int k = 0; k < LANES; k++) {
                double p = x[i+k]*y[i+k];
                s[k].z += p;
                s[k].a += fabs(p);
            }
        for (int h = LANES/2; h; h /= 2)
            for (int k = 0; k < h; k++) {
                s[k].z += s[k+h].z;
                s[k].a += s[k+h].a;
            }
        partial[base/b] = s[0];
    }
    for (int h = N/b/2; h; h /= 2)
        for (int k = 0; k < h; k++) {
            partial[k].z += partial[k+h].z;
            partial[k].a += partial[k+h].a;
        }
    return partial[0];
}

int main(void)
{
    if (FLT_EVAL_METHOD != 0) return 77;
    const int widths[] = {32,128,512,2048,N};
    puts("block depth positive random near_zero zero unit");
    for (int j = 0; j < 5; j++) {
        seed = 113;
        int b = widths[j], depth = b/LANES + 3;
        for (int h = N/b; h > 1; h /= 2) depth++;
        printf("%d %d",b,depth);
        for (int kind = 0; kind < 5; kind++) {
            int accepted = 0;
            for (int trial = 0; trial < TRIALS; trial++) {
                __int128 exact = inputs(kind,trial);
                pair p = reduce(b);
                double bound = (depth+1)*DBL_EPSILON*p.a + 2.*N*DBL_MIN;
                __int128 err = exact - (__int128)p.z;
                if (err < 0) err = -err;
                if ((double)err > bound) abort();
                if (xtx_dot_accepted(p.z,bound)) {
                    __int128 mag = exact < 0 ? -exact : exact;
                    if ((err << 26) > mag) abort();
                    accepted++;
                }
            }
            printf(" %d",accepted);
        }
        puts("");
    }
}
