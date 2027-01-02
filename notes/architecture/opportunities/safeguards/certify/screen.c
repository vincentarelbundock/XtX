/* Standalone arithmetic probe only. Build from repo root using README.md. */
#include <stdio.h>
#include <time.h>
#include <assert.h>
#include "reduce.c"

enum { NROWS = 200000, CHUNK = 512 };
static double a[NROWS], b[NROWS];
static volatile double sink;

static double oracle(const double *x, const double *y, int n) {
    xtx_exact e = {0};
    for (int i = 0; i < n; i++) xtx_exact_add(&e,1,x[i],y ? y[i] : 1);
    return xtx_exact_value(&e);
}

static double checked(const double *x, const double *y, int n) {
    xtx_dot s = {0};
    xtx_dot_block(&s,x,y,NULL,n);
    double z = xtx_dot_value(&s,xtx_dot_error_scale(n));
    return isnan(z) ? oracle(x,y,n) : z;
}

typedef struct { double value, mass; } pair_sum;
static inline pair_sum leaf_sum(const double *x, const double *y, int n) {
    double z[8] = {0}, m[8] = {0};
    int i = 0;
    for (; i <= n-8; i += 8) {
#pragma omp simd
        for (int j = 0; j < 8; j++) {
            double p = y ? x[i+j]*y[i+j] : x[i+j];
            z[j] += p;
            m[j] += fabs(p);
        }
    }
    for (int j = 0; i+j < n; j++) {
        double p = y ? x[i+j]*y[i+j] : x[i+j];
        z[j] += p;
        m[j] += fabs(p);
    }
    for (int j = 1; j < 8; j++) {
        z[0] += z[j];
        m[0] += m[j];
    }
    return (pair_sum){z[0],m[0]};
}

/* All finite inputs, 1 <= n <= INT32_MAX. NAN means retry. */
static double screen(const double *x, const double *y, int n) {
    pair_sum stack[32];
    unsigned blocks = 0;
    while (n > 0 && blocks*CHUNK < (unsigned)n) {
        int i = blocks*CHUNK;
        int m = n-i < CHUNK ? n-i : CHUNK;
        pair_sum p = leaf_sum(x+i,y ? y+i : NULL,m);
        int j = 0;
        for (unsigned q = blocks; q&1; q >>= 1,j++) {
            p.value += stack[j].value;
            p.mass += stack[j].mass;
        }
        stack[j] = p;
        blocks++;
    }
    pair_sum z = {0};
    for (int j = 0; blocks; blocks >>= 1,j++) if (blocks&1) {
        z.value += stack[j].value;
        z.mass += stack[j].mass;
    }
    double bound = (512.*DBL_EPSILON)*z.mass + (16.*n)*DBL_MIN;
    return xtx_dot_accepted(z.value,bound) ? z.value : NAN;
}

static void check(const double *x, const double *y, int n) {
    double z = screen(x,y,n);
    if (isnan(z)) z = checked(x,y,n);
    double ref = oracle(x,y,n);
    assert(z == ref || (isnormal(ref) && fabs(z-ref) <= 0x1p-26*fabs(ref)));
}

static double ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec*1.e9+t.tv_nsec;
}

static double trial(const double *y, int fast) {
    double start = ns();
    for (int j = 0; j < 48; j++) {
        __asm__ volatile ("" ::: "memory");
        double z = fast ? screen(a,y,NROWS) : NAN;
        sink = isnan(z) ? checked(a,y,NROWS) : z;
    }
    return (ns()-start)/48/NROWS;
}

static unsigned seed = 4321;
static double random_signed(void) {
    seed = 1664525u*seed + 1013904223u;
    double head = (double)seed*0x1p-31 - 1;
    seed = 1664525u*seed + 1013904223u;
    return head+(seed>>11)*0x1p-52;
}

int main(void) {
    puts("case\top\taccepted_of_16\tchecked_ns_row\tscreen_retry_ns_row");
    for (int type=0; type<3; type++) for (int k=0; k<2; k++) {
        const double *y = k ? b : NULL;
        int hits = 0;
        for (int sample=0; sample<16; sample++) {
            for (int i=0; i<NROWS; i++) {
                a[i] = type == 0 ? fabs(random_signed()) : type == 1 ? random_signed()
                    : (i&1 ? -1. : 1.+0x1p-50);
                b[i] = type == 0 ? fabs(random_signed()) : type == 1 ? random_signed() : 1.;
            }
            hits += !isnan(screen(a,y,NROWS));
            check(a,y,NROWS);
        }
        double r[2] = {0};
        for (int j=0; j<4; j++) {
            int f=(j==1 || j==2);
            r[f]+=trial(y,f)/2;
        }
        printf("%s\t%s\t%d\t%.3f\t%.3f\n",
           type==0 ? "positive" : type==1 ? "centered" : "near_zero",
           k ? "score" : "sum",hits,r[0],r[1]);
    }
    for (int i=0; i<2000; i++) {
        a[i]=random_signed(); b[i]=random_signed();
        check(a,NULL,i+1); check(a,b,i+1);
    }
    for (int j=0; j<20; j++) {
        a[0]=1.; a[1]=-1.+ldexp(1.,-j-8);
        b[0]=b[1]=1.;
        check(a,NULL,2); check(a,b,2);
    }
    a[0]=DBL_MAX; a[1]=-DBL_MAX; a[2]=1;
    b[0]=b[1]=2; b[2]=1;
    check(a,b,3);
    a[0]=DBL_TRUE_MIN; b[0]=0.5;
    check(a,b,1);
    return 0;
}
