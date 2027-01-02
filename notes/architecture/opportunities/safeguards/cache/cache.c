/* Isolated dense score probe, bounded integer fixtures only. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "xtx_arithmetic.h"

enum { N = 131072, P = 24, R = 15 };
static double x[P][N], v[N], norms[P], reference[P];
static uint32_t state = 2027;
static int draw(void) {
    state ^= state << 13; state ^= state >> 17; state ^= state << 5;
    return (int)(state >> 24) - 128;
}
static double ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}
static int cmp(const void *a, const void *b) {
    double x1=*(const double *)a, x2=*(const double *)b;
    return (x1>x2)-(x1<x2);
}
static double median(double t[R]) {
    qsort(t,R,sizeof(double),cmp);
    return t[R/2];
}

/* Same accumulator as the reducer, four lanes, one contiguous vector. */
static double checked(const double *a) {
    xtx_dot lane[4] = {0}, total = {0};
    for (int i=0; i<N; i+=4) {
        #pragma omp simd
        for (int k=0; k<4; ++k) xtx_dot_pair(&lane[k],a[i+k],v[i+k]);
    }
    for (int k=0; k<4; ++k) xtx_dot_merge(&total,&lane[k]);
    return xtx_dot_value(&total,xtx_dot_error_scale(N));
}

/* Vectorized 8-way sum. Magnitude is optional for the fused screen. */
static inline double dot(const double *a, const double *b, double *mag) {
    double s[8]={0}, m[8]={0};
    for (int i=0; i<N; i+=8) {
        #pragma omp simd
        for (int k=0; k<8; ++k) {
            double z=a[i+k]*b[i+k];
            s[k]+=z;
            if (mag) m[k]+=fabs(z);
        }
    }
    double sum=0, mass=0;
    for (int k=0; k<8; ++k) { sum+=s[k]; if (mag) mass+=m[k]; }
    if (mag) *mag=mass;
    return sum;
}
static double norm(const double *a) { return sqrt(dot(a,a,NULL)); }

enum { COMP, FUSED, CACHE, REBUILD, METHODS };
static int run(int mode) {
    if (mode==REBUILD)
        for (int j=0; j<P; ++j) norms[j]=norm(x[j]);
    double y = mode>=CACHE ? norm(v) : 0;
    int accepts=0;
    for (int j=0; j<P; ++j) {
        double z=NAN;
        if (mode!=COMP) {
            double mass = norms[j]*y;
            z=dot(x[j],v,mode==FUSED ? &mass : NULL);
            double bound = 2.0*(N/8+9)*DBL_EPSILON*mass + 4.*N*DBL_MIN;
            if (xtx_projection_accepted(z,bound)) ++accepts;
            else z=NAN;
        }
        if (isnan(z)) z=checked(x[j]);
        if (z!=reference[j]) abort();
    }
    return accepts;
}
int main(void) {
    for (int j=0; j<P; ++j) {
        for (int i=0;i<N;i+=2) x[j][i]=x[j][i+1]=draw();
        norms[j]=norm(x[j]);
    }
    puts("case\tmethod\taccepted_of_24\tmedian_ms");
    for (int c=0;c<3;++c) {
        for (int i=0;i<N;i+=2) {
            v[i]=draw();
            v[i+1]=c==2 ? -v[i] : draw();
            if (c==0) { v[i]+=x[0][i]; v[i+1]+=x[0][i+1]; }
        }
        if (c==2) v[0]+=1;
        for (int j=0;j<P;++j) {
            int64_t sum=0;
            for (int i=0;i<N;++i) sum+=(int64_t)x[j][i]*(int64_t)v[i];
            reference[j]=(double)sum;
        }
        double times[METHODS][R];
        int accepted[METHODS];
        for (int r=-1;r<R;++r) for (int i=0;i<METHODS;++i) {
            int mode=(i+r+1)%METHODS;
            double t=ms();
            accepted[mode]=run(mode);
            if (r>=0) times[mode][r]=ms()-t;
        }
        for (int mode=0; mode<METHODS; ++mode)
            printf("%s\t%s\t%d\t%.3f\n",
                   (const char*[]){"signal","independent","near-zero"}[c],
                   (const char*[]){"checked","fused","cached","rebuild"}[mode],
                   accepted[mode],median(times[mode]));
    }
}
