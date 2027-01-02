/* run.sh extracts the two reduction functions from reduce.c. */
#include "xtx_arithmetic.h"
#include <string.h>
#include <stdlib.h>
#include "single.h"
#include <stdio.h>
#include <time.h>

enum { P = 32, N = 100003 };
static double X[P][N], weight[N];
static xtx_dot result[P], ref[P];

__attribute__((always_inline))
static inline void two(xtx_dot *dst, const double *w, const double *a, const double *b, int m)
{
    double hi[8] = {0}, lo[8] = {0}, risk[8] = {0};
    int i = 0;
    for (; m-i >= 4; i += 4) {
        double data[8];
        memcpy(data,a+i,4*sizeof(double));
        memcpy(data+4,b+i,4*sizeof(double));
#pragma omp simd
        for (int k=0; k<8; ++k) {
            xtx_dot z = {hi[k],lo[k],risk[k]};
            if (w) xtx_dot_pair(&z,w[i+(k%4)],data[k]);
            else xtx_dot_term(&z,data[k]);
            hi[k]=z.sum;
            lo[k]=z.error;
            risk[k]=z.risk;
        }
    }
    for (int k=0; k<8; ++k) {
        xtx_dot z = {hi[k],lo[k],risk[k]};
        if (i+k%4 < m) {
            double x = (k<4?a:b)[i+k%4];
            if (w) xtx_dot_pair(&z,w[i+k%4],x);
            else xtx_dot_term(&z,x);
        }
        xtx_dot_merge(dst+k/4,&z);
    }
}

__attribute__((noinline))
static void run(int paired, int score, int n)
{
    memset(result,0,sizeof result);
    for (int i=0; i<n; i+=2048) {
        int m = n-i<2048 ? n-i : 2048;
        const double *w = score ? weight+i : NULL;
        if (paired) {
            for (int j=0;j<P;j+=2) {
                if (w) two(result+j,w,X[j]+i,X[j+1]+i,m);
                else two(result+j,NULL,X[j]+i,X[j+1]+i,m);
            }
        } else {
            for (int j=0;j<P;j++) xtx_dot_block(result+j,w,X[j]+i,NULL,m);
        }
    }
}

static double batch(int paired, int score, int n)
{
    int reps=n<10000?70:3;
    clock_t start=clock();
    for (int r=0;r<reps;r++) run(paired,score,n);
    double ms=(clock()-start)*1.e3/CLOCKS_PER_SEC/reps;
    if (memcmp(result,ref,sizeof ref)) abort();
    return ms;
}
static int cmp(const void *x, const void *y)
{
    double a=*(const double *)x,b=*(const double *)y;
    return (a>b)-(a<b);
}
int main(void)
{
    for (int i=0;i<N;i++) {
        weight[i]=((i*73)%307-136)/219.;
        for (int j=0;j<P;j++) X[j][i]=((i*47+j*101)%199-93)/111.;
    }
    puts("rows\top\tsingle_ms\tpair_ms\tratio");
    for (int score=0;score<=1;score++) {
        int sizes[]={4097,100003};
        for (int h=0;h<2;h++) {
            int n=sizes[h];
            run(0,score,n);
            memcpy(ref,result,sizeof ref);
            double t[2][10];
            for (int r=0;r<10;r++) for (int s=0;s<2;s++) {
                int v=s^(r%2);
                t[v][r]=batch(v,score,n);
            }
            for (int v=0;v<2;v++) qsort(t[v],10,sizeof(double),cmp);
            double a=(t[0][4]+t[0][5])/2,b=(t[1][4]+t[1][5])/2;
            printf("%d\t%s\t%.5f\t%.5f\t%.3f\n",n,score?"score":"sum",a,b,b/a);
        }
    }
    for (int j=0;j<P;j++) {
        X[j][0]=0x1p60; X[j][4]=1; X[j][8]=-0x1p60;
        X[j][2]=0x1p-1074; X[j][7]=-0.;
    }
    for (int score=0;score<=1;score++) for (int n=1;n<=2052;n++) {
        run(0,score,n);
        memcpy(ref,result,sizeof ref);
        run(1,score,n);
        if (memcmp(result,ref,sizeof ref)) abort();
    }
}
