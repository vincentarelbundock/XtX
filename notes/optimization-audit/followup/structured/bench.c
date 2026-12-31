/* Run from run.sh. Host services for shared C kernels only. */
#include "xtx_core.h"
#include <cblas.h>
#include <assert.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdarg.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <omp.h>

static double last, gap;
static int polls;
static void tick(void) {
    double now = omp_get_wtime();
    if (now-last > gap) gap = now-last;
    last = now;
    polls++;
}
void (*const xtx_check_interrupt)(void) = tick;
void (*const xtx_blas_threads)(int) = NULL;
static void *pool[65536];
static size_t sizes[65536], head, live, peak;
void *xtx_alloc(size_t n, size_t bytes) {
    assert(head < 65536);
    size_t size = n*bytes;
    void *p = malloc(size ? size : 1);
    assert(p);
    pool[head] = p;
    sizes[head++] = size;
    live += size;
    if (live > peak) peak = live;
    return p;
}
void *xtx_mark(void) {return pool+head;}
void xtx_release(void *mark) {
    while (pool+head != mark) {
        free(pool[--head]);
        live -= sizes[head];
    }
}
void xtx_error(const char *fmt, ...) {
    va_list a;
    va_start(a, fmt);
    vfprintf(stderr, fmt, a);
    va_end(a);
    abort();
}
static int trans(const char *a) {return *a=='T'?CblasTrans:CblasNoTrans;}
void xtx_dsyrk(const char *u,const char *a,int m,int k,double alpha,const double *A,int lda,double beta,double *C,int ldc) {
    assert(*u=='U');
    cblas_dsyrk(CblasColMajor,CblasUpper,trans(a),m,k,alpha,A,lda,beta,C,ldc);
}
void xtx_dgemm(const char *a,const char *b,int m,int n,int k,double alpha,const double *A,int lda,const double *B,int ldb,double beta,double *C,int ldc) {
    cblas_dgemm(CblasColMajor,trans(a),trans(b),m,n,k,alpha,A,lda,B,ldb,beta,C,ldc);
}

static double *data(size_t n) {
    double *v = malloc(8*n);
    assert(v);
    for (size_t i=0;i<n;i++) v[i] = (double)(rand()%257-128)/128.;
    return v;
}
static void test(const char *variant, char op, int n, int p, int k, int t) {
    int gram = op=='G' || op=='W', fill = op=='F' || op=='I' || op=='J';
    int levels = op=='M'? 8 : op=='I' || op=='J'? p : 0;
    int numeric = levels==p ? 0 : p;
    int width = levels ? (numeric? numeric:1)*levels : p;
    size_t sz = (size_t)width * (fill ? n : gram ? width : k);
    double *x = numeric ? data((size_t)n*numeric):NULL;
    double *w = op=='W' ? data(n) : NULL;
    double *y = k?data((size_t)n*k):NULL, *o = malloc(sz*sizeof(double));
    assert(o);
    int *codes = malloc(sizeof(int)*n), *map = malloc(sizeof(int)*width);
    for (int i=0;i<n;i++) codes[i] = levels ? 1+rand()%levels : 1;
    for (int i=0;i<width;i++) map[i]=i;
    int *cols = malloc(sizeof(int)*width);
    for (int i=0;i<width;i++) cols[i]=width-i;
    sterm term;
    sctx S = {n,width,1,&term};
    void *store = malloc(xtx_core_term_store(2));
    xtx_core_term_begin(&term,0,width,2,store);
    if (levels) xtx_core_term_factor_map(&term,0,1,codes,0,map,levels,levels);
    if (numeric) xtx_core_term_numeric(&term,1,x,p);
    xtx_core_term_end(&term);
    int check = getenv("VERIFY") != NULL;
    for (int i=0; i<=(check ? 0:3); i++) {
        polls=0;
        gap=0;
        peak=0;
        double start=last=omp_get_wtime();
        if (gram) xtx_core_struct_gram(&S,w,NULL,0,t,o);
        else if (fill) xtx_core_fill(&S,0,NAN,op=='J'?cols:NULL,width,t,o);
        else xtx_core_struct_xty(&S,y,k,t,&o);
        tick();
        double total = last-start;
        xtx_release(pool);
        if (check) {
            if (fill) {
                for (int j=0;j<width;j++) for (int r=0;r<n;r++) {
                    double v = op=='F' ? x[(size_t)j*n+r] :
                        codes[r] == (op=='J' ? width-j : j+1);
                    assert(o[(size_t)j*n+r]==v);
                }
            } else {
                for (int a=0;a<257;a++) {
                    int h=(a*503+1)%width, j=(a*257+3)%(gram ? width : k);
                    double v=0;
                    for (int r=0;r<n;r++) {
                        if (levels && codes[r] != h%levels+1) continue;
                        v += x[(levels?h/levels:h)*n+r] * (w?w[r]:1.) *
                             (gram ? x[j*n+r] : y[j*n+r]);
                    }
                    assert(o[(size_t)j*width+h] == v);
                }
            }
        }
        if (!i && !check) continue;
        uint64_t hash=0;
        for (size_t j=0;j<sz;j++) {
            uint64_t z;
            assert(isfinite(o[j]));
            memcpy(&z,o+j,8);
            if (check) z ^= z >> 32;
            hash = hash*UINT64_C(1099511628211)+z;
        }
        printf("%s,%c,%d,%d,%d,%d,%d,%.4f,%.4f,%d,%zu,%016llx\n",
                variant,op,n,p,k,t,i,1000.*total,1000.*gap,polls-1,peak,(unsigned long long)hash);
        fflush(stdout);
    }
    free(codes); free(map); free(cols); free(store); free(x); free(y); free(w); free(o);
}
int main(int argc,char **argv) {
    assert(argc==2);
    srand(1);
    for (int t=1;t<=2;t++) {
#define CASE(op,n,p,k) test(argv[1],op,n,p,k,t)
        CASE('G',4096,512,0);
        CASE('G',4096,513,0);
        CASE('G',4096,1024,0);
        CASE('W',4096,1024,0);
        CASE('G',1024,1536,0);
        CASE('X',4096,256,1025);
        CASE('X',4096,1025,256);
        CASE('M',4096,64,128);
        CASE('M',4096,64,129);
        CASE('M',4096,128,256);
        CASE('M',6157,128,256);
        CASE('M',4096,256,512);
        CASE('F',32768,256,0);
        CASE('F',4096,2049,0);
        CASE('I',4096,4096,0);
        CASE('J',4096,2049,0);
        CASE('I',16384,1024,0);
    }
}
