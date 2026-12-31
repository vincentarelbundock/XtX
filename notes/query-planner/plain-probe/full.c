/* Benchmark only. Time a complete symmetric BLAS product on preallocated output. */
#define USE_FC_LEN_T
#include <R.h>
#include <Rinternals.h>
#include <R_ext/BLAS.h>
#include <time.h>
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
SEXP measure_gram(SEXP a, SEXP reps) {
    if (!isReal(a) || !isMatrix(a)) error("Expected a double matrix");
    int n=nrows(a), p=ncols(a), k=asInteger(reps);
    double one=1, zero=0;
    SEXP out=PROTECT(allocMatrix(REALSXP,p,p));
    double *g=REAL(out);
    const double *x=REAL_RO(a);
    memset(g,0,sizeof(double)*(size_t)p*p);
    double begin=now();
    for (int r=0;r<k;r++) {
        F77_CALL(dsyrk)("U","T",&p,&n,&one,x,&n,&zero,g,&p FCONE FCONE);
        for (int j=0;j<p;j++) for (int i=0;i<j;i++)
            g[j+(size_t)i*p]=g[i+(size_t)j*p];
    }
    double elapsed=(now()-begin)*1e6/k;
    if (k==1) { UNPROTECT(1); return out; }
    UNPROTECT(1);
    return ScalarReal(elapsed);
}
