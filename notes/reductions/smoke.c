#include "xtx_tiles.h"
static double f(const void *ctx, R_xlen_t first, int m, const double *eta,
                const double *q, double *g, double *h) {
    double s=0;
    for (int i=0;i<m;i++) {
        s+=q[i];
        g[i]=eta[i]+q[i];
        h[i]=q[i];
    }
    return s;
}
SEXP test(SEXP x, SEXP b, SEXP V) {
    return xtx_tile_evaluator()(x,b,R_NilValue,2,0,0,f,NULL,0,0,R_NilValue,0,V,0);
}
