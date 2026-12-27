#include "xtx_tiles.h"
#include <math.h>

static double loss(const void *ctx, R_xlen_t first, int m, const double *eta,
                   const double *q, double *g, double *h) {
    const double *y = ctx;
    double sum = 0;
    for (int i = 0; i < m; ++i) {
        double r = eta[i] - y[first + i];
        double s = sqrt(1 + r * r);
        sum += r * r / (s + 1);
        if (g) g[i] = r / s;
        if (h) h[i] = 1 / (s * s * s);
    }
    return sum;
}

/* Private benchmark entry. The R wrapper checks dimensions and types. */
SEXP pseudo_huber(SEXP x, SEXP beta, SEXP y) {
    return xtx_tile_evaluator()(x, beta, R_NilValue, 2, 0, 1, loss, REAL(y),
                                0, 0, R_NilValue, 0, R_NilValue, 0);
}
