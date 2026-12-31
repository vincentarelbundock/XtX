/* Handwritten reference for bench.R. Compute only the score and optional
   information. Keep the same sigmoid arithmetic as the tile interpreter. */
#include <math.h>
#include "xtx_tiles.h"

typedef struct {
    const double *y;
    R_xlen_t n;
} response;

static double logistic(const void *context, R_xlen_t first, int m,
                       const double *eta, const double *q, double *g, double *h)
{
    const response *data = context;
    if (first < 0 || m < 0 || first > data->n - m) return NAN;
    const double *y = data->y + first;
    for (int i = 0; i < m; i++) {
        double tail = exp(-fabs(eta[i]));
        double p = eta[i] >= 0.0 ? 1.0 / (1.0 + tail) : tail / (1.0 + tail);
        if (g) g[i] = y[i] - p;
        if (h) h[i] = p * (1.0 - p);
    }
    return 0.0;
}

SEXP arch_logistic(SEXP X, SEXP b, SEXP y, SEXP threads, SEXP full)
{
    response data = {REAL(y), XLENGTH(y)};
    int order = asLogical(full) ? 2 : 1;
    SEXP z = PROTECT(xtx_tile_evaluator()(X, b, R_NilValue, order, 0, asInteger(threads),
                                         logistic, &data, 0, 0, R_NilValue, 0, R_NilValue, 0));
    if (isNull(z) || !isfinite(REAL(VECTOR_ELT(z, 0))[0]))
        error("Native tile evaluation failed");
    const char *names[] = {"gradient", order == 2 ? "hessian" : "", ""};
    SEXP out = PROTECT(Rf_mkNamed(VECSXP, names));
    for (int i = 0; i < order; i++) SET_VECTOR_ELT(out, i, VECTOR_ELT(z, i + 1));
    UNPROTECT(2);
    return out;
}
