#ifndef XTX_TILES_H
#define XTX_TILES_H
#include <Rinternals.h>
#include <R_ext/Rdynload.h>

/* A tile starts at zero-based row first. Sum the values and write m
   predictor derivatives to each non-NULL buffer, including h when g
   is NULL. q contains x_i' V x_i or is NULL if V is R_NilValue.
   Tile pointers expire on return. Keep context read-only. Workers
   must avoid the R API. Return nonfinite for an infeasible point. */
typedef double (*xtx_tile_fn)(const void *context, R_xlen_t first, int m,
                              const double *eta, const double *q, double *g, double *h);

/* Call from R's main thread. Supply finite doubles for beta, optional
   offset and optional p by p V. Order 0 requests value, 1 adds gradient,
   2 adds information. For grouped scores supply integer codes 1..groups
   and order >= 1, otherwise R_NilValue and 0. Set threads to 0 to use
   XtX's resolved thread count. Returns a list of requested outputs or
   R_NilValue for unsupported layouts. Check the returned value. */
typedef SEXP (*xtx_eval_fn)(SEXP x, SEXP beta, SEXP offset, int order,
                            int predictors, int threads, xtx_tile_fn fn, const void *context,
                            int diagonal, int curvature, SEXP by, int groups, SEXP V, int keep_q);
static inline xtx_eval_fn xtx_tile_evaluator(void)
{
    return (xtx_eval_fn) R_GetCCallable("XtX", "xtx_eval_v4");
}
#endif
