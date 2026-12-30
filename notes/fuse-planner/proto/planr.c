/* PROTOTYPE binding for R: values are 4 x k matrices (type, ndim, rows, cols). */
#include <R.h>
#include <Rinternals.h>
#include "plan.h"
static void values(SEXP x, int k, xtx_value *v)
{
    const double *d = REAL(x);
    for (int i = 0; i < k; i++) v[i] = (xtx_value) {(int) d[4*i], (int) d[4*i+1], (xtx_len) d[4*i+2], (xtx_len) d[4*i+3]};
}
SEXP planr(SEXP graph, SEXP outside, SEXP done)
{
    int nx = LENGTH(outside) / 4, n = LENGTH(done) / 4;
    xtx_value *v = (xtx_value *) R_alloc(nx + n + 1, sizeof(xtx_value));
    xtx_tile_plan *p = (xtx_tile_plan *) R_alloc(n + 1, sizeof(xtx_tile_plan));
    values(outside, nx, v); values(done, n, v + nx);
    SEXP stage = PROTECT(allocVector(INTSXP, n)), by = PROTECT(allocVector(INTSXP, n));
    int k = xtx_plan(n, LENGTH(graph), INTEGER(graph), nx, v, v + nx, INTEGER(stage), INTEGER(by), p);
    if (k < 0) error("Invalid graph");
    SEXP plans = PROTECT(allocVector(VECSXP, k));
    for (int i = 0; i < k; i++) {
        SEXP one = allocVector(VECSXP, 3), head, prog, in;
        SET_VECTOR_ELT(plans, i, one);
        SET_VECTOR_ELT(one, 0, head = allocVector(INTSXP, 9));
        int h[9] = {p[i].gram, p[i].cross, p[i].sum, p[i].design, p[i].coef, p[i].column, p[i].g, p[i].h, p[i].total};
        memcpy(INTEGER(head), h, sizeof h);
        SET_VECTOR_ELT(one, 1, prog = allocMatrix(INTSXP, 3, p[i].nodes));
        memcpy(INTEGER(prog), p[i].program, 3 * p[i].nodes * sizeof(int));
        SET_VECTOR_ELT(one, 2, in = allocVector(INTSXP, p[i].inputs));
        memcpy(INTEGER(in), p[i].input, p[i].inputs * sizeof(int));
    }
    SEXP out = PROTECT(allocVector(VECSXP, 3));
    SET_VECTOR_ELT(out, 0, stage); SET_VECTOR_ELT(out, 1, plans); SET_VECTOR_ELT(out, 2, by);
    UNPROTECT(4);
    return out;
}
