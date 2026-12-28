/* Weighted basis moments for observed factor combinations: the R side of
   core/cells.c. */
#include <R.h>
#include <Rinternals.h>
#include <limits.h>
#include <math.h>
#include <string.h>
#include "xtx.h"

SEXP xtx_cell_map(SEXP keys, SEXP limit)
{
    int k = length(keys);
    if (TYPEOF(keys) != VECSXP || k < 1) error("Missing cell keys");
    int n = length(VECTOR_ELT(keys, 0)), *levels = (int *)R_alloc(k, sizeof(int)), *first;
    const int **cols = (const int **)R_alloc(k, sizeof(int *));
    for (int j = 0; j < k; j++) {
        SEXP col = VECTOR_ELT(keys, j);
        if (TYPEOF(col) != INTSXP || XLENGTH(col) != n) error("Invalid cell keys");
        cols[j] = INTEGER_RO(col);
        levels[j] = length(getAttrib(col, R_LevelsSymbol));
    }
    SEXP map = PROTECT(allocVector(INTSXP, n));
    xtx_len m = xtx_core_cell_map(k, cols, levels, n, asInteger(limit), INTEGER(map), &first);
    if (m < 1) {
        UNPROTECT(1);
        return R_NilValue;
    }
    SEXP out = PROTECT(allocVector(VECSXP, 2));
    SET_VECTOR_ELT(out, 0, map);
    SEXP rows = SET_VECTOR_ELT(out, 1, allocVector(INTSXP, m));
    memcpy(INTEGER(rows), first, m * sizeof(int));
    UNPROTECT(2);
    return out;
}

/* Each row of index selects a coefficient (zero for a reference level)
   and has one basis coordinate. No per-observation term expansion. */
static xtx_cells cell_layout(SEXP index, int q, int p)
{
    SEXP tag = getAttrib(index, install("basis"));
    if (!isInteger(index) || !isMatrix(index) || !isInteger(tag) || length(tag) != nrows(index))
        error("Invalid cell index");
    xtx_cells c = {q, nrows(index), ncols(index), p, INTEGER_RO(index), INTEGER_RO(tag)};
    return c;
}

const double **xtx_basis_columns(SEXP basis, int n)
{
    if (TYPEOF(basis) != VECSXP) error("Invalid basis");
    const double **x = (const double **)R_alloc(1 + (size_t)length(basis), sizeof(double *));
    x[0] = NULL;
    for (int j = 0; j < length(basis); j++) {
        SEXP col = VECTOR_ELT(basis, j);
        if (!isReal(col) || XLENGTH(col) != n) error("Invalid basis column");
        x[j + 1] = REAL_RO(col);
    }
    return x;
}

SEXP xtx_cell_moments(SEXP index, SEXP map, SEXP basis, SEXP weights, SEXP rhs, SEXP size)
{
    if (!isInteger(map)) error("Invalid cell plan");
    int n = length(map), p = asInteger(size), q = 1 + length(basis);
    const double **x = xtx_basis_columns(basis, n);
    xtx_cells c = cell_layout(index, q, p);
    int nrhs = isNull(rhs) ? 0 : ncols(rhs);
    if (nrhs && (nrows(rhs) != n || !isReal(rhs))) error("Invalid cell RHS");
    if (!isNull(weights) && (!isReal(weights) || XLENGTH(weights) != n)) error("Invalid cell weights");
    if ((double)q * q > INT_MAX) error("Invalid cell dimensions");
    SEXP out = PROTECT(allocVector(VECSXP, 3));
    double *mom = REAL(SET_VECTOR_ELT(out, 0, allocMatrix(REALSXP, q * q, c.m)));
    double *diag = REAL(SET_VECTOR_ELT(out, 1, allocVector(REALSXP, p))), *prod = NULL;
    if (nrhs)
        prod = REAL(SET_VECTOR_ELT(out, 2, isMatrix(rhs) ? allocMatrix(REALSXP, p, nrhs) : allocVector(REALSXP, p)));
    xtx_core_cell_moments(&c, n, INTEGER_RO(map), x, isNull(weights) ? NULL : REAL_RO(weights),
                          nrhs, nrhs ? REAL_RO(rhs) : NULL, mom, diag, prod);
    UNPROTECT(1);
    return out;
}

SEXP xtx_cell_mult(SEXP index, SEXP stats, SEXP ridge, SEXP v)
{
    if (!isMatrix(stats) || !isReal(stats) || !isReal(v) || !isReal(ridge)) error("Invalid moments");
    int q = (int)sqrt(nrows(stats)), p = nrows(v), nrhs = ncols(v);
    xtx_cells c = cell_layout(index, q, p);
    if (nrhs < 1 || q * q != nrows(stats) || ncols(stats) != c.m || XLENGTH(ridge) != p)
        error("Invalid dimensions");
    SEXP out = PROTECT(isMatrix(v) ? allocMatrix(REALSXP, p, nrhs) : allocVector(REALSXP, p));
    xtx_core_cell_mult(&c, REAL_RO(stats), REAL_RO(ridge), nrhs, REAL_RO(v), REAL(out));
    UNPROTECT(1);
    return out;
}

/* Factor the local blocks once (rhs NULL), then reuse them for the
   shared columns and any number of preconditioner applications. */
SEXP xtx_cell_solve(SEXP blocks, SEXP rhs)
{
    if (!isReal(blocks) || !isMatrix(blocks)) error("Invalid blocks");
    int m = ncols(blocks), q = (int)sqrt(nrows(blocks));
    if (q < 1 || q * q != nrows(blocks) || m < 1 || m > INT_MAX / q) error("Invalid block size");
    if (!isNull(rhs) && (!isReal(rhs) || nrows(rhs) != m * q)) error("Invalid right hand side");
    SEXP out = PROTECT(duplicate(isNull(rhs) ? blocks : rhs));
    int ok = 1;
    if (isNull(rhs)) ok = xtx_core_cell_factor(m, q, REAL(out));
    else xtx_core_cell_solve(m, q, REAL_RO(blocks), ncols(rhs), REAL(out));
    UNPROTECT(1);
    return ok ? out : R_NilValue;
}

/* Sparse inclusion-exclusion matrix, shared by all basis widths. */
SEXP xtx_cell_transform(SEXP map, SEXP rhs, SEXP transpose)
{
    if (!isInteger(map) || !isMatrix(map) || !isReal(rhs) || ncols(map) != nrows(rhs))
        error("Invalid contrast map");
    SEXP out = PROTECT(allocMatrix(REALSXP, nrows(rhs), ncols(rhs)));
    xtx_core_cell_transform(nrows(rhs), nrows(map), INTEGER_RO(map), ncols(rhs), REAL_RO(rhs),
                            asLogical(transpose), REAL(out));
    UNPROTECT(1);
    return out;
}
