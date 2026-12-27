/* Weighted basis moments for observed factor combinations. */
#include <float.h>
#include <limits.h>
#include <R_ext/Lapack.h>
#include <R.h>
#include <R_ext/Utils.h>
#include <string.h>
#include "xtx.h"

SEXP xtx_cell_map(SEXP keys, SEXP limit)
{
    int k = length(keys);
    if (TYPEOF(keys) != VECSXP || k < 1) error("Missing cell keys");
    int n = length(VECTOR_ELT(keys, 0)), cap = asInteger(limit), size = 1;
    if (cap < 1 || cap >= n) error("Invalid number of cells");
    int *stride = (int *)R_alloc(k, sizeof(int)), *levels = (int *)R_alloc(k, sizeof(int));
    const int **cols = (const int **)R_alloc(k, sizeof(int *));
    for (int j = 0; j < k; j++) {
        SEXP col = VECTOR_ELT(keys, j);
        if (TYPEOF(col) != INTSXP || XLENGTH(col) != n) error("Invalid cell keys");
        cols[j] = INTEGER_RO(col);
        levels[j] = length(getAttrib(col, R_LevelsSymbol));
        if (!levels[j]) error("Missing factor levels");
        stride[j] = size;
        size = size > cap / levels[j] ? 0 : size * levels[j];
    }
    SEXP map = PROTECT(allocVector(INTSXP, n));
    int *first;
    /* When the Cartesian product fits the search range, level codes
       provide a collision-free index. Allocate ids only for seen cells. */
    xtx_len m = 0;
    if (size) {
        int *slot = (int *)R_alloc(size, sizeof(int)), *id = INTEGER(map);
        first = (int *)R_alloc(size, sizeof(int));
        memset(slot, 0, size * sizeof(int));
        for (int i = 0; i < n; i++) {
            if (!(i & 65535)) R_CheckUserInterrupt();
            int key = 0;
            for (int j = 0; j < k; j++) {
                int code = cols[j][i];
                if (code < 1 || code > levels[j]) error("Invalid factor code");
                key += (code - 1) * stride[j];
            }
            if (!slot[key]) {
                first[m++] = i + 1;
                slot[key] = (int)m;
            }
            id[i] = slot[key];
        }
    } else
        m = xtx_group_rows(k, cols, 0, NULL, n, (double)cap / n, INTEGER(map), &first);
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

static const double *column(SEXP x, int n)
{
    if (isNull(x)) return NULL;
    if (!isReal(x) || XLENGTH(x) != n) error("Invalid cell column");
    return REAL_RO(x);
}

/* Each row of index selects a coefficient (zero for a reference level)
   and has one basis coordinate. No per-observation term expansion. */
static const int *coordinate(SEXP index, int q)
{
    SEXP tag = getAttrib(index, install("basis"));
    if (!isInteger(index) || !isMatrix(index) || !isInteger(tag) || length(tag) != nrows(index))
        error("Invalid cell index");
    const int *b = INTEGER_RO(tag);
    for (int j = 0; j < length(tag); j++)
        if (b[j] < 1 || b[j] > q) error("Invalid basis coordinate");
    return b;
}

SEXP xtx_cell_moments(SEXP index, SEXP map, SEXP basis, SEXP weights, SEXP rhs, SEXP size)
{
    if (!isInteger(map) || TYPEOF(basis) != VECSXP) error("Invalid cell plan");
    int q = 1 + length(basis), n = length(map), p = asInteger(size);
    const int *b = coordinate(index, q), *ix = INTEGER_RO(index), *id = INTEGER_RO(map);
    int m = ncols(index), k = nrows(index);
    if (q > 46340 || p < 1) error("Invalid cell dimensions");
    int nrhs = isNull(rhs) ? 0 : ncols(rhs);
    if (!isNull(rhs) && (nrhs < 1 || nrows(rhs) != n || !isReal(rhs))) error("Invalid cell RHS");
    const double *w = column(weights, n), *r = nrhs ? REAL_RO(rhs) : NULL;
    const double **x = (const double **)R_alloc(q, sizeof(double *));
    for (int j = 1; j < q; j++)
        if (!(x[j] = column(VECTOR_ELT(basis, j - 1), n))) error("Missing basis");
    SEXP out = PROTECT(allocVector(VECSXP, 3));
    double *mom = REAL(SET_VECTOR_ELT(out, 0, allocMatrix(REALSXP, q * q, m)));
    double *diag = REAL(SET_VECTOR_ELT(out, 1, allocVector(REALSXP, p)));
    double *prod = NULL, *score = NULL;
    if (r) {
        SEXP z =
            SET_VECTOR_ELT(out, 2, isMatrix(rhs) ? allocMatrix(REALSXP, p, nrhs) : allocVector(REALSXP, p));
        prod = REAL(z);
        /* Wide response batches on additive designs may have many more
           cell coordinates than coefficients. Bound scratch by the larger
           of the moment table and the output, otherwise scatter directly. */
        if (nrhs <= q || (R_xlen_t)m * q <= p)
            score = (double *)R_alloc((size_t)m * q * nrhs, sizeof(double));
    }
    xtx_zero(mom, (R_xlen_t)m * q * q);
    xtx_zero(diag, p);
    if (r) {
        xtx_zero(prod, (R_xlen_t)p * nrhs);
        if (score) xtx_zero(score, (R_xlen_t)m * q * nrhs);
    }
    double *v = (double *)R_alloc(q, sizeof(double));
    v[0] = 1;
    for (int i = 0; i < n; i++) {
        if (!(i & 65535)) R_CheckUserInterrupt();
        if (id[i] < 1 || id[i] > m) error("Invalid cell id");
        R_xlen_t a = (R_xlen_t)(id[i] - 1) * q;
        double wi = w ? w[i] : 1;
        for (int j = 1; j < q; j++)
            v[j] = x[j][i];
        for (int j = 0; j < q; j++) {
            double *u = mom + (a + j) * q, t = wi * v[j];
            for (int h = 0; h <= j; h++)
                u[h] += t * v[h];
        }
        for (int h = 0; h < nrhs; h++) {
            double y = r[i + (R_xlen_t)n * h];
            if (score) {
                double *dest = score + a * nrhs + (R_xlen_t)h * q;
                for (int j = 0; j < q; j++)
                    dest[j] += y * v[j];
            } else {
                const int *cols = ix + (R_xlen_t)(id[i] - 1) * k;
                double *dest = prod + (R_xlen_t)h * p;
                for (int j = 0; j < k; j++) {
                    int c = cols[j];
                    if (c < 0 || c > p) error("Invalid coefficient");
                    if (c) dest[c - 1] += y * v[b[j] - 1];
                }
            }
        }
    }
    for (R_xlen_t a = 0; a < m; a++) {
        double *u = mom + a * q * q;
        for (int j = 0; j < q; j++)
            for (int h = 0; h < j; h++)
                u[j + h * q] = u[h + j * q];
        for (int j = 0; j < k; j++) {
            int c = ix[a * k + j], h = b[j] - 1;
            if (c < 0 || c > p) error("Invalid coefficient");
            if (c) {
                diag[c - 1] += u[h * (q + 1)];
                if (score)
                    for (int l = 0; l < nrhs; l++)
                        prod[c - 1 + (R_xlen_t)p * l] += score[(a * nrhs + l) * q + h];
            }
        }
    }
    UNPROTECT(1);
    return out;
}

/* Apply T' blockdiag(M) T in coefficient order. */
SEXP xtx_cell_mult(SEXP index, SEXP stats, SEXP ridge, SEXP v)
{
    if (!isMatrix(stats) || !isReal(stats) || !isReal(v)) error("Invalid moments");
    int q = (int)sqrt(nrows(stats)), p = nrows(v), nrhs = ncols(v);
    const int *b = coordinate(index, q), *ix = INTEGER_RO(index);
    int k = nrows(index), m = ncols(index);
    if (nrhs < 1 || q * q != nrows(stats) || ncols(stats) != m || XLENGTH(ridge) != p)
        error("Invalid dimensions");
    const double *u = REAL_RO(stats), *r = REAL_RO(ridge), *x = REAL_RO(v);
    SEXP out = PROTECT(isMatrix(v) ? allocMatrix(REALSXP, p, nrhs) : allocVector(REALSXP, p));
    double *z = REAL(out), *a = (double *)R_alloc(q, sizeof(double)),
           *y = (double *)R_alloc(q, sizeof(double));
    for (int h = 0; h < nrhs; h++)
        for (int j = 0; j < p; j++)
            z[(R_xlen_t)h * p + j] = r[j] * x[(R_xlen_t)h * p + j];
    for (int i = 0; i < m; i++, ix += k, u += q * q) {
        for (int j = 0; j < k; j++)
            if (ix[j] < 0 || ix[j] > p) error("Invalid coefficient");
        for (int l = 0; l < nrhs; l++) {
            R_xlen_t start = (R_xlen_t)l * p;
            xtx_zero(a, q);
            xtx_zero(y, q);
            for (int j = 0; j < k; j++)
                if (ix[j]) a[b[j] - 1] += x[start + ix[j] - 1];
            for (int j = 0; j < q; j++)
                for (int h = 0; h < q; h++)
                    y[h] += u[h + q * j] * a[j];
            for (int j = 0; j < k; j++)
                if (ix[j]) z[start + ix[j] - 1] += y[b[j] - 1];
        }
    }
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
    int factor = isNull(rhs), ld = m * q, nr = factor ? 0 : ncols(rhs);
    if (!factor && (!isReal(rhs) || nrows(rhs) != ld)) error("Invalid right hand side");
    SEXP out = PROTECT(duplicate(factor ? blocks : rhs));
    double *a = REAL(factor ? out : blocks), *z = REAL(out);
    double *scale = (double *)R_alloc(q, sizeof(double));
    for (int i = 0; i < m; i++, a += q * q) {
        int info = 0;
        if (factor) {
            for (int j = 0; j < q; j++)
                scale[j] = a[j * (q + 1)];
            F77_CALL(dpotrf)("L", &q, a, &q, &info FCONE);
            if (info) {
                UNPROTECT(1);
                return R_NilValue;
            }
            for (int j = 0; j < q; j++) {
                double d = a[j * (q + 1)];
                if (!R_FINITE(d) || d * d <= sqrt(DBL_EPSILON) * scale[j]) {
                    UNPROTECT(1);
                    return R_NilValue;
                }
            }
        } else {
            F77_CALL(dpotrs)("L", &q, &nr, a, &q, z + i * q, &ld, &info FCONE);
            if (info) error("Invalid cell solve");
        }
    }
    UNPROTECT(1);
    return out;
}

/* Sparse inclusion-exclusion matrix, shared by all basis widths. */
SEXP xtx_cell_transform(SEXP map, SEXP rhs, SEXP transpose)
{
    if (!isInteger(map) || !isMatrix(map) || !isReal(rhs) || ncols(map) != nrows(rhs))
        error("Invalid contrast map");
    int p = nrows(rhs), k = nrows(map), trans = asLogical(transpose);
    const int *ix = INTEGER_RO(map);
    const double *x = REAL_RO(rhs);
    SEXP out = PROTECT(allocMatrix(REALSXP, p, ncols(rhs)));
    double *z = REAL(out);
    xtx_zero(z, XLENGTH(out));
    for (int h = 0; h < ncols(rhs); h++, x += p, z += p)
        for (int i = 0; i < p; i++)
            for (int j = 0; j < k; j++) {
                int c = ix[(R_xlen_t)i * k + j];
                if (c > p || c < -p) error("Invalid contrast index");
                if (!c) continue;
                int l = abs(c) - 1;
                if (trans)
                    z[l] += c > 0 ? x[i] : -x[i];
                else
                    z[i] += c > 0 ? x[l] : -x[l];
            }
    UNPROTECT(1);
    return out;
}
