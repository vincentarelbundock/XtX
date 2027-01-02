/* Reductions within groups over one or more local columns (core/groups.c). */
#include <R.h>
#include <Rinternals.h>
#include "structured.h"

/* m values of the integer or logical x from i, as doubles. */
static void to_double(SEXP x, R_xlen_t i, R_xlen_t m, double *buf)
{
    const int *v = (TYPEOF(x) == LGLSXP ? LOGICAL_RO(x) : INTEGER_RO(x)) + i;
    for (R_xlen_t k = 0; k < m; k++) buf[k] = v[k] == NA_INTEGER ? NA_REAL : v[k];
}

/* The rows of a block. */
#define ROWS 4096

SEXP xtx_group_stat(SEXP x, SEXP codes, SEXP groups, SEXP stat, SEXP weights, SEXP threads)
{
    int op = TYPEOF(stat) == STRSXP && XLENGTH(stat) == 1 ? xtx_stat_code(CHAR(STRING_ELT(stat, 0))) : -1;
    if (op < 0) error("Unknown group statistic.");
    int G = asInteger(groups), nt = asInteger(threads);
    if (isNewList(x) && inherits(x, "xtx_matrix") && isNull(weights)) {
        sctx s;
        PROTECT(build_sctx(&s, x));
        if (G < 0 || (!isNull(codes) && (TYPEOF(codes) != INTSXP || XLENGTH(codes) != s.n)))
            error("Invalid group dimensions.");
        SEXP ans = PROTECT(allocMatrix(REALSXP, G, s.p));
        int ok = xtx_stat_design(&s, op, isNull(codes) ? NULL : INTEGER_RO(codes), G, nt,
                                 NA_REAL, REAL(ans));
        UNPROTECT(2);
        return ok ? ans : R_NilValue;
    }
    if (!isNumeric(x) && !isLogical(x)) error("Expected numeric or logical values.");
    SEXP dim = getAttrib(x, R_DimSymbol);
    if (!isNull(dim) && XLENGTH(dim) != 2) error("Expected a matrix or vector.");
    R_xlen_t n = isNull(dim) ? XLENGTH(x) : INTEGER(dim)[0];
    int p = isNull(dim) ? 1 : INTEGER(dim)[1];
    if (G < 0 || (isNull(codes) ? G != 1 : TYPEOF(codes) != INTSXP || XLENGTH(codes) != n))
        error("Invalid group dimensions.");
    int weighted = !isNull(weights);
    if (weighted && (op < XTX_STAT_VAR || XLENGTH(weights) != n || (!isNumeric(weights) && !isLogical(weights))))
        error("Invalid frequency weight dimensions.");
    SEXP ans = PROTECT(allocMatrix(REALSXP, G, p));
    if (TYPEOF(x) == REALSXP && (!weighted || TYPEOF(weights) == REALSXP) &&
        xtx_stat_dense(op, REAL_RO(x), n, p, isNull(codes) ? NULL : INTEGER_RO(codes),
                       G, weighted ? REAL_RO(weights) : NULL, nt, NA_REAL, REAL(ans))) {
        UNPROTECT(1);
        return ans;
    }
    /* Bound conversion separately from accumulator state. Borrow double
       columns directly, even when the weights need conversion. */
    int convert = TYPEOF(x) != REALSXP;
    int k = xtx_stat_width(op, G, p);
    if (convert && k > XTX_DENSE_BLOCK / ROWS) k = XTX_DENSE_BLOCK / ROWS;
    if (!k) k = 1;
    size_t values = convert ? (size_t)k * ROWS : 0;
    double *buf = (double *) R_alloc(values + ROWS, sizeof(double));
    double *memory = (double *) R_alloc(xtx_stat_size(op, G, k) / sizeof(double) + 1, sizeof(double));
    xtx_stat *A = NULL;
    for (int j = 0; j < p; j += k) {
        double *out = REAL(ans) + (R_xlen_t) j * G;
        if (k > p - j) k = p - j;
        if (A) xtx_stat_columns(A, k, out);
        else A = xtx_stat_start(memory, op, G, k, NA_REAL, out);
        do {
            R_CheckUserInterrupt();
            for (R_xlen_t i = 0; i < n; i += ROWS) {
                R_xlen_t m = n - i < ROWS ? n - i : ROWS, ld = n;
                const double *X = NULL;
                if (TYPEOF(x) == REALSXP) X = REAL_RO(x) + n * j + i;
                else {
                    for (int l = 0; l < k; l++) to_double(x, n * (j + l) + i, m, buf + (R_xlen_t) l * ROWS);
                    X = buf;
                    ld = ROWS;
                }
                const double *w = NULL;
                if (weighted && TYPEOF(weights) == REALSXP) w = REAL_RO(weights) + i;
                else if (weighted) { to_double(weights, i, m, buf + values); w = buf + values; }
                xtx_stat_add(A, isNull(codes) ? NULL : INTEGER_RO(codes) + i, m, X, ld, w, nt);
            }
        } while (xtx_stat_next(A));
    }
    UNPROTECT(1);
    return ans;
}

/* Write each column once. The input matrix may belong to a design. */
SEXP xtx_sweep(SEXP x, SEXP stats, SEXP op, SEXP threads)
{
    if (!isMatrix(x) || !isReal(x) || !isReal(stats) || XLENGTH(stats) != ncols(x))
        error("Invalid column sweep operands.");
    int code = asInteger(op), p = ncols(x), j;
    if (code < 1 || code > 4) error("Invalid sweep operation.");
    R_xlen_t n = nrows(x);
    SEXP out = PROTECT(allocMatrix(REALSXP, n, p));
    const double *a = REAL_RO(x), *s = REAL_RO(stats);
    double *b = REAL(out);
#ifdef _OPENMP
    int workers = xtx_reduce_threads(asInteger(threads), p, (double)n*p, 0);
#pragma omp parallel for if(workers > 1) num_threads(workers) schedule(static)
#endif
    for (j = 0; j < p; j++) {
        const double *col = a + j*n;
        double *dest = b + j*n;
        switch (code) {
        case 1: for (R_xlen_t i = 0; i < n; i++) dest[i] = col[i] - s[j]; break;
        case 2: for (R_xlen_t i = 0; i < n; i++) dest[i] = col[i] + s[j]; break;
        case 3: for (R_xlen_t i = 0; i < n; i++) dest[i] = col[i] * s[j]; break;
        case 4: for (R_xlen_t i = 0; i < n; i++) dest[i] = col[i] / s[j]; break;
        }
    }
    UNPROTECT(1);
    return out;
}
