/*
 *  xtx: groups of identical rows.
 *
 *  Two rows of a design (or Jacobian) give the same row-wise results when
 *  every input the row's entries depend on has the same bits: the codes of
 *  the factors and the values of the numeric variables used by the terms,
 *  the per-row scales, and an optional group code.  xtx_row_groups() gathers
 *  those key columns and calls the core (xtx_group_rows(), core/groups.c),
 *  which hashes the bits, confirms every match by comparing them exactly,
 *  and gives, for each row, the 1-based id of its pattern (in order of first
 *  appearance) and the 1-based index of each pattern's first row.
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

#include <string.h>
#include <limits.h>
#include <R.h>
#include <Rinternals.h>
#include "xtx.h"

typedef struct {
    int nint, ndbl;
    const int **ic;       /* integer key columns */
    const double **dc;    /* double key columns */
} keycols;

static void add_int(keycols *K, const int *x) { K->ic[K->nint++] = x; }
static void add_dbl(keycols *K, const double *x) { K->dc[K->ndbl++] = x; }

/* Key columns of one design: variables used by a term with columns. */
static void design_keys(keycols *K, SEXP setup, SEXP variable, R_xlen_t n)
{
    SEXP factors = VECTOR_ELT(setup, XTX_SETUP_FACTORS);
    const int *nlevs = INTEGER(VECTOR_ELT(setup, XTX_SETUP_NLEVS)),
	*columns = INTEGER(VECTOR_ELT(setup, XTX_SETUP_COLUMNS)),
	*count = INTEGER(VECTOR_ELT(setup, XTX_SETUP_COUNT));
    int rhs_response = asInteger(VECTOR_ELT(setup, XTX_SETUP_RHS_RESPONSE)),
	nVar = asInteger(VECTOR_ELT(setup, XTX_SETUP_NVAR)),
	nterms = asInteger(VECTOR_ELT(setup, XTX_SETUP_NTERMS));
    const int *fac = nterms > 0 ? INTEGER(factors) : NULL;
    for (int i = 0; i < nVar; i++) {
	int used = 0;
	for (int k = 0; k < nterms; k++)
	    if (k != rhs_response && count[k] > 0 && fac[i + k * nVar]) used = 1;
	if (!used || columns[i] == 0) continue;
	SEXP v = VECTOR_ELT(variable, i);
	if (nlevs[i] > 0) {
	    add_int(K, INTEGER(v));
	} else {
	    const double *x = REAL_RO(v);
	    int nc = ncols(v);
	    for (int j = 0; j < nc; j++) add_dbl(K, x + (R_xlen_t)j * n);
	}
    }
}

static int design_nkeys(SEXP setup, SEXP variable)
{
    const int *columns = INTEGER(VECTOR_ELT(setup, XTX_SETUP_COLUMNS));
    int nVar = asInteger(VECTOR_ELT(setup, XTX_SETUP_NVAR)), total = 0;
    for (int i = 0; i < nVar; i++)
	total += columns[i] > 0 ? ncols(VECTOR_ELT(variable, i)) : 0;
    return total;
}

/* .Call(C_xtx_row_groups, setup1, vars1, s1, setup2, vars2, s2, group, max_ratio)
   Returns NULL as soon as more than max_ratio * n distinct rows are seen.
   The search and its bounds are in the core (xtx_group_rows()). */
SEXP xtx_row_groups(SEXP setup1, SEXP vars1, SEXP s1, SEXP setup2, SEXP vars2,
		   SEXP s2, SEXP group, SEXP max_ratio_)
{
    SEXP var1 = PROTECT(xtx_vars(setup1, vars1));
    SEXP var2 = PROTECT(isNull(setup2) ? R_NilValue : xtx_vars(setup2, vars2));
    R_xlen_t n = nrows(VECTOR_ELT(vars1, 0));
    if (n > INT_MAX) error("too many rows");
    double max_ratio = asReal(max_ratio_);

    int cap = design_nkeys(setup1, var1) + 4 +
	(isNull(setup2) ? 0 : design_nkeys(setup2, var2));
    keycols K;
    K.nint = K.ndbl = 0;
    K.ic = (const int **) R_alloc(cap, sizeof(int *));
    K.dc = (const double **) R_alloc(cap, sizeof(double *));
    design_keys(&K, setup1, var1, n);
    if (!isNull(setup2)) design_keys(&K, setup2, var2, n);
    if (!isNull(s1) && XLENGTH(s1) > 1) add_dbl(&K, REAL_RO(s1));
    if (!isNull(s2) && XLENGTH(s2) > 1) add_dbl(&K, REAL_RO(s2));
    if (!isNull(group)) add_int(&K, INTEGER(group));

    SEXP map = PROTECT(allocVector(INTSXP, n));
    int *first;
    R_xlen_t U = xtx_group_rows(K.nint, K.ic, K.ndbl, K.dc, n, max_ratio, INTEGER(map), &first);
    if (U < 0) {
	UNPROTECT(3);
	return R_NilValue;
    }
    SEXP fst = PROTECT(allocVector(INTSXP, U));
    if (U > 0) memcpy(INTEGER(fst), first, sizeof(int) * (size_t) U);
    SEXP out = PROTECT(allocVector(VECSXP, 2));
    SET_VECTOR_ELT(out, 0, map);
    SET_VECTOR_ELT(out, 1, fst);
    UNPROTECT(5);
    return out;
}

/* .Call(C_xtx_distinct_rows, x, limit)
   The number of distinct rows (by their bits) of a numeric vector or
   matrix x, by the search of xtx_row_groups() on its columns alone, or -1
   as soon as more than `limit` are seen. An integer x counts as the
   doubles the kernels read (xtx_vars()). */
SEXP xtx_distinct_rows(SEXP x, SEXP limit_)
{
    double limit = asReal(limit_);
    SEXP v = PROTECT(TYPEOF(x) == REALSXP ? x : coerceVector(x, REALSXP));
    R_xlen_t n = isMatrix(v) ? nrows(v) : XLENGTH(v);
    if (n > INT_MAX) error("too many rows");
    int nc = isMatrix(v) ? ncols(v) : 1;
    if (n == 0 || nc == 0) {
	UNPROTECT(1);
	return ScalarReal(n > 0 ? 1 : 0);
    }
    const double **dc = (const double **) R_alloc(nc, sizeof(double *));
    const double *p = REAL_RO(v);
    for (int j = 0; j < nc; j++) dc[j] = p + (R_xlen_t) j * n;
    R_xlen_t U = xtx_group_distinct(nc, dc, n, limit);
    UNPROTECT(1);
    return ScalarReal((double) U);
}

/* The pointer is private to a single design_reduce() call. Release
   storage immediately on fallback, completion or an error in a callback. */
static void patterns_finalize(SEXP ptr)
{
    xtx_patterns_free(R_ExternalPtrAddr(ptr));
    R_ClearExternalPtr(ptr);
}

static xtx_patterns *patterns_ptr(SEXP ptr)
{
    if (TYPEOF(ptr) != EXTPTRSXP || R_ExternalPtrTag(ptr) != install("xtx_patterns"))
        error("invalid pattern table");
    return R_ExternalPtrAddr(ptr);
}

SEXP xtx_c_patterns_new(void)
{
    SEXP ptr = PROTECT(R_MakeExternalPtr(NULL, install("xtx_patterns"), R_NilValue));
    R_RegisterCFinalizerEx(ptr, patterns_finalize, TRUE);
    UNPROTECT(1);
    return ptr;
}

SEXP xtx_c_patterns_free(SEXP ptr)
{
    if (patterns_ptr(ptr)) patterns_finalize(ptr);
    return R_NilValue;
}

SEXP xtx_c_patterns_add(SEXP ptr, SEXP setup, SEXP vars, SEXP keys, SEXP sums,
                        SEXP limit, SEXP bytes, SEXP moments)
{
    xtx_patterns *a = patterns_ptr(ptr);
    int dense = isNull(setup);
    SEXP v = PROTECT(dense ? vars : xtx_vars(setup, vars));
    int n = dense ? nrows(v) : nrows(VECTOR_ELT(vars, 0));
    int width = dense ? ncols(v) : design_nkeys(setup, v);
    int nk = length(keys), ns = length(sums);
    if (width >= INT_MAX - nk || ns >= INT_MAX - nk - width)
        error("too many pattern columns");
    keycols K = {0, 0, (const int **)R_alloc(width+1, sizeof(int *)),
                        (const double **)R_alloc(width+nk+1, sizeof(double *))};
    if (dense) {
        const double *X = REAL_RO(v);
        for (int j = 0; j < width; j++) add_dbl(&K, X+(R_xlen_t)j*n);
    } else design_keys(&K, setup, v, n);
    const double **values = (const double **) R_alloc(ns+1, sizeof(double *));
    for (int j = 0; j < nk+ns; j++) {
        SEXP col = j < nk ? VECTOR_ELT(keys,j) : VECTOR_ELT(sums,j-nk);
        if (XLENGTH(col) != n) error("invalid pattern column length");
        if (j < nk) add_dbl(&K, REAL_RO(col));
        else values[j-nk] = REAL_RO(col);
    }
    const int *indices = NULL;
    if (!isNull(moments)) {
        if (XLENGTH(moments)!=2 || ns >= INT_MAX - nk - width - 2)
            error("invalid moments");
        indices = INTEGER_RO(moments);
        ns += 2;
    }
    if (!a) {
        double budget = isNull(bytes) ? XTX_RED_MAX_BYTES : asReal(bytes);
        int cap = asInteger(limit);
        if (!(budget > 0) || cap < 0) error("invalid pattern limits");
        a = xtx_patterns_new(K.nint,K.ndbl,ns,cap,budget);
        R_SetExternalPtrAddr(ptr,a);
    }
    int old = xtx_patterns_size(a);
    if (!xtx_patterns_add(a,K.nint,K.ic,K.ndbl,K.dc,ns,values,n,indices)) {
        patterns_finalize(ptr);
        UNPROTECT(1);
        return R_NilValue;
    }
    SEXP first = PROTECT(allocVector(INTSXP,xtx_patterns_size(a)-old));
    xtx_patterns_first(a,old,INTEGER(first));
    UNPROTECT(2);
    return first;
}

SEXP xtx_c_patterns_totals(SEXP ptr, SEXP ns_)
{
    xtx_patterns *a = patterns_ptr(ptr);
    int ns = asInteger(ns_);
    if (!a || ns < 0 || ns == INT_MAX) error("invalid pattern totals");
    SEXP out = PROTECT(allocMatrix(REALSXP,xtx_patterns_size(a),ns+1));
    xtx_patterns_totals(a,ns,REAL(out));
    UNPROTECT(1);
    return out;
}
