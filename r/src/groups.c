/*
 *  xtx: groups of identical rows.
 *
 *  Two rows of a design (or Jacobian) give the same row-wise results when
 *  every input the row's entries depend on has the same bits: the codes of
 *  the factors and the values of the numeric variables used by the terms,
 *  and the per-row scales.  xtx_row_groups() gathers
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
    int *levels;
    const int **ic;       /* integer key columns */
    const double **dc;    /* double key columns */
} keycols;

static void add_dbl(keycols *K, const double *x) { K->dc[K->ndbl++] = x; }

/* The key columns of a design: those of the variables of its terms. */
static void design_keys(keycols *K, const xtx_design *D, SEXP variable)
{
    for (int i = 0; i < D->nvar; i++) {
	SEXP v = VECTOR_ELT(variable, i);
	if (!D->used[i]) continue;
	if (D->nlevs[i] > 0) {
	    if (K->levels) K->levels[K->nint] = D->nlevs[i];
	    K->ic[K->nint++] = INTEGER_RO(v);
	}
	else for (int j = 0; j < D->columns[i]; j++) add_dbl(K, REAL_RO(v) + (R_xlen_t) j * D->n);
    }
}

static int design_nkeys(const xtx_design *D)
{
    int total = 0;
    for (int i = 0; i < D->nvar; i++)
	if (D->used[i]) total += D->nlevs[i] > 0 ? 1 : D->columns[i];
    return total;
}

static SEXP group_keys(keycols K, int n)
{
    SEXP map = PROTECT(allocVector(INTSXP, n));
    int *ids = INTEGER(map), *first;
    /* Missing or zero-based codes still group by their exact bits. */
    R_xlen_t U = -2;
    if (n && K.nint && !K.ndbl) {
        xtx_partition *axes = (xtx_partition *) R_alloc(K.nint,sizeof(*axes));
        for (int j = 0; j < K.nint; j++) axes[j] = xtx_group_membership(K.ic[j],n,K.levels[j],0);
        U = xtx_code_groups(K.nint,axes,n,n,&ids,&first,NULL);
    }
    if (U == -2) U = xtx_group_rows(K.nint, K.ic, K.ndbl, K.dc, n, n, ids, &first);
    SEXP fst = PROTECT(allocVector(INTSXP, U));
    if (U > 0) memcpy(INTEGER(fst), first, sizeof(int) * (size_t) U);
    SEXP out = PROTECT(allocVector(VECSXP, 2));
    SET_VECTOR_ELT(out, 0, map);
    SET_VECTOR_ELT(out, 1, fst);
    UNPROTECT(3);
    return out;
}

/* .Call(C_xtx_row_groups, x), x one or two designs with their scales
   (xtx_combine()). The search is in the core (xtx_group_rows()). */
SEXP xtx_row_groups(SEXP x)
{
    xtx_design D[2];
    SEXP variable = PROTECT(allocVector(VECSXP, 2));
    SEXP parts[] = {xtx_field(x, "design"), xtx_field(x, "design2")};
    int two = !isNull(parts[1]);
    int64_t cap = 0;
    for (int k = 0; k <= two; k++) {
        xtx_read_design(D + k, parts[k]);
        SET_VECTOR_ELT(variable, k, xtx_design_vars(D + k));
        cap += design_nkeys(D + k);
    }
    int n = D[0].n;
    if (two && D[1].n != n) error("internal error: designs of different sizes");
    /* Intermediates round separately, so every input scale belongs
       to the key, even if a collapsed product would be constant. */
    xtx_scales scales[] = {
        xtx_scale_operands(xtx_field(x, "scale"), n),
        xtx_scale_operands(xtx_field(x, "scale2"), n),
        xtx_scale_operands(xtx_field(x, "outer"), n)
    };
    for (int k = 0; k < 3; k++) cap += scales[k].count;
    if (cap > INT_MAX) error("Too many grouping columns.");
    keycols K;
    K.nint = K.ndbl = 0;
    K.levels = (int *) R_alloc(cap, sizeof(int));
    K.ic = (const int **) R_alloc(cap, sizeof(int *));
    K.dc = (const double **) R_alloc(cap, sizeof(double *));
    for (int k = 0; k <= two; k++) design_keys(&K, D + k, VECTOR_ELT(variable, k));
    for (int k = 0; k < 3; k++)
        for (int j = 0; j < scales[k].count; j++)
            if (scales[k].items[j].n > 1) add_dbl(&K, scales[k].items[j].v);

    SEXP out = group_keys(K, n);
    UNPROTECT(1);
    return out;
}

/* Refine cached row ids by another partition, or renumber a subset. */
SEXP xtx_regroup(SEXP a, SEXP b, SEXP levels)
{
    int k = isNull(b) ? 1 : 2;
    if (TYPEOF(a) != INTSXP || (k == 2 && (TYPEOF(b) != INTSXP || XLENGTH(a) != XLENGTH(b))) ||
	TYPEOF(levels) != INTSXP || XLENGTH(levels) != k)
	error("invalid row group codes");
    const int *codes[] = {INTEGER_RO(a), k == 2 ? INTEGER_RO(b) : NULL};
    keycols K = {k, 0, INTEGER(levels), codes, NULL};
    return group_keys(K, LENGTH(a));
}

/* .Call(C_xtx_distinct_rows, x, limit)
   The number of distinct rows (by their bits) of a numeric vector or
   matrix x, by the search of xtx_row_groups() on its columns alone, or -1
   as soon as more than `limit` are seen. An integer x counts as the
   doubles the kernels read (xtx_design_vars()). */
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

/* x: a plain design, or a double matrix. */
SEXP xtx_c_patterns_add(SEXP ptr, SEXP x, SEXP keys, SEXP sums,
                        SEXP limit, SEXP bytes, SEXP moments)
{
    xtx_patterns *a = patterns_ptr(ptr);
    int dense = isReal(x) && isMatrix(x);
    xtx_design D;
    if (!dense) xtx_read_design(&D, x);
    SEXP v = PROTECT(dense ? x : xtx_design_vars(&D));
    int n = dense ? nrows(v) : D.n;
    int width = dense ? ncols(v) : design_nkeys(&D);
    int nk = length(keys), ns = length(sums);
    if (width >= INT_MAX - nk || ns >= INT_MAX - nk - width)
        error("too many pattern columns");
    keycols K = {0, 0, NULL, (const int **)R_alloc(width+1, sizeof(int *)),
                        (const double **)R_alloc(width+nk+1, sizeof(double *))};
    if (dense) {
        const double *X = REAL_RO(v);
        for (int j = 0; j < width; j++) add_dbl(&K, X+(R_xlen_t)j*n);
    } else design_keys(&K, &D, v);
    const double **values = (const double **) R_alloc(ns+1, sizeof(double *));
    for (int j = 0; j < nk+ns; j++) {
        SEXP col = j < nk ? VECTOR_ELT(keys,j) : VECTOR_ELT(sums,j-nk);
        if (!isReal(col) || XLENGTH(col) != n) error("invalid pattern column length");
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
