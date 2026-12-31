/* Kernels in memory that replace several R vector operations, and the
   n-length temporaries between them, by one pass that allocates only its
   result (Kata design.matrix#bg3b).  Results are those of the R code. */

#include <R.h>
#include <Rinternals.h>
#include <math.h>
#include <string.h>
#include "xtx.h"

/* xtx_c_ifelse() in memory: `no` (recycled) with `yes` (recycled) where test
   is TRUE and NA where test is NA.  test logical; yes, no doubles. */
SEXP xtx_ifelse(SEXP test_, SEXP yes_, SEXP no_)
{
    R_xlen_t n = XLENGTH(test_), ny = XLENGTH(yes_), nn = XLENGTH(no_);
    const int *t = LOGICAL_RO(test_);
    const double *y = REAL_RO(yes_), *no = REAL_RO(no_);
    SEXP out = PROTECT(allocVector(REALSXP, n));
    double *o = REAL(out);
    if (n > 0 && (ny == 0 || nn == 0)) error("internal error: empty `yes` or `no`");
    for (R_xlen_t i = 0; i < n; i++) {
	int ti = t[i];
	if (ti == NA_LOGICAL) o[i] = NA_REAL;
	else if (ti) o[i] = ny == 1 ? y[0] : y[i % ny];
	else o[i] = nn == 1 ? no[0] : no[i % nn];
    }
    UNPROTECT(1);
    return out;
}

/* xtx_c_notnan() in memory: TRUE where x is present, FALSE where it is NA
   or NaN (as !is.na(x) gives). */
SEXP xtx_notnan(SEXP x_)
{
    R_xlen_t n = XLENGTH(x_);
    SEXP out = PROTECT(allocVector(LGLSXP, n));
    int *o = LOGICAL(out);
    if (TYPEOF(x_) == REALSXP) {
	const double *x = REAL_RO(x_);
	for (R_xlen_t i = 0; i < n; i++) o[i] = !ISNAN(x[i]);
    } else if (TYPEOF(x_) == INTSXP || TYPEOF(x_) == LGLSXP) {
	const int *x = TYPEOF(x_) == INTSXP ? INTEGER_RO(x_) : LOGICAL_RO(x_);
	for (R_xlen_t i = 0; i < n; i++) o[i] = x[i] != NA_INTEGER;
    } else {
	error("internal error: xtx_notnan() of a non-numeric vector");
    }
    UNPROTECT(1);
    return out;
}

/* The variables of a design with ALTREP numeric vectors replaced by plain
   copies (same values and attributes).  stats sets the contrasts of a
   factor on a column shared with the model frame, which makes it a
   wrapper; the kernels take writable pointers to the variables, and R
   then copies a wrapper's data at every call.  One copy here instead. */
/* A design records the columns it has materialized. Detach borrowed
   columns only for a binding, never just to construct an ordinary design.
   A replacement inherits ownership only for identical column objects. */
SEXP xtx_unwrap_vars(SEXP vars, SEXP prior, SEXP scans)
{
    if (TYPEOF(vars) != VECSXP) return vars;
    R_xlen_t nv = XLENGTH(vars);
    int detach = !isNull(scans);
    SEXP source = R_NilValue, numeric = R_NilValue;
    if (TYPEOF(scans) == VECSXP && XLENGTH(scans) >= 3) {
        source = VECTOR_ELT(scans,0);
        numeric = VECTOR_ELT(scans,2);
    }
    SEXP owned = PROTECT(allocVector(VECSXP, nv));
    PROTECT_INDEX idx;
    SEXP out = vars;
    PROTECT_WITH_INDEX(out, &idx);
    for (R_xlen_t j = 0; j < nv; j++) {
	SEXP v = VECTOR_ELT(vars, j);
	int t = TYPEOF(v);
	if (t != INTSXP && t != REALSXP && t != LGLSXP) continue;
        if (TYPEOF(prior) == VECSXP && j < XLENGTH(prior) && VECTOR_ELT(prior,j) == v) {
            /* A validated integer predictor already has a private
               double representation. Reuse only that exact conversion. */
            if (TYPEOF(source) == VECSXP && TYPEOF(numeric) == VECSXP &&
                j < XLENGTH(source) && j < XLENGTH(numeric) && VECTOR_ELT(source,j) == v &&
                VECTOR_ELT(numeric,j) != v) {
                if (out == vars) REPROTECT(out = shallow_duplicate(vars), idx);
                v = VECTOR_ELT(numeric,j);
                SET_VECTOR_ELT(out,j,v);
            }
            SET_VECTOR_ELT(owned,j,v);
            continue;
        }
        if (!detach && !ALTREP(v)) continue;
	if (out == vars) {
	    REPROTECT(out = shallow_duplicate(vars), idx);
	}
	R_xlen_t n = XLENGTH(v);
	SEXP c = PROTECT(allocVector(t, n));
	size_t sz = t == REALSXP ? sizeof(double) : sizeof(int);
	void *dst = t == REALSXP ? (void *) REAL(c) : (t == INTSXP ? (void *) INTEGER(c) : (void *) LOGICAL(c));
	if (n > 0) memcpy(dst, DATAPTR_RO(v), sz * (size_t) n);
	DUPLICATE_ATTRIB(c, v);
	SET_VECTOR_ELT(out, j, c);
        SET_VECTOR_ELT(owned,j,c);
        UNPROTECT(1);
    }
    SEXP res = PROTECT(allocVector(VECSXP,2));
    SET_VECTOR_ELT(res,0,out);
    SET_VECTOR_ELT(res,1,owned);
    UNPROTECT(3);
    return res;
}

/* Does factor x (integer codes, L levels) leave a level unused, as
   length(unique(x[!is.na(x)])) < length(levels(x)) tells?  NA when a code
   is out of range (then the R code decides). */
SEXP xtx_levels_unused(SEXP x_, SEXP L_)
{
    R_xlen_t n = XLENGTH(x_);
    int L = asInteger(L_);
    const int *x = INTEGER_RO(x_);
    if (L == NA_INTEGER || L < 0) return ScalarLogical(NA_LOGICAL);
    char *seen = (char *) R_alloc((size_t) L + 1, 1);
    memset(seen, 0, (size_t) L + 1);
    int distinct = 0;
    for (R_xlen_t i = 0; i < n; i++) {
	int c = x[i];
	if (c == NA_INTEGER) continue;
	if (c < 1 || c > L) return ScalarLogical(NA_LOGICAL);
	if (!seen[c]) { seen[c] = 1; distinct++; }
    }
    return ScalarLogical(distinct < L);
}
