/*
 *  xtx: kernels for groupings and grouped sums (R/primitives.R,
 *  R/primitives_lookup.R, R/groups_public.R), on which fits with fixed
 *  effects are built (package xtx.fit).
 *
 *  xtx_fe_gsum():       group sums of the columns of a matrix (codes 1..G);
 *  xtx_fe_crosstabs():  weighted crosstabs of a code vector with others, as
 *                      the compressed rows of G_a x G_b sparse matrices
 *                      with sorted, unique column indices;
 *  xtx_fe_struct_gsum(): grouped sums of the design's structured moments
 *                      and of the weights, for every grouping at once, in
 *                      one pass;
 *  xtx_c_key_groups(), xtx_c_key_match(): the groups of the rows from the
 *                      values of a key (the core's keys.c).
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <limits.h>
#include <stdint.h>
#include <R.h>
#include <Rinternals.h>
#include <Rversion.h>
#include "xtx.h"
#include "structured.h"

/* ATTRIB() is not part of the API from R 4.6 (not declared on macOS and
   Windows); ANY_ATTRIB(), its replacement, exists from R 4.5.0. */
#if R_VERSION < R_Version(4, 5, 0)
#define ANY_ATTRIB(x) (ATTRIB(x) != R_NilValue)
#endif

/* The kernels that index by code (accumulators, ranks, markers) check
   the codes first: an integer vector with every value in 1..G (no NA).
   The loops are in the core (groups.c); the functions here unpack the
   R objects, check their shapes and allocate the results. */
void xtx_check_codes(SEXP codes_, int G)
{
    if (TYPEOF(codes_) != INTSXP) error("internal error: codes must be integer");
    xtx_codes_check(INTEGER_RO(codes_), XLENGTH(codes_), G);
}

SEXP xtx_fe_gsum(SEXP codes_, SEXP G_, SEXP W, SEXP nthreads_)
{
    R_xlen_t n = XLENGTH(codes_);
    int G = asInteger(G_), k = ncols(W);
    if (nrows(W) != n) error("non-conformable arguments");
    if (TYPEOF(codes_) != INTSXP) error("internal error: codes must be integer");
    SEXP out = PROTECT(allocMatrix(REALSXP, G, k));
    xtx_group_sum(INTEGER_RO(codes_), n, G, k, REAL_RO(W), 0, asInteger(nthreads_), REAL(out));
    UNPROTECT(1);
    return out;
}

/* Weighted crosstabs of a with each of b_1, ..., b_K: for each k,
   list(p, j, x), see xtx_crosstab_begin() in the core. */
SEXP xtx_fe_crosstabs(SEXP a_, SEXP bs_, SEXP w_, SEXP Ga_, SEXP Gb_, SEXP nthreads_)
{
    R_xlen_t n = XLENGTH(a_);
    int Ga = asInteger(Ga_), K = LENGTH(bs_);
    const int *Gb = INTEGER(Gb_);
    const double *w = isNull(w_) ? NULL : REAL_RO(w_);
    if (w && XLENGTH(w_) != n) error("internal error: one weight per row");
    if (LENGTH(Gb_) != K) error("internal error: one G per code vector");
    if (TYPEOF(a_) != INTSXP) error("internal error: codes must be integer");
    const int **b = (const int **) R_alloc(K > 0 ? K : 1, sizeof(int *));
    for (int k = 0; k < K; k++) {
	if (XLENGTH(VECTOR_ELT(bs_, k)) != n) error("internal error: one code per row");
	if (TYPEOF(VECTOR_ELT(bs_, k)) != INTSXP) error("internal error: codes must be integer");
	b[k] = INTEGER(VECTOR_ELT(bs_, k));
    }
    xtx_crosstab *P = xtx_crosstab_begin(INTEGER_RO(a_), n, Ga, K, b, Gb, asInteger(nthreads_));
    SEXP out = PROTECT(allocVector(VECSXP, K));
    for (int k = 0; k < K; k++) {
	SEXP pk = PROTECT(allocVector(INTSXP, (R_xlen_t) Ga + 1));
	xtx_len nnz = xtx_crosstab_count(P, k, INTEGER(pk));
	SEXP jk = PROTECT(allocVector(INTSXP, nnz));
	SEXP xk = PROTECT(allocVector(REALSXP, nnz));
	xtx_crosstab_fill(P, k, w, INTEGER(pk), INTEGER(jk), REAL(xk));
	SEXP ok = SET_VECTOR_ELT(out, k, allocVector(VECSXP, 3));
	SET_VECTOR_ELT(ok, 0, pk);
	SET_VECTOR_ELT(ok, 1, jk);
	SET_VECTOR_ELT(ok, 2, xk);
	UNPROTECT(3);
    }
    UNPROTECT(1);
    return out;
}

/* .Call(C_xtx_codes_valid, codes, G, na_ok): are the integer codes all in
   1..G (NA allowed when na_ok)? One branch-free pass, for the checks of
   groupings in R (range() and anyNA() take several passes). */
SEXP xtx_codes_valid(SEXP codes_, SEXP G_, SEXP na_ok_)
{
    if (TYPEOF(codes_) != INTSXP) return ScalarLogical(0);
    return ScalarLogical(xtx_codes_in_range(INTEGER_RO(codes_), XLENGTH(codes_), asInteger(G_), asLogical(na_ok_) == TRUE));
}

/* Is code b nested in code a (each level of b in one level of a)? */
SEXP xtx_fe_nested(SEXP a_, SEXP b_, SEXP Gb_)
{
    R_xlen_t n = XLENGTH(a_);
    if (XLENGTH(b_) != n) error("internal error: one code per row");
    if (TYPEOF(b_) != INTSXP) error("internal error: codes must be integer");
    return ScalarLogical(xtx_group_nested(INTEGER(a_), INTEGER(b_), n, asInteger(Gb_)));
}

/* values[codes], NA for codes out of 1..length(values) or NA. */
SEXP xtx_fe_lookup(SEXP values_, SEXP codes_)
{
    /* values: a vector, or a G x K matrix (then an n x K matrix) */
    int mat = isMatrix(values_);
    R_xlen_t n = XLENGTH(codes_), G = mat ? nrows(values_) : XLENGTH(values_);
    int K = mat ? ncols(values_) : 1;
    SEXP out = PROTECT(mat ? allocMatrix(REALSXP, n, K) : allocVector(REALSXP, n));
    xtx_group_lookup(REAL_RO(values_), G, K, INTEGER_RO(codes_), n, NA_REAL, REAL(out));
    UNPROTECT(1);
    return out;
}

/* Structured grouped sums (the kernel is xtx_core_struct_gsum(),
   core/gsum.c): one Q x G matrix per code vector. */
SEXP xtx_fe_struct_gsum(SEXP setup, SEXP vars, SEXP w_, SEXP codes_, SEXP G_, SEXP nthreads_)
{
    sctx S;
    PROTECT(build_sctx(&S, setup, vars));
    R_xlen_t n = S.n;
    int nk = LENGTH(codes_);
    if (LENGTH(G_) != nk) error("internal error: one G per code vector");
    const int *G = INTEGER(G_);
    const double *w = isNull(w_) ? NULL : REAL_RO(w_);
    if (w && XLENGTH(w_) != n) error("internal error: one weight per row");
    int Q = xtx_core_gsum_rows(&S);
    const int **codes = (const int **) R_alloc(nk > 0 ? nk : 1, sizeof(int *));
    for (int k = 0; k < nk; k++) {
	SEXP ck = VECTOR_ELT(codes_, k);
	if (XLENGTH(ck) != n) error("internal error: one code per row");
	xtx_check_codes(ck, G[k]);
	codes[k] = INTEGER(ck);
    }
    SEXP out = PROTECT(allocVector(VECSXP, nk));
    double **mats = (double **) R_alloc(nk > 0 ? nk : 1, sizeof(double *));
    for (int k = 0; k < nk; k++) {
	SEXP m = SET_VECTOR_ELT(out, k, allocMatrix(REALSXP, Q, G[k]));
	mats[k] = REAL(m);
	xtx_clear_output(mats[k], (xtx_len) Q * G[k]);
    }
    xtx_core_struct_gsum(&S, nk, codes, G, w, asInteger(nthreads_), mats);
    UNPROTECT(2);
    return out;
}

/* Equal strings are the same CHARSXP when they are in the same encoding, and
   the core reads UTF-8: key_translate is set when that is not so. */
static int key_translate, key_marks;

static const char *key_text(const void *s_)
{
    SEXP s = (SEXP) s_;
    const char *c = CHAR(s), *b = c;
    cetype_t ce = getCharCE(s);
    while (*b && (unsigned char) *b < 128) b++;
    if (*b && ce != CE_BYTES) {
	key_marks |= ce == CE_UTF8 ? 1 : 2;
	/* (a string of the session is UTF-8, without the mark, in most locales) */
	if (key_marks == 3 || (ce != CE_UTF8 && translateCharUTF8(s) != c)) key_translate = 1;
    }
    return c;
}

/* A list of key variables for the core (xtx_key): factors as codes,
   integers and logical values, doubles and strings. */

static const xtx_key *key_variables(SEXP key, R_xlen_t *n)
{
    int K = TYPEOF(key) == VECSXP ? LENGTH(key) : 0;
    if (K < 1) error("internal error: a key is a list of variables");
    xtx_key *k = (xtx_key *) R_alloc(K, sizeof(xtx_key));
    *n = XLENGTH(VECTOR_ELT(key, 0));
    for (int j = 0; j < K; j++) {
	SEXP v = VECTOR_ELT(key, j);
	if (XLENGTH(v) != *n) error("internal error: key variables of different lengths");
	xtx_key kj = {XTX_KEY_INT, NULL, 1, 0, NULL, key_text};
	switch (TYPEOF(v)) {
	case INTSXP:
	    if (isFactor(v)) {
		kj.kind = XTX_KEY_CODES;
		kj.G = nlevels(v);
	    }
	    kj.x = INTEGER_RO(v);
	    break;
	case LGLSXP: kj.x = LOGICAL_RO(v); break;
	case REALSXP: kj.kind = XTX_KEY_DOUBLE; kj.x = REAL_RO(v); break;
	case STRSXP: kj.kind = XTX_KEY_TEXT; kj.x = STRING_PTR_RO(v); kj.missing = NA_STRING; break;
	default: error("internal error: a key variable of type %s", type2char(TYPEOF(v)));
	}
	k[j] = kj;
    }
    return k;
}

/* .Call(C_xtx_key_groups, key): the groups of the rows, list(codes, G,
   levels, n), with the values of each variable in each group and its number
   of rows; or the number of the first variable with a missing value, or NULL
   when the strings must be translated to UTF-8 first. */
SEXP xtx_c_key_groups(SEXP key)
{
    R_xlen_t n;
    const xtx_key *k = key_variables(key, &n);
    int K = LENGTH(key);
    SEXP codes = PROTECT(allocVector(INTSXP, n));
    xtx_groups g;
    key_translate = key_marks = 0;
    int missing = xtx_key_groups(K, k, n, INTEGER(codes), &g);
    if (missing || key_translate) {
	UNPROTECT(1);
	return missing ? ScalarInteger(missing) : R_NilValue;
    }
    SEXP out = PROTECT(allocVector(VECSXP, 4)), names = PROTECT(allocVector(STRSXP, 4));
    const char *nms[] = {"codes", "G", "levels", "n"};
    for (int i = 0; i < 4; i++) SET_STRING_ELT(names, i, mkChar(nms[i]));
    setAttrib(out, R_NamesSymbol, names);
    /* An integer variable that is its own codes is shared, not copied: codes
       are never modified in place. */
    if (g.same) {
	SEXP v = VECTOR_ELT(key, 0);
	if (TYPEOF(v) == INTSXP && !ANY_ATTRIB(v)) SET_VECTOR_ELT(out, 0, v);
	else memcpy(INTEGER(codes), k[0].x, sizeof(int) * (size_t) n);
    }
    if (VECTOR_ELT(out, 0) == R_NilValue) SET_VECTOR_ELT(out, 0, codes);
    SET_VECTOR_ELT(out, 1, ScalarInteger(g.G));
    SEXP levels = SET_VECTOR_ELT(out, 2, allocVector(VECSXP, K));
    setAttrib(levels, R_NamesSymbol, getAttrib(key, R_NamesSymbol));
    for (int j = 0; j < K; j++) {
	SEXP v = VECTOR_ELT(key, j);
	int text = k[j].kind == XTX_KEY_TEXT, dbl = k[j].kind == XTX_KEY_DOUBLE, factor = k[j].kind == XTX_KEY_CODES;
	SEXP lj = SET_VECTOR_ELT(levels, j, allocVector(text || factor ? STRSXP : dbl ? REALSXP : INTSXP, g.G));
	if (text) {
	    const xtx_len *row = (const xtx_len *) g.levels[j];
	    for (int l = 0; l < g.G; l++) SET_STRING_ELT(lj, l, STRING_ELT(v, row[l]));
	} else if (factor) {
	    SEXP of = PROTECT(getAttrib(v, R_LevelsSymbol));
	    const int *at = (const int *) g.levels[j];
	    for (int l = 0; l < g.G; l++) SET_STRING_ELT(lj, l, STRING_ELT(of, at[l] - 1));
	    UNPROTECT(1);
	} else if (dbl) {
	    memcpy(REAL(lj), g.levels[j], sizeof(double) * (size_t) g.G);
	} else {
	    memcpy(INTEGER(lj), g.levels[j], sizeof(int) * (size_t) g.G);
	}
    }
    SEXP counts = SET_VECTOR_ELT(out, 3, allocVector(INTSXP, g.G));
    memcpy(INTEGER(counts), g.counts, sizeof(int) * (size_t) g.G);
    UNPROTECT(3);
    return out;
}

/* .Call(C_xtx_key_match, key, levels): the group of each row among those
   whose values are `levels` (NA for none; strings in UTF-8), and whether a level is missing
   (1) or repeated (2). */
SEXP xtx_c_key_match(SEXP key, SEXP levels)
{
    R_xlen_t n, G;
    const xtx_key *k = key_variables(key, &n), *l = key_variables(levels, &G);
    if (LENGTH(key) != LENGTH(levels)) error("internal error: a key and levels of different lengths");
    if (G >= INT_MAX) error("too many groups");
    SEXP out = PROTECT(allocVector(VECSXP, 2));
    SEXP codes = SET_VECTOR_ELT(out, 0, allocVector(INTSXP, n));
    int problem = xtx_key_match(LENGTH(key), k, n, l, (int) G, NA_INTEGER, INTEGER(codes));
    SET_VECTOR_ELT(out, 1, ScalarInteger(problem));
    UNPROTECT(1);
    return out;
}
