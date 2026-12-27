/*
 *  xtx: kernels for groupings and grouped sums (R/primitives.R,
 *  R/primitives_lookup.R, R/groups_public.R), on which fits with fixed
 *  effects are built (package xtx.fit).
 *
 *  xtx_fe_gsum():       group sums of the columns of a matrix (codes 1..G);
 *  xtx_fe_crosstabs():  weighted crosstabs of a code vector with others, as
 *                      the compressed rows of G_a x G_b sparse matrices
 *                      with sorted, unique column indices;
 *  xtx_fe_struct_gsum(): grouped sums of the design's structured moments,
 *                      the weights and other columns, for every grouping
 *                      at once, and dense crosstabs of pairs of groupings,
 *                      in one pass;
 *  xtx_fe_code():       codes of a grouping variable and rows per level.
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

/* Refresh only the weighted moments of a prepared sparse Gram pattern.
   Each block stores one grouping (global, marginal or paired) and a list
   of distinct products of basis columns. No allocation per observation. */
SEXP xtx_pair_values(SEXP blocks, SEXP basis, SEXP weights, SEXP keys, SEXP size)
{
    if (TYPEOF(keys) != VECSXP || !length(keys)) error("Missing Gram factors");
    int n = length(VECTOR_ELT(keys, 0));
    double total = asReal(size);
    if (TYPEOF(blocks) != VECSXP || TYPEOF(basis) != VECSXP || n <= 0 ||
        !R_FINITE(total) || total < 1 || total > R_XLEN_T_MAX || total != floor(total))
        error("Invalid sparse Gram plan");
    if (!isNull(weights) && (!isReal(weights) || XLENGTH(weights) != n))
        error("Invalid Gram weights");
    const double *w = isNull(weights) ? NULL : REAL_RO(weights);
    int q = 1 + length(basis);
    const double **x = (const double **)R_alloc(q, sizeof(double *));
    for (int j = 1; j < q; j++) {
        SEXP col = VECTOR_ELT(basis, j - 1);
        if (!isReal(col) || XLENGTH(col) != n) error("Invalid Gram basis");
        x[j] = REAL_RO(col);
    }
    int width = 0;
    for (int k = 0; k < length(blocks); k++) {
        SEXP block = VECTOR_ELT(blocks, k);
        if (TYPEOF(block) != VECSXP || length(block) != 3) error("Invalid Gram block");
        int t = length(VECTOR_ELT(block, 2));
        if (t > width) width = t;
    }
    const double **u = (const double **)R_alloc(width, sizeof(double *));
    const double **v = (const double **)R_alloc(width, sizeof(double *));
    x[0] = NULL;
    R_xlen_t len = (R_xlen_t)total, pos = 0;
    SEXP out = PROTECT(allocVector(REALSXP, len));
    double *value = REAL(out);
    xtx_zero(value, len);
    for (int k = 0; k < length(blocks); k++) {
        R_CheckUserInterrupt();
        SEXP block = VECTOR_ELT(blocks, k);
        SEXP map = VECTOR_ELT(block, 0), tags = VECTOR_ELT(block, 2);
        int m = asInteger(VECTOR_ELT(block, 1)), t = length(tags);
        if (m <= 0 || TYPEOF(tags) != INTSXP || t <= 0 || t > (len - pos) / m)
            error("Invalid Gram block dimensions");
        const int *terms = INTEGER_RO(tags);
        for (int j = 0; j < t; j++) {
            if (terms[j] <= 0 || (terms[j] - 1) / q >= q) error("Invalid Gram coordinate");
            u[j] = x[(terms[j] - 1) % q];
            v[j] = x[(terms[j] - 1) / q];
        }
        const int *ids = NULL, *a = NULL, *b = NULL;
        int nx = 0, ny = 0;
        if (TYPEOF(map) == VECSXP) {
            if (length(map) != 1 && length(map) != 3) error("Invalid Gram lookup");
            int l = asInteger(VECTOR_ELT(map, 0));
            if (l < 1 || l > length(keys)) error("Invalid Gram factor");
            SEXP left = VECTOR_ELT(keys, l - 1);
            if (TYPEOF(left) != INTSXP || XLENGTH(left) != n) error("Invalid Gram codes");
            ids = INTEGER_RO(left);
            if (length(map) == 3) {
                int r = asInteger(VECTOR_ELT(map, 1));
                if (r < 1 || r > length(keys)) error("Invalid Gram factor");
                SEXP right = VECTOR_ELT(keys, r - 1), lookup = VECTOR_ELT(map, 2);
                nx = length(getAttrib(left, R_LevelsSymbol));
                ny = length(getAttrib(right, R_LevelsSymbol));
                if (TYPEOF(right) != INTSXP || TYPEOF(lookup) != INTSXP ||
                    XLENGTH(right) != n || (double)nx * ny != length(lookup))
                    error("Invalid Gram lookup");
                a = ids;
                b = INTEGER_RO(right);
                ids = INTEGER_RO(lookup);
            }
        } else if (!isNull(map)) {
            if (TYPEOF(map) != INTSXP || XLENGTH(map) != n) error("Invalid Gram map");
            ids = INTEGER_RO(map);
        }
        for (int i = 0; i < n; i++) {
            int key = i;
            if (a) {
                if (a[i] < 1 || a[i] > nx || b[i] < 1 || b[i] > ny) error("Invalid Gram code");
                key = a[i] - 1 + nx * (b[i] - 1);
            }
            int group = ids ? ids[key] : 1;
            if (group < 1 || group > m) error("Invalid Gram slot");
            double weight = w ? w[i] : 1;
            double *z = value + pos + group - 1;
            for (int j = 0; j < t; j++) {
                double r = v[j] ? weight * v[j][i] : weight;
                z[(R_xlen_t)j * m] += u[j] ? r * u[j][i] : r;
            }
        }
        pos += (R_xlen_t)m * t;
    }
    if (pos != len) error("Incomplete Gram plan");
    UNPROTECT(1);
    return out;
}

SEXP xtx_fe_gsum(SEXP codes_, SEXP G_, SEXP W, SEXP nthreads_)
{
    R_xlen_t n = XLENGTH(codes_);
    int G = asInteger(G_), k = ncols(W);
    if (nrows(W) != n) error("non-conformable arguments");
    if (TYPEOF(codes_) != INTSXP) error("internal error: codes must be integer");
    SEXP out = PROTECT(allocMatrix(REALSXP, G, k));
    xtx_group_sum(INTEGER_RO(codes_), n, G, k, REAL_RO(W), asInteger(nthreads_), REAL(out));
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

/* ------------------------------------------------------------------------
   Structured grouped sums (see R/absorb.R of xtx.fit, xf_fe_moments()).

   For each fixed effect k with codes c_k (1..G_k), a Q x G_k matrix whose
   column g holds, over the rows i with c_k(i) = g:
     row 0:                 sum w_i
     rows off_t + F + L_t u: sum w_i N_t(i)[u] over rows with F_t(i) = F
                            (term t of the design, its combined level F and
                            numeric product u; see structured.c), for every
                            term but the intercept (row 0 covers it);
     rows offY + j:         sum w_i Y_ij.
   One pass over the rows for all fixed effects: the Q sums of a row for
   effect k are contiguous, so that each row touches one or two cache lines
   per effect.  `terms = FALSE` skips the design (row 0 and Y only).

   In the same pass, crosstabs of pairs of fixed effects (`pairs`: NULL or
   a 2 x P integer matrix of 0-based indices (a, b)) accumulated densely:
   for each pair the sums of w over the rows of each (a, b) level pair, as
   the compressed columns (by a) list(p, i, x) of the G_b x G_a matrix
   (entries with no rows left out; w > 0, so every entry with rows is
   positive).  Each sum is over its rows in row order, as the sparse
   kernel (xtx_fe_crosstabs()) has them.

   On several threads: fixed row chunks (whole blocks of BLOCK rows), each
   with its own sums, added in chunk order (xtx_reduce_threads()); one
   thread is the single-threaded pass.  Returns the nk matrices, then the
   P crosstabs.
   ------------------------------------------------------------------------ */

/* (the kernel is xtx_core_struct_gsum(), core/gsum.c) */
SEXP xtx_fe_struct_gsum(SEXP setup, SEXP vars, SEXP w_, SEXP codes_, SEXP G_, SEXP Y_, SEXP terms_,
		       SEXP pairs_, SEXP nthreads_)
{
    sctx S;
    int use_terms = asLogical(terms_);
    if (use_terms) {
	PROTECT(build_sctx(&S, setup, vars));
    } else {
	PROTECT(R_NilValue);
	S.nt = 0;
	S.t = NULL;
	S.n = XLENGTH(VECTOR_ELT(codes_, 0));
    }
    R_xlen_t n = S.n;
    int nk = LENGTH(codes_);
    if (LENGTH(G_) != nk) error("internal error: one G per code vector");
    const int *G = INTEGER(G_);
    const double *w = isNull(w_) ? NULL : REAL_RO(w_);
    if (w && XLENGTH(w_) != n) error("internal error: one weight per row");
    int K = isNull(Y_) ? 0 : ncols(Y_);
    const double *Y = K ? REAL_RO(Y_) : NULL;
    if (K && nrows(Y_) != n) error("internal error: one row of Y per row");
    int np = isNull(pairs_) ? 0 : ncols(pairs_);
    const int *pr = np ? INTEGER(pairs_) : NULL;
    int Q = xtx_core_gsum_rows(&S) + K;
    const int **codes = (const int **) R_alloc(nk > 0 ? nk : 1, sizeof(int *));
    for (int k = 0; k < nk; k++) {
	SEXP ck = VECTOR_ELT(codes_, k);
	if (XLENGTH(ck) != n) error("internal error: one code per row");
	xtx_check_codes(ck, G[k]);
	codes[k] = INTEGER(ck);
    }
    int *pa = (int *) R_alloc(np > 0 ? np : 1, sizeof(int)), *pb = (int *) R_alloc(np > 0 ? np : 1, sizeof(int));
    for (int q = 0; q < np; q++) {
	pa[q] = pr[2 * q];
	pb[q] = pr[2 * q + 1];
	if (pa[q] < 0 || pa[q] >= nk || pb[q] < 0 || pb[q] >= nk) error("internal error: pairs");
    }
    SEXP out = PROTECT(allocVector(VECSXP, nk + np));
    double **mats = (double **) R_alloc(nk > 0 ? nk : 1, sizeof(double *));
    for (int k = 0; k < nk; k++) {
	SEXP m = SET_VECTOR_ELT(out, k, allocMatrix(REALSXP, Q, G[k]));
	mats[k] = REAL(m);
	xtx_clear_output(mats[k], (xtx_len) Q * G[k]);
    }
    double **cross = (double **) R_alloc(np > 0 ? np : 1, sizeof(double *));
    for (int q = 0; q < np; q++) {
	size_t len = (size_t) G[pa[q]] * G[pb[q]];
	cross[q] = (double *) R_alloc(len > 0 ? len : 1, sizeof(double));
	xtx_clear_output(cross[q], (xtx_len) len);
    }
    xtx_core_struct_gsum(&S, nk, codes, G, w, Y, K, np, pa, pb, asInteger(nthreads_), mats, cross);
    /* the dense crosstabs, compressed */
    for (int q = 0; q < np; q++) {
	int Ga = G[pa[q]], Gb = G[pb[q]];
	const double *d = cross[q];
	R_xlen_t nnz = 0, tot = (R_xlen_t) Ga * Gb;
	for (R_xlen_t e = 0; e < tot; e++) nnz += d[e] != 0.0;
	if (nnz > INT_MAX) error("the crosstab has too many entries");
	SEXP pk = PROTECT(allocVector(INTSXP, (R_xlen_t) Ga + 1));
	SEXP ik = PROTECT(allocVector(INTSXP, nnz));
	SEXP xk = PROTECT(allocVector(REALSXP, nnz));
	int *pp = INTEGER(pk), *ii = INTEGER(ik);
	double *xx = REAL(xk);
	R_xlen_t e = 0;
	pp[0] = 0;
	for (int g = 0; g < Ga; g++) {
	    const double *dg = d + (size_t) g * Gb;
	    for (int h = 0; h < Gb; h++)
		if (dg[h] != 0.0) { ii[e] = h; xx[e++] = dg[h]; }
	    pp[g + 1] = (int) e;
	}
	SEXP ok = SET_VECTOR_ELT(out, nk + q, allocVector(VECSXP, 3));
	SET_VECTOR_ELT(ok, 0, pk);
	SET_VECTOR_ELT(ok, 1, ik);
	SET_VECTOR_ELT(ok, 2, xk);
	UNPROTECT(3);
    }
    UNPROTECT(2);
    return out;
}

/* Codes of the values of an FE variable (no missing values), and the rows
   per level (for the removal of singletons), in one pass over the rows
   (the loops are in the core, groups.c):

   xtx_fe_code(v, maxrange): v integer, logical or double.  When v is
   integer valued with a range below maxrange, by direct indexing: codes
   1..G in increasing order of the values; returns list(codes, G, values,
   counts).  Otherwise, and for character vectors, by hashing:
   codes in order of first appearance; returns list(codes, G, values,
   counts, FALSE), the values in order of first appearance, which the
   caller sorts and passes to xtx_fe_recode().  NULL for a vector with
   missing values or of another type.  Doubles are equal when ==
   (0 and -0), as for unique() and match(); strings by their cached
   CHARSXP (the caller checks that the values are unique as strings,
   which they are unless the same string comes in two encodings).

   xtx_fe_recode(codes, rank): rank[codes], in place on a fresh copy. */

static SEXP fe_code_hash(SEXP v)
{
    R_xlen_t n = XLENGTH(v);
    int str = TYPEOF(v) == STRSXP, isi = TYPEOF(v) == INTSXP || TYPEOF(v) == LGLSXP;
    const void *x = str ? (const void *) STRING_PTR_RO(v)
	: isi ? (const void *) INTEGER_RO(v) : (const void *) REAL_RO(v);
    SEXP codes = PROTECT(allocVector(INTSXP, n));
    xtx_len *first;
    int *cnt;
    int G = xtx_code_hash(str ? XTX_KIND_PTR : isi ? XTX_KIND_INT : XTX_KIND_DOUBLE, x, n,
			  (const void *) NA_STRING, INTEGER(codes), &first, &cnt);
    if (G < 0) {
	UNPROTECT(1);
	return R_NilValue;
    }
    SEXP vals = PROTECT(allocVector(str ? STRSXP : isi ? INTSXP : REALSXP, G));
    SEXP counts = PROTECT(allocVector(INTSXP, G));
    for (int g = 0; g < G; g++) {
	if (str) SET_STRING_ELT(vals, g, STRING_ELT(v, first[g]));
	else if (isi) INTEGER(vals)[g] = INTEGER_RO(v)[first[g]];
	else REAL(vals)[g] = REAL_RO(v)[first[g]];
	INTEGER(counts)[g] = cnt[g];
    }
    SEXP out = PROTECT(allocVector(VECSXP, 5));
    SET_VECTOR_ELT(out, 0, codes);
    SET_VECTOR_ELT(out, 1, ScalarInteger(G));
    SET_VECTOR_ELT(out, 2, vals);
    SET_VECTOR_ELT(out, 3, counts);
    SET_VECTOR_ELT(out, 4, ScalarLogical(0));
    UNPROTECT(4);
    return out;
}

SEXP xtx_fe_code(SEXP v, SEXP maxrange_)
{
    R_xlen_t n = XLENGTH(v);
    double maxrange = asReal(maxrange_);
    if (n == 0) return R_NilValue;
    if (TYPEOF(v) == STRSXP) return fe_code_hash(v);
    int isint = TYPEOF(v) == INTSXP || TYPEOF(v) == LGLSXP;
    if (!isint && TYPEOF(v) != REALSXP) return R_NilValue;
    int kind = isint ? XTX_KIND_INT : XTX_KIND_DOUBLE;
    const void *x = isint ? (const void *) INTEGER_RO(v) : (const void *) REAL_RO(v);
    double lo = 0;
    int R = 0;
    int mode = xtx_code_scan(kind, x, n, maxrange, &lo, &R);
    if (mode == 0) return R_NilValue;
    if (mode == 2) return fe_code_hash(v);
    int *map = (int *) R_alloc((size_t) R, sizeof(int));
    int G = xtx_code_direct_count(kind, x, n, lo, R, map);
    SEXP vals = PROTECT(allocVector(TYPEOF(v) == REALSXP ? REALSXP : INTSXP, G));
    SEXP counts = PROTECT(allocVector(INTSXP, G));
    xtx_code_direct_levels(kind, lo, R, map, INTEGER(counts),
			   TYPEOF(v) == REALSXP ? (void *) REAL(vals) : (void *) INTEGER(vals));
    /* The input already is the code vector for a dense range from 1: it is
       returned as the codes, shared with the caller's data, so the codes
       must never be modified in place (xtx_fe_recode() copies). */
    int reuse = G == R && lo == 1 && TYPEOF(v) == INTSXP && !ANY_ATTRIB(v);
    SEXP codes = PROTECT(reuse ? v : allocVector(INTSXP, n));
    if (!reuse) xtx_code_direct_fill(kind, x, n, lo, R, G, map, INTEGER(codes));
    SEXP out = PROTECT(allocVector(VECSXP, 4));
    SET_VECTOR_ELT(out, 0, codes);
    SET_VECTOR_ELT(out, 1, ScalarInteger(G));
    SET_VECTOR_ELT(out, 2, vals);
    SET_VECTOR_ELT(out, 3, counts);
    UNPROTECT(4);
    return out;
}

SEXP xtx_fe_recode(SEXP codes_, SEXP rank_)
{
    R_xlen_t n = XLENGTH(codes_);
    if (TYPEOF(codes_) != INTSXP) error("internal error: codes must be integer");
    SEXP out = PROTECT(allocVector(INTSXP, n));
    xtx_code_recode(INTEGER_RO(codes_), n, INTEGER_RO(rank_), LENGTH(rank_), INTEGER(out));
    UNPROTECT(1);
    return out;
}

/* Combined codes of two codings, a (1..Ga) and b (1..Gb), as the levels of
   the pairs (a, b) that occur (see xtx_code_pair() in the core): codes
   1..G, G, the first row of each level (1-based) and its number of rows.

   .Call(C_xtx_fe_code_pair, a, Ga, b, Gb) */
SEXP xtx_fe_code_pair(SEXP a_, SEXP Ga_, SEXP b_, SEXP Gb_)
{
    R_xlen_t n = XLENGTH(a_);
    if (XLENGTH(b_) != n) error("internal error: one code per row");
    if (n > INT_MAX) error("too many rows");
    if (TYPEOF(a_) != INTSXP || TYPEOF(b_) != INTSXP) error("internal error: codes must be integer");
    SEXP codes = PROTECT(allocVector(INTSXP, n));
    int *first, *cnt;
    int G = xtx_code_pair(INTEGER_RO(a_), asInteger(Ga_), INTEGER_RO(b_), asInteger(Gb_), n,
			  INTEGER(codes), &first, &cnt);
    SEXP fst = PROTECT(allocVector(INTSXP, G));
    SEXP counts = PROTECT(allocVector(INTSXP, G));
    memcpy(INTEGER(fst), first, sizeof(int) * (size_t) G);
    memcpy(INTEGER(counts), cnt, sizeof(int) * (size_t) G);
    SEXP out = PROTECT(allocVector(VECSXP, 4));
    SET_VECTOR_ELT(out, 0, codes);
    SET_VECTOR_ELT(out, 1, ScalarInteger(G));
    SET_VECTOR_ELT(out, 2, fst);
    SET_VECTOR_ELT(out, 3, counts);
    UNPROTECT(4);
    return out;
}

