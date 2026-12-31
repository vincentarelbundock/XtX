/*
 *  xtx: column-structured algebra on a plain design, from R.
 *
 *  The kernels are those of the shared C core (core/structured.c, see
 *  core/xtx_core.h): this file builds their term structure from R's
 *  designs (build_sctx()) and wraps them for .Call().  The shared
 *  contractions in core/contract.c apply the contrasts.
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

#define USE_FC_LEN_T
#include <string.h>
#include <stdint.h>
#include <float.h>
#include <math.h>
#include <limits.h>
#include <R.h>
#include <Rinternals.h>
#include <R_ext/BLAS.h>
#include "xtx.h"
#include "structured.h"
#ifndef FCONE
# define FCONE
#endif

/* (s * X) %*% B for a dense-backed design. Scale before the dot
   product as in R, and give BLAS a block that fits in cache. If R's
   reference product may need its exceptional-value handling, abandon
   the partial result and let the caller evaluate the full product. */
SEXP xtx_scaled_dense_mult(SEXP X_, SEXP scale_, SEXP B_)
{
    if (!isReal(X_) || !isReal(scale_) || !isReal(B_) ||
        !isMatrix(X_) || !isMatrix(B_)) return R_NilValue;
    int n = nrows(X_), p = ncols(X_), k = ncols(B_);
    if (n == 0 || p == 0 || k == 0 || nrows(B_) != p ||
        (XLENGTH(scale_) != 1 && XLENGTH(scale_) != n)) return R_NilValue;
    /* Each dot product sums p products. Choose a power of two L so that
       p * L^2 fits in a double for inputs of magnitude at most L. Partial
       sums are bounded by j * L^2, exactly representable for integer j <= p. */
    int p_exp;
    frexp((double) p, &p_exp);
    double limit = ldexp(1.0, (DBL_MAX_EXP - p_exp) / 2);
    const double *B = REAL_RO(B_);
    for (R_xlen_t j = 0; j < XLENGTH(B_); j++)
        if (!(fabs(B[j]) <= limit)) return R_NilValue;
    int ld = xtx_block_rows(p, XTX_BLAS_PANEL);
    if (ld > n) ld = n;
    double *buf = (double *) R_alloc((size_t) ld * p, sizeof(double));
    SEXP out = PROTECT(allocMatrix(REALSXP, n, k));
    const double *X = REAL_RO(X_), *scale = REAL_RO(scale_);
    double *Y = REAL(out);
    int stride = XLENGTH(scale_) != 1;
    const double one = 1.0, zero = 0.0;
    int inc = 1;
    for (R_xlen_t i = 0; i < n; i += ld) {
        R_CheckUserInterrupt();
        int nb = n - i < ld ? (int) (n - i) : ld;
        for (int j = 0; j < p; j++) {
            const double *x = X + i + (R_xlen_t) n * j;
            double *col = buf + (R_xlen_t) ld * j;
            for (int r = 0; r < nb; r++) {
                double v = scale[(i + r) * stride] * x[r];
                if (!(fabs(v) <= limit)) {
                    UNPROTECT(1);
                    return R_NilValue;
                }
                col[r] = v;
            }
        }
        if (k == 1)
            F77_CALL(dgemv)("N", &nb, &p, &one, buf, &ld, B, &inc,
                            &zero, Y + i, &inc FCONE);
        else
            F77_CALL(dgemm)("N", "N", &nb, &k, &p, &one, buf, &ld, B, &p,
                            &zero, Y + i, &n FCONE FCONE);
    }
    UNPROTECT(1);
    return out;
}

/* Terms of a plain design (the intercept is a term with no component).
   See structured.h. */
void design_terms(sctx *S, const xtx_design *D, SEXP variable)
{
    S->n = D->n;
    S->t = (sterm *) R_alloc((size_t) D->nterms + 1, sizeof(sterm));
    S->nt = 0;
    /* one block for the components of all terms, each term's part sized
       to its components (xtx_core_term_store()) */
    int *nc = (int *) R_alloc((size_t) D->nterms + 1, sizeof(int));
    size_t total = 0;
    for (int k = 0; k < D->nterms; k++) {
	nc[k] = 0;
	if (D->count[k] <= 0 || (D->terms && !D->terms[k])) continue;
	for (int i = 0; i < D->nvar; i++) nc[k] += D->factors[i + (R_xlen_t) k * D->nvar] != 0;
	total += xtx_core_term_store(nc[k]);
    }
    char *store = (char *) R_alloc(total > 0 ? total : 1, 1);
    int off = 0;
    if (D->intercept) {
	xtx_core_term_intercept(&S->t[S->nt++], 0);
	off = 1;
    }
    for (int k = 0; k < D->nterms; k++) {
	if (D->count[k] <= 0 || (D->terms && !D->terms[k])) continue;
	sterm *T = &S->t[S->nt++];
	xtx_core_term_begin(T, off, D->count[k], nc[k], store);
	store += xtx_core_term_store(nc[k]);
	off += D->count[k];
	for (int i = 0; i < D->nvar; i++) {
	    int fik = D->factors[i + (R_xlen_t) k * D->nvar];
	    if (!fik) continue;
	    SEXP var_i = VECTOR_ELT(variable, i);
	    if (D->nlevs[i] > 0) {
		SEXP cm = VECTOR_ELT(D->contr[fik], i);
		if (xtx_is_cmap(cm))
		    xtx_core_term_factor_map(T, i, fik, INTEGER_RO(var_i), isLogical(var_i),
					     INTEGER_RO(cm), LENGTH(cm), xtx_cm_ncol(cm));
		else
		    xtx_core_term_factor(T, i, fik, INTEGER_RO(var_i), isLogical(var_i),
					 REAL_RO(cm), nrows(cm), ncols(cm));
	    } else if (TYPEOF(var_i) == INTSXP) {
		xtx_core_term_integer(T, i, INTEGER_RO(var_i), D->columns[i]);
	    } else {
		xtx_core_term_numeric(T, i, REAL_RO(var_i), D->columns[i]);
	    }
	}
	xtx_core_term_end(T);
    }
    S->p = off;
}

SEXP build_sctx(sctx *S, SEXP x)
{
    xtx_design D;
    xtx_read_design(&D, x);
    SEXP variable = PROTECT(xtx_design_vars(&D));
    design_terms(S, &D, variable);
    UNPROTECT(1);
    for (int t = 0; t < S->nt; t++)
	if (S->t[t].nf + S->t[t].nn >= SMAXC) error("internal error: term with too many variables");
    return variable;
}

/* X' diag(w) Y of two designs, or NULL when the core prefers the row entries. */
SEXP xtx_cross(SEXP x, SEXP y, SEXP w, SEXP cap, SEXP threads)
{
    sctx A, B;
    PROTECT(build_sctx(&A, x));
    PROTECT(build_sctx(&B, y));
    if (A.n != B.n || (!isNull(w) && (!isReal(w) || XLENGTH(w) != A.n))) error("non-conformable arguments");
    SEXP out = PROTECT(allocMatrix(REALSXP, A.p, B.p));
    int ok = xtx_core_cross(&A, &B, isNull(w) ? NULL : REAL_RO(w), asReal(cap), asInteger(threads), REAL(out));
    UNPROTECT(3);
    return ok ? out : R_NilValue;
}

/* list(ok, scans): the verdict and the scans of the variables it read (a
   list by variable, NULL for those not read): for a factor, the smallest
   and largest code (integer); for a numeric variable, its range (double),
   or a double of length 0 when a value is not finite.  `known` is NULL or
   the list(vars, scans) of another design of the same rows: the scans of
   the variables it shares (identical objects) are not done again. */
SEXP xtx_struct_ok(SEXP x, SEXP cap_, SEXP known)
{
    sctx S;
    PROTECT(build_sctx(&S, x));
    SEXP vars = xtx_field(x, "vars");
    int nVar = asInteger(VECTOR_ELT(xtx_field(x, "setup"), XTX_SETUP_NVAR));
    xtx_scan *scans = (xtx_scan *) R_alloc(nVar > 0 ? nVar : 1, sizeof(xtx_scan));
    memset(scans, 0, sizeof(xtx_scan) * (size_t) (nVar > 0 ? nVar : 1));
    if (!isNull(known) && XLENGTH(VECTOR_ELT(known, 0)) == nVar &&
	XLENGTH(VECTOR_ELT(known, 1)) == nVar) {
	SEXP kvars = VECTOR_ELT(known, 0), kres = VECTOR_ELT(known, 1);
	for (int i = 0; i < nVar; i++) {
	    SEXP r = VECTOR_ELT(kres, i);
	    if (isNull(r) || VECTOR_ELT(kvars, i) != VECTOR_ELT(vars, i)) continue;
	    if (TYPEOF(r) == INTSXP && XLENGTH(r) == 2) {
		scans[i].state = 1;
		scans[i].imin = INTEGER(r)[0];
		scans[i].imax = INTEGER(r)[1];
	    } else if (TYPEOF(r) == REALSXP) {
		scans[i].state = 2;
		scans[i].finite = XLENGTH(r) == 2;
		if (scans[i].finite) { scans[i].lo = REAL(r)[0]; scans[i].hi = REAL(r)[1]; }
	    }
	}
    }
    int ok = xtx_core_struct_ok(&S, asReal(cap_), scans);
    SEXP res = PROTECT(allocVector(VECSXP, nVar));
    for (int i = 0; i < nVar; i++) {
	SEXP r = R_NilValue;
	if (scans[i].state == 1) {
	    r = allocVector(INTSXP, 2);
	    INTEGER(r)[0] = scans[i].imin;
	    INTEGER(r)[1] = scans[i].imax;
	} else if (scans[i].state == 2) {
	    r = allocVector(REALSXP, scans[i].finite ? 2 : 0);
	    if (scans[i].finite) { REAL(r)[0] = scans[i].lo; REAL(r)[1] = scans[i].hi; }
	}
	SET_VECTOR_ELT(res, i, r);
    }
    SEXP out = PROTECT(allocVector(VECSXP, 3));
    SET_VECTOR_ELT(out, 0, ScalarLogical(ok == 1));
    SET_VECTOR_ELT(out, 1, res);
    SET_VECTOR_ELT(out, 2, ScalarLogical(ok > 0));
    UNPROTECT(3);
    return out;
}

/* Does the core sum the columns by groups of G[k] levels from tables? */
SEXP xtx_gsum_fits(SEXP x, SEXP G)
{
    sctx S;
    PROTECT(build_sctx(&S, x));
    int ok = xtx_core_gsum_fits(&S, LENGTH(G), INTEGER_RO(G));
    UNPROTECT(1);
    return ScalarLogical(ok);
}

/* The entries of a row, used for sparse crossproducts.
   Structured eligibility has already checked the term dimensions. */
SEXP xtx_struct_info(SEXP x)
{
    sctx S;
    PROTECT(build_sctx(&S, x));
    double width = 0;
    for (int t = 0; t < S.nt; t++) width += S.t[t].ns;
    UNPROTECT(1);
    return ScalarReal(width);
}

SEXP xtx_struct_gram(SEXP x, SEXP w_, SEXP nthreads_)
{
    sctx S;
    PROTECT(build_sctx(&S, x));
    const double *w = isNull(w_) ? NULL : REAL_RO(w_);
    if (w && XLENGTH(w_) != S.n) error("internal error: one weight per row");
    SEXP G = PROTECT(allocMatrix(REALSXP, S.p, S.p));
    xtx_core_struct_gram(&S, w, asInteger(nthreads_), REAL(G));
    UNPROTECT(2);
    return G;
}

/* Write X'WX, X'WY and the requested response squares directly.
   Each column of ranges is a zero-based start and width. */
SEXP xtx_struct_pair(SEXP x, SEXP w_, SEXP Y_, SEXP nthreads_, SEXP dn, SEXP ranges)
{
    sctx S;
    PROTECT(build_sctx(&S, x));
    if (!isReal(Y_) || nrows(Y_) != S.n) error("internal error: one row of Y per row of the design");
    int K = ncols(Y_);
    const double *Y = REAL_RO(Y_);
    const double *w = isNull(w_) ? NULL : REAL_RO(w_);
    if (w && XLENGTH(w_) != S.n) error("internal error: one weight per row");
    if (!isNewList(dn) || XLENGTH(dn) != 2) error("internal error: expected two sets of dimnames");
    if (!isNull(ranges) && (TYPEOF(ranges) != INTSXP || !isMatrix(ranges) || nrows(ranges) != 2))
        error("invalid response ranges");
    int count = isNull(ranges) ? 0 : ncols(ranges);
    int end = 0;
    double area = 0;
    const int *spec = count ? INTEGER_RO(ranges) : NULL;
    for (R_xlen_t i = 0; i < count; i++) {
        int first = spec[2*i], width = spec[2*i+1];
        if (first < end || width < 1 || first > K - width) error("invalid response range");
        end = first + width;
        area += (double) width * width;
    }
    /* The core needs at least one accumulator of this size. Decline
       before allocating large results that cannot be used. */
    if (area * sizeof(double) > XTX_RED_MAX_BYTES) {
        UNPROTECT(1);
        return R_NilValue;
    }
    SEXP G = PROTECT(allocMatrix(REALSXP, S.p, S.p));
    SEXP rhs = PROTECT(allocMatrix(REALSXP, S.p, K));
    SEXP out = PROTECT(allocVector(VECSXP, count ? 3 : 2));
    xtx_square *sq = NULL;
    if (count) {
        sq = (xtx_square *) R_alloc(count, sizeof(xtx_square));
        SEXP squares = PROTECT(allocVector(VECSXP, count));
        SET_VECTOR_ELT(out, 2, squares);
        for (int i = 0; i < count; i++) {
            int first = spec[2*i], width = spec[2*i+1];
            SEXP z = PROTECT(allocMatrix(REALSXP, width, width));
            SET_VECTOR_ELT(squares, i, z);
            sq[i] = (xtx_square){first, width, REAL(z)};
            UNPROTECT(1);
        }
        UNPROTECT(1);
    }
    if (!xtx_core_struct_multi(&S, w, Y, K, asInteger(nthreads_), REAL(G), REAL(rhs), sq, count)) {
        UNPROTECT(4);
        return R_NilValue;
    }
    setAttrib(G, R_DimNamesSymbol, VECTOR_ELT(dn, 0));
    setAttrib(rhs, R_DimNamesSymbol, VECTOR_ELT(dn, 1));
    SET_VECTOR_ELT(out, 0, G);
    SET_VECTOR_ELT(out, 1, rhs);
    UNPROTECT(4);
    return out;
}

/* A lower bound on the absolute value of every non-zero entry of the
   dense matrix of a plain design (see xtx_core_min_nonzero()). */
SEXP xtx_min_nonzero(SEXP x)
{
    sctx S;
    PROTECT(build_sctx(&S, x));
    double out = xtx_core_min_nonzero(&S);
    UNPROTECT(1);
    return ScalarReal(out);
}

/* Are all values of a double vector or matrix finite?  (No allocation.) */
SEXP xtx_all_finite(SEXP x)
{
    return ScalarLogical(xtx_core_all_finite(REAL_RO(x), XLENGTH(x)));
}

/* Euclidean norms of the columns of a finite double matrix, scaled so
   that they neither overflow nor underflow (as LAPACK's dnrm2). */
SEXP xtx_col_norms(SEXP x)
{
    int nr = nrows(x), nc = ncols(x);
    const double *v = REAL_RO(x);
    SEXP out = PROTECT(allocVector(REALSXP, nc));
    double *o = REAL(out);
    xtx_core_col_norms(nr, nc, v, o);
    UNPROTECT(1);
    return out;
}

SEXP xtx_safe_scale(SEXP x)
{
    return ScalarLogical(xtx_core_safe_scale(REAL_RO(x), XLENGTH(x)));
}

static xtx_operand fold_input(SEXP x)
{
    xtx_operand a = {NULL, 0};
    if (!isNull(x)) {
        a.v = REAL_RO(x);
        a.n = XLENGTH(x);
    }
    return a;
}

SEXP xtx_can_fold(SEXP left, SEXP right, SEXP operand)
{
    xtx_operand none = {NULL, 0};
    return ScalarLogical(xtx_core_can_fold(fold_input(left), fold_input(right), none, none,
                                            fold_input(operand)));
}

SEXP xtx_scale_product(SEXP left, SEXP right, SEXP weights)
{
    if (isNull(left) || isNull(right)) error("Expected two scales.");
    xtx_operand a = fold_input(left), b = fold_input(right), w = fold_input(weights);
    xtx_len n = a.n != 1 ? a.n : b.n != 1 ? b.n : w.v ? w.n : 1;
    if ((a.n != 1 && a.n != n) || (b.n != 1 && b.n != n) || (w.v && w.n != 1 && w.n != n))
        error("Inconsistent scale lengths.");
    SEXP out = PROTECT(allocVector(REALSXP, n));
    xtx_core_scale_product(a, b, w, n, REAL(out));
    UNPROTECT(1);
    return out;
}

SEXP xtx_safe_product(SEXP x, SEXP scales)
{
    if (isNull(scales)) return ScalarLogical(xtx_core_safe_product(REAL_RO(x), XLENGTH(x)));
    if (XLENGTH(scales) != 2) error("Expected two scale bounds.");
    const double *s = REAL_RO(scales);
    return ScalarLogical(xtx_core_safe_quad(REAL_RO(x), XLENGTH(x), s[0], s[1]));
}

SEXP xtx_response_split(SEXP y)
{
    if (!isMatrix(y) || !isReal(y)) error("Expected a double response matrix.");
    const double *v = REAL_RO(y);
    int check = xtx_core_response_check(v, XLENGTH(y));
    if (check < 0) error("`y` must be finite.");
    if (!check) return R_NilValue;
    int n = nrows(y), k = ncols(y);
    SEXP mask = PROTECT(allocVector(INTSXP, k));
    xtx_len parts = xtx_core_response_plan(v, n, k, INTEGER(mask));
    if (parts > INT_MAX) error("Too many response columns.");
    SEXP result = PROTECT(allocVector(VECSXP, 2));
    SEXP out = PROTECT(allocMatrix(REALSXP, n, (int) parts));
    xtx_core_response_split(v, n, k, INTEGER_RO(mask), REAL(out));
    SET_VECTOR_ELT(result, 0, out);
    SET_VECTOR_ELT(result, 1, mask);
    UNPROTECT(3);
    return result;
}

SEXP xtx_response_restore(SEXP a, SEXP mask)
{
    if (!isMatrix(a) || !isReal(a) || TYPEOF(mask) != INTSXP || XLENGTH(mask) > INT_MAX)
        error("Invalid QR response.");
    SEXP out = PROTECT(allocMatrix(REALSXP, nrows(a), LENGTH(mask)));
    if (!xtx_core_response_restore(REAL_RO(a), nrows(a), ncols(a), INTEGER_RO(mask),
                                   LENGTH(mask), NULL, REAL(out)))
        error("Invalid QR response bands.");
    UNPROTECT(1);
    return out;
}

/* ---- finished products (the contraction is in core/contract.c) ---- */

/* X'Y (p x K), Y an n x K double matrix or vector; NULL: the column sums. */
SEXP xtx_contract_xty(SEXP x, SEXP Y_, SEXP nthreads_)
{
    sctx S;
    PROTECT(build_sctx(&S, x));
    int K = 1;
    const double *Y = NULL;
    if (Y_ != R_NilValue) {
	if (!isReal(Y_) || nrows(Y_) != S.n) error("non-conformable arguments");
	K = ncols(Y_);
	Y = REAL_RO(Y_);
    }
    SEXP out = PROTECT(allocMatrix(REALSXP, S.p, K));
    xtx_core_xty(&S, Y, K, asInteger(nthreads_), REAL(out));
    UNPROTECT(2);
    return out;
}

/* Matching rows of the private product X V and X. */
SEXP xtx_stream(SEXP x, SEXP V, SEXP threads)
{
    sctx S;
    PROTECT(build_sctx(&S, x));
    if (!isReal(V) || !isMatrix(V) || nrows(V) != S.p || ncols(V) != S.p) error("non-conformable arguments");
    SEXP out = PROTECT(allocVector(REALSXP, S.n));
    int ok = xtx_core_stream(&S, REAL_RO(V), XTX_ROWS_SEQUENTIAL, asInteger(threads), REAL(out));
    UNPROTECT(2);
    return ok ? out : R_NilValue;
}

/* X B (n x K), B a p x K double matrix. */
SEXP xtx_contract_mult(SEXP x, SEXP B_, SEXP nthreads_)
{
    sctx S;
    PROTECT(build_sctx(&S, x));
    if (!isReal(B_) || !isMatrix(B_) || nrows(B_) != S.p) error("non-conformable arguments");
    int K = ncols(B_);
    SEXP out = PROTECT(allocMatrix(REALSXP, S.n, K));
    xtx_core_mult(&S, REAL_RO(B_), K, asInteger(nthreads_), REAL(out));
    UNPROTECT(2);
    return out;
}

/* list(xb, diag_xvxt) of n values each; no xb when b is NULL. */
SEXP prediction(R_xlen_t n, SEXP b)
{
    const char *names[] = {"xb", "diag_xvxt", ""};
    SEXP out = PROTECT(Rf_mkNamed(VECSXP,names));
    if (!isNull(b)) SET_VECTOR_ELT(out,0,allocVector(REALSXP,n));
    SET_VECTOR_ELT(out,1,allocVector(REALSXP,n));
    UNPROTECT(1);
    return out;
}

/* prediction() of X b and diag(X V X') for a finite p x p double V, or NULL
   when the tables would hold more than cap doubles. */
SEXP xtx_contract_predict(SEXP x, SEXP b, SEXP V, SEXP cap, SEXP threads)
{
    sctx S;
    PROTECT(build_sctx(&S, x));
    if ((!isNull(b) && (!isReal(b) || XLENGTH(b)!=S.p)) || !isReal(V) || !isMatrix(V) ||
        nrows(V)!=S.p || ncols(V)!=S.p) error("Invalid prediction arguments");
    SEXP out = PROTECT(prediction(S.n, b));
    int ok = xtx_core_predict(&S,REAL_RO(V),asReal(cap),asInteger(threads),REAL(VECTOR_ELT(out,1)),
                              isNull(b) ? NULL : REAL_RO(b), isNull(b) ? NULL : REAL(VECTOR_ELT(out,0)));
    UNPROTECT(2);
    return ok ? out : R_NilValue;
}

/* Is the row kernel better than the tables for diag(X V X')? */
SEXP xtx_contract_quad_sparse(SEXP x)
{
    sctx S;
    PROTECT(build_sctx(&S, x));
    int r = xtx_core_quad_sparse_rows(&S);
    UNPROTECT(1);
    return ScalarLogical(r);
}

/* The G x p sums of the columns within groups from the Q x G cells M of
   xtx_fe_struct_gsum(). */
SEXP xtx_contract_gsum(SEXP x, SEXP M_)
{
    sctx S;
    PROTECT(build_sctx(&S, x));
    if (!isReal(M_) || !isMatrix(M_) || nrows(M_) != xtx_core_gsum_rows(&S)) error("internal error: the cells of another design");
    int G = ncols(M_);
    SEXP out = PROTECT(allocMatrix(REALSXP, G, S.p));
    xtx_core_gsum_contract(&S, REAL_RO(M_), nrows(M_), G, REAL(out));
    UNPROTECT(2);
    return out;
}

/* diag(X V X') of a double matrix, or NULL when the core declines. */
SEXP xtx_dense_quad(SEXP X, SEXP V, SEXP threads)
{
    if (!isReal(X) || !isMatrix(X) || !isReal(V) || XLENGTH(V) != (R_xlen_t) ncols(X) * ncols(X)) return R_NilValue;
    SEXP out = PROTECT(allocVector(REALSXP, nrows(X)));
    int ok = xtx_core_dense_quad((xtx_dense_input){REAL_RO(X), 0}, nrows(X), ncols(X),
                                 (xtx_dense_input){REAL_RO(V), 0}, asInteger(threads), REAL(out), NULL, NULL);
    UNPROTECT(1);
    return ok ? out : R_NilValue;
}

SEXP xtx_struct_gram_diag(SEXP x, SEXP w_, SEXP nthreads_)
{
    sctx S;
    PROTECT(build_sctx(&S, x));
    if (w_ != R_NilValue && (!isReal(w_) || XLENGTH(w_) != S.n)) error("non-conformable arguments");
    SEXP out = PROTECT(allocVector(REALSXP, S.p));
    xtx_core_gram_diag(&S, w_ == R_NilValue ? NULL : REAL_RO(w_), asInteger(nthreads_), REAL(out));
    UNPROTECT(2);
    return out;
}

SEXP xtx_factor_diagonal(SEXP x, SEXP factor, SEXP pivot, SEXP threads, SEXP groups)
{
    sctx S;
    const xtx_rows *rows = NULL;
    const double *X = NULL;
    int p, np = 0;
    xtx_len n;
    if (isMatrix(x) && isReal(x)) {
        n = nrows(x);
        p = ncols(x);
        X = REAL_RO(x);
    } else {
        if (!isNewList(x) || !inherits(x,"xtx_matrix")) error("expected a design or matrix");
        PROTECT(build_sctx(&S,x)); np++;
        rows = xtx_rows_new(&S,XTX_ROWS_SEQUENTIAL,NA_REAL);
        n = S.n;
        p = S.p;
    }
    if (!isReal(factor) || !isMatrix(factor) || nrows(factor)!=p || ncols(factor)!=p ||
        (!isNull(pivot) && (!isInteger(pivot) || XLENGTH(pivot)!=p))) error("invalid factor dimensions");
    SEXP out = PROTECT(allocVector(REALSXP,n));
    xtx_partition g = {0};
    if (rows && isNull(groups)) {
        g = xtx_factor_groups(&S);
    } else if (rows && isNewList(groups)) {
        SEXP map = xtx_field(groups,"map"), first = xtx_field(groups,"first");
        if (!isInteger(map) || !isInteger(first) || XLENGTH(map)!=n || XLENGTH(first)>n)
            error("invalid row partition");
        if (XLENGTH(first)<n) {
            g = (xtx_partition){XLENGTH(first), INTEGER_RO(map), INTEGER_RO(first)};
            xtx_len seen = 0;
            for (xtx_len i = 0; i < n; i++) {
                int id = g.map[i];
                if (id < 1 || id > g.count || id > seen+1) error("invalid row partition");
                if (id > seen) {
                    if (g.first[seen] != i+1) error("invalid row representative");
                    seen++;
                }
            }
            if (seen != g.count) error("incomplete row partition");
        }
    }
    const char *err = xtx_factor_quad(rows,X,1,n,n,p,REAL_RO(factor),
        isNull(pivot) ? NULL : INTEGER_RO(pivot),g,asInteger(threads),REAL(out));
    if (err) error("%s",err);
    if (g.count && isNull(groups)) {
        SEXP result = PROTECT(allocVector(VECSXP,3));
        SET_VECTOR_ELT(result,0,out);
        memcpy(INTEGER(SET_VECTOR_ELT(result,1,allocVector(INTSXP,n))),g.map,n*sizeof(int));
        memcpy(INTEGER(SET_VECTOR_ELT(result,2,allocVector(INTSXP,g.count))),g.first,g.count*sizeof(int));
        UNPROTECT(np+2);
        return result;
    }
    UNPROTECT(np+1);
    return out;
}
