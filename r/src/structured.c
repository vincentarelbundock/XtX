/*
 *  xtx: column-structured algebra on a plain design, from R.
 *
 *  The kernels are those of the shared C core (core/structured.c, see
 *  core/xtx_core.h): this file builds their term structure from R's
 *  set-up list (build_sctx()) and wraps them for .Call().  The products
 *  with the contrasts that follow the moments are done in R
 *  (R/structured.R).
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
   Protect the returned variables for as long as S is in use. */
SEXP build_sctx(sctx *S, SEXP setup, SEXP vars)
{
    SEXP factors = VECTOR_ELT(setup, XTX_SETUP_FACTORS),
	contr1 = VECTOR_ELT(setup, XTX_SETUP_CONTR1),
	contr2 = VECTOR_ELT(setup, XTX_SETUP_CONTR2);
    const int *nlevs = INTEGER(VECTOR_ELT(setup, XTX_SETUP_NLEVS)),
	*columns = INTEGER(VECTOR_ELT(setup, XTX_SETUP_COLUMNS)),
	*count = INTEGER(VECTOR_ELT(setup, XTX_SETUP_COUNT));
    int rhs_response = asInteger(VECTOR_ELT(setup, XTX_SETUP_RHS_RESPONSE)),
	intercept = asInteger(VECTOR_ELT(setup, XTX_SETUP_INTERCEPT)),
	nVar = asInteger(VECTOR_ELT(setup, XTX_SETUP_NVAR)),
	nterms = asInteger(VECTOR_ELT(setup, XTX_SETUP_NTERMS));
    const int *fac = nterms > 0 ? INTEGER(factors) : NULL;
    SEXP variable = PROTECT(xtx_vars(setup, vars));
    S->n = nrows(VECTOR_ELT(vars, 0));
    S->p = LENGTH(VECTOR_ELT(setup, XTX_SETUP_XNAMES));
    S->t = (sterm *) R_alloc(nterms + 1, sizeof(sterm));
    S->nt = 0;
    /* one block for the components of all terms, each term's part sized
       to its components (xtx_core_term_store()) */
    size_t total = 0;
    for (int k = 0; k < nterms; k++) {
	if (k == rhs_response || count[k] <= 0) continue;
	int nc = 0;
	for (int i = 0; i < nVar; i++) if (fac[i + k * nVar] && columns[i] != 0) nc++;
	total += xtx_core_term_store(nc);
    }
    char *store = (char *) R_alloc(total > 0 ? total : 1, 1);
    int off = 0;
    if (intercept) {
	xtx_core_term_intercept(&S->t[S->nt++], 0);
	off = 1;
    }
    for (int k = 0; k < nterms; k++) {
	if (k == rhs_response || count[k] <= 0) continue;
	sterm *T = &S->t[S->nt++];
	int nc = 0;
	for (int i = 0; i < nVar; i++) if (fac[i + k * nVar] && columns[i] != 0) nc++;
	xtx_core_term_begin(T, off, count[k], nc, store);
	store += xtx_core_term_store(nc);
	off += count[k];
	for (int i = 0; i < nVar; i++) {
	    int fik = fac[i + k * nVar];
	    if (!fik || columns[i] == 0) continue;
	    SEXP var_i = VECTOR_ELT(variable, i);
	    if (nlevs[i] > 0) {
		SEXP cm = VECTOR_ELT(fik == 1 ? contr1 : contr2, i);
		if (xtx_is_cmap(cm))
		    xtx_core_term_factor_map(T, i, fik, INTEGER_RO(var_i), isLogical(var_i),
					     INTEGER_RO(cm), LENGTH(cm), xtx_cm_ncol(cm));
		else
		    xtx_core_term_factor(T, i, fik, INTEGER_RO(var_i), isLogical(var_i),
					 REAL_RO(cm), nrows(cm), ncols(cm));
	    } else {
		xtx_core_term_numeric(T, i, REAL_RO(var_i), ncols(var_i));
	    }
	}
	xtx_core_term_end(T);
    }
    UNPROTECT(1);
    return variable;
}

SEXP xtx_numeric_gram(SEXP sa, SEXP va, SEXP sb, SEXP vb, SEXP threads)
{
    sctx A, B;
    PROTECT(build_sctx(&A, sa, va));
    PROTECT(build_sctx(&B, sb, vb));
    if (A.n != B.n) error("non-conformable arguments");
    SEXP out = PROTECT(allocMatrix(REALSXP, A.p, B.p));
    xtx_core_numeric_gram(&A, &B, asInteger(threads), REAL(out));
    UNPROTECT(3);
    return out;
}

/* list(ok, scans): the verdict and the scans of the variables it read (a
   list by variable, NULL for those not read): for a factor, the smallest
   and largest code (integer); for a numeric variable, its range (double),
   or a double of length 0 when a value is not finite.  `known` is NULL or
   the list(vars, scans) of another design of the same rows: the scans of
   the variables it shares (identical objects) are not done again. */
SEXP xtx_struct_ok(SEXP setup, SEXP vars, SEXP cap_, SEXP known)
{
    sctx S;
    PROTECT(build_sctx(&S, setup, vars));
    int nVar = asInteger(VECTOR_ELT(setup, XTX_SETUP_NVAR));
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
    SEXP out = PROTECT(allocVector(VECSXP, 2));
    SET_VECTOR_ELT(out, 0, ScalarLogical(ok));
    SET_VECTOR_ELT(out, 1, res);
    UNPROTECT(3);
    return out;
}

/* Term descriptions: list per term of list(off, colmap, fvar, fcm), where
   colmap is the ns x kc matrix of 0-based column indices within the term,
   fvar the 0-based variable index of each factor (first fastest in the
   combined level) and fcm the list of their contrast matrices: the term's
   combined contrast matrix C_t is the Kronecker product of the fcm, the
   first factor varying fastest. */
SEXP xtx_struct_info(SEXP setup, SEXP vars)
{
    sctx S;
    PROTECT(build_sctx(&S, setup, vars));
    SEXP contr1 = VECTOR_ELT(setup, XTX_SETUP_CONTR1),
	contr2 = VECTOR_ELT(setup, XTX_SETUP_CONTR2);
    SEXP out = PROTECT(allocVector(VECSXP, S.nt));
    for (int t = 0; t < S.nt; t++) {
	const sterm *T = &S.t[t];
	SEXP el = SET_VECTOR_ELT(out, t, allocVector(VECSXP, 4));
	SET_VECTOR_ELT(el, 0, ScalarInteger(T->off));
	SEXP M = SET_VECTOR_ELT(el, 1, allocMatrix(INTSXP, T->ns, T->kc));
	SEXP fv = SET_VECTOR_ELT(el, 2, allocVector(INTSXP, T->nf));
	SEXP fc = SET_VECTOR_ELT(el, 3, allocVector(VECSXP, T->nf));
	for (int f = 0; f < T->nf; f++) {
	    INTEGER(fv)[f] = T->fvar[f];
	    SET_VECTOR_ELT(fc, f, VECTOR_ELT(T->fsel[f] == 1 ? contr1 : contr2, T->fvar[f]));
	}
	xtx_core_colmap(T, INTEGER(M));
    }
    UNPROTECT(2);
    return out;
}

/* kron_mode() from R: X an array with l = nrow(A) rows first, A, B (or
   NULL) contrast matrices; an R x (ka kb) matrix. */
SEXP xtx_kron_mode(SEXP X_, SEXP A_, SEXP B_)
{
    int l = nrows(A_), ka = ncols(A_), kb = isNull(B_) ? 1 : ncols(B_);
    if (!isNull(B_) && nrows(B_) != l) error("internal error: contrasts of different levels");
    R_xlen_t len = XLENGTH(X_);
    if (l == 0 || len % l) error("internal error: moments do not match the contrasts");
    R_xlen_t R = len / l;
    if (R > INT_MAX) error("internal error: too many moments");
    SEXP out = PROTECT(allocMatrix(REALSXP, (int) R, ka * kb));
    xtx_core_kron_mode(REAL(X_), R, l, REAL(A_), ka, isNull(B_) ? NULL : REAL(B_), kb, REAL(out));
    UNPROTECT(1);
    return out;
}

/* Compact prediction map, using a zero weight for empty contrast rows. */
SEXP xtx_contrast_selection(SEXP cm)
{
    int l = xtx_cm_nrow(cm);
    SEXP map = PROTECT(allocVector(VECSXP, 2));
    int *col = INTEGER(SET_VECTOR_ELT(map, 0, allocVector(INTSXP, l)));
    double *val = REAL(SET_VECTOR_ELT(map, 1, allocVector(REALSXP, l)));
    int ok = 1;
    if (xtx_is_cmap(cm)) {
	/* an index map is a selection of ones */
	for (int a = 0; a < l; a++) {
	    col[a] = INTEGER(cm)[a] >= 0 ? INTEGER(cm)[a] : -1;
	    val[a] = INTEGER(cm)[a] >= 0 ? 1.0 : 0.0;
	}
    } else ok = xtx_core_selection(REAL_RO(cm), l, ncols(cm), col, val);
    UNPROTECT(1);
    return ok ? map : R_NilValue;
}

/* X holds k x R coefficients. Contract the first mode with the selected
   entry of each contrast row, returning R x levels like kron_mode(). */
SEXP xtx_selection_mode(SEXP X, SEXP map, SEXP k_)
{
    int k = asInteger(k_), levels = LENGTH(VECTOR_ELT(map, 0));
    if (k <= 0 || XLENGTH(X) % k || XLENGTH(VECTOR_ELT(map, 1)) != levels)
        error("internal error: invalid contrast selection dimensions");
    R_xlen_t R = XLENGTH(X) / k;
    if (R > INT_MAX) error("internal error: too many coefficients");
    SEXP out = PROTECT(allocMatrix(REALSXP, (int) R, levels));
    xtx_core_selection_mode(REAL_RO(X), R, k, levels, INTEGER_RO(VECTOR_ELT(map, 0)),
			    REAL_RO(VECTOR_ELT(map, 1)), REAL(out));
    UNPROTECT(1);
    return out;
}

/* X'WX (p x p); with Y (or NULL), that of [X Y] (see xtx_core_struct_gram()). */
SEXP xtx_struct_gram(SEXP setup, SEXP vars, SEXP w_, SEXP Y_, SEXP nthreads_)
{
    sctx S;
    PROTECT(build_sctx(&S, setup, vars));
    int K = 0;
    const double *Y = NULL;
    if (!isNull(Y_)) {
	if (!isReal(Y_) || nrows(Y_) != S.n) error("internal error: one row of Y per row of the design");
	K = ncols(Y_);
	Y = REAL_RO(Y_);
    }
    const double *w = isNull(w_) ? NULL : REAL_RO(w_);
    if (w && XLENGTH(w_) != S.n) error("internal error: one weight per row");
    SEXP G = PROTECT(allocMatrix(REALSXP, S.p + K, S.p + K));
    xtx_core_struct_gram(&S, w, Y, K, asInteger(nthreads_), REAL(G));
    UNPROTECT(2);
    return G;
}

/* Moments for X'Y (Y n x K): list per term of [L, ns, K] sums of
   N[u] Y[, k] by level; Y NULL: a column of ones (column sums). */
SEXP xtx_struct_xty(SEXP setup, SEXP vars, SEXP Y_, SEXP nthreads_)
{
    sctx S;
    PROTECT(build_sctx(&S, setup, vars));
    int K = 1;
    const double *Y = NULL;
    if (Y_ != R_NilValue) {
	if (nrows(Y_) != S.n) error("non-conformable arguments");
	K = ncols(Y_);
	Y = REAL_RO(Y_);
    }
    SEXP out = PROTECT(allocVector(VECSXP, S.nt));
    double **acc = (double **) R_alloc(S.nt > 0 ? S.nt : 1, sizeof(double *));
    for (int t = 0; t < S.nt; t++)
	acc[t] = REAL(SET_VECTOR_ELT(out, t, allocVector(REALSXP, (R_xlen_t) S.t[t].L * S.t[t].ns * K)));
    xtx_core_struct_xty(&S, Y, K, asInteger(nthreads_), acc);
    UNPROTECT(2);
    return out;
}

/* X B from per-term tables P_t [L, ns, K] (P_t = C_t B_t, built in R). */
SEXP xtx_struct_mult(SEXP setup, SEXP vars, SEXP P, SEXP K_, SEXP nthreads_)
{
    sctx S;
    PROTECT(build_sctx(&S, setup, vars));
    int K = asInteger(K_);
    if (LENGTH(P) != S.nt) error("internal error: one table per term");
    SEXP out = PROTECT(allocMatrix(REALSXP, S.n, K));
    const double **ptab = (const double **) R_alloc(S.nt > 0 ? S.nt : 1, sizeof(double *));
    for (int t = 0; t < S.nt; t++) ptab[t] = REAL(VECTOR_ELT(P, t));
    xtx_core_struct_mult(&S, ptab, K, asInteger(nthreads_), REAL(out));
    UNPROTECT(2);
    return out;
}

/* diag(X S X'), S symmetric, from the tables built in R (see
   xtx_core_struct_quad()): Sdd, A, Mself, pairs and Mpair. */
SEXP xtx_struct_quad(SEXP setup, SEXP vars, SEXP Sdd_, SEXP A_, SEXP Mself_,
		     SEXP pairs_, SEXP Mpair_, SEXP nthreads_)
{
    sctx S;
    PROTECT(build_sctx(&S, setup, vars));
    if (LENGTH(A_) != S.nt || LENGTH(Mself_) != S.nt)
	error("internal error: one table per term");
    int np = LENGTH(Mpair_);
    if (np > 0 && (nrows(pairs_) != 2 || ncols(pairs_) != np))
	error("internal error: one table per pair of terms");
    const int *pr = np > 0 ? INTEGER(pairs_) : NULL;
    int qd = xtx_core_dense_columns(&S, NULL);
    if (qd > 0 && (nrows(Sdd_) != qd || ncols(Sdd_) != qd))
	error("internal error: the dense block of 'S' must be %d x %d", qd, qd);
    int nta = S.nt > 0 ? S.nt : 1;
    const double **atab = (const double **) R_alloc(nta, sizeof(double *));
    const double **stab = (const double **) R_alloc(nta, sizeof(double *));
    for (int t = 0; t < S.nt; t++) {
	int fac = S.t[t].L != 1;
	atab[t] = fac && qd > 0 ? REAL(VECTOR_ELT(A_, t)) : NULL;
	stab[t] = fac ? REAL(VECTOR_ELT(Mself_, t)) : NULL;
    }
    const double **ptab = (const double **) R_alloc(np > 0 ? np : 1, sizeof(double *));
    for (int j = 0; j < np; j++) ptab[j] = REAL(VECTOR_ELT(Mpair_, j));
    SEXP out = PROTECT(allocVector(REALSXP, S.n));
    xtx_core_struct_quad(&S, qd > 0 ? REAL(Sdd_) : NULL, atab, stab, np, pr, ptab,
			 asInteger(nthreads_), REAL(out));
    UNPROTECT(2);
    return out;
}

/* A lower bound on the absolute value of every non-zero entry of the
   dense matrix of a plain design (see xtx_core_min_nonzero()). */
SEXP xtx_min_nonzero(SEXP setup, SEXP vars)
{
    sctx S;
    PROTECT(build_sctx(&S, setup, vars));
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

/* Are all values finite, with non-zero absolute values within [lo, hi]?
   (No allocation.) */
SEXP xtx_in_range(SEXP x, SEXP lo_, SEXP hi_)
{
    double lo = asReal(lo_), hi = asReal(hi_), mn, mx;
    if (!xtx_core_range_scan(REAL_RO(x), XLENGTH(x), &mn, &mx)) return ScalarLogical(0);
    return ScalarLogical(!(mx > hi) && !(mn < lo));
}


/* ---- finished products (the contraction is in core/contract.c) ---- */

/* X'Y (p x K), Y an n x K double matrix or vector; NULL: the column sums. */
SEXP xtx_contract_xty(SEXP setup, SEXP vars, SEXP Y_, SEXP nthreads_)
{
    sctx S;
    PROTECT(build_sctx(&S, setup, vars));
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

/* X B (n x K), B a p x K double matrix. */
SEXP xtx_contract_mult(SEXP setup, SEXP vars, SEXP B_, SEXP nthreads_)
{
    sctx S;
    PROTECT(build_sctx(&S, setup, vars));
    if (!isReal(B_) || !isMatrix(B_) || nrows(B_) != S.p) error("non-conformable arguments");
    int K = ncols(B_);
    SEXP out = PROTECT(allocMatrix(REALSXP, S.n, K));
    xtx_core_mult(&S, REAL_RO(B_), K, asInteger(nthreads_), REAL(out));
    UNPROTECT(2);
    return out;
}

/* diag(X V X') for a finite p x p double V, or NULL when the tables would
   hold more than cap doubles. */
SEXP xtx_contract_quad(SEXP setup, SEXP vars, SEXP V_, SEXP cap_, SEXP nthreads_)
{
    sctx S;
    PROTECT(build_sctx(&S, setup, vars));
    if (!isReal(V_) || !isMatrix(V_) || nrows(V_) != S.p || ncols(V_) != S.p)
	error("non-conformable arguments");
    SEXP out = PROTECT(allocVector(REALSXP, S.n));
    int ok = xtx_core_quad(&S, REAL_RO(V_), asReal(cap_), asInteger(nthreads_), REAL(out));
    UNPROTECT(2);
    return ok ? out : R_NilValue;
}

SEXP xtx_contract_predict(SEXP setup, SEXP vars, SEXP b, SEXP V, SEXP cap, SEXP threads)
{
    sctx S;
    PROTECT(build_sctx(&S,setup,vars));
    if (!isReal(b) || XLENGTH(b)!=S.p || !isReal(V) || !isMatrix(V) ||
        nrows(V)!=S.p || ncols(V)!=S.p) error("Invalid prediction arguments");
    const char *names[] = {"xb", "diag_xvxt", ""};
    SEXP out = PROTECT(Rf_mkNamed(VECSXP,names));
    SEXP xb = SET_VECTOR_ELT(out,0,allocVector(REALSXP,S.n));
    SEXP q = SET_VECTOR_ELT(out,1,allocVector(REALSXP,S.n));
    int ok = xtx_core_predict(&S,REAL_RO(V),asReal(cap),asInteger(threads),REAL(q),REAL_RO(b),REAL(xb));
    UNPROTECT(2);
    return ok ? out : R_NilValue;
}

/* Is the row kernel better than the tables for diag(X V X')? */
SEXP xtx_contract_quad_sparse(SEXP setup, SEXP vars)
{
    sctx S;
    PROTECT(build_sctx(&S, setup, vars));
    int r = xtx_core_quad_sparse_rows(&S);
    UNPROTECT(1);
    return ScalarLogical(r);
}

/* The part of xtx_contract_gsum() that depends on the design only, as a
   double vector (the host caches it per design). */
SEXP xtx_contract_gsum_plan(SEXP setup, SEXP vars)
{
    sctx S;
    PROTECT(build_sctx(&S, setup, vars));
    R_xlen_t n = (R_xlen_t) (xtx_core_gsum_plan_size(&S) / sizeof(double));
    SEXP plan = PROTECT(allocVector(REALSXP, n));
    xtx_core_gsum_plan(&S, REAL(plan));
    UNPROTECT(2);
    return plan;
}

/* The G x p sums of the columns within groups from the Q x G cells M of
   xtx_fe_struct_gsum(), with the plan of xtx_contract_gsum_plan() (NULL:
   made here). */
SEXP xtx_contract_gsum(SEXP setup, SEXP vars, SEXP M_, SEXP plan_)
{
    sctx S;
    PROTECT(build_sctx(&S, setup, vars));
    if (!isReal(M_) || !isMatrix(M_)) error("internal error: the cells must be a double matrix");
    int G = ncols(M_);
    SEXP out = PROTECT(allocMatrix(REALSXP, G, S.p));
    if (plan_ == R_NilValue) {
	xtx_core_gsum_contract(&S, REAL_RO(M_), nrows(M_), G, REAL(out));
    } else {
	if (!isReal(plan_)) error("internal error: the plan must be a double vector");
	xtx_core_gsum_apply(&S, REAL_RO(plan_), (xtx_len) XLENGTH(plan_), REAL_RO(M_), nrows(M_), G, REAL(out));
    }
    UNPROTECT(2);
    return out;
}

SEXP xtx_struct_gram_diag(SEXP setup, SEXP vars, SEXP w_, SEXP nthreads_)
{
    sctx S;
    PROTECT(build_sctx(&S, setup, vars));
    if (w_ != R_NilValue && (!isReal(w_) || XLENGTH(w_) != S.n)) error("non-conformable arguments");
    SEXP out = PROTECT(allocVector(REALSXP, S.p));
    xtx_core_gram_diag(&S, w_ == R_NilValue ? NULL : REAL_RO(w_), asInteger(nthreads_), REAL(out));
    UNPROTECT(2);
    return out;
}
