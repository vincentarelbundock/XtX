/*
 *  xtx: the row-entry kernels of the shared C core (core/rows.c, see
 *  core/xtx_core.h) for R.
 *
 *  A design is described by the list returned by xtx_setup() plus the
 *  variables; build_sctx() (structured.c) gives its term structure, and
 *  the core lists, row by row, the columns of the dense matrix that can be
 *  non-zero with their values.  The products are computed in the order of
 *  R's model.matrix() (XTX_ROWS_SEQUENTIAL), with exact NaN/Inf semantics
 *  (see rows.c).  What this file adds is the R side: the cache of the
 *  contrasts' sparse rows, which lives in the set-up list so that a plan
 *  shares it across data sets and serializes with it, and the .Call()
 *  wrappers.
 *
 *  A Jacobian row is s1[i] * x1_i + s2[i] * x2_i, where x1 and x2 are rows
 *  of two designs with the same columns (s2 and x2 optional).
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

#include <string.h>
#include <limits.h>
#include <math.h>
#include <R.h>
#include <Rinternals.h>
#include "xtx.h"
#include "structured.h"

/* The sparse rows of a contrast matrix, as ordinary R vectors (so that a
   plan can share them across data sets and survive serialization). */
static SEXP contrast_rows(SEXP cm)
{
    int nr = nrows(cm), nc = ncols(cm);
    const double *v = REAL_RO(cm);
    R_xlen_t nnz = 0;
    for (R_xlen_t i = 0; i < XLENGTH(cm); i++)
        if (v[i] != 0.0) nnz++;

    SEXP out = PROTECT(allocVector(VECSXP, 5));
    /* Double offsets also index contrast matrices with more than INT_MAX
       entries. Each row still has at most nc entries. */
    double *start = REAL(SET_VECTOR_ELT(out, 0, allocVector(REALSXP, (R_xlen_t) nr + 1)));
    int *col = INTEGER(SET_VECTOR_ELT(out, 1, allocVector(INTSXP, nnz)));
    double *val = REAL(SET_VECTOR_ELT(out, 2, allocVector(REALSXP, nnz)));
    double *rowmax = REAL(SET_VECTOR_ELT(out, 3, allocVector(REALSXP, nr)));
    int *rowbad = INTEGER(SET_VECTOR_ELT(out, 4, allocVector(INTSXP, nr)));

    nnz = 0;
    for (int r = 0; r < nr; r++) {
        start[r] = (double) nnz;
        rowmax[r] = 0.0;
        rowbad[r] = 0;
        for (int j = 0; j < nc; j++) {
            double x = v[r + (R_xlen_t) j * nr];
            if (!R_FINITE(x)) rowbad[r] = 1;
            else if (fabs(x) > rowmax[r]) rowmax[r] = fabs(x);
            if (x != 0.0) {
                col[nnz] = j;
                val[nnz++] = x;
            }
        }
    }
    start[nr] = (double) nnz;
    UNPROTECT(1);
    return out;
}

/* What the core's lookup needs: the cache (slot var for the full-rank
   contrast, nVar + var for the indicator), the contrasts, and room for the
   core's view of each. */
typedef struct {
    SEXP cache, contr1, contr2;
    int nVar;
    xtx_crows *views;   /* 2 * nVar */
} crows_arg;

static const xtx_crows *crows_lookup(void *a, int var, int sel)
{
    crows_arg *A = (crows_arg *) a;
    R_xlen_t slot = (sel == 1 ? 0 : A->nVar) + (R_xlen_t) var;
    SEXP rows = VECTOR_ELT(A->cache, slot);
    if (isNull(rows))
	rows = SET_VECTOR_ELT(A->cache, slot,
			      contrast_rows(VECTOR_ELT(sel == 1 ? A->contr1 : A->contr2, var)));
    xtx_crows *v = &A->views[slot];
    v->start = REAL(VECTOR_ELT(rows, 0));
    v->col = INTEGER(VECTOR_ELT(rows, 1));
    v->val = REAL(VECTOR_ELT(rows, 2));
    v->rowmax = REAL(VECTOR_ELT(rows, 3));
    v->rowbad = INTEGER(VECTOR_ELT(rows, 4));
    return v;
}

/* A Jacobian: one or two designs with per-row scales.  Build once per
   call on the main thread; leaves `nprot` objects PROTECTed (the coerced
   variables, which the term structures point into, and the cache of an
   old design); the caller unprotects them. */
typedef struct {
    sctx S[2];
    xtx_rows *rows[2];
    xtx_jrows J;
    int nprot;
} rjac;

static xtx_rows *build_rows(sctx *S, SEXP setup, SEXP vars, int *nprot)
{
    build_sctx(S, setup, vars);
    (*nprot)++;
    int nVar = asInteger(VECTOR_ELT(setup, XTX_SETUP_NVAR));
    SEXP cache;
    if (XLENGTH(setup) > XTX_SETUP_CONTRAST_ROWS) {
        cache = VECTOR_ELT(setup, XTX_SETUP_CONTRAST_ROWS);
    } else {
        /* Designs saved before the cache was introduced use a per-call
           index. */
        cache = PROTECT(allocVector(VECSXP, 2 * (R_xlen_t) nVar));
        (*nprot)++;
    }
    crows_arg *A = (crows_arg *) R_alloc(1, sizeof(crows_arg));
    A->cache = cache;
    A->contr1 = VECTOR_ELT(setup, XTX_SETUP_CONTR1);
    A->contr2 = VECTOR_ELT(setup, XTX_SETUP_CONTR2);
    A->nVar = nVar;
    A->views = (xtx_crows *) R_alloc(2 * (size_t) (nVar > 0 ? nVar : 1), sizeof(xtx_crows));
    return xtx_rows_new(S, XTX_ROWS_SEQUENTIAL, NA_REAL, crows_lookup, A);
}

static void build_jac(rjac *R, SEXP setup1, SEXP vars1, SEXP s1,
		      SEXP setup2, SEXP vars2, SEXP s2)
{
    R->nprot = 0;
    R->rows[0] = build_rows(&R->S[0], setup1, vars1, &R->nprot);
    R->rows[1] = NULL;
    if (!isNull(setup2))
	R->rows[1] = build_rows(&R->S[1], setup2, vars2, &R->nprot);
    xtx_jrows_init(&R->J, R->rows[0], isNull(s1) ? NULL : REAL(s1), isNull(s1) ? 0 : XLENGTH(s1),
		   R->rows[1], isNull(s2) ? NULL : REAL(s2), isNull(s2) ? 0 : XLENGTH(s2));
}

static const int *rows_ptr(SEXP rows)
{
    return isNull(rows) ? NULL : INTEGER(rows);
}

static R_xlen_t nrows_of(SEXP rows, R_xlen_t n)
{
    return isNull(rows) ? n : XLENGTH(rows);
}

/* J %*% B: returns n x K */
SEXP xtx_jac_mult(SEXP setup1, SEXP vars1, SEXP s1, SEXP setup2, SEXP vars2,
		 SEXP s2, SEXP B, SEXP rows_, SEXP nthreads_)
{
    rjac R;
    build_jac(&R, setup1, vars1, s1, setup2, vars2, s2);
    R_xlen_t n = nrows_of(rows_, R.J.n);
    int p = R.J.p, K = ncols(B);
    if (nrows(B) != p) error("non-conformable arguments");
    SEXP out = PROTECT(allocMatrix(REALSXP, n, K));
    xtx_rows_mult(&R.J, rows_ptr(rows_), n, REAL_RO(B), K, asInteger(nthreads_), REAL(out));
    UNPROTECT(1 + R.nprot);
    return out;
}

/* t(J) %*% W, W is n x K; with `group` (codes 1..G), sums within groups:
   returns p x (K * G), column k + K * g.  A row with a non-finite weight
   lists every column (0 * NA is NA in the dense product). */
SEXP xtx_jac_crossprod(SEXP setup1, SEXP vars1, SEXP s1, SEXP setup2,
		      SEXP vars2, SEXP s2, SEXP W, SEXP group, SEXP G_, SEXP rows_,
		      SEXP nthreads_)
{
    rjac R;
    build_jac(&R, setup1, vars1, s1, setup2, vars2, s2);
    R_xlen_t n = nrows_of(rows_, R.J.n);
    int p = R.J.p, K = ncols(W), G = asInteger(G_);
    if (nrows(W) != n) error("non-conformable arguments");
    const int *grp = isNull(group) ? NULL : INTEGER(group);
    if (grp && XLENGTH(group) != n) error("'group' must have one value per row");
    SEXP out = PROTECT(allocMatrix(REALSXP, p, (R_xlen_t) K * G));
    xtx_rows_crossprod(&R.J, rows_ptr(rows_), n, REAL_RO(W), K, grp, G,
		       asInteger(nthreads_), REAL(out));
    UNPROTECT(1 + R.nprot);
    return out;
}

/* Exact value symmetry for the finite double matrices passed to the
   quadratic kernels. Avoid allocating a transpose just to choose a kernel. */
SEXP xtx_symmetric(SEXP V)
{
    int p = ncols(V);
    if (nrows(V) != p) return ScalarLogical(0);
    const double *v = REAL_RO(V);
    for (int j = 0; j < p; j++)
        for (int i = 0; i < j; i++)
            if (v[i + (R_xlen_t) j * p] != v[j + (R_xlen_t) i * p])
                return ScalarLogical(0);
    return ScalarLogical(1);
}

/* diag(J V t(J)), V finite.  When a column of the row's projection J V
   could overflow, the whole row is computed densely, so that 0 * Inf
   gives NaN as in the dense computation. */
SEXP xtx_jac_quad(SEXP setup1, SEXP vars1, SEXP s1, SEXP setup2, SEXP vars2,
		 SEXP s2, SEXP V, SEXP rows_, SEXP nthreads_)
{
    rjac R;
    build_jac(&R, setup1, vars1, s1, setup2, vars2, s2);
    R_xlen_t n = nrows_of(rows_, R.J.n);
    int p = R.J.p;
    if (nrows(V) != p || ncols(V) != p) error("'V' must be a %d x %d matrix", p, p);
    SEXP out = PROTECT(allocVector(REALSXP, n));
    xtx_rows_quad(&R.J, rows_ptr(rows_), n, REAL_RO(V), asInteger(nthreads_), REAL(out));
    UNPROTECT(1 + R.nprot);
    return out;
}

/* Compressed sparse column form of J: list(p, i, x), 0-based.  Exact
   zeros (+0 and -0) are dropped, as as(<matrix>, "CsparseMatrix") does;
   NA and NaN are kept.  Values are those of the dense matrix, bit for bit. */
SEXP xtx_jac_sparse(SEXP setup1, SEXP vars1, SEXP s1, SEXP setup2, SEXP vars2,
		   SEXP s2)
{
    rjac R;
    build_jac(&R, setup1, vars1, s1, setup2, vars2, s2);
    int p = R.J.p;
    double *cnt = (double *) R_alloc((size_t) p + 1, sizeof(double));
    xtx_rows_sparse_count(&R.J, cnt);
    double total = 0.0;
    for (int j = 0; j < p; j++) total += cnt[j];
    if (total > INT_MAX)
	error("the sparse matrix would have %.0f non-zero entries, more than %d",
	      total, INT_MAX);

    SEXP colp = PROTECT(allocVector(INTSXP, (R_xlen_t)p + 1));
    int *cp = INTEGER(colp);
    cp[0] = 0;
    for (int j = 0; j < p; j++) cp[j + 1] = cp[j] + (int) cnt[j];
    int nnz = cp[p];
    SEXP ri = PROTECT(allocVector(INTSXP, nnz));
    SEXP rx = PROTECT(allocVector(REALSXP, nnz));
    xtx_rows_sparse_fill(&R.J, cp, INTEGER(ri), REAL(rx));

    SEXP out = PROTECT(allocVector(VECSXP, 3));
    SET_VECTOR_ELT(out, 0, colp);
    SET_VECTOR_ELT(out, 1, ri);
    SET_VECTOR_ELT(out, 2, rx);
    UNPROTECT(4 + R.nprot);
    return out;
}

/* The dense matrix of J: every column of every row is computed, with the
   arithmetic of s1 * X1 + s2 * X2 on the dense matrices, so that finite
   values, infinities and zeros are those of the dense matrix, bit for bit. */
SEXP xtx_jac_dense(SEXP setup1, SEXP vars1, SEXP s1, SEXP setup2, SEXP vars2,
		  SEXP s2, SEXP nthreads_)
{
    rjac R;
    build_jac(&R, setup1, vars1, s1, setup2, vars2, s2);
    SEXP out = PROTECT(allocMatrix(REALSXP, R.J.n, R.J.p));
    int nan = xtx_rows_dense(&R.J, asInteger(nthreads_), REAL(out));
    /* Which NaN payload (NA or NaN, and its sign) survives an operation on
       two NaNs depends on the order of the operands, which the compiler
       may swap.  Flag any NaN, so that the caller can use R's arithmetic. */
    if (nan) setAttrib(out, install("xtx_nan"), ScalarLogical(1));
    UNPROTECT(1 + R.nprot);
    return out;
}

/* Mean number of entries per row over the first k rows (a cost estimate). */
SEXP xtx_jac_entries_mean(SEXP setup1, SEXP vars1, SEXP s1, SEXP setup2,
			 SEXP vars2, SEXP s2, SEXP k_)
{
    rjac R;
    build_jac(&R, setup1, vars1, s1, setup2, vars2, s2);
    double m = xtx_rows_entries_mean(&R.J, (R_xlen_t) asInteger(k_));
    UNPROTECT(R.nprot);
    return ScalarReal(m);
}

/* Is every entry of each row finite?  A non-finite input lists every
   column of its term, so that Inf * 0 is seen; this also catches products
   and sums that overflow.  Returns a logical vector with one value per row. */
SEXP xtx_jac_finite(SEXP setup1, SEXP vars1, SEXP s1, SEXP setup2, SEXP vars2,
		   SEXP s2, SEXP nthreads_)
{
    rjac R;
    build_jac(&R, setup1, vars1, s1, setup2, vars2, s2);
    SEXP out = PROTECT(allocVector(LGLSXP, R.J.n));
    xtx_rows_finite(&R.J, asInteger(nthreads_), LOGICAL(out));
    UNPROTECT(1 + R.nprot);
    return out;
}

/* t(A) %*% diag(w) %*% B, where A and B are Jacobians with the same rows
   (B missing: B = A, and only the upper triangle is accumulated, then
   mirrored).  w is NULL (all ones) or one weight per computed row.  A
   row with a non-finite entry or weight lists every column of the other
   factor (and of itself, when symmetric), so that NA * 0 and Inf * 0 are
   seen as in the dense product. */
SEXP xtx_jac_gram(SEXP a1, SEXP av1, SEXP as1, SEXP a2, SEXP av2, SEXP as2,
		 SEXP b1, SEXP bv1, SEXP bs1, SEXP b2, SEXP bv2, SEXP bs2,
		 SEXP W, SEXP rows_, SEXP nthreads_)
{
    rjac A, B;
    build_jac(&A, a1, av1, as1, a2, av2, as2);
    int sym = isNull(b1);
    int nprot = A.nprot;
    if (!sym) {
	build_jac(&B, b1, bv1, bs1, b2, bv2, bs2);
	nprot += B.nprot;
	if (B.J.n != A.J.n) error("non-conformable arguments");
    }
    R_xlen_t n = nrows_of(rows_, A.J.n);
    const double *w = isNull(W) ? NULL : REAL_RO(W);
    if (w && XLENGTH(W) != n) error("internal error: one weight per row");
    int pa = A.J.p, pb = sym ? A.J.p : B.J.p;
    SEXP out = PROTECT(allocMatrix(REALSXP, pa, pb));
    xtx_rows_gram(&A.J, sym ? NULL : &B.J, rows_ptr(rows_), n, w, asInteger(nthreads_),
		  REAL(out));
    UNPROTECT(1 + nprot);
    return out;
}

/* Pivoted Cholesky factor of a symmetric p x p matrix G with the limited
   column pivoting of LINPACK's dqrdc2 (as in qr() and lm()): columns are
   taken in order, and a column that fails the rule below is moved to the
   end, after the columns already moved.  As in dqrdc2, columns are tested
   only until `lup` columns are taken; the rest stay in place.

   Rule: column j, whose squared residual norm after projection on the
   columns already taken is d, is taken when scale[j] > 0 and
   d > tol * scale[j] (ties = 0) or d >= tol * scale[j] (ties = 1).  The two
   callers (xtx_pivchol() in R):
   * qr() (xtx_qr_chol()): G = X'X, scale = diag(G), tol = tol^2 of qr(),
     ties = 1 (dqrdc2 keeps a column whose residual norm equals tol times
     its norm);
   * fixed effects (xf_fe_pivchol() of xtx.fit): G = X'MX (the FE absorbed), scale the
     variances before absorption, tol = collin.tol, ties = 0 (fixest).

   Suspect band (lo, hi: p values each, or length 0 for none): from G, d is
   accurate only to rounding, so a column with lo[j] <= d <= hi[j] cannot be
   judged from G.  Unless `dres[j]` (its squared residual norm, computed
   from the data by the caller) is given, such a column is provisionally
   moved and listed in the result for the caller to check.  With dres[j],
   d = dres[j] and the column is taken when scale[j] > 0, d > 0 and the rule
   holds, with R[j, j] = sqrt(d).  (qr() passes lo = -Inf and
   hi = susp * G[j, j], susp >= 100 tol^2, so that every column taken from
   G is clearly above tol, and a zero norm in G, which can be underflow, is
   always a suspect; FE passes a narrow band around tol * scale[j].)

   Returns list(R, rank, pivot, suspects): R is p x p upper triangular in
   pivoted order, with zeros in the block of the moved columns' residuals;
   pivot and suspects are 1-based. */
SEXP xtx_chol_pivot(SEXP G_, SEXP scale_, SEXP tol_, SEXP ties_, SEXP lo_, SEXP hi_, SEXP lup_,
		   SEXP dres_)
{
    int p = nrows(G_);
    if (ncols(G_) != p) error("internal error: G must be square");
    if (XLENGTH(dres_) != p || XLENGTH(scale_) != p) error("internal error: dres and scale must have p values");
    int band = XLENGTH(lo_) > 0;
    if (band && (XLENGTH(lo_) != p || XLENGTH(hi_) != p)) error("internal error: lo and hi must have p values");
    const double *G = REAL_RO(G_), *dres = REAL_RO(dres_), *scale = REAL_RO(scale_);
    const double *lo = band ? REAL_RO(lo_) : NULL, *hi = band ? REAL_RO(hi_) : NULL;
    double tol = asReal(tol_);
    int ties = asLogical(ties_) == TRUE;
    int lup = asInteger(lup_);
    if (lup == NA_INTEGER || lup > p) lup = p;
    int p1 = p > 0 ? p : 1;
    int *acc = (int *) R_alloc(p1, sizeof(int));
    int *rej = (int *) R_alloc(p1, sizeof(int));
    int *sus = (int *) R_alloc(p1, sizeof(int));
    int *rest = (int *) R_alloc(p1, sizeof(int));
    double *R = (double *) R_alloc((size_t) p * p1, sizeof(double));
    double *x = (double *) R_alloc(p1, sizeof(double));
    int k = 0, nrej = 0, nsus = 0, nrest = 0;

    for (int j = 0; j < p; j++) {
	if (k >= lup) {
	    rest[nrest++] = j;
	    continue;
	}
	double gjj = G[j + (R_xlen_t) j * p];
	/* forward substitution: x = R11^-T G[acc, j] */
	double ss = 0.0;
	for (int a = 0; a < k; a++) {
	    double s = G[acc[a] + (R_xlen_t) j * p];
	    const double *ra = R + (size_t) a * p;
	    for (int b = 0; b < a; b++) s -= ra[b] * x[b];
	    x[a] = s / ra[a];
	    ss += x[a] * x[a];
	}
	double d = gjj - ss;
	double thr = tol * scale[j];
	int take;
	if (!ISNAN(dres[j])) {
	    /* judged from the data by the caller (a zero residual never
	       counts) */
	    d = dres[j];
	    take = scale[j] > 0.0 && d > 0.0 && R_FINITE(d) && (ties ? d >= thr : d > thr);
	} else if (band && lo[j] <= d && d <= hi[j]) {
	    /* within rounding of the rule: the caller checks it against the
	       data */
	    take = 0;
	    sus[nsus++] = j;
	} else {
	    take = scale[j] > 0.0 && R_FINITE(d) && (ties ? d >= thr : d > thr);
	}
	if (take) {
	    double *rk = R + (size_t) k * p;
	    for (int a = 0; a < k; a++) rk[a] = x[a];
	    rk[k] = sqrt(d);
	    acc[k++] = j;
	} else {
	    rej[nrej++] = j;
	}
    }

    SEXP out = PROTECT(allocVector(VECSXP, 4));
    SEXP Rout = SET_VECTOR_ELT(out, 0, allocMatrix(REALSXP, p, p));
    double *ro = REAL(Rout);
    memset(ro, 0, sizeof(double) * (size_t) p * p);
    for (int a = 0; a < k; a++)
	for (int b = 0; b <= a; b++)
	    ro[b + (R_xlen_t) a * p] = R[b + (size_t) a * p];
    /* columns not taken, in pivoted order (untested, then moved):
       R12 = R11^-T G[acc, j] */
    int *pv = INTEGER(SET_VECTOR_ELT(out, 2, allocVector(INTSXP, p)));
    for (int a = 0; a < k; a++) pv[a] = acc[a] + 1;
    for (int q = 0; q < nrest; q++) pv[k + q] = rest[q] + 1;
    for (int q = 0; q < nrej; q++) pv[k + nrest + q] = rej[q] + 1;
    for (int q = k; q < p; q++) {
	int j = pv[q] - 1;
	double *col = ro + (R_xlen_t) q * p;
	for (int a = 0; a < k; a++) {
	    double s = G[acc[a] + (R_xlen_t) j * p];
	    const double *ra = R + (size_t) a * p;
	    for (int b = 0; b < a; b++) s -= ra[b] * col[b];
	    col[a] = s / ra[a];
	}
    }
    SET_VECTOR_ELT(out, 1, ScalarInteger(k));
    int *sv = INTEGER(SET_VECTOR_ELT(out, 3, allocVector(INTSXP, nsus)));
    for (int q = 0; q < nsus; q++) sv[q] = sus[q] + 1;
    UNPROTECT(1);
    return out;
}
