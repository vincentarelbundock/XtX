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
    /* (an index map: the core's rows of it take O(levels)) */
    if (xtx_is_cmap(VECTOR_ELT(sel == 1 ? A->contr1 : A->contr2, var))) return NULL;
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
   call on the main thread. Protect the list returned by build_jac()
   while the kernels use the coerced variables and any legacy caches. */
typedef struct {
    sctx S[2];
    xtx_rows *rows[2];
    xtx_jrows J;
} rjac;

static xtx_rows *build_rows(sctx *S, SEXP setup, SEXP vars, SEXP keep, int slot)
{
    SET_VECTOR_ELT(keep, slot, build_sctx(S, setup, vars));
    int nVar = asInteger(VECTOR_ELT(setup, XTX_SETUP_NVAR));
    SEXP cache;
    if (XLENGTH(setup) > XTX_SETUP_CONTRAST_ROWS) {
        cache = VECTOR_ELT(setup, XTX_SETUP_CONTRAST_ROWS);
    } else {
        /* Designs saved before the cache was introduced use a per-call
           index. */
        cache = SET_VECTOR_ELT(keep, slot + 1, allocVector(VECSXP, 2 * (R_xlen_t) nVar));
    }
    crows_arg *A = (crows_arg *) R_alloc(1, sizeof(crows_arg));
    A->cache = cache;
    A->contr1 = VECTOR_ELT(setup, XTX_SETUP_CONTR1);
    A->contr2 = VECTOR_ELT(setup, XTX_SETUP_CONTR2);
    A->nVar = nVar;
    A->views = (xtx_crows *) R_alloc(2 * (size_t) (nVar > 0 ? nVar : 1), sizeof(xtx_crows));
    return xtx_rows_new(S, XTX_ROWS_SEQUENTIAL, NA_REAL, crows_lookup, A);
}

static SEXP build_jac(rjac *R, SEXP setup1, SEXP vars1, SEXP s1,
		      SEXP setup2, SEXP vars2, SEXP s2)
{
    /* Two slots per design for the variables and the optional cache. */
    SEXP keep = PROTECT(allocVector(VECSXP, 4));
    R->rows[0] = build_rows(&R->S[0], setup1, vars1, keep, 0);
    R->rows[1] = NULL;
    if (!isNull(setup2))
	R->rows[1] = build_rows(&R->S[1], setup2, vars2, keep, 2);
    xtx_jrows_init(&R->J, R->rows[0], isNull(s1) ? NULL : REAL(s1), isNull(s1) ? 0 : XLENGTH(s1),
		   R->rows[1], isNull(s2) ? NULL : REAL(s2), isNull(s2) ? 0 : XLENGTH(s2));
    UNPROTECT(1);
    return keep;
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
    PROTECT(build_jac(&R, setup1, vars1, s1, setup2, vars2, s2));
    R_xlen_t n = nrows_of(rows_, R.J.n);
    int p = R.J.p, K = ncols(B);
    if (nrows(B) != p) error("non-conformable arguments");
    SEXP out = PROTECT(allocMatrix(REALSXP, n, K));
    xtx_rows_mult(&R.J, rows_ptr(rows_), n, REAL_RO(B), K, asInteger(nthreads_), REAL(out));
    UNPROTECT(2);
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
    PROTECT(build_jac(&R, setup1, vars1, s1, setup2, vars2, s2));
    R_xlen_t n = nrows_of(rows_, R.J.n);
    int p = R.J.p, K = ncols(W), G = asInteger(G_);
    if (nrows(W) != n) error("non-conformable arguments");
    const int *grp = isNull(group) ? NULL : INTEGER(group);
    if (grp && XLENGTH(group) != n) error("'group' must have one value per row");
    SEXP out = PROTECT(allocMatrix(REALSXP, p, (R_xlen_t) K * G));
    xtx_rows_crossprod(&R.J, rows_ptr(rows_), n, REAL_RO(W), K, grp, G,
		       asInteger(nthreads_), REAL(out));
    UNPROTECT(2);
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
    PROTECT(build_jac(&R, setup1, vars1, s1, setup2, vars2, s2));
    R_xlen_t n = nrows_of(rows_, R.J.n);
    int p = R.J.p;
    if (nrows(V) != p || ncols(V) != p) error("'V' must be a %d x %d matrix", p, p);
    SEXP out = PROTECT(allocVector(REALSXP, n));
    xtx_rows_quad(&R.J, rows_ptr(rows_), n, REAL_RO(V), asInteger(nthreads_), REAL(out));
    UNPROTECT(2);
    return out;
}

/* diag(t(J) %*% diag(w) %*% J): the weighted sums of squares of the
   columns, w NULL (ones) or one weight per computed row, any values. */
SEXP xtx_jac_gram_diag(SEXP setup1, SEXP vars1, SEXP s1, SEXP setup2, SEXP vars2,
		      SEXP s2, SEXP W, SEXP rows_, SEXP nthreads_)
{
    rjac R;
    PROTECT(build_jac(&R, setup1, vars1, s1, setup2, vars2, s2));
    R_xlen_t n = nrows_of(rows_, R.J.n);
    const double *w = isNull(W) ? NULL : REAL_RO(W);
    if (w && XLENGTH(W) != n) error("internal error: one weight per row");
    SEXP out = PROTECT(allocVector(REALSXP, R.J.p));
    xtx_rows_gram_diag(&R.J, rows_ptr(rows_), n, w, asInteger(nthreads_), REAL(out));
    UNPROTECT(2);
    return out;
}

SEXP xtx_jac_gram_mult(SEXP setup1, SEXP vars1, SEXP s1, SEXP setup2, SEXP vars2,
                       SEXP s2, SEXP W, SEXP beta, SEXP nthreads_)
{
    rjac R;
    PROTECT(build_jac(&R, setup1, vars1, s1, setup2, vars2, s2));
    int nrhs = ncols(beta);
    if (nrhs < 1 || nrows(beta) != R.J.p || (!isNull(W) && XLENGTH(W) != R.J.n))
        error("incompatible dimensions for gram_mult");
    SEXP out = PROTECT(isMatrix(beta) ? allocMatrix(REALSXP, R.J.p, nrhs) :
                       allocVector(REALSXP, R.J.p));
    const double *w = isNull(W) ? NULL : REAL_RO(W);
    xtx_rows_gram_many(&R.J, w, REAL_RO(beta), nrhs, asInteger(nthreads_), REAL(out));
    UNPROTECT(2);
    return out;
}

/* Compressed sparse column form of J: list(p, i, x), 0-based.  Exact
   zeros (+0 and -0) are dropped, as as(<matrix>, "CsparseMatrix") does;
   NA and NaN are kept.  Values are those of the dense matrix, bit for bit.
   From the row entries, in O(n + nnz + p). */
SEXP xtx_jac_sparse(SEXP setup1, SEXP vars1, SEXP s1, SEXP setup2, SEXP vars2,
		   SEXP s2, SEXP nthreads_)
{
    rjac R;
    PROTECT(build_jac(&R, setup1, vars1, s1, setup2, vars2, s2));
    int p = R.J.p;
    if (R.J.n > INT_MAX) error("the sparse matrix would have more than %d rows", INT_MAX);
    int64_t *cp64 = (int64_t *) R_alloc((size_t) p + 1, sizeof(int64_t));
    xtx_sparse *P = xtx_rows_sparse_count(&R.J, asInteger(nthreads_), cp64);
    if (cp64[p] > INT_MAX)
	error("the sparse matrix would have %.0f non-zero entries, more than %d",
	      (double) cp64[p], INT_MAX);

    SEXP colp = PROTECT(allocVector(INTSXP, (R_xlen_t)p + 1));
    int *cp = INTEGER(colp);
    for (int j = 0; j <= p; j++) cp[j] = (int) cp64[j];
    int nnz = cp[p];
    SEXP ri = PROTECT(allocVector(INTSXP, nnz));
    SEXP rx = PROTECT(allocVector(REALSXP, nnz));
    xtx_rows_sparse_fill(P, cp64, 0, INTEGER(ri), REAL(rx));

    SEXP out = PROTECT(allocVector(VECSXP, 3));
    SET_VECTOR_ELT(out, 0, colp);
    SET_VECTOR_ELT(out, 1, ri);
    SET_VECTOR_ELT(out, 2, rx);
    UNPROTECT(5);
    return out;
}

/* The dense matrix of J: every column of every row is computed, with the
   arithmetic of s1 * X1 + s2 * X2 on the dense matrices, so that finite
   values, infinities and zeros are those of the dense matrix, bit for bit. */
SEXP xtx_jac_dense(SEXP setup1, SEXP vars1, SEXP s1, SEXP setup2, SEXP vars2,
		  SEXP s2, SEXP nthreads_)
{
    rjac R;
    PROTECT(build_jac(&R, setup1, vars1, s1, setup2, vars2, s2));
    SEXP out = PROTECT(allocMatrix(REALSXP, R.J.n, R.J.p));
    int nan = xtx_rows_dense(&R.J, asInteger(nthreads_), REAL(out));
    /* Which NaN payload (NA or NaN, and its sign) survives an operation on
       two NaNs depends on the order of the operands, which the compiler
       may swap.  Flag any NaN, so that the caller can use R's arithmetic. */
    if (nan) setAttrib(out, install("xtx_nan"), ScalarLogical(1));
    UNPROTECT(2);
    return out;
}

/* Mean number of entries per row over the first k rows (a cost estimate). */
SEXP xtx_jac_entries_mean(SEXP setup1, SEXP vars1, SEXP s1, SEXP setup2,
			 SEXP vars2, SEXP s2, SEXP k_)
{
    rjac R;
    PROTECT(build_jac(&R, setup1, vars1, s1, setup2, vars2, s2));
    double m = xtx_rows_entries_mean(&R.J, (R_xlen_t) asInteger(k_));
    UNPROTECT(1);
    return ScalarReal(m);
}

/* Is every entry of each row finite?  A non-finite input lists every
   column of its term, so that Inf * 0 is seen; this also catches products
   and sums that overflow.  Returns a logical vector with one value per row. */
SEXP xtx_jac_finite(SEXP setup1, SEXP vars1, SEXP s1, SEXP setup2, SEXP vars2,
		   SEXP s2, SEXP nthreads_)
{
    rjac R;
    PROTECT(build_jac(&R, setup1, vars1, s1, setup2, vars2, s2));
    SEXP out = PROTECT(allocVector(LGLSXP, R.J.n));
    xtx_rows_finite(&R.J, asInteger(nthreads_), LOGICAL(out));
    UNPROTECT(2);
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
    PROTECT(build_jac(&A, a1, av1, as1, a2, av2, as2));
    int sym = isNull(b1);
    PROTECT(sym ? R_NilValue : build_jac(&B, b1, bv1, bs1, b2, bv2, bs2));
    if (!sym && B.J.n != A.J.n) error("non-conformable arguments");
    R_xlen_t n = nrows_of(rows_, A.J.n);
    const double *w = isNull(W) ? NULL : REAL_RO(W);
    if (w && XLENGTH(W) != n) error("internal error: one weight per row");
    int pa = A.J.p, pb = sym ? A.J.p : B.J.p;
    SEXP out = PROTECT(allocMatrix(REALSXP, pa, pb));
    xtx_rows_gram(&A.J, sym ? NULL : &B.J, rows_ptr(rows_), n, w, asInteger(nthreads_),
		  REAL(out));
    UNPROTECT(3);
    return out;
}

SEXP xtx_gram_select_plan(SEXP pp, SEXP na, SEXP nb, SEXP n, SEXP entries)
{
    int use = xtx_gram_select(asReal(pp), asInteger(na), asInteger(nb), asReal(n), asReal(entries));
    return ScalarLogical(use < 0 ? NA_LOGICAL : use);
}

SEXP xtx_large_groups(SEXP codes, SEXP G)
{
    return ScalarLogical(xtx_gram_large_groups(XLENGTH(codes), asInteger(G)));
}

SEXP xtx_gram_partition(SEXP p, SEXP na, SEXP nb, SEXP codes, SEXP G_, SEXP W)
{
    int G = asInteger(G_);
    if (!xtx_gram_candidate(XLENGTH(codes), asInteger(p), asInteger(na), asInteger(nb), G))
	return R_NilValue;
    int n = LENGTH(codes);
    const int *grp = INTEGER_RO(codes);
    const double *w = isNull(W) ? NULL : REAL_RO(W);
    if (w && XLENGTH(W) != n) error("internal error: one weight per row");
    SEXP cuts = PROTECT(allocVector(INTSXP, G + 1));
    if (!xtx_gram_counts(n, grp, G, w, INTEGER(cuts))) {
	UNPROTECT(1);
	return R_NilValue;
    }
    SEXP order = PROTECT(allocVector(INTSXP, INTEGER(cuts)[G]));
    xtx_gram_order(n, grp, G, INTEGER(cuts), INTEGER(order), 1);
    SEXP out = PROTECT(allocVector(VECSXP, 2));
    SET_VECTOR_ELT(out, 0, order);
    SET_VECTOR_ELT(out, 1, cuts);
    UNPROTECT(3);
    return out;
}

static int *selected_cols(SEXP cols)
{
    int k = LENGTH(cols);
    const int *src = INTEGER_RO(cols);
    int *c = (int *) R_alloc(k ? k : 1, sizeof(int));
    for (int j = 0; j < k; j++) {
        if (src[j] <= 0) error("column index out of range");
        c[j] = src[j] - 1;
    }
    return c;
}

/* General contrasts, interactions and scaled or combined designs. */
SEXP xtx_jac_predict(SEXP setup1, SEXP vars1, SEXP s1, SEXP setup2, SEXP vars2,
                     SEXP s2, SEXP cols, SEXP b, SEXP V, SEXP nthreads_)
{
    rjac R;
    PROTECT(build_jac(&R, setup1, vars1, s1, setup2, vars2, s2));
    int p = isNull(cols) ? R.J.p : LENGTH(cols);
    if (!isReal(b) || XLENGTH(b)!=p || !isReal(V) || !isMatrix(V) || nrows(V)!=p || ncols(V)!=p)
        error("Invalid prediction arguments");
    const char *names[] = {"xb", "diag_xvxt", ""};
    SEXP out = PROTECT(Rf_mkNamed(VECSXP,names));
    SEXP xb = SET_VECTOR_ELT(out,0,allocVector(REALSXP,R.J.n));
    SEXP q = SET_VECTOR_ELT(out,1,allocVector(REALSXP,R.J.n));
    if (isNull(cols))
        xtx_rows_predict(&R.J,NULL,R.J.n,REAL_RO(V),asInteger(nthreads_),REAL(q),REAL_RO(b),REAL(xb));
    else
        xtx_rows_predict_sel(&R.J,selected_cols(cols),p,REAL_RO(V),NULL,asInteger(nthreads_),
                             REAL(q),REAL_RO(b),REAL(xb));
    UNPROTECT(2);
    return out;
}

SEXP xtx_sub_collapse(SEXP p_, SEXP cols, SEXP B, SEXP square_)
{
    int p = asInteger(p_), square = asLogical(square_);
    if (p < 0 || !isMatrix(B) || nrows(B) != LENGTH(cols)) error("non-conformable arguments");
    SEXP out = PROTECT(allocMatrix(REALSXP, p, square ? p : ncols(B)));
    double *tmp = square ? (double *) R_alloc(p ? p : 1, sizeof(double)) : NULL;
    xtx_collapse(p, selected_cols(cols), nrows(B), REAL_RO(B), ncols(B), tmp, REAL(out));
    UNPROTECT(1);
    return out;
}

SEXP xtx_jac_quad_sel(SEXP a1, SEXP av1, SEXP as1, SEXP a2, SEXP av2, SEXP as2,
                      SEXP cols, SEXP V, SEXP nthreads_)
{
    int k = LENGTH(cols);
    if (!isMatrix(V) || nrows(V) != k || ncols(V) != k) error("non-conformable arguments");
    rjac A;
    PROTECT(build_jac(&A, a1, av1, as1, a2, av2, as2));
    SEXP out = PROTECT(allocVector(REALSXP, A.J.n));
    xtx_rows_quad_sel(&A.J, selected_cols(cols), k, REAL_RO(V), NULL, asInteger(nthreads_), REAL(out));
    UNPROTECT(2);
    return out;
}

/* A[, ca]' diag(w) B[, cb], per group with grp (see xtx_rows_gram_sel()):
   ca, cb 1-based columns (NULL: all); B missing: B = A (symmetric when cb
   is NULL too).  w, grp: NULL or one value per computed row.  Returns an
   na x nb matrix, or an na x nb x G array with grp. */
SEXP xtx_jac_gram_sel(SEXP a1, SEXP av1, SEXP as1, SEXP a2, SEXP av2, SEXP as2,
		     SEXP b1, SEXP bv1, SEXP bs1, SEXP b2, SEXP bv2, SEXP bs2,
		     SEXP ca_, SEXP cb_, SEXP W, SEXP rows_, SEXP grp_, SEXP G_, SEXP nthreads_)
{
    rjac A, B;
    PROTECT(build_jac(&A, a1, av1, as1, a2, av2, as2));
    int same = isNull(b1);
    PROTECT(same ? R_NilValue : build_jac(&B, b1, bv1, bs1, b2, bv2, bs2));
    if (!same && B.J.n != A.J.n) error("non-conformable arguments");
    R_xlen_t n = nrows_of(rows_, A.J.n);
    const double *w = isNull(W) ? NULL : REAL_RO(W);
    if (w && XLENGTH(W) != n) error("internal error: one weight per row");
    const int *grp = isNull(grp_) ? NULL : INTEGER_RO(grp_);
    if (grp && XLENGTH(grp_) != n) error("internal error: one group per row");
    int G = grp ? asInteger(G_) : 1;
    int pb = same ? A.J.p : B.J.p;
    int na = isNull(ca_) ? A.J.p : LENGTH(ca_);
    int nb = isNull(cb_) ? (same ? na : pb) : LENGTH(cb_);
    int *ca = isNull(ca_) ? NULL : selected_cols(ca_);
    int *cb = isNull(cb_) ? NULL : selected_cols(cb_);
    SEXP dim = PROTECT(grp ? allocVector(INTSXP, 3) : R_NilValue);
    SEXP out;
    if (grp) {
	INTEGER(dim)[0] = na; INTEGER(dim)[1] = nb; INTEGER(dim)[2] = G;
	out = PROTECT(allocArray(REALSXP, dim));
    } else {
	out = PROTECT(allocMatrix(REALSXP, na, nb));
    }
    xtx_rows_gram_sel(&A.J, ca, na, same ? NULL : &B.J, cb, nb, rows_ptr(rows_), n, w,
		      grp, G, asInteger(nthreads_), REAL(out));
    UNPROTECT(4);
    return out;
}

SEXP xtx_call_center_rows(SEXP p)
{
    return ScalarInteger(xtx_center_rows(asInteger(p)));
}

SEXP xtx_call_center_shift(SEXP x)
{
    return ScalarReal(xtx_center_shift(XLENGTH(x), REAL_RO(x)));
}

SEXP xtx_call_center_check(SEXP product, SEXP target, SEXP T)
{
    int p = ncols(T), m = nrows(target);
    if (!isMatrix(product) || !isMatrix(target) || !isMatrix(T) || nrows(T) != p ||
        nrows(product) != m || ncols(product) != p || ncols(target) != p)
        error("inconsistent QR prototype dimensions");
    SEXP out = PROTECT(allocMatrix(REALSXP, p, p));
    int ok = xtx_center_check(m, p, REAL_RO(product), REAL_RO(target), REAL_RO(T), REAL(out));
    UNPROTECT(1);
    return ok ? out : R_NilValue;
}

SEXP xtx_call_center_closed(SEXP K, SEXP member, SEXP shift, SEXP T)
{
    int p = ncols(K);
    if (!isMatrix(K) || nrows(K) != p || !isMatrix(member) || ncols(member) != p ||
        nrows(member) != XLENGTH(shift) ||
        (!isNull(T) && (!isMatrix(T) || nrows(T) != p || ncols(T) != p)))
        error("inconsistent QR transform dimensions");
    SEXP out = PROTECT(allocMatrix(REALSXP, p, p));
    int ok = xtx_center_closed(p, XLENGTH(shift), REAL_RO(K), INTEGER_RO(member),
                               REAL_RO(shift), isNull(T) ? NULL : REAL_RO(T), REAL(out));
    UNPROTECT(1);
    return ok ? out : R_NilValue;
}

SEXP xtx_call_qr_plan(SEXP dg, SEXP n, SEXP tol, SEXP minabs, SEXP remote)
{
    R_xlen_t p = XLENGTH(dg);
    SEXP out = PROTECT(allocVector(VECSXP, 3));
    SEXP dr = SET_VECTOR_ELT(out, 0, allocVector(REALSXP, p));
    SEXP lower = SET_VECTOR_ELT(out, 1, allocVector(REALSXP, p));
    double kappa2 = 0;
    int mode = xtx_qr_plan(p, asReal(n), REAL_RO(dg), asReal(tol), asReal(minabs),
                           asLogical(remote), REAL(dr), REAL(lower), &kappa2);
    if (mode != 2) SET_VECTOR_ELT(out, 1, R_NilValue);
    SET_VECTOR_ELT(out, 2, ScalarReal(kappa2));
    UNPROTECT(1);
    return mode ? out : R_NilValue;
}

SEXP xtx_call_qr_settled(SEXP res, SEXP norm, SEXP step, SEXP last, SEXP tol)
{
    R_xlen_t k = XLENGTH(res);
    if (XLENGTH(norm) != k || XLENGTH(step) != k || XLENGTH(last) != k) error("inconsistent QR norm lengths");
    return ScalarInteger(xtx_qr_settled(k, REAL_RO(res), REAL_RO(norm), REAL_RO(step), REAL_RO(last), asReal(tol)));
}

/* 0 for underflow, 1 when no suspect is independent, 2 when one is. */
SEXP xtx_call_qr_recheck(SEXP dg, SEXP suspects, SEXP res, SEXP norm, SEXP tol)
{
    R_xlen_t k = XLENGTH(suspects);
    if (XLENGTH(res) != k || XLENGTH(norm) != k) error("inconsistent QR norm lengths");
    return ScalarInteger(xtx_qr_recheck(REAL_RO(dg), k, INTEGER_RO(suspects), REAL_RO(res), REAL_RO(norm), asReal(tol)));
}

/* The passes over the data that factor badly conditioned columns
   (core/chol.c): list(R, W, order) to start from their cross-product G, or
   NULL. */
SEXP xtx_call_qr_split(SEXP G)
{
    int k = nrows(G);
    if (!isMatrix(G) || ncols(G) != k) error("the matrix must be square");
    SEXP out = PROTECT(allocVector(VECSXP, 3));
    SEXP R = SET_VECTOR_ELT(out, 0, allocMatrix(REALSXP, k, k));
    SEXP order = SET_VECTOR_ELT(out, 2, allocVector(INTSXP, k));
    double *w = (double *) R_alloc((size_t) k * k + 1, sizeof(double));
    int h = xtx_qr_split(k, REAL_RO(G), REAL(R), INTEGER(order), w);
    if (h >= 0) memcpy(REAL(SET_VECTOR_ELT(out, 1, allocMatrix(REALSXP, k, h))), w, sizeof(double) * (size_t) k * h);
    UNPROTECT(1);
    return h < 0 ? R_NilValue : out;
}

/* list(R, W, again) after a pass that measured P = X'(X W), or NULL. */
SEXP xtx_call_qr_pass(SEXP R, SEXP W, SEXP P, SEXP order, SEXP tol)
{
    int k = nrows(R), h = ncols(W);
    if (ncols(R) != k || nrows(W) != k || h > k || nrows(P) != k || ncols(P) != h || XLENGTH(order) != k)
        error("inconsistent QR pass dimensions");
    SEXP out = PROTECT(allocVector(VECSXP, 3));
    R = SET_VECTOR_ELT(out, 0, duplicate(R));
    W = SET_VECTOR_ELT(out, 1, duplicate(W));
    int again = xtx_qr_pass(k, h, asReal(tol), INTEGER_RO(order), REAL_RO(P), REAL(W), REAL(R));
    SET_VECTOR_ELT(out, 2, ScalarLogical(again));
    UNPROTECT(1);
    return again < 0 ? R_NilValue : out;
}

/* lm()'s rule on the columns `cols` of p from their factor A, the others
   zero: list(A, with the factor of the columns kept in its first columns,
   rank, pivot). */
SEXP xtx_call_qr_rule(SEXP A, SEXP n, SEXP tol, SEXP cols, SEXP p)
{
    int k = nrows(A), m = ncols(A), np = asInteger(p);
    if (XLENGTH(cols) != m || np < m) error("inconsistent QR factor dimensions");
    SEXP out = PROTECT(allocVector(VECSXP, 3));
    A = SET_VECTOR_ELT(out, 0, duplicate(A));
    SEXP pivot = SET_VECTOR_ELT(out, 2, allocVector(INTSXP, np));
    SET_VECTOR_ELT(out, 1, ScalarInteger(xtx_qr_rule(k, m, np, INTEGER_RO(cols), asReal(n), asReal(tol), REAL(A),
                                                     INTEGER(pivot))));
    UNPROTECT(1);
    return out;
}

SEXP xtx_call_qr_update(SEXP b, SEXP db, SEXP last)
{
    if (!isMatrix(b) || !isMatrix(db) || nrows(b) != nrows(db) || ncols(b) != ncols(db))
        error("inconsistent QR correction dimensions");
    SEXP out = PROTECT(allocVector(VECSXP, 2));
    SEXP next_b = SET_VECTOR_ELT(out, 0, allocMatrix(REALSXP, nrows(b), ncols(b)));
    double size = xtx_qr_update(nrows(b), ncols(b), REAL_RO(b), REAL_RO(db), asReal(last), REAL(next_b));
    SET_VECTOR_ELT(out, 1, ScalarReal(size));
    UNPROTECT(1);
    return out;
}

/* Pivoted Cholesky factor with the limited column pivoting of dqrdc2 (as in
   qr() and lm()): the loop is xtx_core_chol_pivot() of the shared core
   (core/chol.c), which describes the rule and the arguments; n is the
   number of rows.  Returns list(R, rank, pivot, suspects): R is p x p upper
   triangular in pivoted order, with zeros in the block of the moved
   columns' residuals; pivot and suspects are 1-based. */
SEXP xtx_chol_pivot(SEXP G_, SEXP tol_, SEXP n_, SEXP dres_)
{
    int p = nrows(G_);
    if (ncols(G_) != p || XLENGTH(dres_) != p) error("internal error: G must be p x p, with p residuals");
    double n = asReal(n_);
    int p1 = p > 0 ? p : 1;
    int *sus = (int *) R_alloc(p1, sizeof(int));
    SEXP out = PROTECT(allocVector(VECSXP, 4));
    SEXP Rout = SET_VECTOR_ELT(out, 0, allocMatrix(REALSXP, p, p));
    int *pv = INTEGER(SET_VECTOR_ELT(out, 2, allocVector(INTSXP, p)));
    int nsus = 0;
    int k = xtx_core_chol_pivot(p, REAL_RO(G_), asReal(tol_), n, REAL_RO(dres_),
				REAL(Rout), pv, sus, &nsus);
    SET_VECTOR_ELT(out, 1, ScalarInteger(k));
    int *sv = INTEGER(SET_VECTOR_ELT(out, 3, allocVector(INTSXP, nsus)));
    for (int q = 0; q < nsus; q++) sv[q] = sus[q];
    UNPROTECT(1);
    return out;
}
