/*
 *  xtx: the row-entry kernels of the shared C core (core/rows.c, see
 *  core/xtx_core.h) for R.
 *
 *  build_sctx() (structured.c) gives the term structure of a design, and
 *  the core lists, row by row, the columns of the dense matrix that can be
 *  non-zero with their values.  The products are computed in the order of
 *  R's model.matrix() (XTX_ROWS_SEQUENTIAL), with exact NaN/Inf semantics
 *  (see rows.c).  What this file adds is the .Call() wrappers.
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

/* A Jacobian: one or two designs with per-row scales.  Build once per
   call on the main thread. Protect the list returned by build_jac()
   while the kernels use the coerced variables. */
typedef struct {
    sctx S[2];
    xtx_rows *rows[2];
    xtx_jrows J;
} rjac;

static const double *scale_of(SEXP s, int n, xtx_len *len)
{
    *len = isNull(s) ? 0 : XLENGTH(s);
    if (isNull(s)) return NULL;
    if (!isReal(s) || (*len != 1 && *len != n)) error("internal error: one scale per row of the design");
    return REAL_RO(s);
}

/* x: a plain design, or a combination of one or two with their scales
   (xtx_combine()). */
static SEXP build_jac(rjac *R, SEXP x)
{
    SEXP parts[2] = {x, R_NilValue}, scales[2] = {R_NilValue, R_NilValue};
    SEXP first = TYPEOF(x) == VECSXP ? xtx_field(x, "design") : R_NilValue;
    if (!isNull(first)) {
	parts[0] = first;
	parts[1] = xtx_field(x, "design2");
	scales[0] = xtx_field(x, "scale");
	scales[1] = xtx_field(x, "scale2");
    }
    SEXP keep = PROTECT(allocVector(VECSXP, 2));
    const double *s[2] = {NULL, NULL};
    xtx_len len[2] = {0, 0};
    R->rows[1] = NULL;
    for (int k = 0; k < 2 && (!k || !isNull(parts[k])); k++) {
	SET_VECTOR_ELT(keep, k, build_sctx(&R->S[k], parts[k]));
	if (k && (R->S[1].n != R->S[0].n || R->S[1].p != R->S[0].p)) error("internal error: designs of different sizes");
	R->rows[k] = xtx_rows_new(&R->S[k], XTX_ROWS_SEQUENTIAL, NA_REAL);
	s[k] = scale_of(scales[k], (int) R->S[0].n, len + k);
    }
    xtx_jrows_init(&R->J, R->rows[0], s[0], len[0], R->rows[1], s[1], len[1]);
    UNPROTECT(1);
    return keep;
}

static const int *rows_ptr(SEXP rows)
{
    return isNull(rows) ? NULL : INTEGER_RO(rows);
}

static R_xlen_t nrows_of(SEXP rows, R_xlen_t n)
{
    return isNull(rows) ? n : XLENGTH(rows);
}

/* J %*% B: returns n x K */
SEXP xtx_jac_mult(SEXP x, SEXP B, SEXP rows_, SEXP nthreads_)
{
    rjac R;
    PROTECT(build_jac(&R, x));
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
SEXP xtx_jac_crossprod(SEXP x, SEXP W, SEXP group, SEXP G_, SEXP rows_,
		      SEXP nthreads_)
{
    rjac R;
    PROTECT(build_jac(&R, x));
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

/* diag(t(J) %*% diag(w) %*% J): the weighted sums of squares of the
   columns, w NULL (ones) or one weight per computed row, any values. */
SEXP xtx_jac_gram_diag(SEXP x, SEXP W, SEXP rows_, SEXP nthreads_)
{
    rjac R;
    PROTECT(build_jac(&R, x));
    R_xlen_t n = nrows_of(rows_, R.J.n);
    const double *w = isNull(W) ? NULL : REAL_RO(W);
    if (w && XLENGTH(W) != n) error("internal error: one weight per row");
    SEXP out = PROTECT(allocVector(REALSXP, R.J.p));
    xtx_rows_gram_diag(&R.J, rows_ptr(rows_), n, w, asInteger(nthreads_), REAL(out));
    UNPROTECT(2);
    return out;
}

SEXP xtx_jac_gram_mult(SEXP x, SEXP W, SEXP beta, SEXP nthreads_)
{
    rjac R;
    PROTECT(build_jac(&R, x));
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
SEXP xtx_jac_sparse(SEXP x, SEXP nthreads_)
{
    rjac R;
    PROTECT(build_jac(&R, x));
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
SEXP xtx_jac_dense(SEXP x, SEXP nthreads_)
{
    rjac R;
    PROTECT(build_jac(&R, x));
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
SEXP xtx_jac_entries_mean(SEXP x, SEXP k_)
{
    rjac R;
    PROTECT(build_jac(&R, x));
    double m = xtx_rows_entries_mean(&R.J, (R_xlen_t) asInteger(k_));
    UNPROTECT(1);
    return ScalarReal(m);
}

/* Is every entry of each row finite?  A non-finite input lists every
   column of its term, so that Inf * 0 is seen; this also catches products
   and sums that overflow.  Returns a logical vector with one value per row. */
SEXP xtx_jac_finite(SEXP x, SEXP nthreads_)
{
    rjac R;
    PROTECT(build_jac(&R, x));
    SEXP out = PROTECT(allocVector(LGLSXP, R.J.n));
    xtx_rows_finite(&R.J, asInteger(nthreads_), LOGICAL(out));
    UNPROTECT(2);
    return out;
}

SEXP xtx_gram_select_plan(SEXP pp, SEXP na, SEXP nb)
{
    return ScalarLogical(xtx_gram_select(asReal(pp), asInteger(na), asInteger(nb)));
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

/* 0-based columns of p from R's. */
static int *selected_cols(SEXP cols, int p)
{
    int k = LENGTH(cols);
    const int *src = INTEGER_RO(cols);
    int *c = (int *) R_alloc(k ? k : 1, sizeof(int));
    for (int j = 0; j < k; j++) {
        if (src[j] <= 0 || src[j] > p) error("column index out of range");
        c[j] = src[j] - 1;
    }
    return c;
}

/* list(xb = J b, diag_xvxt = diag(J V t(J))) for the columns `cols` (1-based;
   NULL: all, of the rows `rows_`), V finite; b NULL: no xb.  When a column of
   the row's projection J V could overflow, the whole row is computed densely,
   so that 0 * Inf gives NaN as in the dense computation. */
SEXP xtx_jac_predict(SEXP x, SEXP cols, SEXP b, SEXP V, SEXP rows_, SEXP nthreads_)
{
    rjac R;
    PROTECT(build_jac(&R, x));
    int p = isNull(cols) ? R.J.p : LENGTH(cols);
    if ((!isNull(b) && (!isReal(b) || XLENGTH(b)!=p)) || !isReal(V) || !isMatrix(V) || nrows(V)!=p || ncols(V)!=p)
        error("Invalid prediction arguments");
    R_xlen_t n = nrows_of(rows_, R.J.n);
    SEXP out = PROTECT(prediction(n, b));
    double *q = REAL(VECTOR_ELT(out,1)), *xb = isNull(b) ? NULL : REAL(VECTOR_ELT(out,0));
    const double *beta = isNull(b) ? NULL : REAL_RO(b);
    if (isNull(cols))
        xtx_rows_predict(&R.J,rows_ptr(rows_),n,REAL_RO(V),asInteger(nthreads_),q,beta,xb);
    else
        xtx_rows_predict_sel(&R.J,selected_cols(cols, R.J.p),p,REAL_RO(V),NULL,asInteger(nthreads_),q,beta,xb);
    UNPROTECT(2);
    return out;
}

SEXP xtx_sub_collapse(SEXP p_, SEXP cols, SEXP B, SEXP square_)
{
    int p = asInteger(p_), square = asLogical(square_);
    if (p < 0 || !isMatrix(B) || nrows(B) != LENGTH(cols)) error("non-conformable arguments");
    SEXP out = PROTECT(allocMatrix(REALSXP, p, square ? p : ncols(B)));
    double *tmp = square ? (double *) R_alloc(p ? p : 1, sizeof(double)) : NULL;
    xtx_collapse(p, selected_cols(cols, p), nrows(B), REAL_RO(B), ncols(B), tmp, REAL(out));
    UNPROTECT(1);
    return out;
}

/* Return the requested pairs in matching order. A factor moment pass
   can also return the diagonal. Other kernels leave it to the host. */
SEXP xtx_gram_pairs(SEXP x, SEXP ia, SEXP ib, SEXP structured, SEXP threads, SEXP diagonal)
{
    int count = LENGTH(ia), nt = asInteger(threads);
    if (count != LENGTH(ib)) error("one column per row index");
    SEXP out = PROTECT(allocVector(REALSXP, count));
    rjac A;
    int dense = isMatrix(x);
    if (dense && !isReal(x)) error("expected a double matrix");
    PROTECT(dense ? R_NilValue : build_jac(&A, x));
    int p = dense ? ncols(x) : A.J.p;
    int *a = selected_cols(ia, p), *b = selected_cols(ib, p);
    int *gather = xtx_alloc(count, sizeof(int));
    int k = xtx_gram_coordinates(a, b, count, gather);
    double *values = xtx_alloc(k, sizeof(double));
    int use = !dense && asLogical(structured) == TRUE && k > 0;
    SEXP diag = PROTECT(use && asLogical(diagonal) == TRUE ? allocVector(REALSXP, p) : R_NilValue);
    double *d = isNull(diag) ? NULL : REAL(diag);
    if (dense) {
        int n = nrows(x);
        xtx_dense_gram_pairs(REAL_RO(x), n, p, 1, n, a, b, k, nt, values);
    } else if (!use || !xtx_core_struct_projection(&A.S[0], a, b, k, nt, values, d)) {
        xtx_rows_gram_pairs(&A.J, a, b, k, nt, values);
        d = NULL;
    }
    double *dst = REAL(out);
    for (int i = 0; i < count; i++) dst[i] = values[gather[i]];
    if (d && xtx_core_all_finite(d, p)) {
        SEXP both = PROTECT(allocVector(VECSXP, 2));
        SET_VECTOR_ELT(both, 0, out);
        SET_VECTOR_ELT(both, 1, diag);
        UNPROTECT(4);
        return both;
    }
    UNPROTECT(3);
    return out;
}

/* A[, ca]' diag(w) B[, cb], per group with grp (see xtx_rows_gram_sel()):
   ca, cb 1-based columns (NULL: all); B missing: B = A (symmetric when cb
   is NULL too).  w, grp: NULL or one value per computed row.  Returns an
   na x nb matrix, or an na x nb x G array with grp. */
SEXP xtx_jac_gram_sel(SEXP a, SEXP b, SEXP ca_, SEXP cb_, SEXP W, SEXP rows_, SEXP grp_, SEXP G_, SEXP nthreads_)
{
    rjac A, B;
    PROTECT(build_jac(&A, a));
    int same = isNull(b);
    PROTECT(same ? R_NilValue : build_jac(&B, b));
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
    int *ca = isNull(ca_) ? NULL : selected_cols(ca_, A.J.p);
    int *cb = isNull(cb_) ? NULL : selected_cols(cb_, pb);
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

SEXP xtx_call_selection_strategy(SEXP n, SEXP p, SEXP nr, SEXP nc, SEXP axes, SEXP dense, SEXP structured)
{
    return mkString(xtx_selection_strategy(asInteger(n), asInteger(p), asInteger(nr), asInteger(nc),
                                            asLogical(axes), asLogical(dense), asLogical(structured)));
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

SEXP xtx_call_center_terms(SEXP x, SEXP vars)
{
    xtx_design D;
    sctx S;
    xtx_read_design(&D, x);
    design_terms(&S, &D, D.vars);
    int nv = LENGTH(vars);
    SEXP out = PROTECT(allocVector(VECSXP, 2));
    SEXP K = PROTECT(allocMatrix(REALSXP, S.p, S.p));
    SEXP member = PROTECT(allocMatrix(INTSXP, nv, S.p));
    int ok = xtx_center_terms(&S, nv, INTEGER_RO(vars), REAL(K), INTEGER(member));
    SET_VECTOR_ELT(out, 0, K);
    SET_VECTOR_ELT(out, 1, member);
    UNPROTECT(3);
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

/* The factorization of a design (core/chol.c), whose products the R function
   ask(what, W) gives (NULL: no answer). */
typedef struct {
    SEXP ask;
    int k; /* the rows of W */
} qr_host;

static int qr_ask(void *host, const char *what, int m, const double *W, double *out, xtx_len size)
{
    const qr_host *a = host;
    SEXP w = PROTECT(W ? allocMatrix(REALSXP, a->k, m) : R_NilValue);
    if (W) memcpy(REAL(w), W, sizeof(double) * (size_t) XLENGTH(w));
    SEXP name = PROTECT(mkString(what)), call = PROTECT(lang3(a->ask, name, w));
    SEXP v = PROTECT(eval(call, R_GlobalEnv));
    int found = !isNull(v);
    if (found) {
	v = PROTECT(coerceVector(v, REALSXP));
	if (XLENGTH(v) != size) error("internal error: qr() expected %g values for \"%s\"", (double) size, what);
	memcpy(out, REAL_RO(v), sizeof(double) * (size_t) size);
	UNPROTECT(1);
    }
    UNPROTECT(4);
    return found;
}

/* list(rank, pivot, R, G, Rt): Rt is NULL but for a centered design; a
   negative rank tells why there is no factor. */
SEXP xtx_call_qr_factor(SEXP ask, SEXP p_, SEXP tol, SEXP remote)
{
    int p = asInteger(p_), centered;
    qr_host host = {ask, p};
    SEXP out = PROTECT(allocVector(VECSXP, 5));
    int *pivot = INTEGER(SET_VECTOR_ELT(out, 1, allocVector(INTSXP, p)));
    double *f[3];
    for (int i = 0; i < 3; i++) f[i] = REAL(SET_VECTOR_ELT(out, i + 2, allocMatrix(REALSXP, p, p)));
    int rank = xtx_qr_factor(qr_ask, &host, p, asReal(tol), asLogical(remote), f[0], pivot, f[1], f[2], &centered);
    SET_VECTOR_ELT(out, 0, ScalarInteger(rank));
    if (!centered) SET_VECTOR_ELT(out, 4, R_NilValue);
    UNPROTECT(1);
    return out;
}

/* The coefficients of the responses with X'Y = h, from the factor R; G is X'X
   for a remote design, else NULL. */
SEXP xtx_call_qr_solve(SEXP ask, SEXP R, SEXP h, SEXP G, SEXP shifted)
{
    int k = nrows(h), m = ncols(h);
    if (!isMatrix(h) || XLENGTH(R) != (R_xlen_t) k * k || (!isNull(G) && XLENGTH(G) != XLENGTH(R)))
	error("inconsistent dimensions of a factor and of its right-hand side");
    qr_host host = {ask, k};
    R = PROTECT(coerceVector(R, REALSXP));
    h = PROTECT(coerceVector(h, REALSXP));
    G = PROTECT(isNull(G) ? G : coerceVector(G, REALSXP));
    SEXP b = PROTECT(allocMatrix(REALSXP, k, m));
    xtx_qr_solve(qr_ask, &host, k, m, REAL_RO(R), isNull(G) ? NULL : REAL_RO(G), asLogical(shifted), REAL_RO(h), REAL(b));
    UNPROTECT(4);
    return b;
}
