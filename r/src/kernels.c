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
 *  A Jacobian row is the sum of up to two scaled design rows. A
 *  subsequent scale multiplies their sum, in the order written.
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
    SEXP x, cols, base[2];
    xtx_jrows J;
} rjac;

/* R keeps one scale as a plain vector and several as a list in
   evaluation order. Only the descriptors live in call-local storage. */
xtx_scales xtx_scale_operands(SEXP s, xtx_len n)
{
    if (isNull(s)) return (xtx_scales){0};
    int many = TYPEOF(s) == VECSXP;
    if (many && ALTREP(s)) error("Expected an ordinary list of scales.");
    int count = many ? LENGTH(s) : 1;
    xtx_operand *items = (xtx_operand *) R_alloc(count, sizeof(*items));
    for (int i = 0; i < count; i++) {
        SEXP v = many ? VECTOR_ELT(s, i) : s;
        if (!isReal(v) || (XLENGTH(v) != 1 && XLENGTH(v) != n))
            error("internal error: one scale per row of the design");
        items[i] = (xtx_operand){REAL_RO(v), XLENGTH(v)};
    }
    return (xtx_scales){items, count};
}

/* A dense operand is one numeric term. This view borrows the
   checked matrix for this call, including when selecting columns. */
static SEXP jac_part(sctx *S, SEXP x, SEXP cols, SEXP extra)
{
    SEXP m = TYPEOF(x) == VECSXP ? xtx_field(x, "dense") : R_NilValue;
    if (isNull(m)) return xtx_view_sctx(S, x, cols, extra);
    /* A checked sum can wrap a plain column without attaching dimensions
       and copying it. A dense design itself must still contain a matrix. */
    if (!isReal(m) || isObject(m) || (!isMatrix(m) && (isArray(m) || isObject(x))))
        error("Invalid dense matrix.");
    xtx_len n = isMatrix(m) ? nrows(m) : XLENGTH(m);
    int p = isMatrix(m) ? ncols(m) : 1;
    if (n < 0 || p < 0 || XLENGTH(m) != (R_xlen_t) n * p) error("Invalid dense matrix.");
    S->n = n; S->p = p; S->nt = p != 0;
    S->t = (sterm *) R_alloc(1, sizeof(sterm));
    if (p) {
        xtx_core_term_begin(S->t, 0, p, 1, R_alloc(xtx_core_term_store(1), 1));
        xtx_core_term_numeric(S->t, 0, REAL_RO(m), p);
        xtx_core_term_end(S->t);
    }
    return m;
}

/* Resolve both sides before binding a product. A shared base needs the
   union of its two selectors, or the full design if either side uses it. */
static void jac_input(rjac *R, SEXP x, SEXP cols)
{
    SEXP first = TYPEOF(x) == VECSXP ? xtx_field(x, "design") : R_NilValue;
    R->x = x;
    R->cols = cols;
    R->base[0] = isNull(first) ? x : first;
    R->base[1] = isNull(first) ? R_NilValue : xtx_field(x, "design2");
}

/* Share a base only by identity, with both inputs protected. */
static SEXP bind_jac(rjac *R, int product, const rjac *previous, const rjac *next)
{
    SEXP x = R->x;
    SEXP keep = PROTECT(allocVector(VECSXP, 2));
    const xtx_rows *rows[2] = {NULL, NULL};
    int nd = isNull(R->base[1]) ? 1 : 2;
    for (int i = 0; i < nd; i++) {
        if (i && R->base[i] == R->base[0]) {
            rows[i] = rows[0];
            R->S[i] = R->S[0];
        } else if (previous) {
            for (int j = 0; j < previous->J.nd; j++) {
                if (R->base[i] != previous->base[j]) continue;
                rows[i] = previous->J.d[j];
                R->S[i] = previous->S[j];
                break;
            }
        }
        if (!rows[i]) {
            SEXP cols = R->cols, extra = R_NilValue;
            if (next && (R->base[i] == next->base[0] || R->base[i] == next->base[1])) {
                if (isNull(next->cols)) cols = R_NilValue;
                else extra = next->cols;
            }
            SET_VECTOR_ELT(keep, i, jac_part(&R->S[i], R->base[i], cols, extra));
            rows[i] = product ? xtx_rows_for_product(&R->S[i], XTX_ROWS_SEQUENTIAL, NA_REAL)
                              : xtx_rows_new(&R->S[i], XTX_ROWS_SEQUENTIAL, NA_REAL);
        }
    }
    xtx_len n = R->S[0].n;
    xtx_scales a = {0}, b = {0}, outer = {0};
    if (R->base[0] != x) a = xtx_scale_operands(xtx_field(x, "scale"), n);
    if (nd == 2) {
        b = xtx_scale_operands(xtx_field(x, "scale2"), n);
        outer = xtx_scale_operands(xtx_field(x, "outer"), n);
    }
    xtx_jrows_init(&R->J, rows[0], a, rows[1], b, outer);
    UNPROTECT(1);
    return keep;
}

static SEXP build_jac(rjac *R, SEXP x, SEXP cols, int product)
{
    jac_input(R, x, cols);
    return bind_jac(R, product, NULL, NULL);
}

static const int *rows_ptr(SEXP rows)
{
    return isNull(rows) ? NULL : INTEGER_RO(rows);
}

static R_xlen_t nrows_of(SEXP rows, R_xlen_t n)
{
    return isNull(rows) ? n : XLENGTH(rows);
}

/* 0-based columns of p from R's. */
static int *selected_cols(SEXP cols, int p)
{
    if (TYPEOF(cols) != INTSXP) error("Expected integer column indices.");
    int k = LENGTH(cols);
    const int *src = INTEGER_RO(cols);
    int *c = (int *) R_alloc(k ? k : 1, sizeof(int));
    for (int j = 0; j < k; j++) {
        if (src[j] <= 0 || src[j] > p) error("column index out of bounds");
        c[j] = src[j] - 1;
    }
    return c;
}

/* A validated base is eligible only if the core can use it as is
   after resolving scales. Dense matrices need no structured checks. */
static int product_layout_ok(const rjac *R)
{
    return R->J.nd == 1 && R->J.p && !xtx_matrix_view(&R->S[0]) && xtx_row_layout_ok(R->base[0]);
}

/* Project a whole design or the given columns. Only a gather of
   representative rows needs the full row reader at binding time. */
SEXP xtx_jac_project(SEXP x, SEXP cols, SEXP B, SEXP rows, SEXP nthreads_)
{
    int gather = !isNull(rows);
    if (gather && (TYPEOF(rows) != INTSXP || !isNull(cols))) error("Invalid projection rows.");
    rjac R;
    PROTECT(build_jac(&R, x, cols, !gather));
    if (!gather && isNull(cols) && !R.J.scale[0].count && !R.J.outer.count)
        R.J.validated = product_layout_ok(&R);
    int k = isNull(cols) ? R.J.p : LENGTH(cols);
    const int *selected = isNull(cols) ? NULL : selected_cols(cols, R.J.p);
    int K = isMatrix(B) ? ncols(B) : 1;
    if (!isReal(B) || (isArray(B) && (!isMatrix(B) || nrows(B) != k)) ||
        K < 0 || XLENGTH(B) != (R_xlen_t)k * K) error("non-conformable arguments");
    R_xlen_t n = nrows_of(rows, R.J.n);
    if (n > INT_MAX) error("Too many rows for a matrix.");
    int threads = asInteger(nthreads_);
    SEXP out = PROTECT(allocMatrix(REALSXP, (int)n, K));
    if (gather) xtx_rows_mult(&R.J, INTEGER_RO(rows), n, REAL_RO(B), K, threads, REAL(out));
    else xtx_rows_project(&R.J, selected, k, REAL_RO(B), K, threads, REAL(out));
    UNPROTECT(2);
    return out;
}

/* A selection may read the active buffers' private finite scans. It
   must never trigger validation or conversion of an inactive buffer. */
static int score_inputs(const rjac *R)
{
    SEXP opt = GetOption1(install("xtx.structured"));
    if (!isNull(opt) && (!isLogical(opt) || XLENGTH(opt) != 1 || asLogical(opt) != TRUE))
        return XTX_SCORE_GENERAL;
    SEXP frame = xtx_field(R->base[0], "vars");
    if (!xtx_owned_frame(frame)) return XTX_SCORE_GENERAL;
    SEXP slots = xtx_frame_slots(frame);
    if (isNull(slots)) return XTX_SCORE_OWNED;
    const sctx *s = R->S;
    for (int i = 0; i < s->nt; i++) {
        const sterm *t = s->t+i;
        for (int j = 0; j < t->nn; j++) {
            SEXP slot = VECTOR_ELT(slots,t->nvar[j]);
            SEXP scan = isNull(slot) ? R_NilValue : VECTOR_ELT(slot,XTX_SLOT_SCAN);
            if (!isReal(scan) || XLENGTH(scan) != XTX_SLOT_BOUNDS) return XTX_SCORE_OWNED;
        }
    }
    return XTX_SCORE_FINITE;
}

/* t(J[rows,cols]) %*% W for a matrix, a vector or NULL (a column of ones).
   Within groups returns k x (K * G), with k = length(cols) or p for NULL.
   A non-finite weight lists every column (0 * NA is NA in the dense product). */
SEXP xtx_jac_crossprod(SEXP x, SEXP cols, SEXP W, SEXP group, SEXP G_, SEXP rows, SEXP nthreads_)
{
    rjac R;
    PROTECT(build_jac(&R, x, cols, 1));
    if (isNull(rows) && isNull(cols) && !R.J.scale[0].count && !R.J.outer.count)
        R.J.validated = product_layout_ok(&R);
    if (!isNull(rows) && TYPEOF(rows) != INTSXP) error("expected integer row positions");
    R_xlen_t n = nrows_of(rows, R.J.n);
    int K = isMatrix(W) ? ncols(W) : 1;
    if (!isNull(cols) && isNull(rows) && isNull(group) && !isNull(W) && K == 1 &&
        R.J.nd == 1 && !R.J.scale[0].count && !R.J.outer.count && TYPEOF(R.base[0]) == VECSXP)
        R.J.score_inputs = score_inputs(&R);
    if (!isNull(W) && (!isReal(W) || (isArray(W) && (!isMatrix(W) || nrows(W) != n)) ||
                       K < 0 || (K && n > R_XLEN_T_MAX / K) || XLENGTH(W) != n * K))
        error("non-conformable arguments");
    if (!isNull(group) && (TYPEOF(group) != INTSXP || XLENGTH(group) != n))
        error("'group' must have one integer per row");
    const int *grp = isNull(group) ? NULL : INTEGER_RO(group);
    int k = isNull(cols) ? R.J.p : LENGTH(cols), G = grp ? asInteger(G_) : 1;
    const int *selected = isNull(cols) ? NULL : selected_cols(cols, R.J.p);
    if (G < 0 || (K && G > INT_MAX / K)) error("invalid grouped output width");
    SEXP out = PROTECT(allocMatrix(REALSXP, k, K * G));
    xtx_rows_crossprod(&R.J, selected, k, rows_ptr(rows), n, isNull(W) ? NULL : REAL_RO(W), K, grp, G,
		       asInteger(nthreads_), REAL(out));
    UNPROTECT(2);
    return out;
}

/* Use one reusable column of doubles for a plain integer or logical
   matrix. Convert missing values before the checked product, and leave
   ALTREP inputs lazy when they support element access. */
static void integer_gram_diag(SEXP x, xtx_len n, int p, const double *w, int threads, double *out)
{
    if (!n || !p) {
        xtx_clear_output(out, p);
        return;
    }
    int logical = isLogical(x);
    const int *src = ALTREP(x) ? NULL : logical ? LOGICAL_RO(x) : INTEGER_RO(x);
    double *column = (double *) R_alloc(n, sizeof(double));
    for (int j = 0; j < p; j++) {
        xtx_len offset = n * j;
        for (xtx_len i = 0; i < n; i++) {
            int value = src ? src[offset+i] : logical ? LOGICAL_ELT(x, offset+i) : INTEGER_ELT(x, offset+i);
            column[i] = value == NA_INTEGER ? NA_REAL : (double) value;
        }
        xtx_dense_gram_diag(column, n, 1, w, threads, out+j);
        R_CheckUserInterrupt();
    }
}

/* Weighted sums of squares. A design can have a column selection,
   including repeats. A plain matrix already contains its requested columns. */
SEXP xtx_jac_gram_diag(SEXP x, SEXP cols, SEXP W, SEXP nthreads_)
{
    rjac R;
    int dense = isMatrix(x) && (isReal(x) || isInteger(x) || isLogical(x));
    PROTECT(dense ? x : build_jac(&R, x, cols, 1));
    xtx_len n = dense ? nrows(x) : R.J.n;
    int p = dense ? ncols(x) : R.J.p;
    if (dense && (!isNull(cols) || n < 0 || p < 0 || XLENGTH(x) != (R_xlen_t)n * p))
        error("Invalid dense matrix.");
    if (!isNull(W) && (!isReal(W) || XLENGTH(W) != n)) error("internal error: one weight per row");
    const double *w = isNull(W) ? NULL : REAL_RO(W);
    int k = isNull(cols) ? p : LENGTH(cols), nt = asInteger(nthreads_);
    const int *selected = isNull(cols) ? NULL : selected_cols(cols, p);
    SEXP out = PROTECT(allocVector(REALSXP, k));
    if (!dense) xtx_rows_gram_diag(&R.J, selected, k, w, nt, REAL(out));
    else if (isReal(x)) xtx_dense_gram_diag(REAL_RO(x), n, p, w, nt, REAL(out));
    else integer_gram_diag(x, n, p, w, nt, REAL(out));
    UNPROTECT(2);
    return out;
}

SEXP xtx_jac_gram_mult(SEXP x, SEXP W, SEXP beta, SEXP nthreads_)
{
    rjac R;
    PROTECT(build_jac(&R, x, R_NilValue, 0));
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
    PROTECT(build_jac(&R, x, R_NilValue, 0));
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
    PROTECT(build_jac(&R, x, R_NilValue, 0));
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
    PROTECT(build_jac(&R, x, R_NilValue, 0));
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
    PROTECT(build_jac(&R, x, R_NilValue, 0));
    SEXP out = PROTECT(allocVector(LGLSXP, R.J.n));
    xtx_rows_finite(&R.J, asInteger(nthreads_), LOGICAL(out));
    UNPROTECT(2);
    return out;
}

/* diag(J V t(J)) for selected columns or selected rows, with finite V.
   When an entry of J V could overflow, compute the whole row densely
   so that 0 * Inf gives NaN as in the dense computation. */
SEXP xtx_jac_quad(SEXP x, SEXP cols, SEXP V, SEXP rows_, SEXP nthreads_)
{
    rjac R;
    PROTECT(build_jac(&R, x, cols, 0));
    int p = isNull(cols) ? R.J.p : LENGTH(cols);
    if ((!isNull(cols) && !isNull(rows_)) || !isReal(V) || !isMatrix(V) || nrows(V) != p || ncols(V) != p)
        error("Invalid quadratic form arguments");
    R_xlen_t n = nrows_of(rows_, R.J.n);
    SEXP out = PROTECT(allocVector(REALSXP, n));
    if (isNull(cols))
        xtx_rows_quad(&R.J, rows_ptr(rows_), n, REAL_RO(V), asInteger(nthreads_), REAL(out));
    else
        xtx_rows_quad_sel(&R.J, selected_cols(cols, R.J.p), p, REAL_RO(V), asInteger(nthreads_), REAL(out));
    UNPROTECT(2);
    return out;
}

/* A[, ca]' diag(w) B[, cb], per group with grp (see xtx_rows_gram_sel()):
   ca, cb 1-based columns (NULL: all); B missing: B = A (symmetric when cb
   is NULL too).  w, grp: NULL or one value per computed row.  Returns an
   na x nb matrix, or an na x nb x G array with grp. */
SEXP xtx_jac_gram_sel(SEXP a, SEXP b, SEXP ca_, SEXP cb_, SEXP W, SEXP grp_, SEXP G_, SEXP nthreads_)
{
    rjac A, B;
    int same = isNull(b) || a == b;
    jac_input(&A, a, ca_);
    jac_input(&B, isNull(b) ? a : b, isNull(b) && isNull(cb_) ? ca_ : cb_);
    PROTECT(bind_jac(&A, 1, NULL, &B));
    PROTECT(same ? R_NilValue : bind_jac(&B, 1, &A, NULL));
    if (!same && B.J.n != A.J.n) error("non-conformable arguments");
    if (isNull(ca_) && isNull(cb_)) {
        A.J.validated = product_layout_ok(&A);
        if (!same) B.J.validated = A.J.nd == 1 && B.J.nd == 1 && B.base[0] == A.base[0]
            ? A.J.validated : product_layout_ok(&B);
    }
    R_xlen_t n = A.J.n;
    if (!isNull(W) && (!isReal(W) || XLENGTH(W) != n)) error("internal error: one weight per row");
    if (!isNull(grp_) && (TYPEOF(grp_) != INTSXP || XLENGTH(grp_) != n))
        error("internal error: one group per row");
    const double *w = isNull(W) ? NULL : REAL_RO(W);
    const int *grp = isNull(grp_) ? NULL : INTEGER_RO(grp_);
    int G = grp ? asInteger(G_) : 1;
    if (G < 0) error("Invalid group count.");
    int pb = same ? A.J.p : B.J.p;
    int na = isNull(ca_) ? A.J.p : LENGTH(ca_);
    int nb = isNull(cb_) ? (isNull(b) ? na : pb) : LENGTH(cb_);
    int *ca = isNull(ca_) ? NULL : selected_cols(ca_, A.J.p);
    int *cb = same && ca_ == cb_ ? ca : isNull(cb_) ? NULL : selected_cols(cb_, pb);
    SEXP dim = PROTECT(grp ? allocVector(INTSXP, 3) : R_NilValue);
    SEXP out;
    if (grp) {
	INTEGER(dim)[0] = na; INTEGER(dim)[1] = nb; INTEGER(dim)[2] = G;
	out = PROTECT(allocArray(REALSXP, dim));
    } else {
	out = PROTECT(allocMatrix(REALSXP, na, nb));
    }
    xtx_rows_gram_sel(&A.J, ca, na, isNull(b) ? NULL : same ? &A.J : &B.J, cb, nb, w,
		      grp, G, asInteger(nthreads_), REAL(out));
    UNPROTECT(4);
    return out;
}

SEXP xtx_call_center_shift(SEXP x)
{
    return ScalarReal(xtx_center_shift(XLENGTH(x), REAL_RO(x)));
}

SEXP xtx_call_center_terms(SEXP x, SEXP vars)
{
    xtx_design D;
    sctx S;
    xtx_read_design(&D, x);
    xtx_bind_terms(&S, &D, D.vars);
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

SEXP xtx_call_center_closed(SEXP K, SEXP member, SEXP shift)
{
    int p = ncols(K);
    if (!isMatrix(K) || nrows(K) != p || !isMatrix(member) || ncols(member) != p ||
        nrows(member) != XLENGTH(shift))
        error("inconsistent QR transform dimensions");
    SEXP out = PROTECT(allocMatrix(REALSXP, p, p));
    int ok = xtx_center_closed(p, XLENGTH(shift), REAL_RO(K), INTEGER_RO(member),
                               REAL_RO(shift), REAL(out));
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
