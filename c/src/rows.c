/*
 *  XtX core: row-entry kernels for designs the structured kernels decline
 *  (Kata xrtg; see xtx_core.h).
 *
 *  Row i of the dense matrix is the intercept followed, for each term, by
 *  the product of its components' columns (numeric columns and contrast
 *  columns), the first component varying fastest.  xtx_rows_entries() lists
 *  the columns of row i that can be non-zero, with their values: each value
 *  is computed with the multiplications of the host's dense fill, in its
 *  order, so that it equals the dense matrix's entry bit for bit.  The
 *  order is a parameter because the hosts differ: R's model.matrix()
 *  multiplies the components one after the other, each new value times the
 *  running product (XTX_ROWS_SEQUENTIAL); formulaic multiplies the
 *  components with several columns, then those with one, and the two
 *  products (XTX_ROWS_FORMULAIC; see xtx_core_fill()).  A missing factor
 *  code makes every column of the term the host's missing value (`na`).
 *
 *  Zero contrast entries are skipped only when that cannot change the
 *  result: when every value in the term is finite and the running products
 *  cannot overflow (a bound is checked row by row).  Otherwise every column
 *  of the term is listed, so that 0 * Inf gives NaN as in the dense matrix.
 *  With `force`, every column of the row is listed.
 *
 *  A Jacobian row is s1[i] * x1_i + s2[i] * x2_i, where x1 and x2 are rows
 *  of two designs with the same columns (s2 and x2 optional).  Entries of
 *  the two designs are combined column by column, with the same arithmetic
 *  as the dense Jacobian, before any product is taken.
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

#include <string.h>
#include <limits.h>
#include <float.h>
#include <math.h>
#include "xtx_core.h"
#ifdef _OPENMP
#include <omp.h>
#endif

#define SAFE_BOUND (DBL_MAX / 16)
#define DENSE_BLOCK 64

typedef struct {
    int isfac, adj, nrc, nc, stride;
    const int *code;
    const double *cm;
    const int *cmap;     /* index map (cm NULL) */
    const double *num;
    const xtx_crows *cr;
} rcomp;

typedef struct {
    int ncomp, off, count;
    rcomp comp[SMAXC];
} rterm;

struct xtx_rows {
    xtx_len n;
    int p, nterm, order;
    double na;
    rterm *term;
};

/* The sparse rows of a contrast matrix (nrc x nc, column-major), built
   when the host has none cached. */
static const xtx_crows *build_crows(const double *cm, int nrc, int nc)
{
    xtx_len len = (xtx_len) nrc * nc, nnz = 0;
    for (xtx_len e = 0; e < len; e++)
	if (cm[e] != 0.0) nnz++;
    xtx_crows *cr = (xtx_crows *) xtx_alloc(1, sizeof(xtx_crows));
    double *start = (double *) xtx_alloc((size_t) nrc + 1, sizeof(double));
    int *col = (int *) xtx_alloc(nnz > 0 ? nnz : 1, sizeof(int));
    double *val = (double *) xtx_alloc(nnz > 0 ? nnz : 1, sizeof(double));
    double *rowmax = (double *) xtx_alloc(nrc > 0 ? nrc : 1, sizeof(double));
    int *rowbad = (int *) xtx_alloc(nrc > 0 ? nrc : 1, sizeof(int));
    nnz = 0;
    for (int r = 0; r < nrc; r++) {
	start[r] = (double) nnz;
	rowmax[r] = 0.0;
	rowbad[r] = 0;
	for (int j = 0; j < nc; j++) {
	    double x = cm[r + (xtx_len) j * nrc];
	    if (!isfinite(x)) rowbad[r] = 1;
	    else if (fabs(x) > rowmax[r]) rowmax[r] = fabs(x);
	    if (x != 0.0) {
		col[nnz] = j;
		val[nnz++] = x;
	    }
	}
    }
    start[nrc] = (double) nnz;
    cr->start = start; cr->col = col; cr->val = val; cr->rowmax = rowmax; cr->rowbad = rowbad;
    return cr;
}

/* The sparse rows of an index map: one entry 1 per mapped level. */
static const xtx_crows *build_crows_map(const int *map, int nrc)
{
    xtx_crows *cr = (xtx_crows *) xtx_alloc(1, sizeof(xtx_crows));
    double *start = (double *) xtx_alloc((size_t) nrc + 1, sizeof(double));
    int *col = (int *) xtx_alloc(nrc > 0 ? nrc : 1, sizeof(int));
    double *val = (double *) xtx_alloc(nrc > 0 ? nrc : 1, sizeof(double));
    double *rowmax = (double *) xtx_alloc(nrc > 0 ? nrc : 1, sizeof(double));
    int *rowbad = (int *) xtx_alloc(nrc > 0 ? nrc : 1, sizeof(int));
    int nnz = 0;
    for (int r = 0; r < nrc; r++) {
	start[r] = (double) nnz;
	rowbad[r] = 0;
	rowmax[r] = map[r] >= 0 ? 1.0 : 0.0;
	if (map[r] >= 0) {
	    col[nnz] = map[r];
	    val[nnz++] = 1.0;
	}
    }
    start[nrc] = (double) nnz;
    cr->start = start; cr->col = col; cr->val = val; cr->rowmax = rowmax; cr->rowbad = rowbad;
    return cr;
}

xtx_rows *xtx_rows_new(const sctx *S, int order, double na, xtx_crows_lookup lookup, void *arg)
{
    xtx_rows *K = (xtx_rows *) xtx_alloc(1, sizeof(xtx_rows));
    K->n = S->n;
    K->p = S->p;
    K->order = order;
    K->na = na;
    K->nterm = S->nt;
    K->term = (rterm *) xtx_alloc(S->nt > 0 ? S->nt : 1, sizeof(rterm));
    for (int t = 0; t < S->nt; t++) {
	const sterm *T = &S->t[t];
	rterm *R = &K->term[t];
	R->ncomp = T->nf + T->nn;
	R->off = T->off;
	R->count = T->count;
	int stride = 1;
	for (int c = 0; c < R->ncomp; c++) {
	    rcomp *C = &R->comp[c];
	    memset(C, 0, sizeof(rcomp));
	    int j = T->cidx[c];
	    if (T->ckind[c] == 0) {
		C->isfac = 1;
		C->code = T->code[j];
		C->adj = T->adj[j];
		C->cm = T->cm[j];
		C->cmap = T->cmap[j];
		C->nrc = T->nrc[j];
		C->nc = T->fnc[j];
		C->cr = lookup ? lookup(arg, T->fvar[j], T->fsel[j]) : NULL;
		if (!C->cr) C->cr = C->cm ? build_crows(C->cm, C->nrc, C->nc) : build_crows_map(C->cmap, C->nrc);
	    } else {
		C->num = T->num[j];
		C->nc = T->nnc[j];
	    }
	    C->stride = stride;
	    stride *= C->nc;
	}
    }
    return K;
}

xtx_len xtx_rows_n(const xtx_rows *K) { return K->n; }
int xtx_rows_p(const xtx_rows *K) { return K->p; }

/* The level (0-based row of the contrast matrix) of a factor's code at row
   i, or -1 when it is missing or out of range. */
static inline int level_of(const rcomp *C, xtx_len i)
{
    int code = C->code[i];
    if (code == INT_MIN) return -1;
    int r = code - 1 + C->adj;
    return r >= 0 && r < C->nrc ? r : -1;
}

int xtx_rows_entries(const xtx_rows *K, xtx_len i, int force, int *cols, double *vals)
{
    int m = 0;
    for (int t = 0; t < K->nterm; t++) {
	const rterm *T = &K->term[t];
	int nc = T->ncomp;
	if (nc == 0) {	/* the intercept */
	    for (int j = 0; j < T->count; j++) {
		cols[m] = T->off + j;
		vals[m++] = 1.0;
	    }
	    continue;
	}

	/* missing codes; can zero contrast entries be skipped safely? */
	int na = 0, dense = force;
	int lev[SMAXC];
	double bound = 1.0;
	for (int c = 0; c < nc; c++) {
	    const rcomp *C = &T->comp[c];
	    if (C->isfac) {
		int r = level_of(C, i);
		lev[c] = r;
		if (r < 0) {
		    na = 1;
		    continue;
		}
		if (C->cr->rowbad[r]) dense = 1;
		else bound *= (C->cr->rowmax[r] > 1.0 ? C->cr->rowmax[r] : 1.0);
	    } else {
		double mx = 0.0;
		for (int j = 0; j < C->nc; j++) {
		    double v = C->num[i + (xtx_len) j * K->n];
		    if (!isfinite(v)) dense = 1;
		    else if (fabs(v) > mx) mx = fabs(v);
		}
		bound *= (mx > 1.0 ? mx : 1.0);
	    }
	}
	if (na) {
	    for (int j = 0; j < T->count; j++) {
		cols[m] = T->off + j;
		vals[m++] = K->na;
	    }
	    continue;
	}
	/* every running product is at most `bound` in absolute value */
	if (!(bound < SAFE_BOUND)) dense = 1;

	int nch[SMAXC], pos[SMAXC];
	int empty = 0;
	for (int c = 0; c < nc; c++) {
	    const rcomp *C = &T->comp[c];
	    pos[c] = 0;
	    if (C->isfac)
		nch[c] = dense ? C->nc : (int) (C->cr->start[lev[c] + 1] - C->cr->start[lev[c]]);
	    else
		nch[c] = C->nc;
	    if (nch[c] == 0) empty = 1;
	}
	if (empty) continue;

	/* odometer, first component fastest */
	for (;;) {
	    double val = 0.0, vm = 0.0, vs = 0.0;
	    int hm = 0, hs = 0, idx = 0;
	    for (int c = 0; c < nc; c++) {
		const rcomp *C = &T->comp[c];
		int col;
		double v;
		if (C->isfac) {
		    if (dense) {
			col = pos[c];
			v = C->cm ? C->cm[lev[c] + (xtx_len) col * C->nrc]
			    : C->cmap[lev[c]] == col ? 1.0 : 0.0;
		    } else {
			xtx_len e = (xtx_len) C->cr->start[lev[c]] + pos[c];
			col = C->cr->col[e];
			v = C->cr->val[e];
		    }
		} else {
		    col = pos[c];
		    v = C->num[i + (xtx_len) col * K->n];
		}
		if (K->order == XTX_ROWS_SEQUENTIAL) {
		    /* new value times running product */
		    val = (c == 0) ? v : v * val;
		} else if (C->nc == 1) {
		    vs = hs ? vs * v : v;
		    hs = 1;
		} else {
		    vm = hm ? vm * v : v;
		    hm = 1;
		}
		idx += col * C->stride;
	    }
	    if (K->order != XTX_ROWS_SEQUENTIAL) val = hm ? (hs ? vm * vs : vm) : vs;
	    cols[m] = T->off + idx;
	    vals[m++] = val;
	    int c = 0;
	    while (c < nc && ++pos[c] == nch[c]) {
		pos[c] = 0;
		c++;
	    }
	    if (c == nc) break;
	}
    }
    return m;
}

/* ------------------------------------------------------------------------
   Jacobians
   ------------------------------------------------------------------------ */

void xtx_jrows_init(xtx_jrows *J, const xtx_rows *d1, const double *s1, xtx_len ns1,
		    const xtx_rows *d2, const double *s2, xtx_len ns2)
{
    J->d[0] = d1;
    J->scalar[0] = s1 && ns1 == 1;
    J->s[0] = s1;
    J->nd = 1;
    J->d[1] = NULL;
    J->s[1] = NULL;
    J->scalar[1] = 0;
    if (d2) {
	J->d[1] = d2;
	J->scalar[1] = s2 && ns2 == 1;
	J->s[1] = s2;
	J->nd = 2;
	if (d2->p != d1->p || d2->n != d1->n)
	    xtx_error("the two designs must have the same dimensions");
    }
    J->p = d1->p;
    J->n = d1->n;
    if (s1 && !J->scalar[0] && ns1 != J->n) xtx_error("'scale' must have one value per row");
    if (J->nd == 2 && s2 && !J->scalar[1] && ns2 != J->n)
	xtx_error("'scale2' must have one value per row");
}

typedef struct {
    int *cols;
    double *vals;
    int *where;   /* p entries, all -1 between calls */
} scratch;

static scratch *alloc_scratch(int nthreads, int p, int nd)
{
    int cap = nd * (p > 0 ? p : 1);
    scratch *S = (scratch *) xtx_alloc(nthreads, sizeof(scratch));
    for (int t = 0; t < nthreads; t++) {
	S[t].cols = (int *) xtx_alloc(cap, sizeof(int));
	S[t].vals = (double *) xtx_alloc(cap, sizeof(double));
	S[t].where = NULL;
	if (nd == 2) {
	    S[t].where = (int *) xtx_alloc(p > 0 ? p : 1, sizeof(int));
	    for (int j = 0; j < p; j++) S[t].where[j] = -1;
	}
    }
    return S;
}

/* Row i of the Jacobian, each column at most once.  The value of a column
   present in both designs is s1 * x1 + s2 * x2, as in the dense Jacobian.
   A non-finite scale lists every column of that design (Inf * 0 is NaN). */
static int jac_entries(const xtx_jrows *J, xtx_len i, int force, scratch *S)
{
    int *cols = S->cols;
    double *vals = S->vals;
    const double *s0 = J->s[0];
    double scale0 = s0 ? s0[J->scalar[0] ? 0 : i] : 1.0;
    int f0 = force || !isfinite(scale0);
    int m = xtx_rows_entries(J->d[0], i, f0, cols, vals);
    if (s0) {
	for (int u = 0; u < m; u++) vals[u] = scale0 * vals[u];
    }
    if (J->nd == 1) return m;

    const double *s1 = J->s[1];
    double scale1 = s1 ? s1[J->scalar[1] ? 0 : i] : 1.0;
    int f1 = force || !isfinite(scale1);
    int *where = S->where;
    for (int u = 0; u < m; u++) where[cols[u]] = u;
    int m2 = xtx_rows_entries(J->d[1], i, f1, cols + m, vals + m);
    int out = m;
    for (int u = m; u < m + m2; u++) {
	int c = cols[u];
	double v = s1 ? scale1 * vals[u] : vals[u];
	if (where[c] >= 0) {
	    vals[where[c]] = vals[where[c]] + v;
	} else {
	    cols[out] = c;
	    vals[out] = v;
	    where[c] = out++;
	}
    }
    for (int u = 0; u < out; u++) where[cols[u]] = -1;
    return out;
}

static inline int thread_id(void)
{
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

static inline xtx_len row_at(const int *rows, xtx_len r)
{
    return rows ? (xtx_len) rows[r] - 1 : r;
}

static void check_rows(const int *rows, xtx_len nr, xtx_len n)
{
    if (!rows) return;
    for (xtx_len k = 0; k < nr; k++)
	if (rows[k] == INT_MIN || rows[k] < 1 || rows[k] > n)
	    xtx_error("internal error: row index out of range");
}

static int any_nonfinite(const double *vals, int m)
{
    for (int u = 0; u < m; u++)
	if (!isfinite(vals[u])) return 1;
    return 0;
}

void xtx_rows_mult(const xtx_jrows *J, const int *rows, xtx_len n, const double *b, int K,
		   int nthreads_req, double *o)
{
    check_rows(rows, n, J->n);
    int p = J->p;
    xtx_len nblocks = xtx_block_count(n, DENSE_BLOCK);
    int nthreads = xtx_worker_count(nthreads_req, K == 1 ? n : nblocks);
    /* a non-finite coefficient meets the zeros of the dense row (0 * Inf) */
    int force = !xtx_core_all_finite(b, (xtx_len) p * K);
    scratch *S = alloc_scratch(nthreads, p, J->nd);

    if (K == 1) {
#ifdef _OPENMP
#pragma omp parallel for if(nthreads > 1) num_threads(nthreads) schedule(static)
#endif
	for (xtx_len i = 0; i < n; i++) {
	    scratch *St = &S[thread_id()];
	    int m = jac_entries(J, row_at(rows, i), force, St);
	    double s = 0.0;
	    for (int u = 0; u < m; u++) s += St->vals[u] * b[St->cols[u]];
	    o[i] = s;
	}
	return;
    }

    /* Several columns: B transposed (K values per row of B, contiguous),
       so that the loop over the columns of B runs over contiguous memory.
       Each output value still sums its terms in the same order.  Rows are
       computed in blocks and copied out column by column. */
    double *bt = (double *) xtx_alloc((size_t) (p > 0 ? p : 1) * K, sizeof(double));
    for (int k = 0; k < K; k++)
	for (int c = 0; c < p; c++) bt[(size_t) c * K + k] = b[c + (xtx_len) k * p];
    double *buf = (double *) xtx_alloc((size_t) nthreads * DENSE_BLOCK * K, sizeof(double));

#ifdef _OPENMP
#pragma omp parallel for if(nthreads > 1) num_threads(nthreads) schedule(static)
#endif
    for (xtx_len blk = 0; blk < nblocks; blk++) {
	int t = thread_id();
	scratch *St = &S[t];
	double *A = buf + (size_t) t * DENSE_BLOCK * K;
	xtx_len i0 = blk * DENSE_BLOCK;
	int nb = (int) (n - i0 < DENSE_BLOCK ? n - i0 : DENSE_BLOCK);
	for (int r = 0; r < nb; r++) {
	    double *acc = A + (size_t) r * K;
	    for (int k = 0; k < K; k++) acc[k] = 0.0;
	    int m = jac_entries(J, row_at(rows, i0 + r), force, St);
	    for (int u = 0; u < m; u++) {
		double v = St->vals[u];
		const double *br = bt + (size_t) St->cols[u] * K;
		for (int k = 0; k < K; k++) acc[k] += v * br[k];
	    }
	}
	for (int k = 0; k < K; k++) {
	    double *ok = o + i0 + (xtx_len) k * n;
	    for (int r = 0; r < nb; r++) ok[r] = A[(size_t) r * K + k];
	}
    }
}

/* Mean number of entries of the first rows (at most 64), for the work
   estimates of the reductions.  Computing a row's entries costs about as
   much as JAC_ROW_COST multiply-adds. */
#define JAC_ROW_COST 32.0
static double jac_head_entries(const xtx_jrows *J, const int *rows, xtx_len n, scratch *S)
{
    xtx_len k = n < 64 ? n : 64;
    double tot = 0.0;
    for (xtx_len r = 0; r < k; r++) tot += jac_entries(J, row_at(rows, r), 0, S);
    return k > 0 ? tot / (double) k : 0.0;
}

/* Rows i0 .. i1 - 1 of t(J) %*% W, added to o (p x (K * G)). */
static void jac_crossprod_rows(const xtx_jrows *J, const int *rows, const double *w,
			       const int *grp, xtx_len n, int K, int p,
			       xtx_len i0, xtx_len i1, scratch *S, double *o)
{
    for (xtx_len i = i0; i < i1; i++) {
	int g = 0;
	if (grp) {
	    g = grp[i];
	    if (g == INT_MIN) continue;
	    g -= 1;
	}
	int force = 0;
	for (int k = 0; k < K; k++)
	    if (!isfinite(w[i + (xtx_len) k * n])) force = 1;
	int m = jac_entries(J, row_at(rows, i), force, S);
	for (int k = 0; k < K; k++) {
	    double wik = w[i + (xtx_len) k * n];
	    double *ok = o + (xtx_len) (k + K * g) * p;
	    for (int u = 0; u < m; u++) ok[S->cols[u]] += S->vals[u] * wik;
	}
    }
}

void xtx_rows_crossprod(const xtx_jrows *J, const int *rows, xtx_len n, const double *w, int K,
			const int *grp, int G, int nthreads_req, double *o)
{
    check_rows(rows, n, J->n);
    int p = J->p;
    if (grp) {
	for (xtx_len i = 0; i < n; i++)
	    if (grp[i] != INT_MIN && (grp[i] < 1 || grp[i] > G))
		xtx_error("internal error: group code out of range");
    }
    xtx_len len = (xtx_len) p * K * G;
    xtx_zero(o, len);
    int T = 1;
    if (nthreads_req > 1 && n >= 2 * XTX_RED_MIN_ROWS) {
	scratch *S0 = alloc_scratch(1, p, J->nd);
	double work = (double) n * (JAC_ROW_COST + (K + 1.0) * jac_head_entries(J, rows, n, S0));
	T = xtx_reduce_threads(nthreads_req, n, work, (double) len);
    }
    scratch *S = alloc_scratch(T, p, J->nd);
    if (T == 1) {
	jac_crossprod_rows(J, rows, w, grp, n, K, p, 0, n, S, o);
	return;
    }
    double **acc = xtx_chunk_acc(o, T, len);
#ifdef _OPENMP
#pragma omp parallel for num_threads(T) schedule(static)
#endif
    for (int t = 0; t < T; t++) {
	if (t > 0) xtx_zero(acc[t], len);
	jac_crossprod_rows(J, rows, w, grp, n, K, p, xtx_chunk_start(n, T, t, 1),
			   xtx_chunk_start(n, T, t + 1, 1), &S[t], acc[t]);
    }
    xtx_combine(acc, T, len);
}

void xtx_rows_quad(const xtx_jrows *J, const int *rows, xtx_len n, const double *v,
		   int nthreads_req, double *o)
{
    check_rows(rows, n, J->n);
    int p = J->p, nthreads = xtx_worker_count(nthreads_req, n);
    double vmax = 0.0;
    for (xtx_len j = 0; j < (xtx_len) p * p; j++)
	if (fabs(v[j]) > vmax) vmax = fabs(v[j]);
    scratch *S = alloc_scratch(nthreads, p, J->nd);

#ifdef _OPENMP
#pragma omp parallel for if(nthreads > 1) num_threads(nthreads) schedule(static)
#endif
    for (xtx_len i = 0; i < n; i++) {
	scratch *St = &S[thread_id()];
	xtx_len ri = row_at(rows, i);
	int m = jac_entries(J, ri, 0, St);
	double sumabs = 0.0;
	for (int a = 0; a < m; a++) sumabs += fabs(St->vals[a]);
	if (!(sumabs * vmax < SAFE_BOUND))
	    m = jac_entries(J, ri, 1, St);   /* every column */
	const int *cols = St->cols;
	const double *vals = St->vals;
	/* the projection J V in double, like the matrix product; the final
	   sum in long double, like rowSums() */
	long double s = 0.0;
	for (int a = 0; a < m; a++) {
	    const double *va = v + (xtx_len) cols[a] * p;
	    double acc = 0.0;
	    for (int b = 0; b < m; b++) acc += vals[b] * va[cols[b]];
	    s += (long double) (vals[a] * acc);
	}
	o[i] = (double) s;
    }
}

void xtx_rows_sparse_count(const xtx_jrows *J, double *cnt)
{
    int p = J->p;
    scratch *S = alloc_scratch(1, p, J->nd);
    for (int j = 0; j <= p; j++) cnt[j] = 0.0;
    for (xtx_len i = 0; i < J->n; i++) {
	int m = jac_entries(J, i, 0, S);
	for (int u = 0; u < m; u++)
	    if (!(S->vals[u] == 0.0)) cnt[S->cols[u]] += 1.0;
    }
}

void xtx_rows_sparse_fill(const xtx_jrows *J, const int *cp, int *ii, double *xx)
{
    int p = J->p;
    scratch *S = alloc_scratch(1, p, J->nd);
    int *next = (int *) xtx_alloc(p > 0 ? p : 1, sizeof(int));
    for (int j = 0; j < p; j++) next[j] = cp[j];
    for (xtx_len i = 0; i < J->n; i++) {
	int m = jac_entries(J, i, 0, S);
	for (int u = 0; u < m; u++) {
	    double v = S->vals[u];
	    if (v == 0.0) continue;
	    int k = next[S->cols[u]]++;
	    ii[k] = (int) i;
	    xx[k] = v;
	}
    }
}

int xtx_rows_dense(const xtx_jrows *J, int nthreads_req, double *o)
{
    xtx_len n = J->n;
    xtx_len nblocks = xtx_block_count(n, DENSE_BLOCK);
    int p = J->p, nthreads = xtx_worker_count(nthreads_req, nblocks);
    scratch *S = alloc_scratch(nthreads, p, J->nd);
    double *buf = (double *) xtx_alloc((size_t) nthreads * DENSE_BLOCK * (p > 0 ? p : 1),
				       sizeof(double));
    int *nan = (int *) xtx_alloc(nthreads, sizeof(int));
    for (int t = 0; t < nthreads; t++) nan[t] = 0;

#ifdef _OPENMP
#pragma omp parallel for if(nthreads > 1) num_threads(nthreads) schedule(static)
#endif
    for (xtx_len b = 0; b < nblocks; b++) {
	int t = thread_id();
	scratch *St = &S[t];
	double *B = buf + (size_t) t * DENSE_BLOCK * p;
	xtx_len i0 = b * DENSE_BLOCK;
	int nb = (int) (n - i0 < DENSE_BLOCK ? n - i0 : DENSE_BLOCK);
	for (int r = 0; r < nb; r++) {
	    double *row = B + (size_t) r * p;
	    for (int j = 0; j < p; j++) row[j] = 0.0;
	    int m = jac_entries(J, i0 + r, 1, St);
	    for (int u = 0; u < m; u++) {
		double v = St->vals[u];
		if (isnan(v)) nan[t] = 1;
		row[St->cols[u]] = v;
	    }
	}
	for (int j = 0; j < p; j++) {
	    double *oj = o + i0 + (xtx_len) j * n;
	    for (int r = 0; r < nb; r++) oj[r] = B[(size_t) r * p + j];
	}
    }
    int any = 0;
    for (int t = 0; t < nthreads; t++) any |= nan[t];
    return any;
}

double xtx_rows_entries_mean(const xtx_jrows *J, xtx_len k)
{
    if (k > J->n) k = J->n;
    scratch *S = alloc_scratch(1, J->p, J->nd);
    double tot = 0.0;
    for (xtx_len i = 0; i < k; i++) tot += jac_entries(J, i, 0, S);
    return k > 0 ? tot / (double) k : 0.0;
}

void xtx_rows_finite(const xtx_jrows *J, int nthreads_req, int *o)
{
    xtx_len n = J->n;
    int p = J->p, nthreads = xtx_worker_count(nthreads_req, n);
    scratch *S = alloc_scratch(nthreads, p, J->nd);

#ifdef _OPENMP
#pragma omp parallel for if(nthreads > 1) num_threads(nthreads) schedule(static)
#endif
    for (xtx_len i = 0; i < n; i++) {
	scratch *St = &S[thread_id()];
	int m = jac_entries(J, i, 0, St);
	o[i] = !any_nonfinite(St->vals, m);
    }
}

/* Combine exponents before rounding a triple product when the first
   multiplication would lose range. Keep the usual order otherwise. */
static double weighted_entry(double w, double x, double y)
{
    if (!isfinite(w) || !isfinite(x) || !isfinite(y)) return (w * x) * y;
    int a, b, c;
    double u = frexp(w, &a), v = frexp(x, &b), t = frexp(y, &c);
    return ldexp((u * v) * t, a + b + c);
}

void xtx_rows_response(const xtx_jrows *J, const double *w, const double *z, double *out)
{
    scratch *S = alloc_scratch(1, J->p, J->nd);
    xtx_zero(out, J->p);
    for (xtx_len i = 0; i < J->n; i++) {
        int m = jac_entries(J, i, !isfinite(w[i]) || !isfinite(z[i]), S);
        for (int u = 0; u < m; u++)
            out[S->cols[u]] += weighted_entry(w[i], S->vals[u], z[i]);
    }
}

/* Rows r0 .. r1 - 1 of t(A) %*% diag(w) %*% B, added to o (pa x pb; the
   upper triangle only when B is missing, sym). */
static void jac_gram_rows(const xtx_jrows *A, const xtx_jrows *B, int sym, const int *rows,
			  const double *w, int pa, xtx_len r0, xtx_len r1,
			  scratch *SA, scratch *SB, double *o)
{
    for (xtx_len r = r0; r < r1; r++) {
	xtx_len i = row_at(rows, r);
	double wi = w ? w[r] : 1.0;
	int badw = !isfinite(wi);
	int ma = jac_entries(A, i, badw, SA);
	if (sym) {
	    if (!badw && any_nonfinite(SA->vals, ma))
		ma = jac_entries(A, i, 1, SA);
	    const int *c = SA->cols;
	    const double *v = SA->vals;
	    for (int u = 0; u < ma; u++) {
		int exceptional = w && (fabs(wi) > 1e100 || (wi != 0 && fabs(wi) < 1e-100)
                    || fabs(v[u]) > 1e200 || (v[u] != 0 && fabs(v[u]) < 1e-200));
		double wu = w && !exceptional ? wi * v[u] : v[u];
		for (int t = 0; t < ma; t++) {
		    if (c[t] < c[u]) continue;
		    o[c[u] + (xtx_len) c[t] * pa] += exceptional ? weighted_entry(wi, v[u], v[t]) : wu * v[t];
		}
	    }
	} else {
	    int mb = jac_entries(B, i, badw, SB);
	    if (!badw) {
		int bada = any_nonfinite(SA->vals, ma);
		int badb = any_nonfinite(SB->vals, mb);
		if (bada) mb = jac_entries(B, i, 1, SB);
		if (badb) ma = jac_entries(A, i, 1, SA);
	    }
	    for (int u = 0; u < ma; u++) {
		double wu = w ? wi * SA->vals[u] : SA->vals[u];
		int cu = SA->cols[u];
		for (int t = 0; t < mb; t++)
		    o[cu + (xtx_len) SB->cols[t] * pa] += wu * SB->vals[t];
	    }
	}
    }
}

void xtx_rows_gram(const xtx_jrows *A, const xtx_jrows *B, const int *rows, xtx_len n,
		   const double *w, int nthreads_req, double *o)
{
    int sym = B == NULL;
    if (!sym && B->n != A->n) xtx_error("non-conformable arguments");
    check_rows(rows, n, A->n);
    int pa = A->p, pb = sym ? A->p : B->p;
    xtx_len len = (xtx_len) pa * pb;
    xtx_zero(o, len);
    int T = 1;
    if (nthreads_req > 1 && n >= 2 * XTX_RED_MIN_ROWS) {
	scratch *S0 = alloc_scratch(1, pa, A->nd);
	double ma = jac_head_entries(A, rows, n, S0), mb = ma;
	if (!sym) {
	    scratch *S1 = alloc_scratch(1, pb, B->nd);
	    mb = jac_head_entries(B, rows, n, S1);
	}
	double work = (double) n * ((sym ? 1 : 2) * JAC_ROW_COST + (sym ? ma * (ma + 1) / 2 : ma * mb));
	T = xtx_reduce_threads(nthreads_req, n, work, (double) len);
    }
    scratch *SA = alloc_scratch(T, pa, A->nd);
    scratch *SB = sym ? NULL : alloc_scratch(T, pb, B->nd);
    if (T == 1) {
	jac_gram_rows(A, B, sym, rows, w, pa, 0, n, SA, SB, o);
    } else {
	double **acc = xtx_chunk_acc(o, T, len);
#ifdef _OPENMP
#pragma omp parallel for num_threads(T) schedule(static)
#endif
	for (int t = 0; t < T; t++) {
	    if (t > 0) xtx_zero(acc[t], len);
	    jac_gram_rows(A, B, sym, rows, w, pa,
			  xtx_chunk_start(n, T, t, 1), xtx_chunk_start(n, T, t + 1, 1),
			  &SA[t], sym ? NULL : &SB[t], acc[t]);
	}
	xtx_combine(acc, T, len);
    }
    if (sym) {
	for (int j = 0; j < pa; j++)
	    for (int k = j + 1; k < pa; k++)
		o[k + (xtx_len) j * pa] = o[j + (xtx_len) k * pa];
    }
}
