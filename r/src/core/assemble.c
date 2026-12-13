/*
 *  XtX core: assembly of remote designs: X'X, X'y and column sums from the sums an SQL scan returns by cell of the terms' factors
 *  (Kata 3x7y; see xtx_core.h and notes/remote-shared-sql.md).
 *
 *  The scan of the database gives, for a pair of terms, the sums of w N_u N_v by cell of the factors' levels: the moments that
 *  xtx_core_struct_gram() accumulates from rows (its first phase), and that gram_block() contracts with the contrasts (its second).
 *  Two ways from the cells to the contraction, chosen for each pair of terms:
 *
 *   - when the dense table of the pair's cells (the moments' layout) has at most `cap` doubles, the cells are added to
 *     the table and the contraction of the in-memory kernels is called on it: the products are those the in-memory path
 *     computes from the same sums;
 *   - else each cell is added straight into the block of X'X: its sum times one entry of the contrasts of each side
 *     (one addition per cell with treatment contrasts).  The memory follows the cells returned, not the product of the
 *     levels of the two terms.  It needs only the contrast entries of each level, so it works for any contrast matrix:
 *     a term whose factors' contrasts the host does not have one by one is a "general" term with its contrast matrix
 *     as a whole, and its pairs always go this way.
 *
 *  X'y and the sums by group have the same two ways.
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

#include "xtx_core.h"

#include <stdlib.h>
#include <string.h>
#include <limits.h>

/* See bench/compression/ANALYSIS.md. Column sums save no products.
   Cross-products save quadratic work in the number of numeric columns.
   Fits (R only) have different costs: repeated IRLS passes for glm, a
   second pass for weighted least squares. Keep the provisional product
   cutoff and the weighted-fit cutoff together. */
int xtx_core_compress_plan(const char *op, double rows, double user_ratio, double max_cells,
                           xtx_compression *plan)
{
    if (!strcmp(op, "colsums") || rows < 2) return 0;
    int products = !strcmp(op, "products"), weighted = !strcmp(op, "wlm");
    double ratio;
    if (products) ratio = 1e-2;
    else if (!strcmp(op, "glm")) ratio = 0.2;
    else if (weighted || !strcmp(op, "lm")) ratio = 1e-3;
    else return -1;
    plan->numeric = products || weighted ? 8 : 0;
    plan->ratio = fmin(user_ratio, ratio);
    plan->cap = fmin(rows / 2, max_cells);
    return 1;
}

int xtx_core_compress_ok(double cells, double rows, double ratio, double max_cells)
{
    return cells <= ratio * rows && cells <= max_cells;
}

static inline size_t at_least_one(xtx_len n)
{
    return n > 0 ? (size_t) n : 1;
}

static double table_cap(const xtx_rdesign *D)
{
    return D->cap > 0 ? D->cap : XTX_TABLE_CAP;
}

/* Offset of numeric product u among the term's columns (as in structured.c). */
static int num_offset(const sterm *T, int u)
{
    int part = 0;
    for (int q = 0; q < T->nn; q++) {
	part += (u % T->nnc[q]) * T->nstride[q];
	u /= T->nnc[q];
    }
    return part;
}

/* Does the term have its contrasts one by one (and sizes the kernels
   take), so that its pairs can go through the dense table? */
static int factored(const xtx_rdesign *D, int t)
{
    const sterm *T = &D->t[t];
    return !(D->C && D->C[t]) && T->L > 0 && T->ns > 0 && T->kc > 0;
}

/* The level of a cell in term T's factors (0-based, the first factor
   fastest), or -1 when a code is outside 1 .. L or missing.  lv: the level
   of each factor, when not NULL. */
static xtx_len cell_level(const xtx_rdesign *D, const sterm *T, const int *const *code, xtx_len i, int *lv)
{
    xtx_len F = 0, stride = 1;
    for (int f = 0; f < T->nf; f++) {
	if (T->fvar[f] < 0 || T->fvar[f] >= D->nvar)
	    xtx_error("internal error: a factor of a term is not a variable of the design");
	const int *c = code[T->fvar[f]];
	if (!c) xtx_error("internal error: the cells do not carry the codes of variable %d", T->fvar[f] + 1);
	int a = c[i];
	if (a < 1 || a > T->nrc[f]) return -1;
	if (lv) lv[f] = a - 1;
	F += (xtx_len) (a - 1) * stride;
	stride *= T->nrc[f];
    }
    return F;
}

/* ------------------------------------------------------------------------
   Contrast entries by level, for adding cells one by one.
   ------------------------------------------------------------------------ */

typedef struct {
    int ready;
    /* a term with its contrasts: per factor, the non-zero entries of each
       level (CSR by level: offsets, column of the contrast, value) */
    int **rp, **ri;
    double **rv;
    /* a general term: the same for the levels of the term, with the
       columns of the design */
    xtx_len *gp;
    int *gi;
    double *gv;
} rrows;

/* Two buffers to build the entries of one level (the product of the
   factors' entries). */
typedef struct {
    xtx_len cap;
    int *c0, *c1;
    double *v0, *v1;
} rwork;

static void work_ensure(rwork *W, xtx_len need, xtx_len keep)
{
    if (need <= W->cap) return;
    xtx_len cap = W->cap > 0 ? W->cap : 16;
    while (cap < need) cap *= 2;
    int *c0 = (int *) xtx_alloc((size_t) cap, sizeof(int)), *c1 = (int *) xtx_alloc((size_t) cap, sizeof(int));
    double *v0 = (double *) xtx_alloc((size_t) cap, sizeof(double)), *v1 = (double *) xtx_alloc((size_t) cap, sizeof(double));
    if (keep > 0) {
	memcpy(c0, W->c0, sizeof(int) * (size_t) keep);
	memcpy(v0, W->v0, sizeof(double) * (size_t) keep);
    }
    W->c0 = c0; W->c1 = c1; W->v0 = v0; W->v1 = v1; W->cap = cap;
}

/* The non-zero entries of the l x k column-major matrix A by row. */
static void by_row(const double *A, int l, int k, int **rp_, int **ri_, double **rv_)
{
    int *rp = (int *) xtx_alloc((size_t) l + 1, sizeof(int));
    memset(rp, 0, sizeof(int) * ((size_t) l + 1));
    xtx_len nnz = 0;
    for (int j = 0; j < k; j++)
	for (int a = 0; a < l; a++)
	    if (A[a + (xtx_len) l * j] != 0.0) { rp[a + 1]++; nnz++; }
    if (nnz > INT_MAX) xtx_error("the contrasts of a term are too large");
    for (int a = 0; a < l; a++) rp[a + 1] += rp[a];
    int *ri = (int *) xtx_alloc(at_least_one(nnz), sizeof(int)), *cur = (int *) xtx_alloc((size_t) l + 1, sizeof(int));
    double *rv = (double *) xtx_alloc(at_least_one(nnz), sizeof(double));
    memcpy(cur, rp, sizeof(int) * (size_t) l);
    for (int j = 0; j < k; j++)
	for (int a = 0; a < l; a++) {
	    double v = A[a + (xtx_len) l * j];
	    if (v == 0.0) continue;
	    ri[cur[a]] = j;
	    rv[cur[a]++] = v;
	}
    *rp_ = rp; *ri_ = ri; *rv_ = rv;
}

/* by_row() of an index map. */
static void by_row_map(const int *map, int l, int **rp_, int **ri_, double **rv_)
{
    int *rp = (int *) xtx_alloc((size_t) l + 1, sizeof(int));
    int *ri = (int *) xtx_alloc(at_least_one(l), sizeof(int));
    double *rv = (double *) xtx_alloc(at_least_one(l), sizeof(double));
    int nnz = 0;
    for (int a = 0; a < l; a++) {
	rp[a] = nnz;
	if (map[a] >= 0) { ri[nnz] = map[a]; rv[nnz++] = 1.0; }
    }
    rp[l] = nnz;
    *rp_ = rp; *ri_ = ri; *rv_ = rv;
}

static void rows_prepare(const xtx_rdesign *D, rrows *R, int t)
{
    if (R->ready) return;
    const sterm *T = &D->t[t];
    if (D->C && D->C[t]) {
	/* the levels of the term as rows of C: its entries, at the design's columns */
	xtx_len L = 1;
	for (int f = 0; f < T->nf; f++) L *= T->nrc[f];
	const double *C = D->C[t];
	int count = T->count;
	xtx_len *gp = (xtx_len *) xtx_alloc((size_t) L + 1, sizeof(xtx_len));
	memset(gp, 0, sizeof(xtx_len) * ((size_t) L + 1));
	xtx_len nnz = 0;
	for (int j = 0; j < count; j++)
	    for (xtx_len a = 0; a < L; a++)
		if (C[a + L * j] != 0.0) { gp[a + 1]++; nnz++; }
	for (xtx_len a = 0; a < L; a++) gp[a + 1] += gp[a];
	int *gi = (int *) xtx_alloc(at_least_one(nnz), sizeof(int));
	double *gv = (double *) xtx_alloc(at_least_one(nnz), sizeof(double));
	xtx_len *cur = (xtx_len *) xtx_alloc((size_t) L + 1, sizeof(xtx_len));
	memcpy(cur, gp, sizeof(xtx_len) * (size_t) L);
	for (int j = 0; j < count; j++)
	    for (xtx_len a = 0; a < L; a++) {
		double v = C[a + L * j];
		if (v == 0.0) continue;
		gi[cur[a]] = T->off + j;
		gv[cur[a]++] = v;
	    }
	R->gp = gp; R->gi = gi; R->gv = gv;
    } else {
	int nf = T->nf > 0 ? T->nf : 1;
	R->rp = (int **) xtx_alloc(nf, sizeof(int *));
	R->ri = (int **) xtx_alloc(nf, sizeof(int *));
	R->rv = (double **) xtx_alloc(nf, sizeof(double *));
	for (int f = 0; f < T->nf; f++) {
	    if (T->cm[f]) by_row(T->cm[f], T->nrc[f], T->fnc[f], &R->rp[f], &R->ri[f], &R->rv[f]);
	    else by_row_map(T->cmap[f], T->nrc[f], &R->rp[f], &R->ri[f], &R->rv[f]);
	}
    }
    R->ready = 1;
}

/* The entries of the cell's level of term t, numeric product u: the
   columns of the design and the values (the contrast entries).  Returns
   their number (0: none), or -1 when the cell has no level. */
static xtx_len level_entries(const xtx_rdesign *D, rrows *R, rwork *W, int t, int u,
			     const int *const *code, xtx_len i, const int **cols, const double **vals)
{
    const sterm *T = &D->t[t];
    int lv[SMAXC];
    xtx_len F = cell_level(D, T, code, i, lv);
    if (F < 0) return -1;
    if (D->C && D->C[t]) {
	*cols = R->gi + R->gp[F];
	*vals = R->gv + R->gp[F];
	return R->gp[F + 1] - R->gp[F];
    }
    work_ensure(W, 1, 0);
    W->c0[0] = T->off + num_offset(T, u);
    W->v0[0] = 1.0;
    xtx_len n = 1;
    for (int f = 0; f < T->nf; f++) {
	int a = lv[f], q0 = R->rp[f][a], q1 = R->rp[f][a + 1];
	xtx_len cnt = q1 - q0;
	if (cnt == 0) return 0;
	work_ensure(W, n * cnt, n);
	xtx_len w = 0;
	for (xtx_len e = 0; e < n; e++)
	    for (int q = q0; q < q1; q++, w++) {
		W->c1[w] = W->c0[e] + R->ri[f][q] * T->fstride[f];
		W->v1[w] = W->v0[e] * R->rv[f][q];
	    }
	int *c = W->c0; W->c0 = W->c1; W->c1 = c;
	double *v = W->v0; W->v0 = W->v1; W->v1 = v;
	n = w;
    }
    *cols = W->c0;
    *vals = W->v0;
    return n;
}

/* ------------------------------------------------------------------------
   Items by term or pair of terms.
   ------------------------------------------------------------------------ */

typedef struct {
    xtx_len key;
    int idx;
} ikey;

static int ikey_cmp(const void *a, const void *b)
{
    const ikey *x = (const ikey *) a, *y = (const ikey *) b;
    if (x->key != y->key) return x->key < y->key ? -1 : 1;
    return x->idx < y->idx ? -1 : x->idx > y->idx;
}

static void check_term(const xtx_rdesign *D, int t)
{
    if (t < 0 || t >= D->nt) xtx_error("internal error: a sum of a term that the design does not have");
}

/* ------------------------------------------------------------------------
   X'X
   ------------------------------------------------------------------------ */

/* The cells of one item added into the block of terms (A, u), (B, v). */
static void gram_cells_direct(const xtx_rdesign *D, rrows *RA, rrows *RB, rwork *W, int A, int u, int B, int v,
			      const xtx_ritem *x, double *G)
{
    int p = D->p;
    int samepart = A == B && u == v;
    const int *ca, *cb;
    const double *va, *vb;
    for (xtx_len i = 0; i < x->n; i++) {
	double m = x->m[i];
	if (m == 0.0) continue;
	xtx_len na = level_entries(D, RA, &W[0], A, u, x->code, i, &ca, &va);
	if (na <= 0) continue;
	xtx_len nb = level_entries(D, RB, &W[1], B, v, x->code, i, &cb, &vb);
	if (nb <= 0) continue;
	for (xtx_len a = 0; a < na; a++) {
	    double ma = m * va[a];
	    for (xtx_len b = 0; b < nb; b++) {
		double e = ma * vb[b];
		G[ca[a] + (xtx_len) p * cb[b]] += e;
		if (!samepart) G[cb[b] + (xtx_len) p * ca[a]] += e;
	    }
	}
    }
}

void xtx_core_remote_gram(xtx_rdesign *D, int ni, const xtx_ritem *it, double *G)
{
    int p = D->p;
    if (p > 0) memset(G, 0, sizeof(double) * (size_t) p * p);
    D->ndense = D->ndirect = 0;
    if (ni <= 0) return;
    void *mark = xtx_mark();
    double cap = table_cap(D);
    ikey *ord = (ikey *) xtx_alloc((size_t) ni, sizeof(ikey));
    for (int j = 0; j < ni; j++) {
	check_term(D, it[j].t1);
	check_term(D, it[j].t2);
	int s = it[j].t1 < it[j].t2 ? it[j].t1 : it[j].t2, t = it[j].t1 < it[j].t2 ? it[j].t2 : it[j].t1;
	ord[j].key = (xtx_len) s * D->nt + t;
	ord[j].idx = j;
    }
    qsort(ord, (size_t) ni, sizeof(ikey), ikey_cmp);
    rrows *R = (rrows *) xtx_alloc(at_least_one(D->nt), sizeof(rrows));
    memset(R, 0, sizeof(rrows) * at_least_one(D->nt));
    rwork W[2];
    memset(W, 0, sizeof(W));
    for (int j0 = 0; j0 < ni; ) {
	int j1 = j0;
	while (j1 < ni && ord[j1].key == ord[j0].key) j1++;
	int s = (int) (ord[j0].key / D->nt), t = (int) (ord[j0].key % D->nt);
	const sterm *A = &D->t[s], *B = &D->t[t];
	int same = s == t;
	int nx = 0, xpos[SMAXC], xstr[SMAXC];
	double len = 0.0;
	int dense = factored(D, s) && factored(D, t);
	int Lx = 1;
	if (dense) {
	    if (!same) Lx = xtx_core_extra_factors(A, B, &nx, xpos, xstr);
	    len = same ? (double) A->L * A->ns * A->ns : (double) A->L * Lx * A->ns * B->ns;
	    if (!(len <= cap)) dense = 0;
	}
	if (dense) {
	    void *m2 = xtx_mark();
	    xtx_len ln = (xtx_len) len;
	    double *M = (double *) xtx_alloc(at_least_one(ln), sizeof(double));
	    memset(M, 0, sizeof(double) * (size_t) ln);
	    xtx_len Ls = A->L, LL = same ? Ls : Ls * Lx;
	    int ns = A->ns, nt = B->ns;
	    for (int j = j0; j < j1; j++) {
		const xtx_ritem *x = &it[ord[j].idx];
		int u = x->u1, v = x->u2;
		if (!same && x->t1 != s) { u = x->u2; v = x->u1; }
		if (u < 0 || u >= ns || v < 0 || v >= nt)
		    xtx_error("internal error: a numeric product that the term does not have");
		for (xtx_len i = 0; i < x->n; i++) {
		    xtx_len F = cell_level(D, A, x->code, i, NULL);
		    if (F < 0) continue;
		    if (!same) {
			xtx_len Fx = 0;
			int ok = 1;
			for (int c = 0; c < nx && ok; c++) {
			    int g = xpos[c];
			    const int *code = x->code[B->fvar[g]];
			    if (!code) xtx_error("internal error: the cells do not carry the codes of variable %d", B->fvar[g] + 1);
			    int a = code[i];
			    if (a < 1 || a > B->nrc[g]) ok = 0;
			    else Fx += (xtx_len) (a - 1) * xstr[c];
			}
			if (!ok) continue;
			F += Ls * Fx;
		    }
		    M[F + LL * (u + (xtx_len) ns * v)] += x->m[i];
		    if (same && u != v) M[F + LL * (v + (xtx_len) ns * u)] += x->m[i];
		}
	    }
	    xtx_core_gram_block(A, B, same, M, nx, xpos, G, p);
	    xtx_release(m2);
	    D->ndense++;
	} else {
	    rows_prepare(D, &R[s], s);
	    rows_prepare(D, &R[t], t);
	    for (int j = j0; j < j1; j++) {
		const xtx_ritem *x = &it[ord[j].idx];
		if (x->t1 == s) gram_cells_direct(D, &R[s], &R[t], W, s, x->u1, t, x->u2, x, G);
		else gram_cells_direct(D, &R[s], &R[t], W, s, x->u2, t, x->u1, x, G);
	    }
	    D->ndirect++;
	}
	j0 = j1;
    }
    xtx_release(mark);
}

/* ------------------------------------------------------------------------
   X'y
   ------------------------------------------------------------------------ */

void xtx_core_remote_xty(xtx_rdesign *D, int K, int ni, const xtx_ritem *it, double *out)
{
    int p = D->p;
    if (p > 0 && K > 0) memset(out, 0, sizeof(double) * (size_t) p * K);
    D->ndense = D->ndirect = 0;
    if (ni <= 0) return;
    void *mark = xtx_mark();
    double cap = table_cap(D);
    ikey *ord = (ikey *) xtx_alloc((size_t) ni, sizeof(ikey));
    for (int j = 0; j < ni; j++) {
	check_term(D, it[j].t1);
	if (it[j].k < 0 || it[j].k >= K) xtx_error("internal error: a response that the product does not have");
	ord[j].key = it[j].t1;
	ord[j].idx = j;
    }
    qsort(ord, (size_t) ni, sizeof(ikey), ikey_cmp);
    rrows *R = (rrows *) xtx_alloc(at_least_one(D->nt), sizeof(rrows));
    memset(R, 0, sizeof(rrows) * at_least_one(D->nt));
    rwork W;
    memset(&W, 0, sizeof(W));
    for (int j0 = 0; j0 < ni; ) {
	int j1 = j0;
	while (j1 < ni && ord[j1].key == ord[j0].key) j1++;
	int t = (int) ord[j0].key;
	const sterm *T = &D->t[t];
	int dense = factored(D, t) && (double) T->L * T->ns * K <= cap;
	if (dense) {
	    void *m2 = xtx_mark();
	    xtx_len L = T->L, ln = L * T->ns * K;
	    double *M = (double *) xtx_alloc(at_least_one(ln), sizeof(double));
	    memset(M, 0, sizeof(double) * (size_t) ln);
	    for (int j = j0; j < j1; j++) {
		const xtx_ritem *x = &it[ord[j].idx];
		if (x->u1 < 0 || x->u1 >= T->ns) xtx_error("internal error: a numeric product that the term does not have");
		for (xtx_len i = 0; i < x->n; i++) {
		    xtx_len F = cell_level(D, T, x->code, i, NULL);
		    if (F < 0) continue;
		    M[F + L * (x->u1 + (xtx_len) T->ns * x->k)] += x->m[i];
		}
	    }
	    xtx_core_xty_term(T, M, K, p, out);
	    xtx_release(m2);
	    D->ndense++;
	} else {
	    rows_prepare(D, &R[t], t);
	    const int *cc;
	    const double *vv;
	    for (int j = j0; j < j1; j++) {
		const xtx_ritem *x = &it[ord[j].idx];
		for (xtx_len i = 0; i < x->n; i++) {
		    double m = x->m[i];
		    if (m == 0.0) continue;
		    xtx_len n = level_entries(D, &R[t], &W, t, x->u1, x->code, i, &cc, &vv);
		    for (xtx_len e = 0; e < n; e++) out[cc[e] + (xtx_len) p * x->k] += m * vv[e];
		}
	    }
	    D->ndirect++;
	}
	j0 = j1;
    }
    xtx_release(mark);
}

/* ------------------------------------------------------------------------
   Sums by group
   ------------------------------------------------------------------------ */

void xtx_core_remote_gsum(xtx_rdesign *D, int G, int ni, const xtx_ritem *it, double *out)
{
    int p = D->p;
    if (p > 0 && G > 0) memset(out, 0, sizeof(double) * (size_t) p * G);
    D->ndense = D->ndirect = 0;
    if (ni <= 0 || G <= 0) return;
    void *mark = xtx_mark();
    /* one table for all the terms and groups, in the layout of
       xtx_core_struct_gsum(): per group, the sum of the weights, then the
       cells of each term with a component, [L, ns] */
    int dense = 1;
    double Q = 1.0;
    for (int t = 0; t < D->nt && dense; t++) {
	const sterm *T = &D->t[t];
	if (!factored(D, t)) { dense = 0; break; }
	if (T->nf + T->nn > 0) Q += (double) T->L * T->ns;
    }
    if (dense && Q * G > table_cap(D)) dense = 0;
    for (int j = 0; j < ni; j++) {
	check_term(D, it[j].t1);
	if (!it[j].grp) xtx_error("internal error: cells with no groups");
    }
    if (dense) {
	xtx_len q = (xtx_len) Q;
	xtx_len *q0 = (xtx_len *) xtx_alloc(at_least_one(D->nt), sizeof(xtx_len));
	xtx_len pos = 1;
	for (int t = 0; t < D->nt; t++) {
	    const sterm *T = &D->t[t];
	    q0[t] = 0;
	    if (T->nf + T->nn == 0) continue;
	    q0[t] = pos;
	    pos += (xtx_len) T->L * T->ns;
	}
	double *M = (double *) xtx_alloc(at_least_one(q * G), sizeof(double));
	memset(M, 0, sizeof(double) * (size_t) (q * G));
	for (int j = 0; j < ni; j++) {
	    const xtx_ritem *x = &it[j];
	    const sterm *T = &D->t[x->t1];
	    for (xtx_len i = 0; i < x->n; i++) {
		int g = x->grp[i];
		if (g < 0 || g >= G) continue;
		if (T->nf + T->nn == 0) { M[q * g] += x->m[i]; continue; }
		xtx_len F = cell_level(D, T, x->code, i, NULL);
		if (F < 0) continue;
		if (x->u1 < 0 || x->u1 >= T->ns) xtx_error("internal error: a numeric product that the term does not have");
		M[q * g + q0[x->t1] + F + (xtx_len) T->L * x->u1] += x->m[i];
	    }
	}
	sctx S;
	S.n = 0; S.p = p; S.nt = D->nt; S.t = D->t;
	xtx_core_gsum_contract(&S, M, (int) q, G, out);
	D->ndense++;
    } else {
	rrows *R = (rrows *) xtx_alloc(at_least_one(D->nt), sizeof(rrows));
	memset(R, 0, sizeof(rrows) * at_least_one(D->nt));
	rwork W;
	memset(&W, 0, sizeof(W));
	const int *cc;
	const double *vv;
	for (int j = 0; j < ni; j++) {
	    const xtx_ritem *x = &it[j];
	    rows_prepare(D, &R[x->t1], x->t1);
	    for (xtx_len i = 0; i < x->n; i++) {
		int g = x->grp[i];
		double m = x->m[i];
		if (g < 0 || g >= G || m == 0.0) continue;
		xtx_len n = level_entries(D, &R[x->t1], &W, x->t1, x->u1, x->code, i, &cc, &vv);
		for (xtx_len e = 0; e < n; e++) out[g + (xtx_len) G * cc[e]] += m * vv[e];
	    }
	}
	D->ndirect++;
    }
    xtx_release(mark);
}

/* ------------------------------------------------------------------------
   Missing values
   ------------------------------------------------------------------------ */

void xtx_core_remote_na(int p, int K, const int *nacol, int nna, const int *ymiss, int naw,
			double na, double *xtx, double *xty, double *yty)
{
    if (naw) {
	if (xtx) for (xtx_len e = 0; e < (xtx_len) p * p; e++) xtx[e] = na;
	if (xty) for (xtx_len e = 0; e < (xtx_len) p * K; e++) xty[e] = na;
	if (yty) for (xtx_len e = 0; e < (xtx_len) K * K; e++) yty[e] = na;
	return;
    }
    for (int c = 0; c < nna; c++) {
	int j = nacol[c];
	if (j < 0 || j >= p) xtx_error("internal error: a missing column outside the design");
	if (xtx) for (int i = 0; i < p; i++) { xtx[i + (xtx_len) p * j] = na; xtx[j + (xtx_len) p * i] = na; }
	if (xty) for (int k = 0; k < K; k++) xty[j + (xtx_len) p * k] = na;
    }
    for (int k = 0; k < K; k++) {
	if (!ymiss || !ymiss[k]) continue;
	if (xty) for (int j = 0; j < p; j++) xty[j + (xtx_len) p * k] = na;
	if (yty) for (int l = 0; l < K; l++) { yty[k + (xtx_len) K * l] = na; yty[l + (xtx_len) K * k] = na; }
    }
}

void xtx_core_remote_na_gsum(int G, int p, const int *nacol, int nna, const int *gna, int naw,
			     double na, double *out)
{
    if (naw) {
	for (xtx_len e = 0; e < (xtx_len) G * p; e++) out[e] = na;
	return;
    }
    for (int c = 0; c < nna; c++) {
	int j = nacol[c];
	if (j < 0 || j >= p) xtx_error("internal error: a missing column outside the design");
	for (int g = 0; g < G; g++)
	    if (!gna || gna[g]) out[g + (xtx_len) G * j] = na;
    }
}

/* ---- y0cf: the design of compressed cells and their column sums ---- */

void xtx_core_cell_design(int G, int p, int np, const xtx_cellpart *part, double na, double *X)
{
    for (xtx_len e = 0; e < (xtx_len) G * p; e++) X[e] = 0.0;
    for (int t = 0; t < np; t++) {
	const xtx_cellpart *q = &part[t];
	for (int i = 0; i < G; i++) {
	    /* the level as a double, as the host computes it, then its row of C */
	    double lev = 0.0;
	    for (int s = 0; s < q->nS; s++) lev = lev + ((double) q->code[s][i] - 1) * q->strides[s];
	    int ok = lev >= 0 && lev < q->L;
	    for (int s = 0; s < q->nS && ok; s++) ok = q->code[s][i] != INT_MIN;
	    for (int j = 0; j < q->ncol; j++) {
		double v = !ok ? na : q->C ? q->C[(xtx_len) (long) lev + (xtx_len) q->L * j]
		    : q->map[(long) lev] == j ? 1.0 : 0.0;
		for (int m = 0; m < q->nM; m++) v = q->M[m][i] * v;
		xtx_len at = i + (xtx_len) G * q->col[j];
		X[at] = X[at] + v;
	    }
	}
    }
}

void xtx_core_cell_colsums(int G, int p, const double *X, const double *w, int ng, const int *grp, double *out)
{
    if (ng <= 0) {
	for (int j = 0; j < p; j++) {
	    long double s = 0.0;
	    for (int i = 0; i < G; i++) s += w ? w[i] * X[i + (xtx_len) G * j] : X[i + (xtx_len) G * j];
	    out[j] = (double) s;
	}
	return;
    }
    for (xtx_len e = 0; e < (xtx_len) ng * p; e++) out[e] = 0.0;
    for (int j = 0; j < p; j++)
	for (int i = 0; i < G; i++) {
	    double v = w ? w[i] * X[i + (xtx_len) G * j] : X[i + (xtx_len) G * j];
	    out[grp[i] + (xtx_len) ng * j] += v;
	}
}
