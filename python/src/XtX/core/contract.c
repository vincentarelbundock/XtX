/*
 *  XtX core: contraction of the moments with the contrasts into finished products (Kata 3fya; see xtx_core.h).
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

#include "xtx_core.h"

#include <string.h>
#include <limits.h>

/* The scratch of one step of a product is released when the step ends. */

/* The global columns of term T: off + colmap, ns x kc. */
static int *term_columns(const sterm *T)
{
    int *m = (int *) xtx_alloc(at_least_one((xtx_len) T->ns * T->kc), sizeof(int));
    xtx_core_colmap(T, m);
    for (xtx_len e = 0; e < (xtx_len) T->ns * T->kc; e++) m[e] += T->off;
    return m;
}

/* ------------------------------------------------------------------------
   X'Y
   ------------------------------------------------------------------------ */

/* The moments of one term, [L, ns, K], contracted with its factors'
   contrasts (first factor first) into out (p x K): the rows of the
   (ns kc) x K matrix follow the term's columns. */
void xtx_core_xty_term(const sterm *T, const double *M, int K, int p, double *out)
{
    void *mark = xtx_mark();
    const double *A = M;
    xtx_len len = (xtx_len) T->L * T->ns * K;
    for (int f = 0; f < T->nf; f++) {
	int l = T->nrc[f], ka = T->fnc[f];
	xtx_len R = len / l;
	double *o = (double *) xtx_alloc(at_least_one(R * ka), sizeof(double));
	if (T->cm[f]) xtx_core_kron_mode(A, R, l, T->cm[f], ka, o);
	else xtx_core_map_mode(A, R, l, T->cmap[f], ka, o);
	A = o;
	len = R * ka;
    }
    /* A is now [ns, K, k_1, ..., k_nf]: the row of column (u, kk) of the term is u + ns kk */
    const int *cols = term_columns(T);
    double work = 0;
    for (int k = 0; k < K; k++) {
        xtx_contraction_work(&work, (double) T->ns * T->kc);
	for (int kk = 0; kk < T->kc; kk++)
	    for (int u = 0; u < T->ns; u++)
		out[cols[u + (xtx_len) T->ns * kk] + (xtx_len) p * k] =
		    A[u + (xtx_len) T->ns * (k + (xtx_len) K * kk)];
    }
    xtx_release(mark);
}

void xtx_core_xty(const sctx *S, const double *Y, int K, int nthreads, double *out)
{
    if (!Y) K = 1;
    xtx_clear_output(out, (xtx_len) S->p * K);
    void *mark = xtx_mark();
    double **mom = (double **) xtx_alloc(at_least_one(S->nt), sizeof(double *));
    for (int t = 0; t < S->nt; t++)
	mom[t] = (double *) xtx_alloc(at_least_one((xtx_len) S->t[t].L * S->t[t].ns * K), sizeof(double));
    xtx_core_struct_xty(S, Y, K, nthreads, mom);
    for (int t = 0; t < S->nt; t++) xtx_core_xty_term(&S->t[t], mom[t], K, S->p, out);
    xtx_release(mark);
}

/* ------------------------------------------------------------------------
   X B
   ------------------------------------------------------------------------ */

/* P_t = C_t B_t as [L, ns, K], B_t the term's rows of B: the coefficients
   [ns, k_1, .., k_nf, K] are put in the order [k_1, .., k_nf, ns, K] and
   each factor's mode is expanded to its levels (by a lookup when every
   level has at most one non-zero contrast entry), then the levels are
   moved first. */
double *xtx_core_mult_term(const sterm *T, const double *B, int K, int p)
{
    int ns = T->ns, kc = T->kc;
    xtx_len len = (xtx_len) ns * kc * K;
    const int *cols = term_columns(T);
    double *A = (double *) xtx_alloc(at_least_one(len), sizeof(double));
    for (int k = 0; k < K; k++)
	for (int kk = 0; kk < kc; kk++)
	    for (int u = 0; u < ns; u++)
		A[kk + (xtx_len) kc * (u + (xtx_len) ns * k)] =
		    B[cols[u + (xtx_len) ns * kk] + (xtx_len) p * k];
    if (T->nf == 0) {
	/* [1, ns, K] is [ns, K]: the order of the columns changes nothing */
	return A;
    }
    for (int f = 0; f < T->nf; f++) {
	int l = T->nrc[f], k = T->fnc[f];
	xtx_len R = len / k;
	double *o = (double *) xtx_alloc(at_least_one(R * l), sizeof(double));
	int *col = (int *) xtx_alloc(at_least_one(l), sizeof(int));
	double *val = (double *) xtx_alloc(at_least_one(l), sizeof(double));
	if (!T->cm[f]) {
	    for (int a = 0; a < l; a++) {
		col[a] = T->cmap[f][a] >= 0 ? T->cmap[f][a] : -1;
		val[a] = T->cmap[f][a] >= 0 ? 1.0 : 0.0;
	    }
	    xtx_core_selection_mode(A, R, k, l, col, val, o);
	} else if (xtx_core_selection(T->cm[f], l, k, col, val)) {
	    xtx_core_selection_mode(A, R, k, l, col, val, o);
	} else {
	    double *ct = (double *) xtx_alloc(at_least_one((xtx_len) l * k), sizeof(double));
	    for (int j = 0; j < k; j++)
		for (int a = 0; a < l; a++) ct[j + (xtx_len) k * a] = T->cm[f][a + (xtx_len) l * j];
	    xtx_core_kron_mode(A, R, k, ct, l, o);
	}
	A = o;
	len = R * l;
    }
    /* A is [ns K, L]: the table is its transpose, [L, ns K] */
    xtx_len rows = (xtx_len) ns * K, L = T->L;
    double *P = (double *) xtx_alloc(at_least_one(len), sizeof(double));
    for (xtx_len l = 0; l < L; l++)
	for (xtx_len j = 0; j < rows; j++) P[l + L * j] = A[j + rows * l];
    return P;
}

void xtx_core_mult(const sctx *S, const double *B, int K, int nthreads, double *o)
{
    void *mark = xtx_mark();
    /* A single prediction must add terms in design order, just as
       derivatives and the row fallback do, including under cancellation. */
    if (K == 1 && xtx_tiles_product(S,B,NULL,nthreads,o,NULL)) {
        xtx_release(mark);
        return;
    }
    const double **P = (const double **) xtx_alloc(at_least_one(S->nt), sizeof(double *));
    for (int t = 0; t < S->nt; t++) P[t] = xtx_core_mult_term(&S->t[t], B, K, S->p);
    xtx_core_struct_mult(S, P, K, nthreads, o);
    xtx_release(mark);
}

/* ------------------------------------------------------------------------
   diag(X V X')
   ------------------------------------------------------------------------ */

/* The Kronecker product of the term's contrasts, L x kc, the first factor
   varying fastest. */
static double *kron_contrasts(const sterm *T)
{
    int l = T->nrc[0], k = T->fnc[0];
    const double *C = xtx_core_factor_dense(T, 0);
    for (int f = 1; f < T->nf; f++) {
	int lf = T->nrc[f], kf = T->fnc[f];
	const double *Cf = xtx_core_factor_dense(T, f);
	double *N = (double *) xtx_alloc(at_least_one((xtx_len) l * lf * k * kf), sizeof(double));
	xtx_len ln = (xtx_len) l * lf;
	for (int jx = 0; jx < kf; jx++)
	    for (int jy = 0; jy < k; jy++)
		for (int ix = 0; ix < lf; ix++)
		    for (int iy = 0; iy < l; iy++)
			N[(ix * (xtx_len) l + iy) + ln * (jx * (xtx_len) k + jy)] =
			    Cf[ix + (xtx_len) lf * jx] * C[iy + (xtx_len) l * jy];
	C = N;
	l *= lf;
	k *= kf;
    }
    return (double *) C;
}

/* Sub = S[rows, cols] (nr x nc), rows and cols global columns. */
static void submatrix(const double *S, int p, const int *rows, int nr, const int *cols, int nc, double *sub)
{
    for (int j = 0; j < nc; j++)
	for (int i = 0; i < nr; i++) sub[i + (xtx_len) nr * j] = S[rows[i] + (xtx_len) p * cols[j]];
}

/* C = A B (A m x k, B k x n, column-major, leading dimensions lda, ldb, m):
   the routines R's `%*%` calls, for the same result bit for bit with an
   optimized BLAS: a product with one column is a matrix-vector product,
   one with one row is a vector-matrix one, the others dgemm. */
static void matprod(int m, int n, int k, const double *A, int lda, const double *B, int ldb, double *C)
{
    const double one = 1.0, zero = 0.0;
    if (m == 0 || n == 0 || k == 0) {
	memset(C, 0, sizeof(double) * (size_t) m * n);
	return;
    }
    if (n == 1) xtx_dgemv("N", m, k, one, A, lda, B, 1, zero, C, 1);
    else if (m == 1) xtx_dgemv("T", k, n, one, B, ldb, A, 1, zero, C, 1);
    else xtx_dgemm("N", "N", m, n, k, one, A, lda, B, ldb, zero, C, m);
}

int xtx_core_quad(const sctx *S, const double *V, double cap, int nthreads, double *o)
{
    return xtx_core_predict(S,V,cap,nthreads,o,NULL,NULL);
}

int xtx_core_predict(const sctx *S, const double *V, double cap, int nthreads, double *o,
                     const double *beta, double *xb)
{
    int nt = S->nt, p = S->p;
    /* A term with one level is numeric below: its contrast has to be a single 1. */
    for (int t = 0; t < nt; t++) {
	const sterm *T = &S->t[t];
	if (T->L != 1) continue;
	for (int f = 0; f < T->nf; f++)
	    if (T->fnc[f] != 1 || (T->cmap[f] ? T->cmap[f][0] != 0 : !T->cm[f] || T->cm[f][0] != 1.0)) return 0;
    }
    int *dcols = (int *) xtx_alloc(at_least_one(p), sizeof(int));
    int qd = xtx_core_dense_columns(S, dcols);
    int *fac = (int *) xtx_alloc(at_least_one(nt), sizeof(int));
    int nfac = 0;
    for (int t = 0; t < nt; t++) if (S->t[t].L > 1) fac[nfac++] = t;
    int np = nfac * (nfac - 1) / 2;
    double size = 0.0;
    for (int a = 0; a < nfac; a++) {
	const sterm *T = &S->t[fac[a]];
	size += (double) T->L * (T->kc + (double) T->ns * (qd + T->ns));
	for (int b = a + 1; b < nfac; b++) {
	    const sterm *U = &S->t[fac[b]];
	    size += (double) T->L * U->L * T->ns * U->ns;
	}
    }
    if (size > cap) return 0;
    void *mark = xtx_mark();
    /* the symmetric part of V */
    double *Sy = (double *) xtx_alloc(at_least_one((xtx_len) p * p), sizeof(double));
    for (int j = 0; j < p; j++)
	for (int i = 0; i < p; i++)
	    Sy[i + (xtx_len) p * j] = (V[i + (xtx_len) p * j] + V[j + (xtx_len) p * i]) / 2;
    double *Sdd = NULL;
    if (qd > 0) {
	Sdd = (double *) xtx_alloc((size_t) qd * qd, sizeof(double));
	submatrix(Sy, p, dcols, qd, dcols, qd, Sdd);
    }
    int nta = nt > 0 ? nt : 1;
    const double **atab = (const double **) xtx_alloc(nta, sizeof(double *));
    const double **stab = (const double **) xtx_alloc(nta, sizeof(double *));
    double **C = (double **) xtx_alloc(nta, sizeof(double *));
    int **cols = (int **) xtx_alloc(nta, sizeof(int *));
    for (int t = 0; t < nt; t++) atab[t] = stab[t] = NULL;
    for (int a = 0; a < nfac; a++) {
	int t = fac[a];
	const sterm *T = &S->t[t];
	int L = T->L, ns = T->ns, kc = T->kc;
	C[t] = kron_contrasts(T);
	cols[t] = term_columns(T);
	/* C' (kc x L), so that the products are matrix products as written */
	double *Ct = (double *) xtx_alloc((size_t) L * kc, sizeof(double));
	for (int j = 0; j < kc; j++)
	    for (int i = 0; i < L; i++) Ct[j + (xtx_len) kc * i] = C[t][i + (xtx_len) L * j];
	double *At = qd > 0 ? (double *) xtx_alloc((size_t) qd * L * ns, sizeof(double)) : NULL;
	double *Mt = (double *) xtx_alloc((size_t) L * ns * ns, sizeof(double));
	double *sub = (double *) xtx_alloc((size_t) (qd > kc ? qd : kc) * kc, sizeof(double));
	double *CS = (double *) xtx_alloc((size_t) L * kc, sizeof(double));
	for (int u = 0; u < ns; u++) {
	    const int *cu = cols[t] + (xtx_len) u;
	    int *cuv = (int *) xtx_alloc(kc, sizeof(int)), *cvv = (int *) xtx_alloc(kc, sizeof(int));
	    for (int k = 0; k < kc; k++) cuv[k] = cu[(xtx_len) ns * k];
	    if (qd > 0) {
		submatrix(Sy, p, dcols, qd, cuv, kc, sub);
		matprod(qd, L, kc, sub, qd, Ct, kc, At + (xtx_len) qd * L * u);
	    }
	    for (int v = 0; v < ns; v++) {
		for (int k = 0; k < kc; k++) cvv[k] = cols[t][v + (xtx_len) ns * k];
		submatrix(Sy, p, cuv, kc, cvv, kc, sub);
		matprod(L, kc, kc, C[t], L, sub, kc, CS);
		double *m = Mt + (xtx_len) L * (u + (xtx_len) ns * v);
		/* rowSums() of the elementwise product: accumulated in long double, in column order */
		for (int i = 0; i < L; i++) {
		    long double acc = 0.0L;
		    for (int k = 0; k < kc; k++) {
			double pr = CS[i + (xtx_len) L * k] * C[t][i + (xtx_len) L * k];
			acc += pr;
		    }
		    m[i] = (double) acc;
		}
	    }
	}
	atab[t] = At;
	stab[t] = Mt;
    }
    int *pairs = (int *) xtx_alloc(at_least_one(2 * (xtx_len) np), sizeof(int));
    const double **ptab = (const double **) xtx_alloc(at_least_one(np), sizeof(double *));
    int j = 0;
    for (int a = 0; a < nfac; a++)
	for (int b = a + 1; b < nfac; b++, j++) {
	    int s = fac[a], t = fac[b];
	    const sterm *Ts = &S->t[s], *Tt = &S->t[t];
	    int Ls = Ts->L, Lt = Tt->L, kcs = Ts->kc, kct = Tt->kc;
	    pairs[2 * j] = s;
	    pairs[2 * j + 1] = t;
	    double *M = (double *) xtx_alloc((size_t) Ls * Lt * Ts->ns * Tt->ns, sizeof(double));
	    double *Ctt = (double *) xtx_alloc((size_t) Lt * kct, sizeof(double));
	    for (int c = 0; c < kct; c++)
		for (int i = 0; i < Lt; i++) Ctt[c + (xtx_len) kct * i] = C[t][i + (xtx_len) Lt * c];
	    double *sub = (double *) xtx_alloc((size_t) kcs * kct, sizeof(double));
	    double *CS = (double *) xtx_alloc((size_t) Ls * kct, sizeof(double));
	    int *cu = (int *) xtx_alloc(kcs, sizeof(int)), *cv = (int *) xtx_alloc(kct, sizeof(int));
	    for (int u = 0; u < Ts->ns; u++) {
		for (int k = 0; k < kcs; k++) cu[k] = cols[s][u + (xtx_len) Ts->ns * k];
		for (int v = 0; v < Tt->ns; v++) {
		    for (int k = 0; k < kct; k++) cv[k] = cols[t][v + (xtx_len) Tt->ns * k];
		    submatrix(Sy, p, cu, kcs, cv, kct, sub);
		    matprod(Ls, kct, kcs, C[s], Ls, sub, kcs, CS);
		    matprod(Ls, Lt, kct, CS, Ls, Ctt, kct, M + (xtx_len) Ls * Lt * (u + (xtx_len) Ts->ns * v));
		}
	    }
	    ptab[j] = M;
	}
    const double **coef = NULL;
    if (beta) {
        coef = xtx_alloc(nta,sizeof(double *));
        for (int t = 0; t < nt; t++) coef[t] = xtx_core_mult_term(&S->t[t],beta,1,p);
    }
    xtx_core_struct_predict(S, Sdd, atab, stab, np, pairs, ptab, nthreads, o, coef, xb);
    xtx_release(mark);
    return 1;
}

int xtx_core_quad_sparse_rows(const sctx *S)
{
    if (S->p < 128) return 0;
    double entries = 0.0;
    for (int t = 0; t < S->nt; t++) {
	const sterm *T = &S->t[t];
	double support = T->ns;
	for (int f = 0; f < T->nf; f++) {
	    int mx = 0;
	    if (!T->cm[f]) {
		/* an index map: one entry at most per level */
		for (int a = 0; a < T->nrc[f] && !mx; a++) if (T->cmap[f][a] >= 0) mx = 1;
		support *= mx;
		continue;
	    }
	    for (int a = 0; a < T->nrc[f]; a++) {
		int c = 0;
		for (int j = 0; j < T->fnc[f]; j++)
		    if (T->cm[f][a + (xtx_len) T->nrc[f] * j] != 0.0) c++;
		if (c > mx) mx = c;
	    }
	    support *= mx;
	}
	entries += support;
	if (entries * entries > S->p) break;
    }
    return entries * entries <= S->p;
}

/* ------------------------------------------------------------------------
   Grouped sums
   ------------------------------------------------------------------------ */

/* The non-zero entries of the term's combined contrast matrix C_t (the
   Kronecker product of its contrasts, first factor fastest), by column:
   cp (kc + 1 offsets), ci (the level) and cx (the value), the levels
   ascending within a column.  An entry is the product of the factors'
   entries, the later factors' on the left. */
/* The non-zero entries of factor f's contrasts by column: p (k + 1
   offsets), i (the levels, ascending within a column) and x (the values). */
static xtx_len factor_csc(const sterm *T, int f, int **p_, int **i_, double **x_)
{
    int k = T->fnc[f], l = T->nrc[f];
    const double *C = T->cm[f];
    const int *map = T->cmap[f];
    int *p = (int *) xtx_alloc((size_t) k + 1, sizeof(int));
    xtx_len n = 0;
    if (C) {
	for (int j = 0; j < k; j++) {
	    p[j] = (int) n;
	    for (int a = 0; a < l; a++) if (C[a + (xtx_len) l * j] != 0.0) n++;
	}
    } else {
	memset(p, 0, sizeof(int) * ((size_t) k + 1));
	for (int a = 0; a < l; a++) if (map[a] >= 0) { p[map[a] + 1]++; n++; }
	for (int j = 0; j < k; j++) p[j + 1] += p[j];
    }
    if (n > (xtx_len) INT_MAX) xtx_error("the contrasts of a term are too large");
    p[k] = (int) n;
    int *ix = (int *) xtx_alloc(at_least_one(n), sizeof(int));
    double *x = (double *) xtx_alloc(at_least_one(n), sizeof(double));
    if (C) {
	xtx_len e = 0;
	for (int j = 0; j < k; j++)
	    for (int a = 0; a < l; a++)
		if (C[a + (xtx_len) l * j] != 0.0) { ix[e] = a; x[e] = C[a + (xtx_len) l * j]; e++; }
    } else {
	int *cur = (int *) xtx_alloc(at_least_one(k), sizeof(int));
	memcpy(cur, p, sizeof(int) * (size_t) k);
	for (int a = 0; a < l; a++)
	    if (map[a] >= 0) { ix[cur[map[a]]] = a; x[cur[map[a]]++] = 1.0; }
    }
    *p_ = p; *i_ = ix; *x_ = x;
    return n;
}

static void contrast_entries(const sterm *T, int **cp_, int **ci_, double **cx_)
{
    int f = 0;
    int ka = T->fnc[0], la = T->nrc[0];
    int *ap, *ai;
    double *ax;
    xtx_len na = factor_csc(T, 0, &ap, &ai, &ax);
    for (f = 1; f < T->nf; f++) {
	int kb = T->fnc[f], lb = T->nrc[f];
	int *bp, *bi;
	double *bx;
	xtx_len nb = factor_csc(T, f, &bp, &bi, &bx);
	double nn = (double) nb * (double) na;
	if (nn > (double) INT_MAX || (double) ka * kb > (double) INT_MAX)
	    xtx_error("the contrasts of a term are too large");
	int *np_ = (int *) xtx_alloc((size_t) ka * kb + 1, sizeof(int));
	int *ni = (int *) xtx_alloc(at_least_one((xtx_len) nn), sizeof(int));
	double *nx = (double *) xtx_alloc(at_least_one((xtx_len) nn), sizeof(double));
	xtx_len w = 0;
	for (int jb = 0; jb < kb; jb++)
	    for (int ja = 0; ja < ka; ja++) {
		np_[jb * (xtx_len) ka + ja] = (int) w;
		for (int qb = bp[jb]; qb < bp[jb + 1]; qb++) {
		    int ib = bi[qb];
		    double bv = bx[qb];
		    for (int q = ap[ja]; q < ap[ja + 1]; q++) {
			ni[w] = (int) (ib * (xtx_len) la + ai[q]);
			nx[w] = bv * ax[q];
			w++;
		    }
		}
	    }
	np_[(xtx_len) ka * kb] = (int) w;
	ap = np_; ai = ni; ax = nx;
	na = w;
	ka *= kb;
	la *= lb;
    }
    /* entries that underflowed to zero are dropped */
    xtx_len w = 0;
    int *cp = (int *) xtx_alloc((size_t) ka + 1, sizeof(int));
    for (int j = 0; j < ka; j++) {
	cp[j] = (int) w;
	for (int q = ap[j]; q < ap[j + 1]; q++)
	    if (ax[q] != 0.0) { ai[w] = ai[q]; ax[w] = ax[q]; w++; }
    }
    cp[ka] = (int) w;
    *cp_ = cp; *ci_ = ai; *cx_ = ax;
}

/* The part of the contraction that depends on the design only: per term
   (the ones with columns) a header of one 8-byte unit holding the number
   of contrast entries, then the global columns (ns x kc ints), the
   column offsets cp (kc + 1 ints, terms with factors), the levels ci and
   the values cx (one entry each), every array padded to 8 bytes; the
   first unit of the plan holds its length in units (so that the apply
   step can check it against the design without rebuilding anything).  The
   plan is a buffer of doubles so that it is aligned. */
typedef struct { int *cols, *cp, *ci; double *cx; xtx_len q0; } gplan_term;

static inline xtx_len units_of_ints(xtx_len n)
{
    return (n + 1) / 2;
}

static xtx_len gplan_term_units(const sterm *T, xtx_len ne)
{
    xtx_len u = 1 + units_of_ints((xtx_len) T->ns * T->kc);
    if (T->nf > 0) u += units_of_ints((xtx_len) T->kc + 1) + units_of_ints(ne) + ne;
    return u;
}

size_t xtx_core_gsum_plan_size(const sctx *S)
{
    xtx_len u = 1;
    for (int t = 0; t < S->nt; t++) {
	const sterm *T = &S->t[t];
	if (T->nf + T->nn == 0) continue;
	xtx_len ne = 0;
	if (T->nf > 0) {
	    void *mark = xtx_mark();
	    int *cp, *ci;
	    double *cx;
	    contrast_entries(T, &cp, &ci, &cx);
	    ne = cp[T->kc];
	    xtx_release(mark);
	}
	u += gplan_term_units(T, ne);
    }
    return (size_t) u * sizeof(double);
}

void xtx_core_gsum_plan(const sctx *S, double *plan)
{
    xtx_len u = 1;
    for (int t = 0; t < S->nt; t++) {
	const sterm *T = &S->t[t];
	if (T->nf + T->nn == 0) continue;
	void *mark = xtx_mark();
	int *cp = NULL, *ci = NULL;
	double *cx = NULL;
	xtx_len ne = 0;
	if (T->nf > 0) {
	    contrast_entries(T, &cp, &ci, &cx);
	    ne = cp[T->kc];
	}
	int *cols = term_columns(T);
	double *h = plan + u;
	memcpy(h, &ne, sizeof(xtx_len));
	xtx_len v = u + 1;
	xtx_len nc = (xtx_len) T->ns * T->kc;
	memcpy(plan + v, cols, sizeof(int) * (size_t) nc);
	v += units_of_ints(nc);
	if (T->nf > 0) {
	    memcpy(plan + v, cp, sizeof(int) * ((size_t) T->kc + 1));
	    v += units_of_ints((xtx_len) T->kc + 1);
	    if (ne > 0) memcpy(plan + v, ci, sizeof(int) * (size_t) ne);
	    v += units_of_ints(ne);
	    if (ne > 0) memcpy(plan + v, cx, sizeof(double) * (size_t) ne);
	    v += ne;
	}
	u = v;
	xtx_release(mark);
    }
    memcpy(plan, &u, sizeof(xtx_len));
}

void xtx_core_gsum_apply(const sctx *S, const double *plan, xtx_len nplan, const double *M, int ldm, int G, double *o)
{
    int p = S->p, nt = S->nt;
    void *mark = xtx_mark();
    int nta = nt > 0 ? nt : 1;
    gplan_term *pl = (gplan_term *) xtx_alloc(nta, sizeof(gplan_term));
    xtx_len q = 1, pos = 1, total;
    if (nplan < 1) xtx_error("the plan does not fit the design");
    memcpy(&total, plan, sizeof(xtx_len));
    if (total > nplan) xtx_error("the plan does not fit the design");
    /* every column is written below when the terms cover all of them
       (the usual case, which saves a pass over the output) */
    xtx_len covered = 0;
    for (int t = 0; t < nt; t++)
	covered += S->t[t].nf + S->t[t].nn == 0 ? 1 : (xtx_len) S->t[t].ns * S->t[t].kc;
    if (covered != p && G > 0 && p > 0) memset(o, 0, sizeof(double) * (size_t) G * p);
    for (int t = 0; t < nt; t++) {
	const sterm *T = &S->t[t];
	if (T->nf + T->nn == 0) continue;
	if (pos >= total) xtx_error("the plan does not fit the design");
	xtx_len ne;
	memcpy(&ne, plan + pos, sizeof(xtx_len));
	xtx_len v = pos + 1;
	pl[t].cols = (int *) (plan + v);
	v += units_of_ints((xtx_len) T->ns * T->kc);
	if (T->nf > 0) {
	    pl[t].cp = (int *) (plan + v);
	    v += units_of_ints((xtx_len) T->kc + 1);
	    pl[t].ci = (int *) (plan + v);
	    v += units_of_ints(ne);
	    pl[t].cx = (double *) (plan + v);
	}
	pos += gplan_term_units(T, ne);
	pl[t].q0 = q;
	q += (xtx_len) T->L * T->ns;
    }
    if (pos != total) xtx_error("the plan does not fit the design");
    if (q > ldm) xtx_error("internal error: contraction outside the cells");
    /* groups in blocks whose cells fit in a level 2 cache of 256 KB, so
       that each block of M is read from memory once while the p columns
       are written */
    double work = 0;
    int B = 32768 / (ldm > 0 ? ldm : 1);
    if (B < 1) B = 1;
    for (int g0 = 0; g0 < G; g0 += B) {
	int nb = G - g0 < B ? G - g0 : B;
	const double *Mb = M + (xtx_len) g0 * ldm;
	for (int t = 0; t < nt; t++) {
	    const sterm *T = &S->t[t];
	    if (T->nf + T->nn == 0) {
		/* the intercept: the sums of the weights */
		xtx_contraction_work(&work, nb);
		double *oj = o + (xtx_len) G * T->off + g0;
		for (int g = 0; g < nb; g++) oj[g] = Mb[(xtx_len) g * ldm];
		continue;
	    }
	    const int *tcols = pl[t].cols, *tcp = pl[t].cp, *tci = pl[t].ci;
	    const double *tcx = pl[t].cx;
	    const double *Mt = Mb + pl[t].q0;
	    int ns = T->ns, kc = T->kc, L = T->L;
	    if (T->nf == 0) {
		for (int kk = 0; kk < kc; kk++)
		    for (int u = 0; u < ns; u++) {
			xtx_contraction_work(&work, nb);
			double *oj = o + (xtx_len) G * tcols[u + (xtx_len) ns * kk] + g0;
			const double *mq = Mt + u;
			for (int g = 0; g < nb; g++) oj[g] = mq[(xtx_len) g * ldm];
		    }
		continue;
	    }
	    for (int kk = 0; kk < kc; kk++) {
		int k0 = tcp[kk], k1 = tcp[kk + 1];
		for (int u = 0; u < ns; u++) {
		    double *oj = o + (xtx_len) G * tcols[u + (xtx_len) ns * kk] + g0;
		    const double *Mu = Mt + (xtx_len) L * u;
		    xtx_contraction_work(&work, (double) nb * (1.0 + k1 - k0));
		    if (k1 == k0) {
			/* (all entries dropped: a column of zeros) */
			for (int g = 0; g < nb; g++) oj[g] = 0.0;
			continue;
		    }
		    if (k1 - k0 == 1 && tcx[k0] == 1.0) {
			/* (the common case: one unit entry, a copy) */
			const double *mq = Mu + tci[k0];
			for (int g = 0; g < nb; g++) oj[g] = mq[(xtx_len) g * ldm];
			continue;
		    }
		    for (int k = k0; k < k1; k++) {
			const double *mq = Mu + tci[k];
			double w = tcx[k];
			if (k == k0) {
			    if (w == 1.0) for (int g = 0; g < nb; g++) oj[g] = mq[(xtx_len) g * ldm];
			    else for (int g = 0; g < nb; g++) oj[g] = w * mq[(xtx_len) g * ldm];
			} else {
			    for (int g = 0; g < nb; g++) oj[g] += w * mq[(xtx_len) g * ldm];
			}
		    }
		}
	    }
	}
    }
    xtx_release(mark);
}

void xtx_core_gsum_contract(const sctx *S, const double *M, int ldm, int G, double *o)
{
    void *mark = xtx_mark();
    double *plan = (double *) xtx_alloc(xtx_core_gsum_plan_size(S) / sizeof(double), sizeof(double));
    xtx_core_gsum_plan(S, plan);
    xtx_core_gsum_apply(S, plan, (xtx_len) (xtx_core_gsum_plan_size(S) / sizeof(double)), M, ldm, G, o);
    xtx_release(mark);
}

/* ------------------------------------------------------------------------
   diag(X'WX): the sums of w N^2 by level, with the squared contrasts.
   Each column of a term is one product of its components' values, so its
   square is the product of their squares.
   ------------------------------------------------------------------------ */
typedef struct { const sctx *S; const double *w; double **acc; int **F; double **N; const xtx_len *at; xtx_len len; } gdiag_job;

static double sum_wxx(const double *w, const double *x, int nb)
{
    double s[4] = {0, 0, 0, 0};
    int r = 0;
    for (; r + 4 <= nb; r += 4)
	for (int c = 0; c < 4; c++) s[c] += (w ? w[r + c] : 1.0) * (x[r + c] * x[r + c]);
    for (; r < nb; r++) s[0] += (w ? w[r] : 1.0) * (x[r] * x[r]);
    return (s[0] + s[1]) + (s[2] + s[3]);
}

static void gdiag_rows(void *ctx, int t, xtx_len start, xtx_len end, int first, int last)
{
    const gdiag_job *J = ctx;
    const sctx *S = J->S;
    double *acc = J->acc[t], *N = J->N[t];
    int *F = J->F[t];
    (void) last;
    if (first) xtx_zero(acc, J->len);
    for (xtx_len i0 = start; i0 < end; i0 += BLOCK) {
	int nb = (int) (end - i0 < BLOCK ? end - i0 : BLOCK);
	const double *w = J->w ? J->w + i0 : NULL;
	for (int j = 0; j < S->nt; j++) {
	    const sterm *T = &S->t[j];
	    double *M = acc + J->at[j];
	    int one = T->nn == 1 && T->L == 1;    /* the columns of one variable: in place */
	    if (!one) term_block(T, S->n, i0, nb, F, N);
	    for (int u = 0; u < T->ns; u++) {
		const double *x = one ? T->num[0] + i0 + (xtx_len) u * S->n : N + (size_t) u * BLOCK;
		double *Mu = M + (xtx_len) T->L * u;
		if (T->L == 1) Mu[0] += sum_wxx(w, x, nb);
		else if (T->nn) for (int r = 0; r < nb; r++) Mu[F[r]] += (w ? w[r] : 1.0) * (x[r] * x[r]);
		else for (int r = 0; r < nb; r++) Mu[F[r]] += w ? w[r] : 1.0;
	    }
	}
    }
}

void xtx_core_gram_diag(const sctx *S, const double *w, int nthreads, double *out)
{
    void *mark = xtx_mark();
    xtx_len *at = (xtx_len *) xtx_alloc(at_least_one(S->nt), sizeof(xtx_len)), len = 0;
    double work = 1.0;
    int ns = 1;
    for (int t = 0; t < S->nt; t++) {
	at[t] = len;
	len += (xtx_len) S->t[t].L * S->t[t].ns;
	work += 2.0 * S->t[t].ns + S->t[t].nf + S->t[t].nn;
	if (S->t[t].ns > ns) ns = S->t[t].ns;
    }
    int T = xtx_reduce_threads(nthreads, S->n, (double) S->n * work, (double) len);
    double *buf = (double *) xtx_alloc(at_least_one(len), sizeof(double));
    gdiag_job J = { S, w, xtx_chunk_acc(buf, T, len), (int **) xtx_alloc(T, sizeof(int *)), (double **) xtx_alloc(T, sizeof(double *)), at, len };
    for (int t = 0; t < T; t++) {
	J.F[t] = (int *) xtx_alloc(BLOCK, sizeof(int));
	J.N[t] = (double *) xtx_alloc((size_t) BLOCK * ns, sizeof(double));
    }
    xtx_zero(buf, len);
    xtx_reduce_batches(S->n, T, BLOCK, BLOCK, work, gdiag_rows, &J);
    xtx_combine(J.acc, T, len);
    xtx_zero(out, S->p);
    for (int t = 0; t < S->nt; t++) {
	sterm Q = S->t[t];
	const double **cm = (const double **) xtx_alloc(at_least_one(Q.nf), sizeof(double *));
	for (int f = 0; f < Q.nf; f++) {
	    cm[f] = Q.cm[f];
	    if (!cm[f]) continue;
	    xtx_len m = (xtx_len) Q.nrc[f] * Q.fnc[f];
	    double *sq = (double *) xtx_alloc(at_least_one(m), sizeof(double));
	    for (xtx_len e = 0; e < m; e++) sq[e] = Q.cm[f][e] * Q.cm[f][e];
	    cm[f] = sq;
	}
	Q.cm = cm;
	xtx_core_xty_term(&Q, buf + at[t], 1, S->p, out);
    }
    xtx_release(mark);
}
