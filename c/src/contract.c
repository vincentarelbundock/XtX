/*
 *  XtX core: contraction of the moments with the contrasts into finished products (Kata 3fya; see xtx_core.h).
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

#include "xtx_core.h"

#include <string.h>
#include <limits.h>
#include <math.h>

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

/* ------------------------------------------------------------------------
   X B
   ------------------------------------------------------------------------ */

/* Expand the callback coefficient vector by level, one factor at a
   time. The input is sorted by factor column within numeric product. */
double *xtx_core_mult_term(const sterm *T, const double *B)
{
    int ns = T->ns, kc = T->kc;
    xtx_len len = (xtx_len) ns * kc;
    const int *cols = term_columns(T);
    double *A = xtx_alloc(at_least_one(len),sizeof(double));
    for (int k = 0; k < kc; k++)
        for (int u = 0; u < ns; u++)
            A[k + (xtx_len)kc*u] = B[cols[u + (xtx_len)ns*k]];
    if (!T->nf) return A;
    for (int f = 0; f < T->nf; f++) {
	int l = T->nrc[f], k = T->fnc[f];
	xtx_len R = len / k;
	double *o = (double *) xtx_alloc(at_least_one(R * l), sizeof(double));
	int *col = (int *) xtx_alloc(at_least_one(l), sizeof(int));
	double *val = (double *) xtx_alloc(at_least_one(l), sizeof(double));
	if (xtx_core_selection(T->cm[f], T->cmap[f], l, k, col, val)) {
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
    /* Transpose to [level, numeric product]. */
    xtx_len rows = ns, L = T->L;
    double *P = (double *) xtx_alloc(at_least_one(len), sizeof(double));
    for (xtx_len l = 0; l < L; l++)
	for (xtx_len j = 0; j < rows; j++) P[l + L * j] = A[j + rows * l];
    return P;
}

/* ------------------------------------------------------------------------
   Grouped sums
   ------------------------------------------------------------------------ */

/* Contrast rows indexed by level. A map contributes at most one entry
   per level. Dense contrasts are stored column-major by the caller. */
static xtx_len factor_csr(const sterm *T, int f, int **p_, int **i_, double **x_)
{
    int k = T->fnc[f], l = T->nrc[f];
    const double *C = T->cm[f];
    const int *map = T->cmap[f];
    int *p = (int *) xtx_alloc((size_t) l + 1, sizeof(int));
    xtx_len n = 0;
    if (C) {
        for (xtx_len i = 0; i < (xtx_len) l * k; i++) if (C[i] != 0.0) n++;
    } else n = l;
    if (n > (xtx_len) INT_MAX) xtx_error("the contrasts of a term are too large");
    int *ix = (int *) xtx_alloc(at_least_one(n), sizeof(int));
    double *x = (double *) xtx_alloc(at_least_one(n), sizeof(double));
    int e = 0;
    for (int a = 0; a < l; a++) {
        p[a] = e;
        if (C) {
            for (int j = 0; j < k; j++) {
                double v = C[a + (xtx_len) l * j];
                if (v != 0.0) { ix[e] = j; x[e++] = v; }
            }
        } else if (map[a] >= 0) { ix[e] = map[a]; x[e++] = 1.0; }
    }
    p[l] = e;
    *p_ = p; *i_ = ix; *x_ = x;
    return e;
}

/* Combined contrasts by level (first factor fastest). Each entry is a
   product of the factors' entries, the later factors on the left. */
static void contrast_entries(const sterm *T, int **cp_, int **ci_, double **cx_)
{
    int ka = T->nrc[0], la = T->fnc[0];
    int *ap, *ai;
    double *ax;
    xtx_len na = factor_csr(T, 0, &ap, &ai, &ax);
    for (int f = 1; f < T->nf; f++) {
	int kb = T->nrc[f], lb = T->fnc[f];
	int *bp, *bi;
	double *bx;
	xtx_len nb = factor_csr(T, f, &bp, &bi, &bx);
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
			nx[w] = bv * ax[q];
			/* Omit zeros from underflow only after the final product. */
			if (f + 1 < T->nf || nx[w] != 0.0)
			    ni[w++] = (int) (ib * (xtx_len) la + ai[q]);
		    }
		}
	    }
	np_[(xtx_len) ka * kb] = (int) w;
	ap = np_; ai = ni; ax = nx;
	na = w;
	ka *= kb;
	la *= lb;
    }
    *cp_ = ap; *ci_ = ai; *cx_ = ax;
}

/* Exactly one unit entry per output column, with no repeated column. */
static int *gather_sources(int L, int kc, const int *cp, const int *ci, const double *cx)
{
    if (cp[L] != kc) return NULL;
    int *src = xtx_alloc(at_least_one(kc), sizeof(int));
    for (int k = 0; k < kc; k++) src[k] = -1;
    for (int f = 0; f < L; f++) {
        for (int k = cp[f]; k < cp[f + 1]; k++) {
            if (cx[k] != 1.0 || src[ci[k]] >= 0) return NULL;
            src[ci[k]] = f;
        }
    }
    return src;
}

void xtx_core_gsum_contract(const sctx *S, const double *M, int ldm, int G, double *o)
{
    int p = S->p, nt = S->nt;
    xtx_len covered = 0;
    for (int t = 0; t < nt; t++) covered += (xtx_len) S->t[t].ns * S->t[t].kc;
    if (covered != p && G > 0 && p > 0) memset(o, 0, sizeof(double) * (size_t) G * p);
    /* Walk levels in ascending order to preserve the sum for every
       output. Empty cells require no traversal of the contrast row.
       Accumulate a panel in group order, then write contiguous columns. */
    int unit[] = {0, 1};
    double one = 1, work = 0;
    xtx_len q = 1;
    for (int t = 0; t < nt; t++) {
        const sterm *T = &S->t[t];
        void *tmp = xtx_mark();
        int *cols = term_columns(T), *cp = unit, *ci = unit;
        double *cx = &one;
        if (T->nf) contrast_entries(T, &cp, &ci, &cx);
        int ns = T->ns, L = T->L, kc = T->kc;
        xtx_len q0 = T->nf || T->nn ? q : 0;
        if (q0) q += (xtx_len) L * ns;
        if (q > ldm) xtx_error("internal error: contraction outside the cells");
        /* A permutation or selection needs only a gather. No additions,
           zero filling, or temporary output panel are necessary. */
        int B = xtx_block_rows(ldm > kc ? ldm : kc, XTX_BLAS_PANEL);
        int *src = gather_sources(L, kc, cp, ci, cx);
        if (src) {
            for (int g0 = 0, nb; g0 < G; g0 += nb) {
                nb = B < G - g0 ? B : G - g0;
                xtx_contraction_work(&work, (double) nb * kc * ns);
                for (int k = 0; k < kc; k++) {
                    for (int u = 0; u < ns; u++) {
                        const double *m = M + (xtx_len) g0 * ldm + q0 + (xtx_len) L * u + src[k];
                        double *oj = o + (xtx_len) G * cols[u + (xtx_len) ns * k] + g0;
                        for (int g = 0; g < nb; g++) oj[g] = m[(xtx_len) g * ldm];
                    }
                }
            }
            xtx_release(tmp);
            continue;
        }
        /* Preserve zero times a non-finite contrast, including products
           that overflow when the combined contrast is formed. */
        int finite = 1;
        for (int k = 0; k < cp[L]; k++) if (!isfinite(cx[k])) { finite = 0; break; }
        double *buf = xtx_alloc(at_least_one((xtx_len) (B < G ? B : G) * kc), sizeof(double));
        for (int u = 0; u < ns; u++) {
            for (int g0 = 0, nb; g0 < G; g0 += nb) {
                nb = B < G - g0 ? B : G - g0;
                xtx_contraction_work(&work, ((double) L + kc + cp[L]) * nb);
                memset(buf, 0, (size_t) kc * nb * sizeof(double));
                for (int g = 0; g < nb; g++) {
                    const double *m = M + (xtx_len) (g0 + g) * ldm + q0 + (xtx_len) L * u;
                    double *row = buf + (xtx_len) g * kc;
                    for (int f = 0; f < L; f++) {
                        double v = m[f];
                        if (v == 0.0 && finite) continue;
                        for (int k = cp[f]; k < cp[f + 1]; k++)
                            row[ci[k]] += cx[k] * v;
                    }
                }
                for (int k = 0; k < kc; k++) {
                    double *oj = o + (xtx_len) G * cols[u + (xtx_len) ns * k] + g0;
                    for (int g = 0; g < nb; g++) oj[g] = buf[(xtx_len) g * kc + k];
                }
            }
        }
        xtx_release(tmp);
    }
}
