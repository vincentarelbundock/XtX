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
static double *mult_term(const sterm *T, const double *B, int K, int p)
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
    /* A is [ns K, L]: the table is its transpose, [L, ns K] */
    xtx_len rows = (xtx_len) ns * K, L = T->L;
    double *P = (double *) xtx_alloc(at_least_one(len), sizeof(double));
    for (xtx_len l = 0; l < L; l++)
	for (xtx_len j = 0; j < rows; j++) P[l + L * j] = A[j + rows * l];
    return P;
}

const double **xtx_mult_tables(const sctx *S, const double *B, int K)
{
    const double **P = xtx_alloc(at_least_one(S->nt), sizeof(double *));
    for (int t = 0; t < S->nt; t++) P[t] = mult_term(&S->t[t], B, K, S->p);
    return P;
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

/* `len` doubles at an address that is a multiple of 64 bytes.  A BLAS
   routine can round differently according to the alignment of its
   arguments (it handles the unaligned head of a vector apart); with
   operands always aligned the same way, the same row gives the same bits
   in every call. */
static double *alloc_aligned(size_t len)
{
    char *p = xtx_alloc(len * sizeof(double) + 64, 1);
    return (double *) (p + ((64 - ((uintptr_t) p & 63)) & 63));
}

/* Global columns indexed by (numeric product, level) for an index-map
   term. Each contrast row selects one column or is identically zero. */
static int *mapped_columns(const sterm *T)
{
    int *cols = xtx_alloc((size_t) T->ns * T->L, sizeof(int));
    void *mark = xtx_mark();
    int *m = term_columns(T);
    for (int a = 0; a < T->L; a++) {
	int k = 0;
	for (int f = T->nf - 1; f >= 0; f--) {
	    int c = T->cmap[f][a / T->lstride[f] % T->nrc[f]];
	    if (c < 0) { k = -1; break; }
	    k = k * T->fnc[f] + c;
	}
	for (int u = 0; u < T->ns; u++)
	    cols[u + (xtx_len) T->ns * a] = k < 0 ? -1 : m[u + (xtx_len) T->ns * k];
    }
    xtx_release(mark);
    return cols;
}

static inline double symmetric_entry(const double *V, int p, int x, int y)
{
    if (x < 0 || y < 0) return 0.0;
    return (V[x + (xtx_len) p * y] + V[y + (xtx_len) p * x]) / 2;
}

/* Gather only the symmetric blocks used by the contractions. A cross
   block and its transpose carry the same information. */
static void symmetric_block(const double *V, int p, const int *rows, int nr, const int *cols, int nc, double *sub)
{
    for (int j = 0; j < nc; j++)
	for (int i = 0; i < nr; i++)
	    sub[i + (xtx_len) nr * j] = symmetric_entry(V, p, rows[i], cols[j]);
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

/* Build a joint level table only for valid (x,y) pairs. Distinct levels of
   shared variables can never occur in the same row. Keep the admission test
   unchanged so an explicit contrast and its map see the same workspace cap. */
static double *mapped_pair(const sterm *A, const sterm *B, const int *ca, const int *cb,
                           const double *V, int p, xtx_qpair *pair)
{
    int nx, pos[SMAXC], stride[SMAXC];
    int Lx = xtx_core_extra_factors(A, B, &nx, pos, stride);
    /* Only trust sharing when both terms read exactly the same codes. */
    int ns = 0, left[SMAXC], right_stride[SMAXC];
    if (Lx < B->L) for (int g = 0; g < B->nf; g++) {
        for (int f = 0; f < A->nf; f++) if (A->fvar[f] == B->fvar[g]) {
            if (A->code[f] != B->code[g] || A->nrc[f] != B->nrc[g] || A->adj[f] != B->adj[g])
                Lx = B->L;
            left[ns] = f;
            right_stride[ns++] = B->lstride[g];
            break;
        }
    }
    pair->extra = Lx;
    double *M = xtx_alloc((size_t) A->L * Lx * A->ns * B->ns, sizeof(double));
    if (Lx == B->L) {
        double *m = M;
        for (int v = 0; v < B->ns; v++)
            for (int u = 0; u < A->ns; u++)
                for (int y = 0; y < B->L; y++)
                    for (int x = 0; x < A->L; x++)
                        *m++ = symmetric_entry(V, p, ca[u + (xtx_len) A->ns * x],
                                               cb[v + (xtx_len) B->ns * y]);
        return M;
    }
    if (Lx > 1) {
        int *right = xtx_alloc(B->L, sizeof(int));
        for (int y = 0; y < B->L; y++) {
            int z = 0;
            for (int k = 0; k < nx; k++) {
                int g = pos[k];
                z += y / B->lstride[g] % B->nrc[g] * stride[k];
            }
            right[y] = z;
        }
        pair->right = right;
    }
    /* A contributes the shared digits of y. The extra coordinates fill
       the remaining digits. Keep numeric and term accumulation order. */
    for (int x = 0; x < A->L; x++) {
        int shared = 0;
        for (int k = 0; k < ns; k++) {
            int f = left[k];
            shared += x / A->lstride[f] % A->nrc[f] * right_stride[k];
        }
        for (int z = 0; z < Lx; z++) {
            int y = shared;
            for (int k = 0; k < nx; k++) {
                int g = pos[k];
                y += z / stride[k] % B->nrc[g] * B->lstride[g];
            }
            for (int v = 0; v < B->ns; v++)
                for (int u = 0; u < A->ns; u++)
                    M[x + (size_t) A->L * (z + (size_t) Lx * (u + (size_t) A->ns * v))] =
                        symmetric_entry(V, p, ca[u + (xtx_len) A->ns * x], cb[v + (xtx_len) B->ns * y]);
        }
    }
    return M;
}

/* One active model column per numeric product and factor level. Keep
   both directions of V separate: folding even a symmetric matrix can
   change cancellation in (X V) X'. A term paired with itself reads the
   same level twice, so only its diagonal of level pairs is needed. */
typedef struct {
    int term, levels, stride;
    const int *column;
    double *coef;
} projection;

static int ordered_predict(const sctx *S, const double *V, double cap, int threads,
                           double *out, const double *b, double *xb)
{
    int q = 0;
    double levels = 0, size = 0;
    for (int t = 0; t < S->nt; t++) {
        const sterm *A = S->t + t;
        if (!A->kc || !A->ns || A->ns > S->p - q ||
            (t && A->off < S->t[t-1].off + S->t[t-1].count)) return 0;
        for (int f = 0; f < A->nf; f++) if (!A->cmap[f]) return 0;
        q += A->ns;
        double width = (double) A->ns * A->L;
        size += width * (2 * levels + A->ns + (b != NULL));
        levels += width;
        if (size > cap) return 0;
    }
    if (!q || !(size <= SIZE_MAX / sizeof(double))) return 0;
    double *next = xtx_alloc((size_t) size, sizeof(double));
    projection *cols = xtx_alloc(q, sizeof(*cols));
    for (int t = 0, j = 0; t < S->nt; t++) {
        const sterm *A = S->t + t;
        const int *map = mapped_columns(A);
        for (int u = 0; u < A->ns; u++, j++) {
            projection *d = cols + j;
            *d = (projection){t, A->L, A->ns, map + u, b ? next : NULL};
            if (b) next += A->L;
            for (int l = 0; l < A->L; l++) {
                const int *c = d->column + (size_t) l * d->stride;
                if (u && *c >= 0 && *c <= c[-1]) return 0;
                if (b) d->coef[l] = *c < 0 ? 0 : b[*c];
            }
        }
    }
    double **pair = xtx_alloc((size_t) q * q, sizeof(*pair));
    for (int j = 0; j < q; j++) for (int h = 0; h < q; h++) {
        const projection *d = cols + j, *a = cols + h;
        int same = d->term == a->term, ld = same ? 1 : a->levels;
        double *v = pair[(size_t) j*q+h] = next;
        next += (size_t) ld * d->levels;
        for (int l = 0; l < d->levels; l++) {
            int y = d->column[(size_t) l * d->stride];
            for (int r = 0; r < ld; r++) {
                int x = a->column[(size_t) (same ? l : r) * a->stride];
                v[r + (size_t) ld*l] = x < 0 || y < 0 ? 0 : V[x + (xtx_len) S->p*y];
            }
        }
    }

    xtx_len blocks = xtx_block_count(S->n, BLOCK), k;
    int T = xtx_worker_count(threads, blocks);
    int *codes = xtx_alloc((size_t) T * BLOCK * S->nt, sizeof(int));
    double *values = xtx_alloc((size_t) T * BLOCK * (q+1), sizeof(double));
    xtx_len step = T * xtx_batch_blocks(blocks, BLOCK, (double) q*q);
    for (xtx_len first = 0; first < blocks; first += step) {
        if (first && xtx_check_interrupt) xtx_check_interrupt();
        xtx_len end = blocks - first < step ? blocks : first + step;
#ifdef _OPENMP
#pragma omp parallel for if(T > 1) num_threads(T) schedule(static)
#endif
        for (k = first; k < end; k++) {
            size_t offset = (size_t) xtx_thread_id() * BLOCK;
            int *F = codes + offset * S->nt;
            double *N = values + offset * (q+1), *dot = N + (size_t) q * BLOCK;
            xtx_len start = k * BLOCK;
            int n = (int) (S->n - start < BLOCK ? S->n - start : BLOCK);
            for (int t = 0, j = 0; t < S->nt; t++) {
                term_block(S->t+t, S->n, start, n, F + (size_t) t*BLOCK, N + (size_t) j*BLOCK);
                j += S->t[t].ns;
            }
            double *o = out + start, *fit = b ? xb + start : NULL;
            memset(o, 0, n*sizeof(double));
            if (fit) memset(fit, 0, n*sizeof(double));
            for (int j = 0; j < q; j++) {
                const projection *d = cols + j;
                const int *f = F + (size_t) d->term*BLOCK;
                const double *z = N + (size_t) j*BLOCK;
                if (fit) for (int i = 0; i < n; i++) fit[i] += z[i] * d->coef[f[i]];
                memset(dot, 0, n*sizeof(double));
                for (int h = 0; h < q; h++) {
                    const projection *a = cols + h;
                    const double *v = pair[(size_t) j*q+h], *x = N + (size_t) h*BLOCK;
                    const int *g = F + (size_t) a->term*BLOCK;
                    if (a->term == d->term || a->levels == 1) {
                        for (int i = 0; i < n; i++) dot[i] += x[i] * v[f[i]];
                    } else if (d->levels == 1) {
                        for (int i = 0; i < n; i++) dot[i] += x[i] * v[g[i]];
                    } else {
                        for (int i = 0; i < n; i++) dot[i] += x[i] * v[g[i] + (size_t) a->levels*f[i]];
                    }
                }
                for (int i = 0; i < n; i++) o[i] += z[i] * dot[i];
            }
        }
    }
    return 1;
}

int xtx_core_predict(const sctx *S, const double *V, double cap, int nthreads, double *o,
                     const double *beta, double *xb, int ordered)
{
    int nt = S->nt, p = S->p;
    for (int t = 0; t < nt; t++)
        if (!xtx_packed_contrasts_ok(&S->t[t])) return 0;
    if (ordered) {
        void *scratch = xtx_mark();
        int ok = ordered_predict(S, V, cap, nthreads, o, beta, xb);
        xtx_release(scratch);
        return ok;
    }
    int *dcols = (int *) xtx_alloc(at_least_one(p), sizeof(int));
    int qd = xtx_core_dense_columns(S, dcols);
    int *fac = (int *) xtx_alloc(at_least_one(nt), sizeof(int));
    int nfac = 0;
    for (int t = 0; t < nt; t++) if (S->t[t].L > 1) fac[nfac++] = t;
    /* Form the number of term pairs without overflowing int. */
    if (nfac > 1 && nfac > INT_MAX / (nfac - 1)) return 0;
    int np = nfac * (nfac - 1) / 2;
    /* With index maps every block, including a pair of interactions,
       is a gather. Keep the same feasibility cap for a design and its
       explicit contrast representation so they take the same route. */
    int mapped = 1;
    double size = 0.0;
    for (int a = 0; a < nfac; a++) {
	const sterm *T = &S->t[fac[a]];
	for (int f = 0; f < T->nf; f++) if (!T->cmap[f]) mapped = 0;
	size += (double) T->L * (T->kc + (double) T->ns * (qd + T->ns));
	for (int b = a + 1; b < nfac; b++) {
	    const sterm *U = &S->t[fac[b]];
	    size += (double) T->L * U->L * T->ns * U->ns;
	}
    }
    if (size > cap) return 0;
    void *mark = xtx_mark();
    double *Sdd = NULL;
    if (qd > 0) {
	Sdd = alloc_aligned((size_t) qd * qd);
	/* z' V z uses each off-diagonal pair once in the upper triangle. */
	for (int j = 0; j < qd; j++) {
	    int y = dcols[j];
	    for (int i = 0; i < j; i++) {
		int x = dcols[i];
		Sdd[i + (xtx_len) qd * j] = V[x + (xtx_len) p * y] + V[y + (xtx_len) p * x];
	    }
	    Sdd[j + (xtx_len) qd * j] = V[y + (xtx_len) p * y];
	}
    }
    int nta = nt > 0 ? nt : 1;
    const double **atab = (const double **) xtx_alloc(nta, sizeof(double *));
    const double **stab = (const double **) xtx_alloc(nta, sizeof(double *));
    double **C = (double **) xtx_alloc(nta, sizeof(double *));
    double **Ct = (double **) xtx_alloc(nta, sizeof(double *));
    int **cols = (int **) xtx_alloc(nta, sizeof(int *));
    for (int t = 0; t < nt; t++) atab[t] = stab[t] = NULL;
    for (int a = 0; a < nfac; a++) {
	int t = fac[a];
	const sterm *T = &S->t[t];
	int L = T->L, ns = T->ns, kc = T->kc;
	double *At = qd > 0 ? (double *) xtx_alloc((size_t) qd * L * ns, sizeof(double)) : NULL;
	double *Mt = (double *) xtx_alloc((size_t) L * ns * ns, sizeof(double));
	atab[t] = At;
	stab[t] = Mt;
	if (mapped) {
	    cols[t] = mapped_columns(T);
	    for (int u = 0; u < ns; u++) {
		for (int i = 0; i < L; i++) {
		    const int *c = cols[t] + (xtx_len) ns * i;
		    for (int d = 0; d < qd; d++)
			At[d + (xtx_len) qd * (i + (xtx_len) L * u)] = symmetric_entry(V, p, dcols[d], c[u]);
		    for (int v = 0; v < ns; v++)
			Mt[i + (xtx_len) L * (u + (xtx_len) ns * v)] = symmetric_entry(V, p, c[u], c[v]);
		}
	    }
	    continue;
	}
	C[t] = kron_contrasts(T);
	cols[t] = term_columns(T);
	/* Reuse the same transpose for every pair involving this right term. */
	if (qd > 0 || a > 0) {
	    Ct[t] = (double *) xtx_alloc((size_t) L * kc, sizeof(double));
	    for (int j = 0; j < kc; j++)
		for (int i = 0; i < L; i++) Ct[t][j + (xtx_len) kc * i] = C[t][i + (xtx_len) L * j];
	}
	void *scratch = xtx_mark();
	double *sub = (double *) xtx_alloc((size_t) (qd > kc ? qd : kc) * kc, sizeof(double));
	double *CS = (double *) xtx_alloc((size_t) L * kc, sizeof(double));
	int *cuv = (int *) xtx_alloc(kc, sizeof(int)), *cvv = (int *) xtx_alloc(kc, sizeof(int));
	for (int u = 0; u < ns; u++) {
	    const int *cu = cols[t] + (xtx_len) u;
	    for (int k = 0; k < kc; k++) cuv[k] = cu[(xtx_len) ns * k];
	    if (qd > 0) {
		symmetric_block(V, p, dcols, qd, cuv, kc, sub);
		matprod(qd, L, kc, sub, qd, Ct[t], kc, At + (xtx_len) qd * L * u);
	    }
	    for (int v = 0; v < ns; v++) {
		for (int k = 0; k < kc; k++) cvv[k] = cols[t][v + (xtx_len) ns * k];
		symmetric_block(V, p, cuv, kc, cvv, kc, sub);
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
	xtx_release(scratch);
    }
    xtx_qpair *pairs = xtx_alloc(at_least_one(np), sizeof(xtx_qpair));
    int j = 0;
    for (int a = 0; a < nfac; a++)
	for (int b = a + 1; b < nfac; b++, j++) {
	    int s = fac[a], t = fac[b];
	    const sterm *Ts = &S->t[s], *Tt = &S->t[t];
	    int Ls = Ts->L, Lt = Tt->L, kcs = Ts->kc, kct = Tt->kc;
	    pairs[j] = (xtx_qpair){s, t, Lt, NULL, NULL};
	    if (mapped) {
		pairs[j].table = mapped_pair(Ts, Tt, cols[s], cols[t], V, p, &pairs[j]);
		continue;
	    }
	    double *M = xtx_alloc((size_t) Ls * Lt * Ts->ns * Tt->ns, sizeof(double));
	    pairs[j].table = M;
	    void *scratch = xtx_mark();
	    double *sub = (double *) xtx_alloc((size_t) kcs * kct, sizeof(double));
	    double *CS = (double *) xtx_alloc((size_t) Ls * kct, sizeof(double));
	    int *cu = (int *) xtx_alloc(kcs, sizeof(int)), *cv = (int *) xtx_alloc(kct, sizeof(int));
	    for (int u = 0; u < Ts->ns; u++) {
		for (int k = 0; k < kcs; k++) cu[k] = cols[s][u + (xtx_len) Ts->ns * k];
		for (int v = 0; v < Tt->ns; v++) {
		    for (int k = 0; k < kct; k++) cv[k] = cols[t][v + (xtx_len) Tt->ns * k];
		    symmetric_block(V, p, cu, kcs, cv, kct, sub);
		    matprod(Ls, kct, kcs, C[s], Ls, sub, kcs, CS);
		    matprod(Ls, Lt, kct, CS, Ls, Ct[t], kct, M + (xtx_len) Ls * Lt * (u + (xtx_len) Ts->ns * v));
		}
	    }
	    xtx_release(scratch);
	}
    const double **coef = beta ? xtx_mult_tables(S, beta, 1) : NULL;
    xtx_core_struct_predict(S, Sdd, atab, stab, np, pairs, nthreads, o, coef, xb);
    xtx_release(mark);
    return 1;
}

int xtx_core_quad_sparse_rows(const sctx *S, int ordered)
{
    /* Width is independent of row selection. On tall, narrow designs
       even a few active entries per row cost more than table lookups. */
    /* For a written product the alternative has to compute p projected
       values per row. Sparse dot products cost at most support squared,
       even when the cheaper unordered table kernel would win. */
    if (!ordered && S->p < 128) return 0;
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

/* ------------------------------------------------------------------------
   diag(X'WX): the sums of w N^2 by level, with the squared contrasts.
   Each column of a term is one product of its components' values, so its
   square is the product of their squares.
   ------------------------------------------------------------------------ */
typedef struct {
    const sctx *S;
    const double *w;
    double **acc;
    int **F;
    double **N;
    const xtx_len *at;
    xtx_len len;
    xtx_sums *sums;
} gdiag_job;

static int direct_column(const sterm *T) { return T->nn == 1 && T->L == 1; }

/* Preserve the existing reduction order across hosts and block tails. */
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
    if (first && t) xtx_zero(acc, J->len);
    for (xtx_len i0 = start; i0 < end; i0 += BLOCK) {
	int nb = (int) (end - i0 < BLOCK ? end - i0 : BLOCK);
	const double *w = J->w ? J->w + i0 : NULL;
	for (int j = 0; j < S->nt; j++) {
	    const sterm *T = &S->t[j];
	    double *M = acc + J->at[j];
	    int one = direct_column(T);    /* the columns of one variable: in place */
	    if (!one) term_block(T, S->n, i0, nb, F, N);
	    for (int u = 0; u < T->ns; u++) {
		const double *x = one ? T->num[0] + i0 + (xtx_len) u * S->n : N + (size_t) u * BLOCK;
		double *Mu = M + (xtx_len) T->L * u;
		if (T->L == 1) Mu[0] += sum_wxx(w, x, nb);
		else for (int r = 0; r < nb; r++) Mu[F[r]] += (w ? w[r] : 1.0) * (x[r] * x[r]);
	    }
	}
	xtx_sums_add(&J->sums[t], nb);
    }
    if (last) xtx_sums_end(&J->sums[t]);
}

/* A self block that supplies only the diagonal contracts one moment per
   numeric product with squared contrasts. Index maps are already binary. */
void xtx_gram_diag_term(const sterm *term, const double *moments, int p, double *out)
{
    void *mark = xtx_mark();
    sterm Q = *term;
    const double **cm = xtx_alloc(at_least_one(Q.nf), sizeof(double *));
    for (int f = 0; f < Q.nf; f++) {
        cm[f] = Q.cm[f];
        if (!cm[f]) continue;
        xtx_len m = (xtx_len) Q.nrc[f] * Q.fnc[f];
        double *sq = xtx_alloc(at_least_one(m), sizeof(double));
        for (xtx_len e = 0; e < m; e++) sq[e] = Q.cm[f][e] * Q.cm[f][e];
        cm[f] = sq;
    }
    Q.cm = cm;
    xtx_core_xty_term(&Q, moments, 1, p, out);
    xtx_release(mark);
}

void xtx_core_gram_diag(const sctx *S, const double *w, int nthreads, double *out)
{
    void *mark = xtx_mark();
    xtx_len *at = (xtx_len *) xtx_alloc(at_least_one(S->nt), sizeof(xtx_len)), len = 0;
    double work = 1.0;
    int ns = 0;
    for (int t = 0; t < S->nt; t++) {
	at[t] = len;
	len += (xtx_len) S->t[t].L * S->t[t].ns;
	work += 2.0 * S->t[t].ns + S->t[t].nf + S->t[t].nn;
	if (!direct_column(&S->t[t]) && S->t[t].ns > ns) ns = S->t[t].ns;
    }
    int T = xtx_reduce_threads(nthreads, xtx_block_count(S->n, BLOCK), (double) S->n * work, (double) len);
    double *buf = (double *) xtx_alloc(at_least_one(len), sizeof(double));
    void *scratch = xtx_mark();
    gdiag_job J = { S, w, xtx_chunk_acc(buf, T, len), xtx_alloc(T, sizeof(int *)),
                    xtx_alloc(T, sizeof(double *)), at, len, NULL };
    J.sums = xtx_sums_new(S->n, T, work, J.acc, len);
    for (int t = 0; t < T; t++) {
	J.F[t] = ns ? xtx_alloc(BLOCK, sizeof(int)) : NULL;
	J.N[t] = ns ? xtx_alloc((size_t) BLOCK * ns, sizeof(double)) : NULL;
    }
    xtx_zero(buf, len);
    xtx_reduce_batches(S->n, T, BLOCK, BLOCK, work, gdiag_rows, &J);
    xtx_combine(J.acc, T, len);
    xtx_release(scratch);
    xtx_zero(out, S->p);
    for (int t = 0; t < S->nt; t++)
        xtx_gram_diag_term(&S->t[t], buf + at[t], S->p, out);
    xtx_release(mark);
}

int xtx_core_dense_quad(xtx_dense_input X, xtx_len n, int p, xtx_dense_input V, int nthreads, double *o,
			const double *b, double *xb)
{
    if (n < 1 || p < 1 || !xtx_core_safe_product(V.data, (xtx_len) p * p)) return 0;
    void *mark = xtx_mark();
    xtx_tiles *a = xtx_tiles_new(NULL, X, n, p, 0, 0);
    xtx_tiles_quadratic(a, V, o);
    /* Without coefficients request only the quadratic, skipping X times a zero vector. */
    const xtx_reductions none = {0};
    xtx_tiles_collect(a, b, NULL, nthreads, NULL, NULL, xb, NULL, NULL, b ? NULL : &none);
    xtx_release(mark);
    return xtx_core_all_finite(o, n) && (!xb || xtx_core_all_finite(xb, n));
}
