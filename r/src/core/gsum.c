/*
 *  XtX core: sums of the design's columns by group, from its term
 *  structure (see structured.c), in one pass over the rows.
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

#include <string.h>
#include <limits.h>
#include "xtx_core.h"
#ifdef _OPENMP
#include <omp.h>
#endif

/* ------------------------------------------------------------------------
   Structured grouped sums (see R/absorb.R of xtx.fit, xf_fe_moments()).

   For each fixed effect k with codes c_k (1..G_k), a Q x G_k matrix whose
   column g holds, over the rows i with c_k(i) = g:
     row 0:                 sum w_i
     rows off_t + F + L_t u: sum w_i N_t(i)[u] over rows with F_t(i) = F
                            (term t of the design, its combined level F and
                            numeric product u; see structured.c), for every
                            term but the intercept (row 0 covers it);
     rows offY + j:         sum w_i Y_ij.
   One pass over the rows for all fixed effects: the Q sums of a row for
   effect k are contiguous, so that each row touches one or two cache lines
   per effect.  `terms = FALSE` skips the design (row 0 and Y only).

   In the same pass, crosstabs of pairs of fixed effects (`pairs`: NULL or
   a 2 x P integer matrix of 0-based indices (a, b)) accumulated densely:
   for each pair the sums of w over the rows of each (a, b) level pair, as
   the compressed columns (by a) list(p, i, x) of the G_b x G_a matrix
   (entries with no rows left out; w > 0, so every entry with rows is
   positive).  Each sum is over its rows in row order, as the sparse
   kernel (xtx_fe_crosstabs()) has them.

   On several threads: fixed row chunks (whole blocks of BLOCK rows), each
   with its own sums, added in chunk order (xtx_reduce_threads()); one
   thread is the single-threaded pass.  Returns the nk matrices, then the
   P crosstabs.
   ------------------------------------------------------------------------ */

/* A term summed column by column (a single numeric variable: one level,
   one column), as for a dense matrix: the row loop below visits every term
   of every row through its block, which costs several times more when
   rows are dense.  Its sums by group go to a small accumulator, with those
   of up to GSUM_COLS - 1 other such terms (in cache, where the Q x G matrix
   is not), then to the matrix: each is still the sum over its rows in row
   order, as in the row loop. */
static int gsum_bycol(const sterm *T)
{
    return T->L == 1 && T->nf == 0 && T->ns == 1 && T->nn == 1 && T->nnc[0] == 1;
}

/* A single factor, optionally multiplied by a single numeric column,
   already has both its codes and values in the input. */
static int simple_factor(const sterm *t)
{
    return t->nf == 1 && t->ns == 1 && (t->nn == 0 || (t->nn == 1 && t->nnc[0] == 1));
}

typedef struct {
    const sctx *S;
    const int *toff;
    const int *bycol;    /* the terms summed column by column, nbc of them */
    int nbc;
    const int *rterm;    /* the terms of the row loop, nrt of them */
    int nrt, nsimple; /* first nsimple use input codes and values directly */
    int nk, Q, K, offY, np;
    int ncount;          /* 1: the sums of the weights by column too (no row loop) */
    const int *const *codes;
    const double *w, *Y;
    const int *pa, *pb;  /* the pairs: codes indices */
    const int *G;
    const double *const *columns;
} gsum_ctx;

/* On a narrow additive numeric design, read each column in place and
   compute a row's weighted values once for all groupings. */
enum { GSUM_DIRECT_MAX = 8 };

static void gsum_direct_rows(const gsum_ctx *C, xtx_len start, int nb, double **acc, const double *wb)
{
    int Q = C->Q;
    for (int r = 0; r < nb; r++) {
        double values[GSUM_DIRECT_MAX];
        values[0] = wb[r];
        for (int j = 1; j < Q; j++) values[j] = wb[r] * C->columns[j][start + r];
        for (int k = 0; k < C->nk; k++) {
            double *group = acc[k] + (size_t) Q * (C->codes[k][start + r] - 1);
            for (int j = 0; j < Q; j++) group[j] += values[j];
        }
    }
}

/* Sums by group of m <= GSUM_COLS columns x (scaled by w, unless NULL)
   over rows i0 .. i1 - 1, into d, G x m interleaved: the sums of group g
   at d[m (g - 1) + c] (codes are 1..G).  One pass over the rows for the m
   columns: a row reads its code and weight once, and its m sums share a
   cache line, where m passes would read each code and weight m times and
   touch m lines.  Each sum is still over its rows in row order. */
enum { GSUM_COLS = 4 };

static void gsum_cols(const int *ck, const double *w, const double *const *x, int m,
		      xtx_len i0, xtx_len i1, double *d)
{
    d -= m;
    if (m == GSUM_COLS) {
	const double *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3];
	if (w) {
	    for (xtx_len i = i0; i < i1; i++) {
		double wi = w[i], *a = d + (size_t) GSUM_COLS * ck[i];
		a[0] += wi * x0[i];
		a[1] += wi * x1[i];
		a[2] += wi * x2[i];
		a[3] += wi * x3[i];
	    }
	} else {
	    for (xtx_len i = i0; i < i1; i++) {
		double *a = d + (size_t) GSUM_COLS * ck[i];
		a[0] += x0[i];
		a[1] += x1[i];
		a[2] += x2[i];
		a[3] += x3[i];
	    }
	}
	return;
    }
    for (xtx_len i = i0; i < i1; i++) {
	double wi = w ? w[i] : 1.0, *a = d + (size_t) m * ck[i];
	for (int c = 0; c < m; c++) a[c] += w ? wi * x[c][i] : x[c][i];
    }
}

typedef struct {
    const gsum_ctx *C;
    double ***acc, ***pacc, ***dacc, **wb;
    int ***F;
    double ***N;
} gsum_job;

/* dacc: per effect k, nbc accumulators of G[k] doubles (zeroed before the row pass), in
   blocks of GSUM_COLS columns (see gsum_cols()), then ncount more for the
   sums of the weights.  With no term left to the row loop and no Y
   (ncount), those sums are made by column too: the row loop would visit
   a line of the Q x G matrix per row for them alone. */
static void struct_gsum_rows(void *ctx, int worker, xtx_len i0_, xtx_len i1, int first, int last)
{
    const gsum_job *job = ctx;
    const gsum_ctx *C = job->C;
    double **acc = job->acc[worker], **pacc = job->pacc[worker], **dacc = job->dacc[worker];
    int **F = job->F[worker];
    double **N = job->N[worker], *wb = job->wb[worker];
    (void) first; (void) last;
    const sctx *S = C->S;
    xtx_len n = S->n;
    int Q = C->Q, K = C->K, offY = C->offY, nbc = C->nbc, nd = nbc + C->ncount;
    /* the terms summed by column, each over all the rows of the chunk, so
       that its accumulator stays in cache (codes are 1..G[k]) */
    for (int k = 0; k < C->nk && nd > 0; k++) {
	if (C->G[k] == 0) continue; /* (no group: no accumulator, and memset of a NULL pointer is undefined) */
	if (C->ncount) {
	    const int *ck = C->codes[k];
	    double *d = dacc[k] + (size_t) C->G[k] * nbc - 1;
	    if (C->w) for (xtx_len i = i0_; i < i1; i++) d[ck[i]] += C->w[i];
	    else for (xtx_len i = i0_; i < i1; i++) d[ck[i]] += 1.0;
	}
	const double *x[GSUM_COLS];
	int m = 0, j = 0;
	for (int t = 0; t < S->nt; t++) {
	    if (!C->bycol[t]) continue;
	    x[m++] = S->t[t].num[0];
	    if (m == GSUM_COLS || j + m == nbc) {
		gsum_cols(C->codes[k], C->w, x, m, i0_, i1, dacc[k] + (size_t) C->G[k] * j);
		j += m;
		m = 0;
	    }
	}
    }
    for (xtx_len i0 = i0_; i0 < i1; i0 += BLOCK) {
	int nb = (int) (i1 - i0 < BLOCK ? i1 - i0 : BLOCK);
	for (int it = C->nsimple; it < C->nrt; it++) {
	    int t = C->rterm[it];
	    term_block(&S->t[t], n, i0, nb, F[t], N[t]);
	}
	for (int r = 0; r < nb; r++) wb[r] = C->w ? C->w[i0 + r] : 1.0;
	if (C->columns) gsum_direct_rows(C, i0, nb, acc, wb);
	for (int k = 0; !C->columns && !C->ncount && k < C->nk; k++) {
	    const int *ck = C->codes[k] + i0;
	    double *a = acc[k];
	    for (int it = 0; it < C->nsimple; it++) {
		int t = C->rterm[it];
		const sterm *Tt = &S->t[t];
		const int *code = Tt->code[0] + i0;
		double *dst = a + C->toff[t] + (Tt->adj[0] - 1);
		if (Tt->nn) {
		    const double *x = Tt->num[0] + i0;
		    for (int r = 0; r < nb; r++)
			dst[(size_t) Q * (ck[r] - 1) + code[r]] += wb[r] * x[r];
		} else {
		    for (int r = 0; r < nb; r++)
			dst[(size_t) Q * (ck[r] - 1) + code[r]] += wb[r];
		}
	    }
	    for (int r = 0; r < nb; r++) {
		double wi = wb[r];
		double *base = a + (size_t) Q * (ck[r] - 1);
		base[0] += wi;
		for (int it = C->nsimple; it < C->nrt; it++) {
		    int t = C->rterm[it], o = C->toff[t];
		    const sterm *Tt = &S->t[t];
		    int L = Tt->L, f = F[t][r];
		    const double *Nt = N[t] + r;
		    for (int u = 0; u < Tt->ns; u++)
			base[o + f + L * u] += wi * Nt[(size_t) u * BLOCK];
		}
		for (int j = 0; j < K; j++)
		    base[offY + j] += wi * C->Y[i0 + r + (xtx_len) j * n];
	    }
	}
	for (int q = 0; q < C->np; q++) {
	    const int *ca = C->codes[C->pa[q]] + i0, *cb = C->codes[C->pb[q]] + i0;
	    size_t Gb = (size_t) C->G[C->pb[q]];
	    double *a = pacc[q];
	    for (int r = 0; r < nb; r++) a[(size_t) (ca[r] - 1) * Gb + (cb[r] - 1)] += wb[r];
	}
    }
}

/* The strided scatter can dominate the row pass when most groups
   contain few rows. Keep worker-local sums and join between ranges. */
static void scatter_columns(const gsum_job *job, int T)
{
    const gsum_ctx *C = job->C;
    const sctx *S = C->S;
    int Q = C->Q, nbc = C->nbc, nd = nbc + C->ncount;
    if (!nd) return;
    int step = XTX_OUTPUT_CHUNK / nd;
    if (step < 1) step = 1;
    for (int k = 0; k < C->nk; k++) {
        int Gk = C->G[k];
        for (int start = 0; start < Gk;) {
            int end = !xtx_check_interrupt || Gk - start < step ? Gk : start + step;
            int worker;
#ifdef _OPENMP
#pragma omp parallel for if(T > 1) num_threads(T) schedule(static)
#endif
            for (worker = 0; worker < T; worker++) {
                double **acc = job->acc[worker], **dacc = job->dacc[worker];
                if (C->ncount) {
                    const double *d = dacc[k] + (size_t) Gk * nbc;
                    for (int g = start; g < end; g++) acc[k][(size_t) Q * g] = d[g];
                }
                for (int t = 0, j = 0; t < S->nt; t++) {
                    if (!C->bycol[t]) continue;
                    /* column j: in the block that starts at column j0, of m columns */
                    int j0 = j - j % GSUM_COLS, m = nbc - j0 < GSUM_COLS ? nbc - j0 : GSUM_COLS;
                    const double *d = dacc[k] + (size_t) Gk * j0 + (j - j0);
                    double *a = acc[k] + C->toff[t];
                    for (int g = start; g < end; g++) a[(size_t) Q * g] = d[(size_t) m * g];
                    j++;
                }
            }
            if (end < Gk) xtx_check_interrupt();
            start = end;
        }
    }
}

/* Rows of the matrices: 1 (the weights), then each term's moments (the
   intercept is covered by row 0). */
static int gsum_offsets(const sctx *S, int *toff, double *work)
{
    int Q = 1;
    *work = 1.0;
    for (int t = 0; t < S->nt; t++) {
	const sterm *Tt = &S->t[t];
	if (Tt->nf == 0 && Tt->nn == 0) { if (toff) toff[t] = -1; continue; }
	if (Tt->L < 0) xtx_error("internal error: term too large for the structured kernel");
	if (toff) toff[t] = Q;
	Q += Tt->L * Tt->ns;
	*work += Tt->ns + Tt->nf + Tt->nn;
    }
    return Q;
}

int xtx_core_gsum_rows(const sctx *S)
{
    double work;
    return gsum_offsets(S, NULL, &work);
}

void xtx_core_struct_gsum(const sctx *Sp, int nk, const int *const *codes, const int *G,
			  const double *w, const double *Y, int K, int np, const int *pa,
			  const int *pb, int nthreads, double **mats, double **cross)
{
    const sctx S = *Sp;
    xtx_len n = S.n;
    /* term offsets: the intercept (no component) is covered by row 0 */
    int *toff = (int *) xtx_alloc(S.nt > 0 ? S.nt : 1, sizeof(int));
    double work;
    int Q = gsum_offsets(&S, toff, &work);
    int offY = Q;
    Q += K;
    const double *columns[GSUM_DIRECT_MAX];
    int direct_cols = nk > 1 && Q >= 3 && Q <= GSUM_DIRECT_MAX;
    for (int t = 0; direct_cols && t < S.nt; t++) {
        if (toff[t] < 0) continue;
        const sterm *term = &S.t[t];
        direct_cols = term->nf == 0 && term->nn == 1 && term->nnc[0] == term->ns;
        if (direct_cols)
            for (int j = 0; j < term->ns; j++) columns[toff[t] + j] = term->num[0] + (xtx_len) j * n;
    }
    if (direct_cols)
        for (int j = 0; j < K; j++) columns[offY + j] = Y + (xtx_len) j * n;
    int *bycol = (int *) xtx_alloc(S.nt > 0 ? S.nt : 1, sizeof(int)), nbc = 0;
    int *rterm = (int *) xtx_alloc(S.nt > 0 ? S.nt : 1, sizeof(int)), nrt = 0;
    for (int t = 0; !direct_cols && t < S.nt; t++) {
	nbc += bycol[t] = toff[t] >= 0 && gsum_bycol(&S.t[t]);
	if (toff[t] >= 0 && !bycol[t]) rterm[nrt++] = t;
    }
    int nsimple = 0;
    for (int i = 0; i < nrt; i++) {
        int t = rterm[i];
        if (simple_factor(&S.t[t])) {
            rterm[i] = rterm[nsimple];
            rterm[nsimple++] = t;
        }
    }
    int ncount = !direct_cols && nrt == 0 && K == 0;
    /* one accumulator: the nk matrices, then the np dense crosstabs */
    xtx_len *off = (xtx_len *) xtx_alloc((size_t) nk + np + 1, sizeof(xtx_len));
    off[0] = 0;
    for (int k = 0; k < nk; k++) off[k + 1] = off[k] + (xtx_len) Q * G[k];
    for (int q = 0; q < np; q++) off[nk + q + 1] = off[nk + q] + (xtx_len) G[pa[q]] * G[pb[q]];
    xtx_len len = off[nk + np];
    work = nk * (work + K) + np;
    int T = xtx_reduce_threads(nthreads, n, n * work, (double) len);
    /* one thread and no crosstabs: the sums go to the matrices; otherwise
       each chunk sums into a contiguous buffer (chunk 0's: buf0), and the
       buffers are added in chunk order */
    int direct = T == 1 && np == 0;
    double *buf0 = NULL;
    if (!direct) {
	buf0 = (double *) xtx_alloc((size_t) (len > 0 ? len : 1), sizeof(double));
	xtx_clear_output(buf0, len);
    }
    double ***acc = (double ***) xtx_alloc(T, sizeof(double **));
    double ***pacc = (double ***) xtx_alloc(T, sizeof(double **));
    double **bufs = (double **) xtx_alloc(T, sizeof(double *));
    int ***F = (int ***) xtx_alloc(T, sizeof(int **));
    double ***N = (double ***) xtx_alloc(T, sizeof(double **));
    double **wb = (double **) xtx_alloc(T, sizeof(double *));
    double ***dacc = (double ***) xtx_alloc(T, sizeof(double **));
    int nta = S.nt > 0 ? S.nt : 1;
    for (int t = 0; t < T; t++) {
	acc[t] = (double **) xtx_alloc(nk > 0 ? nk : 1, sizeof(double *));
	pacc[t] = (double **) xtx_alloc(np > 0 ? np : 1, sizeof(double *));
	if (direct) {
	    bufs[t] = NULL;
	    for (int k = 0; k < nk; k++) acc[t][k] = mats[k];
	} else {
	    bufs[t] = t == 0 ? buf0 : (double *) xtx_alloc((size_t) (len > 0 ? len : 1), sizeof(double));
	    for (int k = 0; k < nk; k++) acc[t][k] = bufs[t] + off[k];
	    for (int q = 0; q < np; q++) pacc[t][q] = bufs[t] + off[nk + q];
	}
	F[t] = (int **) xtx_alloc(nta, sizeof(int *));
	N[t] = (double **) xtx_alloc(nta, sizeof(double *));
	for (int it = nsimple; it < nrt; it++) {
	    int u = rterm[it];
	    F[t][u] = (int *) xtx_alloc(BLOCK, sizeof(int));
	    N[t][u] = (double *) xtx_alloc((size_t) BLOCK * (S.t[u].ns > 0 ? S.t[u].ns : 1), sizeof(double));
	}
	wb[t] = (double *) xtx_alloc(BLOCK, sizeof(double));
	dacc[t] = (double **) xtx_alloc(nk > 0 ? nk : 1, sizeof(double *));
	for (int k = 0; k < nk; k++)
	    dacc[t][k] = nbc + ncount > 0 ? (double *) xtx_alloc((size_t) (nbc + ncount) * G[k], sizeof(double)) : NULL;
    }
    gsum_ctx C = { &S, toff, bycol, nbc, rterm, nrt, nsimple, nk, Q, K, offY, np, ncount, codes, w, Y,
                   pa, pb, G, direct_cols ? columns : NULL };
    gsum_job job = { &C, acc, pacc, dacc, wb, F, N };
    for (int t = 0; t < T; t++) {
        if (t) xtx_clear_output(bufs[t], len);
        for (int k = 0; k < nk; k++)
            xtx_clear_output(dacc[t][k], (xtx_len) (nbc + ncount) * G[k]);
    }
    xtx_reduce_batches(n, T, BLOCK, 1, work, struct_gsum_rows, &job);
    scatter_columns(&job, T);
    if (T > 1) xtx_combine(bufs, T, len);
    if (!direct) {
	for (int k = 0; k < nk; k++) memcpy(mats[k], buf0 + off[k], sizeof(double) * (size_t) Q * G[k]);
	for (int q = 0; q < np; q++)
	    memcpy(cross[q], buf0 + off[nk + q], sizeof(double) * (size_t) G[pa[q]] * G[pb[q]]);
    }
}
