/*
 *  XtX core: sums of the design's columns by group, from its term
 *  structure (see structured.c), in one pass over the rows.
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

#include "xtx_core.h"

/* ------------------------------------------------------------------------
   Structured grouped sums.

   For each grouping k with codes c_k (1..G_k), a Q x G_k matrix whose
   column g holds, over the rows i with c_k(i) = g:
     row 0:                 sum w_i
     rows off_t + F + L_t u: sum w_i N_t(i)[u] over rows with F_t(i) = F
                            (term t of the design, its combined level F and
                            numeric product u; see structured.c), for every
                            term but the intercept (row 0 covers it).
   One pass over the rows for all groupings: the Q sums of a row for
   grouping k are contiguous. Scalar numeric terms update these sums
   directly alongside the weight, without a separate scatter pass.

   On several threads: fixed row chunks (whole blocks of BLOCK rows), each
   with its own sums, added in chunk order (xtx_reduce_threads()); one
   thread is the single-threaded pass. Contract the tables into the nk
   final grouped matrices before returning to the caller.
   ------------------------------------------------------------------------ */

static int simple_numeric(const sterm *T)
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
    const double *const *x;    /* scalar numeric inputs, in offset order */
    const int *offset;
    int nx;
    const int *rterm;    /* the terms of the row loop, nrt of them */
    int nrt, nsimple; /* first nsimple use input codes and values directly */
    int nk, Q;
    const int *const *codes;
    const double *w;
} gsum_ctx;

typedef struct {
    const gsum_ctx *C;
    double ***acc;
    const double *ones;
    int ***F;
    double ***N;
    xtx_sums *sums;
} gsum_job;

static void struct_gsum_rows(const gsum_job *job, int worker, xtx_len i0_, xtx_len i1)
{
    const gsum_ctx *C = job->C;
    double **acc = job->acc[worker];
    int **F = job->F[worker];
    double **N = job->N[worker];
    const sctx *S = C->S;
    xtx_len n = S->n;
    int Q = C->Q;
    for (xtx_len i0 = i0_; i0 < i1; i0 += BLOCK) {
	int nb = (int) (i1 - i0 < BLOCK ? i1 - i0 : BLOCK);
	for (int it = C->nsimple; it < C->nrt; it++) {
	    int t = C->rterm[it];
	    term_block(&S->t[t], n, i0, nb, F[t], N[t]);
	}
	const double *wb = C->w ? C->w + i0 : job->ones;
	for (int k = 0; k < C->nk; k++) {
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
		for (int j = 0; j < C->nx; j++)
		    base[C->offset[j]] += wi * C->x[j][i0 + r];
		for (int it = C->nsimple; it < C->nrt; it++) {
		    int t = C->rterm[it], o = C->toff[t];
		    const sterm *Tt = &S->t[t];
		    int L = Tt->L, f = F[t][r];
		    const double *Nt = N[t] + r;
		    for (int u = 0; u < Tt->ns; u++)
			base[o + f + L * u] += wi * Nt[(size_t) u * BLOCK];
		}
	    }
	}
    }
}

static void gsum_batch(void *ctx, int worker, xtx_len start, xtx_len end, int first, int last)
{
    const gsum_job *job = ctx;
    xtx_sums *sums = &job->sums[worker];
    (void) first;
    for (xtx_len i = start, m; i < end; i += m) {
	m = xtx_sums_room(sums, end - i);
	struct_gsum_rows(job, worker, i, i + m);
	xtx_sums_add(sums, m);
    }
    if (last) xtx_sums_end(sums);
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
	if (Tt->L < 0 || Tt->ns < 0 || (Tt->L && Tt->ns > (INT_MAX-Q)/Tt->L))
            xtx_error("internal error: term too large for the structured kernel");
	if (toff) toff[t] = Q;
	Q += Tt->L * Tt->ns;
	*work += Tt->ns + Tt->nf + Tt->nn;
    }
    return Q;
}

int xtx_core_gsum_fits(const sctx *S, int nk, const int *G)
{
    /* All tables stay live through contraction. The row route works
       one grouping at a time. Allow one result of that size plus the
       weight slot, or the shared scratch budget if larger. */
    double groups = 0;
    int largest = 0;
    for (int k = 0; k < nk; k++) {
        groups += G[k];
        if (G[k] > largest) largest = G[k];
    }
    double work;
    double cells = groups * gsum_offsets(S,NULL,&work);
    return cells <= largest * (S->p + 1.0) || cells * sizeof(double) <= XTX_RED_MAX_BYTES;
}

void xtx_core_group_sums(const sctx *Sp, int nk, const int *const *codes, const int *G,
                         const double *w, int nthreads, double **out)
{
    if (!nk) return;
    const sctx S = *Sp;
    xtx_len n = S.n;
    size_t nta = at_least_one(S.nt);
    int *toff = xtx_alloc(nta, sizeof(int));
    double work;
    int Q = gsum_offsets(&S, toff, &work);
    double **mats = xtx_alloc(nk, sizeof(double *));
    for (int k = 0; k < nk; k++) {
        if (G[k] < 0 || G[k] > PTRDIFF_MAX / Q) xtx_error("invalid group count");
        mats[k] = xtx_alloc(at_least_one((xtx_len) Q * G[k]), sizeof(double));
    }
    /* Release the extra workers' tables before expanding the contrasts. */
    void *mark = xtx_mark();
    const double **x = xtx_alloc(nta, sizeof(*x));
    int *offset = xtx_alloc(nta, sizeof(int)), nx = 0;
    int *rterm = xtx_alloc(nta, sizeof(int)), nrt = 0;
    for (int t = 0; t < S.nt; t++) {
	if (toff[t] < 0) continue;
	if (simple_numeric(&S.t[t])) {
	    x[nx] = S.t[t].num[0];
	    offset[nx++] = toff[t];
	} else rterm[nrt++] = t;
    }
    int nsimple = 0;
    for (int i = 0; i < nrt; i++) {
        int t = rterm[i];
        if (simple_factor(&S.t[t])) {
            rterm[i] = rterm[nsimple];
            rterm[nsimple++] = t;
        }
    }
    double len = 0;
    for (int k = 0; k < nk; k++) len += (double) Q * G[k];
    work *= nk;
    int T = xtx_reduce_threads(nthreads, xtx_block_count(n, BLOCK), n * work, len);
    /* The first worker accumulates directly in the shared tables.
       Index the same buffers by worker for the pass and by group for the merge. */
    double ***acc = (double ***) xtx_alloc(T, sizeof(double **));
    double ***bufs = (double ***) xtx_alloc(at_least_one(nk), sizeof(double **));
    for (int t = 0; t < T; t++) acc[t] = (double **) xtx_alloc(at_least_one(nk), sizeof(double *));
    for (int k = 0; k < nk; k++) {
        bufs[k] = xtx_chunk_acc(mats[k], T, (xtx_len) Q * G[k]);
        for (int t = 0; t < T; t++) acc[t][k] = bufs[k][t];
    }
    int ***F = (int ***) xtx_alloc(T, sizeof(int **));
    double ***N = (double ***) xtx_alloc(T, sizeof(double **));
    double *ones = w ? NULL : xtx_alloc(BLOCK, sizeof(double));
    if (ones) for (int r = 0; r < BLOCK; r++) ones[r] = 1.0;
    for (int t = 0; t < T; t++) {
	F[t] = (int **) xtx_alloc(nta, sizeof(int *));
	N[t] = (double **) xtx_alloc(nta, sizeof(double *));
	for (int it = nsimple; it < nrt; it++) {
	    int u = rterm[it];
	    F[t][u] = (int *) xtx_alloc(BLOCK, sizeof(int));
	    N[t][u] = (double *) xtx_alloc((size_t) BLOCK * (S.t[u].ns > 0 ? S.t[u].ns : 1), sizeof(double));
	}
    }
    gsum_ctx C = { &S, toff, x, offset, nx, rterm, nrt, nsimple, nk, Q, codes, w };
    xtx_sums *sums = (xtx_sums *) xtx_alloc(T, sizeof(xtx_sums));
    xtx_len *size = xtx_alloc(at_least_one(nk), sizeof(xtx_len));
    for (int k = 0; k < nk; k++) size[k] = (xtx_len) Q * G[k];
    for (int t = 0; t < T; t++) {
	for (int k = 0; k < nk; k++) xtx_clear_output(acc[t][k], size[k]);
	xtx_sums_init(&sums[t], xtx_chunk_start(n, T, t + 1, BLOCK) - xtx_chunk_start(n, T, t, BLOCK), work, nk, acc[t], size);
    }
    gsum_job job = { &C, acc, ones, F, N, sums };
    xtx_reduce_batches(n, T, BLOCK, 1, work, gsum_batch, &job);
    for (int k = 0; k < nk; k++) xtx_combine(bufs[k], T, size[k]);
    xtx_release(mark);
    for (int k = 0; k < nk; k++)
        if (G[k]) xtx_core_gsum_contract(&S, mats[k], Q, G[k], out[k]);
}
