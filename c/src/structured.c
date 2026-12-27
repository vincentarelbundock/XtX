/*
 *  XtX core: column-structured algebra on a plain design.
 *
 *  Row i of term t of the dense matrix is the Kronecker product of its
 *  components' rows.  Split the components into factors and numerics:
 *  the factors give one combined level F_t(i) (0 .. L_t - 1, the first
 *  factor varying fastest) and the numerics a vector N_t(i) of ns_t
 *  products (the first numeric varying fastest).  Then
 *
 *      X_t[i, colmap_t[u, k]] = N_t(i)[u] * C_t[F_t(i), k]
 *
 *  where C_t is the Kronecker product of the factors' contrast matrices.
 *  Products with the design reduce to sums over rows of N's within
 *  combined levels (moments), followed by small dense products with the
 *  C_t, done by the host (or here, for X'X).  The moments are computed in
 *  blocks of rows so that each block's levels and products stay in cache.
 *
 *  Only for designs whose inputs are all finite, with no missing factor
 *  codes, and whose products cannot overflow (checked by
 *  xtx_core_struct_ok): then the results agree with the dense computation
 *  up to rounding.
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

#include <string.h>
#include <stdint.h>
#include <float.h>
#include <math.h>
#include <limits.h>
#ifdef __SSE2__
#include <emmintrin.h>
#endif
#include "xtx_core.h"
#ifdef _OPENMP
#include <omp.h>
#endif

/* ------------------------------------------------------------------------
   Building the term structure.
   ------------------------------------------------------------------------ */

void xtx_core_term_intercept(sterm *T, int off)
{
    memset(T, 0, sizeof(sterm));
    T->L = 1; T->ns = 1; T->kc = 1; T->count = 1; T->off = off;
}

/* The products of the components' sizes so far, in double (to detect int
   overflow): combined levels, contrast columns, numeric columns, and all
   columns (the stride of the next component). */
static void term_sizes(const sterm *T, double *L, double *kc, double *ns, double *stride)
{
    *L = *kc = *ns = 1.0;
    for (int f = 0; f < T->nf; f++) { *L *= T->nrc[f]; *kc *= T->fnc[f]; }
    for (int c = 0; c < T->nn; c++) *ns *= T->nnc[c];
    *stride = *kc * *ns;
}

static int clamp_int(double x)
{
    return x > INT_MAX / 2 ? 1 : (int) x;
}

/* The arrays of a term's components: 4 of pointers, then 12 of ints. */
size_t xtx_core_term_store(int ncomp)
{
    size_t b = (size_t) (ncomp > 0 ? ncomp : 0) * (4 * sizeof(void *) + 12 * sizeof(int));
    return (b + 15) / 16 * 16;
}

void xtx_core_term_begin(sterm *T, int off, int count, int ncomp, void *store)
{
    memset(T, 0, sizeof(sterm));
    T->off = off;
    T->count = count;
    T->L = 1; T->ns = 1; T->kc = 1;
    if (ncomp >= SMAXC) xtx_error("internal error: term with too many variables");
    if (ncomp <= 0) return;
    T->ncap = ncomp;
    size_t m = (size_t) ncomp;
    void **pp = (void **) store;
    T->code = (const int **) pp; pp += m;
    T->cm = (const double **) pp; pp += m;
    T->cmap = (const int **) pp; pp += m;
    T->num = (const double **) pp; pp += m;
    int *ip = (int *) pp;
    int **f[12] = {&T->fvar, &T->fsel, &T->adj, &T->lstride, &T->nrc, &T->fnc,
		   &T->fstride, &T->nvar, &T->nnc, &T->nstride, &T->ckind, &T->cidx};
    for (int j = 0; j < 12; j++) { *f[j] = ip; ip += m; }
}

void xtx_core_term_factor(sterm *T, int var, int sel, const int *code, int logical,
			  const double *cm, int nrc, int fnc)
{
    if (T->nf + T->nn >= T->ncap) xtx_error("internal error: term with too many variables");
    double L, kc, ns, stride;
    term_sizes(T, &L, &kc, &ns, &stride);
    int c = T->nf++;
    T->ckind[T->nf + T->nn - 1] = 0;
    T->cidx[T->nf + T->nn - 1] = c;
    T->code[c] = code;
    T->fvar[c] = var;
    T->fsel[c] = sel;
    T->adj[c] = logical ? 1 : 0;
    T->cm[c] = cm;
    T->cmap[c] = NULL;
    T->nrc[c] = nrc;
    T->fnc[c] = fnc;
    T->lstride[c] = clamp_int(L);
    T->fstride[c] = clamp_int(stride);
    T->L = clamp_int(L * nrc);
    T->kc = clamp_int(kc * fnc);
}

void xtx_core_term_factor_map(sterm *T, int var, int sel, const int *code, int logical,
			      const int *map, int nrc, int fnc)
{
    for (int a = 0; a < nrc; a++)
	if (map[a] >= fnc) xtx_error("internal error: invalid contrast map");
    xtx_core_term_factor(T, var, sel, code, logical, NULL, nrc, fnc);
    T->cmap[T->nf - 1] = map;
}

/* The l x k matrix of an index map. */
static const double *dense_of_map(const int *map, int l, int k)
{
    xtx_len len = (xtx_len) l * k;
    double *m = (double *) xtx_alloc(len > 0 ? (size_t) len : 1, sizeof(double));
    memset(m, 0, sizeof(double) * (size_t) len);
    for (int a = 0; a < l; a++)
	if (map[a] >= 0 && map[a] < k) m[a + (xtx_len) l * map[a]] = 1.0;
    return m;
}

const double *xtx_core_factor_dense(const sterm *T, int f)
{
    return T->cm[f] ? T->cm[f] : dense_of_map(T->cmap[f], T->nrc[f], T->fnc[f]);
}

void xtx_core_term_numeric(sterm *T, int var, const double *x, int nnc)
{
    if (T->nf + T->nn >= T->ncap) xtx_error("internal error: term with too many variables");
    double L, kc, ns, stride;
    term_sizes(T, &L, &kc, &ns, &stride);
    int c = T->nn++;
    T->ckind[T->nf + T->nn - 1] = 1;
    T->cidx[T->nf + T->nn - 1] = c;
    T->num[c] = x;
    T->nvar[c] = var;
    T->nnc[c] = nnc;
    T->nstride[c] = clamp_int(stride);
    T->ns = clamp_int(ns * nnc);
}

void xtx_core_term_end(sterm *T)
{
    double L, kc, ns, stride;
    term_sizes(T, &L, &kc, &ns, &stride);
    if (L > INT_MAX / 2 || kc > INT_MAX / 2 || ns > INT_MAX / 2) {
	/* too large for the structured kernels (xtx_core_struct_ok declines) */
	T->L = T->kc = T->ns = -1;
    }
}

/* Offset of numeric column u (u < T->ns) of term T among the term's
   columns: u's digits in the radices nnc (first fastest) times the
   numeric components' strides. */
static inline int num_offset(const sterm *T, int u)
{
    int part = 0;
    for (int q = 0; q < T->nn; q++) {
	part += (u % T->nnc[q]) * T->nstride[q];
	u /= T->nnc[q];
    }
    return part;
}

/* Numeric products of rows i0 .. i0 + nb - 1, packed in BLAS columns. */
static void numeric_products(const sterm *T, xtx_len n, xtx_len i0, int nb, int ld, double *N)
{
    if (T->nn == 0) {
	for (int r = 0; r < nb; r++) N[r] = 1.0;
	return;
    }
    /* built component by component, first fastest; columns of later
       components are written from the highest down, so that each product
       reads columns not yet overwritten */
    int len = 1;
    for (int c = 0; c < T->nn; c++) {
	int nc = T->nnc[c];
	const double *v = T->num[c] + i0;
	if (c == 0) {
	    for (int j = 0; j < nc; j++)
		memcpy(N + (size_t) j * ld, v + (xtx_len) j * n, sizeof(double) * nb);
	} else {
	    for (int j = nc - 1; j >= 0; j--) {
		const double *x = v + (xtx_len) j * n;
		for (int u = len - 1; u >= 0; u--) {
		    double *dst = N + (size_t) (u + len * j) * ld;
		    const double *src = N + (size_t) u * ld;
		    for (int r = 0; r < nb; r++) dst[r] = src[r] * x[r];
		}
	    }
	}
	len *= nc;
    }
}

/* Combined factor levels and numeric products for the structured kernels. */
void term_block(const sterm *T, xtx_len n, xtx_len i0, int nb, int *F, double *N)
{
    for (int r = 0; r < nb; r++) F[r] = 0;
    for (int c = 0; c < T->nf; c++) {
	const int *code = T->code[c] + i0;
	int a = T->adj[c] - 1, ls = T->lstride[c];
	for (int r = 0; r < nb; r++) F[r] += (code[r] + a) * ls;
    }
    numeric_products(T, n, i0, nb, BLOCK, N);
}

/* With no factor contrasts, the numeric term products occupy consecutive
   columns in model-matrix order. Pack a pair of designs one block at a
   time and accumulate their rectangular cross-product. */
void xtx_core_numeric_block(const sctx *S, xtx_len i, int nb, int ld, double *buf)
{
    for (int t = 0; t < S->nt; t++) {
        const sterm *term = &S->t[t];
        numeric_products(term, S->n, i, nb, ld, buf + (size_t) ld * term->off);
    }
}

/* A wide block can spend seconds in a single BLAS call. Split the
   output, never the dot product: all row blocks still accumulate in order.
   The packed operands remain valid until the next block is prepared. */
typedef struct {
    const double *a, *b; /* b == NULL for the upper triangle of A'A */
    double *out;
    int lda, ldb, k;
    int from, to;  /* rows of the packed block for the scalar moments */
} packed_product;

/* Large BLAS calls need enough work to amortize threaded BLAS startup.
   The scalar factor loops use smaller batches. */
#define PRODUCT_TILE (XTX_RED_MIN_ROWS < 8192 ? 64 : 512)
#define MOMENT_BUDGET 16777216.0

static void product_tile(const packed_product *p, int ld, int i, int j, int m, int n)
{
    const double *a = p->a + (size_t) i * p->lda;
    double *out = p->out + (size_t) j * ld + i;
    if (!p->b && i == j) {
        xtx_dsyrk("U", "T", m, p->k, 1.0, a, p->lda, 1.0, out, ld);
    } else {
        const double *b = (p->b ? p->b : p->a) + (size_t) j * p->ldb;
        xtx_dgemm("T", "N", m, n, p->k, 1.0, a, p->lda, b, p->ldb, 1.0, out, ld);
    }
}

static void reduce_products(xtx_len rows, int T, double work, int m, int n, int upper, double scalar,
                            xtx_batch_fn run, void *ctx, packed_product **packed)
{
    int nr = rows < BLOCK ? (int) rows : BLOCK;
    int tile = PRODUCT_TILE;  /* smaller in tests */
    if (!xtx_check_interrupt || (scalar * nr <= MOMENT_BUDGET &&
        (double) m * n * nr <= (double) tile * tile * BLOCK)) {
        xtx_reduce_batches(rows, T, BLOCK, BLOCK, work, run, ctx);
        return;
    }
    /* Pack once per block. A wide interaction may be expensive even
       without any dense columns. Visit its factor sums in row order,
       leaving the full packed block intact for BLAS. */
    int step = scalar * nr > MOMENT_BUDGET ? (int) (MOMENT_BUDGET / scalar) : nr;
    if (step < 1) step = 1;
    packed_product *p = (packed_product *) xtx_alloc(T, sizeof(packed_product));
    *packed = p;
    xtx_len blocks = xtx_block_count(xtx_block_count(rows, BLOCK), T);
    for (xtx_len b = 0; b < blocks; b++) {
        int t;
        for (int r = 0; r < nr; r += step) {
#ifdef _OPENMP
#pragma omp parallel for if(T > 1) num_threads(T) schedule(static)
#endif
            for (t = 0; t < T; t++) {
                xtx_len start = xtx_chunk_start(rows, T, t, BLOCK) + b * BLOCK;
                xtx_len limit = xtx_chunk_start(rows, T, t + 1, BLOCK);
                xtx_len end = limit - start < BLOCK ? limit : start + BLOCK;
                if (!r) p[t].k = 0;
                p[t].from = r;
                p[t].to = r + step;
                if ((!b && !r) || start + r < end)
                    run(ctx, t, start, end, !b && !r, end == limit);
            }
            if (step < nr) xtx_check_interrupt();
        }
        for (int j = 0; j < n;) {
            int nj = n - j < tile ? n - j : tile;
            for (int i = 0; i < m && (!upper || i <= j);) {
                int mi = m - i < tile ? m - i : tile;
#ifdef _OPENMP
#pragma omp parallel for if(T > 1) num_threads(T) schedule(static)
#endif
                for (t = 0; t < T; t++)
                    if (p[t].k) product_tile(&p[t], m, i, j, mi, nj);
                xtx_check_interrupt();
                i += mi;
            }
            j += nj;
        }
    }
}

typedef struct {
    const sctx *A, *B;
    packed_product *packed;
    int ld;
    xtx_len len, bufsize;
    double *buf, **acc;
} numeric_gram_job;

static void numeric_gram_batch(void *ctx, int t, xtx_len start, xtx_len end, int first, int last)
{
    const numeric_gram_job *job = ctx;
    const sctx *A = job->A, *B = job->B;
    int ld = job->ld;
    double *a = job->buf + (size_t) t * job->bufsize, *b = a + (size_t) ld * A->p;
    (void) last;
    if (first) xtx_zero(job->acc[t], job->len);
    for (xtx_len i = start; i < end; i += BLOCK) {
        int nb = (int) (end - i < BLOCK ? end - i : BLOCK);
        xtx_core_numeric_block(A, i, nb, ld, a);
        xtx_core_numeric_block(B, i, nb, ld, b);
        if (job->packed) {
            packed_product p = { a, b, job->acc[t], ld, ld, nb, 0, nb };
            job->packed[t] = p;
        } else {
            xtx_dgemm("T", "N", A->p, B->p, nb, 1.0, a, ld, b, ld, 1.0, job->acc[t], A->p);
        }
    }
}

void xtx_core_numeric_gram(const sctx *A, const sctx *B, int nthreads, double *out)
{
    if (A->n != B->n) xtx_error("non-conformable arguments");
    xtx_len len = (xtx_len) A->p * B->p;
    int ld = A->n < BLOCK ? (int) A->n : BLOCK;
    xtx_len bufsize = ld * ((xtx_len) A->p + B->p);
    int T = xtx_reduce_threads(nthreads, A->n, (double) A->n * len,
                               (double) len + bufsize);
    double **acc = xtx_chunk_acc(out, T, len);
    double *buf = (double *) xtx_alloc((size_t) T * bufsize, sizeof(double));
    numeric_gram_job job = { A, B, NULL, ld, len, bufsize, buf, acc };
    if (!A->n) xtx_zero(out, len);
    reduce_products(A->n, T, (double) len, A->p, B->p, 0, 0.0, numeric_gram_batch, &job, &job.packed);
    xtx_combine(acc, T, len);
}

typedef struct {
    int *F;
    double *N;
} tblock;

/* The dense part of a design: the terms with a single level (the
   intercept and products of numeric variables). Their block columns are
   stored side by side in one BLOCK x q buffer (leading dimension BLOCK),
   so that their products with each other, with Y and with B use BLAS
   (cache blocking and vector instructions) in place. */
typedef struct {
    int q;          /* columns of the dense part */
    int *off;       /* per term: first column in the buffer, or -1 */
    double *buf;
} dpart;

/* Number of dense columns (terms with one level), as dense_part() counts
   them, without allocating its buffer.  `skip` (NULL, or a flag per term)
   leaves terms out of the dense part: the kernel computes them itself,
   from the variable in place (see xty_inplace()). */
static int dense_count(const sctx *S, const int *skip)
{
    int q = 0;
    for (int t = 0; t < S->nt; t++)
	if (S->t[t].L == 1 && !(skip && skip[t])) q += S->t[t].ns;
    return q;
}

/* off[t]: the term's first column in the buffer; -1 for a term with
   several levels; -2 for a term left out by `skip`, which has no block. */
static dpart dense_part(const sctx *S, const int *skip)
{
    dpart P;
    P.off = (int *) xtx_alloc(S->nt > 0 ? S->nt : 1, sizeof(int));
    P.q = 0;
    for (int t = 0; t < S->nt; t++) {
	if (skip && skip[t]) P.off[t] = -2;
	else if (S->t[t].L == 1) { P.off[t] = P.q; P.q += S->t[t].ns; }
	else P.off[t] = -1;
    }
    P.buf = P.q > 0 ? (double *) xtx_alloc((size_t) BLOCK * P.q, sizeof(double)) : NULL;
    return P;
}

static tblock *alloc_blocks(const sctx *S, const dpart *P)
{
    tblock *B = (tblock *) xtx_alloc(S->nt > 0 ? S->nt : 1, sizeof(tblock));
    for (int t = 0; t < S->nt; t++) {
	if (P->off[t] == -2) { B[t].F = NULL; B[t].N = NULL; continue; }
	B[t].F = (int *) xtx_alloc(BLOCK, sizeof(int));
	B[t].N = P->off[t] >= 0 ? P->buf + (size_t) BLOCK * P->off[t]
	    : (double *) xtx_alloc((size_t) BLOCK * S->t[t].ns, sizeof(double));
    }
    return B;
}

/* Can the structured kernels handle this design?  All factor codes
   present, all inputs finite, moments of a size that fits (`cap` doubles
   in all), and magnitudes bounded so that regrouping products cannot
   overflow or underflow: in every term, the non-zero products of its
   numeric inputs and of its contrast entries lie within [1e-50, 1e50]
   (bounds from each component's smallest and largest non-zero absolute
   value).  An entry of X'X is then a sum of products of four such factors,
   within [1e-200, 1e200], and the callers bound row scales and the other
   operand of a product so that every intermediate stays within 1e+-300. */
#define MAG_LO 1e-50
#define MAG_HI 1e50
/* The smallest non-zero and the largest absolute value of v (*mn: +Inf
   without a non-zero value; *mx: 0 for all zeros); returns 0, with *mn and
   *mx undefined, when a value is not finite.  Over chunks, in four
   independent chains without a branch per value (x * 0 is NaN for a value
   that is not finite, as in xtx_all_finite()): a test per value, with its
   early exits, took three times as long on the variables of a design.
   With SSE2 (every x86-64 processor), the chains are vectors and the
   minimum and maximum are minpd and maxpd: the compiler cannot use these
   for the scalar selects, which differ from them on NaN, and builds each
   select from a comparison and three logical operations instead, which
   doubled the time of the scan. maxpd and minpd return their second
   operand when either is NaN, so a NaN leaves the chains unchanged: it is
   caught by the z chains, and the function then returns 0. Results are
   the same as those of the scalar code. */
#ifdef __SSE2__
/* Chains 0-3 over v[i, i + 8): four pairs of values. */
#define RANGE_STEP_SSE2(k, off) do {					\
	__m128d a_ = _mm_andnot_pd(sgn, _mm_loadu_pd(v + i + (off)));	\
	__m128d b_ = _mm_or_pd(a_, _mm_and_pd(_mm_cmpeq_pd(a_, zero), inf)); \
	vz##k = _mm_add_pd(vz##k, _mm_mul_pd(a_, zero));		\
	vh##k = _mm_max_pd(a_, vh##k);					\
	vl##k = _mm_min_pd(b_, vl##k);					\
    } while (0)
#endif
static int range_scan(const double *v, xtx_len len, double *mn, double *mx)
{
    double lo = INFINITY, hi = 0.0;
#ifdef __SSE2__
    const __m128d sgn = _mm_set1_pd(-0.0), zero = _mm_setzero_pd(),
	inf = _mm_set1_pd(INFINITY);
#endif
    for (xtx_len i0 = 0; i0 < len; i0 += 4096) {
	xtx_len i1 = len - i0 < 4096 ? len : i0 + 4096, i = i0;
	double h0 = 0.0, h1 = 0.0, h2 = 0.0, h3 = 0.0;
	double l0 = INFINITY, l1 = INFINITY, l2 = INFINITY, l3 = INFINITY;
	double z0 = 0.0, z1 = 0.0, z2 = 0.0, z3 = 0.0;
#ifdef __SSE2__
	{
	    __m128d vh0 = zero, vh1 = zero, vh2 = zero, vh3 = zero,
		vl0 = inf, vl1 = inf, vl2 = inf, vl3 = inf,
		vz0 = zero, vz1 = zero, vz2 = zero, vz3 = zero;
	    for (; i + 8 <= i1; i += 8) {
		RANGE_STEP_SSE2(0, 0);
		RANGE_STEP_SSE2(1, 2);
		RANGE_STEP_SSE2(2, 4);
		RANGE_STEP_SSE2(3, 6);
	    }
	    vh0 = _mm_max_pd(_mm_max_pd(vh0, vh1), _mm_max_pd(vh2, vh3));
	    vl0 = _mm_min_pd(_mm_min_pd(vl0, vl1), _mm_min_pd(vl2, vl3));
	    vz0 = _mm_add_pd(_mm_add_pd(vz0, vz1), _mm_add_pd(vz2, vz3));
	    double hh[2], ll[2], zz[2];
	    _mm_storeu_pd(hh, vh0);
	    _mm_storeu_pd(ll, vl0);
	    _mm_storeu_pd(zz, vz0);
	    /* (the scalar chains take the lanes, and the rest of the chunk) */
	    h0 = hh[0]; h1 = hh[1];
	    l0 = ll[0]; l1 = ll[1];
	    z0 = zz[0]; z1 = zz[1];
	}
#endif
#define RANGE_STEP(k, x) do {					\
	    double a_ = fabs(x), b_ = a_ > 0.0 ? a_ : INFINITY;	\
	    z##k += a_ * 0.0;					\
	    h##k = a_ > h##k ? a_ : h##k;			\
	    l##k = b_ < l##k ? b_ : l##k;			\
	} while (0)
	for (; i + 4 <= i1; i += 4) {
	    RANGE_STEP(0, v[i]);
	    RANGE_STEP(1, v[i + 1]);
	    RANGE_STEP(2, v[i + 2]);
	    RANGE_STEP(3, v[i + 3]);
	}
	for (; i < i1; i++) RANGE_STEP(0, v[i]);
#undef RANGE_STEP
	if (z0 + z1 + z2 + z3 != 0.0) return 0;
	if (h1 > h0) h0 = h1;
	if (h3 > h2) h2 = h3;
	if (h2 > h0) h0 = h2;
	if (l1 < l0) l0 = l1;
	if (l3 < l2) l2 = l3;
	if (l2 < l0) l0 = l2;
	if (h0 > hi) hi = h0;
	if (l0 < lo) lo = l0;
    }
    *mn = lo;
    *mx = hi;
    return 1;
}

static void range_of(const double *v, xtx_len len, double *lo, double *hi, int *finite)
{
    double mn, mx;
    if (!range_scan(v, len, &mn, &mx)) { *finite = 0; return; }
    *lo = isfinite(mn) ? mn : 1.0;
    *hi = mx > 0.0 ? mx : 1.0;
}

int xtx_core_range_scan(const double *v, xtx_len len, double *mn, double *mx)
{
    return range_scan(v, len, mn, mx);
}

/* Repeated columns may be summed before the product only if both
   the operand and (for a quadratic form) the scaled operand fit. */
int xtx_core_safe_quad(const double *v, xtx_len len, double lo, double hi)
{
    double mn, mx;
    return range_scan(v, len, &mn, &mx) && mn >= XTX_PRODUCT_LO && mx <= XTX_PRODUCT_HI &&
        (mx == 0 || (lo * lo * mn >= XTX_PRODUCT_LO && hi * hi * mx <= XTX_PRODUCT_HI));
}

int xtx_core_safe_product(const double *v, xtx_len len)
{
    return xtx_core_safe_quad(v, len, 1., 1.);
}

/* X'Y can overflow or underflow with a finite X'X and solution. The
   linear QR operations can process a response in separate bands. Powers
   of two shift even the smallest subnormal and the largest double into
   [1e-120, 1e120], without erasing smaller observations in the column. */
#define RESPONSE_LO 1e-120
#define RESPONSE_HI 1e120
static const int response_exponent[] = {-720, 0, 720};

int xtx_core_response_check(const double *y, xtx_len len)
{
    double mn, mx;
    if (!range_scan(y, len, &mn, &mx)) return -1;
    return mn < RESPONSE_LO || mx > RESPONSE_HI;
}

static int response_band(double x)
{
    double a = fabs(x);
    return a < RESPONSE_LO ? 0 : (a > RESPONSE_HI ? 2 : 1);
}

xtx_len xtx_core_response_plan(const double *y, xtx_len n, xtx_len k, int *mask)
{
    xtx_len parts = 0;
    for (xtx_len j = 0; j < k; j++) {
        int m = 0;
        for (xtx_len i = 0; i < n; i++) {
            double x = y[j * n + i];
            if (x != 0) m |= 1 << response_band(x);
        }
        mask[j] = m ? m : 2; /* retain one part for an all-zero column */
        for (int b = 0; b < 3; b++) parts += (mask[j] >> b) & 1;
    }
    return parts;
}

void xtx_core_response_split(const double *y, xtx_len n, xtx_len k, const int *mask, double *out)
{
    for (xtx_len j = 0; j < k; j++) {
        for (int b = 0; b < 3; b++) {
            if (!(mask[j] & (1 << b))) continue;
            double scale = ldexp(1., -response_exponent[b]);
            for (xtx_len i = 0; i < n; i++) {
                double x = y[j * n + i];
                out[i] = response_band(x) == b ? x * scale : 0.;
            }
            out += n;
        }
    }
}

/* Combine design and response exponents in one ldexp. Applying either
   one first may overflow even if the final coefficient is representable. */
int xtx_core_response_restore(const double *a, xtx_len n, xtx_len parts, const int *mask,
                              xtx_len k, const int *col_exp, double *out)
{
    if (col_exp)
        for (xtx_len i = 0; i < n; i++)
            if (col_exp[i] < -1074 || col_exp[i] > 1024) return 0;
    for (xtx_len j = 0; j < k; j++) {
        int m = mask[j];
        if (m < 1 || m > 7) return 0;
        for (xtx_len i = 0; i < n; i++) out[i] = 0.;
        for (int b = 0; b < 3; b++) {
            if (!(m & (1 << b))) continue;
            if (parts-- == 0) return 0;
            for (xtx_len i = 0; i < n; i++)
                out[i] += ldexp(a[i], response_exponent[b] - (col_exp ? col_exp[i] : 0));
            a += n;
        }
        out += n;
    }
    return parts == 0;
}

/* Scales can be folded into products with the same bounds as a numeric factor. */
int xtx_core_safe_scale(const double *v, xtx_len len)
{
    double mn, mx;
    return range_scan(v, len, &mn, &mx) && mn >= MAG_LO && mx <= MAG_HI;
}

static int foldable(xtx_operand x)
{
    return !x.v || xtx_core_safe_scale(x.v, x.n);
}

int xtx_core_can_fold(xtx_operand left, xtx_operand right, xtx_operand outer,
                      xtx_operand weights, xtx_operand operand)
{
    return foldable(left) && foldable(right) && foldable(outer) && foldable(weights)
        && (!operand.v || xtx_core_safe_product(operand.v, operand.n));
}

void xtx_core_scale_product(xtx_operand a, xtx_operand b, xtx_operand w, xtx_len n, double *out)
{
    /* Keep the multiplication order of the folded Gram. The common
       vector case reads the weights once and needs no squared temporary. */
    if (a.n == n && b.n == n && (!w.v || w.n == n)) {
        if (w.v)
            for (xtx_len i = 0; i < n; i++) out[i] = (a.v[i] * b.v[i]) * w.v[i];
        else
            for (xtx_len i = 0; i < n; i++) out[i] = a.v[i] * b.v[i];
        return;
    }
    for (xtx_len i = 0; i < n; i++) {
        double ab = a.v[a.n == 1 ? 0 : i] * b.v[b.n == 1 ? 0 : i];
        out[i] = w.v ? ab * w.v[w.n == 1 ? 0 : i] : ab;
    }
}

/* The scan of one variable (see xtx_scan), which depends on its values
   only.  Each term's check is a function of these and of the set-up, so a
   host can keep them (with the variables they were read from) and a design
   that shares some of its variables scans only the others. */
static void var_scan(const sterm *T, int c, int factor, xtx_len n, xtx_scan *r)
{
    if (factor) {
	const int *code = T->code[c];
	int mn = INT_MAX, mx = INT_MIN;
	for (xtx_len i = 0; i < n; i++) {
	    int v = code[i];
	    mn = v < mn ? v : mn;
	    mx = v > mx ? v : mx;
	}
	r->state = 1;
	r->imin = mn;
	r->imax = mx;
    } else {
	int finite = 1;
	r->lo = r->hi = 0.0;
	range_of(T->num[c], n * T->nnc[c], &r->lo, &r->hi, &finite);
	r->state = 2;
	r->finite = finite;
    }
}

int xtx_core_struct_ok(const sctx *S, double cap, xtx_scan *scans)
{
    double total = 0.0;
    int ok = 1;
    for (int t = 0; t < S->nt; t++)
	if (S->t[t].L < 0) ok = 0;
    for (int t = 0; t < S->nt && ok; t++) {
	const sterm *T = &S->t[t];
	for (int s = 0; s <= t; s++) {
	    const sterm *U = &S->t[s];
	    total += (s == t) ? (double) T->L * T->ns * T->ns
		: (double) T->L * U->L * T->ns * U->ns;
	}
	total += (double) T->L * T->kc;
    }
    if (total > cap) ok = 0;
    /* the contrasts' ranges, once per matrix */
    int ncm = 0, cap_cm = SMAXC * (S->nt > 0 ? S->nt : 1);
    const double **cmp = (const double **) xtx_alloc(cap_cm, sizeof(double *));
    double *cma = (double *) xtx_alloc(cap_cm, sizeof(double)),
	*cmb = (double *) xtx_alloc(cap_cm, sizeof(double));
    for (int t = 0; t < S->nt && ok; t++) {
	const sterm *T = &S->t[t];
	double clo = 1.0, chi = 1.0, nlo = 1.0, nhi = 1.0;
	for (int c = 0; c < T->nf && ok; c++) {
	    xtx_scan *r = &scans[T->fvar[c]];
	    if (r->state != 1) var_scan(T, c, 1, S->n, r);
	    int lo = 1 - T->adj[c], hi = T->nrc[c] - T->adj[c];
	    if (r->imin < lo || r->imax > hi) { ok = 0; break; }
	    /* (an index map's entries are ones: the range of a 0/1 matrix) */
	    if (!T->cm[c]) continue;
	    int k = 0;
	    while (k < ncm && cmp[k] != T->cm[c]) k++;
	    if (k == ncm) {
		range_of(T->cm[c], (xtx_len) T->nrc[c] * T->fnc[c], &cma[k], &cmb[k], &ok);
		if (!ok) break;
		cmp[ncm++] = T->cm[c];
	    }
	    clo *= cma[k]; chi *= cmb[k];
	}
	for (int c = 0; c < T->nn && ok; c++) {
	    xtx_scan *r = &scans[T->nvar[c]];
	    if (r->state != 2) var_scan(T, c, 0, S->n, r);
	    if (!r->finite) { ok = 0; break; }
	    nlo *= r->lo; nhi *= r->hi;
	}
	if (!ok) break;
	if (!(clo >= MAG_LO && chi <= MAG_HI && nlo >= MAG_LO && nhi <= MAG_HI)) ok = 0;
    }
    return ok;
}

/* Term descriptions: colmap is the ns x kc matrix of 0-based column
   indices within the term. */
void xtx_core_colmap(const sterm *T, int *m)
{
    for (int k = 0; k < T->kc; k++) {
	/* factor columns of combined column k (first factor fastest) */
	int rem = k, fpart = 0;
	for (int f = 0; f < T->nf; f++) {
	    fpart += (rem % T->fnc[f]) * T->fstride[f];
	    rem /= T->fnc[f];
	}
	for (int u = 0; u < T->ns; u++)
	    m[u + k * T->ns] = num_offset(T, u) + fpart;
    }
}

/* The factors of term B that term A does not have: their number, their
   positions in B and the strides of their combined level (first fastest);
   returns the number of combined levels (Lx). */
static int extra_factors(const sterm *A, const sterm *B, int *nx, int *pos, int *stride)
{
    int L = 1;
    *nx = 0;
    for (int g = 0; g < B->nf; g++) {
	int shared = 0;
	for (int f = 0; f < A->nf; f++)
	    if (A->fvar[f] == B->fvar[g]) { shared = 1; break; }
	if (shared) continue;
	pos[*nx] = g;
	stride[*nx] = L;
	(*nx)++;
	L *= B->nrc[g];
    }
    return L;
}

/* One mode of a product with a Kronecker product of contrast matrices.
   X holds an l x R matrix (the first mode first); A is l x ka and B, if
   not NULL, l x kb (B NULL: kb = 1, B = 1).  Writes to o the R x (ka kb)
   matrix with entries sum_a X[a, r] A[a, i] B[a, j] (column i + ka j), so
   that the next mode comes first.  Only the non-zero entries of A and B
   are visited: a treatment contrast costs R per level, not R per entry.
   x (R), ia (ka) and ib (kb) are work space. */
static void kron_mode(const double *X, xtx_len R, int l, const double *A, int ka,
		      const double *B, int kb, double *o, double *x, int *ia, int *ib, double *work)
{
    if (!B) kb = 1;
    memset(o, 0, sizeof(double) * (size_t) R * ka * kb);
    for (int a = 0; a < l; a++) {
	int na = 0, nb = 0, any = 0;
	xtx_contraction_work(work, (double) ka + kb + R);
	for (int i = 0; i < ka; i++) if (A[a + (xtx_len) l * i] != 0.0) ia[na++] = i;
	if (B) { for (int j = 0; j < kb; j++) if (B[a + (xtx_len) l * j] != 0.0) ib[nb++] = j; }
	else { ib[0] = 0; nb = 1; }
	if (na == 0 || nb == 0) continue;
	for (xtx_len r = 0; r < R; r++) {
	    x[r] = X[a + (xtx_len) l * r];
	    if (x[r] != 0.0) any = 1;
	}
	if (!any) continue;
	double column_work = (double) na * R;
	for (int jj = 0; jj < nb; jj++) {
	    if (column_work <= MOMENT_BUDGET / 2) xtx_contraction_work(work, column_work);
	    int j = ib[jj];
	    double bj = B ? B[a + (xtx_len) l * j] : 1.0;
	    for (int ii = 0; ii < na; ii++) {
		if (column_work > MOMENT_BUDGET / 2) xtx_contraction_work(work, (double) R);
		int i = ia[ii];
		double c = A[a + (xtx_len) l * i] * bj;
		double *oc = o + R * (i + (xtx_len) ka * j);
		for (xtx_len r = 0; r < R; r++) oc[r] += x[r] * c;
	    }
	}
    }
}

/* Does every row of an l x k contrast matrix have at most one non-zero
   entry (treatment, SAS or indicator contrasts)?  Then its column for
   each level and that entry. */
static int selection(const double *A, int l, int k, int *col, double *val);

/* selection() of a dense matrix A, or of an index map (A NULL): always one. */
static int selection_of(const double *A, const int *map, int l, int k, int *col, double *val)
{
    if (A) return selection(A, l, k, col, val);
    for (int a = 0; a < l; a++) {
	col[a] = map[a] >= 0 ? map[a] : -1;
	val[a] = map[a] >= 0 ? 1.0 : 0.0;
    }
    return 1;
}

static int selection(const double *A, int l, int k, int *col, double *val)
{
    for (int a = 0; a < l; a++) { col[a] = -1; val[a] = 0.0; }
    for (int i = 0; i < k; i++) {
        const double *column = A + (xtx_len) l * i;
        for (int a = 0; a < l; a++) {
            double v = column[a];
            if (v == 0.0) continue;
            if (col[a] >= 0) return 0;
            col[a] = i; val[a] = v;
        }
    }
    return 1;
}

/* The block of X'WX for terms s <= t from their moments M (layout of
   xtx_struct_gram()), added to G (p x p, zero on entry).  The factors of
   the union of the two terms are taken in turn (the moments' dims: first
   those of s, then those of t that s lacks), each with the contrast of
   s, of t, or both for a shared factor.  A factor whose contrasts are
   selections (selection()) needs no product: its levels stay a dim of
   the moments, scaled by the selected entries, and map to columns when
   the block is written.  Otherwise kron_mode() contracts it, visiting only
   non-zero entries; the last such contraction adds straight into G.  For
   s < t the block is added both above and below the diagonal, by the
   same operations in the same order (so G is exactly symmetric). */
static void gram_block(const sterm *A, const sterm *B, int same, const double *M,
		       int nx, const int *xpos, double *G, int p, double *work)
{
    void *vmax = xtx_mark();
    int ns = A->ns, nt = B->ns;
    xtx_contraction_work(work, 64.0 + (double) ns * nt);
    /* modes: their contrasts, and where their columns go: the first
       contrast's to side ma (0: the rows of the block, s; 1: its columns,
       t) with stride sa, the second's (shared factors) to t with stride
       sb */
    int nm = 0;
    const double *mA[2 * SMAXC], *mB[2 * SMAXC];
    const int *pA[2 * SMAXC], *pB[2 * SMAXC]; /* index maps (mA, mB NULL) */
    int hB[2 * SMAXC]; /* has a second contrast */
    int ml[2 * SMAXC], mka[2 * SMAXC], mkb[2 * SMAXC], ma[2 * SMAXC], sa[2 * SMAXC], sb[2 * SMAXC];
    for (int f = 0; f < A->nf; f++) {
	int g = -1;
	if (same) g = f;
	else for (int h = 0; h < B->nf; h++) if (B->fvar[h] == A->fvar[f]) { g = h; break; }
	mA[nm] = A->cm[f]; pA[nm] = A->cmap[f]; ml[nm] = A->nrc[f]; mka[nm] = A->fnc[f];
	ma[nm] = 0; sa[nm] = A->fstride[f];
	hB[nm] = g >= 0;
	mB[nm] = g >= 0 ? B->cm[g] : NULL; pB[nm] = g >= 0 ? B->cmap[g] : NULL;
	mkb[nm] = g >= 0 ? B->fnc[g] : 1;
	sb[nm] = g >= 0 ? B->fstride[g] : 0;
	nm++;
    }
    for (int c = 0; c < nx; c++) {
	int g = xpos[c];
	mA[nm] = B->cm[g]; pA[nm] = B->cmap[g]; ml[nm] = B->nrc[g]; mka[nm] = B->fnc[g];
	ma[nm] = 1; sa[nm] = B->fstride[g];
	hB[nm] = 0; mB[nm] = NULL; pB[nm] = NULL; mkb[nm] = 1; sb[nm] = 0;
	nm++;
    }
    /* selections: per level, the scale and the row and column offsets */
    int sel[2 * SMAXC];
    double *scl[2 * SMAXC];
    xtx_len *srow[2 * SMAXC], *scol[2 * SMAXC];
    int last = -1; /* the last contracted mode */
    int lmax = 1, lsum = 0;
    for (int m = 0; m < nm; m++) { lsum += ml[m]; if (ml[m] > lmax) lmax = ml[m]; }
    int *ca = (int *) xtx_alloc(2 * (size_t) lmax, sizeof(int)), *cb = ca + lmax;
    double *va = (double *) xtx_alloc(2 * (size_t) lmax + lsum, sizeof(double)), *vb = va + lmax,
	*sclw = vb + lmax;
    xtx_len *sw = (xtx_len *) xtx_alloc(2 * (size_t) (lsum > 0 ? lsum : 1), sizeof(xtx_len));
    for (int m = 0, used = 0; m < nm; m++) {
	int l = ml[m];
	sel[m] = selection_of(mA[m], pA[m], l, mka[m], ca, va) &&
	    (!hB[m] || selection_of(mB[m], pB[m], l, mkb[m], cb, vb));
	if (!sel[m]) {
	    /* contracted: an index map as its matrix */
	    if (!mA[m]) mA[m] = dense_of_map(pA[m], l, mka[m]);
	    if (hB[m] && !mB[m]) mB[m] = dense_of_map(pB[m], l, mkb[m]);
	    last = m;
	    continue;
	}
	scl[m] = sclw + used;
	srow[m] = sw + 2 * used;
	scol[m] = sw + 2 * used + l;
	used += l;
	for (int a = 0; a < l; a++) {
	    int ok = ca[a] >= 0 && (!hB[m] || cb[a] >= 0);
	    scl[m][a] = ok ? va[a] * (hB[m] ? vb[a] : 1.0) : 0.0;
	    xtx_len oa = ok ? (xtx_len) sa[m] * ca[a] : 0;
	    srow[m][a] = ma[m] ? 0 : oa;
	    scol[m][a] = (ma[m] ? oa : 0) + (ok && hB[m] ? (xtx_len) sb[m] * cb[a] : 0);
	}
    }
    /* only selections: no product, each moment goes to G in place */
    if (last < 0 && nm > 0) {
	int idx[2 * SMAXC + 2], dsz[2 * SMAXC + 2], nd = 0;
	for (int m = 1; m < nm; m++) dsz[nd++] = ml[m];
	dsz[nd++] = ns;
	dsz[nd++] = nt;
	for (int d = 0; d < nd; d++) idx[d] = 0;
	int *nps = (int *) xtx_alloc(ns + nt, sizeof(int)), *npt = nps + ns;
	for (int side = 0; side < 2; side++) {
	    const sterm *T = side ? B : A;
	    int *np = side ? npt : nps;
	    for (int u = 0; u < T->ns; u++) np[u] = num_offset(T, u);
	}
	int l0 = ml[0];
	const double *sc0 = scl[0];
	const xtx_len *sr0 = srow[0], *sc0c = scol[0];
	for (const double *Me = M; ; Me += l0) {
	    xtx_contraction_work(work, (double) l0 + nm);
	    double so = 1.0;
	    xtx_len rb = A->off + nps[idx[nd - 2]], cbs = B->off + npt[idx[nd - 1]];
	    for (int m = 1; m < nm; m++) {
		int a = idx[m - 1];
		so *= scl[m][a];
		rb += srow[m][a];
		cbs += scol[m][a];
	    }
	    if (so != 0.0) {
		for (int a = 0; a < l0; a++) {
		    double c = sc0[a] * so, v = Me[a];
		    if (c == 0.0 || v == 0.0) continue;
		    v *= c;
		    xtx_len row = rb + sr0[a], col = cbs + sc0c[a];
		    G[row + p * col] += v;
		    if (!same) G[col + p * row] += v;
		}
	    }
	    int d = 0;
	    for (; d < nd; d++) {
		if (++idx[d] < dsz[d]) break;
		idx[d] = 0;
	    }
	    if (d == nd) break;
	}
	xtx_release(vmax);
	return;
    }
    /* take the modes in turn; the last contracted one is left for G */
    xtx_len len = (xtx_len) ns * nt;
    for (int m = 0; m < nm; m++) len *= ml[m];
    xtx_len maxlen = len;
    {
	xtx_len cur = len;
	for (int m = 0; m < nm; m++) {
	    if (!sel[m]) cur = cur / ml[m] * mka[m] * mkb[m];
	    if (cur > maxlen) maxlen = cur;
	}
    }
    int kmax = 1;
    for (int m = 0; m < nm; m++) { if (mka[m] > kmax) kmax = mka[m]; if (mkb[m] > kmax) kmax = mkb[m]; }
    int *ia = (int *) xtx_alloc(kmax, sizeof(int)), *ib = (int *) xtx_alloc(kmax, sizeof(int));
    double *x = (double *) xtx_alloc((size_t) maxlen, sizeof(double));
    double *buf[2];
    buf[0] = (double *) xtx_alloc((size_t) maxlen, sizeof(double));
    buf[1] = (double *) xtx_alloc((size_t) maxlen, sizeof(double));
    const double *X = M;
    int nb = 0;
    int nproc = last >= 0 ? last : nm; /* modes before the fused one */
    for (int m = 0; m < nm; m++) {
	if (m == last) break; /* written to G below */
	int l = ml[m];
	xtx_len R = len / l;
	double *o = buf[nb++ % 2];
	if (sel[m]) {
	    /* move the dim to the end, scaled */
	    const double *sc = scl[m];
	    for (int a = 0; a < l; a++) {
		double c = sc[a];
		double *oa = o + R * a;
		if (c == 0.0) { memset(oa, 0, sizeof(double) * (size_t) R); continue; }
		for (xtx_len r = 0; r < R; r++) oa[r] = X[a + (xtx_len) l * r] * c;
	    }
	} else {
	    kron_mode(X, R, l, mA[m], mka[m], mB[m], mkb[m], o, x, ia, ib, work);
	    len = R * mka[m] * mkb[m];
	}
	X = o;
    }
    /* the modes after the fused one are all selections: move each to the
       end too, so that the fused mode comes first */
    for (int m = last + 1; last >= 0 && m < nm; m++) {
	/* X is [l_last, l_{last+1}, ..., rest]: swap the second dim to the
	   end */
	int l0 = ml[last], l = ml[m];
	xtx_len R = len / ((xtx_len) l0 * l);
	double *o = buf[nb++ % 2];
	const double *sc = scl[m];
	for (int a = 0; a < l; a++) {
	    double c = sc[a];
	    double *oa = o + (xtx_len) l0 * R * a;
	    if (c == 0.0) { memset(oa, 0, sizeof(double) * (size_t) l0 * R); continue; }
	    for (xtx_len r = 0; r < R; r++) {
		const double *xr = X + (xtx_len) l0 * (a + (xtx_len) l * r);
		double *orr = oa + (xtx_len) l0 * r;
		for (int b = 0; b < l0; b++) orr[b] = xr[b] * c;
	    }
	}
	X = o;
    }
    /* the order of the dims after the first (l, 1 without a fused mode):
       u, v, then the modes before the fused one, then those after it */
    int order[2 * SMAXC], no = 0;
    for (int m = 0; m < nproc; m++) order[no++] = m;
    if (last >= 0) for (int m = last + 1; m < nm; m++) order[no++] = m;
    int l = last >= 0 ? ml[last] : 1;
    xtx_len R = len / l;
    /* row and column offsets of each element of the rest */
    int *nps = (int *) xtx_alloc(ns, sizeof(int)), *npt = (int *) xtx_alloc(nt, sizeof(int));
    for (int side = 0; side < 2; side++) {
	const sterm *T = side ? B : A;
	int *np = side ? npt : nps;
	for (int u = 0; u < T->ns; u++) np[u] = num_offset(T, u);
    }
    xtx_len *ro = (xtx_len *) xtx_alloc((size_t) R, sizeof(xtx_len)),
	*co = (xtx_len *) xtx_alloc((size_t) R, sizeof(xtx_len));
    {
	/* dims: per mode, a selection's levels or a contraction's first
	   and (shared) second column; offsets as tables */
	int dsize[4 * SMAXC + 2], nd = 0;
	const xtx_len *drow[4 * SMAXC + 2], *dcol[4 * SMAXC + 2];
	for (int q = 0; q < no; q++) {
	    int m = order[q];
	    if (sel[m]) {
		dsize[nd] = ml[m]; drow[nd] = srow[m]; dcol[nd] = scol[m]; nd++;
		continue;
	    }
	    for (int h = 0; h < (mB[m] ? 2 : 1); h++) {
		int k = h ? mkb[m] : mka[m], side = h ? 1 : ma[m];
		xtx_len st = h ? sb[m] : sa[m];
		xtx_len *zr = (xtx_len *) xtx_alloc(k, sizeof(xtx_len)),
		    *zc = (xtx_len *) xtx_alloc(k, sizeof(xtx_len));
		for (int i = 0; i < k; i++) {
		    zr[i] = side ? 0 : st * i;
		    zc[i] = side ? st * i : 0;
		}
		dsize[nd] = k; drow[nd] = zr; dcol[nd] = zc; nd++;
	    }
	}
	int idx[4 * SMAXC + 2];
	for (int d = 0; d < nd; d++) idx[d] = 0;
	xtx_len fr = 0, fc = 0, r = 0;
	for (int d = 0; d < nd; d++) { fr += drow[d][0]; fc += dcol[d][0]; }
	for (;;) {
	    for (int v = 0; v < nt; v++)
		for (int u = 0; u < ns; u++, r++) {
		    ro[r] = A->off + nps[u] + fr;
		    co[r] = B->off + npt[v] + fc;
		}
	    int d = 0;
	    for (; d < nd; d++) {
		int old = idx[d], nw = old + 1 < dsize[d] ? old + 1 : 0;
		idx[d] = nw;
		fr += drow[d][nw] - drow[d][old];
		fc += dcol[d][nw] - dcol[d][old];
		if (nw) break;
	    }
	    if (d == nd) break;
	}
    }
    if (last < 0) {
	for (xtx_len r = 0; r < R; r++) {
	    if (X[r] == 0.0) continue;
	    G[ro[r] + p * co[r]] += X[r];
	    if (!same) G[co[r] + p * ro[r]] += X[r];
	}
	xtx_release(vmax);
	return;
    }
    /* the fused mode, into G */
    int m = last, ka = mka[m], kb = mB[m] ? mkb[m] : 1;
    const double *Am = mA[m], *Bm = mB[m];
    for (int a = 0; a < l; a++) {
	int na = 0, nbb = 0, any = 0;
	xtx_contraction_work(work, (double) ka + kb + R);
	for (int i = 0; i < ka; i++) if (Am[a + (xtx_len) l * i] != 0.0) ia[na++] = i;
	if (Bm) { for (int j = 0; j < kb; j++) if (Bm[a + (xtx_len) l * j] != 0.0) ib[nbb++] = j; }
	else { ib[0] = 0; nbb = 1; }
	if (na == 0 || nbb == 0) continue;
	for (xtx_len r = 0; r < R; r++) {
	    x[r] = X[a + (xtx_len) l * r];
	    if (x[r] != 0.0) any = 1;
	}
	if (!any) continue;
	double column_work = (double) na * R;
	for (int jj = 0; jj < nbb; jj++) {
	    if (column_work <= MOMENT_BUDGET / 2) xtx_contraction_work(work, column_work);
	    int j = ib[jj];
	    double bj = Bm ? Bm[a + (xtx_len) l * j] : 1.0;
	    xtx_len cj = Bm ? (xtx_len) sb[m] * j : 0;
	    for (int ii = 0; ii < na; ii++) {
		if (column_work > MOMENT_BUDGET / 2) xtx_contraction_work(work, (double) R);
		int i = ia[ii];
		double c = Am[a + (xtx_len) l * i] * bj;
		xtx_len ri = ma[m] ? 0 : (xtx_len) sa[m] * i,
		    ci = cj + (ma[m] ? (xtx_len) sa[m] * i : 0);
		double *g = G + ri + p * ci, *gt = G + ci + p * ri;
		if (same) {
		    for (xtx_len r = 0; r < R; r++) g[ro[r] + p * co[r]] += x[r] * c;
		} else {
		    for (xtx_len r = 0; r < R; r++) {
			double e = x[r] * c;
			g[ro[r] + p * co[r]] += e;
			gt[co[r] + p * ro[r]] += e;
		    }
		}
	    }
	}
    }
    xtx_release(vmax);
}

/* Per-thread work space of the moment kernels: the blocks of each term
   (with the dense part), the accumulators (moments by pair of terms or by
   term, and the dense part's BLAS product) and scratch. */
typedef struct {
    dpart P;
    tblock *Bk;
    double **acc;
    double *Gd, *WB, *wN;
    int *Fx;
} mws;

static void alloc_mws(mws *ws, const sctx *S, int nacc, const int *skip)
{
    ws->P = dense_part(S, skip);
    ws->Bk = alloc_blocks(S, &ws->P);
    ws->acc = (double **) xtx_alloc(nacc > 0 ? nacc : 1, sizeof(double *));
    ws->Gd = ws->WB = ws->wN = NULL;
    ws->Fx = NULL;
}

/* The pairs of terms of X'WX (s <= t, in order t = 0.., s = 0..t). */
typedef struct {
    int np;
    double scalar;
    int *nx, *Lx, **xpos, **xstr;
    int *source;  /* pair supplying each moment, usually the pair itself */
    xtx_len *len;
} gpairs;

/* Find an earlier term with the same numeric product and no factor.
   Match the columns in multiplication order, including matrix widths.
   A factor alone can use the intercept as its numeric part. */
static int numeric_base(const sctx *S, int s)
{
    const sterm *A = &S->t[s];
    if (A->nf != 1 || A->L == 1) return -1;
    for (int u = 0; u < s; u++) {
        const sterm *D = &S->t[u];
        if (D->nf || D->nn != A->nn) continue;
        int j = 0;
        while (j < A->nn && D->num[j] == A->num[j] && D->nnc[j] == A->nnc[j]) j++;
        if (j == A->nn) return u;
    }
    return -1;
}

/* Reuse the unweighted term or the weighted panel already packed for
   BLAS. Only non-dense weighted terms need a scratch column. */
static inline const double *gram_column(const mws *ws, int t, int u,
                                        const double *w, xtx_len i, int lo, int hi)
{
    const double *x = ws->Bk[t].N + (size_t) u * BLOCK;
    if (!w) return x;
    int off = ws->P.off[t];
    if (off >= 0) return ws->WB + (size_t) (off + u) * BLOCK;
    for (int r = lo; r < hi; r++) ws->wN[r] = w[i + r] * x[r];
    return ws->wN;
}

/* Rows i0 .. i1 - 1 (i0 a multiple of BLOCK) of the moments of X'WX, added
   to ws->acc and ws->Gd. */
/* GCC 15 inlines this loop into moment_batch at -O2, slowing the
   cross-product of 24 factors by about 50% on x86-64. */
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline))
#endif
static void sgram_rows(const sctx *S, const gpairs *G, const double *w,
		       xtx_len i0s, xtx_len i1, mws *ws, packed_product *packed)
{
    const dpart *P = &ws->P;
    tblock *Bk = ws->Bk;
    double **acc = ws->acc, *Gd = ws->Gd, *WB = ws->WB;
    int *Fx = ws->Fx;
    const int *nx = G->nx, *Lx = G->Lx;
    int *const *xpos = G->xpos, *const *xstr = G->xstr;
    int qd = P->q;
    for (xtx_len i0 = i0s; i0 < i1; i0 += BLOCK) {
	int nb = (int) (i1 - i0 < BLOCK ? i1 - i0 : BLOCK);
	int lo = packed ? packed->from : 0;
        int hi = packed && packed->to < nb ? packed->to : nb;
        if (!lo) for (int t = 0; t < S->nt; t++) {
	    /* Dense pairs use BLAS. Mixed pairs only index the factor side. */
	    if (P->off[t] >= 0) numeric_products(&S->t[t], S->n, i0, nb, BLOCK, Bk[t].N);
	    else term_block(&S->t[t], S->n, i0, nb, Bk[t].F, Bk[t].N);
	}
	if (!lo && qd > 0) {
	    double one = 1.0;
	    int ld = BLOCK;
	    if (w) {
		for (int c = 0; c < qd; c++)
		    for (int r = 0; r < nb; r++)
			WB[r + (size_t) BLOCK * c] = w[i0 + r] * P->buf[r + (size_t) BLOCK * c];
	    }
	    if (packed) {
		packed_product p = { P->buf, w ? WB : NULL, Gd, ld, ld, nb, lo, hi };
		*packed = p;
	    } else if (w) {
		xtx_dgemm("T", "N", qd, qd, nb, one, P->buf, ld, WB, ld, one, Gd, qd);
	    } else {
		xtx_dsyrk("U", "T", qd, nb, one, P->buf, ld, one, Gd, qd);
	    }
	}
	int q = 0;
	for (int t = 0; t < S->nt; t++) {
	    const sterm *B = &S->t[t];
	    const int *Ft = Bk[t].F;
	    const double *Nt = Bk[t].N;
	    int nt = B->ns;
	    for (int s = 0; s <= t; s++, q++) {
		if (P->off[s] >= 0 && P->off[t] >= 0) continue; /* dense part: BLAS */
		if (G->source[q] != q) continue;
		const sterm *A = &S->t[s];
		const int *Fs = Bk[s].F;
		const double *Ns = Bk[s].N;
		int ns = A->ns, Ls = A->L;
		double *M = acc[q];
		if (s == t) {
		    for (int u = 0; u < ns; u++) {
			const double *wN = gram_column(ws, s, u, w, i0, lo, hi);
			for (int v = 0; v < ns; v++) {
			    double *Muv = M + (xtx_len) Ls * (u + ns * v);
			    if (Ls == 1) {
				double sum = 0.0;
				for (int r = lo; r < hi; r++) sum += wN[r] * Ns[(size_t) v * BLOCK + r];
				Muv[0] += sum;
			    } else {
				for (int r = lo; r < hi; r++) Muv[Fs[r]] += wN[r] * Ns[(size_t) v * BLOCK + r];
			    }
			}
		    }
		} else {
		    /* the cell of the second term: the combined level of
		       its factors that the first term does not have */
		    int Lt = Lx[q];
		    const int *Fc = Ft;
		    if (nx[q] < B->nf) {
			Fc = Fx;
			for (int r = lo; r < hi; r++) Fx[r] = 0;
			for (int c = 0; c < nx[q]; c++) {
			    int g = xpos[q][c], a = B->adj[g] - 1, ls = xstr[q][c];
			    const int *code = B->code[g] + i0;
			    for (int r = lo; r < hi; r++) Fx[r] += (code[r] + a) * ls;
			}
		    }
		    xtx_len LL = (xtx_len) Ls * Lt;
		    for (int u = 0; u < ns; u++) {
			const double *wN = gram_column(ws, s, u, w, i0, lo, hi);
			for (int v = 0; v < nt; v++) {
			    double *Muv = M + LL * (u + ns * v);
			    if (LL == 1) {
				double sum = 0.0;
				for (int r = lo; r < hi; r++) sum += wN[r] * Nt[(size_t) v * BLOCK + r];
				Muv[0] += sum;
			    } else if (Lt == 1) {
				for (int r = lo; r < hi; r++) Muv[Fs[r]] += wN[r] * Nt[(size_t) v * BLOCK + r];
			    } else if (Ls == 1) {
				for (int r = lo; r < hi; r++) Muv[Fc[r]] += wN[r] * Nt[(size_t) v * BLOCK + r];
			    } else {
				for (int r = lo; r < hi; r++)
				    Muv[Fs[r] + (xtx_len) Ls * Fc[r]] += wN[r] * Nt[(size_t) v * BLOCK + r];
			    }
			}
		    }
		}
	    }
	}
    }
}

/* Chunk accumulators: ws[t].acc[a] (a < nacc, `len[a]` doubles) and ws[t].Gd
   (lg doubles) for t >= 1, carved out of one buffer per thread, which the
   chunk zeroes on its thread. */
static double **moment_buffers(mws *ws, int T, int nacc, const xtx_len *len, xtx_len lg)
{
    xtx_len tot = lg;
    for (int a = 0; a < nacc; a++) tot += len[a];
    double **buf = (double **) xtx_alloc(T, sizeof(double *));
    buf[0] = NULL;
    for (int t = 1; t < T; t++) {
	double *b = (double *) xtx_alloc(tot > 0 ? tot : 1, sizeof(double));
	buf[t] = b;
	for (int a = 0; a < nacc; a++) { ws[t].acc[a] = b; b += len[a]; }
	ws[t].Gd = lg > 0 ? b : NULL;
    }
    return buf;
}

static xtx_len moment_total(int nacc, const xtx_len *len, xtx_len lg)
{
    xtx_len tot = lg;
    for (int a = 0; a < nacc; a++) tot += len[a];
    return tot;
}

/* ws[0].acc[a] += ws[t].acc[a], t = 1 .. T - 1 in order; the same for Gd. */
static void moment_combine(mws *ws, int T, int nacc, const xtx_len *len, xtx_len lg)
{
    double **p = (double **) xtx_alloc(T, sizeof(double *));
    for (int a = 0; a < nacc; a++) {
	for (int t = 0; t < T; t++) p[t] = ws[t].acc[a];
	xtx_combine(p, T, len[a]);
    }
    if (lg > 0) {
	for (int t = 0; t < T; t++) p[t] = ws[t].Gd;
	xtx_combine(p, T, lg);
    }
}

static void sxty_rows(const sctx *S, const double *Y, int K, xtx_len i0s,
                      xtx_len i1, mws *ws, packed_product *packed);

typedef struct {
    const sctx *S;
    const gpairs *pairs;  /* NULL for X'Y */
    const double *values; /* weights for X'WX, Y for X'Y */
    int K;
    mws *ws;
    double **buf;
    xtx_len total;
    packed_product *packed;
} moment_job;

static void moment_batch(void *ctx, int t, xtx_len start, xtx_len end, int first, int last)
{
    const moment_job *job = ctx;
    (void) last;
    if (first && t > 0) xtx_zero(job->buf[t], job->total);
    packed_product *packed = job->packed ? &job->packed[t] : NULL;
    if (start == end) return;
    if (job->pairs)
        sgram_rows(job->S, job->pairs, job->values, start, end, &job->ws[t], packed);
    else
        sxty_rows(job->S, job->values, job->K, start, end, &job->ws[t], packed);
}

static void moment_reduce(const sctx *S, const gpairs *pairs, const double *values, int K,
                          mws *ws, int T, double work, int nacc, const xtx_len *len, xtx_len lg)
{
    moment_job job = { S, pairs, values, K, ws, NULL, 0, NULL };
    if (T > 1) {
        job.buf = moment_buffers(ws, T, nacc, len, lg);
        job.total = moment_total(nacc, len, lg);
    }
    int q = ws[0].P.q;
    double scalar = pairs ? pairs->scalar : 0.0;
    if (!pairs)
        for (int t = 0; t < S->nt; t++)
            if (ws[0].P.off[t] < 0) scalar += (double) S->t[t].ns * K;
    reduce_products(S->n, T, work, q, pairs ? q : K, pairs && !values, scalar,
                    moment_batch, &job, &job.packed);
    if (T > 1) moment_combine(ws, T, nacc, len, lg);
}

/* The columns of Y (n x K, finite) appended to the design as K more
   terms, each one numeric variable: X'WX of the design then gives, in its
   last K rows and columns, X'WY and Y'WY, from the same pass over the
   rows.  Every other term, and every pair of them, is computed as without
   Y (the same moments in the same order); with an intercept or numeric
   terms the columns of Y join the dense part, whose BLAS product then has
   K more columns. */
static void add_columns(sctx *S, const double *y, int K)
{
    sterm *t = (sterm *) xtx_alloc(S->nt + K > 0 ? S->nt + K : 1, sizeof(sterm));
    if (S->nt > 0) memcpy(t, S->t, sizeof(sterm) * (size_t) S->nt);
    size_t sz = xtx_core_term_store(1);
    char *store = (char *) xtx_alloc(K > 0 ? (size_t) K : 1, sz);
    for (int k = 0; k < K; k++) {
	sterm *T = &t[S->nt + k];
	xtx_core_term_begin(T, S->p + k, 1, 1, store + (size_t) k * sz);
	xtx_core_term_numeric(T, 0, y + (xtx_len) k * S->n, 1);
	xtx_core_term_end(T);
    }
    S->t = t;
    S->nt += K;
    S->p += K;
}

/* X'WX (p x p), from moments by pair of terms (s <= t, in order t = 0..,
   s = 0..t), assembled by gram_block(); the moments are arrays: s < t:
   [Ls, Lx, ns, nt] sums of w N_s[u] N_t[v] by cell of the union of the two
   terms' factors, with Lx the combined levels of the factors of t that s
   does not have (extra_factors(); the levels of the factors they share
   agree within a row, so only these cells can be non-zero); s == t:
   [Ls, ns, ns].  On several threads, fixed chunks of rows (whole blocks)
   with their own moments, added in order (see xtx_reduce_threads()).  With
   Y (or NULL), that of [X Y] (add_columns()). */
void xtx_core_struct_gram(const sctx *S0, const double *w, const double *Y, int K,
			  int nthreads, double *Gout)
{
    sctx Sc = *S0, *S = &Sc;
    if (Y && K > 0) add_columns(S, Y, K);
    gpairs GP;
    int np = S->nt * (S->nt + 1) / 2;
    GP.np = np;
    GP.scalar = 0;
    int npa = np > 0 ? np : 1;
    int *base = (int *) xtx_alloc(S->nt > 0 ? S->nt : 1, sizeof(int));
    for (int s = 0; s < S->nt; s++) base[s] = numeric_base(S, s);
    GP.source = (int *) xtx_alloc(npa, sizeof(int));
    GP.nx = (int *) xtx_alloc(npa, sizeof(int));
    GP.Lx = (int *) xtx_alloc(npa, sizeof(int));
    GP.xpos = (int **) xtx_alloc(npa, sizeof(int *));
    GP.xstr = (int **) xtx_alloc(npa, sizeof(int *));
    GP.len = (xtx_len *) xtx_alloc(npa, sizeof(xtx_len));
    double **acc0 = (double **) xtx_alloc(npa, sizeof(double *));
    double work = 0.0;  /* multiply-adds per row */
    int q = 0;
    for (int t = 0; t < S->nt; t++)
	for (int s = 0; s <= t; s++, q++) {
	    const sterm *A = &S->t[s], *B = &S->t[t];
	    /* (g:x, g:y) and (x, g:y) both accumulate (w*x)*y by g.
	       Only drop g on the left: swapping x and y can change rounding.
	       Contrasts are applied separately after reduction. */
	    GP.source[q] = q;
	    if (base[s] >= 0 && B->nf == 1 && A->L == B->L &&
		A->fvar[0] == B->fvar[0] && A->code[0] == B->code[0] &&
		A->adj[0] == B->adj[0])
		GP.source[q] = q - s + base[s];
	    if (s < t) {
		GP.xpos[q] = (int *) xtx_alloc(SMAXC, sizeof(int));
		GP.xstr[q] = (int *) xtx_alloc(SMAXC, sizeof(int));
		GP.Lx[q] = extra_factors(A, B, &GP.nx[q], GP.xpos[q], GP.xstr[q]);
	    } else {
		GP.nx[q] = 0; GP.Lx[q] = 1; GP.xpos[q] = NULL; GP.xstr[q] = NULL;
	    }
	    xtx_len len = (s == t) ? (xtx_len) A->L * A->ns * A->ns
		: (xtx_len) A->L * GP.Lx[q] * A->ns * B->ns;
	    GP.len[q] = len;
	    acc0[q] = (double *) xtx_alloc(len > 0 ? len : 1, sizeof(double));
	    memset(acc0[q], 0, sizeof(double) * (size_t) len);
	    double cost = (double) A->ns * B->ns + A->ns;
	    work += cost;
	    if (A->L > 1 || B->L > 1) GP.scalar += cost;
	}
    int qd = dense_count(S, NULL);
    xtx_len lg = (xtx_len) qd * qd;
    work += 4.0 * S->nt + 1.0;
    int T = 1, req = nthreads;
    if (req > 1)
	T = xtx_reduce_threads(req, S->n, (double) S->n * work,
			      (double) moment_total(np, GP.len, lg));
    mws *ws = (mws *) xtx_alloc(T, sizeof(mws));
    for (int t = 0; t < T; t++) {
	alloc_mws(&ws[t], S, np, NULL);
	if (w) ws[t].wN = (double *) xtx_alloc(BLOCK, sizeof(double));
	ws[t].Fx = (int *) xtx_alloc(BLOCK, sizeof(int));
	if (qd > 0 && w) ws[t].WB = (double *) xtx_alloc((size_t) BLOCK * qd, sizeof(double));
    }
    for (int a = 0; a < np; a++) ws[0].acc[a] = acc0[a];
    if (qd > 0) {
	ws[0].Gd = (double *) xtx_alloc((size_t) lg, sizeof(double));
	memset(ws[0].Gd, 0, sizeof(double) * (size_t) lg);
    }
    moment_reduce(S, &GP, w, 0, ws, T, work, np, GP.len, lg);
    double **acc = ws[0].acc, *Gd = ws[0].Gd;
    const dpart *P = &ws[0].P;
    /* moments of pairs of dense terms, from the BLAS accumulation (upper
       triangle without weights) */
    if (qd > 0) {
	q = 0;
	for (int t = 0; t < S->nt; t++)
	    for (int s = 0; s <= t; s++, q++) {
		if (P->off[s] < 0 || P->off[t] < 0) continue;
		int ns = S->t[s].ns, nt = S->t[t].ns;
		for (int u = 0; u < ns; u++)
		    for (int v = 0; v < nt; v++) {
			int i = P->off[s] + u, j = P->off[t] + v;
			double g = (w || i <= j) ? Gd[i + (size_t) qd * j] : Gd[j + (size_t) qd * i];
			acc[q][u + ns * v] = g;
		    }
	    }
    }
    /* Keep the original reduction sizes and chunk boundaries. Share
       read-only moments only after all workers have been combined. */
    for (int a = 0; a < np; a++) acc[a] = acc[GP.source[a]];
    xtx_core_gram_contract(S, (const double *const *) acc, Gout);
}

/* The contraction half of xtx_core_struct_gram(): G (p x p) from the
   moments acc[q] of the pairs of terms (s <= t, in order t = 0.., s =
   0..t) in the layout above.  The remote assembly (assemble.c) has the
   same moments from the sums of a scan. */
void xtx_core_gram_contract(const sctx *S, const double *const *acc, double *G)
{
    xtx_clear_output(G, (xtx_len) S->p * S->p);
    /* One budget across all term pairs and their contrast modes. */
    double work = 0;
    int q = 0;
    for (int t = 0; t < S->nt; t++)
	for (int s = 0; s <= t; s++, q++) {
	    int nx = 0, xpos[SMAXC], xstr[SMAXC];
	    if (s < t) extra_factors(&S->t[s], &S->t[t], &nx, xpos, xstr);
	    gram_block(&S->t[s], &S->t[t], s == t, acc[q], nx, xpos, G, S->p, &work);
	}
}

/* One block of the contraction, for the host assembling moments itself:
   gram_block() and extra_factors() (see there). */
void xtx_core_gram_block(const sterm *A, const sterm *B, int same, const double *M,
			 int nx, const int *xpos, double *G, int p)
{
    double work = 0;
    gram_block(A, B, same, M, nx, xpos, G, p, &work);
    if (xtx_check_interrupt) xtx_check_interrupt();
}

int xtx_core_extra_factors(const sterm *A, const sterm *B, int *nx, int *pos, int *stride)
{
    return extra_factors(A, B, nx, pos, stride);
}

/* Terms that X'Y reads in place: the intercept and a single numeric
   variable (one level, one column).  Their column of X is the variable
   itself (or ones), so packing it in the BLAS block costs a copy of every
   value and a second pass; summed in place it is one pass, as for a
   dense matrix.  (The structured check has made every value finite.) */
static int xty_inplace(const sterm *T)
{
    return T->L == 1 && T->nf == 0 && T->ns == 1 &&
	(T->nn == 0 || (T->nn == 1 && T->nnc[0] == 1));
}

/* sum of x[r] * y[r] (x NULL: of y[r]) over r < nb, in four chains (eight
   measured slower), in the same order on any number of threads (blocks
   are fixed) */
static double inplace_dot(const double *x, const double *y, int nb)
{
    double s[4] = {0, 0, 0, 0};
    int r = 0;
    if (x) {
	for (; r + 4 <= nb; r += 4)
	    for (int c = 0; c < 4; c++) s[c] += x[r + c] * y[r + c];
	for (; r < nb; r++) s[0] += x[r] * y[r];
    } else {
	for (; r + 4 <= nb; r += 4)
	    for (int c = 0; c < 4; c++) s[c] += y[r + c];
	for (; r < nb; r++) s[0] += y[r];
    }
    return (s[0] + s[1]) + (s[2] + s[3]);
}

/* BLOCK ones: Y of X'Y when it is NULL (column sums), read from L1 by the
   terms that are not summed in place. */
static double ones_block[BLOCK];

/* Rows i0 .. i1 - 1 (i0 a multiple of BLOCK) of the moments of X'Y, added
   to ws->acc and ws->Gd (the dense part, qd x K).  Y NULL: one column of
   ones (column sums), and the terms read in place are summed without
   reading Y, one stream instead of two (the same sums: x * 1 is x). */
static void sxty_rows(const sctx *S, const double *Y, int K, xtx_len i0s,
		      xtx_len i1, mws *ws, packed_product *packed)
{
    const dpart *P = &ws->P;
    tblock *Bk = ws->Bk;
    int qd = P->q;
    int lo = packed ? packed->from : 0;
    /* the terms read in place, one column at a time down the rows (which
       the hardware prefetches as one stream), with the sums of the same
       blocks, added in the same order, as the loop over blocks below */
    /* Divide the response columns among the ranges of this block.
       Keep each in-place dot product whole, including in a short block. */
    int k0 = 0, k1 = K;
    if (packed) {
        xtx_len nb = i1 - i0s;
        k0 = (int) (lo * (xtx_len) K / nb);
        if (packed->to < nb) k1 = (int) (packed->to * (xtx_len) K / nb);
    }
    for (int t = 0; t < S->nt && k0 < k1; t++) {
	if (P->off[t] != -2) continue;
	const sterm *T = &S->t[t];
	double *M = ws->acc[t];
	if (!Y) {
	    for (xtx_len i0 = i0s; i0 < i1; i0 += BLOCK) {
		int nb = (int) (i1 - i0 < BLOCK ? i1 - i0 : BLOCK);
		M[0] += T->nn ? inplace_dot(NULL, T->num[0] + i0, nb) : (double) nb;
	    }
	    continue;
	}
	for (int k = k0; k < k1; k++) {
	    const double *y = Y + (xtx_len) k * S->n;
	    for (xtx_len i0 = i0s; i0 < i1; i0 += BLOCK) {
		int nb = (int) (i1 - i0 < BLOCK ? i1 - i0 : BLOCK);
		M[k] += inplace_dot(T->nn ? T->num[0] + i0 : NULL, y + i0, nb);
	    }
	}
    }
    for (xtx_len i0 = i0s; i0 < i1; i0 += BLOCK) {
	int nb = (int) (i1 - i0 < BLOCK ? i1 - i0 : BLOCK);
	int hi = packed && packed->to < nb ? packed->to : nb;
        if (!lo) for (int t = 0; t < S->nt; t++)
	    if (P->off[t] != -2) term_block(&S->t[t], S->n, i0, nb, Bk[t].F, Bk[t].N);
	if (!lo && qd > 0) {
	    double one = 1.0;
	    int ldy = Y ? (int) S->n : BLOCK, ld = BLOCK;
	    const double *y = Y ? Y + i0 : ones_block;
	    if (packed) {
		packed_product p = { P->buf, y, ws->Gd, ld, ldy, nb, lo, hi };
		*packed = p;
	    } else {
		xtx_dgemm("T", "N", qd, K, nb, one, P->buf, ld, y, ldy, one, ws->Gd, qd);
	    }
	}
	for (int t = 0; t < S->nt; t++) {
	    if (P->off[t] != -1) continue; /* dense part: BLAS; in place: above */
	    const sterm *T = &S->t[t];
	    const int *F = Bk[t].F;
	    const double *N = Bk[t].N;
	    int ns = T->ns, L = T->L;
	    for (int k = 0; k < K; k++) {
		const double *y = Y ? Y + i0 + (xtx_len) k * S->n : ones_block;
		for (int u = 0; u < ns; u++) {
		    double *M = ws->acc[t] + (xtx_len) L * (u + (xtx_len) ns * k);
		    if (L == 1) {
			double sum = 0.0;
			for (int r = lo; r < hi; r++) sum += N[(size_t) u * BLOCK + r] * y[r];
			M[0] += sum;
		    } else {
			for (int r = lo; r < hi; r++) M[F[r]] += N[(size_t) u * BLOCK + r] * y[r];
		    }
		}
	    }
	}
    }
}

/* Moments for X'Y (Y n x K): per term, [L, ns, K] sums of N[u] Y[, k]
   by level; Y NULL: a column of ones (column sums).  On several threads,
   as xtx_core_struct_gram(). */
void xtx_core_struct_xty(const sctx *S, const double *Y, int K, int nthreads, double **acc0)
{
    if (!Y) {
	K = 1;
	if (ones_block[0] != 1.0) for (int r = 0; r < BLOCK; r++) ones_block[r] = 1.0;
    }
    int nta = S->nt > 0 ? S->nt : 1;
    xtx_len *len = (xtx_len *) xtx_alloc(nta, sizeof(xtx_len));
    double work = 0.0;
    for (int t = 0; t < S->nt; t++) {
	len[t] = (xtx_len) S->t[t].L * S->t[t].ns * K;
	xtx_clear_output(acc0[t], len[t]);
	work += (double) S->t[t].ns * (K + 1);
    }
    int *inplace = (int *) xtx_alloc(nta, sizeof(int));
    for (int t = 0; t < S->nt; t++) inplace[t] = xty_inplace(&S->t[t]);
    int qd = dense_count(S, inplace);
    xtx_len lg = (xtx_len) qd * K;
    work += 4.0 * S->nt + 1.0;
    int T = 1, req = nthreads;
    if (req > 1)
	T = xtx_reduce_threads(req, S->n, (double) S->n * work,
			      (double) moment_total(S->nt, len, lg));
    mws *ws = (mws *) xtx_alloc(T, sizeof(mws));
    for (int t = 0; t < T; t++) alloc_mws(&ws[t], S, S->nt, inplace);
    for (int a = 0; a < S->nt; a++) ws[0].acc[a] = acc0[a];
    if (qd > 0) {
	ws[0].Gd = (double *) xtx_alloc((size_t) lg, sizeof(double));
	memset(ws[0].Gd, 0, sizeof(double) * (size_t) lg);
    }
    moment_reduce(S, NULL, Y, K, ws, T, work, S->nt, len, lg);
    double **acc = ws[0].acc, *Rd = ws[0].Gd;
    const dpart *P = &ws[0].P;
    if (qd > 0) {
	for (int t = 0; t < S->nt; t++) {
	    if (P->off[t] < 0) continue;
	    int ns = S->t[t].ns;
	    for (int k = 0; k < K; k++)
		for (int u = 0; u < ns; u++)
		    acc[t][u + (xtx_len) ns * k] = Rd[P->off[t] + u + (size_t) qd * k];
	}
    }
}

/* X B from per-term tables P_t [L, ns, K] (P_t = C_t B_t, built in R):
   row i, column k is sum over t, u of N_t(i)[u] P_t[F_t(i), u, k].  Rows
   are computed in blocks of BLOCK rows, each the same on any number of
   threads. */
/* Rows i0 .. i1 - 1 of the in-place terms of X B, one column of B: o[r] +=
   sum over a of c[a] x_a[r] (x_a NULL: the intercept, c[a]).  Four columns
   at a time over a chunk of MULT_CHUNK rows, so that each column is read
   as one stream and the chunk of o stays in cache; every row is summed in
   the same order, whatever the chunks and the threads. */
#define MULT_CHUNK 32768
static void mult_inplace(const double *const *x, const double *c, int m, double *o,
			 xtx_len i0, xtx_len i1)
{
    int a = 0;
    /* the intercept first (at most one) */
    for (int b = 0; b < m; b++)
	if (!x[b]) { double cb = c[b]; for (xtx_len r = i0; r < i1; r++) o[r] += cb; }
    const double *g[4];
    double k[4];
    int ng = 0;
    for (a = 0; a < m; a++) {
	if (!x[a]) continue;
	g[ng] = x[a];
	k[ng++] = c[a];
	if (ng == 4) {
	    const double *x0 = g[0], *x1 = g[1], *x2 = g[2], *x3 = g[3];
	    double c0 = k[0], c1 = k[1], c2 = k[2], c3 = k[3];
	    for (xtx_len r = i0; r < i1; r++)
		o[r] += ((c0 * x0[r] + c1 * x1[r]) + c2 * x2[r]) + c3 * x3[r];
	    ng = 0;
	}
    }
    for (int b = 0; b < ng; b++) {
	const double *xb = g[b];
	double cb = k[b];
	for (xtx_len r = i0; r < i1; r++) o[r] += cb * xb[r];
    }
}


void xtx_core_struct_mult(const sctx *Sp, const double *const *ptab, int K, int nthreads_req, double *o)
{
    const sctx S = *Sp;
    memset(o, 0, sizeof(double) * (size_t) S.n * K);
    xtx_len nblocks = xtx_block_count(S.n, BLOCK);
    int nthreads = xtx_worker_count(nthreads_req, nblocks);
    /* the intercept and single numeric variables are added in place (see
       mult_inplace()), the other terms through their blocks */
    int nta = S.nt > 0 ? S.nt : 1;
    int *inplace = (int *) xtx_alloc(nta, sizeof(int)), *ip = (int *) xtx_alloc(nta, sizeof(int)), nip = 0;
    for (int t = 0; t < S.nt; t++) if ((inplace[t] = xty_inplace(&S.t[t]))) ip[nip++] = t;
    dpart *DP = (dpart *) xtx_alloc(nthreads, sizeof(dpart));
    tblock **Bk = (tblock **) xtx_alloc(nthreads, sizeof(tblock *));
    for (int t = 0; t < nthreads; t++) {
	DP[t] = dense_part(&S, inplace);
	Bk[t] = alloc_blocks(&S, &DP[t]);
    }
    int qd = DP[0].q;
    double *Pd = NULL;
    if (qd > 0) {
	/* the dense terms' tables, stacked: qd x K */
	Pd = (double *) xtx_alloc((size_t) qd * K, sizeof(double));
	for (int t = 0; t < S.nt; t++) {
	    if (DP[0].off[t] < 0) continue;
	    int ns = S.t[t].ns;
	    const double *p = ptab[t];
	    for (int k = 0; k < K; k++)
		for (int u = 0; u < ns; u++)
		    Pd[DP[0].off[t] + u + (size_t) qd * k] = p[u + (xtx_len) ns * k];
	}
    }
    if (nip > 0) {
	/* the in-place terms: columns (NULL: the intercept) and coefficients */
	const double **xs = (const double **) xtx_alloc(nip, sizeof(double *));
	double *cs = (double *) xtx_alloc((size_t) nip * K, sizeof(double));
	for (int a = 0; a < nip; a++) {
	    const sterm *T = &S.t[ip[a]];
	    xs[a] = T->nn ? T->num[0] : NULL;
	    for (int k = 0; k < K; k++) cs[a + (size_t) nip * k] = ptab[ip[a]][k];
	}
	xtx_len nchunks = (S.n + MULT_CHUNK - 1) / MULT_CHUNK;
	xtx_len c;
#ifdef _OPENMP
#pragma omp parallel for if(nthreads > 1) num_threads(nthreads) schedule(static)
#endif
	for (c = 0; c < nchunks; c++) {
	    xtx_len i0 = c * MULT_CHUNK, i1 = i0 + MULT_CHUNK < S.n ? i0 + MULT_CHUNK : S.n;
	    for (int k = 0; k < K; k++)
		mult_inplace(xs, cs + (size_t) nip * k, nip, o + (xtx_len) k * S.n, i0, i1);
	}
    }
    xtx_len b;
#ifdef _OPENMP
#pragma omp parallel for if(nthreads > 1) num_threads(nthreads) schedule(static)
#endif
    for (b = 0; b < nblocks; b++) {
	int th = 0;
#ifdef _OPENMP
	th = omp_get_thread_num();
#endif
	tblock *Bt = Bk[th];
	const dpart *Dt = &DP[th];
	xtx_len i0 = b * BLOCK;
	int nb = (int) (S.n - i0 < BLOCK ? S.n - i0 : BLOCK);
	for (int t = 0; t < S.nt; t++)
	    if (Dt->off[t] != -2) term_block(&S.t[t], S.n, i0, nb, Bt[t].F, Bt[t].N);
	if (qd > 0) {
	    double one = 1.0;
	    int ldo = (int) S.n, ld = BLOCK;
	    xtx_dgemm("N", "N", nb, K, qd, one, Dt->buf, ld, Pd, qd, one, o + i0, ldo);
	}
	for (int t = 0; t < S.nt; t++) {
	    if (Dt->off[t] != -1) continue; /* dense part: BLAS; in place: above */
	    const sterm *T = &S.t[t];
	    const int *F = Bt[t].F;
	    const double *N = Bt[t].N;
	    const double *p = ptab[t];
	    int ns = T->ns, L = T->L;
	    for (int k = 0; k < K; k++) {
		double *ok = o + i0 + (xtx_len) k * S.n;
		for (int u = 0; u < ns; u++) {
		    const double *pu = p + (xtx_len) L * (u + (xtx_len) ns * k);
		    if (L == 1) {
			double c = pu[0];
			for (int r = 0; r < nb; r++) ok[r] += N[(size_t) u * BLOCK + r] * c;
		    } else {
			for (int r = 0; r < nb; r++) ok[r] += N[(size_t) u * BLOCK + r] * pu[F[r]];
		    }
		}
	    }
	}
    }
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

/* diag(X S X'), S symmetric: row i is x_i' S x_i.  The columns split into
   the dense part z (terms with one level: the intercept and products of
   numeric variables, non-zero in every row) and the terms with factors
   x_t = N_t(i) (x) C_t[F_t(i), ], so that

     x' S x = z' S_dd z + 2 sum_t z' S_dt x_t + sum_{s, t} x_s' S_st x_t.

   The first part is a triangular matrix product for each block of rows
   (BLAS), so a row's last bits can depend on its place in the block; the
   other two read tables built by the host from S and the contrasts:
     A[[t]]     [qd, L_t, ns_t]: S_dt contracted with C_t,
     Mself[[t]] [L_t, ns_t, ns_t]: C_t[F, ] S_tt C_t[F, ]' for each level F,
     Mpair[[j]] [L_s, L_t, ns_s, ns_t] for the pair pairs[, j] = (s, t),
                s < t (0-based terms): C_s S_st C_t'.
   Entries of the lists for terms of the dense part are ignored.  Rows are
   computed in blocks of BLOCK rows, each the same on any number of
   threads.  Sdd is qd x qd, in the order of dense_part(). */

void xtx_core_struct_quad(const sctx *Sp, const double *Sdd_in, const double *const *atab_in,
			  const double *const *stab_in, int np, const int *pr,
			  const double *const *ptab, int nthreads_req, double *o)
{
    const sctx S = *Sp;
    xtx_len nblocks = xtx_block_count(S.n, BLOCK);
    int nthreads = xtx_worker_count(nthreads_req, nblocks);
    dpart *DP = (dpart *) xtx_alloc(nthreads, sizeof(dpart));
    tblock **Bk = (tblock **) xtx_alloc(nthreads, sizeof(tblock *));
    for (int t = 0; t < nthreads; t++) {
	DP[t] = dense_part(&S, NULL);
	Bk[t] = alloc_blocks(&S, &DP[t]);
    }
    int qd = DP[0].q;
    /* z' S_dd z = sum_j z_j w_j with w = z U, U the upper triangle of S_dd
       with its off-diagonal entries doubled: a triangular product (half the
       work of S_dd z), one block of rows at a time. */
    double *U = NULL;
    if (qd > 0) {
	U = alloc_aligned((size_t) qd * qd);
	for (int j = 0; j < qd; j++)
	    for (int i = 0; i < qd; i++)
		U[i + (size_t) qd * j] = i < j ? 2.0 * Sdd_in[i + (size_t) qd * j]
		    : i == j ? Sdd_in[i + (size_t) qd * j] : 0.0;
    }
    /* per thread: Z' (qd x BLOCK, a row of Z per column), and W' = U' Z' */
    double **Zt = (double **) xtx_alloc(nthreads, sizeof(double *));
    double **Wt = (double **) xtx_alloc(nthreads, sizeof(double *));
    for (int t = 0; t < nthreads; t++) {
	Zt[t] = qd > 0 ? (double *) xtx_alloc((size_t) BLOCK * qd, sizeof(double)) : NULL;
	Wt[t] = qd > 0 ? (double *) xtx_alloc((size_t) BLOCK * qd, sizeof(double)) : NULL;
    }
    const double **atab = (const double **) xtx_alloc(S.nt > 0 ? S.nt : 1, sizeof(double *));
    const double **stab = (const double **) xtx_alloc(S.nt > 0 ? S.nt : 1, sizeof(double *));
    for (int t = 0; t < S.nt; t++) {
	int fac = DP[0].off[t] < 0;
	atab[t] = fac && qd > 0 ? atab_in[t] : NULL;
	stab[t] = fac ? stab_in[t] : NULL;
    }
    xtx_len b;
#ifdef _OPENMP
#pragma omp parallel for if(nthreads > 1) num_threads(nthreads) schedule(static)
#endif
    for (b = 0; b < nblocks; b++) {
	int th = 0;
#ifdef _OPENMP
	th = omp_get_thread_num();
#endif
	tblock *Bt = Bk[th];
	const dpart *Dt = &DP[th];
	xtx_len i0 = b * BLOCK;
	int nb = (int) (S.n - i0 < BLOCK ? S.n - i0 : BLOCK);
	double *ob = o + i0;
	for (int r = 0; r < nb; r++) ob[r] = 0.0;
	for (int t = 0; t < S.nt; t++) term_block(&S.t[t], S.n, i0, nb, Bt[t].F, Bt[t].N);
	const double *zt = Zt[th];
	if (qd > 0) {
	    double *w = Zt[th];
	    for (int j = 0; j < qd; j++) {
		const double *z = Dt->buf + (size_t) j * BLOCK;
		for (int r = 0; r < nb; r++) w[j + (size_t) qd * r] = z[r];
	    }
	    /* z' S_dd z for the rows of the block: W' = U' Z', then for each
	       row r the dot product of column r of Z' and of W'. Every call
	       has the same shape, a full block (the last one padded with
	       zeros): a multithreaded BLAS, which splits a product according
	       to its shape and to whether it is called from a parallel region,
	       then gives the same result for any number of threads of xtx
	       above one. On one thread the loop is not a parallel region, and
	       an OpenMP BLAS splits each product among its own threads: a
	       row's last bits can then differ from those on several threads
	       (with a sequential BLAS they are the same). */
	    double *W = Wt[th];
	    memcpy(W, w, sizeof(double) * (size_t) qd * nb);
	    if (nb < BLOCK) memset(W + (size_t) qd * nb, 0, sizeof(double) * (size_t) qd * (BLOCK - nb));
	    xtx_dtrmm("L", "U", "T", "N", qd, BLOCK, 1.0, U, qd, W, qd);
	    for (int r = 0; r < nb; r++) {
		const double *z = w + (size_t) qd * r, *wr = W + (size_t) qd * r;
		double acc = 0.0;
		for (int j = 0; j < qd; j++) acc += z[j] * wr[j];
		ob[r] += acc;
	    }
	}
	for (int t = 0; t < S.nt; t++) {
	    if (Dt->off[t] >= 0) continue;
	    const sterm *T = &S.t[t];
	    const int *F = Bt[t].F;
	    const double *N = Bt[t].N;
	    int ns = T->ns, L = T->L;
	    /* 2 z' S_dt x_t */
	    if (qd > 0) {
		const double *A = atab[t];
		for (int u = 0; u < ns; u++) {
		    const double *Nu = N + (size_t) u * BLOCK;
		    for (int r = 0; r < nb; r++) {
			const double *a = A + (size_t) qd * (F[r] + (size_t) L * u);
			const double *z = zt + (size_t) qd * r;
			double acc = 0.0;
			for (int j = 0; j < qd; j++) acc += z[j] * a[j];
			ob[r] += 2.0 * Nu[r] * acc;
		    }
		}
	    }
	    /* x_t' S_tt x_t */
	    const double *M = stab[t];
	    for (int u = 0; u < ns; u++) {
		const double *Nu = N + (size_t) u * BLOCK;
		for (int v = 0; v < ns; v++) {
		    const double *Nv = N + (size_t) v * BLOCK;
		    const double *m = M + (size_t) L * (u + (size_t) ns * v);
		    for (int r = 0; r < nb; r++) ob[r] += Nu[r] * Nv[r] * m[F[r]];
		}
	    }
	}
	/* 2 x_s' S_st x_t, s < t */
	for (int j = 0; j < np; j++) {
	    int s = pr[2 * j], t = pr[2 * j + 1];
	    const sterm *Ts = &S.t[s], *Tt = &S.t[t];
	    const int *Fs = Bt[s].F, *Ft = Bt[t].F;
	    const double *Ns = Bt[s].N, *Nt = Bt[t].N;
	    size_t Ls = (size_t) Ts->L, Lt = (size_t) Tt->L;
	    int nss = Ts->ns, nst = Tt->ns;
	    const double *M = ptab[j];
	    for (int u = 0; u < nss; u++) {
		const double *Nu = Ns + (size_t) u * BLOCK;
		for (int v = 0; v < nst; v++) {
		    const double *Nv = Nt + (size_t) v * BLOCK;
		    const double *m = M + Ls * Lt * (u + (size_t) nss * v);
		    for (int r = 0; r < nb; r++)
			ob[r] += 2.0 * Nu[r] * Nv[r] * m[Fs[r] + Ls * Ft[r]];
		}
	    }
	}
    }
}

int xtx_core_dense_columns(const sctx *S, int *cols)
{
    int q = 0;
    for (int t = 0; t < S->nt; t++) {
	const sterm *T = &S->t[t];
	if (T->L != 1) continue;
	if (cols) {
	    int *m = (int *) xtx_alloc(T->ns * (T->kc > 0 ? T->kc : 1), sizeof(int));
	    xtx_core_colmap(T, m);
	    for (int u = 0; u < T->ns; u++) cols[q + u] = T->off + m[u];
	}
	q += T->ns;
    }
    return q;
}

/* A lower bound on the absolute value of every non-zero entry of the
   dense matrix of a plain design: the minimum over terms of the product
   of its components' smallest non-zero absolute values (input values or
   contrast entries).  The intercept counts as 1.  Non-finite inputs are
   ignored (the caller handles them). */
double xtx_core_min_nonzero(const sctx *S)
{
    double out = 1.0;
    for (int t = 0; t < S->nt; t++) {
	const sterm *T = &S->t[t];
	double prod = 1.0;
	for (int c = 0; c < T->nf; c++) {
	    double mn = INFINITY;
	    if (!T->cm[c]) {
		for (int a = 0; a < T->nrc[c]; a++) if (T->cmap[c][a] >= 0) { mn = 1.0; break; }
	    } else {
		xtx_len len = (xtx_len) T->nrc[c] * T->fnc[c];
		for (xtx_len e = 0; e < len; e++) {
		    double x = fabs(T->cm[c][e]);
		    if (x > 0.0 && x < mn) mn = x;
		}
	    }
	    if (isfinite(mn)) prod *= mn;
	}
	for (int c = 0; c < T->nn; c++) {
	    double mn = INFINITY;
	    const double *v = T->num[c];
	    for (xtx_len e = 0; e < S->n * T->nnc[c]; e++) {
		double x = fabs(v[e]);
		if (x > 0.0 && x < mn) mn = x;
	    }
	    if (isfinite(mn)) prod *= mn;
	}
	if (prod < out) out = prod;
    }
    return out;
}

/* Are all values of a double vector or matrix finite?  (No allocation.)
   x * 0 is 0 for finite x and NaN otherwise: sums of those in four
   independent chains, over chunks, are much faster than a test per
   value. */
int xtx_core_all_finite(const double *v, xtx_len n)
{
    for (xtx_len i0 = 0; i0 < n; i0 += 4096) {
	xtx_len i1 = n - i0 < 4096 ? n : i0 + 4096, i = i0;
	double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
	for (; i + 4 <= i1; i += 4) {
	    a0 += v[i] * 0.0;
	    a1 += v[i + 1] * 0.0;
	    a2 += v[i + 2] * 0.0;
	    a3 += v[i + 3] * 0.0;
	}
	for (; i < i1; i++) a0 += v[i] * 0.0;
	if (a0 + a1 + a2 + a3 != 0.0) return 0;
    }
    return 1;
}

void xtx_core_kron_mode(const double *X, xtx_len R, int l, const double *A, int ka,
			const double *B, int kb, double *o)
{
    if (!B) kb = 1;
    double *x = (double *) xtx_alloc(R > 0 ? R : 1, sizeof(double));
    int *ia = (int *) xtx_alloc(ka > 0 ? ka : 1, sizeof(int)), *ib = (int *) xtx_alloc(kb > 0 ? kb : 1, sizeof(int));
    double work = 0;
    kron_mode(X, R, l, A, ka, B, kb, o, x, ia, ib, &work);
    if (xtx_check_interrupt) xtx_check_interrupt();
}

void xtx_core_map_mode(const double *X, xtx_len R, int l, const int *map, int ka, double *o)
{
    xtx_clear_output(o, R * ka);
    double work = 0;
    for (int a = 0; a < l; a++) {
        int i = map[a];
        if (i < 0) continue;
        double *oc = o + R * i;
        for (xtx_len start = 0; start < R;) {
            xtx_len end = R - start < XTX_OUTPUT_CHUNK ? R : start + XTX_OUTPUT_CHUNK;
            int any = 0;
            for (xtx_len r = start; r < end && !any; r++)
                if (X[a + (xtx_len) l * r] != 0.0) any = 1;
            if (any)
                for (xtx_len r = start; r < end; r++) oc[r] += X[a + (xtx_len) l * r] * 1.0;
            xtx_contraction_work(&work, (1.0 + any) * (end - start));
            start = end;
        }
    }
}

int xtx_core_selection(const double *A, int l, int k, int *col, double *val)
{
    return selection(A, l, k, col, val);
}

void xtx_core_selection_mode(const double *x, xtx_len R, int k, int levels, const int *col,
			     const double *val, double *o)
{
    for (int a = 0; a < levels; a++) {
        double *dst = o + R * a;
        if (col[a] < 0) {
            memset(dst, 0, R * sizeof(double));
        } else {
            if (col[a] >= k) xtx_error("internal error: invalid selected coefficient");
            for (xtx_len r = 0; r < R; r++) dst[r] = 0.0 + val[a] * x[col[a] + r * k];
        }
    }
}

/* Rows i0 to i0 + nb - 1 of the column of term T for factor-contrast
   column k and numeric product u, into col: the product of the term's
   components' values for (u, k) -- the numeric columns' values and the
   factors' contrast entries -- in formulaic's order: the components with
   several columns in the order they were added, times the product of the
   components with one column, also in that order. */
#define FILL_MAPCOL 128
static void fill_term_column(const sterm *T, xtx_len n, int k, int u, xtx_len i0, int nb,
			     double *col)
{
    int nc = T->nf + T->nn;
    if (nc == 0) {
	for (int r = 0; r < nb; r++) col[r] = 1.0;
	return;
    }
    /* the column of each factor's contrast for combined column k */
    int rem = k, fk[SMAXC];
    for (int f = 0; f < T->nf; f++) { fk[f] = rem % T->fnc[f]; rem /= T->fnc[f]; }
    /* the column of each numeric variable for numeric product u */
    int remu = u, nu[SMAXC];
    for (int q = 0; q < T->nn; q++) { nu[q] = remu % T->nnc[q]; remu /= T->nnc[q]; }
    /* each factor's column k of its matrix, or its index map (an entry
       read off a table, as fast as the matrix's) */
    static const double zero_one[2] = {0.0, 1.0};
    const double *fcol[SMAXC];
    const int *fmap[SMAXC];
    double mcol[SMAXC][FILL_MAPCOL];
    for (int f = 0; f < T->nf; f++) {
	fcol[f] = T->cm[f] ? T->cm[f] + (xtx_len) T->nrc[f] * fk[f] : NULL;
	fmap[f] = T->cmap[f];
	if (!fcol[f] && T->nrc[f] <= FILL_MAPCOL && T->nrc[f] <= nb) {
	    /* few levels: the map's column k, written out */
	    for (int a = 0; a < T->nrc[f]; a++) mcol[f][a] = zero_one[fmap[f][a] == fk[f]];
	    fcol[f] = mcol[f];
	}
    }
    for (int r = 0; r < nb; r++) {
	xtx_len i = i0 + r;
	/* vm: the components with several columns; vs: those with one */
	double vm = 0.0, vs = 0.0;
	int hm = 0, hs = 0;
	for (int c = 0; c < nc; c++) {
	    int j = T->cidx[c];
	    double e;
	    if (T->ckind[c]) {
		e = T->num[j][i + n * nu[j]];
	    } else {
		/* (a missing or unknown level: NaN) */
		int cd = T->code[j][i];
		int a = cd == INT_MIN ? -1 : cd + T->adj[j] - 1;
		if (!(a >= 0 && a < T->nrc[j])) e = NAN;
		else if (fcol[j]) e = fcol[j][a];
		else e = zero_one[fmap[j][a] == fk[j]];
	    }
	    int width = T->ckind[c] ? T->nnc[j] : T->fnc[j];
	    if (width == 1) {
		vs = hs ? vs * e : e;
		hs = 1;
	    } else {
		vm = hm ? vm * e : e;
		hm = 1;
	    }
	}
	col[r] = hm ? (hs ? vm * vs : vm) : vs;
    }
}

/* The dense model matrix, block of rows by block of rows: column
   off_t + colmap_t[u, k] of row i is fill_term_column() for (u, k). */
void xtx_core_fill(const sctx *S, int nthreads_req, double *X)
{
    xtx_len n = S->n, nblocks = xtx_block_count(n, BLOCK);
#ifdef _OPENMP
    int nthreads = xtx_worker_count(nthreads_req, nblocks);
#else
    (void) nthreads_req;
#endif
    int nta = S->nt > 0 ? S->nt : 1;
    int **cmap = (int **) xtx_alloc(nta, sizeof(int *));
    for (int t = 0; t < S->nt; t++) {
	const sterm *T = &S->t[t];
	cmap[t] = (int *) xtx_alloc((size_t) T->ns * (T->kc > 0 ? T->kc : 1), sizeof(int));
	xtx_core_colmap(T, cmap[t]);
    }
    xtx_len b;
#ifdef _OPENMP
#pragma omp parallel for if(nthreads > 1) num_threads(nthreads) schedule(static)
#endif
    for (b = 0; b < nblocks; b++) {
	xtx_len i0 = b * BLOCK;
	int nb = (int) (n - i0 < BLOCK ? n - i0 : BLOCK);
	for (int t = 0; t < S->nt; t++) {
	    const sterm *T = &S->t[t];
	    const int *m = cmap[t];
	    for (int k = 0; k < T->kc; k++)
		for (int u = 0; u < T->ns; u++)
		    fill_term_column(T, n, k, u, i0, nb, X + n * (xtx_len) (T->off + m[u + k * T->ns]) + i0);
	}
    }
}

/* The response moments of a response in one or two passes over the rows
   (see xtx_core_moments() in xtx_core.h).  The arithmetic is that of the
   R expressions it replaces, one operation per statement, in the same
   order, so that the hosts agree bit for bit.  This is the loop that
   augmented_gram() in Python and xtx_fe_moments() in R both use. */
void xtx_core_moments(const double *z, const double *w, xtx_len n, double *out)
{
    long double s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0;
    for (xtx_len i = 0; i < n; i++) {
	double wz = w ? w[i] * z[i] : z[i];
	double q = wz * z[i];
	s1 += q;
	if (w) s2 += w[i];
	s3 += wz;
    }
    double sw = w ? xtx_core_ld_value(s2) : (double) n;
    double ybar = xtx_core_ld_value(s3) / sw;
    for (xtx_len i = 0; i < n; i++) {
	double d = z[i] - ybar;
	double d2 = d * d;
	double t = d2;
	if (w) {
	    /* a finite response of zero weight adds nothing (d or d^2 may
	       overflow, and 0 * Inf is NaN); where d overflows, with h =
	       z/2 - ybar/2, 4 (w h) h; where d^2 overflows or underflows,
	       (w d) d */
	    int fin = isfinite(z[i]) && isfinite(ybar);
	    if (w[i] == 0 && fin) continue;
	    if (fin && isinf(d)) {
		double h = z[i] * 0.5 - ybar * 0.5;
		t = ((w[i] * h) * h) * 4.0;
	    } else if (isfinite(d) && d != 0 && (isinf(d2) || d2 < DBL_MIN)) t = (w[i] * d) * d;
	    else t = w[i] * d2;
	}
	s4 += t;
    }
    out[0] = xtx_core_ld_value(s1);
    out[1] = w ? xtx_core_ld_value(s2) : 0.0;
    out[2] = xtx_core_ld_value(s3);
    out[3] = xtx_core_ld_value(s4);
}
