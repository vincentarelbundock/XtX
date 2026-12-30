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

/* The arrays of a term's components: 5 of pointers, then 12 of ints. */
size_t xtx_core_term_store(int ncomp)
{
    size_t b = (size_t) (ncomp > 0 ? ncomp : 0) * (5 * sizeof(void *) + 12 * sizeof(int));
    return (b + 15) / 16 * 16;
}

void xtx_core_term_begin(sterm *T, int off, int count, int ncomp, void *store)
{
    memset(T, 0, sizeof(sterm));
    T->off = off;
    T->count = count;
    T->L = 1; T->ns = 1; T->kc = 1;
    if (ncomp <= 0) return;
    T->ncap = ncomp;
    size_t m = (size_t) ncomp;
    void **pp = (void **) store;
    T->code = (const int **) pp; pp += m;
    T->cm = (const double **) pp; pp += m;
    T->cmap = (const int **) pp; pp += m;
    T->num = (const double **) pp; pp += m;
    T->inum = (const int **) pp; pp += m;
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

/* Unrolling lets GCC at -O2 match the speed of R's own routine; it does not
   change any operation. */
#if defined(__GNUC__) && !defined(__clang__)
# define FILL_UNROLL _Pragma("GCC unroll 4")
#else
# define FILL_UNROLL
#endif

void xtx_core_term_factor_map(sterm *T, int var, int sel, const int *code, int logical,
			      const int *map, int nrc, int fnc)
{
    int bad = 0;
    FILL_UNROLL
    for (int a = 0; a < nrc; a++) bad |= map[a] >= fnc;
    if (bad) xtx_error("internal error: invalid contrast map");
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
    T->inum[c] = NULL;
    T->nvar[c] = var;
    T->nnc[c] = nnc;
    T->nstride[c] = clamp_int(stride);
    T->ns = clamp_int(ns * nnc);
}

void xtx_core_term_integer(sterm *T, int var, const int *x, int nnc)
{
    xtx_core_term_numeric(T, var, NULL, nnc);
    T->inum[T->nn - 1] = x;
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

/* The most levels of a term with factors taken as one numeric column. */
#define DUMMY_LEVELS 64

/* The one column of a term with factors (its values by cell, times its numeric
   variable), rows i0 .. i0 + nb - 1. */
static void dummy_column(const sterm *T, xtx_len i0, int nb, double *N)
{
    double value[DUMMY_LEVELS];
    int F[BLOCK];
    for (int l = 0; l < T->L; l++) {
	value[l] = 1.0;
	for (int f = 0; f < T->nf; f++) {
	    int a = l / T->lstride[f] % T->nrc[f];
	    value[l] *= T->cm[f] ? T->cm[f][a] : T->cmap[f][a] == 0;
	}
    }
    for (int f = 0; f < T->nf; f++) {
	const int *code = T->code[f] + i0;
	int a = T->adj[f] - 1, ls = T->lstride[f];
	if (!f) for (int r = 0; r < nb; r++) F[r] = (code[r] + a) * ls;
	else for (int r = 0; r < nb; r++) F[r] += (code[r] + a) * ls;
    }
    const double *x = T->nn ? T->num[0] + i0 : NULL;
    if (x) for (int r = 0; r < nb; r++) N[r] = x[r] * value[F[r]];
    else for (int r = 0; r < nb; r++) N[r] = value[F[r]];
}

/* Numeric products of rows i0 .. i0 + nb - 1, packed in BLAS columns. */
static void numeric_products(const sterm *T, xtx_len n, xtx_len i0, int nb, int ld, double *N)
{
    if (T->dummy) {
	dummy_column((const sterm *) T->dummy, i0, nb, N);
	return;
    }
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

/* Are most codes equal to the one before (rows sorted by the factor)?  From a
   sample of the rows: the answer chooses the loop, not the result. */
static int sorted_codes(const int *code, xtx_len n)
{
    xtx_len step = n / 64;
    int same = 0;
    if (step < 4) return 0;
    for (xtx_len r = step; r < n; r += step) same += code[r] == code[r - 1];
    return same > 48;
}

/* M[F[r]] += a[r] b[r] (b NULL: a[r]; a NULL too: 1) for sorted rows.  The sum
   of a run of equal codes stays in a register: from memory, each addition
   waits for the store of the one before.  The same additions in the same
   order. */
static void add_sorted(double *M, const int *F, const double *a, const double *b, int from, int to)
{
    for (int r = from; r < to;) {
	int c = F[r];
	double s = M[c];
	if (b) do s += a[r] * b[r]; while (++r < to && F[r] == c);
	else if (a) do s += a[r]; while (++r < to && F[r] == c);
	else do s += 1.0; while (++r < to && F[r] == c);
	M[c] = s;
    }
}

/* The terms whose factors all have sorted rows. */
static int *sorted_terms(const sctx *S)
{
    int *sorted = (int *) xtx_alloc(S->nt > 0 ? S->nt : 1, sizeof(int));
    for (int t = 0; t < S->nt; t++) {
	sorted[t] = S->t[t].nf > 0;
	for (int f = 0; f < S->t[t].nf && sorted[t]; f++) sorted[t] = sorted_codes(S->t[t].code[f], S->n);
    }
    return sorted;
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
                int blas = T > 1 ? xtx_blas_begin() : 0;
#ifdef _OPENMP
#pragma omp parallel for if(T > 1) num_threads(T) schedule(static)
#endif
                for (t = 0; t < T; t++)
                    if (p[t].k) product_tile(&p[t], m, i, j, mi, nj);
                if (T > 1) xtx_blas_end(blas);
                xtx_check_interrupt();
                i += mi;
            }
            j += nj;
        }
    }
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
int xtx_core_range_scan(const double *v, xtx_len len, double *mn, double *mx)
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
    if (!xtx_core_range_scan(v, len, &mn, &mx)) { *finite = 0; return; }
    *lo = isfinite(mn) ? mn : 1.0;
    *hi = mx > 0.0 ? mx : 1.0;
}

/* Repeated columns may be summed before the product only if both
   the operand and (for a quadratic form) the scaled operand fit. */
int xtx_core_safe_quad(const double *v, xtx_len len, double lo, double hi)
{
    double mn, mx;
    return xtx_core_range_scan(v, len, &mn, &mx) && mn >= XTX_PRODUCT_LO && mx <= XTX_PRODUCT_HI &&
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
    if (!xtx_core_range_scan(y, len, &mn, &mx)) return -1;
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
    return xtx_core_range_scan(v, len, &mn, &mx) && mn >= MAG_LO && mx <= MAG_HI;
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
    double total = 0.0, previous = 0.0, sums = 0.0;
    int ok = 1;
    size_t cap_cm = 0;
    for (int t = 0; t < S->nt; t++) {
        const sterm *T = &S->t[t];
        if (T->L < 1 || T->count < 1 || T->kc < 1) return 0;
        cap_cm += T->nf;
        /* Off-diagonal blocks have size (L*ns) times each preceding
           width. The diagonal shares one factor index. These integer
           sums are exact through 2^53, above every cap. */
        double width = (double) T->L * T->ns, contrasts = 0.0;
        total += width * previous;
        total += width * T->ns;
        /* the matrix of contrasts (index maps need none) */
        for (int c = 0; c < T->nf; c++)
            if (T->cm[c]) contrasts = (double) T->L * T->kc;
        total += contrasts;
        previous += width;
        /* a product with a vector needs the cells of each term alone */
        sums += width + contrasts;
        if (sums > cap) return 0;
    }
    if (sums > cap) return 0; /* empty design and negative cap */
    /* the contrasts' ranges, once per matrix */
    int ncm = 0;
    const double **cmp = cap_cm ? (const double **) xtx_alloc(cap_cm, sizeof(double *)) : NULL;
    double *cma = cap_cm ? (double *) xtx_alloc(cap_cm, sizeof(double)) : NULL,
	*cmb = cap_cm ? (double *) xtx_alloc(cap_cm, sizeof(double)) : NULL;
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
    return !ok ? 0 : total > cap ? 2 : 1;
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
int xtx_core_extra_factors(const sterm *A, const sterm *B, int *nx, int *pos, int *stride)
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

int xtx_core_selection(const double *A, const int *map, int l, int k, int *col, double *val)
{
    for (int a = 0; a < l; a++) {
	col[a] = !A && map[a] >= 0 ? map[a] : -1;
	val[a] = col[a] >= 0 ? 1.0 : 0.0;
    }
    if (!A) return 1;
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
   selections (xtx_core_selection()) needs no product: its levels stay a dim of
   the moments, scaled by the selected entries, and map to columns when
   the block is written.  Otherwise kron_mode() contracts it, visiting only
   non-zero entries; the last such contraction adds straight into G.  For
   s < t the block is added both above and below the diagonal, by the
   same operations in the same order (so G is exactly symmetric). */
static void gram_block(const sterm *A, const sterm *B, int same, int mirror, const double *M,
		       int nx, const int *xpos, double *G, int p, double *work)
{
    int ns = A->ns, nt = B->ns;
    xtx_contraction_work(work, 64.0 + (double) ns * nt);
    /* Without factors the numeric columns are already in term order.
       There are no contrasts to contract or offsets to look up. */
    if (!A->nf && !B->nf) {
	for (int v = 0; v < nt; v++)
	    for (int u = 0; u < ns; u++) {
		double x = M[u + (xtx_len) ns * v];
		if (x == 0.0) continue;
		xtx_len row = A->off + u, col = B->off + v;
		G[row + p * col] += x;
		if (mirror) G[col + p * row] += x;
	    }
	return;
    }
    void *vmax = xtx_mark();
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
	sel[m] = xtx_core_selection(mA[m], pA[m], l, mka[m], ca, va) &&
	    (!hB[m] || xtx_core_selection(mB[m], pB[m], l, mkb[m], cb, vb));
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
    if (last < 0) {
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
		    if (mirror) G[col + p * row] += v;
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
    for (int m = 0; m < last; m++) {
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
    for (int m = last + 1; m < nm; m++) {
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
    /* the order of the dims after the fused mode:
       u, v, then the modes before the fused one, then those after it */
    int order[2 * SMAXC], no = 0;
    for (int m = 0; m < last; m++) order[no++] = m;
    for (int m = last + 1; m < nm; m++) order[no++] = m;
    int l = ml[last];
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
		double *g = G + ri + p * ci, *gt = mirror ? G + ci + p * ri : NULL;
		if (!mirror) {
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
    double *Gd, *WB, *wN, *yt;
    const double **x, **wx;  /* the columns of a block, and times the weights */
    const double **d;        /* the columns of the dense part in this block */
    int *Fx;
    const int *sorted;       /* per term: the rows are sorted by its factors (X'Y) */
    const double *ones;      /* BLOCK ones: Y of X'Y when it is NULL, read from L1 */
    int filled;              /* the blocks of the terms are those of the rows asked for */
    xtx_sums sums;           /* of the moments by cell */
} mws;

static void alloc_mws(mws *ws, const sctx *S, int nacc, const int *skip)
{
    ws->P = dense_part(S, skip);
    ws->Bk = alloc_blocks(S, &ws->P);
    ws->acc = (double **) xtx_alloc(nacc > 0 ? nacc : 1, sizeof(double *));
    ws->Gd = ws->WB = ws->wN = ws->yt = NULL;
    ws->x = ws->wx = ws->d = NULL;
    ws->Fx = NULL;
    ws->ones = NULL;
    ws->sorted = NULL;
    ws->filled = 0;
    memset(&ws->sums, 0, sizeof(xtx_sums));
}

/* ------------------------------------------------------------------------
   The distinct moments of X'WX.

   The block of terms s <= t needs, for each pair of numeric products (u, v),
   the sums of w N_s[u] N_t[v] by cell of the union of their factors.  These
   repeat across blocks: in y ~ x * f, (1, f), (f, f) are the same counts, and
   (x, f), (1, x:f), (f, x:f) the same sums of x.  Each is accumulated once,
   whatever the number of blocks that read it.  Two moments are the same only
   if their factors are and every row adds the same bits: (w x) z and (w z) x
   may differ, x z and z x do not.  This depends on the formula only.
   ------------------------------------------------------------------------ */

/* Ids of keys (sequences of integers) in order of first appearance. */
typedef struct {
    int n;
    size_t mask;
    int *slot;
    xtx_len *start;
    uintptr_t *keys;
} keyset;

static keyset keyset_new(xtx_len count, xtx_len len)
{
    keyset K;
    size_t cap = 4;
    while (cap < 2 * (size_t) count) cap *= 2;
    K.n = 0;
    K.mask = cap - 1;
    K.slot = (int *) xtx_alloc(cap, sizeof(int));
    memset(K.slot, 0, cap * sizeof(int));
    K.start = (xtx_len *) xtx_alloc((size_t) count + 1, sizeof(xtx_len));
    K.start[0] = 0;
    K.keys = (uintptr_t *) xtx_alloc((size_t) len + 1, sizeof(uintptr_t));
    return K;
}

static int keyset_id(keyset *K, const uintptr_t *key, int len)
{
    uint64_t h = (uint64_t) len;
    for (int j = 0; j < len; j++) {
	h = (h ^ (uint64_t) key[j]) * 0x9e3779b97f4a7c15ULL;
	h ^= h >> 32;
    }
    size_t s = (size_t) h & K->mask;
    for (; K->slot[s]; s = (s + 1) & K->mask) {
	int id = K->slot[s] - 1;
	if (K->start[id + 1] - K->start[id] == len &&
	    !memcmp(K->keys + K->start[id], key, (size_t) len * sizeof(uintptr_t))) return id;
    }
    if (len) memcpy(K->keys + K->start[K->n], key, (size_t) len * sizeof(uintptr_t));
    K->start[K->n + 1] = K->start[K->n] + len;
    K->slot[s] = ++K->n;
    return K->n - 1;
}

static void sort_pair(uintptr_t *k) { if (k[0] > k[1]) { uintptr_t x = k[0]; k[0] = k[1]; k[1] = x; } }

typedef struct {
    int nf;
    const int *code[2 * SMAXC];
    int var[2 * SMAXC], adj[2 * SMAXC], nrc[2 * SMAXC], stride[2 * SMAXC];
    xtx_len len;
    int from, to;      /* its moments: order[from .. to - 1] */
    int sorted;        /* most rows are in the cell of the row before */
} gcell;

typedef struct {
    int np;            /* the numeric columns it multiplies (0: ones) */
    const double *x[SMAXC];    /* the numeric components of one term */
    int dense;         /* its column in the dense part, or -1 */
    int weighted;      /* a moment reads it times the weights */
    int buf, wbuf;     /* own scratch columns, or -1 */
} gcol;

typedef struct { int cell, a, b; xtx_len off; } gmoment;

typedef struct {
    int nm, ncell, ncol, nbuf;
    gmoment *m;
    int *order;
    gcell *cell;
    gcol *col;
    int **id;          /* per pair of terms, the moment of each (u, v) */
    xtx_len len;       /* doubles of all the distinct moments */
    double scalar;     /* factor work per row */
    int split, qa;     /* two designs: the terms (and dense columns) of the first, or 0 */
} gplan;

/* Is the pair of terms s <= t asked for? */
static inline int in_plan(int split, int s, int t) { return !split || (s < split && t >= split); }

/* The numeric columns that product u of term T multiplies, as a key. */
static int product_key(const sterm *T, xtx_len n, int u, uintptr_t *key)
{
    for (int q = 0; q < T->nn; q++) {
	key[q] = (uintptr_t) (T->num[q] + (xtx_len) (u % T->nnc[q]) * n);
	u /= T->nnc[q];
    }
    if (T->nn == 2) sort_pair(key);   /* (a product of two commutes) */
    return T->nn;
}

/* The factors of A and those of B it lacks, by variable (one-level factors
   do not move the cell). */
static gcell union_cell(const sterm *A, const sterm *B)
{
    gcell C;
    C.nf = 0;
    C.from = C.to = C.sorted = 0;
    for (int side = 0; side < 2; side++) {
	const sterm *T = side ? B : A;
	for (int f = 0; f < T->nf; f++) {
	    if (T->nrc[f] == 1) continue;
	    int j = 0;
	    while (j < C.nf && C.var[j] < T->fvar[f]) j++;
	    if (j < C.nf && C.var[j] == T->fvar[f]) continue;
	    for (int k = C.nf; k > j; k--) {
		C.var[k] = C.var[k - 1]; C.code[k] = C.code[k - 1];
		C.adj[k] = C.adj[k - 1]; C.nrc[k] = C.nrc[k - 1];
	    }
	    C.var[j] = T->fvar[f]; C.code[j] = T->code[f];
	    C.adj[j] = T->adj[f]; C.nrc[j] = T->nrc[f];
	    C.nf++;
	}
    }
    C.len = 1;
    for (int j = 0; j < C.nf; j++) { C.stride[j] = (int) C.len; C.len *= C.nrc[j]; }
    return C;
}

static gplan gram_plan(const sctx *S, const dpart *P, int weighted, int split)
{
    gplan G;
    G.split = split;
    G.qa = 0;
    for (int t = 0; t < split; t++) if (P->off[t] >= 0) G.qa += S->t[t].ns;
    int nt = S->nt, np = nt * (nt + 1) / 2;
    G.id = (int **) xtx_alloc(np > 0 ? np : 1, sizeof(int *));
    xtx_len count = 0, klen = 0, ncols = 0, clen = 0, pairs = 0, flen = 0;
    for (int t = 0, q = 0; t < nt; t++) {
	const sterm *B = &S->t[t];
	ncols += B->ns;
	clen += (xtx_len) B->ns * B->nn;
	for (int s = 0; s <= t; s++, q++) {
	    const sterm *A = &S->t[s];
	    G.id[q] = NULL;
	    if ((P->off[s] >= 0 && P->off[t] >= 0) || !in_plan(split, s, t)) continue;
	    xtx_len c = (xtx_len) A->ns * B->ns;
	    count += c;
	    klen += c * (4 + A->nn + B->nn);
	    pairs++;
	    flen += A->nf + B->nf;
	}
    }
    keyset km = keyset_new(count, klen), kc = keyset_new(ncols, clen), kf = keyset_new(pairs, flen);
    G.m = (gmoment *) xtx_alloc(count > 0 ? (size_t) count : 1, sizeof(gmoment));
    G.cell = (gcell *) xtx_alloc(pairs > 0 ? (size_t) pairs : 1, sizeof(gcell));
    G.col = (gcol *) xtx_alloc(ncols > 0 ? (size_t) ncols : 1, sizeof(gcol));
    /* the distinct numeric products; one that is in the dense part is read there */
    int **cid = (int **) xtx_alloc(nt > 0 ? nt : 1, sizeof(int *));
    uintptr_t key[2 * SMAXC + 4];
    for (int t = 0; t < nt; t++) {
	const sterm *T = &S->t[t];
	cid[t] = (int *) xtx_alloc(T->ns, sizeof(int));
	for (int u = 0; u < T->ns; u++) {
	    int k = product_key(T, S->n, u, key), seen = kc.n, id = keyset_id(&kc, key, k);
	    gcol *C = &G.col[id];
	    if (id == seen) {
		C->np = k;
		for (int j = 0; j < k; j++) C->x[j] = (const double *) key[j];
		C->dense = -1;
		C->weighted = 0;
		C->buf = C->wbuf = -1;
	    }
	    if (P->off[t] >= 0 && C->dense < 0) C->dense = P->off[t] + u;
	    cid[t][u] = id;
	}
    }
    G.len = 0;
    for (int t = 0, q = 0; t < nt; t++)
	for (int s = 0; s <= t; s++, q++) {
	    const sterm *A = &S->t[s], *B = &S->t[t];
	    if ((P->off[s] >= 0 && P->off[t] >= 0) || !in_plan(split, s, t)) continue;
	    gcell C = union_cell(A, B);
	    uintptr_t fk[2 * SMAXC];
	    for (int j = 0; j < C.nf; j++) fk[j] = (uintptr_t) C.var[j];
	    int seen = kf.n, cell = keyset_id(&kf, fk, C.nf);
	    if (cell == seen) {
		C.sorted = C.nf > 0;
		for (int j = 0; j < C.nf && C.sorted; j++) C.sorted = sorted_codes(C.code[j], S->n);
		G.cell[cell] = C;
	    }
	    int ns = A->ns;
	    G.id[q] = (int *) xtx_alloc((size_t) ns * B->ns, sizeof(int));
	    for (int v = 0; v < B->ns; v++)
		for (int u = 0; u < ns; u++) {
		    if (s == t && u > v) continue;
		    key[0] = (uintptr_t) cell;
		    int ka = product_key(A, S->n, u, key + 1), kb = product_key(B, S->n, v, key + 1 + ka), k = 1 + ka + kb;
		    if (ka && kb) {
			if (!weighted && k == 3) sort_pair(key + 1);
			else {
			    /* the two sides apart, in the order they are multiplied */
			    uintptr_t e[2] = { (uintptr_t) cid[s][u], (uintptr_t) cid[t][v] };
			    if (!weighted) sort_pair(e);
			    key[1] = 0; key[2] = e[0]; key[3] = e[1];
			    k = 4;
			}
		    }
		    int had = km.n, id = keyset_id(&km, key, k);
		    if (id == had) {
			gmoment *m = &G.m[id];
			int a = cid[s][u], b = cid[t][v];
			if (!G.col[a].np) { int z = a; a = b; b = z; }
			m->cell = cell;
			m->a = G.col[a].np ? a : -1;
			m->b = G.col[b].np ? b : -1;
			m->off = G.len;
			G.len += C.len;
		    }
		    G.id[q][u + ns * v] = id;
		    if (s == t) G.id[q][v + ns * u] = id;
		}
	}
    G.nm = km.n;
    G.ncell = kf.n;
    G.ncol = kc.n;
    /* the moments by cell, and the scratch columns they read */
    G.order = (int *) xtx_alloc(G.nm > 0 ? G.nm : 1, sizeof(int));
    G.scalar = 0.0;
    for (int i = 0; i < G.nm; i++) G.cell[G.m[i].cell].to++;
    for (int c = 0, at = 0; c < G.ncell; c++) {
	G.cell[c].from = at;
	at += G.cell[c].to;
	G.cell[c].to = G.cell[c].from;
	G.scalar += G.cell[c].nf;
    }
    G.nbuf = 0;
    for (int i = 0; i < G.nm; i++) {
	gmoment *m = &G.m[i];
	G.order[G.cell[m->cell].to++] = i;
	G.scalar += 1.0 + (m->a >= 0) + (m->b >= 0);
	for (int side = 0; side < 2; side++) {
	    int id = side ? m->b : m->a;
	    if (id < 0) continue;
	    gcol *C = &G.col[id];
	    if (C->dense < 0 && C->np > 1 && C->buf < 0) C->buf = G.nbuf++;
	    if (!side && weighted && !C->weighted) {
		C->weighted = 1;
		if (C->dense < 0) C->wbuf = G.nbuf++;
	    }
	}
    }
    return G;
}

/* The moments of the pair of terms q as gram_block() reads them,
   [A's factors, B's other factors, ns, nt]: in place for a single moment
   in the same order, else copied to scratch allocated only for that pair. */
static const double *pair_moments(const gplan *G, const double *own, const sterm *A, const sterm *B,
				  int q, int nx, const int *xpos)
{
    int nd = 0, nrc[2 * SMAXC], stride[2 * SMAXC], idx[2 * SMAXC], ordered = 1;
    const gcell *C = &G->cell[G->m[G->id[q][0]].cell];
    xtx_len len = 1;
    for (int j = 0; j < A->nf + nx; j++) {
	const sterm *T = j < A->nf ? A : B;
	int f = j < A->nf ? j : xpos[j - A->nf], k = 0;
	if (T->nrc[f] == 1) continue;
	while (C->var[k] != T->fvar[f]) k++;
	nrc[nd] = T->nrc[f];
	stride[nd] = C->stride[k];
	if (stride[nd] != len) ordered = 0;
	len *= nrc[nd];
	idx[nd++] = 0;
    }
    int nn = A->ns * B->ns;
    if (ordered && nn == 1) return own + G->m[G->id[q][0]].off;
    double *out = (double *) xtx_alloc((size_t) len * nn, sizeof(double));
    for (int e = 0; e < nn; e++, out += len) {
	const double *M = own + G->m[G->id[q][e]].off;
	if (ordered) { memcpy(out, M, sizeof(double) * (size_t) len); continue; }
	xtx_len at = 0;
	for (xtx_len r = 0; r < len; r++) {
	    out[r] = M[at];
	    for (int d = 0; d < nd; d++) {
		at += stride[d];
		if (++idx[d] < nrc[d]) break;
		at -= (xtx_len) stride[d] * nrc[d];
		idx[d] = 0;
	    }
	}
    }
    return out - len * nn;
}

/* Up to this many dense columns, and without weights, the dot products of the
   variables in place beat dsyrk(), which first copies them (measured with two
   builds of OpenBLAS). */
#define DOT_COLS 32

/* Rows i0s .. i1 - 1 of the distinct moments, added to ws->acc[0], and of the
   dense part's product (its upper triangle), added to ws->Gd.  w (or NULL):
   the weights of these rows, w[0] that of row i0s.  ws->wN: G->nbuf scratch
   columns; ws->WB: the dense columns times the weights. */
/* GCC 15 inlines this loop into moment_batch at -O2, slowing the
   cross-product of 24 factors by about 50% on x86-64. */
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline))
#endif
static void sgram_rows(const sctx *S, const gplan *G, const double *w,
		       xtx_len i0s, xtx_len i1, mws *ws, packed_product *packed)
{
    const dpart *P = &ws->P;
    int qd = P->q, *Fx = ws->Fx;
    double *own = ws->acc[0], *WB = ws->WB;
    for (xtx_len i0 = i0s; i0 < i1; i0 += BLOCK) {
	int nb = (int) (i1 - i0 < BLOCK ? i1 - i0 : BLOCK);
	int lo = packed ? packed->from : 0;
	int hi = packed && packed->to < nb ? packed->to : nb;
	const double *wb = w ? w + (i0 - i0s) : NULL;
	/* the columns as they are, in place of a copy for the BLAS product */
	int dots = !w && !packed && !G->split && qd <= DOT_COLS;
	if (!lo && qd > 0) {
	    for (int t = 0; t < S->nt; t++) {
		int c = P->off[t];
		if (c < 0) continue;
		const sterm *T = &S->t[t];
		double *N = P->buf + (size_t) BLOCK * c;
		int inplace = dots && T->nn == 1 && !T->dummy;
		if (!inplace) numeric_products(T, S->n, i0, nb, BLOCK, N);
		for (int u = 0; u < T->ns; u++)
		    ws->d[c + u] = inplace ? T->num[0] + (xtx_len) u * S->n + i0 : N + (size_t) BLOCK * u;
	    }
	    if (w)
		for (int c = 0; c < qd; c++) {
		    const double *x = P->buf + (size_t) BLOCK * c;
		    double *o = WB + (size_t) BLOCK * c;
		    for (int r = 0; r < nb; r++) o[r] = wb[r] * x[r];
		}
	    const double *right = (w ? WB : P->buf) + (size_t) BLOCK * G->qa;
	    if (packed) {
		packed_product p = { P->buf, w || G->split ? right : NULL, ws->Gd, BLOCK, BLOCK, nb, lo, hi };
		*packed = p;
	    } else if (G->split) {
		if (G->qa && qd > G->qa)
		    xtx_dgemm("T", "N", G->qa, qd - G->qa, nb, 1.0, P->buf, BLOCK, right, BLOCK, 1.0, ws->Gd, G->qa);
	    } else if (w) {
		xtx_dgemm("T", "N", qd, qd, nb, 1.0, P->buf, BLOCK, WB, BLOCK, 1.0, ws->Gd, qd);
	    } else if (dots) {
		for (int c = 0; c < qd; c++)
		    for (int k = 0; k <= c; k++)
			ws->Gd[k + (size_t) qd * c] += xtx_ddot(nb, ws->d[k], 1, ws->d[c], 1);
	    } else {
		xtx_dsyrk("U", "T", qd, nb, 1.0, P->buf, BLOCK, 1.0, ws->Gd, qd);
	    }
	}
	if (!G->nm) {
	    if (packed && !qd) { packed_product p = { NULL, NULL, ws->Gd, BLOCK, BLOCK, 0, lo, hi }; *packed = p; }
	    continue;
	}
	for (int j = 0; j < G->ncol; j++) {
	    const gcol *C = &G->col[j];
	    const double *x = C->dense >= 0 ? ws->d[C->dense] :
		C->np == 1 ? C->x[0] + i0 : NULL;
	    if (C->buf >= 0) {
		double *o = ws->wN + (size_t) BLOCK * C->buf;
		if (!lo) {
		    const double *a = C->x[0] + i0, *b = C->x[1] + i0;
		    for (int r = 0; r < nb; r++) o[r] = a[r] * b[r];
		    for (int k = 2; k < C->np; k++) {
			const double *c = C->x[k] + i0;
			for (int r = 0; r < nb; r++) o[r] *= c[r];
		    }
		}
		x = o;
	    }
	    ws->x[j] = x;
	    ws->wx[j] = !w ? x : C->dense >= 0 ? WB + (size_t) BLOCK * C->dense :
		C->wbuf >= 0 ? ws->wN + (size_t) BLOCK * C->wbuf : NULL;
	    if (C->wbuf >= 0 && !lo) {
		double *o = ws->wN + (size_t) BLOCK * C->wbuf;
		for (int r = 0; r < nb; r++) o[r] = wb[r] * x[r];
	    }
	}
	for (int c = 0; c < G->ncell; c++) {
	    const gcell *C = &G->cell[c];
	    /* one factor: its codes as they are, from the shifted moments */
	    const int *F = C->code[0] + i0;
	    int shift = C->adj[0] - 1;
	    if (C->nf > 1) {
		const int *c1 = C->code[1] + i0;
		int s1 = C->stride[1], a1 = shift + (C->adj[1] - 1) * s1;
		for (int r = lo; r < hi; r++) Fx[r] = F[r] + a1 + c1[r] * s1;
		for (int f = 2; f < C->nf; f++) {
		    const int *cf = C->code[f] + i0;
		    int sf = C->stride[f], af = C->adj[f] - 1;
		    for (int r = lo; r < hi; r++) Fx[r] += (cf[r] + af) * sf;
		}
		F = Fx;
		shift = 0;
	    }
	    for (int i = C->from; i < C->to; i++) {
		const gmoment *m = &G->m[G->order[i]];
		double *M = own + m->off + shift;
		const double *a = m->a >= 0 ? ws->wx[m->a] : wb;
		const double *b = m->b >= 0 ? ws->x[m->b] : NULL;
		if (C->sorted) add_sorted(M, F, a, b, lo, hi);
		else if (b) for (int r = lo; r < hi; r++) M[F[r]] += a[r] * b[r];
		else if (a) for (int r = lo; r < hi; r++) M[F[r]] += a[r];
		else for (int r = lo; r < hi; r++) M[F[r]] += 1.0;
	    }
	}
	if (hi == nb) xtx_sums_add(&ws->sums, nb);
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

/* The moments by cell in two levels (xtx_sums).  by_term: one accumulator per
   term, of which those with one level are sums of the sums of blocks already. */
static void moment_sums(xtx_len n, mws *ws, int T, double work, int nacc, const xtx_len *len, int by_term)
{
    double **part = (double **) xtx_alloc(nacc > 0 ? nacc : 1, sizeof(double *));
    xtx_len *size = (xtx_len *) xtx_alloc(nacc > 0 ? nacc : 1, sizeof(xtx_len));
    for (int t = 0; t < T; t++) {
	int m = 0;
	for (int a = 0; a < nacc; a++) {
	    if (by_term && ws[t].P.off[a] != -1) continue;
	    part[m] = ws[t].acc[a];
	    size[m++] = len[a];
	}
	xtx_sums_init(&ws[t].sums, xtx_chunk_start(n, T, t + 1, BLOCK) - xtx_chunk_start(n, T, t, BLOCK),
		      work, m, part, size);
    }
}

/* ws[0].acc[a] += ws[t].acc[a], t = 1 .. T - 1 in order; the same for Gd. */
static void moment_combine(mws *ws, int T, int nacc, const xtx_len *len, xtx_len lg)
{
    for (int t = 0; t < T; t++) xtx_sums_end(&ws[t].sums);
    if (T == 1) return;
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
    const gplan *pairs;   /* NULL for X'Y */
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
        sgram_rows(job->S, job->pairs, job->values ? job->values + start : NULL, start, end, &job->ws[t], packed);
    else
        sxty_rows(job->S, job->values ? job->values + start : NULL, job->K, start, end, &job->ws[t], packed);
}

static void moment_reduce(const sctx *S, const gplan *pairs, const double *values, int K,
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
    moment_sums(S->n, ws, T, scalar, nacc, len, !pairs);
    /* Gram assembly only reads the upper triangle, even with weights.
       A rectangular transpose product needs every tile. */
    int split = pairs ? pairs->split : 0;
    reduce_products(S->n, T, work, split ? pairs->qa : q, split ? q - pairs->qa : pairs ? q : K,
                    pairs != NULL && !split, scalar, moment_batch, &job, &job.packed);
    moment_combine(ws, T, nacc, len, lg);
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

/* Terms with factors and a single column (two levels, a logical) as numeric
   columns of the dense part: k of them cost k (k + 1) / 2 passes by cell, and
   a BLAS product takes a small part of that. */
#define DUMMIES_MIN 4
static void add_dummies(sctx *S)
{
    int m = 0;
#define IS_DUMMY(T) ((T)->nf && (T)->count == 1 && (T)->ns == 1 && (T)->kc == 1 && (T)->nn <= 1 && (T)->L <= DUMMY_LEVELS)
    for (int t = 0; t < S->nt; t++) m += IS_DUMMY(&S->t[t]);
    if (m < DUMMIES_MIN) return;
    sterm *t = (sterm *) xtx_alloc(S->nt, sizeof(sterm));
    size_t sz = xtx_core_term_store(1);
    char *store = (char *) xtx_alloc(m, sz);
    for (int k = 0; k < S->nt; k++) {
	const sterm *T = &S->t[k];
	t[k] = *T;
	if (!IS_DUMMY(T)) continue;
	xtx_core_term_begin(&t[k], T->off, 1, 1, store);
	store += sz;
	/* (the address only tells the column from the others) */
	xtx_core_term_numeric(&t[k], 0, (const double *) (const void *) T, 1);
	xtx_core_term_end(&t[k]);
	t[k].dummy = T;
    }
#undef IS_DUMMY
    S->t = t;
}

/* A sum of X'WX over blocks of rows: its distinct moments (gram_plan()) in
   the work space of each worker, and what xtx_gram_sum_end() needs to
   assemble them. */
struct xtx_gram_sum {
    sctx S;
    gplan G;
    dpart P;           /* that of worker 0 */
    int weighted, T;
    mws *ws;
    double **buf;
    xtx_len lg;        /* doubles of the dense part's product */
};

static void gram_sum_init(xtx_gram_sum *q, const sctx *S, int weighted, int split)
{
    q->S = *S;
    if (!split) add_dummies(&q->S);
    S = &q->S;
    q->P = dense_part(S, NULL);
    q->G = gram_plan(S, &q->P, weighted, split);
    q->weighted = weighted;
    q->lg = split ? (xtx_len) q->G.qa * (q->P.q - q->G.qa) : (xtx_len) q->P.q * q->P.q;
    q->ws = NULL;
    q->buf = NULL;
}

double xtx_gram_sum_work(const xtx_gram_sum *q, double *acc)
{
    *acc = (double) (q->G.len + q->lg);
    return q->G.scalar + (double) q->P.q * (q->P.q + 1) + q->S.nt + 1.0;
}

static void gram_sum_workers(xtx_gram_sum *q, int T)
{
    const gplan *G = &q->G;
    int qd = q->P.q;
    mws *ws = (mws *) xtx_alloc(T, sizeof(mws));
    size_t ncol = G->ncol > 0 ? G->ncol : 1;
    for (int t = 0; t < T; t++) {
	mws *W = &ws[t];
	memset(W, 0, sizeof(mws));
	W->P = t ? dense_part(&q->S, NULL) : q->P;
	W->acc = (double **) xtx_alloc(1, sizeof(double *));
	W->x = (const double **) xtx_alloc(2 * ncol + (size_t) qd, sizeof(double *));
	W->wx = W->x + ncol;
	W->d = W->wx + ncol;
	W->Fx = (int *) xtx_alloc(BLOCK, sizeof(int));
	if (G->nbuf) W->wN = (double *) xtx_alloc((size_t) BLOCK * G->nbuf, sizeof(double));
	if (q->weighted && qd > 0) {
	    W->WB = (double *) xtx_alloc((size_t) BLOCK * qd, sizeof(double));
	}
    }
    double *own = (double *) xtx_alloc(G->len > 0 ? (size_t) G->len : 1, sizeof(double));
    xtx_clear_output(own, G->len);
    ws[0].acc[0] = own;
    if (q->lg > 0) {
	ws[0].Gd = (double *) xtx_alloc((size_t) q->lg, sizeof(double));
	memset(ws[0].Gd, 0, sizeof(double) * (size_t) q->lg);
    }
    q->ws = ws;
    q->T = T;
}

/* The moments of worker 0, contracted pair by pair into Gout (p x p; for two
   designs, whose offsets are their own, pa x pb). */
static void gram_sum_assemble(const xtx_gram_sum *q, xtx_len pa, xtx_len pb, double *Gout)
{
    const sctx *S = &q->S;
    const dpart *P = &q->P;
    const double *own = q->ws[0].acc[0], *Gd = q->ws[0].Gd;
    int qd = P->q;
    int split = q->G.split, qa = split ? q->G.qa : 0, ldd = split ? qa : qd;
    xtx_clear_output(Gout, pa * pb);
    double cwork = 0;
    for (int t = 0, i = 0; t < S->nt; t++)
	for (int s = 0; s <= t; s++, i++) {
	    if (!in_plan(split, s, t)) continue;
	    void *mark = xtx_mark();
	    const sterm *A = &S->t[s], *B = &S->t[t];
	    int nx = 0, xpos[SMAXC], xstr[SMAXC], ns = A->ns;
	    if (s < t) xtx_core_extra_factors(A, B, &nx, xpos, xstr);
	    const double *M;
	    if (P->off[s] >= 0 && P->off[t] >= 0) {
		double *buf = (double *) xtx_alloc((size_t) ns * B->ns, sizeof(double));
		M = buf;
		for (int u = 0; u < ns; u++)
		    for (int v = 0; v < B->ns; v++) {
			int j = P->off[s] + u, k = P->off[t] + v - qa;
			buf[u + (xtx_len) ns * v] = split || j <= k ? Gd[j + (size_t) ldd * k] : Gd[k + (size_t) ldd * j];
		    }
	    } else {
		M = pair_moments(&q->G, own, A, B, i, nx, xpos);
	    }
	    gram_block(A, B, s == t, !split && s != t, M, nx, xpos, Gout, (int) pa, &cwork);
	    xtx_release(mark);
	}
}

/* X'WX (p x p), from its distinct moments (gram_plan()), read by pair of
   terms (s <= t: pair_moments()) and assembled by gram_block() from arrays: s < t:
   [Ls, Lx, ns, nt] sums of w N_s[u] N_t[v] by cell of the union of the two
   terms' factors, with Lx the combined levels of the factors of t that s
   does not have (xtx_core_extra_factors(); the levels of the factors they share
   agree within a row, so only these cells can be non-zero); s == t:
   [Ls, ns, ns].  On several threads, fixed chunks of rows (whole blocks)
   with their own moments, added in order (see xtx_reduce_threads()).  With
   Y (or NULL), that of [X Y] (add_columns()). */
void xtx_core_struct_gram(const sctx *S0, const double *w, const double *Y, int K,
			  int nthreads, double *Gout)
{
    sctx S = *S0;
    if (Y && K > 0) add_columns(&S, Y, K);
    xtx_gram_sum q;
    gram_sum_init(&q, &S, w != NULL, 0);
    double acc, work = xtx_gram_sum_work(&q, &acc);
    int T = nthreads > 1 ? xtx_reduce_threads(nthreads, S.n, (double) S.n * work, acc) : 1;
    gram_sum_workers(&q, T);
    moment_reduce(&q.S, &q.G, w, 0, q.ws, T, work, 1, &q.G.len, q.lg);
    gram_sum_assemble(&q, S.p, S.p, Gout);
}

/* Are two designs the same arrays, term by term? */
static int same_design(const sctx *A, const sctx *B)
{
    if (A->n != B->n || A->p != B->p || A->nt != B->nt) return 0;
    for (int t = 0; t < A->nt; t++) {
	const sterm *a = &A->t[t], *b = &B->t[t];
	if (a->off != b->off || a->count != b->count || a->nf != b->nf || a->nn != b->nn) return 0;
	for (int f = 0; f < a->nf; f++)
	    if (a->code[f] != b->code[f] || a->adj[f] != b->adj[f] || a->nrc[f] != b->nrc[f] ||
		a->fnc[f] != b->fnc[f] || a->cm[f] != b->cm[f] || a->cmap[f] != b->cmap[f] ||
		a->fstride[f] != b->fstride[f]) return 0;   /* (x:f and f:x order their columns apart) */
	for (int k = 0; k < a->nn; k++)
	    if (a->num[k] != b->num[k] || a->nnc[k] != b->nnc[k] || a->nstride[k] != b->nstride[k]) return 0;
    }
    return 1;
}

/* The tables of the sums may hold this many doubles per row: the rows of two
   factors of many levels fill few of the cells, and the row entries take the
   time of the rows alone. Small tables cost nothing. */
#define CROSS_CELLS_PER_ROW 16.0
#define CROSS_CELLS_SMALL 4096.0

int xtx_core_cross(const sctx *A, const sctx *B, const double *w, double cap, int nthreads, double *out)
{
    if (A->n != B->n) xtx_error("non-conformable arguments");
    if (w && !xtx_core_safe_product(w, A->n)) return 0;
    if (same_design(A, B)) { xtx_core_struct_gram(A, w, NULL, 0, nthreads, out); return 1; }
    int na = A->nt, nt = na + B->nt, next = 0;
    if (!na || !B->nt || !A->n) { xtx_zero(out, (xtx_len) A->p * B->p); return 1; }
    /* the terms of A, then those of B: a factor is the same on both sides
       when its codes are the same array, one of B for one of A: two factors
       of one design may have the same codes */
    sctx S = *A;
    S.p = A->p + B->p;
    S.nt = nt;
    S.t = (sterm *) xtx_alloc(nt, sizeof(sterm));
    memcpy(S.t, A->t, sizeof(sterm) * (size_t) na);
    for (int s = 0; s < na; s++)
	for (int f = 0; f < A->t[s].nf; f++) if (A->t[s].fvar[f] >= next) next = A->t[s].fvar[f] + 1;
    int nb = 0, seen = 0;
    for (int t = 0; t < B->nt; t++) nb += B->t[t].nf;
    int *from = (int *) xtx_alloc(2 * (size_t) nb + 1, sizeof(int)), *to = from + nb;
    for (int t = na; t < nt; t++) {
	sterm *T = &S.t[t];
	*T = B->t[t - na];
	int *var = (int *) xtx_alloc(T->nf > 0 ? T->nf : 1, sizeof(int));
	for (int f = 0; f < T->nf; f++) {
	    int k = 0;
	    while (k < seen && from[k] != T->fvar[f]) k++;
	    if (k == seen) {
		from[k] = T->fvar[f];
		to[k] = next + T->fvar[f];
		for (int s = 0; s < na && to[k] >= next; s++)
		    for (int g = 0; g < A->t[s].nf && to[k] >= next; g++) {
			int v = A->t[s].fvar[g], j = 0;
			if (A->t[s].code[g] != T->code[f] || A->t[s].nrc[g] != T->nrc[f] || A->t[s].adj[g] != T->adj[f]) continue;
			while (j < k && to[j] != v) j++;
			if (j == k) to[k] = v;
		    }
		seen++;
	    }
	    var[f] = to[k];
	}
	T->fvar = var;
    }
    double size = 0.0;
    for (int s = 0; s < na; s++)
	for (int t = na; t < nt; t++) {
	    int nx, pos[SMAXC], stride[SMAXC];
	    double Lx = xtx_core_extra_factors(&S.t[s], &S.t[t], &nx, pos, stride);
	    size += (double) S.t[s].L * Lx * S.t[s].ns * S.t[t].ns;
	}
    if (size > cap || (size > CROSS_CELLS_SMALL && size > CROSS_CELLS_PER_ROW * (double) A->n)) return 0;
    xtx_gram_sum q;
    gram_sum_init(&q, &S, w != NULL, na);
    double acc, work = xtx_gram_sum_work(&q, &acc);
    int T = nthreads > 1 ? xtx_reduce_threads(nthreads, S.n, (double) S.n * work, acc) : 1;
    gram_sum_workers(&q, T);
    moment_reduce(&S, &q.G, w, 0, q.ws, T, work, 1, &q.G.len, q.lg);
    gram_sum_assemble(&q, A->p, B->p, out);
    return 1;
}

/* The same product, its blocks of rows visited by the caller (tiles.c),
   which computes their weights on the way. */
xtx_gram_sum *xtx_gram_sum_new(const sctx *S)
{
    xtx_gram_sum *q = (xtx_gram_sum *) xtx_alloc(1, sizeof(xtx_gram_sum));
    gram_sum_init(q, S, 1, 0);
    return q;
}

void xtx_gram_sum_begin(xtx_gram_sum *q, int T)
{
    gram_sum_workers(q, T);
    q->buf = moment_buffers(q->ws, T, 1, &q->G.len, q->lg);
    moment_sums(q->S.n, q->ws, T, q->G.scalar, 1, &q->G.len, 0);
}

void xtx_gram_sum_rows(xtx_gram_sum *q, int t, xtx_len from, xtx_len to, const double *w, int first)
{
    if (first && t > 0) xtx_zero(q->buf[t], q->G.len + q->lg);
    if (from >= to) return;
    /* With several workers the caller has the BLAS on one thread. One worker
       comes here from the calling thread, a block at a time: the BLAS would
       start all of its threads for each. */
    int blas = q->T == 1 ? xtx_blas_begin() : 0;
    sgram_rows(&q->S, &q->G, w, from, to, &q->ws[t], NULL);
    if (q->T == 1) xtx_blas_end(blas);
}

void xtx_gram_sum_end(xtx_gram_sum *q, double *G)
{
    moment_combine(q->ws, q->T, 1, &q->G.len, q->lg);
    gram_sum_assemble(q, q->S.p, q->S.p, G);
}

/* One block of the contraction, for the host assembling moments itself:
   gram_block() (see there). */
void xtx_core_gram_block(const sterm *A, const sterm *B, int same, const double *M,
			 int nx, const int *xpos, double *G, int p)
{
    double work = 0;
    gram_block(A, B, same, !same, M, nx, xpos, G, p, &work);
    if (xtx_check_interrupt) xtx_check_interrupt();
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
static double block_dot(const double *x, const double *y, int nb)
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

/* A single factor, alone or times one numeric column: its codes and values
   are in the input (as simple_factor() in gsum.c). */
static inline int simple_term(const sterm *t)
{
    return t->nf == 1 && t->ns == 1 && (t->nn == 0 || (t->nn == 1 && t->nnc[0] == 1));
}

/* m[k] += x y[k] (x NULL: 1), k < K */
#define XTY_ROWS 64
static inline void add_scaled(double *m, const double *y, const double *x, int K)
{
    int k = 0;
#ifdef __SSE2__
    if (x) {
	__m128d v = _mm_set1_pd(*x);
	for (; k + 2 <= K; k += 2)
	    _mm_storeu_pd(m + k, _mm_add_pd(_mm_loadu_pd(m + k), _mm_mul_pd(v, _mm_loadu_pd(y + k))));
    } else {
	for (; k + 2 <= K; k += 2)
	    _mm_storeu_pd(m + k, _mm_add_pd(_mm_loadu_pd(m + k), _mm_loadu_pd(y + k)));
    }
#endif
    for (; k < K; k++) m[k] += x ? *x * y[k] : y[k];
}

/* Does term t go through its block?  Not the terms summed in place, nor a
   single factor, read from the input. */
static inline int has_block(const sctx *S, const dpart *P, int t)
{
    return P->off[t] >= 0 || (P->off[t] == -1 && !simple_term(&S->t[t]));
}

/* Rows i0 .. i1 - 1 (i0 a multiple of BLOCK) of the moments of X'Y, added
   to ws->acc and ws->Gd (the dense part, qd x K).  Y (n x K) starts at row i0.  Y NULL: one column of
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
	int ns = T->ns;
	if (!Y) {
	    for (xtx_len i0 = i0s; i0 < i1; i0 += BLOCK) {
		int nb = (int) (i1 - i0 < BLOCK ? i1 - i0 : BLOCK);
		M[0] += T->nn ? block_dot(NULL, T->num[0] + i0, nb) : (double) nb;
	    }
	    continue;
	}
	for (int k = k0; k < k1; k++) for (int u = 0; u < ns; u++) {
	    const double *y = Y + (xtx_len) k * S->n, *x = T->nn ? T->num[0] + (xtx_len) u * S->n : NULL;
	    for (xtx_len i0 = i0s; i0 < i1; i0 += BLOCK) {
		int nb = (int) (i1 - i0 < BLOCK ? i1 - i0 : BLOCK);
		M[u + (xtx_len) ns * k] += block_dot(x ? x + i0 : NULL, y + (i0 - i0s), nb);
	    }
	}
    }
    for (xtx_len i0 = i0s; i0 < i1; i0 += BLOCK) {
	int nb = (int) (i1 - i0 < BLOCK ? i1 - i0 : BLOCK);
	int hi = packed && packed->to < nb ? packed->to : nb;
	const double *Yb = Y ? Y + (i0 - i0s) : NULL;
        if (!lo && !ws->filled) for (int t = 0; t < S->nt; t++)
	    if (has_block(S, P, t)) term_block(&S->t[t], S->n, i0, nb, Bk[t].F, Bk[t].N);
	if (!lo && qd > 0) {
	    double one = 1.0;
	    int ldy = Y ? (int) S->n : BLOCK, ld = BLOCK;
	    const double *y = Y ? Yb : ws->ones;
	    if (packed) {
		packed_product p = { P->buf, y, ws->Gd, ld, ldy, nb, lo, hi };
		*packed = p;
	    } else {
		xtx_dgemm("T", "N", qd, K, nb, one, P->buf, ld, y, ldy, one, ws->Gd, qd);
	    }
	}
	int packed_y = 0;
	for (int t = 0; t < S->nt; t++) {
	    if (P->off[t] != -1) continue; /* dense part: BLAS; in place: above */
	    const sterm *T = &S->t[t];
	    int ns = T->ns, L = T->L, simple = simple_term(T), shift = simple ? T->adj[0] - 1 : 0;
	    const int *F = simple ? T->code[0] + i0 : Bk[t].F;
	    const double *N = simple ? (T->nn ? T->num[0] + i0 : NULL) : Bk[t].N;
	    if (K == 1 && L > 1 && simple) {
		const double *y = Y ? Yb : ws->ones;
		double *M = ws->acc[t] + shift;
		if (ws->sorted[t]) add_sorted(M, F, y, N, lo, hi);
		else if (N) for (int r = lo; r < hi; r++) M[F[r]] += N[r] * y[r];
		else for (int r = lo; r < hi; r++) M[F[r]] += y[r];
		continue;
	    }
	    if (K > 1) {
		/* ws->acc[t] is [K, L, ns]: a row updates the K sums of its cell together */
		for (int r0 = lo; r0 < hi; r0 += XTY_ROWS) {
		    int m = hi - r0 < XTY_ROWS ? hi - r0 : XTY_ROWS;
		    double *z = ws->yt + (size_t) (r0 - lo) * K;
		    if (!packed_y) {
			for (int k = 0; k < K; k++) {
			    const double *y = Yb + r0 + (xtx_len) k * S->n;
			    for (int r = 0; r < m; r++) z[(size_t) r * K + k] = y[r];
			}
		    }
		    for (int u = 0; u < ns; u++) {
			double *M = ws->acc[t] + (xtx_len) K * L * u;
			const double *x = T->nn ? N + (size_t) u * BLOCK + r0 : NULL;
			for (int r = 0; r < m; r++) add_scaled(M + (xtx_len) K * (F[r0 + r] + shift), z + (size_t) r * K, x ? x + r : NULL, K);
		    }
		}
		packed_y = 1;
		continue;
	    }
	    for (int k = 0; k < K; k++) {
		const double *y = Y ? Yb + (xtx_len) k * S->n : ws->ones;
		for (int u = 0; u < ns; u++) {
		    double *M = ws->acc[t] + (xtx_len) L * (u + (xtx_len) ns * k);
		    if (L == 1) {
			double sum = 0.0;
			for (int r = lo; r < hi; r++) sum += N[(size_t) u * BLOCK + r] * y[r];
			M[0] += sum;
		    } else if (ws->sorted[t]) add_sorted(M, F, y, N + (size_t) u * BLOCK, lo, hi);
		    else {
			for (int r = lo; r < hi; r++) M[F[r]] += N[(size_t) u * BLOCK + r] * y[r];
		    }
		}
	    }
	}
	if (hi == nb) xtx_sums_add(&ws->sums, nb);
    }
}

/* The moments of the terms of the dense part, from its product. */
static void dense_moments(const sctx *S, const mws *ws, int K)
{
    const dpart *P = &ws->P;
    for (int t = 0; t < S->nt; t++) {
	if (P->off[t] < 0) continue;
	int ns = S->t[t].ns;
	for (int k = 0; k < K; k++)
	    for (int u = 0; u < ns; u++)
		ws->acc[t][u + (xtx_len) ns * k] = ws->Gd[P->off[t] + u + (size_t) P->q * k];
    }
}

/* Moments for X'Y (Y n x K): per term, [L, ns, K] sums of N[u] Y[, k]
   by level; Y NULL: a column of ones (column sums).  On several threads,
   as xtx_core_struct_gram(). */
void xtx_core_struct_xty(const sctx *S, const double *Y, int K, int nthreads, double **acc0)
{
    double *ones = NULL;
    if (!Y) {
	K = 1;
	size_t m = S->n < BLOCK ? (size_t) S->n + 1 : BLOCK;
	ones = (double *) xtx_alloc(m, sizeof(double));
	for (size_t r = 0; r < m; r++) ones[r] = 1.0;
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
    const int *sorted = sorted_terms(S);
    mws *ws = (mws *) xtx_alloc(T, sizeof(mws));
    for (int t = 0; t < T; t++) {
	alloc_mws(&ws[t], S, S->nt, inplace);
	ws[t].ones = ones;
	ws[t].sorted = sorted;
    }
    int flip = 0;  /* several responses: the K sums of a cell side by side, [K, L, ns] */
    for (int a = 0; a < S->nt; a++) {
	ws[0].acc[a] = acc0[a];
	if (K > 1 && ws[0].P.off[a] == -1) {
	    ws[0].acc[a] = (double *) xtx_alloc((size_t) len[a], sizeof(double));
	    xtx_clear_output(ws[0].acc[a], len[a]);
	    flip = 1;
	}
    }
    size_t rows = S->n < BLOCK ? (size_t) S->n : BLOCK;
    for (int t = 0; t < T && flip; t++) ws[t].yt = (double *) xtx_alloc(rows * K, sizeof(double));
    if (qd > 0) {
	ws[0].Gd = (double *) xtx_alloc((size_t) lg, sizeof(double));
	memset(ws[0].Gd, 0, sizeof(double) * (size_t) lg);
    }
    moment_reduce(S, NULL, Y, K, ws, T, work, S->nt, len, lg);
    double **acc = ws[0].acc;
    for (int a = 0; a < S->nt && flip; a++) {
	if (acc[a] == acc0[a]) continue;
	xtx_len cells = (xtx_len) S->t[a].L * S->t[a].ns;
	for (xtx_len c = 0; c < cells; c++)
	    for (int k = 0; k < K; k++) acc0[a][c + cells * k] = acc[a][k + (xtx_len) K * c];
    }
    dense_moments(S, &ws[0], K);
}

/* X B from per-term tables P_t [L, ns, K] (P_t = C_t B_t, built in R):
   row i, column k is sum over t, u of N_t(i)[u] P_t[F_t(i), u, k].  Rows
   are computed in blocks of BLOCK rows, each the same on any number of
   threads. */
/* Rows i0 .. i1 - 1 of the in-place terms of X B, one column of B: o (its
   first row is i0) += sum over a of c[a] x_a[r] (x_a NULL: the intercept, c[a]).  Four columns
   at a time, so that each column is read as one stream and o stays in
   cache. */
static void mult_inplace(const double *const *x, const double *c, int m, double *o,
			 xtx_len i0, xtx_len i1)
{
    int a = 0;
    xtx_len n = i1 - i0;
    /* the intercept first (at most one) */
    for (int b = 0; b < m; b++)
	if (!x[b]) { double cb = c[b]; for (xtx_len r = 0; r < n; r++) o[r] += cb; }
    const double *g[4];
    double k[4];
    int ng = 0;
    for (a = 0; a < m; a++) {
	if (!x[a]) continue;
	g[ng] = x[a] + i0;
	k[ng++] = c[a];
	if (ng == 4) {
	    const double *x0 = g[0], *x1 = g[1], *x2 = g[2], *x3 = g[3];
	    double c0 = k[0], c1 = k[1], c2 = k[2], c3 = k[3];
	    for (xtx_len r = 0; r < n; r++)
		o[r] += ((c0 * x0[r] + c1 * x1[r]) + c2 * x2[r]) + c3 * x3[r];
	    ng = 0;
	}
    }
    for (int b = 0; b < ng; b++) {
	const double *xb = g[b];
	double cb = k[b];
	for (xtx_len r = 0; r < n; r++) o[r] += cb * xb[r];
    }
}

/* The other terms of X B for the nb <= BLOCK rows from i0, added to o (its
   first row is i0): the dense part by the BLAS (Pd: its tables, qd x K),
   then the terms with levels.  Bk keeps the blocks of these rows. */
static void mult_rows(const sctx *S, const dpart *P, const tblock *Bk, const double *const *ptab,
		      const double *Pd, int K, xtx_len i0, int nb, double *o, xtx_len ldo)
{
    for (int t = 0; t < S->nt; t++)
	if (has_block(S, P, t)) term_block(&S->t[t], S->n, i0, nb, Bk[t].F, Bk[t].N);
    if (P->q > 0) xtx_dgemm("N", "N", nb, K, P->q, 1.0, P->buf, BLOCK, Pd, P->q, 1.0, o, (int) ldo);
    for (int t = 0; t < S->nt; t++) {
	if (P->off[t] != -1) continue; /* dense part: BLAS; in place: mult_inplace() */
	const sterm *T = &S->t[t];
	int ns = T->ns, L = T->L, simple = simple_term(T), shift = simple ? T->adj[0] - 1 : 0;
	const int *F = simple ? T->code[0] + i0 : Bk[t].F;
	const double *N = simple ? (T->nn ? T->num[0] + i0 : NULL) : Bk[t].N;
	for (int k = 0; k < K; k++) {
	    double *ok = o + (xtx_len) k * ldo;
	    for (int u = 0; u < ns; u++) {
		const double *pu = ptab[t] + (xtx_len) L * (u + (xtx_len) ns * k), *x = N ? N + (size_t) u * BLOCK : NULL;
		if (L == 1) {
		    double c = pu[0];
		    for (int r = 0; r < nb; r++) ok[r] += x[r] * c;
		} else if (x) {
		    for (int r = 0; r < nb; r++) ok[r] += x[r] * pu[F[r] + shift];
		} else {
		    for (int r = 0; r < nb; r++) ok[r] += pu[F[r] + shift];
		}
	    }
	}
    }
}

/* The tables of the dense part's terms, stacked: qd x K. */
static double *dense_tables(const sctx *S, const dpart *P, const double *const *ptab, int K)
{
    if (P->q <= 0) return NULL;
    double *Pd = (double *) xtx_alloc((size_t) P->q * K, sizeof(double));
    for (int t = 0; t < S->nt; t++) {
	if (P->off[t] < 0) continue;
	int ns = S->t[t].ns;
	for (int k = 0; k < K; k++)
	    for (int u = 0; u < ns; u++)
		Pd[P->off[t] + u + (size_t) P->q * k] = ptab[t][u + (xtx_len) ns * k];
    }
    return Pd;
}

/* The columns of the terms to add in place (NULL: the intercept) in xs, and
   their coefficients in cs, one column after the other for each of the K. */
static void inplace_columns(const sctx *S, const int *inplace, const double *const *ptab, int K,
			    const double **xs, double *cs)
{
    int nc = 0;
    for (int k = 0; k < K; k++) {
	nc = 0;
	for (int t = 0; t < S->nt; t++) {
	    const sterm *T = &S->t[t];
	    if (inplace[t]) for (int u = 0; u < T->ns; u++, nc++) {
		xs[nc] = T->nn ? T->num[0] + (xtx_len) u * S->n : NULL;
		*cs++ = ptab[t][u + (xtx_len) T->ns * k];
	    }
	}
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
    int *inplace = (int *) xtx_alloc(nta, sizeof(int)), nip = 0;
    for (int t = 0; t < S.nt; t++) nip += inplace[t] = xty_inplace(&S.t[t]);
    dpart *DP = (dpart *) xtx_alloc(nthreads, sizeof(dpart));
    tblock **Bk = (tblock **) xtx_alloc(nthreads, sizeof(tblock *));
    for (int t = 0; t < nthreads; t++) {
	DP[t] = dense_part(&S, inplace);
	Bk[t] = alloc_blocks(&S, &DP[t]);
    }
    double *Pd = dense_tables(&S, &DP[0], ptab, K);
    const double **xs = (const double **) xtx_alloc(nip > 0 ? nip : 1, sizeof(double *));
    double *cs = (double *) xtx_alloc(nip > 0 ? (size_t) nip * K : 1, sizeof(double));
    inplace_columns(&S, inplace, ptab, K, xs, cs);
    xtx_len b;
    int blas = nthreads > 1 ? xtx_blas_begin() : 0;
#ifdef _OPENMP
#pragma omp parallel for if(nthreads > 1) num_threads(nthreads) schedule(static)
#endif
    for (b = 0; b < nblocks; b++) {
	int th = xtx_thread_id();
	xtx_len i0 = b * BLOCK;
	int nb = (int) (S.n - i0 < BLOCK ? S.n - i0 : BLOCK);
	for (int k = 0; k < K && nip > 0; k++)
	    mult_inplace(xs, cs + (size_t) nip * k, nip, o + i0 + (xtx_len) k * S.n, i0, i0 + nb);
	mult_rows(&S, &DP[th], Bk[th], ptab, Pd, K, i0, nb, o + i0, S.n);
    }
    if (nthreads > 1) xtx_blas_end(blas);
}

/* X b and X'g for blocks of rows that the caller visits (tiles.c): the
   kernels of xtx_core_struct_mult() and xtx_core_struct_xty(). */
struct xtx_row_pass {
    const sctx *S;
    const double **P;     /* the coefficients by term and level */
    double *Pd;
    int *inplace, nip;
    const double **xs;
    double *cs;
    int T;
    xtx_len *len, lg;     /* doubles of each term's moments, and of the dense part's */
    mws *ws;
    double **buf;
};

xtx_row_pass *xtx_row_pass_new(const sctx *S, const double *b)
{
    int nta = S->nt > 0 ? S->nt : 1;
    xtx_row_pass *q = (xtx_row_pass *) xtx_alloc(1, sizeof(xtx_row_pass));
    memset(q, 0, sizeof(xtx_row_pass));
    q->S = S;
    q->P = (const double **) xtx_alloc(nta, sizeof(double *));
    q->inplace = (int *) xtx_alloc(nta, sizeof(int));
    q->len = (xtx_len *) xtx_alloc(nta, sizeof(xtx_len));
    for (int t = 0; t < S->nt; t++) {
	const sterm *T = &S->t[t];
	q->P[t] = xtx_core_mult_term(T, b, 1, S->p);
	q->len[t] = (xtx_len) T->L * T->ns;
	/* all the columns of a numeric variable: with one vector on the other
	   side, the BLAS does not make up for the copy of their block */
	if ((q->inplace[t] = T->nf == 0 && T->nn <= 1)) q->nip += T->ns;
    }
    q->xs = (const double **) xtx_alloc(q->nip > 0 ? q->nip : 1, sizeof(double *));
    q->cs = (double *) xtx_alloc(q->nip > 0 ? q->nip : 1, sizeof(double));
    inplace_columns(S, q->inplace, q->P, 1, q->xs, q->cs);
    q->lg = dense_count(S, q->inplace);
    return q;
}

double xtx_row_pass_work(const xtx_row_pass *q, double *acc)
{
    double work = 1.0;
    for (int t = 0; t < q->S->nt; t++) work += 4.0 * q->S->t[t].ns + 4.0;
    *acc = (double) moment_total(q->S->nt, q->len, q->lg);
    return work;
}

void xtx_row_pass_begin(xtx_row_pass *q, int T)
{
    const sctx *S = q->S;
    q->T = T;
    q->ws = (mws *) xtx_alloc(T, sizeof(mws));
    const int *sorted = sorted_terms(S);
    for (int t = 0; t < T; t++) {
	alloc_mws(&q->ws[t], S, S->nt, q->inplace);
	q->ws[t].sorted = sorted;
    }
    q->Pd = dense_tables(S, &q->ws[0].P, q->P, 1);
    /* the moments of worker 0, the dense part's product last */
    xtx_len total = moment_total(S->nt, q->len, q->lg);
    double *own = (double *) xtx_alloc(total > 0 ? (size_t) total : 1, sizeof(double));
    xtx_zero(own, total);
    for (int t = 0; t < S->nt; own += q->len[t++]) q->ws[0].acc[t] = own;
    if (q->lg) q->ws[0].Gd = own;
    q->buf = T > 1 ? moment_buffers(q->ws, T, S->nt, q->len, q->lg) : NULL;
    moment_sums(S->n, q->ws, T, S->nt, S->nt, q->len, 1);
}

void xtx_row_pass_mult(xtx_row_pass *q, int t, xtx_len from, int m, double *e)
{
    mws *ws = &q->ws[t];
    xtx_zero(e, m);
    mult_inplace(q->xs, q->cs, q->nip, e, from, from + m);
    int blas = q->T == 1 && q->lg ? xtx_blas_begin() : 0;
    mult_rows(q->S, &ws->P, ws->Bk, q->P, q->Pd, 1, from, m, e, m);
    if (q->T == 1 && q->lg) xtx_blas_end(blas);
}

/* (after xtx_row_pass_mult() for the same rows, whose blocks it reads) */
void xtx_row_pass_xty(xtx_row_pass *q, int t, xtx_len from, int m, const double *g)
{
    q->ws[t].filled = 1;
    int blas = q->T == 1 && q->lg ? xtx_blas_begin() : 0;
    sxty_rows(q->S, g, 1, from, from + m, &q->ws[t], NULL);
    if (q->T == 1 && q->lg) xtx_blas_end(blas);
}

void xtx_row_pass_clear(xtx_row_pass *q, int t)
{
    if (t > 0) xtx_zero(q->buf[t], moment_total(q->S->nt, q->len, q->lg));
}

void xtx_row_pass_end(xtx_row_pass *q, double *g)
{
    const sctx *S = q->S;
    moment_combine(q->ws, q->T, S->nt, q->len, q->lg);
    dense_moments(S, &q->ws[0], 1);
    xtx_zero(g, S->p);
    for (int t = 0; t < S->nt; t++) xtx_core_xty_term(&S->t[t], q->ws[0].acc[t], 1, S->p, g);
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
void xtx_core_struct_predict(const sctx *Sp, const double *Sdd_in, const double *const *atab_in,
			  const double *const *stab_in, int np, const int *pr,
			  const double *const *ptab, int nthreads_req, double *o,
                          const double *const *coef, double *xb)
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
    int blas = xtx_blas_begin();
#ifdef _OPENMP
#pragma omp parallel for if(nthreads > 1) num_threads(nthreads) schedule(static)
#endif
    for (b = 0; b < nblocks; b++) {
	int th = xtx_thread_id();
	tblock *Bt = Bk[th];
	const dpart *Dt = &DP[th];
	xtx_len i0 = b * BLOCK;
	int nb = (int) (S.n - i0 < BLOCK ? S.n - i0 : BLOCK);
	double *ob = o + i0;
	for (int r = 0; r < nb; r++) ob[r] = 0.0;
	for (int t = 0; t < S.nt; t++) term_block(&S.t[t], S.n, i0, nb, Bt[t].F, Bt[t].N);
	/* Reuse the same numeric products and factor indices in model
           order, including interactions, before applying the triangle. */
        if (xb) {
            double *pred = xb + i0;
            for (int r = 0; r < nb; r++) pred[r] = 0;
            for (int t = 0; t < S.nt; t++) {
                const sterm *T = S.t+t;
                for (int u = 0; u < T->ns; u++) {
                    const double *val = Bt[t].N + (size_t)u*BLOCK;
                    const double *c = coef[t] + (xtx_len)u*T->L;
                    if (T->L == 1) {
                        for (int r = 0; r < nb; r++) pred[r] += val[r]*c[0];
                    } else {
                        const int *F = Bt[t].F;
                        for (int r = 0; r < nb; r++) pred[r] += val[r]*c[F[r]];
                    }
                }
            }
        }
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
	       zeros), and the BLAS is asked for one thread: a multithreaded
	       BLAS splits a product according to its shape. The result is
	       then the same for any number of threads of xtx. */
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
    xtx_blas_end(blas);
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

void xtx_core_kron_mode(const double *X, xtx_len R, int l, const double *A, int ka, double *o)
{
    double *x = (double *) xtx_alloc(R > 0 ? R : 1, sizeof(double));
    int *ia = (int *) xtx_alloc(ka > 0 ? ka : 1, sizeof(int)), ib[1];
    double work = 0;
    kron_mode(X, R, l, A, ka, NULL, 1, o, x, ia, ib, &work);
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

/* Rows i0 .. i0 + nb - 1 of column `col` (within the term, the first
   component's column fastest) of term T into x: the product of the
   components' values.  With `split`, the components of one column are
   multiplied in `single` (nb doubles) and x by it at the end.  tab: room for
   a column of an index map. */
static void fill_column(const sterm *T, xtx_len n, int split, double na, int col, xtx_len i0, int nb,
			double *tab, double *single, double *x)
{
    int first[2] = {1, 1};
    for (int c = 0; c < T->nf + T->nn; c++) {
	int j = T->cidx[c], width = T->ckind[c] ? T->nnc[j] : T->fnc[j], k = col % width;
	double *o = split && width == 1 ? single : x;
	int f = first[o == x], r;
	first[o == x] = 0;
	col /= width;
	if (T->ckind[c]) {
	    if (T->inum[j]) {
		const int *a = T->inum[j] + n * k + i0;
		if (f) {
		    FILL_UNROLL
		    for (r = 0; r < nb; r++) o[r] = a[r] == INT_MIN ? na : (double) a[r];
		} else {
		    FILL_UNROLL
		    for (r = 0; r < nb; r++) o[r] = (a[r] == INT_MIN ? na : (double) a[r]) * o[r];
		}
		continue;
	    }
	    const double *v = T->num[j] + n * k + i0;
	    if (f) memcpy(o, v, sizeof(double) * (size_t) nb);
	    else for (r = 0; r < nb; r++) o[r] = v[r] * o[r];
	    continue;
	}
	const int *code = T->code[j] + i0, *map = T->cmap[j];
	const double *v = T->cm[j] ? T->cm[j] + (xtx_len) T->nrc[j] * k : tab;
	unsigned nl = (unsigned) T->nrc[j], lo = 1u - (unsigned) T->adj[j];
	if (!T->cm[j] && nl > (unsigned) nb) {   /* (a table would cost more than the rows) */
	    for (r = 0; r < nb; r++) {
		unsigned a = (unsigned) code[r] - lo;
		double e = a < nl && map[a] == k ? 1.0 : 0.0;
		o[r] = a >= nl ? na : f ? e : e * o[r];
	    }
	    continue;
	}
	if (!T->cm[j]) for (unsigned a = 0; a < nl; a++) tab[a] = map[a] == k ? 1.0 : 0.0;
	if (f) {
	    FILL_UNROLL
	    for (r = 0; r < nb; r++) {
		unsigned a = (unsigned) code[r] - lo;
		o[r] = a < nl ? v[a] : na;
	    }
	} else {
	    FILL_UNROLL
	    for (r = 0; r < nb; r++) {
		unsigned a = (unsigned) code[r] - lo;
		o[r] = a < nl ? v[a] * o[r] : na;
	    }
	}
    }
    if (split) for (int r = 0; r < nb; r++) x[r] *= single[r];
}

/* Columns from .. from + m - 1 of a term of factors with index maps alone:
   zeros, then one entry per row. (No branch on the column, which is
   unpredictable: a row without an entry writes a zero.) */
static void fill_indicators(const sterm *T, xtx_len n, double na, int from, int m, xtx_len i0, int nb, double *x)
{
    for (int c = 0; c < m; c++) memset(x + n * c, 0, sizeof(double) * (size_t) nb);
    if (T->nf == 1) {
	const int *code = T->code[0] + i0, *map = T->cmap[0];
	unsigned nl = (unsigned) T->nrc[0], lo = 1u - (unsigned) T->adj[0];
	for (int r = 0; r < nb; r++) {
	    unsigned a = (unsigned) code[r] - lo;
	    if (a < nl) {
		unsigned c = (unsigned) map[a] - (unsigned) from;
		int in = c < (unsigned) m;
		x[n * (in ? c : 0) + r] = in ? 1.0 : 0.0;
	    } else for (int c = 0; c < m; c++) x[n * c + r] = na;
	}
	return;
    }
    for (int r = 0; r < nb; r++) {
	int col = 0, stride = 1, none = 0, missing = 0;
	for (int f = 0; f < T->nf; f++) {
	    unsigned a = (unsigned) T->code[f][i0 + r] - (1u - (unsigned) T->adj[f]);
	    if (a >= (unsigned) T->nrc[f]) { missing = 1; break; }
	    int c = T->cmap[f][a];
	    none |= c < 0;
	    col += (c < 0 ? 0 : c) * stride;
	    stride *= T->fnc[f];
	}
	unsigned c = (unsigned) col - (unsigned) from;
	int in = !none && c < (unsigned) m;
	if (missing) for (int h = 0; h < m; h++) x[n * h + r] = na;
	else x[n * (in ? c : 0) + r] = in ? 1.0 : 0.0;
    }
}

/* The term of a column. */
static int term_at(const sctx *S, int col)
{
    int lo = 0, hi = S->nt - 1;   /* the last term that starts at the column or before */
    while (lo < hi) {
	int mid = lo + (hi - lo + 1) / 2;
	if (S->t[mid].off <= col) lo = mid;
	else hi = mid - 1;
    }
    return lo;
}

/* What the blocks of xtx_core_fill() share. */
typedef struct {
    const sctx *S;
    double na;
    const int *cols;
    const char *split, *indicators;
    double *X;
} fill_all;

/* Block b of the rows of columns from .. to - 1 of the result. */
static void fill_block(const fill_all *F, int from, int to, xtx_len b)
{
    const sctx *S = F->S;
    xtx_len n = S->n, i0 = b * BLOCK;
    int nb = (int) (n - i0 < BLOCK ? n - i0 : BLOCK), t = -1;
    double tab[BLOCK], single[BLOCK];
    for (int h = from; h < to; h++) {
	int col = F->cols ? F->cols[h] - 1 : h;
	if (t < 0 || col < S->t[t].off || col - S->t[t].off >= S->t[t].count) t = term_at(S, col);
	const sterm *R = &S->t[t];
	double *x = F->X + n * h + i0;
	col -= R->off;
	if (R->nf + R->nn == 0) for (int r = 0; r < nb; r++) x[r] = 1.0;
	else if (!F->cols && F->indicators[t]) {
	    int m = R->count - col < to - h ? R->count - col : to - h;
	    fill_indicators(R, n, F->na, col, m, i0, nb, x);
	    h += m - 1;
	}
	else fill_column(R, n, F->split[t], F->na, col, i0, nb, tab, single, x);
    }
}

/* A check for an interrupt after about this many entries per worker: blocks of
   rows of at most FILL_COLUMNS columns. */
#define FILL_ENTRIES 4194304
#define FILL_COLUMNS (FILL_ENTRIES / BLOCK)

void xtx_core_fill(const sctx *S, int order, double na, const int *cols, int k, int nthreads, double *X)
{
    for (int j = 0; j < k; j++) if (cols && (cols[j] < 1 || cols[j] > S->p)) xtx_error("column index out of bounds");
    xtx_len n = S->n, nblocks = xtx_block_count(n, BLOCK), b;
    if (!n || !k) return;
    int T = xtx_worker_count(nthreads, nblocks);
    char *split = (char *) xtx_alloc(2 * (size_t) S->nt, 1), *indicators = split + S->nt;
    for (int t = 0; t < S->nt; t++) {
	const sterm *R = &S->t[t];
	int one = 0, several = 0;
	for (int c = 0; c < R->nf + R->nn; c++) {
	    if ((R->ckind[c] ? R->nnc : R->fnc)[R->cidx[c]] == 1) one = 1;
	    else several = 1;
	}
	split[t] = order == XTX_ROWS_FORMULAIC && one && several;
	indicators[t] = R->nf > 0 && !R->nn;
	for (int f = 0; f < R->nf; f++) if (R->cm[f]) indicators[t] = 0;
    }
    fill_all F = {S, na, cols, split, indicators, X};
    for (int from = 0, to; from < k; from = to) {
	to = k - from < FILL_COLUMNS ? k : from + FILL_COLUMNS;
	xtx_len step = xtx_block_count(FILL_COLUMNS, to - from) * T;
	for (xtx_len b0 = 0; b0 < nblocks; b0 += step) {
	    xtx_len b1 = nblocks - b0 < step ? nblocks : b0 + step;
	    if (T == 1) {   /* (entering a parallel region costs as much as a small design) */
		for (b = b0; b < b1; b++) fill_block(&F, from, to, b);
	    } else {
#ifdef _OPENMP
#pragma omp parallel for num_threads(T) schedule(static)
#endif
		for (b = b0; b < b1; b++) fill_block(&F, from, to, b);
	    }
	    if (xtx_check_interrupt && (b1 < nblocks || to < k)) xtx_check_interrupt();
	}
    }
}
