/*
 *  XtX core: the column-structured kernels of XtX, in plain C.
 *
 *  Nothing here depends on R or Python.  A host (the R package, the Python
 *  extension) describes a design as an sctx -- per term, the integer codes
 *  and contrast matrices of its factors and the columns of its numeric
 *  variables -- and calls the xtx_core_* functions on it.  The host also
 *  provides the few services the kernels need (the "host hooks" below):
 *  scratch memory, errors, interrupt handling, six BLAS routines and one of
 *  LAPACK.
 *
 *  This directory is the canonical copy.  r/src/core and python/src/XtX/core
 *  are copies made by `make sync` at the root of the repository: edit
 *  the files here.
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */
#ifndef XTX_CORE_H
#define XTX_CORE_H

#include <limits.h>
#include <stddef.h>
#include <stdint.h>

/* Row counts and long offsets (R_xlen_t in R, Py_ssize_t in Python: both
   ptrdiff_t on the platforms either supports). */
typedef ptrdiff_t xtx_len;

/* ------------------------------------------------------------------------
   Host hooks: defined once by each host (r/src/host.c, python/src/XtX/_core.c).

   xtx_alloc(): scratch memory that the host frees when the call into the
   core returns (R_alloc() in R), aligned for elements of any type; never
   returns NULL.  xtx_mark() and
   xtx_release() bracket scratch that can be freed early (vmaxget() and
   vmaxset() in R; a host may make them no-ops).  xtx_alloc() is never
   called inside a parallel region.

   xtx_error(): reports an error and does not return (Rf_error() in R).
   It is never called inside a parallel region.

   The BLAS routines, and dpotrf() of LAPACK, which returns its `info`, take
   their scalars by value; the host forwards them to the Fortran libraries it
   links (R's, or SciPy's in Python).
   ------------------------------------------------------------------------ */
/* Optional host hook. Only the calling thread, outside parallel regions,
   may call this function. The host can unwind the entire computation. */
extern void (*const xtx_check_interrupt)(void);
/* Optional host hook: keep the BLAS to one thread (one = 1), then give it
   back its threads (one = 0), for a BLAS which starts threads of its own
   even when it is called from a parallel region of OpenMP. Any number of
   host threads may be between the two calls at the same time. A setting
   that belongs to each thread is changed by the host's BLAS functions
   below, which the workers call (xtx_accelerate.h). */
extern void (*const xtx_blas_threads)(int one);
void *xtx_alloc(size_t n, size_t size);
/* A length for xtx_alloc(), which can be zero. */
static inline size_t at_least_one(xtx_len n) { return n > 0 ? (size_t) n : 1; }
void *xtx_mark(void);
void xtx_release(void *mark);
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noreturn, format(printf, 1, 2)))
#endif
void xtx_error(const char *fmt, ...);

void xtx_dgemm(const char *transa, const char *transb, int m, int n, int k,
	       double alpha, const double *A, int lda, const double *B, int ldb,
	       double beta, double *C, int ldc);
void xtx_dgemv(const char *trans, int m, int n, double alpha, const double *A,
	       int lda, const double *x, int incx, double beta, double *y, int incy);
void xtx_dsyrk(const char *uplo, const char *trans, int n, int k, double alpha,
	       const double *A, int lda, double beta, double *C, int ldc);
void xtx_dtrmm(const char *side, const char *uplo, const char *transa, const char *diag,
	       int m, int n, double alpha, const double *A, int lda, double *B, int ldb);
void xtx_dtrsm(const char *side, const char *uplo, const char *transa, const char *diag,
	       int m, int n, double alpha, const double *A, int lda, double *B, int ldb);
int xtx_dpotrf(const char *uplo, int n, double *A, int lda);

/* ------------------------------------------------------------------------
   Work splitting on several threads (OpenMP), shared by every kernel so
   that a result depends only on the problem's dimensions and the number of
   threads requested, never on the host.
   ------------------------------------------------------------------------ */

/* Where a kernel splits the rows among its threads, the BLAS calls on each
   block run on one: nested threads cost far more than a block's product.
   Call xtx_blas_begin() and xtx_blas_end() from the calling thread, right
   around the parallel region: nothing in between can exit early (an error,
   an interrupt), which would leave the BLAS on one thread. */
int xtx_blas_begin(void);
void xtx_blas_end(int threads);

/* Ceiling division for nonnegative row counts and positive block sizes. */
static inline xtx_len xtx_block_count(xtx_len rows, xtx_len size)
{
    return rows == 0 ? 0 : 1 + (rows - 1) / size;
}

/* The number of the calling thread in its team (0 without OpenMP). */
int xtx_thread_id(void);

/* The threads available: the processors, or OpenMP's maximum when that is larger or
   OMP_NUM_THREADS is set, capped by OMP_THREAD_LIMIT (1
   without OpenMP).  The hosts give one in a forked process. */
int xtx_max_threads(void);
/* The threads to use of the `most` available: n of them (capped), all when n
   is 0, a fraction rounded up when 0 < n < 1, and by default, n NaN, half of
   them rounded up, or fewer when the CPU quota of the container is smaller and
   OMP_NUM_THREADS is not set. */
int xtx_threads(double n, int most);
/* The CPUs that the control groups of the process allow, Inf without a limit
   (Linux; versions 1 and 2): `groups` is /proc/self/cgroup and `root`
   /sys/fs/cgroup, or copies for the tests. */
double xtx_cpu_quota(const char *groups, const char *root);

static inline int xtx_worker_count(int requested, xtx_len units)
{
#ifdef _OPENMP
    if (requested > 1 && units > 1)
	return requested < units ? requested : (int) units;
#else
    (void) requested; (void) units;
#endif
    return 1;
}

/* Reductions (sums over rows) on several threads: the rows are split into
   T chunks whose boundaries depend only on the number of rows and T, each
   chunk is summed into its own accumulator, and the accumulators are added
   in chunk order afterwards.  Results are identical for a given T (which
   depends only on the requested threads and the problem's dimensions);
   with T = 1 the code path is the single-threaded one.

   Limit workers by independent units (rows or whole blocks) and scratch.
   Give each worker at least one chunk of useful work. Combining all
   extra accumulators should cost at most one worker's share of the work.
   For a simple sum each row contributes one unit per column. */
extern xtx_len xtx_red_min_rows;
#define XTX_RED_MIN_ROWS xtx_red_min_rows
/* Sets xtx_red_min_rows (at least 1; 8192 restores the default) and
   returns its previous value; not while the core runs. */
xtx_len xtx_set_min_chunk_rows(xtx_len rows);
#define XTX_RED_MAX_BYTES 268435456.0

static inline int xtx_reduce_threads(int requested, xtx_len units, double work, double acc)
{
    int T = xtx_worker_count(requested, units);
    while (T > 1) {
	double extra = (double) (T - 1) * acc, share = work / T;
	if (share >= XTX_RED_MIN_ROWS && extra <= share && extra * sizeof(double) <= XTX_RED_MAX_BYTES)
	    break;
	T--;
    }
    return T;
}

/* First row of chunk t of T (t = T gives `rows`): chunks are whole blocks
   of `unit` rows, as even as possible. */
static inline xtx_len xtx_chunk_start(xtx_len rows, int T, int t, xtx_len unit)
{
    xtx_len nb = xtx_block_count(rows, unit);
    xtx_len i = (nb * t / T) * unit;
    return i < rows ? i : rows;
}

/* Give each worker a contiguous slice. Add one array at a time so the
   inner loop can vectorize without changing the order of any sum. */
static inline void xtx_combine(double **acc, int T, xtx_len len)
{
    if (T <= 1) return;
    int parts = xtx_worker_count(T, len / XTX_RED_MIN_ROWS), part;
#ifdef _OPENMP
#pragma omp parallel for num_threads(parts) schedule(static) if(parts > 1)
#endif
    for (part = 0; part < parts; part++) {
	xtx_len start = xtx_chunk_start(len, parts, part, 1);
	xtx_len end = xtx_chunk_start(len, parts, part + 1, 1);
	for (int t = 1; t < T; t++)
	    for (xtx_len j = start; j < end; j++) acc[0][j] += acc[t][j];
    }
}

/* Accumulators for chunks 1 .. T - 1 (chunk 0 uses `first`): acc[t]
   points to `len` doubles, which the chunk zeroes (xtx_zero()) on its
   thread. */
static inline double **xtx_chunk_acc(double *first, int T, xtx_len len)
{
    double **acc = (double **) xtx_alloc(T, sizeof(double *));
    acc[0] = first;
    for (int t = 1; t < T; t++)
	acc[t] = (double *) xtx_alloc(at_least_one(len), sizeof(double));
    return acc;
}

static inline void xtx_zero(double *x, xtx_len len)
{
    for (xtx_len j = 0; j < len; j++) x[j] = 0.0;
}

/* ------------------------------------------------------------------------
   The term structure of a plain design.

   Row i of term t of the dense matrix is the Kronecker product of its
   components' rows.  Split the components into factors and numerics: the
   factors give one combined level F_t(i) (0 .. L_t - 1, the first factor
   varying fastest) and the numerics a vector N_t(i) of ns_t products (the
   first numeric varying fastest).  Then

       X_t[i, off_t + colmap_t[u, k]] = N_t(i)[u] * C_t[F_t(i), k]

   where C_t is the Kronecker product of the factors' contrast matrices.
   A factor's contrasts are a dense matrix (cm) or an index map (cmap,
   cm NULL): level a has one entry 1 in column cmap[a], or none when
   cmap[a] < 0 (treatment, SAS and indicator contrasts), so that a factor
   of L levels takes O(L) memory.

   A factor's codes are 1-based (1 .. nrc), or 0-based logicals (adj = 1:
   FALSE is 0, TRUE is 1).  Contrast matrices and numeric matrices are
   column-major; a numeric variable with nnc columns has them one after
   the other, n values each.
   ------------------------------------------------------------------------ */
#define SMAXC 32
#define BLOCK 2048

/* Only the calling thread may clear a large output this way.
   Inside workers use xtx_zero(), which never calls the host. */
#define XTX_OUTPUT_CHUNK 1048576
static inline void xtx_clear_output(double *o, xtx_len len)
{
    while (xtx_check_interrupt && len > XTX_OUTPUT_CHUNK) {
        xtx_zero(o, XTX_OUTPUT_CHUNK);
        xtx_check_interrupt();
        o += XTX_OUTPUT_CHUNK;
        len -= XTX_OUTPUT_CHUNK;
    }
    xtx_zero(o, len);
}

/* Serial contraction can dominate row accumulation for dense contrasts.
   Charge scans and nonzero products outside the innermost arithmetic. */
static inline void xtx_contraction_work(double *work, double cost)
{
    *work += cost;
    if (*work >= 8388608.0 && xtx_check_interrupt) {
        xtx_check_interrupt();
        *work = 0;
    }
}

/* Blocks per worker between host interrupt checks. */
xtx_len xtx_batch_blocks(xtx_len blocks, int unit, double work);

/* A reduction keeps the same contiguous chunk and accumulator for each
   worker t. Partition into blocks of partition rows and visit a worker's
   chunk in multiples of unit rows (unit divides partition). first and last
   refer to that worker's chunk. work is the estimated work per row. */
typedef void (*xtx_batch_fn)(void *ctx, int t, xtx_len start, xtx_len end, int first, int last);
void xtx_reduce_batches(xtx_len n, int T, int partition, int unit, double work, xtx_batch_fn run, void *ctx);

/* Target at most one merge per 128 elementary updates. This also sets
   rounding boundaries for weighted crosstabs, which need no block alignment. */
#define XTX_SUM_INTERVAL 128

/* Sums in two levels.  A cell that adds its rows one at a time has an error
   that grows with their number when they all round the same way: 9e-11 for
   5e6 weights of 0.1.  A worker adds `every` rows to its accumulators, then
   these to totals of their own, and clears them.  every is a multiple of
   BLOCK, long enough for the second level to cost 1/128 of the first; it
   depends on the dimensions only.  0: too few rows, nothing to do.
   Set up by the calling thread; the accumulators may still be moved until the
   first rows (part holds their addresses, `count` of them). */
typedef struct {
    int count, started;
    xtx_len every, rows;
    double **part, **total;
    xtx_len *len;
} xtx_sums;
/* rows: those of the worker; work: the operations of a row */
void xtx_sums_init(xtx_sums *S, xtx_len rows, double work, int count, double *const *part, const xtx_len *len);
/* After `rows` more rows, at most xtx_sums_room() of them. */
void xtx_sums_add(xtx_sums *S, xtx_len rows);
static inline xtx_len xtx_sums_room(const xtx_sums *S, xtx_len rows)
{
    return S->every && S->every - S->rows < rows ? S->every - S->rows : rows;
}
/* The accumulators hold the whole sums. */
void xtx_sums_end(xtx_sums *S);
/* One for each of T workers, with accumulators acc[t] of len doubles. */
xtx_sums *xtx_sums_new(xtx_len rows, int T, double work, double *const *acc, xtx_len len);

/* The per-component arrays of a term have ncap entries (its number of
   components; more than SMAXC - 1 for xtx_core_fill() alone), in storage the host provides
   (xtx_core_term_store()), so that a term takes the memory of the
   components it has rather than of SMAXC. */
typedef struct {
    int L, ns, nf, nn, kc, count, off, ncap;
    const int **code;
    int *fvar;           /* index of each factor's variable (shared across terms) */
    int *fsel;           /* which contrast of that variable (1: full rank, 2: indicator), for the host */
    int *adj, *lstride, *nrc, *fnc, *fstride;
    const double **cm;   /* dense contrasts, nrc x fnc; NULL with an index map */
    const int **cmap;    /* the index map (nrc ints), or NULL */
    const double **num;
    const int **inum;    /* the values when they are integers (num is NULL), for xtx_core_fill() alone */
    int *nvar;           /* index of each numeric's variable */
    int *nnc, *nstride;
    /* the components in the order they were added (the formula's): kind
       (0 factor, 1 numeric) and index among the factors or numerics */
    int *ckind, *cidx;
    const void *dummy;   /* NULL, or the term with factors whose one column this numeric term is (X'WX) */
} sterm;

/* Kernels that use packed numeric columns directly need an identity
   contrast on every one-level factor. Other terms use factor tables. */
static inline int xtx_packed_contrasts_ok(const sterm *t)
{
    if (t->L != 1) return 1;
    for (int f = 0; f < t->nf; f++)
        if (t->fnc[f] != 1 || (t->cmap[f] ? t->cmap[f][0] != 0 :
                              !t->cm[f] || t->cm[f][0] != 1.0)) return 0;
    return 1;
}

typedef struct {
    xtx_len n;
    int p, nt;
    sterm *t;
} sctx;

/* Building an sctx, term by term: xtx_core_term_begin() starts term t at
   column `off` with `count` columns, then each component is added in the
   order of the formula's variables.  xtx_core_term_end() sets the counts
   (or marks the term too large for the structured kernels: L = -1).
   `store` holds the arrays of the term's `ncomp` components (the host
   checks that there are fewer than SMAXC, except for xtx_core_fill()):
   xtx_core_term_store(ncomp) bytes, aligned for a pointer,
   that must outlive the term (a multiple of 16 bytes, so that the stores
   of several terms can follow one another in one block). */
size_t xtx_core_term_store(int ncomp);
void xtx_core_term_begin(sterm *T, int off, int count, int ncomp, void *store);
void xtx_core_term_factor(sterm *T, int var, int sel, const int *code, int logical,
			  const double *cm, int nrc, int fnc);
/* A factor whose contrasts are the index map `map` (nrc ints: the 0-based
   column, < fnc, of level a's single entry 1, or < 0 for none). */
void xtx_core_term_factor_map(sterm *T, int var, int sel, const int *code, int logical,
			      const int *map, int nrc, int fnc);
/* The contrasts of factor f of T as a dense nrc x fnc matrix: cm[f], or
   built from its index map with xtx_alloc() (for the paths that keep a
   dense algorithm). */
const double *xtx_core_factor_dense(const sterm *T, int f);
void xtx_core_term_numeric(sterm *T, int var, const double *x, int nnc);
/* The same with integers, INT_MIN for a missing one: xtx_core_fill() alone reads them. */
void xtx_core_term_integer(sterm *T, int var, const int *x, int nnc);
void xtx_core_term_end(sterm *T);
/* The intercept: a term with no component. */
void xtx_core_term_intercept(sterm *T, int off);

/* Combined factor levels and numeric products of rows i0 .. i0 + nb - 1
   (F: nb ints; N: ns columns of BLOCK doubles). */
void term_block(const sterm *T, xtx_len n, xtx_len i0, int nb, int *F, double *N);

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

/* colmap of term T: m[u + ns k] (0-based column within the term). */
void xtx_core_colmap(const sterm *T, int *m);

/* ------------------------------------------------------------------------
   Checks.
   ------------------------------------------------------------------------ */

/* The scan of one variable: for a factor, its smallest and largest code
   (imin, imax; a missing code is INT_MIN, below every valid code); for a
   numeric variable, finite (0 when a value is not finite) and lo, hi (the
   smallest non-zero absolute value, 1 without one; the largest absolute
   value, 1 for all zeros).  state: 0 not scanned, 1 factor, 2 numeric. */
typedef struct {
    int state, imin, imax, finite;
    double lo, hi;
} xtx_scan;

/* Can the structured kernels handle this design?  0: no; 1: yes; 2: only
   its products with vectors, column sums and diagonals, which need the
   cells of each term but not those of each pair of terms.  All factor codes
   present, all inputs finite, moments of a size that fits (`cap` doubles in
   all), and magnitudes bounded so that regrouping products cannot overflow
   or underflow.  scans[v] (one per variable of the design) are read when
   already set (state != 0) and filled otherwise, for the variables read. */
int xtx_core_struct_ok(const sctx *S, double cap, xtx_scan *scans);

/* The smallest non-zero and the largest absolute value of v (*mn: +Inf
   without a non-zero value; *mx: 0 for all zeros); 0 when a value is not
   finite (*mn and *mx are then undefined). */
int xtx_core_range_scan(const double *v, xtx_len len, double *mn, double *mx);
/* A weight times a dense entry and three bounded operands both stay
   within [1e-300, 1e300] in magnitude, apart from exact zeros. */
#define XTX_PRODUCT_LO 1e-100
#define XTX_PRODUCT_HI 1e100
#define XTX_ENTRY_LO 1e-200
#define XTX_ENTRY_HI 1e200

/* Fold scales into a product only if both terms, their common scale
   and the weights meet the scale bounds. The other operand (a response,
   coefficients or a quadratic form) has its own, wider range. Missing
   inputs are represented by a null pointer. */
typedef struct { const double *v; xtx_len n; } xtx_operand;
int xtx_core_can_fold(xtx_operand left, xtx_operand right, xtx_operand outer,
                      xtx_operand weights, xtx_operand operand);
/* Compose already checked row scales as (a * b) * w. All inputs have
   length n or one. w may be absent. */
void xtx_core_scale_product(xtx_operand a, xtx_operand b, xtx_operand w, xtx_len n, double *out);

int xtx_core_safe_product(const double *v, xtx_len len);
int xtx_core_safe_quad(const double *v, xtx_len len, double lo, double hi);

/* QR responses in column-major order. Check returns -1 for nonfinite
   data, 0 for the ordinary path, 1 to split. Plan returns the number of
   parts and writes one mask per original column. Restore checks each mask
   and the number of remaining parts before reading a band. */
int xtx_core_response_check(const double *y, xtx_len len);
xtx_len xtx_core_response_plan(const double *y, xtx_len n, xtx_len k, int *mask);
void xtx_core_response_split(const double *y, xtx_len n, xtx_len k, const int *mask, double *out);
int xtx_core_response_restore(const double *a, xtx_len n, xtx_len parts, const int *mask,
                              xtx_len k, const int *col_exp, double *out);

int xtx_core_safe_scale(const double *v, xtx_len len);
/* Are all values finite? */
int xtx_core_all_finite(const double *v, xtx_len n);
/* A lower bound on the absolute value of every non-zero entry of X. */
double xtx_core_min_nonzero(const sctx *S);

/* ------------------------------------------------------------------------
   Kernels.  `nthreads`: the threads requested; results are the same for a
   given number on any host.
   ------------------------------------------------------------------------ */

/* G = X' diag(w) X (p x p), column-major. Weights may be NULL. */
void xtx_core_struct_gram(const sctx *S, const double *w, int nthreads, double *G);
/* Separate X'WX and X'WY outputs, optionally also Y_i' W Y_i for
   sorted disjoint ranges of Y (zero-based first, width x width output).
   Returns zero before writing if the response workspace is too large. */
typedef struct { int first, width; double *out; } xtx_square;
int xtx_core_struct_multi(const sctx *S, const double *w, const double *Y, int K,
                          int nthreads, double *G, double *rhs, const xtx_square *sq, int count);
/* G = X' diag(w) X (p x p) from blocks of rows that the caller visits, with
   weights computed on the way: one block or more per call, w[0] the weight of
   row `from`, a multiple of BLOCK. work() gives the multiply-adds per row and
   the doubles of one accumulator, for xtx_reduce_threads(). begin() and end()
   run on the calling thread, rows() on worker t < T, whose first call says so
   (also with no rows). */
typedef struct xtx_gram_sum xtx_gram_sum;
xtx_gram_sum *xtx_gram_sum_new(const sctx *S);
double xtx_gram_sum_work(const xtx_gram_sum *q, double *acc);
void xtx_gram_sum_begin(xtx_gram_sum *q, int T);
void xtx_gram_sum_rows(xtx_gram_sum *q, int t, xtx_len from, xtx_len to, const double *w, int first);
void xtx_gram_sum_end(xtx_gram_sum *q, double *G);

/* X b and X'g from blocks of rows that the caller visits, as above: m <= BLOCK
   rows from `from`, a multiple of BLOCK. mult() writes X b to e, then xty() adds
   the same rows of X'g. clear() comes first on each worker, on that worker. */
typedef struct xtx_row_pass xtx_row_pass;
xtx_row_pass *xtx_row_pass_new(const sctx *S, const double *b);
double xtx_row_pass_work(const xtx_row_pass *q, double *acc);
void xtx_row_pass_begin(xtx_row_pass *q, int T);
void xtx_row_pass_clear(xtx_row_pass *q, int t);
void xtx_row_pass_mult(xtx_row_pass *q, int t, xtx_len from, int m, double *e);
void xtx_row_pass_xty(xtx_row_pass *q, int t, xtx_len from, int m, const double *g);
void xtx_row_pass_end(xtx_row_pass *q, double *g);

/* Moments of X'Y (Y n x K; NULL: a column of ones, K = 1): mom[t] holds
   L_t * ns_t * K doubles, [L, ns, K], the sums of N[u] Y[, k] by level. */
void xtx_core_struct_xty(const sctx *S, const double *Y, int K, int nthreads, double **mom);

/* Two factor terms s < t. A mapped pair stores only the levels of t
   absent from s. right maps t's combined level to that extra index for
   partial overlaps. Disjoint or nested factors need no lookup. */
typedef struct {
    int s, t, extra;
    const int *right;
    const double *table; /* [L_s, extra, ns_s, ns_t] */
} xtx_qpair;

/* o = diag(X S X') (n) for S symmetric, from tables (see structured.c):
   Sdd (qd x qd, dense upper triangle with doubled off-diagonals),
   A[t] [qd, L_t, ns_t], Mself[t]
   [L_t, ns_t, ns_t], and np pair tables as described above. With coef
   (the tables P of xtx_mult_tables() for one column), also xb = X b. */
void xtx_core_struct_predict(const sctx *S, const double *Sdd, const double *const *A,
			  const double *const *Mself, int np, const xtx_qpair *pairs,
                          int nthreads, double *o,
                          const double *const *coef, double *xb);

/* The columns of the dense part (terms with one level), in the order the
   quadratic kernel expects Sdd: returns qd and writes their global 0-based
   columns to cols (p ints) when not NULL. */
int xtx_core_dense_columns(const sctx *S, int *cols);

/* Contiguous read-only storage in either host layout. */
typedef struct { const double *data; int row_major; } xtx_dense_input;

/* A tile plan borrows a term context or a contiguous matrix. Callback
   input starts at row first. Write each requested derivative (non-NULL
   output) and return the tile sum. A NULL callback requests prediction.
   Use one worker when calling a host language from the callback. */
typedef struct xtx_tiles xtx_tiles;
/* Optional tile-local quadratic forms. out may be NULL for a consumer
   that uses the forms immediately. Callbacks receive NULL when V is absent. */
typedef double (*xtx_tile_callback)(const void *, xtx_len, int, const double *,
                                    const double *, double *, double *);
void xtx_tiles_quadratic(xtx_tiles *, xtx_dense_input V, double *out);
/* structured: the design passes xtx_core_struct_ok(), so that its products can be
   regrouped. NULL for a layout that the tiles do not have. */
xtx_tiles *xtx_tiles_new(const sctx *S, xtx_dense_input matrix, xtx_len n, int p, int order, int structured);
/* A structured design that only the pass over blocks of rows takes: the value, the
   derivatives and the outputs by row of a loss (not V, nor the other reductions). */
int xtx_tiles_general(const xtx_tiles *);
/* Optional host-owned workspace. Called once on the calling thread,
   before dispatch. Supply contiguous doubles valid until return. */
typedef double *(*xtx_tile_buffer)(void *, xtx_len);
void xtx_tiles_workspace(xtx_tiles *, xtx_tile_buffer, void *);
double xtx_tiles_run(const xtx_tiles *tiles, const double *beta, const double *offset,
                     int threads, xtx_tile_callback fn, const void *context,
                     double *eta, double *gradient, double *info);
/* Extra reductions share the packed panel. A NULL beta selects supplied
   columns (n x nrhs) and weights instead of a projection and callback.
   Groups are one-based. Output buffers are owned by the caller.
   Only row curvatures can be collected on multiple threads. */
typedef struct {
    const double *rhs, *weights;
    const int *by;
    int nrhs, groups;
    double *transpose, *scores, *diagonal, *curvature;
} xtx_reductions;
double xtx_tiles_collect(const xtx_tiles *, const double *, const double *,
                         int, xtx_tile_callback, const void *, double *, double *,
                         double *, const xtx_reductions *);
double xtx_tile_weighted(const void *, xtx_len, int, const double *, const double *, double *, double *);
/* Row expressions. Each instruction is a triple (opcode, a, b). INPUT
   uses a zero-based index into values; all other operands are zero-based
   indices of earlier instructions. Unused operands are -1. The g, h and
   sum roots name instructions, or -1 for zero. The resulting program
   borrows only the data vectors, each of length n or one. */
#define XTX_EXPR_MAX 128
enum {
    XTX_EXPR_ETA = 1, XTX_EXPR_INPUT, XTX_EXPR_ADD, XTX_EXPR_SUB,
    XTX_EXPR_MUL, XTX_EXPR_DIV, XTX_EXPR_POW, XTX_EXPR_NEG, XTX_EXPR_EXP,
    XTX_EXPR_LOG, XTX_EXPR_LOG1P, XTX_EXPR_EXPM1, XTX_EXPR_SQRT,
    XTX_EXPR_ABS, XTX_EXPR_PLOGIS, XTX_EXPR_SIGN, XTX_EXPR_LT
};
typedef struct {
    int op, a, b, check;
    const double *input;
    const int *integer;
} xtx_expr_step;
typedef struct {
    xtx_len n;
    int nodes, uses_eta, g, h, sum;
    xtx_expr_step steps[XTX_EXPR_MAX];
    /* Optional row outputs indexed by instruction. Workers write disjoint ranges. */
    double **stores;
} xtx_expr_program;
/* One on success, zero for malformed instructions or invalid dimensions.
   integers is NULL, or a parallel array that holds the pointers of integer
   inputs (NULL in values), which convert in the worker's tile (INT_MIN
   denotes missing data). The callback returns NaN on a domain error, a nonfinite value, or a
   multiplier outside the core product bounds. Recompute on the host. */
int xtx_expr_init(xtx_expr_program *p, xtx_len n, int nodes, const int *ops,
                  int inputs, const double *const *values, const int *const *integers,
                  const xtx_len *lengths, int g, int h, int sum);
double xtx_tile_expr(const void *, xtx_len, int, const double *, const double *, double *, double *);

/* Extend a scalar sum without rounding at block boundaries. */
long double xtx_accumulate(long double total, const double *x, int n);

/* Sum of products over a block. A null x supplies ones. */
double xtx_block_dot(const double *x, const double *y, int nb);

/* Multiple consumers of one numeric panel. kind and root have count
   entries each. A root of -1 supplies ones. Output buffers are distinct,
   owned by the host and discarded together on a zero return. */
xtx_len xtx_panel_length(int kind, xtx_len n, int p);
/* Prepare a newly initialized program for this panel before any design conversion.
   Check borrowed inputs now and mark computed multipliers for checks in the worker.
   Keep the same inputs and output specifications through xtx_panel_run. */
int xtx_panel_inputs(xtx_expr_program *prog, int count, const int *kind, const int *root);
int xtx_panel_run(const sctx *S, xtx_dense_input matrix, xtx_len n, int p,
                  const double *beta, const xtx_expr_program *prog, int count,
                  const int *kind, const int *root, double **out, int threads);

/* Numeric panels only. Return zero when sparse row expansion is needed. */
int xtx_tiles_many(const sctx *, const double *, xtx_len, int, const double *,
                   const double *, int, double *);
int xtx_tiles_product(const sctx *S, const double *beta, const double *w,
                      int threads, double *prediction, double *product);
void xtx_core_numeric_block(const sctx *, xtx_len, int, int, double *);
/* out = X' diag(w) Y (pa x pb) for two designs of the same rows that both pass
   xtx_core_struct_ok(), w n weights (a product of scales) or NULL,
   from the sums by cell of the pairs of terms with one on each side; the
   symmetric product when the two designs are the same arrays.  Returns 0,
   leaving out alone, when the row entries (xtx_rows_gram_sel()) are the better
   kernel: tables of more than `cap` doubles, or with many cells per row, or
   weights out of the bounds of xtx_core_safe_product(). */
int xtx_core_cross(const sctx *A, const sctx *B, const double *w, double cap, int nthreads, double *out);

/* One mode of a product with a Kronecker product of contrasts: X is l x R,
   A l x ka; o (R x ka) gets sum_a X[a, r] A[a, i] at column i. */
void xtx_core_kron_mode(const double *X, xtx_len R, int l, const double *A, int ka, double *o);
/* xtx_core_kron_mode() with A the index map `map` (l ints). */
void xtx_core_map_mode(const double *X, xtx_len R, int l, const int *map, int ka, double *o);
/* Does every row of the l x k contrast matrix A have at most one non-zero
   entry (treatment, SAS or indicator contrasts)?  Then col[a] (-1 for none)
   and val[a] for each row.  A NULL: the index map `map`, always one. */
int xtx_core_selection(const double *A, const int *map, int l, int k, int *col, double *val);
/* X k x R contracted with a selection: o (R x l), o[r, a] = val[a] X[col[a], r]. */
void xtx_core_selection_mode(const double *X, xtx_len R, int k, int l, const int *col,
			     const double *val, double *o);

/* The dense model matrix X (n x k, column-major; every entry is written): the
   columns `cols` (k of them, 1-based), or all of them (NULL, k = p).
   X[i, off_t + colmap_t[u, k]] = N_t(i)[u] * C_t[F_t(i), k], each entry
   the product of its components' values (numeric values and contrast
   entries) in the order of the host (XTX_ROWS_SEQUENTIAL or
   XTX_ROWS_FORMULAIC, below).  na: the value of a code without a level and of
   a missing integer. */
void xtx_core_fill(const sctx *S, int order, double na, const int *cols, int k, int nthreads, double *X);

/* Sums by group.  For each of nk groupings (codes[k], 1..G[k], no missing
   code), the Q x G[k] matrix mats[k] (zeroed by the caller) of weighted
   sums by group: row 0 the sums of w, then each term's moments [L, ns]
   (terms with no component skipped).  xtx_core_gsum_rows(): Q. */
int xtx_core_gsum_rows(const sctx *S);
/* Can all Q x G[k] tables together fit the scratch budget or the size
   of the largest grouped result including a column of weights?
   Worker accumulators are budgeted separately by xtx_reduce_threads. */
int xtx_core_gsum_fits(const sctx *S, int nk, const int *G);
void xtx_core_struct_gsum(const sctx *S, int nk, const int *const *codes, const int *G,
			  const double *w, int nthreads, double **mats);

/* ------------------------------------------------------------------------
   Contraction: finished products from the moments (contract.c) (3fya).
   ------------------------------------------------------------------------ */
/* begin 3fya */
/* Finished products from the moments of the kernels above: each calls the
   moment kernel and contracts its result with the factors' contrast
   matrices (sterm.cm), one Kronecker mode at a time.  Scratch is
   xtx_alloc()ed.  A matrix is column-major. */

/* out = X'Y (p x K); Y n x K, or NULL: the column sums of X (K = 1). */
void xtx_core_xty(const sctx *S, const double *Y, int K, int nthreads, double *out);

/* diag((X V) X') for a bounded structured design. Retains the X V
   multiplication order. Returns zero if a left block is unsafe. */
int xtx_core_stream(const sctx *S, const double *V, int order, int nthreads, double *o);

/* o = X B (n x K), B p x K. */
void xtx_core_mult(const sctx *S, const double *B, int K, int nthreads, double *o);

/* o = diag(X V X') (n), V p x p finite, and xb = X b unless b is NULL.
   Returns 0, leaving o untouched, when the tables of the factors' terms would hold more than `cap` doubles
   (the caller then uses a row kernel). Ordered products require mapped
   terms and preserve both dot products without folding V. */
int xtx_core_predict(const sctx *S, const double *V, double cap, int nthreads, double *o,
                     const double *b, double *xb, int ordered);

/* o = diag(X V X') (n) of a dense n x p matrix, V p x p finite, by blocks of rows,
   and xb = X b unless b is NULL.
   Returns 0 when V is out of the bounds of the structured kernels or a result is
   not finite (the host then computes the products as written). */
int xtx_core_dense_quad(xtx_dense_input X, xtx_len n, int p, xtx_dense_input V, int nthreads, double *o,
                        const double *b, double *xb);

/* Is the design wide with few non-zeros per row, so that a row kernel
   beats xtx_core_predict()?  The maximum support over all levels, so that
   the answer is the same on a subset of rows. */
int xtx_core_quad_sparse_rows(const sctx *S, int ordered);

/* diag(X'WX) (w NULL: 1), in out (p). */
void xtx_gram_diag_term(const sterm *term, const double *moments, int p, double *out);
void xtx_core_gram_diag(const sctx *S, const double *w, int nthreads, double *out);

/* o = the G x p sums of the design's columns within groups, from the
   Q x G cells of xtx_core_struct_gsum() (M, leading dimension ldm >= Q;
   the rows after those of the terms, the sums of Y, are ignored). */
void xtx_core_gsum_contract(const sctx *S, const double *M, int ldm, int G, double *o);
/* end 3fya */

/* ------------------------------------------------------------------------
   Row-entry kernels: designs the structured kernels decline (rows.c) (xrtg).
   ------------------------------------------------------------------------ */
/* begin xrtg */
/* The sparse rows of a factor's contrast matrix (nrc x nc): the non-zero
   entries of row r are col/val[start[r] .. start[r + 1]); rowmax[r] is the
   largest absolute finite entry and rowbad[r] says whether the row has a
   non-finite one.  start holds doubles so that large matrices are indexed. */
typedef struct {
    const double *start;
    const int *col;
    const double *val;
    const double *rowmax;
    const int *rowbad;
} xtx_crows;

/* The order of the multiplications that give a dense entry, which differs
   by host: SEQUENTIAL multiplies the components one after the other, each
   new value times the running product (R's model.matrix()); FORMULAIC
   multiplies those with several columns, then those with one, and the two
   products (see xtx_core_fill()).  The row entries are the dense matrix's
   entries bit for bit when this is the host's order. */
#define XTX_ROWS_SEQUENTIAL 0
#define XTX_ROWS_FORMULAIC 1

/* The rows of an sctx.  `na`: the value of a column whose factor code is
   missing or out of range (NA_real_ in R, NaN in Python).  Allocated with xtx_alloc(); S and what it points to must outlive
   it. */
typedef struct xtx_rows xtx_rows;
xtx_rows *xtx_rows_new(const sctx *S, int order, double na);

/* A Jacobian: rows s1[i] * x1_i + s2[i] * x2_i of one or two designs with
   the same dimensions (d2 and the scales optional; a scale of length 1 is
   a scalar).  Fill it with xtx_jrows_init(); a plain design is
   (d, NULL, 0, NULL, NULL, 0). */
typedef struct {
    const xtx_rows *d[2];
    const double *s[2];
    int scalar[2];
    int nd, p;
    xtx_len n;
} xtx_jrows;
void xtx_jrows_init(xtx_jrows *J, const xtx_rows *d1, const double *s1, xtx_len ns1,
		    const xtx_rows *d2, const double *s2, xtx_len ns2);

/* In the kernels below `rows` is NULL (rows 0 .. n - 1 of the design) or n
   1-based row indices.  Each gives the result of the dense computation,
   with the exact NaN and Inf semantics of the dense matrix: zero entries
   are skipped only when that cannot change the result.  The same holds for
   whole terms: those without a selected column, and those that cancel in
   s x1 - s x2 because their values are the same bit for bit. */

/* need[t]: which terms of the first design does a product of J list?
   Returns how many.  `times`: XTX_ROWS_ALONE when an entry only meets a
   finite operand (J B, J' W); otherwise a bound on what multiplies an entry
   when it meets the others of its row: 1 for J' W J, p max |V| for
   diag(J V J').  The kernels apply this rule themselves. */
#define XTX_ROWS_ALONE -1.0
int xtx_rows_needed(const xtx_jrows *J, double times, char *need);

/* o = J B (n x K); B is p x K, any values (a non-finite one makes every
   column of every row count). */
void xtx_rows_mult(const xtx_jrows *J, const int *rows, xtx_len n, const double *B, int K,
		   int nthreads, double *o);
/* o = J' W, p x (K * G), column k + K g: W is n x K; with grp (n codes,
   1 .. G, INT_MIN for none; NULL: G = 1) sums within groups. */
void xtx_rows_crossprod(const xtx_jrows *J, const int *rows, xtx_len n, const double *W, int K,
			const int *grp, int G, int nthreads, double *o);
/* Identical design rows, numbered from one in first-appearance order.
   count == 0 means no partition. map has n entries and first has count.
   Form a partition from factor codes only when repeats are guaranteed. */
typedef struct { xtx_len count; const int *map, *first; } xtx_partition;
xtx_partition xtx_factor_groups(const sctx *S);
void xtx_expand_rows(xtx_partition g, xtx_len n, double *out);

/* Dot each row of the block with the matching design row. */
void xtx_rows_dot_block(const xtx_rows *D, xtx_len first, int n, const double *left, int *cols, double *vals, double *out);
/* out = diag(J V J') for rows first .. first + m - 1 and a finite p x p V. */
void xtx_rows_quad_block(const xtx_rows *, xtx_len first, int m, const double *V,
                         int *cols, double *vals, double *out);
/* out = diag(J V J') (n) for a finite p x p V, and xb = J b unless b is NULL. */
void xtx_rows_predict(const xtx_jrows *, const int *rows, xtx_len n, const double *V,
                      int nthreads, double *out, const double *b, double *xb);
/* o = diag(J' diag(w) J) (p): the weighted sums of squares of the columns,
   w NULL (all ones) or one weight per computed row, any values. */
void xtx_rows_gram_diag(const xtx_jrows *J, const int *rows, xtx_len n, const double *w,
			int nthreads, double *o);
/* out = J' diag(w) J beta for finite column-major p by nrhs directions. w may be NULL. */
void xtx_rows_gram_many(const xtx_jrows *J, const double *w, const double *beta,
                        int nrhs, int nthreads, double *out);
/* Use the selected kernel to avoid a large full temporary (pp entries)
   for a requested block of na by nb entries. */
int xtx_gram_select(double pp, int na, int nb);
/* Grouped product of a single structured design. First check dimensions,
   then count the rows in groups 1..G (0 or invalid codes are omitted).
   A false result at either stage selects the row kernel. Otherwise
   cuts[G+1] holds cumulative ends for xtx_gram_order, which fills order
   (cuts[G] integers) stably and converts cuts to zero-based offsets.
   base = 0 or 1 for the host's row indices. */
int xtx_gram_large_groups(xtx_len n, int G);
int xtx_gram_candidate(xtx_len n, int p, int na, int nb, int G);
int xtx_gram_counts(int n, const int *codes, int G, const double *w, int *cuts);
void xtx_gram_order(int n, const int *codes, int G, int *cuts, int *order, int base);
/* Aggregate a k x m coefficient matrix by destination rows (cols,
   zero-based). For square forms, collapse both dimensions to p x p,
   using p doubles of scratch. Matrices are column-major. */
void xtx_collapse(int p, const int *cols, int k, const double *b, int m,
                  double *tmp, double *out);
/* The same for the k selected columns J[, cols], each row times outer[i]
   unless outer is NULL. */
void xtx_rows_predict_sel(const xtx_jrows *J, const int *cols, int k,
                       const double *V, const double *outer, int nthreads, double *out,
                          const double *b, double *xb);
/* Compact count validated, zero-based column pairs in private arrays a
   and b to sorted unique pairs with a <= b. Return their count and write
   each original pair's slot to gather, also of length count. */
int xtx_gram_coordinates(int *a, int *b, int count, int *gather);
/* Unweighted Gram of a validated structured design. Write sorted unique
   upper-triangle pairs to out[count] and optionally the diagonal to a
   separate buffer of p doubles. Zero means use the ordinary kernels. */
int xtx_core_struct_projection(const sctx *S, const int *ia, const int *ib, int count,
                               int nthreads, double *out, double *diagonal);
void xtx_dense_gram_pairs(const double *X, xtx_len n, int p, xtx_len rs, xtx_len cs,
                          const int *ia, const int *ib, int count, int nthreads, double *out);
void xtx_rows_gram_pairs(const xtx_jrows *A, const int *ia, const int *ib, int count,
                         int nthreads, double *out);
/* Gram blocks of selected columns, optionally per group: o = A[, ca]'
   diag(w) B[, cb] (na x nb), from the row entries of the selected columns
   only (the dense block's NaN and Inf semantics; a column left out never
   counts).  ca: na 0-based columns of A, in any order, repeats allowed
   (NULL: all of them, na = p of A); the same for cb.  B NULL: B = A, and
   with cb NULL too the symmetric A[, ca]' diag(w) A[, ca] (nb = na).  rows: see
   above; w: NULL or n weights, one per computed row; grp (NULL: G = 1): one code per computed row,
   the block of group g (1 .. G) at o + na nb (g - 1), a row whose code is
   outside 1 .. G left out. */
void xtx_rows_gram_sel(const xtx_jrows *A, const int *ca, int na,
		       const xtx_jrows *B, const int *cb, int nb,
		       const int *rows, xtx_len n, const double *w,
		       const int *grp, int G, int nthreads, double *o);
/* Compressed sparse columns of J (exact zeros dropped, NaN kept), in
   O(n + nnz + p), on up to nthreads threads (the same result for any
   number): xtx_rows_sparse_count() fills the column pointers cp (p + 1;
   cp[p] the number of entries) and returns the counts the fill needs
   (xtx_alloc()); xtx_rows_sparse_fill() then writes the row indices (int32,
   or int64 when `wide`; ii and xx hold cp[p] entries), increasing within
   each column, and the values. */
typedef struct xtx_sparse xtx_sparse;
xtx_sparse *xtx_rows_sparse_count(const xtx_jrows *J, int nthreads, int64_t *cp);
void xtx_rows_sparse_fill(xtx_sparse *P, const int64_t *cp, int wide, void *ii, double *xx);
/* The dense matrix of J (n x p); returns 1 when it has a NaN. */
int xtx_rows_dense(const xtx_jrows *J, int nthreads, double *o);
/* Mean number of entries per row over the first k rows. */
double xtx_rows_entries_mean(const xtx_jrows *J, xtx_len k);
/* o[i]: is every entry of row i finite (n values)? */
void xtx_rows_finite(const xtx_jrows *J, int nthreads, int *o);
/* end xrtg */

/* ------------------------------------------------------------------------
   Groupings: keys (keys.c), grouped sums, crosstabs, lookups, nesting (groups.c) (a2yq).
   ------------------------------------------------------------------------ */
/* begin a2yq */
/* Codes are int32 vectors with values 1..G; the integer NA is INT_MIN (R's
   NA_INTEGER).  Every function below checks the codes it indexes by and
   reports a violation through xtx_error().  Scratch comes from xtx_alloc():
   what a function returns that way is valid until the host's call into the
   core ends.  The number of threads is a request (xtx_worker_count()); the
   results do not depend on it, except for the order in which grouped sums
   of several row chunks are added (fixed by the number of rows and threads). */

/* Are all n codes in 1..G (or NA when na_ok)?  1 if so, else 0. */
int xtx_codes_in_range(const int *codes, xtx_len n, int G, int na_ok);
/* xtx_error() unless every code is in 1..G (no NA). */
void xtx_codes_check(const int *codes, xtx_len n, int G);

/* Sums of the columns of W (n x k, column-major unless row_major) within groups: out is
   G x k, column-major, filled here. */
void xtx_group_sum(const int *codes, xtx_len n, int G, int k, const double *W, int row_major, int nthreads, double *out);

/* Reductions of columns within groups that need more than sums.  Rows arrive
   in blocks of any size, so that a host never forms the whole matrix, and the
   results do not depend on the blocks:

     A = xtx_stat_start(memory, op, G, p, na, out);
     do { for each block of rows: xtx_stat_add(A, ...); } while (xtx_stat_next(A));

   xtx_stat_next() is 1 when the statistic needs another pass over the same
   blocks (var and sd: two, and one more each when the sums or the squares of a
   group leave the range of a double), and 0 once out (G x p) holds the results, `na` where a group
   has a missing value or too few rows.  "varying" gives 0 or 1 per group; the
   minimum or maximum of 0 and -0 is the first of them.  codes: 1..G, or NULL
   for one group; X: m x p, columns ld apart; w: NULL, or whole nonnegative
   frequencies ("var" and "sd" only; a row of frequency 0 is skipped).
   memory: xtx_stat_size() bytes, aligned for a double. */
enum { XTX_STAT_MIN, XTX_STAT_MAX, XTX_STAT_VARYING, XTX_STAT_NOBS, XTX_STAT_VAR, XTX_STAT_SD };
typedef struct xtx_stat xtx_stat;
int xtx_stat_code(const char *name);  /* the op of a name, or -1 */
size_t xtx_stat_size(int op, int G, int p);
xtx_stat *xtx_stat_start(void *memory, int op, int G, int p, double na, double *out);
void xtx_stat_add(xtx_stat *A, const int *codes, xtx_len m, const double *X, xtx_len ld, const double *w);
int xtx_stat_next(xtx_stat *A);
/* After the results: the same rows and groups again, for p other columns (at
   most those of the start). */
void xtx_stat_columns(xtx_stat *A, int p, double *out);

/* Weighted crosstabs of the codes a (1..Ga) with each of K code vectors
   b[k] (1..Gb[k]), as compressed sparse rows (by a) of the Ga x Gb[k]
   matrices of the sums of w (NULL for 1), the columns 0-based and sorted
   within rows.  Three steps: begin (the plan, scratch; it keeps the pointers
   b and Gb, which must stay valid), then for each k: count (fills p, Ga + 1
   ints, returns the number of entries; xtx_error() beyond INT_MAX), and fill
   (j and x, each of that length). */
typedef struct xtx_crosstab xtx_crosstab;
xtx_crosstab *xtx_crosstab_begin(const int *a, xtx_len n, int Ga, int K, const int *const *b,
				 const int *Gb, int nthreads);
xtx_len xtx_crosstab_count(const xtx_crosstab *P, int k, int *p);
void xtx_crosstab_fill(const xtx_crosstab *P, int k, const double *w, const int *p, int *j, double *x);

/* Is the code b (1..Gb) nested in a: does each level of b lie in one level
   of a?  1 or 0. */
int xtx_group_nested(const int *a, const int *b, xtx_len n, int Gb);

/* out = values[codes], `na` for codes that are NA or outside 1..G.  values
   is G x K (column-major), out n x K. */
void xtx_group_lookup(const double *values, xtx_len G, int K, const int *codes, xtx_len n, double na, double *out);

/* The keys of groupings (keys.c).  A key is one or more variables with a value
   per row, each of a kind that says what x points to.  For XTX_KEY_INT and
   XTX_KEY_INT64, na: is the least value of the type a missing one?  A NaN is
   missing.  XTX_KEY_TEXT: pointers to interned texts, equal when the pointers
   are, `missing` that of a missing one, and text() gives the bytes, UTF-8 and
   ending in 0.  XTX_KEY_CODES: positions 1..G in values that the host has put
   in order (a factor), any other number missing. */
enum { XTX_KEY_INT, XTX_KEY_INT64, XTX_KEY_UINT64, XTX_KEY_DOUBLE, XTX_KEY_TEXT, XTX_KEY_CODES };
typedef struct {
    int kind;
    const void *x;
    int na;
    int G;
    const void *missing;
    const char *(*text)(const void *);
} xtx_key;

/* The groups of the rows: the combinations of values that occur, sorted by the
   first variable, then the second and so on, numbers by value, texts by their
   bytes, codes as they are.  Fills codes (n ints, 1..G) and g, all scratch:
   the rows of each group, and levels[j], the value of variable j in each: ints
   (XTX_KEY_INT, XTX_KEY_CODES), int64_t, uint64_t, double, or the row
   (xtx_len, 0-based) where a text first occurs.  When g->same, the only
   variable holds the codes already, and `codes` is not written.  Returns 0, or
   the number (from 1) of the first variable with a missing value. */
typedef struct { int G, same; const int *counts; const void *const *levels; } xtx_groups;
int xtx_key_groups(int K, const xtx_key *key, xtx_len n, int *codes, xtx_groups *g);

/* The rows of new data among G known groups, given by the values of each
   variable in them: codes[i] (n ints) is the first group with the values of
   row i, or `none` when there is none or a value is missing.  Numbers of any
   two types are equal when their values are; texts and codes compare only with
   their own kind (codes: positions in the same values).  Returns the sum of
   XTX_KEY_MISSING when a known group has a missing value, and XTX_KEY_REPEATED
   when two are the same. */
enum { XTX_KEY_MISSING = 1, XTX_KEY_REPEATED = 2 };
int xtx_key_match(int K, const xtx_key *key, xtx_len n, const xtx_key *level, int G, int none, int *codes);

/* Groups of identical rows.  The key columns are nint int32 columns ic[j] and
   ndbl double columns dc[j], n values each: two rows are identical when all
   their key columns have the same bits.  Returns the number U of distinct
   rows, or -1 as soon as more than `limit` are seen (map is then partly
   written).  Else map (n ints, filled here) holds each row's 1-based
   pattern id in order of first appearance, and *first (scratch, U ints) the
   1-based first row of each pattern.  n beyond INT_MAX is an error. */
xtx_len xtx_group_rows(int nint, const int *const *ic, int ndbl, const double *const *dc,
		       xtx_len n, double limit, int *map, int **first);
/* Group 1-based integer codes in first-appearance order. Use a direct
   lookup if the product of levels fits cap, otherwise hash as above.
   Supply n ints at *ids for row ids. With *ids NULL the product must
   fit and the returned ids index the full grid, first factor fastest.
   Return -1 on exceeding cap or -2 for a code outside a direct lookup.
   Hashing compares raw integers and does not require in-range codes. */
xtx_len xtx_code_groups(int k, const int *const *codes, const int *levels, int n,
                        int cap, int **ids, int **first);
/* One-pass bounded pattern table across batches. Keys are copied by
   value. Add returns zero on reaching either limit with a new key; then
   discard the table. The host must free the table even after an unwind.
   first() writes size-old one-based batch indices. totals() writes a
   column-major size x (ns+1) matrix of counts and sums. */
typedef struct xtx_patterns xtx_patterns;
xtx_patterns *xtx_patterns_new(int ni, int nd, int ns, int limit, double bytes);
void xtx_patterns_free(xtx_patterns *a);
/* When moments is non-NULL it names the zero-based value and weight
   columns. ns includes two extra output columns (mean and centered SS).
   values contains only the ns-2 input columns in that case. */
int xtx_patterns_add(xtx_patterns *a, int ni, const int *const *ic, int nd,
                     const double *const *dc, int ns, const double *const *values, int n, const int *moments);
int xtx_patterns_size(const xtx_patterns *a);
void xtx_patterns_first(const xtx_patterns *a, int old, int *first);
void xtx_patterns_totals(const xtx_patterns *a, int ns, double *out);
/* gram_operator() (cells.c): products with X'WX + diag(ridge), and with an
   approximate inverse, from weighted moments by combination or by pair of
   factor levels. The host owns two arrays: the plan, which depends on the
   design alone, and the numbers, for given weights. It may read
   plan[XTX_GOP_KIND], plan[XTX_GOP_COUNT], the number of cells, and
   plan[XTX_GOP_NCOL], that of coefficients. */
enum { XTX_GOP_KIND, XTX_GOP_COUNT, XTX_GOP_NCOL };
/* The products read the rows (in the host), or moments. */
enum { XTX_GOP_ROWS, XTX_GOP_CELLS, XTX_GOP_PAIRS };
/* The approximate inverse: none (negative weights), the diagonal, or also
   the factors of the design. */
enum { XTX_GOP_NONE, XTX_GOP_DIAGONAL, XTX_GOP_FACTORS };
/* The plan (scratch) and its length. S: NULL for a matrix without terms.
   moments: 0 to use none (for a design that xtx_core_struct_ok() refuses, or
   that is not the rows of S as they are), 1 for those of a single factor
   only, 2 for all. */
xtx_len xtx_core_gop_plan(const sctx *S, int p, int moments, int **plan);
/* The length of the numbers. */
xtx_len xtx_core_gop_size(const int *plan, xtx_len len, int solver);
/* Fill the numbers. diag (p): diag(X'WX), an input when the products read the
   rows. prod (p x nrhs): X' rhs, not weighted, with cells only. 0 when a sum
   is not finite: use a plan without moments. */
int xtx_core_gop_build(const int *plan, xtx_len len, const sctx *S, int solver, const double *w,
                       const double *ridge, int nrhs, const double *rhs, double *diag, double *prod,
                       double *numbers);
/* z = (X'WX + diag(ridge)) x from the moments (p x nrhs). */
void xtx_core_gop_mult(const int *plan, xtx_len len, const double *numbers, xtx_len nnumbers, int nrhs,
                       const double *x, double *z);
/* z: the approximate solution for the right-hand sides r. 0 without a solver. */
int xtx_core_gop_solve(const int *plan, xtx_len len, const double *numbers, xtx_len nnumbers, int nrhs,
                       const double *r, double *z);
/* The number of distinct rows of the ndbl double columns dc (by their bits),
   or -1 as soon as more than `limit` are seen. */
xtx_len xtx_group_distinct(int ndbl, const double *const *dc, xtx_len n, double limit);
/* end a2yq */

/* ------------------------------------------------------------------------
   qr() of a design (chol.c) (w0a0).
   ------------------------------------------------------------------------ */
/* begin w0a0 */
/* QR centering. All matrices are column major. The prototype has m rows
   (zero when too wide). Check the p x p transform T against the m x p
   prototype product and target. Return 1 and write its cleaned form on
   success. The closed form uses K at unit shifts, and membership[v,j]
   tells whether column j contains shifted variable v. Pass NULL for T to
   reuse a previously checked K with new shifts. */
void xtx_core_col_norms(xtx_len n, xtx_len p, const double *x, double *out);
/* The constant to subtract from a variable with these n values, all of them
   or a sample: their mean, when it is finite and farther from zero than
   their standard deviation. Zero: leave the variable as it is. Any shift is
   exact, so a sample that misleads costs accuracy only, and little: it is a
   fraction f of the rows, whose variance s^2 it bounds from below, so that
   1 + ((mean - shift) / s)^2 is at most about 2 / f over all of them. */
double xtx_center_shift(xtx_len n, const double *x);
int xtx_center_rows(xtx_len p);
int xtx_center_check(xtx_len m, xtx_len p, const double *product, const double *target,
                     const double *T, double *out);
/* Derive K and membership directly when every shifted scalar has the
   matching lower-order terms. Otherwise return zero for the prototype. */
int xtx_center_terms(const sctx *S, int nv, const int *vars, double *K, int *member);
int xtx_center_closed(xtx_len p, xtx_len nv, const double *K, const int *membership,
                      const double *shift, const double *T, double *out);

/* What the core asks of the host, which alone can compute with the design X (p
   columns) and with the shifted design X~ = X T (its numeric variables less a
   constant, T unit upper triangular). `out` takes the `size` values of the
   answer; return 0 when there is none, which only "shift" allows (an error does
   not return, as xtx_error()). With W a matrix of m columns:
   "gram"              X'X, and "shifted gram" X~'X~
   "products"          X'(X W), and "shifted products" X~'(X~ W)
   "norms"             the Euclidean norms of the columns of X W
   "residual"          X'(Y - X W) for the responses Y (xtx_qr_solve())
   "rows"              the number of rows of X (asked after X'X)
   "smallest"          the smallest absolute value of the entries of X but the
                       zeros, or a bound below it (in memory only)
   "shift"             T, or no answer without a shifted design */
typedef int xtx_qr_ask(void *host, const char *what, int m, const double *W, double *out, xtx_len size);
/* The factor of the p columns of a design by the rule of lm(), with `tol` that of
   qr(). Return the rank, or one of the values below. R (p x p) is upper
   triangular for the columns in the order pivot (1-based), the first `rank` of
   which are kept, in increasing order; its last rows are zero. G is X'X. When
   *centered, the first `rank` rows and columns of Rt (p x p) are the factor of
   the columns kept of X~, better conditioned, which use no other column of X:
   xtx_qr_solve() then takes them. */
int xtx_qr_factor(xtx_qr_ask *ask, void *host, int p, double tol, int remote,
		  double *R, int *pivot, double *G, double *Rt, int *centered);
#define XTX_QR_NOT_FINITE -1 /* X'X has infinite or missing values */
#define XTX_QR_NO_FACTOR -2 /* the squares of some entries under- or overflow, or X'X is too close to singular */
/* The coefficients b (k x m) of m responses on k independent columns, X or X~
   (shifted), from their factor R (k x k) and h = X'Y (k x m), refined from the
   residuals. G is X'X for a remote design, else NULL. */
void xtx_qr_solve(xtx_qr_ask *ask, void *host, int k, int m, const double *R, const double *G, int shifted,
		  const double *h, double *b);
/* end w0a0 */

/* begin 3x7y */
/* ------------------------------------------------------------------------
   Remote assembly (assemble.c): X'X, X'y and sums of columns by group of a
   design whose rows stay in a database.  The database returns, for each
   pair of terms, the sums of the products of the terms' numeric columns by
   cell of the combined levels of their factors (a scan: GROUP BY over the
   factors' codes), the cells as integer codes and the sums; the same
   moments the kernels above accumulate from rows.  The host builds the
   terms (no rows), passes the cells, and gets the products.

   A term is an sterm made with the builders above (xtx_core_term_begin(),
   _factor(), _numeric(), _end(), _intercept()) with no data (code and
   numeric pointers NULL); its numeric products are numbered u = 0 ..
   ns - 1 as in the moments (the first numeric component varying fastest).
   When the host does not have a factor's contrasts one by one (nothing
   but the term's contrast matrix), the term is "general": its factors are
   given with their levels only (nrc; fnc = 1, cm = NULL), it has no
   numeric component (ns = 1: one term per numeric product u), and the
   design's C[t] holds its contrast matrix, L x count, L the product of its
   factors' levels (the first factor fastest), in the columns off ..
   off + count - 1 of the design (zero where the term has none).
   ------------------------------------------------------------------------ */
typedef struct {
    int p;                  /* columns of the design */
    int nt;                 /* terms */
    int nvar;               /* variables: the length of the cells' code arrays */
    sterm *t;               /* the terms, in the order of their columns */
    const double *const *C; /* per term: NULL, or the contrast matrix of a general term; NULL for none */
    double cap;             /* the most doubles of a dense table of cells (0: 2^23) */
    xtx_len ndense, ndirect; /* out: the tables built, and the sums of cells added one by one */
} xtx_rdesign;

/* The cells of one sum: n cells with the 1-based levels of the variables
   (code[v], an array of n ints, or NULL when the cells do not carry
   variable v; a level outside 1 .. L, or missing (INT_MIN), leaves the cell
   out) and the sum of each (m).  Gram: the sums of N_u(t1) N_v(t2) w, for
   the numeric products u of term t1 and v of term t2.  X'y: of N_u(t1) w y_k
   (t2, u2 unused).  Sums by group: of N_u(t1) w, in group grp[i] of cell i
   (0-based), k unused.  Cells repeating a level of the others (a cell
   split by a variable the sum does not depend on) are added. */
typedef struct {
    int t1, u1, t2, u2, k;
    xtx_len n;
    const int *const *code;
    const int *grp;
    const double *m;
} xtx_ritem;

/* G (p x p) = X'WX from the sums of the pairs of terms; G is written. Per
   pair of terms, the sums go into a dense table [L_s, Lx, ns, nt] (the
   moments' layout) and are contracted by the kernels above when the table
   has at most cap doubles and both terms have their contrasts; else each
   cell is added to the block (its sum times the contrast entries of its
   level on each side), so that the memory follows the cells and not the
   product of the levels. */
void xtx_core_remote_gram(xtx_rdesign *D, int ni, const xtx_ritem *it, double *G);
/* out (p x K) = X'WY from the sums of the terms by cell (K responses; item k). */
void xtx_core_remote_xty(xtx_rdesign *D, int K, int ni, const xtx_ritem *it, double *out);
/* out (G x p) = the sums of the design's columns within G groups. */
void xtx_core_remote_gsum(xtx_rdesign *D, int G, int ni, const xtx_ritem *it, double *out);
/* The rules for missing values (what an SQL scan cannot say): set to `na`
   the rows and columns of X'X, the rows of X'y and the rows and columns of
   Y'Y of the columns nacol (0-based, nna of them); the columns of X'y and
   Y'Y of the responses with ymiss[k] != 0; and everything when naw (a
   missing weight).  Any of xtx, xty, yty may be NULL. */
void xtx_core_remote_na(int p, int K, const int *nacol, int nna, const int *ymiss, int naw,
			double na, double *xtx, double *xty, double *yty);
/* The same for sums by group (G x p): the columns nacol in the groups
   gna[g] != 0 (every group when gna is NULL); everything when naw. */
void xtx_core_remote_na_gsum(int G, int p, const int *nacol, int nna, const int *gna, int naw,
			     double na, double *out);

/* Pieces of the kernels above that the assembly reuses. */
void xtx_core_gram_block(const sterm *A, const sterm *B, int same, const double *M,
			 int nx, const int *xpos, double *G, int p);
int xtx_core_extra_factors(const sterm *A, const sterm *B, int *nx, int *pos, int *stride);
void xtx_core_xty_term(const sterm *T, const double *M, int K, int p, double *out);
/* The per-term tables P[t] = C_t B_t, [L_t, ns_t, K], for o = X B. */
const double **xtx_mult_tables(const sctx *S, const double *B, int K);
/* Temporary dense blocks, in doubles. Allow one row even when it
   alone exceeds the target. A subset repair can need several buffers
   concurrently; a BLAS panel must fit in cache. */
#define XTX_DENSE_BLOCK 1048576
#define XTX_REPAIR_BLOCK (XTX_DENSE_BLOCK / 4)
#define XTX_BLAS_PANEL 65536
#define XTX_DENSE_CHUNK 65536
static inline int xtx_block_rows(xtx_len width, int budget)
{
    return width <= 1 ? budget : width > budget ? 1 : budget / (int) width;
}

/* The public limit is in values, applied to the requested batch. Widen
   before multiplying so that even a rejected output fits the estimate. */
#define XTX_GROUP_MAX 100000000
static inline double xtx_group_size(int groups, int p, int q)
{
    return (double) groups * p * q;
}

/* A dense table of doubles (64 MiB). Hosts cache these defaults at load. */
#define XTX_TABLE_CAP 8388608
/* A statement may group by more keys than its sums need, and the hosts add up the cells, when these are few and have no
   more values than a scan of the rows is worth (2 MiB). */
#define XTX_FEW_CELLS 10000
#define XTX_SCAN_VALUES 262144
#define XTX_COMPRESS_MAX 1000000
/* ---- y0cf: the design of the cells of a grouped scan ---- */
/* A part of a term for the cells of a grouped scan: the design columns it
   fills (col, 0-based, ncol of them), its factors' codes (code[i], per cell,
   1-based, with `strides`) and numeric columns (M[i], per cell, multiplied
   in the order given), and its contrast matrix C (L x ncol, column-major),
   or with C NULL its index map (see sterm).
   The row of a cell is C[level] times the numeric columns, level =
   sum (code - 1) * stride; a level outside 0 .. L - 1 makes the row `na`. */
typedef struct {
    int ncol;
    const int *col;
    int nS;
    const int *const *code;
    const double *strides;
    int nM;
    const double *const *M;
    int L;
    const double *C;
    const int *map;  /* with C NULL: the index map of the rows of C (L ints) */
} xtx_cellpart;
/* X (G x p, column-major) = the design of G cells: the parts add into their columns. */
void xtx_core_cell_design(int G, int p, int np, const xtx_cellpart *part, double na, double *X);

/* end 3x7y */

/* begin m6nd */
/* SQL generator of remote designs (sql.c; DuckDB dialect).  From a
   description of a design (variables, the factors S and numeric columns M of
   each part of each term, the source SELECT and the row filter) and a request
   (moments, column sums), it writes the base statement and the scan
   statements, merging the sums under a cap of cells, and says where each
   sum is in the results.  No host types: strings are NUL-terminated UTF-8,
   arrays are plain C arrays.  The objects are malloc'ed (they outlive a call
   into the core) and freed by their *_free(); what a function returns as
   `char *` is xtx_alloc()ed (valid until the host's call ends), what an
   accessor returns as `const char *` points into the object.  Builder
   functions return 0 (NULL) when memory runs out and never call xtx_error().
   Numeric expressions and the row filter are SQL strings translated by the
   host; levels, contrasts and the assembly of the results are not here. */

/* A letter of SQL's keywords in lower case; is it a letter?  ASCII only, whatever the locale. */
int xtx_sql_lower(int c);
int xtx_sql_alpha(int c);
/* The SQL of other databases (dialect.c).  The number of a dialect: 0 "duckdb", "postgres", "sqlite", "mysql",
   "mariadb", "spark" (and Databricks), "trino" (and Athena), "bigquery"; -1 for another name. */
int xtx_sql_dialect(const char *name);
/* A statement of the package, in the SQL of a database (a copy); `cols`: the names of the Boolean columns of the
   source, which some databases do not cast to numbers, of its text columns, which some compare without case, and of
   those of numbers, which can hold text in SQLite; `kinds`: one character for each, 'b', 't' or 'n'.  NULL when memory runs out. */
char *xtx_sql_translate(int dialect, const char *sql, int ncol, const char *const *cols, const char *kinds);

/* A token of a statement: its kind k (i name, q "name", s string, n number, o operator of two characters, else the
   character itself), its bytes s..e, and the matching bracket m. */
typedef struct { char k; int s, e, m; } xtx_sql_token;
int xtx_sql_tokenize(const char *sql, xtx_sql_token **tokens, int *n);
/* In a statement of n tokens t: is token i the word w (given in lower case)?  The token after i, past a bracket that i
   opens.  The first token w of lo..hi outside of brackets and CASE; hi if there is none. */
int xtx_sql_is(const char *sql, const xtx_sql_token *t, int n, int i, const char *w);
int xtx_sql_after(const xtx_sql_token *t, int i);
int xtx_sql_find(const char *sql, const xtx_sql_token *t, int n, int lo, int hi, const char *w);

/* Does a DuckDB source give other rows or values each time it is read (1), from its text `sql` and the texts of the n
   tables and views that it may read, from the query xtx_sql_definitions() (name, text, temporary, place)?  -1 when memory
   runs out.  Not seen: a random function inside a macro, and what the table functions of a view read. */
int xtx_sql_volatile(const char *sql, int n, const char *const *names, const char *const *texts);
char *xtx_sql_definitions(const char *text);
/* The statement of its rows, which stops when a temporary table made later hides one that it reads. */
char *xtx_sql_source(const char *select, const char *text, int n, const char *const *names, const char *const *texts,
                     const double *temporary, const char *place);
char *xtx_sql_catalog(int n, const char *const *parts);  /* where DuckDB finds a table now: db, schema, name, stored */

/* Several statements that sum over rows as fewer (fuse.c).  xtx_sql_fusible(): whether a statement can be put with
   others (-1 when memory runs out).  xtx_sql_fuse(): the plan of n of them for one connection; lev[i] has the numbers
   of levels of the nlev[i] variables of the design of statement i (0: not a factor; the keys __xtx_c<j> are theirs).
   NULL when memory runs out.  The plan has the statements to run (a NULL one is not used) and, for each of the n, the
   number of the statement that has its result, or -1: it is run as it is.  Its column j is there the column *col
   (0-based) of kind *kind; with xtx_sql_fusion_folds(), the rows with the same keys are put together: summed, or for
   XTX_FUSE_MIN and XTX_FUSE_MAX the smallest or largest value, NaN being the largest (without the NULLs; NULL for no
   value, but 0 for XTX_FUSE_SUM0), and there is one row when it has no key.  The
   column *null is then 1 where the value is NULL (-1: it never is).  A request with grouping sets
   (xtx_sql_fusion_sets() > 0) that folds is so for each of them, one below the other: the keys not in set s are NULL,
   and its column XTX_FUSE_MASK (*col -1) is xtx_sql_fusion_mask(). */
enum { XTX_FUSE_KEY, XTX_FUSE_SUM, XTX_FUSE_SUM0, XTX_FUSE_VALUE, XTX_FUSE_MASK, XTX_FUSE_MIN, XTX_FUSE_MAX };
typedef struct xtx_sql_fusion xtx_sql_fusion;
/* Can identical column expressions share a projection? -1 on allocation failure. */
int xtx_sql_repeatable(const char *sql);
/* For ordinary generated scans, preflight the shared base just once.
   xtx_sql_fuse still validates each complete statement before merging. */
int xtx_sql_fusible(const char *sql, int base_only);
/* ---- The plan of a design_fuse() block (plan.c) ----

   graph: for each of the n operations its kind, whether it sums over the rows (0 or 1; the planner knows it already of
   products, sums and means), the number of its inputs, and the inputs. An input from 0 up is an earlier operation; -1, -2, ... are the values from outside of the block, which
   the host numbers by identity. Kinds 3 to 17 are the arithmetic of the row programs (XTX_EXPR_*). An operation with
   arguments that its kind does not list below has them too as inputs, after those, or is XTX_OP_HOST with the
   operations that it reads. Two operations of one kind, not XTX_OP_HOST, with the same inputs are one operation: the
   host records only the first, when these are operations, numbers, or a grouping. */
#define XTX_PLAN_NONE INT_MIN	/* no input, no operation; NA_integer_ in R */
enum {
    XTX_OP_HOST = 0,		/* only the host knows what it does */
    XTX_OP_SAME = 32,		/* its input, unchanged */
    XTX_OP_COLUMN,		/* a vector as a matrix with one column */
    XTX_OP_TRANSPOSE,
    XTX_OP_INVERSE,
    XTX_OP_PRODUCT,		/* X B */
    XTX_OP_CROSS,		/* X'Y; X'X when they are the same */
    XTX_OP_GRAM,		/* X, w: X' diag(w) X; X alone: X'X */
    XTX_OP_GRAM_DIAGONAL,	/* X, w or X alone: the diagonal of that matrix */
    XTX_OP_QUADRATIC,		/* X, V: diag(X V X') */
    XTX_OP_SUM, XTX_OP_MEAN,	/* of all elements */
    XTX_OP_LOOKUP,		/* g, M: the row of M of the group of each row */
    XTX_OP_SWEEP,		/* X: each column with one number of its own */
    XTX_OP_VARYING,		/* X, g: do the columns of X vary within the groups? */
    XTX_OP_GROUP_COUNT, XTX_OP_ROW_COUNT, XTX_OP_COLSUM,
    XTX_OP_SELECTION,           /* host-validated matrix index on one result */
    XTX_OP_DIAGONAL,            /* main diagonal of a matrix result */
    XTX_OP_SOLVE,               /* default host solve with a right-hand side */
    XTX_OP_RIGHT_TRANSPOSE,     /* M times a transposed design D, operands M and D */
    XTX_OP_VECTOR,              /* a column viewed as a vector */
    XTX_OP_ROW_SCALE            /* ordinary D, w: candidate for row scaling, subject to host rank */
};
/* The state of an operation. Requested: its value stays. Done: it has a value. Fresh: that value was computed since the
   request that is running began. Declined: a step with it was refused, plan it apart. Dropped: it had a value in this
   request, and a step dropped it. An operation that is needed again after that gets a plan without passes, which is the
   last one, so that every other plan computes an operation for the first time or declines one: at most 3n + 1 plans
   including a separate refusal of streaming before a contraction. */
enum { XTX_OP_REQUESTED = 1, XTX_OP_DONE = 2, XTX_OP_FRESH = 4, XTX_OP_DECLINED = 8, XTX_OP_DROPPED = 16,
       XTX_OP_KEEP_PRODUCT = 32 };
/* A value from outside, or of an operation that is done. ndim 0: a number. rows and cols are 1 when they do not apply.
   design and scale: the numbers of d and w in diag(w) d, for XTX_VALUE_SCALED only. */
enum {
    XTX_VALUE_OTHER, XTX_VALUE_DOUBLE, XTX_VALUE_INTEGER, XTX_VALUE_LOGICAL,
    XTX_VALUE_DENSE,		/* a design in memory that is one matrix, without weights, with rows and columns */
    XTX_VALUE_DESIGN,		/* one that the structured kernels take */
    XTX_VALUE_COMBINED,		/* another design in memory: a sum of two, or some columns */
    XTX_VALUE_SCALED, XTX_VALUE_NUMERIC /* plain structured design without factors */
};
typedef struct { int type, ndim; xtx_len rows, cols; int design, scale; } xtx_value;
/* The steps, in the order to run them. A host that cannot do ROWS, PANEL, GRAM, PREDICT or COPY (a value out of the range of a
   kernel) marks the operations that the step computes as declined and asks for another plan. */
enum {
    XTX_STEP_AGAIN = 1,		/* 0: ask for another plan, with the values computed since */
    XTX_STEP_CONSTANT,		/* the operations XTX_OP_VARYING whose X has one value by group; comes first */
    XTX_STEP_COUNTS,		/* the counts that run last, which the queries before them can bring; comes first */
    XTX_STEP_ROWS,		/* gram, cross, sum (operations or -1), X, b, the instructions g, h and total (-1: none),
                                   the dimensions of the response, 1 for a sum of logicals, the number of inputs,
                                   store count, parallel arrays of targets, registers and ranks,
                                   the inputs, the instructions (three numbers each) */
    XTX_STEP_GRAM,		/* gram, X, w, then operation, Y, 0 for X' diag(w) Y or 1 for Y' diag(w) Y */
    XTX_STEP_PREDICT,		/* X b, diag(X V X') [, V for a projected product] */
    XTX_STEP_CALL,		/* run this operation */
    XTX_STEP_SCORES,		/* operation, S: S'S of the next step, where the caller gets S anyway */
    XTX_STEP_TOGETHER,		/* run these operations, in one query where possible */
    XTX_STEP_COPY,		/* operation, source Gram or equivalent projected diagonal */
    XTX_STEP_DROP,		/* nothing reads these values any more */
    XTX_STEP_PANEL,             /* design, beta, inputs, outputs, then arrays of output ids, kinds,
                                   expression roots (-1 for ones), dimensions, input ids, code triples */
    XTX_STEP_SELECTION,         /* design, selections, optional trailing diagonal of the same unweighted Gram */
    XTX_STEP_DIAGONAL,          /* diagonal result, design, weights or NONE */
    XTX_STEP_COLLECT,		/* turn the values of these requested operations into what the caller gets */
    XTX_STEP_SOLVE,             /* adjacent default solves on the same producer, in call order */
    XTX_STEP_CONTRACTION,       /* main diagonal result, M, D for diag(M D') */
    XTX_STEP_STREAM             /* main diagonal result, D, V for diag((D V) D') */
};
/* The names of the kinds (table 0), of the types of values (1) and of the steps (2), so that a host need not repeat
   their numbers: that of number k, or NULL. */
const char *xtx_plan_name(int table, int k);
/* Dispatch after the host resolves mutable selectors. Counts are distinct
   rows and columns. For whole axes nr = p and nc counts their union. */
const char *xtx_selection_strategy(xtx_len n, int p, int nr, int nc, int axes, int dense, int structured);
/* A plan as ints, to free(): 0, then for each step the count of numbers that follow, its kind and its numbers. NULL for
   a malformed graph or when memory runs out. value[n]: those of the operations that are done. recycle: a vector times a
   matrix scales its rows, as in R, not its columns, as in NumPy. Fills stage[n]: -1 for an operation that nothing needs,
   even for algebra, odd for sums over the rows. */
int *xtx_plan(int n, int m, const int *graph, const int *state, int outsides, const xtx_value *outside,
              const xtx_value *value, int recycle, int *stage, int *size);
int xtx_sql_column_limit(const char *dialect);
int xtx_sql_has_sets(const char *dialect);	/* GROUPING SETS, in one scan */
xtx_sql_fusion *xtx_sql_fuse(int n, const char *const *sql, const int *nlev, const int *const *lev,
                             const char *dialect);
void xtx_sql_fusion_free(xtx_sql_fusion *f);
int xtx_sql_fusion_statements(const xtx_sql_fusion *f);
const char *xtx_sql_fusion_sql(const xtx_sql_fusion *f, int k);
int xtx_sql_fusion_statement(const xtx_sql_fusion *f, int i);
int xtx_sql_fusion_columns(const xtx_sql_fusion *f, int i);
int xtx_sql_fusion_folds(const xtx_sql_fusion *f, int i);
int xtx_sql_fusion_sets(const xtx_sql_fusion *f, int i);
int xtx_sql_fusion_mask(const xtx_sql_fusion *f, int i, int s);
int xtx_sql_fusion_in_set(const xtx_sql_fusion *f, int i, int s, int j);
const char *xtx_sql_fusion_column(const xtx_sql_fusion *f, int i, int j, int *col, int *kind, int *null);

/* name as a quoted identifier (a copy). */
char *xtx_sql_quote(const char *name);
/* Whether `e` is a column read as a DOUBLE (within any parentheses), so that its square can be written as a product. */
int xtx_sql_is_column(const char *e);

/* Kinds of variable and types of their source column. */
enum { XTX_SQL_FACTOR = 1, XTX_SQL_LOGICAL = 2, XTX_SQL_NUMERIC = 3 };
enum { XTX_SQL_COL_OTHER = 0, XTX_SQL_COL_LOGICAL = 1, XTX_SQL_COL_TEXT = 2 /* character or ENUM */,
       XTX_SQL_COL_BOUNDED = 3 /* numeric, zero or 2^-128 <= abs(x) <= 2^128 */,
       XTX_SQL_COL_BINARY = 4 /* DuckDB VARCHAR, compare by bytes regardless of the source collation */,
       XTX_SQL_COL_INTEGER = 5 /* DuckDB integer of any width: levels are its digits */,
       XTX_SQL_COL_NUMBER = 6 /* DuckDB number of any type: levels are the digits of its whole values */ };

/* The description. */
typedef struct xtx_sql xtx_sql;
xtx_sql *xtx_sql_new(const char *select, const char *filter);
void xtx_sql_free(xtx_sql *g);
/* A variable (ids 1, 2, ... in the order added).  A factor or logical one has
   its source column `col` (raw name), the type `coltype` of that column and
   its number of levels; a numeric one nsql expressions over the source
   `s`, one per column.  Returns the id, 0 on failure. */
int xtx_sql_add_var(xtx_sql *g, int kind, const char *col, int coltype, int nlevels,
		    int nsql, const char *const *sql);
/* A part of a term (parts are 1, 2, ... in order added): its factor
   variables S (ids), its numeric columns M (names in the base statement,
   e.g. __xtx_v3), the strides of S (optional, NULL) and its number of
   design columns (0: the part has none and is left out of every sum).
   Returns the part number, 0 on failure. */
int xtx_sql_add_part(xtx_sql *g, int nS, const int *S, int nM, const char *const *M,
		     const double *strides, int ncols);
int xtx_sql_nparts(const xtx_sql *g);

/* Names in the base statement: the column of variable j, or of column u (from
   1) of a variable with k numeric columns, is __xtx_v<j> or __xtx_v<j>_<u>. */
char *xtx_sql_vname(int j, int k, int u);
/* The base statement: for each row used the keys __xtx_c<j> and the numeric
   columns of the variables, after the `extra` named expressions over the
   source (doubles, except those with asis[i] != 0).  With `native` a factor
   of numbers has the number itself, __xtx_k<j>, in place of its text. */
char *xtx_sql_base(const xtx_sql *g, int nextra, const char *const *names,
		   const char *const *exprs, const int *asis, int native);

/* A scan: many sums of the rows of a base statement at once, each an item
   (set U of factor variables, expression), in few statements.  Statement k
   (0-based) returns the cells (key columns __xtx_c<j>, after the `by`
   columns) and the sums __xtx_m1, __xtx_m2, ... .  With several sets in a
   statement, a column __xtx_gs (GROUPING() as an integer) tells them apart:
   the rows of set o (1-based within the statement) are those with
   __xtx_gs = mask[o - 1].  The item (ids from 1) is the column col (1-based:
   __xtx_m<col>) of the rows of set `owner` of its statement; the caller adds
   the rows of a set that is within a larger one. */
typedef struct xtx_sqlscan xtx_sqlscan;
/* `cells[j - 1]`: levels of variable j (at least 1).  `by`: base columns that
   split every sum. */
xtx_sqlscan *xtx_sqlscan_new(const char *base, int nvar, const int *cells, int nby,
			     const char *const *by);
void xtx_sqlscan_free(xtx_sqlscan *sc);
/* The database that the scan is for (default: DuckDB). Call before planning. */
void xtx_sqlscan_configure(xtx_sqlscan *sc, const char *dialect);
/* Add an item: the sum of `expr` (0 over no rows) within the cells of the
   variables U.  Returns its id, 0 on failure. */
int xtx_sqlscan_add(xtx_sqlscan *sc, int nU, const int *U, const char *expr);
/* Plan the statements (once; adding an item replans).  Returns their
   number, -1 on failure. */
int xtx_sqlscan_plan(xtx_sqlscan *sc);
const char *xtx_sqlscan_sql(xtx_sqlscan *sc, int k);
/* Number of sets of statement k and their GROUPING() masks (0, NULL: no
   __xtx_gs). */
int xtx_sqlscan_nmask(xtx_sqlscan *sc, int k);
const int *xtx_sqlscan_mask(xtx_sqlscan *sc, int k);
/* Statement (0-based), column and owner set (1-based) of item id. */
void xtx_sqlscan_item(xtx_sqlscan *sc, int id, int *stmt, int *col, int *owner);
/* The base statement and the columns that split the sums. */
const char *xtx_sqlscan_base(const xtx_sqlscan *sc);
int xtx_sqlscan_nitems(const xtx_sqlscan *sc);
/* The factor variables of the item's set (sorted); returns their number. */
int xtx_sqlscan_set(const xtx_sqlscan *sc, int id, const int **U);

/* Requests: the scan of a product of the design (parts as described,
   no missing-value terms: na = "omit").  The items carry a role the client
   reads them by: with (a, b) the parts s, t (1-based) of a Gram block, the
   part t and response k of X'y, the responses k, l of Y'Y (k >= l), the
   response k. */
enum { XTX_SQL_ROLE_N = 1,    /* rows */
       XTX_SQL_ROLE_SW,       /* sum of the weights */
       XTX_SQL_ROLE_NAW,      /* missing weights */
       XTX_SQL_ROLE_NAY,      /* missing responses: a = k */
       XTX_SQL_ROLE_SY,       /* sum of the first response (sum_y) */
       XTX_SQL_ROLE_GRAM = 7, /* a = s, b = t, s <= t */
       XTX_SQL_ROLE_XTY,      /* a = t, b = k */
       XTX_SQL_ROLE_YTY,      /* a = k, b = l */
       XTX_SQL_ROLE_TERM,     /* column sums of part a */
       XTX_SQL_ROLE_RANGE };  /* rows with a factor too large or small for plain products */
typedef struct {
    int nys;                  /* responses: SQL over the source, columns __xtx_y<k> */
    const char *const *ys;
    const char *w, *wy;       /* weights, response weights (NULL: none) */
    int gram, sum_y;
    int transpose, response_gram; /* request X'Y and Y'Y independently */
    const char *left, *right; /* optional pair of row scales for the Gram product */
    int diagonal;             /* emit only each part's square as a TERM item */
    int guard;                /* products that hold at the ends of the range of a double, one by one. Without it
				 they are plain, and where that could matter an item ROLE_RANGE counts the rows
				 that need the guard: unless it is 0, send the request again with the guard. */
} xtx_sql_moments_req;
xtx_sqlscan *xtx_sql_moments_scan(const xtx_sql *g, const xtx_sql_moments_req *q);
/* Role, a and b of item id of a scan made by a request (0 if none). */
void xtx_sqlscan_role(const xtx_sqlscan *sc, int id, int *role, int *a, int *b);
/* h7xr: predictions of a remote design (X B as SQL) */
/* The expression of each column of X B over the base statement, and the joins
   they read: each term adds N_t times the row of C_t B_t of the row's
   combined level, read off a list of values, tested level by level for
   sparse columns, or joined from a VALUES table on the keys (text factors).
   With `select` (B selects columns of the design) its zeros are not
   coefficients, so a column is the expression of its own term alone.  The
   description `g` (variables, parts) is borrowed and must outlive the
   object; the arrays given to the setters and to build() are borrowed until
   build() returns. */
typedef struct xtx_sqlpred xtx_sqlpred;
xtx_sqlpred *xtx_sqlpred_new(const xtx_sql *g, int select);
void xtx_sqlpred_free(xtx_sqlpred *q);
/* The build then makes a row of the design whose key is not a level (the table changed) an error of the database, with
   the text "new level of `column`: value". */
void xtx_sqlpred_strict(xtx_sqlpred *q);
/* Factor or logical variable j: its levels (text, in the order of the codes),
   and for a column of ENUM type (`is_enum`) the type's values `dict` (NULL:
   not known), whose position gives the code in constant time.  Returns 0 on
   failure. */
int xtx_sqlpred_levels(xtx_sqlpred *q, int j, int nlev, const char *const *levels,
		       int is_enum, int ndict, const char *const *dict);
/* Part t (as added to the description) of Lt combined levels, L the number of
   levels of each of its factors (first varying fastest), C its contrasts
   (Lt x ncols, column-major) and cols the rows of B (1-based) of its ncols
   design columns.  A part without columns needs no call.  Returns 0 on
   failure. */
int xtx_sqlpred_part(xtx_sqlpred *q, int t, int Lt, const int *L, const double *C, const int *cols);
/* The same with the index map of C's rows (Lt ints; see sterm) for C. */
int xtx_sqlpred_part_map(xtx_sqlpred *q, int t, int Lt, const int *L, const int *map, const int *cols);
/* Build for B (p x K, column-major).  Returns 0, -1 when memory runs out, or
   -2 when the description is incomplete (levels or a part's contrasts
   missing, a numeric column the variables do not have). */
int xtx_sqlpred_build(xtx_sqlpred *q, int K, int p, const double *B);
/* Expression k (0-based) and the joins (" LEFT JOIN ... ", or "") of the last build. */
const char *xtx_sqlpred_expr(const xtx_sqlpred *q, int k);
const char *xtx_sqlpred_joins(const xtx_sqlpred *q);


/* wby8: na.pass, DISTINCT/count queries.  Every statement is the text the R engine
   sent before; `select` is the source SELECT and `filter` the row filter (SQL strings of the host).  Column names
   are raw (quoted here). */
/* Condition "variable present (not NULL, not NaN) in a row" as SQL over the source `s`: for a factor or logical
   variable its column `col`; for a numeric one its `nsql` expressions `sql`; for one the host evaluates (any other kind),
   each of its `nin` input columns once (isdbl[i] != 0: a DOUBLE column, also tested for NaN), "TRUE" if none. */
char *xtx_sql_var_ok(int kind, const char *col, int nsql, const char *const *sql,
		     int nin, const char *const *inputs, const int *isdbl);
/* The conditions joined, each in parentheses, by AND ("TRUE" when none): all of a term's variables present. */
char *xtx_sql_all_ok(int n, const char *const *conds);
/* The filter of na.omit: the conditions that are not "TRUE", each once, joined as above ("TRUE" when none). */
char *xtx_sql_filter_ok(int n, const char *const *conds);
/* Which terms have a missing value in a row used: SUM(flag) AS __xtx_bad<k> for each term's condition (k from 1). */
char *xtx_sql_na_terms(const char *select, int nt, const char *const *conds);
/* Columns that the host computes from the rows of a source.  xtx_sql_eval_copy(): a table of the rows of `select` with a
   row number `key`, for a source without rowid.  Then, for the rows of table `from` (SQL) in the order of `key`:
   the columns `cols` of rows lo..hi (those with `filter`; NULL: all), after the row number, named `id`; and table
   `name`, the rows of `from` (without `key` if `own`) with columns `cols` of table `values`, in which `id` is the row
   number (NULL in the rows that it has not). */
char *xtx_sql_eval_copy(const char *name, const char *select, const char *key);
char *xtx_sql_eval_rows(const char *from, const char *key, const char *id, const char *filter,
			double lo, double hi, int ncols, const char *const *cols);
char *xtx_sql_eval_join(const char *name, const char *from, const char *key, int own,
			const char *values, const char *id, int ncols, const char *const *cols);
char *xtx_sql_drop_table(const char *name);
char *xtx_sql_rename_table(const char *from, const char *to);
/* MySQL and MariaDB, all or nothing: `name` becomes `old`, and the table `with` becomes `name`. */
char *xtx_sql_swap_table(const char *name, const char *old, const char *with);
char *xtx_sql_delete_table(const char *name);		/* (an error where there is no such table, or a view) */
char *xtx_sql_store(int kind, const char *name, const char *select, const char *filter, int ncols, const char *const *cols);
/* The rows of `select` where `cond` is true. */
char *xtx_sql_where(const char *select, const char *cond);
/* The constant of a DATE, from its text YYYY-MM-DD (NULL: another text). */
char *xtx_sql_date(const char *iso);
/* The number of rows of `select` (those with `filter`; NULL: all), and of those where expression `expr` is missing. */
char *xtx_sql_count(const char *select, const char *filter);
char *xtx_sql_count_missing(const char *select, const char *expr);
/* The statement that copies the rows of table or view `from` to a new temporary table `name` (raw names); no row if one of the
   n expressions `times` over the rows of `select` is a time in nanoseconds (DuckDB). */
char *xtx_sql_copy(const char *name, const char *from, const char *select, int n, const char *const *times);
/* The rows used, or `limit` of them (< 0: all): n expressions over the source, named `names` (raw names; NULL: as they
   are). */
char *xtx_sql_rows(const char *select, const char *filter, int n, const char *const *exprs,
		   const char *const *names, int limit);
/* Expression e minus a constant (xtx_center_shift()). */
char *xtx_sql_shift(const char *e, double shift);
/* The norms of n columns over the rows used: the sum of squares s<i> of each and its largest absolute value m<i>, which
   tells a column of zeros from one whose squares underflow (i from 1). */
char *xtx_sql_norms(const char *select, const char *filter, int n, const char *const *exprs);
/* The least and the greatest value of the integer column `key` of table `from` and the number of rows (SQL). */
char *xtx_sql_key_range(const char *key, const char *from);
/* SQLite: how the first value present in column `name` (raw name) of `select` is stored, "integer", "real", "text" or "blob",
   for a column without a declared type (an expression in a view or in CREATE TABLE AS). No row if every value is missing. */
char *xtx_sql_first_type(const char *select, const char *name);
/* Distinct values (`binary`: DuckDB VARCHAR flags or NULL, `alias`: one-column alias or NULL). */
char *xtx_sql_distinct(const char *select, const char *filter,
		       int ncols, const char *const *cols, const int *binary, const char *alias);
/* The distinct values of a column of numbers, in order, written as XTX_SQL_COL_NUMBER levels (column v). */
char *xtx_sql_numbers(const char *select, const char *filter, const char *col);
/* The types of n expressions over the rows of `select`, without reading them: a row each, with column_type (DuckDB). */
char *xtx_sql_types(const char *select, int n, const char *const *exprs);
/* The scan of a moments request with na.pass: bad[t] != 0 leaves part t (0-based) out of the Gram and X'y items. */
xtx_sqlscan *xtx_sql_moments_scan_na(const xtx_sql *g, const xtx_sql_moments_req *q, const int *bad);
/* ---- y0cf: column sums with group totals and missing-value terms ---- */
enum { XTX_SQL_ROLE_TOTAL = 20,   /* group total j (a = j, from 1): its sum */
       XTX_SQL_ROLE_TOTALNULL,    /* a = j: rows where total j is NULL (sum) */
       XTX_SQL_ROLE_BAD };        /* a = term k (from 1): rows where its factors are all present (sum) */
typedef struct {
    const char *group, *w;    /* SQL over the source; NULL: none */
    int ntotals;              /* SQL expressions summed within the groups (named __xtx_total<j>) */
    const char *const *totals;
    int nbad;                 /* terms with missing values (with a group): `bad_ok[i]` is the SQL that
                                 is true where all of term bad[i] (from 1) is present */
    const int *bad;
    const char *const *bad_ok;
    const int *use;           /* per part (parts 1, 2, ...): nonzero to sum it, 0 to leave it out of a
                                 scan with no group; NULL: all (a part with no columns never is) */
    int sumw;                 /* include the sum of the projected weights (SW) after NAW */
    const char *scale;        /* extra row scale, kept separate from w in weighted products */
} xtx_sql_colsums_req;
/* The scan of column sums, in the order of the client of R: the
   totals (role TOTAL, then TOTALNULL, for each), the rows, missing weights,
   the term indicators (BAD), then the sums of the parts (TERM). */
xtx_sqlscan *xtx_sql_colsums_scan_ex(const xtx_sql *g, const xtx_sql_colsums_req *q);
/* ---- the SQL of columns and statistics, for both hosts (sqltext.c) ---- */
/* A function of SQL expressions, with the rules for NULL, NaN and the infinities that the hosts promise: log, log2, log10,
   logb (x, base), log1p, plogis, pow (R's), power (NumPy's), greatest and least (of any number), * (as doubles), exp, sqrt, abs,
   the distributions of R with a location and a scale, isnan, isinf, isfinite and missing (never NULL), &, |, ! and ifelse of
   conditions, casts to double and text, and column (a raw name: the column of the source
   `s`).  Also the statements of one line about a source: table, schema, describe, rowid, enum
   and settings.  A number is written CAST('...' AS DOUBLE).  NULL: another name or number of arguments. */
char *xtx_sql_fn(const char *name, int n, const char *const *args);
/* The same, where a first argument that has guards of its own is computed once, by a lambda (DuckDB).  The other argument
   reads no column. */
char *xtx_sql_fn_once(const char *name, int n, const char *const *args);
/* The statement that creates a macro of DuckDB, by name: xtx_pnorm, xtx_qnorm, xtx_dnorm, xtx_pcauchy (which the functions of
   those names call), xtx_expm1, and xtx_round_digits, xtx_signif and xtx_pow10, which they call. */
char *xtx_sql_macro(const char *name);
/* round(x, digits) and signif(x, digits) of R, digit for digit, for a double `x`.  They call a macro, except for some digits. */
char *xtx_sql_round(const char *x, double digits);
char *xtx_sql_signif(const char *x, double digits);
/* A condition on the rows, from the operator `op` of R: "==", "!=", "<", "<=", ">" or ">=" between the expressions
   `a` and `b`, "%in%" with `b` the list of constants (it can be empty; nan_b: a missing value is one of them), or
   "is.na" (`b` unused).  R and NumPy compare nothing with NaN, and DuckDB puts NaN above every number: nan_a and nan_b
   tell that an operand can be NaN, which counts as missing.  Where an operand is missing, `missing` says what the
   condition is: XTX_SQL_NULL (R's NA); XTX_SQL_FILTER, NULL or false, as for a condition that only selects rows (its
   operands are compared bare, so that a scan can skip rows by the range of a column); XTX_SQL_NEVER, what NumPy says of
   NaN (false, and true for "!="; the operands are read as doubles).  NULL: an unknown operator. */
enum { XTX_SQL_NULL = 0, XTX_SQL_FILTER = 1, XTX_SQL_NEVER = 2 };
char *xtx_sql_condition(const char *op, const char *a, int nan_a, const char *b, int nan_b, int missing);
/* A statistic of the columns `x` in the rows of `source` (a name, or a SELECT in brackets), within the groups of `keys` if
   any: sum, mean, nobs, min, max, var, sd, mean_sd (the means, then the sds) or varying (one row: 1 where a column varies
   within a group, NULL where that is not known).  A value that is missing makes its statistic NULL, except for nobs.
   Columns k1, ..., v1, ..., n (the rows of the group), and before n:
     sw          of a weighted mean outside DuckDB: the sum of the weights, by which the host divides v (x / 0 is an error in
                 some databases);
     bad_weight  of a weighted var or sd: the rows with an invalid frequency weight;
     bad_key     of varying: the rows with a missing key.
   The host raises the errors for these, and for a missing k1, from the rows it reads.  `strict` is for a statement that a
   join or another statement reads instead: DuckDB raises them itself (elsewhere the host checks the levels first).
   `constant`: the columns are known not to vary.  NULL: an unknown statistic. */
typedef struct {
    const char *stat, *source, *filter;
    int nkeys; const char *const *keys;
    int nx; const char *const *x;
    const char *w;              /* NULL: none */
    int dialect, strict, constant;
    const int *text;            /* by key: return it as the text of the database (NULL: none) */
} xtx_sql_reduce_req;
char *xtx_sql_reduce(const xtx_sql_reduce_req *q);
/* The constants s, as text (or literals of the type `type`: DATE, TIME, TIMESTAMP), then x, as doubles, with ", " between them. */
char *xtx_sql_constants(int ns, const char *const *s, int nx, const double *x, const char *type);
/* n expressions with their (raw) names, for a SELECT; or, with `select`, the SELECT that adds them to its columns. */
char *xtx_sql_items(const char *select, int n, const char *const *exprs, const char *const *names);
/* The SELECT that reads Parquet files (DuckDB). */
char *xtx_sql_parquet(int n, const char *const *files);
/* The join of the rows `s` to `table` (a name, or a SELECT in brackets), which has a row by group, on its keys k1, ....  They
   hold the text of the database for the keys of `text` (NULL: none).  `count`: with the column ng, its number of rows. */
char *xtx_sql_join(const char *table, int n, const char *const *keys, const int *text, int count);
/* The items of a SELECT that read the columns v1, ... of that table, with their (raw) names, and with `count`, under that
   name, ng, or `found`: does the row have a group? */
char *xtx_sql_joined(int n, const char *const *names, const char *count, int found);
/* That join with a table of constants, on one key: n levels (SQL), and p numbers for each, level after level. */
char *xtx_sql_join_values(int n, const char *const *levels, int p, const double *x, const char *key, int text);
/* The rows by pair of a level of the keys `a` and one of the keys `b`, or by level of `a` (nb = 0).  One row: nc pairs that
   occur, lo and hi, the fewest and the most rows of one, ns, the pairs of one row, ng and nh, the levels of each side (with
   b), and bad: is a key missing?  With `edges`, a row by pair: the ranks i and j of the levels, ncell and bad. */
char *xtx_sql_cells(int dialect, const char *source, const char *filter, int na, const char *const *a,
                    int nb, const char *const *b, int edges);
/* One row: the aggregate what[i] of the expression x[i] over the rows used, as a<i>, then n, the rows.  sum: NULL or NaN if a
   value is NaN, but not if one is NULL, and 0 for no rows; sum_present and prod_present: of the values that are neither; null,
   missing, present: how many are NULL, are NULL or NaN, are neither; true and false: how many are present and not zero, or
   zero; min and max: of the values present, min_finite and max_finite of the finite ones (NULL: none).  NULL: an unknown
   aggregate. */
char *xtx_sql_aggregates(const char *select, const char *filter, int n, const char *const *what, const char *const *x);
/* One row: the sums of the products of the first k columns x and the others (k = 0: of all of them and themselves, the upper
   triangle), by column, as p1, ..., with n<i>, the values present in column i if its kind is 0 (1: it is never missing, 2: it
   is the constant 1), and n, the rows.  ids: the lookups by group whose number of groups is asked, as g1, ...; names (NULL, or
   "" for none) and groups: the name and the statement of the groups that the join of a lookup reads by that name. */
char *xtx_sql_products(const char *select, const char *filter, int n, const char *const *x, const int *kind, int k,
                       int ng, const char *const *ids, const char *const *names, const char *const *groups);
/* The Gram of the columns v<cols> of a statement by group (xtx_sql_reduce()): p1, ... (its upper triangle by column), n1, ...,
   the values present in each column, nr, the rows, and n, the groups.  scale > 0: each column divided first by the root of
   v<scale>, whose total and number of values present are here too, and `valid`, the groups where it is positive and finite:
   if that is not all of them, the products are not those of R or NumPy.  Sums and counts only, which xtx_sql_fuse() reads. */
char *xtx_sql_gram(const char *source, int p, const int *cols, int scale);
/* The sums v1, ... of the columns x by each of the `codes`, one grouping set each, g1, ... (never missing: the rows of set i
   are those with g<i>), and vn1, ..., the missing values.  A database without grouping sets reads b once for each, and MySQL
   refuses that where the source names a temporary table, unless b is in a WITH. */
char *xtx_sql_code_sums(const char *select, const char *filter, int ng, const char *const *codes, int nx, const char *const *x);
/* The cells of design_fuse(compress = TRUE), at most `limit` (DuckDB): k1, ..., the keys, n, the rows, m1, ..., the sums of
   products of the columns x (the factors of each, from 1, one after another, len[i] for the i-th), and valid1, ..., the
   values present in the columns `counted`. */
char *xtx_sql_cell_sums(const char *source, const char *filter, int nkeys, const char *const *keys,
                        const char *const *x, int nsums, const int *len, const int *factors,
                        int ncounted, const int *counted, double limit);
/* The builders of a text (xtx_sql_fn(), xtx_sql_reduce(), xtx_sql_count(), ...) by name, without their prefix: the one
   entry point of the hosts, so that a new builder needs no glue.  The arguments are in the order of the builder's (those of
   xtx_sql_reduce_req in the order above), each strings or numbers, with n = 0 for one that is absent; a dialect is its name.
   0, -1 when memory runs out, -2 for an unknown name or arguments that do not fit it. */
typedef struct { int n; const char *const *s; const double *x; } xtx_sql_arg;
int xtx_sql_text(const char *op, int na, const xtx_sql_arg *a, char **out);
/* end m6nd */

/* begin c190 */
/* (Python remote designs, if they need core declarations) */
/* end c190 */

#endif
