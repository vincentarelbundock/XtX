/*
 *  XtX core: the column-structured kernels of XtX, in plain C.
 *
 *  Nothing here depends on R or Python.  A host (the R package, the Python
 *  extension) describes a design as an sctx -- per term, the integer codes
 *  and contrast matrices of its factors and the columns of its numeric
 *  variables -- and calls the xtx_core_* functions on it.  The host also
 *  provides the few services the kernels need (the "host hooks" below):
 *  scratch memory, errors, and four BLAS routines.
 *
 *  This directory is the canonical copy.  r/src/core and python/src/core
 *  are copies made by `make sync` at the root of the repository: edit
 *  the files here.
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */
#ifndef XTX_CORE_H
#define XTX_CORE_H

#include <stddef.h>
#include <stdint.h>

/* Row counts and long offsets (R_xlen_t in R, Py_ssize_t in Python: both
   ptrdiff_t on the platforms either supports). */
typedef ptrdiff_t xtx_len;

/* ------------------------------------------------------------------------
   Host hooks: defined once by each host (r/src/host.c, python/src/host.c).

   xtx_alloc(): scratch memory that the host frees when the call into the
   core returns (R_alloc() in R); never returns NULL.  xtx_mark() and
   xtx_release() bracket scratch that can be freed early (vmaxget() and
   vmaxset() in R; a host may make them no-ops).  xtx_alloc() is never
   called inside a parallel region.

   xtx_error(): reports an error and does not return (Rf_error() in R).
   It is never called inside a parallel region.

   The BLAS routines take their scalars by value; the host forwards them
   to the Fortran BLAS it links (R's, or SciPy's in Python).
   ------------------------------------------------------------------------ */
void *xtx_alloc(size_t n, size_t size);
void *xtx_mark(void);
void xtx_release(void *mark);
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noreturn, format(printf, 1, 2)))
/* ------------------------------------------------------------------------
   Row-entry kernels: designs the structured kernels decline (rows.c) (xrtg, contract.c / rows.c / groups.c).
   ------------------------------------------------------------------------ */
/* begin xrtg */
/* end xrtg */

/* ------------------------------------------------------------------------
   Groupings: codes, grouped sums, crosstabs, lookups, nesting (groups.c) (a2yq, contract.c / rows.c / groups.c).
   ------------------------------------------------------------------------ */
/* begin a2yq */
/* end a2yq */

#endif
void xtx_error(const char *fmt, ...);

void xtx_dgemm(const char *transa, const char *transb, int m, int n, int k,
	       double alpha, const double *A, int lda, const double *B, int ldb,
	       double beta, double *C, int ldc);
void xtx_dgemv(const char *trans, int m, int n, double alpha, const double *A,
	       int lda, const double *x, int incx, double beta, double *y, int incy);
void xtx_dsyrk(const char *uplo, const char *trans, int n, int k, double alpha,
	       const double *A, int lda, double beta, double *C, int ldc);
double xtx_ddot(int n, const double *x, int incx, const double *y, int incy);
void xtx_dtrmm(const char *side, const char *uplo, const char *transa, const char *diag,
	       int m, int n, double alpha, const double *A, int lda, double *B, int ldb);

/* ------------------------------------------------------------------------
   Work splitting on several threads (OpenMP), shared by every kernel so
   that a result depends only on the problem's dimensions and the number of
   threads requested, never on the host.
   ------------------------------------------------------------------------ */

/* Ceiling division for nonnegative row counts and positive block sizes. */
static inline xtx_len xtx_block_count(xtx_len rows, xtx_len size)
{
    return rows == 0 ? 0 : 1 + (rows - 1) / size;
}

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

   xtx_reduce_threads(): T for a reduction over `rows` rows costing `work`
   multiply-adds in all, with accumulators of `acc` doubles.  One thread for
   small problems (fewer than XTX_RED_MIN_ROWS rows or XTX_RED_MIN_WORK
   multiply-adds per thread), and fewer threads when the extra accumulators
   would take more than XTX_RED_MAX_BYTES, or adding them up would cost more
   than a quarter of the work. */
#define XTX_RED_MIN_ROWS 8192
#define XTX_RED_MIN_WORK 2.5e5
#define XTX_RED_MAX_BYTES 268435456.0

static inline int xtx_reduce_threads(int requested, xtx_len rows, double work, double acc)
{
    int T = xtx_worker_count(requested, rows / XTX_RED_MIN_ROWS);
    while (T > 1) {
	double extra = (double) (T - 1) * acc;
	if (work >= XTX_RED_MIN_WORK * T && extra * sizeof(double) <= XTX_RED_MAX_BYTES &&
	    4.0 * extra <= work)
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

/* acc[0][j] += acc[1][j] + ... + acc[T - 1][j], in that order, j < len. */
static inline void xtx_combine(double **acc, int T, xtx_len len)
{
    if (T <= 1) return;
#ifdef _OPENMP
#pragma omp parallel for num_threads(T) schedule(static) if(len >= 65536)
#endif
    for (xtx_len j = 0; j < len; j++) {
	double s = acc[0][j];
	for (int t = 1; t < T; t++) s += acc[t][j];
	acc[0][j] = s;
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
	acc[t] = (double *) xtx_alloc(len > 0 ? len : 1, sizeof(double));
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

   A factor's codes are 1-based (1 .. nrc), or 0-based logicals (adj = 1:
   FALSE is 0, TRUE is 1).  Contrast matrices and numeric matrices are
   column-major; a numeric variable with nnc columns has them one after
   the other, n values each.
   ------------------------------------------------------------------------ */
#define SMAXC 32
#define BLOCK 2048

typedef struct {
    int L, ns, nf, nn, kc, count, off;
    const int *code[SMAXC];
    int fvar[SMAXC];     /* index of each factor's variable (shared across terms) */
    int fsel[SMAXC];     /* which contrast of that variable (1: full rank, 2: indicator), for the host */
    int adj[SMAXC], lstride[SMAXC], nrc[SMAXC], fnc[SMAXC], fstride[SMAXC];
    const double *cm[SMAXC];
    const double *num[SMAXC];
    int nvar[SMAXC];     /* index of each numeric's variable */
    int nnc[SMAXC], nstride[SMAXC];
    /* the components in the order they were added (the formula's): kind
       (0 factor, 1 numeric) and index among the factors or numerics */
    int ckind[SMAXC], cidx[SMAXC];
} sterm;

typedef struct {
    xtx_len n;
    int p, nt;
    sterm *t;
} sctx;

/* Building an sctx, term by term: xtx_core_term_begin() starts term t at
   column `off` with `count` columns, then each component is added in the
   order of the formula's variables.  xtx_core_term_end() sets the counts
   (or marks the term too large for the structured kernels: L = -1). */
void xtx_core_term_begin(sterm *T, int off, int count);
void xtx_core_term_factor(sterm *T, int var, int sel, const int *code, int logical,
			  const double *cm, int nrc, int fnc);
void xtx_core_term_numeric(sterm *T, int var, const double *x, int nnc);
void xtx_core_term_end(sterm *T);
/* The intercept: a term with no component. */
void xtx_core_term_intercept(sterm *T, int off);

/* Combined factor levels and numeric products of rows i0 .. i0 + nb - 1
   (F: nb ints; N: ns columns of BLOCK doubles). */
void term_block(const sterm *T, xtx_len n, xtx_len i0, int nb, int *F, double *N);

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

/* Can the structured kernels handle this design?  All factor codes
   present, all inputs finite, moments of a size that fits (`cap` doubles in
   all), and magnitudes bounded so that regrouping products cannot overflow
   or underflow.  scans[v] (one per variable of the design) are read when
   already set (state != 0) and filled otherwise, for the variables read. */
int xtx_core_struct_ok(const sctx *S, double cap, xtx_scan *scans);

/* The smallest non-zero and the largest absolute value of v (*mn: +Inf
   without a non-zero value; *mx: 0 for all zeros); 0 when a value is not
   finite (*mn and *mx are then undefined). */
int xtx_core_range_scan(const double *v, xtx_len len, double *mn, double *mx);
/* Are all values finite? */
int xtx_core_all_finite(const double *v, xtx_len n);
/* A lower bound on the absolute value of every non-zero entry of X. */
double xtx_core_min_nonzero(const sctx *S);

/* ------------------------------------------------------------------------
   Kernels.  `nthreads`: the threads requested; results are the same for a
   given number on any host.
   ------------------------------------------------------------------------ */

/* G = [X Y]' diag(w) [X Y], (p + K) x (p + K), column-major; w (n) and Y
   (n x K) may be NULL (K = 0). */
void xtx_core_struct_gram(const sctx *S, const double *w, const double *Y, int K,
			  int nthreads, double *G);

/* Moments of X'Y (Y n x K; NULL: a column of ones, K = 1): mom[t] holds
   L_t * ns_t * K doubles, [L, ns, K], the sums of N[u] Y[, k] by level. */
void xtx_core_struct_xty(const sctx *S, const double *Y, int K, int nthreads, double **mom);

/* o = X B (n x K) from per-term tables P[t] = C_t B_t, [L_t, ns_t, K]. */
void xtx_core_struct_mult(const sctx *S, const double *const *P, int K, int nthreads, double *o);

/* o = diag(X S X') (n) for S symmetric, from tables (see structured.c):
   Sdd (qd x qd, the dense part), A[t] [qd, L_t, ns_t], Mself[t]
   [L_t, ns_t, ns_t], and for each pair j = (pairs[2j], pairs[2j + 1]) of
   terms with factors, s < t, Mpair[j] [L_s, L_t, ns_s, ns_t]. */
void xtx_core_struct_quad(const sctx *S, const double *Sdd, const double *const *A,
			  const double *const *Mself, int np, const int *pairs,
			  const double *const *Mpair, int nthreads, double *o);

/* The columns of the dense part (terms with one level), in the order the
   quadratic kernel expects Sdd: returns qd and writes their global 0-based
   columns to cols (p ints) when not NULL. */
int xtx_core_dense_columns(const sctx *S, int *cols);

/* A' B for two designs without factors (p_A x p_B). */
void xtx_core_numeric_gram(const sctx *A, const sctx *B, int nthreads, double *out);

/* One mode of a product with a Kronecker product of contrasts: X is l x R,
   A l x ka, B l x kb or NULL (kb = 1); o (R x ka kb) gets
   sum_a X[a, r] A[a, i] B[a, j] at column i + ka j. */
void xtx_core_kron_mode(const double *X, xtx_len R, int l, const double *A, int ka,
			const double *B, int kb, double *o);
/* Does every row of the l x k matrix A have at most one non-zero entry?
   Then col[a] (-1 for none) and val[a] for each row. */
int xtx_core_selection(const double *A, int l, int k, int *col, double *val);
/* X k x R contracted with a selection: o (R x l), o[r, a] = val[a] X[col[a], r]. */
void xtx_core_selection_mode(const double *X, xtx_len R, int k, int l, const int *col,
			     const double *val, double *o);

/* The dense model matrix X (n x p, column-major; every entry is written):
   X[i, off_t + colmap_t[u, k]] = N_t(i)[u] * C_t[F_t(i), k], each entry
   the product of its components' values (numeric values and contrast
   entries) in the order formulaic multiplies them: the product of the
   components with several columns, in the order they were added, times
   the product of the components with one column, in that order:
   ((m_1 m_2) ...) ((s_1 s_2) ...). (The R package has its own fill, in
   the order of R's model.matrix().) */
void xtx_core_fill(const sctx *S, int nthreads, double *X);

/* Column j (0-based) of the dense matrix, all n rows, into dst (n doubles):
   the values of xtx_core_fill(), bit for bit. */
void xtx_core_fill_column(const sctx *S, int j, double *dst);

/* Sums by group.  For each of nk groupings (codes[k], 1..G[k], no missing
   code), the Q x G[k] matrix mats[k] (zeroed by the caller) of weighted
   sums by group: row 0 the sums of w, then each term's moments [L, ns]
   (terms with no component skipped), then the K columns of Y.  pairs (np
   of them, 0-based indices into codes) get the dense G_a x G_b crosstabs
   of w in cross[q] (zeroed by the caller; NULL when np = 0).  S may have
   no term (nt = 0; S->n the rows).  Returns Q. */
int xtx_core_gsum_rows(const sctx *S);
void xtx_core_struct_gsum(const sctx *S, int nk, const int *const *codes, const int *G,
			  const double *w, const double *Y, int K, int np, const int *pa,
			  const int *pb, int nthreads, double **mats, double **cross);

/* ------------------------------------------------------------------------
   Contraction: finished products from the moments (contract.c) (3fya, contract.c / rows.c / groups.c).
   ------------------------------------------------------------------------ */
/* begin 3fya */
/* Finished products from the moments of the kernels above: each calls the
   moment kernel and contracts its result with the factors' contrast
   matrices (sterm.cm), one Kronecker mode at a time.  Scratch is
   xtx_alloc()ed.  A matrix is column-major. */

/* out = X'Y (p x K); Y n x K, or NULL: the column sums of X (K = 1). */
void xtx_core_xty(const sctx *S, const double *Y, int K, int nthreads, double *out);

/* o = X B (n x K), B p x K. */
void xtx_core_mult(const sctx *S, const double *B, int K, int nthreads, double *o);

/* o = diag(X V X') (n), V p x p finite.  Returns 0, leaving o untouched,
   when the tables of the factors' terms would hold more than `cap` doubles
   (the caller then uses a row kernel). */
int xtx_core_quad(const sctx *S, const double *V, double cap, int nthreads, double *o);

/* Is the design wide with few non-zeros per row, so that a row kernel
   beats xtx_core_quad()?  The maximum support over all levels, so that
   the answer is the same on a subset of rows. */
int xtx_core_quad_sparse_rows(const sctx *S);

/* o = the G x p sums of the design's columns within groups, from the
   Q x G cells of xtx_core_struct_gsum() (M, leading dimension ldm >= Q;
   the rows after those of the terms, the sums of Y, are ignored). */
void xtx_core_gsum_contract(const sctx *S, const double *M, int ldm, int G, double *o);
/* end 3fya */

#endif
