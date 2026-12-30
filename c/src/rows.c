/*
 *  XtX core: row-entry kernels for designs the structured kernels decline
 *  (Kata xrtg; see xtx_core.h).
 *
 *  Row i of the dense matrix is the intercept followed, for each term, by
 *  the product of its components' columns (numeric columns and contrast
 *  columns), the first component varying fastest.  row_entries() lists
 *  the columns of row i that can be non-zero, with their values: each value
 *  is computed with the multiplications of the host's dense fill, in its
 *  order, so that it equals the dense matrix's entry bit for bit.  The
 *  order is a parameter because the hosts differ: R's model.matrix()
 *  multiplies the components one after the other, each new value times the
 *  running product (XTX_ROWS_SEQUENTIAL); formulaic multiplies the
 *  components with several columns, then those with one, and the two
 *  products (XTX_ROWS_FORMULAIC; see xtx_core_fill()).  A missing factor
 *  code makes every column of the term the host's missing value (`na`).
 *
 *  Zero contrast entries are skipped only when that cannot change the
 *  result: when every value in the term is finite and the running products
 *  cannot overflow (a bound is checked row by row).  Otherwise every column
 *  of the term is listed, so that 0 * Inf gives NaN as in the dense matrix.
 *  With `force`, every column of the row is listed.
 *
 *  A Jacobian row is s1[i] * x1_i + s2[i] * x2_i, where x1 and x2 are rows
 *  of two designs with the same columns (s2 and x2 optional).  Entries of
 *  the two designs are combined column by column, with the same arithmetic
 *  as the dense Jacobian, before any product is taken.  Each kernel first
 *  leaves out the terms that cannot change its result: those that cancel
 *  in both designs, and those without a selected column (needed_terms()).
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <float.h>
#include <math.h>
#include "xtx_core.h"
#ifdef _OPENMP
#include <omp.h>
#endif

#define SAFE_BOUND (DBL_MAX / 16)

/* XTX_RED_MIN_ROWS (xtx_core.h): changed by the tests only */
xtx_len xtx_red_min_rows = 8192;

xtx_len xtx_set_min_chunk_rows(xtx_len rows)
{
    xtx_len old = xtx_red_min_rows;
    xtx_red_min_rows = rows > 0 ? rows : 1;
    return old;
}

#define REDUCTION_BUDGET (1024.0 * XTX_RED_MIN_ROWS)

int xtx_thread_id(void)
{
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

/* Not OpenMP's present maximum alone: a package that sets it to one for the
   whole process (mgcv::gam() does) must not undo a number that the user gave.
   The default of xtx_threads() follows it. */
int xtx_max_threads(void)
{
    int most = 1;
#ifdef _OPENMP
    const char *set = getenv("OMP_NUM_THREADS");
    long given = set ? strtol(set, NULL, 10) : 0; /* (the first of a list: the outer level) */
    if (given < 1 || given > INT_MAX) given = omp_get_num_procs();
    most = omp_get_max_threads();
    if (given > most) most = (int) given;
#endif
    const char *limit = getenv("OMP_THREAD_LIMIT");
    long m = limit ? strtol(limit, NULL, 10) : 0;
    if (m > 0 && m < most) most = (int) m;
    return most > 1 ? most : 1;
}

#ifdef __linux__
#define GROUP_PATH 4096  /* (strict C has no PATH_MAX) */

/* Up to two numbers of a file ("max", no limit, reads as none). */
static int read_numbers(const char *file, double *a, double *b)
{
    FILE *f = fopen(file, "r");
    if (!f) return 0;
    int k = fscanf(f, "%lf %lf", a, b);
    fclose(f);
    return k > 0 ? k : 0;
}

/* The smallest quota of a group and of those that hold it.  In a container the
   path may be the host's, whose directories do not exist: only the root does. */
static double group_quota(const char *root, const char *controller, char *path, int v2)
{
    double least = INFINITY;
    char file[2 * GROUP_PATH + 128];
    for (;;) {
	double quota = -1, period = 0;
	int k;
	if (v2) {
	    snprintf(file, sizeof file, "%s%s/cpu.max", root, path);
	    k = read_numbers(file, &quota, &period) == 2;
	} else {
	    double none;
	    snprintf(file, sizeof file, "%s/%s%s/cpu.cfs_quota_us", root, controller, path);
	    k = read_numbers(file, &quota, &none) == 1;
	    snprintf(file, sizeof file, "%s/%s%s/cpu.cfs_period_us", root, controller, path);
	    k = k && read_numbers(file, &period, &none) == 1;
	}
	if (k && quota > 0 && period > 0 && quota / period < least) least = quota / period;
	char *up = strrchr(path, '/');
	if (!up) return least;
	*up = 0;
    }
}
#endif

double xtx_cpu_quota(const char *groups, const char *root)
{
    double least = INFINITY;
#ifdef __linux__
    FILE *f = fopen(groups, "r");
    if (!f) return least;
    char line[GROUP_PATH + 128];
    while (fgets(line, sizeof line, f)) {  /* number:controllers:path */
	line[strcspn(line, "\n")] = 0;
	char *names = strchr(line, ':'), *path = names ? strchr(names + 1, ':') : NULL;
	if (!path) continue;
	*names++ = 0;
	*path++ = 0;
	if (!strcmp(path, "/")) *path = 0;
	double q = INFINITY;
	if (!*names) q = group_quota(root, "", path, 1);
	else {
	    int cpu = 0;
	    char list[128];
	    snprintf(list, sizeof list, "%s", names);
	    for (char *s = strtok(list, ","); s; s = strtok(NULL, ",")) cpu |= !strcmp(s, "cpu");
	    if (cpu) q = group_quota(root, "cpu", path, 0);  /* (a link to cpu,cpuacct when they go together) */
	}
	if (q < least) least = q;
    }
    fclose(f);
#else
    (void) groups; (void) root;
#endif
    return least;
}

int xtx_threads(double n, int most)
{
    double m = most;
    if (isnan(n)) {
	static double quota = 0;  /* (read once, by the host's main thread) */
	const char *set = getenv("OMP_NUM_THREADS");
#ifdef _OPENMP
	if (omp_get_max_threads() < m) m = omp_get_max_threads();
#endif
	m = ceil(m / 2);
	if (m > 1 && !(set && *set)) {
	    if (quota == 0) quota = xtx_cpu_quota("/proc/self/cgroup", "/sys/fs/cgroup");
	    if (quota < m) m = floor(quota);
	}
    } else if (n >= 1) m = n < m ? n : m;
    else if (n > 0) m = ceil(m * n);
    return m > 1 ? (int) m : 1;
}

/* The host's hook covers a BLAS with threads of its own. A BLAS with OpenMP
   threads stays on one inside a parallel region, but not in a loop that
   runs on the calling thread alone: set OpenMP's own count for it. */
int xtx_blas_begin(void)
{
    int threads = 1;
    if (xtx_blas_threads) xtx_blas_threads(1);
#ifdef _OPENMP
    if (!omp_in_parallel()) threads = omp_get_max_threads();
    if (threads > 1) omp_set_num_threads(1);
#endif
    return threads;
}

void xtx_blas_end(int threads)
{
#ifdef _OPENMP
    if (threads > 1) omp_set_num_threads(threads);
#else
    (void) threads;
#endif
    if (xtx_blas_threads) xtx_blas_threads(0);
}

/* Preserve the reduction order: subdivide each original chunk, never
   repartition the rows among workers. Only poll after all workers join.
   With no host hook each worker visits its chunk in one call. */
void xtx_reduce_batches(xtx_len n, int T, int partition, int unit, double work, xtx_batch_fn run, void *ctx)
{
    /* Group sums can stop within a block, unlike BLAS products.
       Keep the original block boundaries between workers either way. */
    xtx_len blocks = xtx_block_count(n, unit);
    if (T > 1) {
        xtx_len longest = xtx_block_count(xtx_block_count(n, partition), T) * (partition / unit);
        if (longest < blocks) blocks = longest;
    }
    xtx_len step = blocks;
    if (xtx_check_interrupt) {
        /* About 8 million operations per worker, at least one block.
           Tests lower the budget along with the minimum chunk size. */
        double budget = REDUCTION_BUDGET;
        if (work < 1.0) work = 1.0;
        if (blocks * work * unit > budget) {
            step = (xtx_len) (budget / (work * unit));
            if (step < 1) step = 1;
        }
    }
    for (xtx_len b = 0; b < blocks; b += step) {
        if (T == 1) {
            xtx_len end = b + step >= blocks ? n : (b + step) * unit;
            run(ctx, 0, b * unit, end, b == 0, end == n);
        } else {
            int t, blas = xtx_blas_begin();
#ifdef _OPENMP
#pragma omp parallel for num_threads(T) schedule(static)
#endif
            for (t = 0; t < T; t++) {
                xtx_len start = xtx_chunk_start(n, T, t, partition) + b * unit;
                xtx_len limit = xtx_chunk_start(n, T, t + 1, partition);
                xtx_len end = start + step * unit;
                /* Even an empty chunk must initialize its accumulator
                   before the final sum (more workers than blocks). */
                if (b == 0 || start < limit)
                    run(ctx, t, start, end < limit ? end : limit, b == 0, end >= limit);
            }
            xtx_blas_end(blas);
        }
        if (step < blocks) xtx_check_interrupt();
    }
}

void xtx_sums_init(xtx_sums *S, xtx_len rows, double work, int count, double *const *part, const xtx_len *len)
{
    double cells = 0;
    memset(S, 0, sizeof *S);
    for (int a = 0; a < count; a++) cells += (double) len[a];
    double every = ceil(fmax(1.0, 128.0 * cells / fmax(1.0, work) / BLOCK)) * BLOCK;
    if (!(cells > 0) || !(every < (double) rows)) return;
    S->every = (xtx_len) every;
    S->count = count;
    S->part = (double **) xtx_alloc((size_t) count, sizeof(double *));
    S->total = (double **) xtx_alloc((size_t) count, sizeof(double *));
    S->len = (xtx_len *) xtx_alloc((size_t) count, sizeof(xtx_len));
    double *buf = (double *) xtx_alloc((size_t) cells, sizeof(double));
    for (int a = 0; a < count; a++) {
	S->part[a] = part[a];
	S->total[a] = buf;
	S->len[a] = len[a];
	buf += len[a];
    }
}

static void sums_flush(xtx_sums *S)
{
    for (int a = 0; a < S->count; a++) {
	double *restrict total = S->total[a], *restrict part = S->part[a];
	xtx_len len = S->len[a], j;
	if (!S->started) for (j = 0; j < len; j++) total[j] = 0.0;
	for (j = 0; j < len; j++) total[j] += part[j];
	for (j = 0; j < len; j++) part[j] = 0.0;
    }
    S->started = 1;
    S->rows = 0;
}

void xtx_sums_add(xtx_sums *S, xtx_len rows)
{
    if (S->every && (S->rows += rows) >= S->every) sums_flush(S);
}

void xtx_sums_end(xtx_sums *S)
{
    if (!S->started) return;
    sums_flush(S);
    for (int a = 0; a < S->count; a++) memcpy(S->part[a], S->total[a], sizeof(double) * (size_t) S->len[a]);
}

xtx_sums *xtx_sums_new(xtx_len rows, int T, double work, double *const *acc, xtx_len len)
{
    xtx_sums *S = (xtx_sums *) xtx_alloc((size_t) T, sizeof(xtx_sums));
    for (int t = 0; t < T; t++)
	xtx_sums_init(&S[t], xtx_chunk_start(rows, T, t + 1, 1) - xtx_chunk_start(rows, T, t, 1), work, 1, &acc[t], &len);
    return S;
}

#define DENSE_BLOCK 64

typedef struct {
    int isfac, adj, nrc, nc, stride;
    const int *code;
    const double *cm;
    const int *cmap;     /* index map (cm NULL) */
    const double *num;
    const xtx_crows *cr;
} rcomp;

typedef struct {
    int ncomp, off, count;
    double work;  /* what listing its entries visits, even on an all-zero row */
    int simple;   /* numeric components of one column each: one entry */
    int onefac;   /* the factor of a term of one factor and one-column numeric components, or -1 */
    rcomp comp[SMAXC];
} rterm;

struct xtx_rows {
    sctx design;
    xtx_len n;
    int p, nterm, order;
    double scan_work;  /* the sum of the work of the terms */
    double na;
    rterm *term;
};

/* The sparse rows of a contrast matrix (nrc x nc, column-major). */
static const xtx_crows *build_crows(const double *cm, int nrc, int nc)
{
    xtx_len len = (xtx_len) nrc * nc, nnz = 0;
    for (xtx_len e = 0; e < len; e++)
	if (cm[e] != 0.0) nnz++;
    xtx_crows *cr = (xtx_crows *) xtx_alloc(1, sizeof(xtx_crows));
    double *start = (double *) xtx_alloc((size_t) nrc + 1, sizeof(double));
    int *col = (int *) xtx_alloc(nnz > 0 ? nnz : 1, sizeof(int));
    double *val = (double *) xtx_alloc(nnz > 0 ? nnz : 1, sizeof(double));
    double *rowmax = (double *) xtx_alloc(nrc > 0 ? nrc : 1, sizeof(double));
    int *rowbad = (int *) xtx_alloc(nrc > 0 ? nrc : 1, sizeof(int));
    nnz = 0;
    for (int r = 0; r < nrc; r++) {
	start[r] = (double) nnz;
	rowmax[r] = 0.0;
	rowbad[r] = 0;
	for (int j = 0; j < nc; j++) {
	    double x = cm[r + (xtx_len) j * nrc];
	    if (!isfinite(x)) rowbad[r] = 1;
	    else if (fabs(x) > rowmax[r]) rowmax[r] = fabs(x);
	    if (x != 0.0) {
		col[nnz] = j;
		val[nnz++] = x;
	    }
	}
    }
    start[nrc] = (double) nnz;
    cr->start = start; cr->col = col; cr->val = val; cr->rowmax = rowmax; cr->rowbad = rowbad;
    return cr;
}

/* The sparse rows of an index map: one entry 1 per mapped level. */
static const xtx_crows *build_crows_map(const int *map, int nrc)
{
    xtx_crows *cr = (xtx_crows *) xtx_alloc(1, sizeof(xtx_crows));
    double *start = (double *) xtx_alloc((size_t) nrc + 1, sizeof(double));
    int *col = (int *) xtx_alloc(nrc > 0 ? nrc : 1, sizeof(int));
    double *val = (double *) xtx_alloc(nrc > 0 ? nrc : 1, sizeof(double));
    double *rowmax = (double *) xtx_alloc(nrc > 0 ? nrc : 1, sizeof(double));
    int *rowbad = (int *) xtx_alloc(nrc > 0 ? nrc : 1, sizeof(int));
    int nnz = 0;
    for (int r = 0; r < nrc; r++) {
	start[r] = (double) nnz;
	rowbad[r] = 0;
	rowmax[r] = map[r] >= 0 ? 1.0 : 0.0;
	if (map[r] >= 0) {
	    col[nnz] = map[r];
	    val[nnz++] = 1.0;
	}
    }
    start[nrc] = (double) nnz;
    cr->start = start; cr->col = col; cr->val = val; cr->rowmax = rowmax; cr->rowbad = rowbad;
    return cr;
}

xtx_rows *xtx_rows_new(const sctx *S, int order, double na)
{
    xtx_rows *K = (xtx_rows *) xtx_alloc(1, sizeof(xtx_rows));
    K->design = *S;
    K->n = S->n;
    K->p = S->p;
    K->order = order;
    K->na = na;
    K->nterm = S->nt;
    K->scan_work = 0.0;
    K->term = (rterm *) xtx_alloc(S->nt > 0 ? S->nt : 1, sizeof(rterm));
    for (int t = 0; t < S->nt; t++) {
	const sterm *T = &S->t[t];
	rterm *R = &K->term[t];
	R->ncomp = T->nf + T->nn;
	R->work = 1.0 + T->nf;
	R->off = T->off;
	R->count = T->count;
	int stride = 1;
	for (int c = 0; c < R->ncomp; c++) {
	    rcomp *C = &R->comp[c];
	    memset(C, 0, sizeof(rcomp));
	    int j = T->cidx[c];
	    if (T->ckind[c] == 0) {
		C->isfac = 1;
		C->code = T->code[j];
		C->adj = T->adj[j];
		C->cm = T->cm[j];
		C->cmap = T->cmap[j];
		C->nrc = T->nrc[j];
		C->nc = T->fnc[j];
		C->cr = C->cm ? build_crows(C->cm, C->nrc, C->nc) : build_crows_map(C->cmap, C->nrc);
	    } else {
		C->num = T->num[j];
		C->nc = T->nnc[j];
		/* entries_range scans every numeric column before it
		   knows whether a factor has an empty contrast row. */
		R->work += C->nc;
	    }
	    C->stride = stride;
	    stride *= C->nc;
	}
	R->simple = R->ncomp > 0;
	R->onefac = -1;
	int nfac = 0, wide = 0;
	for (int c = 0; c < R->ncomp; c++) {
	    if (R->comp[c].isfac) {
		nfac++;
		R->onefac = c;
	    } else if (R->comp[c].nc != 1) wide = 1;
	}
	R->simple = R->ncomp > 0 && nfac == 0 && !wide;
	if (nfac != 1 || wide) R->onefac = -1;
	K->scan_work += R->work;
    }
    return K;
}

/* The level (0-based row of the contrast matrix) of a factor's code at row
   i, or -1 when it is missing or out of range. */
static inline int level_of(const rcomp *C, xtx_len i)
{
    int code = C->code[i];
    if (code == INT_MIN) return -1;
    int r = code - 1 + C->adj;
    return r >= 0 && r < C->nrc ? r : -1;
}

/* The entries of terms t0 .. t1 - 1 of row i. */
static int entries_range(const xtx_rows *K, xtx_len i, int force, int t0, int t1, int *cols,
			 double *vals)
{
    int m = 0;
    for (int t = t0; t < t1; t++) {
	const rterm *T = &K->term[t];
	int nc = T->ncomp;
	if (nc == 0) {	/* the intercept */
	    for (int j = 0; j < T->count; j++) {
		cols[m] = T->off + j;
		vals[m++] = 1.0;
	    }
	    continue;
	}

	/* missing codes; can zero contrast entries be skipped safely? */
	int na = 0, dense = force;
	int lev[SMAXC];
	double bound = 1.0;
	for (int c = 0; c < nc; c++) {
	    const rcomp *C = &T->comp[c];
	    if (C->isfac) {
		int r = level_of(C, i);
		lev[c] = r;
		if (r < 0) {
		    na = 1;
		    continue;
		}
		if (C->cr->rowbad[r]) dense = 1;
		else bound *= (C->cr->rowmax[r] > 1.0 ? C->cr->rowmax[r] : 1.0);
	    } else {
		double mx = 0.0;
		for (int j = 0; j < C->nc; j++) {
		    double v = C->num[i + (xtx_len) j * K->n];
		    if (!isfinite(v)) dense = 1;
		    else if (fabs(v) > mx) mx = fabs(v);
		}
		bound *= (mx > 1.0 ? mx : 1.0);
	    }
	}
	if (na) {
	    for (int j = 0; j < T->count; j++) {
		cols[m] = T->off + j;
		vals[m++] = K->na;
	    }
	    continue;
	}
	/* every running product is at most `bound` in absolute value */
	if (!(bound < SAFE_BOUND)) dense = 1;

	int nch[SMAXC], pos[SMAXC];
	int empty = 0;
	for (int c = 0; c < nc; c++) {
	    const rcomp *C = &T->comp[c];
	    pos[c] = 0;
	    if (C->isfac)
		nch[c] = dense ? C->nc : (int) (C->cr->start[lev[c] + 1] - C->cr->start[lev[c]]);
	    else
		nch[c] = C->nc;
	    if (nch[c] == 0) empty = 1;
	}
	if (empty) continue;

	/* odometer, first component fastest */
	for (;;) {
	    double val = 0.0, vm = 0.0, vs = 0.0;
	    int hm = 0, hs = 0, idx = 0;
	    for (int c = 0; c < nc; c++) {
		const rcomp *C = &T->comp[c];
		int col;
		double v;
		if (C->isfac) {
		    if (dense) {
			col = pos[c];
			v = C->cm ? C->cm[lev[c] + (xtx_len) col * C->nrc]
			    : C->cmap[lev[c]] == col ? 1.0 : 0.0;
		    } else {
			xtx_len e = (xtx_len) C->cr->start[lev[c]] + pos[c];
			col = C->cr->col[e];
			v = C->cr->val[e];
		    }
		} else {
		    col = pos[c];
		    v = C->num[i + (xtx_len) col * K->n];
		}
		if (K->order == XTX_ROWS_SEQUENTIAL) {
		    /* new value times running product */
		    val = (c == 0) ? v : v * val;
		} else if (C->nc == 1) {
		    vs = hs ? vs * v : v;
		    hs = 1;
		} else {
		    vm = hm ? vm * v : v;
		    hm = 1;
		}
		idx += col * C->stride;
	    }
	    if (K->order != XTX_ROWS_SEQUENTIAL) val = hm ? (hs ? vm * vs : vm) : vs;
	    cols[m] = T->off + idx;
	    vals[m++] = val;
	    int c = 0;
	    while (c < nc && ++pos[c] == nch[c]) {
		pos[c] = 0;
		c++;
	    }
	    if (c == nc) break;
	}
    }
    return m;
}

/* The entries of row i of a term of one factor and one-column numeric
   variables when its zero contrast entries can be skipped, as
   entries_range() lists them (the same checks, bound and products, in the
   same order); -1 when they cannot (a missing code, a value that is not
   finite, a bound too large): entries_range() then lists them. */
static int factor_entries(const xtx_rows *K, const rterm *T, xtx_len i, int *cols, double *vals)
{
    int nc = T->ncomp;
    const rcomp *F = &T->comp[T->onefac];
    int r = level_of(F, i);
    if (r < 0 || F->cr->rowbad[r]) return -1;
    double bound = 1.0;
    for (int c = 0; c < nc; c++) {
	const rcomp *C = &T->comp[c];
	if (C->isfac) {
	    bound *= (C->cr->rowmax[r] > 1.0 ? C->cr->rowmax[r] : 1.0);
	} else {
	    double v = C->num[i];
	    if (!isfinite(v)) return -1;
	    double mx = fabs(v);
	    bound *= (mx > 1.0 ? mx : 1.0);
	}
    }
    if (!(bound < SAFE_BOUND)) return -1;
    xtx_len e0 = (xtx_len) F->cr->start[r], e1 = (xtx_len) F->cr->start[r + 1];
    int m = 0;
    for (xtx_len e = e0; e < e1; e++) {
	double val = 0.0, vm = 0.0, vs = 0.0;
	int hm = 0, hs = 0;
	for (int c = 0; c < nc; c++) {
	    const rcomp *C = &T->comp[c];
	    double v = C->isfac ? F->cr->val[e] : C->num[i];
	    if (K->order == XTX_ROWS_SEQUENTIAL) {
		val = (c == 0) ? v : v * val;
	    } else if (C->nc == 1) {
		vs = hs ? vs * v : v;
		hs = 1;
	    } else {
		vm = hm ? vm * v : v;
		hm = 1;
	    }
	}
	if (K->order != XTX_ROWS_SEQUENTIAL) val = hm ? (hs ? vm * vs : vm) : vs;
	cols[m] = T->off + F->cr->col[e] * F->stride;
	vals[m++] = val;
    }
    return m;
}

/* The entries of term t of row i, as entries_range() lists them: the
   intercept and a product of one-column numeric variables directly (every
   column is listed whatever `force`; the product in the host's order). */
static inline int term_entries(const xtx_rows *K, int t, xtx_len i, int force, int *cols,
			       double *vals)
{
    const rterm *T = &K->term[t];
    if (T->ncomp == 0 && T->count == 1) {
	cols[0] = T->off;
	vals[0] = 1.0;
	return 1;
    }
    if (T->onefac >= 0 && !force) {
	int m = factor_entries(K, T, i, cols, vals);
	if (m >= 0) return m;
    }
    if (!T->simple) return entries_range(K, i, force, t, t + 1, cols, vals);
    double val = T->comp[0].num[i];
    for (int c = 1; c < T->ncomp; c++) {
	double v = T->comp[c].num[i];
	val = K->order == XTX_ROWS_SEQUENTIAL ? v * val : val * v;
    }
    cols[0] = T->off;
    vals[0] = val;
    return 1;
}

/* The columns of row i that can be non-zero, with their values, in
   increasing order of column; returns how many.  With `force`, every
   column.  cols and vals hold p entries. */
static int row_entries(const xtx_rows *K, xtx_len i, int force, int *cols, double *vals)
{
    int m = 0;
    for (int t = 0; t < K->nterm; t++) m += term_entries(K, t, i, force, cols + m, vals + m);
    return m;
}

/* ------------------------------------------------------------------------
   Jacobians
   ------------------------------------------------------------------------ */

void xtx_jrows_init(xtx_jrows *J, const xtx_rows *d1, const double *s1, xtx_len ns1,
		    const xtx_rows *d2, const double *s2, xtx_len ns2)
{
    J->d[0] = d1;
    J->scalar[0] = s1 && ns1 == 1;
    J->s[0] = s1;
    J->nd = 1;
    J->d[1] = NULL;
    J->s[1] = NULL;
    J->scalar[1] = 0;
    if (d2) {
	J->d[1] = d2;
	J->scalar[1] = s2 && ns2 == 1;
	J->s[1] = s2;
	J->nd = 2;
	if (d2->p != d1->p || d2->n != d1->n)
	    xtx_error("the two designs must have the same dimensions");
    }
    J->p = d1->p;
    J->n = d1->n;
    if (s1 && !J->scalar[0] && ns1 != J->n) xtx_error("'scale' must have one value per row");
    if (J->nd == 2 && s2 && !J->scalar[1] && ns2 != J->n)
	xtx_error("'scale2' must have one value per row");
}

typedef struct {
    int *cols;
    double *vals;
    int *where;   /* p entries, all -1 between calls */
    int *pcols;   /* the entries of the second design pending (p) */
    double *pvals;
    int resume;   /* first unfinished outer product index of the current row */
    int aligned;  /* jac_aligned(), -1 before the first row */
} scratch;

static scratch *alloc_scratch(int nthreads, int p, int nd)
{
    int cap = nd * (p > 0 ? p : 1);
    scratch *S = (scratch *) xtx_alloc(nthreads, sizeof(scratch));
    for (int t = 0; t < nthreads; t++) {
	S[t].cols = (int *) xtx_alloc(cap, sizeof(int));
	S[t].vals = (double *) xtx_alloc(cap, sizeof(double));
	S[t].where = NULL;
	S[t].pcols = NULL;
	S[t].pvals = NULL;
	S[t].aligned = -1;
	S[t].resume = 0;
	if (nd == 2) {
	    S[t].where = (int *) xtx_alloc(p > 0 ? p : 1, sizeof(int));
	    for (int j = 0; j < p; j++) S[t].where[j] = -1;
	    S[t].pcols = (int *) xtx_alloc(p > 0 ? p : 1, sizeof(int));
	    S[t].pvals = (double *) xtx_alloc(p > 0 ? p : 1, sizeof(double));
	}
    }
    return S;
}

/* Do the two designs have the same terms' columns: the same number of
   terms, term t on the same columns in both, the terms in the order of
   their columns and disjoint?  A column of term t of one design can then
   only be listed by term t of the other. */
static int jac_aligned(const xtx_jrows *J)
{
    if (J->nd != 2) return 0;
    const xtx_rows *a = J->d[0], *b = J->d[1];
    if (a->nterm != b->nterm) return 0;
    int next = 0;
    for (int t = 0; t < a->nterm; t++) {
	const rterm *A = &a->term[t], *B = &b->term[t];
	if (A->off != B->off || A->count != B->count || A->off < next) return 0;
	next = A->off + A->count;
    }
    return 1;
}

/* jac_entries() for aligned designs, term by term: the same entries in the
   same order, with the same arithmetic.  Term t of the first design gives
   its entries in place, the matching entries of the second are added to
   them, and the others wait (pcols, pvals) to come after every entry of the
   first design, in the second design's order. */
static int jac_entries_aligned(const xtx_jrows *J, xtx_len i, int f0, double scale0,
			       int f1, double scale1, scratch *S)
{
    const xtx_rows *d0 = J->d[0], *d1 = J->d[1];
    const double *s0 = J->s[0], *s1 = J->s[1];
    int p = J->p, *cols = S->cols, *where = S->where;
    double *vals = S->vals;
    int *tc = cols + p;      /* the second design's term (the first takes at most p) */
    double *tv = vals + p;
    int m = 0, pend = 0;
    for (int t = 0; t < d0->nterm; t++) {
	int m1 = term_entries(d0, t, i, f0, cols + m, vals + m);
	if (s0) {
	    for (int u = m; u < m + m1; u++) vals[u] = scale0 * vals[u];
	}
	int m2 = term_entries(d1, t, i, f1, tc, tv);
	if (s1) {
	    for (int u = 0; u < m2; u++) tv[u] = scale1 * tv[u];
	}
	if (m1 == 1 && m2 == 1 && cols[m] == tc[0]) {
	    vals[m] = vals[m] + tv[0];
	} else if (m2 > 0) {
	    for (int u = 0; u < m2; u++) where[tc[u]] = u;
	    for (int u = m; u < m + m1; u++) {
		int k = where[cols[u]];
		if (k >= 0) {
		    vals[u] = vals[u] + tv[k];
		    where[cols[u]] = -2;
		}
	    }
	    for (int u = 0; u < m2; u++) {
		if (where[tc[u]] != -2) {
		    S->pcols[pend] = tc[u];
		    S->pvals[pend++] = tv[u];
		}
		where[tc[u]] = -1;
	    }
	}
	m += m1;
    }
    for (int u = 0; u < pend; u++) {
	cols[m + u] = S->pcols[u];
	vals[m + u] = S->pvals[u];
    }
    return m + pend;
}

/* Row i of the Jacobian, each column at most once.  The value of a column
   present in both designs is s1 * x1 + s2 * x2, as in the dense Jacobian.
   A non-finite scale lists every column of that design (Inf * 0 is NaN). */
static int jac_entries(const xtx_jrows *J, xtx_len i, int force, scratch *S)
{
    int *cols = S->cols;
    double *vals = S->vals;
    const double *s0 = J->s[0];
    double scale0 = s0 ? s0[J->scalar[0] ? 0 : i] : 1.0;
    int f0 = force || !isfinite(scale0);
    if (J->nd == 2) {
	if (S->aligned < 0) S->aligned = jac_aligned(J);
	if (S->aligned) {
	    const double *s1 = J->s[1];
	    double scale1 = s1 ? s1[J->scalar[1] ? 0 : i] : 1.0;
	    return jac_entries_aligned(J, i, f0, scale0, force || !isfinite(scale1), scale1, S);
	}
    }
    int m = row_entries(J->d[0], i, f0, cols, vals);
    if (s0) {
	for (int u = 0; u < m; u++) vals[u] = scale0 * vals[u];
    }
    if (J->nd == 1) return m;

    const double *s1 = J->s[1];
    double scale1 = s1 ? s1[J->scalar[1] ? 0 : i] : 1.0;
    int f1 = force || !isfinite(scale1);
    int *where = S->where;
    for (int u = 0; u < m; u++) where[cols[u]] = u;
    int m2 = row_entries(J->d[1], i, f1, cols + m, vals + m);
    int out = m;
    for (int u = m; u < m + m2; u++) {
	int c = cols[u];
	double v = s1 ? scale1 * vals[u] : vals[u];
	if (where[c] >= 0) {
	    vals[where[c]] = vals[where[c]] + v;
	} else {
	    cols[out] = c;
	    vals[out] = v;
	    where[c] = out++;
	}
    }
    for (int u = 0; u < out; u++) where[cols[u]] = -1;
    return out;
}

static inline xtx_len row_at(const int *rows, xtx_len r)
{
    return rows ? (xtx_len) rows[r] - 1 : r;
}

static void check_rows(const int *rows, xtx_len nr, xtx_len n)
{
    if (!rows) return;
    for (xtx_len k = 0; k < nr; k++)
	if (rows[k] == INT_MIN || rows[k] < 1 || rows[k] > n)
	    xtx_error("internal error: row index out of range");
}

static int any_nonfinite(const double *vals, int m)
{
    for (int u = 0; u < m; u++)
	if (!isfinite(vals[u])) return 1;
    return 0;
}

static double abs_max(const double *v, xtx_len len)
{
    double m = 0.0;
    for (xtx_len j = 0; j < len; j++)
	if (fabs(v[j]) > m) m = fabs(v[j]);
    return m;
}

/* ------------------------------------------------------------------------
   The terms that a product needs
   ------------------------------------------------------------------------ */

/* D1 - D0 often compares two values of one variable. Every other term then
   has the same values in both designs, and its joint entries are
   s x - s x = +0. The product of +0 and a finite number is a signed zero,
   which leaves a sum unchanged: without these terms a product has the same
   bits, unless the zeros meet a NaN or an Inf. A term cancels when its
   values are the same bit for bit, finite and small enough that no product
   overflows, in rows whose two scales are finite and opposite. */

/* Where each column of a design goes in a selection: the output positions
   of column c are pos[start[c] .. start[c + 1] - 1] (none when it is not
   selected; several when it is repeated). */
typedef struct {
    int *start, *pos;
} colsel;

#define SCAN_ROWS 2048

typedef struct {
    const xtx_jrows *J;
    const int *rows;
    const char *need;
    const double *contrast;  /* the largest contrast of term t of design d, at t + d nterm */
    int every;               /* bound the entries of every term, not only of those that cancel */
} term_scan;

/* The values of m rows from r0: in place, or gathered in buf. */
static const void *rows_of(const void *x, size_t size, const int *rows, xtx_len r0, int m, void *buf)
{
    const char *from = x;
    char *to = buf;
    if (!rows) return from + (size_t) r0 * size;
    for (int i = 0; i < m; i++) memcpy(to + i * size, from + (size_t) row_at(rows, r0 + i) * size, size);
    return buf;
}

static int same_rows(const void *a, const void *b, size_t size, const int *rows, xtx_len r0, int m)
{
    double x[SCAN_ROWS], y[SCAN_ROWS];
    return a == b || !memcmp(rows_of(a, size, rows, r0, m, x), rows_of(b, size, rows, r0, m, y), m * size);
}

/* The largest absolute value, Inf when one is not finite. The bits of
   absolute values are ordered as the values are, NaN after Inf. */
static double largest(const double *x, int m)
{
    int64_t top[4] = {0, 0, 0, 0}, v;
    for (int i = 0; i < m; i++) {
	memcpy(&v, x + i, sizeof(v));
	v &= INT64_MAX;
	if (v > top[i & 3]) top[i & 3] = v;
    }
    for (int k = 1; k < 4; k++)
	if (top[k] > top[0]) top[0] = top[k];
    double out;
    memcpy(&out, top, sizeof(out));
    return out <= DBL_MAX ? out : INFINITY;
}

/* The same variables and contrasts, whatever the values of the variables. */
static int same_layout(const rterm *A, const rterm *B)
{
    if (A->ncomp != B->ncomp) return 0;
    for (int c = 0; c < A->ncomp; c++) {
	const rcomp *a = &A->comp[c], *b = &B->comp[c];
	if (a->isfac != b->isfac || a->nc != b->nc) return 0;
	if (!a->isfac) continue;
	if (a->adj != b->adj || a->nrc != b->nrc || !a->cm != !b->cm) return 0;
	if (a->cm ? a->cm != b->cm && memcmp(a->cm, b->cm, (size_t) a->nrc * a->nc * sizeof(double))
	    : a->cmap != b->cmap && memcmp(a->cmap, b->cmap, a->nrc * sizeof(int))) return 0;
    }
    return 1;
}

static int same_values(const rterm *A, const rterm *B, xtx_len n, const int *rows, xtx_len r0, int m)
{
    for (int c = 0; c < A->ncomp; c++) {
	const rcomp *a = &A->comp[c], *b = &B->comp[c];
	if (a->isfac) {
	    if (!same_rows(a->code, b->code, sizeof(int), rows, r0, m)) return 0;
	} else {
	    for (int j = 0; j < a->nc; j++)
		if (!same_rows(a->num + (xtx_len) j * n, b->num + (xtx_len) j * n, sizeof(double), rows, r0, m))
		    return 0;
	}
    }
    return 1;
}

/* Bounds on the absolute value of a term's entries, in two factors of at
   least 1: its contrasts, and its variables in some rows. Inf when a value
   is not finite or a code is missing. */
static double contrast_bound(const rterm *T)
{
    double bound = 1.0;
    for (int c = 0; c < T->ncomp; c++) {
	const rcomp *C = &T->comp[c];
	if (!C->isfac) continue;
	double top = 1.0;
	for (int r = 0; r < C->nrc; r++) {
	    if (C->cr->rowbad[r]) return INFINITY;
	    if (C->cr->rowmax[r] > top) top = C->cr->rowmax[r];
	}
	bound *= top;
    }
    return bound;
}

static double value_bound(const rterm *T, xtx_len n, const int *rows, xtx_len r0, int m)
{
    double bound = 1.0, buf[SCAN_ROWS];
    for (int c = 0; c < T->ncomp; c++) {
	const rcomp *C = &T->comp[c];
	if (C->isfac) {
	    const int *code = rows_of(C->code, sizeof(int), rows, r0, m, buf);
	    unsigned shift = (unsigned) C->adj - 1u, levels = (unsigned) C->nrc;
	    int bad = 0;
	    for (int i = 0; i < m; i++) bad |= (unsigned) code[i] + shift >= levels;
	    if (bad) return INFINITY;
	    continue;
	}
	double top = 1.0;
	for (int j = 0; j < C->nc; j++)
	    top = fmax(top, largest(rows_of(C->num + (xtx_len) j * n, sizeof(double), rows, r0, m, buf), m));
	bound *= top;
    }
    return bound;
}

/* The largest scale, at least 1, of m rows whose two scales are finite and
   opposite, or Inf. A constant scale is read in place, with a step of 0. */
static double opposite_scales(const xtx_jrows *J, const int *rows, xtx_len r0, int m)
{
    static const double one = 1.0;
    double buf[2][SCAN_ROWS];
    const double *s[2];
    int step[2];
    for (int d = 0; d < 2; d++) {
	step[d] = J->s[d] && !J->scalar[d];
	s[d] = step[d] ? rows_of(J->s[d], sizeof(double), rows, r0, m, buf[d]) : J->s[d] ? J->s[d] : &one;
    }
    uint64_t a, b, other = 0;
    if (!step[0] && !step[1]) m = 1;
    for (int i = 0; i < m; i++) {
	memcpy(&a, s[0] + i * step[0], sizeof(a));
	memcpy(&b, s[1] + i * step[1], sizeof(b));
	other |= a ^ b ^ (UINT64_C(1) << 63);
    }
    /* Opposite scales have one absolute value: read the constant one, if any. */
    return other ? INFINITY : fmax(1.0, largest(s[step[0]], step[0] && step[1] ? m : 1));
}

/* Clear cancels[t] for the terms that do not cancel in m rows from r0, and
   raise *bound to the largest joint entry there while one is left. */
static void scan_terms(const term_scan *A, xtx_len r0, int m, char *cancels, double *bound)
{
    const xtx_jrows *J = A->J;
    const rterm *t1 = J->d[0]->term, *t2 = J->d[1]->term;
    int nterm = J->d[0]->nterm, left = 0;
    if (!memchr(cancels, 1, nterm)) return;
    double scale = opposite_scales(J, A->rows, r0, m);
    for (int t = 0; t < nterm; t++) {
	if (cancels[t] && !(scale <= DBL_MAX && same_values(&t1[t], &t2[t], J->n, A->rows, r0, m))) cancels[t] = 0;
	left += cancels[t];
    }
    if (!left) return;
    for (int t = 0; t < nterm; t++) {
	if (!A->need[t] || !(A->every || cancels[t])) continue;
	double a = scale * A->contrast[t] * value_bound(&t1[t], J->n, A->rows, r0, m), b = a;
	if (!(a < SAFE_BOUND)) cancels[t] = 0;
	if (!cancels[t]) b = scale * A->contrast[t + nterm] * value_bound(&t2[t], J->n, A->rows, r0, m);
	if (a + b > *bound) *bound = a + b;
    }
}

/* Clear need[t] for the terms that cancel in the n rows, if the largest
   joint entry times `times` is safe. A product whose entries meet only
   finite operands, never each other, gives times = ALONE. */
#define ALONE XTX_ROWS_ALONE

static void cancel_terms(const xtx_jrows *J, const int *rows, xtx_len n, double times, int nthreads_req, char *need)
{
    const xtx_rows *A = J->d[0], *B = J->d[1];
    int nterm = A->nterm, any = 0;
    char *cancels = (char *) xtx_alloc(nterm > 0 ? nterm : 1, 1);
    double *contrast = (double *) xtx_alloc(nterm > 0 ? 2 * (size_t) nterm : 1, sizeof(double));
    for (int t = 0; t < nterm; t++) {
	cancels[t] = need[t] && same_layout(&A->term[t], &B->term[t]);
	contrast[t] = need[t] ? contrast_bound(&A->term[t]) : 1.0;
	contrast[t + nterm] = need[t] ? contrast_bound(&B->term[t]) : 1.0;
	any |= cancels[t];
    }
    if (!any) return;

    /* The rows of a block are read again while they are in the cache. */
    term_scan scan = { J, rows, need, contrast, times != ALONE };
    xtx_len b, nblocks = xtx_block_count(n, SCAN_ROWS);
    int T = xtx_worker_count(nthreads_req, nblocks);
    char *flags = (char *) xtx_alloc((size_t) T * (nterm > 0 ? nterm : 1), 1);
    double *bounds = (double *) xtx_alloc(T, sizeof(double));
    for (int k = 0; k < T; k++) {
	memcpy(flags + (size_t) k * nterm, cancels, nterm);
	bounds[k] = 1.0;
    }
#ifdef _OPENMP
#pragma omp parallel for if(T > 1) num_threads(T) schedule(static)
#endif
    for (b = 0; b < nblocks; b++) {
	int k = xtx_thread_id();
	xtx_len r0 = b * SCAN_ROWS;
	int m = n - r0 < SCAN_ROWS ? (int) (n - r0) : SCAN_ROWS;
	scan_terms(&scan, r0, m, flags + (size_t) k * nterm, &bounds[k]);
    }
    for (int k = 1; k < T; k++) {
	if (bounds[k] > bounds[0]) bounds[0] = bounds[k];
	for (int t = 0; t < nterm; t++) flags[t] &= flags[(size_t) k * nterm + t];
    }
    if (scan.every && !(times * bounds[0] < SAFE_BOUND)) return;
    for (int t = 0; t < nterm; t++)
	if (flags[t]) need[t] = 0;
}

static const xtx_rows *keep_terms(const xtx_rows *K, const char *need, int kept)
{
    xtx_rows *R = (xtx_rows *) xtx_alloc(1, sizeof(xtx_rows));
    *R = *K;
    R->term = (rterm *) xtx_alloc(kept > 0 ? kept : 1, sizeof(rterm));
    R->nterm = 0;
    R->scan_work = 0.0;
    for (int t = 0; t < K->nterm; t++) {
	if (!need[t]) continue;
	R->term[R->nterm++] = K->term[t];
	R->scan_work += K->term[t].work;
    }
    return R;
}

/* need[t]: does a product of the n rows of J need term t? It does when the
   term has a column selected by C1 or C2 (NULL: every column) and does not
   cancel (see cancel_terms() for `times`). Returns how many it needs. */
static int mark_needed(const xtx_jrows *J, const int *rows, xtx_len n, const colsel *C1, const colsel *C2,
		       double times, int nthreads_req, char *need)
{
    const xtx_rows *K = J->d[0];
    int same_columns = J->nd == 1 || jac_aligned(J), kept = 0;
    for (int t = 0; t < K->nterm; t++) {
	int a = K->term[t].off, b = a + K->term[t].count;
	need[t] = !same_columns || !C1 || C1->start[b] > C1->start[a] || (C2 && C2->start[b] > C2->start[a]);
    }
    if (J->nd == 2 && same_columns && times < SAFE_BOUND) cancel_terms(J, rows, n, times, nthreads_req, need);
    for (int t = 0; t < K->nterm; t++) kept += need[t];
    return kept;
}

/* J with these terms only, on the same columns. */
static const xtx_jrows *needed_terms(const xtx_jrows *J, const int *rows, xtx_len n, const colsel *C1,
				     const colsel *C2, double times, int nthreads_req)
{
    if (J->nd == 1 && !C1) return J;
    char *need = (char *) xtx_alloc(J->d[0]->nterm > 0 ? J->d[0]->nterm : 1, 1);
    int kept = mark_needed(J, rows, n, C1, C2, times, nthreads_req, need);
    if (kept == J->d[0]->nterm) return J;
    xtx_jrows *R = (xtx_jrows *) xtx_alloc(1, sizeof(xtx_jrows));
    *R = *J;
    for (int d = 0; d < J->nd; d++) R->d[d] = keep_terms(J->d[d], need, kept);
    return R;
}

int xtx_rows_needed(const xtx_jrows *J, double times, char *need)
{
    return mark_needed(J, NULL, J->n, NULL, NULL, times, 1, need);
}

static int listed_columns(const xtx_jrows *J)
{
    int k = 0;
    for (int t = 0; t < J->d[0]->nterm; t++) k += J->d[0]->term[t].count;
    return k;
}

void xtx_rows_mult(const xtx_jrows *J, const int *rows, xtx_len n, const double *b, int K,
		   int nthreads_req, double *o)
{
    check_rows(rows, n, J->n);
    int p = J->p;
    xtx_len nblocks = xtx_block_count(n, DENSE_BLOCK);
    int nthreads = xtx_worker_count(nthreads_req, K == 1 ? n : nblocks);
    /* a non-finite coefficient meets the zeros of the dense row (0 * Inf) */
    int force = !xtx_core_all_finite(b, (xtx_len) p * K);
    if (K == 1 && !rows && !force && J->nd == 1 && !J->s[0] &&
        xtx_tiles_product(&J->d[0]->design,b,NULL,nthreads_req,o,NULL)) return;
    if (!force) J = needed_terms(J, rows, n, NULL, NULL, ALONE, nthreads_req);
    scratch *S = alloc_scratch(nthreads, p, J->nd);

    if (K == 1) {
	xtx_len i;
#ifdef _OPENMP
#pragma omp parallel for if(nthreads > 1) num_threads(nthreads) schedule(static)
#endif
	for (i = 0; i < n; i++) {
	    scratch *St = &S[xtx_thread_id()];
	    int m = jac_entries(J, row_at(rows, i), force, St);
	    double s = 0.0;
	    for (int u = 0; u < m; u++) s += St->vals[u] * b[St->cols[u]];
	    o[i] = s;
	}
	return;
    }

    /* Several columns: B transposed (K values per row of B, contiguous),
       so that the loop over the columns of B runs over contiguous memory.
       Each output value still sums its terms in the same order.  Rows are
       computed in blocks and copied out column by column. */
    double *bt = (double *) xtx_alloc((size_t) (p > 0 ? p : 1) * K, sizeof(double));
    for (int k = 0; k < K; k++)
	for (int c = 0; c < p; c++) bt[(size_t) c * K + k] = b[c + (xtx_len) k * p];
    double *buf = (double *) xtx_alloc((size_t) nthreads * DENSE_BLOCK * K, sizeof(double));

    xtx_len blk;
#ifdef _OPENMP
#pragma omp parallel for if(nthreads > 1) num_threads(nthreads) schedule(static)
#endif
    for (blk = 0; blk < nblocks; blk++) {
	int t = xtx_thread_id();
	scratch *St = &S[t];
	double *A = buf + (size_t) t * DENSE_BLOCK * K;
	xtx_len i0 = blk * DENSE_BLOCK;
	int nb = (int) (n - i0 < DENSE_BLOCK ? n - i0 : DENSE_BLOCK);
	for (int r = 0; r < nb; r++) {
	    double *acc = A + (size_t) r * K;
	    for (int k = 0; k < K; k++) acc[k] = 0.0;
	    int m = jac_entries(J, row_at(rows, i0 + r), force, St);
	    for (int u = 0; u < m; u++) {
		double v = St->vals[u];
		const double *br = bt + (size_t) St->cols[u] * K;
		for (int k = 0; k < K; k++) acc[k] += v * br[k];
	    }
	}
	for (int k = 0; k < K; k++) {
	    double *ok = o + i0 + (xtx_len) k * n;
	    for (int r = 0; r < nb; r++) ok[r] = A[(size_t) r * K + k];
	}
    }
}

/* Mean number of entries of the first rows (at most 64), for the work
   estimates of the reductions.  Computing a row's entries costs about as
   much as JAC_ROW_COST multiply-adds. */
#define JAC_ROW_COST 32.0

static double jac_scan_work(const xtx_jrows *J)
{
    return JAC_ROW_COST + J->d[0]->scan_work + (J->nd == 2 ? J->d[1]->scan_work : 0.0);
}

static double jac_head_entries(const xtx_jrows *J, const int *rows, xtx_len n)
{
    void *mark = xtx_mark();
    scratch *S = alloc_scratch(1, J->p, J->nd);
    xtx_len k = n < 64 ? n : 64;
    double tot = 0.0;
    for (xtx_len r = 0; r < k; r++) tot += jac_entries(J, row_at(rows, r), 0, S);
    xtx_release(mark);
    return k > 0 ? tot / (double) k : 0.0;
}

/* A sparse prefix is a poor bound on later rows: a non-finite scale or
   weight can force dense enumeration. Use the sample only to choose T.
   Each worker charges the entries and products it actually visits against
   its budget and returns the first unprocessed row of its original chunk. */
typedef xtx_len (*jac_batch_fn)(const void *ctx, int t, xtx_len start, xtx_len end,
                                double budget, double *o);

static void jac_reduce(xtx_len n, int T, xtx_len len, double *o, jac_batch_fn run, const void *ctx)
{
    double budget = xtx_check_interrupt ? REDUCTION_BUDGET : DBL_MAX;
    double **acc = xtx_chunk_acc(o, T, len);
    xtx_sums *sums = xtx_sums_new(n, T, JAC_ROW_COST, acc, len);
    xtx_len *next = (xtx_len *) xtx_alloc(T, sizeof(xtx_len));
    for (int t = 0; t < T; t++) next[t] = xtx_chunk_start(n, T, t, 1);
    int first = 1;
    for (;;) {
        int t, more = 0;
#ifdef _OPENMP
#pragma omp parallel for if(T > 1) num_threads(T) schedule(static) reduction(|:more)
#endif
        for (t = 0; t < T; t++) {
            xtx_len end = xtx_chunk_start(n, T, t + 1, 1);
            if (first && t > 0) xtx_zero(acc[t], len);
            if (next[t] < end) {
                xtx_len from = next[t];
                next[t] = run(ctx, t, from, from + xtx_sums_room(&sums[t], end - from), budget, acc[t]);
                xtx_sums_add(&sums[t], next[t] - from);
            }
            more |= next[t] < end;
        }
        if (!more) break;
        if (xtx_check_interrupt) xtx_check_interrupt();
        first = 0;
    }
    for (int t = 0; t < T; t++) xtx_sums_end(&sums[t]);
    xtx_combine(acc, T, len);
}

typedef struct {
    const xtx_jrows *A, *B;
    const int *rows, *grp;
    const double *w;
    xtx_len n;
    int K;
    scratch *SA, *SB;
} jac_reduction;

/* Even one dense outer product can be expensive. Keep the offset
   per worker so that it can resume the row after the next join. Only
   exceptional rows need to enumerate their entries more than once. */
static inline int product_end(int start, int m, double n)
{
    if (!xtx_check_interrupt || (double) (m - start) * n <= REDUCTION_BUDGET)
        return m;
    int step = (int) (REDUCTION_BUDGET / n);
    return start + (step > 0 ? step : 1);
}

/* Rows i0 .. i1 - 1 of t(J) %*% W, added to o (p x (K * G)). */
static xtx_len jac_crossprod_rows(const void *ctx, int t, xtx_len i0, xtx_len i1,
                                  double budget, double *o)
{
    const jac_reduction *job = ctx;
    const xtx_jrows *J = job->A;
    const int *rows = job->rows, *grp = job->grp;
    const double *w = job->w;
    scratch *S = &job->SA[t];
    xtx_len n = job->n, i;
    int K = job->K, p = J->p;
    double scan = jac_scan_work(J);
    for (i = i0; i < i1 && budget > 0; i++) {
        budget -= scan;
        int g = 0;
        if (grp) {
            g = grp[i];
            if (g == INT_MIN) continue;
            g -= 1;
        }
        int force = 0;
        for (int k = 0; k < K; k++)
            if (!isfinite(w[i + (xtx_len) k * n])) force = 1;
        int m = jac_entries(J, row_at(rows, i), force, S);
        budget -= (K + 1.0) * m + K;
        int end = product_end(S->resume, K, m + 1.0);
        for (int k = S->resume; k < end; k++) {
            double wik = w[i + (xtx_len) k * n];
            double *ok = o + (xtx_len) (k + K * g) * p;
            for (int u = 0; u < m; u++) ok[S->cols[u]] += S->vals[u] * wik;
        }
        if (end < K) { S->resume = end; return i; }
        S->resume = 0;
    }
    return i;
}

void xtx_rows_crossprod(const xtx_jrows *J, const int *rows, xtx_len n, const double *w, int K,
			const int *grp, int G, int nthreads_req, double *o)
{
    check_rows(rows, n, J->n);
    int p = J->p;
    if (grp) {
	for (xtx_len i = 0; i < n; i++)
	    if (grp[i] != INT_MIN && (grp[i] < 1 || grp[i] > G))
		xtx_error("internal error: group code out of range");
    }
    if (xtx_core_all_finite(w, n * K)) J = needed_terms(J, rows, n, NULL, NULL, ALONE, nthreads_req);
    xtx_len len = (xtx_len) p * K * G;
    xtx_clear_output(o, len);
    int T = 1;
    if (xtx_worker_count(nthreads_req, n / XTX_RED_MIN_ROWS) > 1) {
        double work = JAC_ROW_COST + (K + 1.0) * jac_head_entries(J, rows, n);
        T = xtx_reduce_threads(nthreads_req, n, n * work, (double) len);
    }
    jac_reduction job = { J, NULL, rows, grp, w, n, K, alloc_scratch(T, p, J->nd), NULL };
    jac_reduce(n, T, len, o, jac_crossprod_rows, &job);
}

/* x V x' for the entries (columns c, values x) of a row: each entry of z,
   the projection of x on its column of V in double, like the matrix product
   X V; the final sum in long double, like rowSums(). */
static double quad_row(const int *c, const double *x, int m, const double *v, int p)
{
    long double s = 0.0;
    for (int t = 0; t < m; t++) {
	const double *vt = v + (xtx_len) c[t] * p;
	double acc = 0.0;
	for (int u = 0; u < m; u++) acc += x[u] * vt[c[u]];
	s += (long double) (x[t] * acc);
    }
    return (double) s;
}

static double abs_sum(const double *v, int m)
{
    double s = 0.0;
    for (int a = 0; a < m; a++) s += fabs(v[a]);
    return s;
}

/* The tile dispatcher supplies worker-local scratch for one sparse
   row. Do not start a nested reduction or allocate inside a worker. */
void xtx_rows_quad_block(const xtx_rows *K, xtx_len first, int m, const double *V,
                         int *cols, double *vals, double *out)
{
    for (int i = 0; i < m; i++) {
        int k = row_entries(K,first+i,0,cols,vals);
        out[i] = quad_row(cols,vals,k,V,K->p);
    }
}

static double entries_predict(const int *cols, const double *vals, int n, const double *b,
                           const double *V, int p, double *xb)
{
    double sum = 0;
    for (int j = 0; j < n; j++) sum += vals[j]*b[cols[j]];
    *xb = sum;
    return quad_row(cols,vals,n,V,p);
}

void xtx_rows_predict(const xtx_jrows *J, const int *rows, xtx_len n, const double *v,
                      int nthreads_req, double *o, const double *b, double *xb)
{
    check_rows(rows, n, J->n);
    int p = J->p, nthreads = xtx_worker_count(nthreads_req, n);
    double vmax = abs_max(v, (xtx_len) p * p);
    if (xtx_core_all_finite(v, (xtx_len) p * p) && (!b || xtx_core_all_finite(b, p)))
	J = needed_terms(J, rows, n, NULL, NULL, p * vmax, nthreads_req);
    scratch *S = alloc_scratch(nthreads, p, J->nd);

    xtx_len i;
#ifdef _OPENMP
#pragma omp parallel for if(nthreads > 1) num_threads(nthreads) schedule(static)
#endif
    for (i = 0; i < n; i++) {
	scratch *St = &S[xtx_thread_id()];
	xtx_len ri = row_at(rows, i);
	int m = jac_entries(J, ri, 0, St);
	if (!(abs_sum(St->vals, m) * vmax < SAFE_BOUND))
	    m = jac_entries(J, ri, 1, St);   /* every column */
	o[i] = b ? entries_predict(St->cols,St->vals,m,b,v,p,xb+i)
                 : quad_row(St->cols, St->vals, m, v, p);
    }
}

/* Compressed sparse columns in O(n + nnz + p): the rows are split into T
   chunks (boundaries fixed by n and T), each counted into its own p column
   counts; the fill then writes chunk t of column j from cp[j] plus the
   entries of the chunks before it, rows in order.  The result does not
   depend on T.  Chunks of at least XTX_RED_MIN_ROWS rows, and T p counts at
   most n + 2^16 (their prefix sums stay O(n)). */

struct xtx_sparse {
    const xtx_jrows *J;
    int T;
    int64_t *cnt;   /* T x p: chunk t's counts at cnt + t p, then its cursors */
};

xtx_sparse *xtx_rows_sparse_count(const xtx_jrows *J, int nthreads_req, int64_t *cp)
{
    xtx_len n = J->n;
    int p = J->p;
    int T = xtx_worker_count(nthreads_req, n / XTX_RED_MIN_ROWS);
    while (T > 1 && (double) T * p > (double) n + 65536.0) T--;
    J = needed_terms(J, NULL, n, NULL, NULL, ALONE, nthreads_req);
    xtx_sparse *P = (xtx_sparse *) xtx_alloc(1, sizeof(xtx_sparse));
    P->J = J;
    P->T = T;
    P->cnt = (int64_t *) xtx_alloc((size_t) T * (p > 0 ? p : 1), sizeof(int64_t));
    scratch *S = alloc_scratch(T, p, J->nd);
    int64_t *cnt = P->cnt;

    int t;
#ifdef _OPENMP
#pragma omp parallel for if(T > 1) num_threads(T) schedule(static, 1)
#endif
    for (t = 0; t < T; t++) {
	int64_t *c = cnt + (size_t) t * p;
	scratch *St = &S[t];
	for (int j = 0; j < p; j++) c[j] = 0;
	xtx_len i1 = xtx_chunk_start(n, T, t + 1, 1);
	for (xtx_len i = xtx_chunk_start(n, T, t, 1); i < i1; i++) {
	    int m = jac_entries(J, i, 0, St);
	    for (int u = 0; u < m; u++)
		if (!(St->vals[u] == 0.0)) c[St->cols[u]]++;
	}
    }
    cp[0] = 0;
    for (int j = 0; j < p; j++) {
	int64_t k = cp[j];
	for (t = 0; t < T; t++) k += cnt[(size_t) t * p + j];
	cp[j + 1] = k;
    }
    return P;
}

void xtx_rows_sparse_fill(xtx_sparse *P, const int64_t *cp, int wide, void *ii, double *xx)
{
    const xtx_jrows *J = P->J;
    xtx_len n = J->n;
    int p = J->p, T = P->T;
    int64_t *cnt = P->cnt;
    /* the counts become each chunk's first position in each column */
    for (int j = 0; j < p; j++) {
	int64_t k = cp[j];
	for (int t = 0; t < T; t++) {
	    int64_t c = cnt[(size_t) t * p + j];
	    cnt[(size_t) t * p + j] = k;
	    k += c;
	}
    }
    scratch *S = alloc_scratch(T, p, J->nd);
    int32_t *i32 = wide ? NULL : (int32_t *) ii;
    int64_t *i64 = wide ? (int64_t *) ii : NULL;

    int t;
#ifdef _OPENMP
#pragma omp parallel for if(T > 1) num_threads(T) schedule(static, 1)
#endif
    for (t = 0; t < T; t++) {
	int64_t *next = cnt + (size_t) t * p;
	scratch *St = &S[t];
	xtx_len i1 = xtx_chunk_start(n, T, t + 1, 1);
	for (xtx_len i = xtx_chunk_start(n, T, t, 1); i < i1; i++) {
	    int m = jac_entries(J, i, 0, St);
	    for (int u = 0; u < m; u++) {
		double v = St->vals[u];
		if (v == 0.0) continue;
		int64_t k = next[St->cols[u]]++;
		if (wide) i64[k] = (int64_t) i;
		else i32[k] = (int32_t) i;
		xx[k] = v;
	    }
	}
    }
}

int xtx_rows_dense(const xtx_jrows *J, int nthreads_req, double *o)
{
    xtx_len n = J->n;
    xtx_len nblocks = xtx_block_count(n, DENSE_BLOCK);
    int p = J->p, nthreads = xtx_worker_count(nthreads_req, nblocks);
    J = needed_terms(J, NULL, n, NULL, NULL, ALONE, nthreads_req);
    scratch *S = alloc_scratch(nthreads, p, J->nd);
    double *buf = (double *) xtx_alloc((size_t) nthreads * DENSE_BLOCK * (p > 0 ? p : 1),
				       sizeof(double));
    int *nan = (int *) xtx_alloc(nthreads, sizeof(int));
    for (int t = 0; t < nthreads; t++) nan[t] = 0;

    xtx_len b;
#ifdef _OPENMP
#pragma omp parallel for if(nthreads > 1) num_threads(nthreads) schedule(static)
#endif
    for (b = 0; b < nblocks; b++) {
	int t = xtx_thread_id();
	scratch *St = &S[t];
	double *B = buf + (size_t) t * DENSE_BLOCK * p;
	xtx_len i0 = b * DENSE_BLOCK;
	int nb = (int) (n - i0 < DENSE_BLOCK ? n - i0 : DENSE_BLOCK);
	for (int r = 0; r < nb; r++) {
	    double *row = B + (size_t) r * p;
	    for (int j = 0; j < p; j++) row[j] = 0.0;
	    int m = jac_entries(J, i0 + r, 1, St);
	    for (int u = 0; u < m; u++) {
		double v = St->vals[u];
		if (isnan(v)) nan[t] = 1;
		row[St->cols[u]] = v;
	    }
	}
	for (int j = 0; j < p; j++) {
	    double *oj = o + i0 + (xtx_len) j * n;
	    for (int r = 0; r < nb; r++) oj[r] = B[(size_t) r * p + j];
	}
    }
    int any = 0;
    for (int t = 0; t < nthreads; t++) any |= nan[t];
    return any;
}

double xtx_rows_entries_mean(const xtx_jrows *J, xtx_len k)
{
    if (k > J->n) k = J->n;
    J = needed_terms(J, NULL, J->n, NULL, NULL, ALONE, 1);
    scratch *S = alloc_scratch(1, J->p, J->nd);
    double tot = 0.0;
    for (xtx_len i = 0; i < k; i++) tot += jac_entries(J, i, 0, S);
    return k > 0 ? tot / (double) k : 0.0;
}

void xtx_rows_finite(const xtx_jrows *J, int nthreads_req, int *o)
{
    xtx_len n = J->n;
    int p = J->p, nthreads = xtx_worker_count(nthreads_req, n);
    J = needed_terms(J, NULL, n, NULL, NULL, ALONE, nthreads_req);
    scratch *S = alloc_scratch(nthreads, p, J->nd);

    xtx_len i;
#ifdef _OPENMP
#pragma omp parallel for if(nthreads > 1) num_threads(nthreads) schedule(static)
#endif
    for (i = 0; i < n; i++) {
	scratch *St = &S[xtx_thread_id()];
	int m = jac_entries(J, i, 0, St);
	o[i] = !any_nonfinite(St->vals, m);
    }
}

static inline int exceptional_weight(double w)
{
    return fabs(w) > XTX_PRODUCT_HI || (w != 0 && fabs(w) < XTX_PRODUCT_LO);
}

static inline int exceptional_entry(double x)
{
    return fabs(x) > XTX_ENTRY_HI || (x != 0 && fabs(x) < XTX_ENTRY_LO);
}

/* Combine exponents before rounding a triple product when the first
   multiplication would lose range. Keep the usual order otherwise. */
static double weighted_entry(double w, double x, double y)
{
    if (!isfinite(w) || !isfinite(x) || !isfinite(y)) return (w * x) * y;
    int a, b, c;
    double u = frexp(w, &a), v = frexp(x, &b), t = frexp(y, &c);
    return ldexp((u * v) * t, a + b + c);
}

/* Diagonal or matrix-vector reduction of the weighted Gram. Only a
   non-finite weight meets the zero entries (0 * Inf); w x x is formed
   without intermediate overflow or underflow when its magnitudes are
   exceptional, as in selgram_rows(). */
static void jac_gram_reduce_rows(const xtx_jrows *J, const int *rows, const double *w, const double *beta, int nrhs,
			       xtx_len r0, xtx_len r1, scratch *S, double *o)
{
    for (xtx_len r = r0; r < r1; r++) {
	xtx_len i = row_at(rows, r);
	double wi = w ? w[r] : 1.0;
	int m = jac_entries(J, i, !isfinite(wi), S);
	const int *c = S->cols;
	const double *v = S->vals;
	if (beta) {
            /* List the row only once, then scatter its weighted dot
               product directly into the coefficient accumulator. */
            for (int h = 0; h < nrhs; h++) {
                xtx_len offset = (xtx_len)h * J->p;
                double dot = 0.0;
                for (int u = 0; u < m; u++) dot += v[u] * beta[offset+c[u]];
                dot *= wi;
                if (!isfinite(dot) && m < J->p) m = jac_entries(J, i, 1, S);
                for (int u = 0; u < m; u++) o[offset+c[u]] += dot * v[u];
            }
            continue;
        }
        if (!w) {
	    for (int u = 0; u < m; u++) o[c[u]] += v[u] * v[u];
	    continue;
	}
	int wexc = exceptional_weight(wi);
	for (int u = 0; u < m; u++) {
	    double x = v[u];
	    if (wexc || exceptional_entry(x))
		o[c[u]] += weighted_entry(wi, x, x);
	    else
		o[c[u]] += (wi * x) * x;
	}
    }
}

static void gram_reduce(const xtx_jrows *J, const int *rows, xtx_len n, const double *w, const double *beta, int nrhs,
			int nthreads_req, double *o)
{
    check_rows(rows, n, J->n);
    int p = J->p;
    if (beta && !rows && J->nd == 1 && !J->s[0]) {
        const sctx *s = &J->d[0]->design;
        if (nrhs == 1 ? xtx_tiles_product(s,beta,w,nthreads_req,NULL,o)
                      : xtx_tiles_many(s,NULL,n,p,beta,w,nrhs,o)) return;
    }
    if (J->nd == 2 && (!w || xtx_core_all_finite(w, n)) &&
	(!beta || xtx_core_all_finite(beta, (xtx_len) p * nrhs))) {
	double times = beta ? p * abs_max(beta, (xtx_len) p * nrhs) * (w ? fmax(1.0, abs_max(w, n)) : 1.0) : ALONE;
	J = needed_terms(J, rows, n, NULL, NULL, times, nthreads_req);
    }
    xtx_len len = (xtx_len)p * nrhs;
    xtx_zero(o, len);
    int T = 1;
    if (xtx_worker_count(nthreads_req, n / XTX_RED_MIN_ROWS) > 1) {
	double work = (double) n * (JAC_ROW_COST + 2.0 * jac_head_entries(J, rows, n));
	T = xtx_reduce_threads(nthreads_req, n, work*nrhs, (double) len);
    }
    scratch *S = alloc_scratch(T, p, J->nd);
    double **acc = xtx_chunk_acc(o, T, len);
    xtx_sums *sums = xtx_sums_new(n, T, JAC_ROW_COST, acc, len);
    int t;
#ifdef _OPENMP
#pragma omp parallel for if(T > 1) num_threads(T) schedule(static)
#endif
    for (t = 0; t < T; t++) {
	if (t > 0) xtx_zero(acc[t], len);
	xtx_len end = xtx_chunk_start(n, T, t + 1, 1);
	for (xtx_len i = xtx_chunk_start(n, T, t, 1), m; i < end; i += m) {
	    m = xtx_sums_room(&sums[t], end - i);
	    jac_gram_reduce_rows(J, rows, w, beta, nrhs, i, i + m, &S[t], acc[t]);
	    xtx_sums_add(&sums[t], m);
	}
	xtx_sums_end(&sums[t]);
    }
    xtx_combine(acc, T, len);
}


void xtx_rows_gram_diag(const xtx_jrows *J, const int *rows, xtx_len n, const double *w,
                        int nthreads_req, double *o)
{
    gram_reduce(J, rows, n, w, NULL, 1, nthreads_req, o);
}


void xtx_rows_gram_many(const xtx_jrows *J, const double *w, const double *beta,
                        int nrhs, int nthreads_req, double *o)
{
    gram_reduce(J, NULL, J->n, w, beta, nrhs, nthreads_req, o);
}

static void mirror_gram(double *o, int p, int groups)
{
    xtx_len work = 0;
    for (int g = 0; g < groups; g++) {
        double *og = o + (xtx_len) p * p * g;
        for (int j = 0; j < p; j++) {
            for (int k = j + 1; k < p; k++)
                og[k + (xtx_len) j * p] = og[j + (xtx_len) k * p];
            work += p - j;
            if (work >= XTX_OUTPUT_CHUNK && xtx_check_interrupt) {
                xtx_check_interrupt();
                work = 0;
            }
        }
    }
}

/* ------------------------------------------------------------------------
   Gram blocks of selected columns, optionally per group (Kata 3d4a, qxxc)
   ------------------------------------------------------------------------ */

/* Reduce rows in input order, then columns. In particular, never flatten
   a repeated-column quadratic form into one sequence of additions. */
void xtx_collapse(int p, const int *cols, int k, const double *b, int m,
                  double *tmp, double *out)
{
    if (tmp && k != m) xtx_error("non-square quadratic form");
    for (int i = 0; i < k; i++)
        if (cols[i] < 0 || cols[i] >= p) xtx_error("column index out of range");
    xtx_zero(out, (xtx_len) p * (tmp ? p : m));
    for (int j = 0; j < m; j++) {
        double *dst = out + (xtx_len) p * (tmp ? cols[j] : j);
        double *v = tmp ? tmp : dst;
        if (tmp) xtx_zero(tmp, p);
        for (int i = 0; i < k; i++) v[cols[i]] += b[(xtx_len) j * k + i];
        if (tmp)
            for (int i = 0; i < p; i++) dst[i] += tmp[i];
    }
}

static colsel make_colsel(int p, const int *cols, int nc)
{
    colsel S;
    S.start = (int *) xtx_alloc((size_t) p + 1, sizeof(int));
    S.pos = (int *) xtx_alloc(nc > 0 ? (size_t) nc : 1, sizeof(int));
    memset(S.start, 0, sizeof(int) * ((size_t) p + 1));
    for (int k = 0; k < nc; k++) {
	int c = cols ? cols[k] : k;
	if (c < 0 || c >= p) xtx_error("internal error: column index out of range");
	S.start[c + 1]++;
    }
    for (int c = 0; c < p; c++) S.start[c + 1] += S.start[c];
    int *next = (int *) xtx_alloc((size_t) p + 1, sizeof(int));
    memcpy(next, S.start, sizeof(int) * ((size_t) p + 1));
    for (int k = 0; k < nc; k++) S.pos[next[cols ? cols[k] : k]++] = k;
    return S;
}

/* The selected entries of a row (cols, vals of m entries): their output
   positions and values; returns how many (at most nc). */
static int select_entries(const colsel *C, const int *cols, const double *vals, int m,
			  int *pos, double *sv)
{
    int k = 0;
    for (int u = 0; u < m; u++) {
	int c = cols[u];
	for (int e = C->start[c]; e < C->start[c + 1]; e++) {
	    pos[k] = C->pos[e];
	    sv[k++] = vals[u];
	}
    }
    return k;
}

/* Restore request order, including interleaved repeats. A different
   order can overflow before a cancellation. */
static void selected_row(const xtx_jrows *J, const colsel *C, xtx_len i,
                         const double *outer, scratch *s, double *x)
{
    int m = jac_entries(J, i, 1, s);
    for (int u = 0; u < m; u++) {
        int h = s->cols[u];
        double z = outer ? s->vals[u] * outer[i] : s->vals[u];
        for (int j = C->start[h]; j < C->start[h + 1]; j++) x[C->pos[j]] = z;
    }
}

/* Resolve selected numeric columns once. A NULL source denotes an intercept. */
static const double **numeric_sources(const xtx_jrows *J, const colsel *C, int k)
{
    if (J->nd != 1 || J->s[0] || !k) return NULL;
    const xtx_rows *K = J->d[0];
    for (int t = 0; t < K->nterm; t++) {
        const rterm *T = K->term + t;
        if (!T->ncomp && T->count == 1) continue;
        if (T->ncomp != 1 || T->comp[0].isfac || T->count != T->comp[0].nc) return NULL;
    }
    const double **src = xtx_alloc(k, sizeof(*src));
    for (int t = 0; t < K->nterm; t++) {
        const rterm *T = K->term + t;
        for (int h = 0; h < T->count; h++) {
            int col = T->off + h;
            for (int j = C->start[col]; j < C->start[col + 1]; j++)
                src[C->pos[j]] = T->ncomp ? T->comp[0].num + (xtx_len) h * K->n : NULL;
        }
    }
    return src;
}

/* For a direct or wide dense selection, compute V' X' in panels. Keep factors
   on the sparse path. If any selected value is unsafe, the caller
   recomputes in row order, including any panels already written. */
static int quad_sel_dense(const xtx_jrows *J, const colsel *C, int k,
                          const double *V, const double *outer, double *out,
                          const double *b, double *xb)
{
    if (J->n < 2) return 0;
    const double **src = outer ? NULL : numeric_sources(J, C, k);
    int direct = src != NULL;
    if (k < 32 && !direct) return 0;
    for (int d = 0; d < J->nd; d++) {
        const xtx_rows *K = J->d[d];
        for (int t = 0; t < K->nterm; t++)
            for (int h = 0; h < K->term[t].ncomp; h++)
                if (K->term[t].comp[h].isfac) return 0;
    }
    if (!xtx_core_safe_product(V, (xtx_len) k * k)) return 0;
    scratch *s = direct ? NULL : alloc_scratch(1, J->p, J->nd);
    int block = J->n < DENSE_BLOCK ? (int) J->n : DENSE_BLOCK;
    int limit = xtx_block_rows(k, XTX_BLAS_PANEL);
    if (block > limit) block = limit;
    double *X = (double *) xtx_alloc((size_t) k * block, sizeof(double));
    double *Y = (double *) xtx_alloc((size_t) k * block, sizeof(double));
    for (xtx_len i = 0; i < J->n; i += block) {
        int nb = J->n - i < block ? (int) (J->n - i) : block;
        if (direct) {
            for (int j = 0; j < k; j++)
                for (int r = 0; r < nb; r++)
                    X[(xtx_len) r * k + j] = src[j] ? src[j][i + r] : 1.;
        } else {
            for (int r = 0; r < nb; r++)
                selected_row(J, C, i + r, outer, s, X + (xtx_len) r * k);
        }
        if (!xtx_core_safe_product(X, (xtx_len) k * nb)) return 0;
        if (xb) xtx_dgemv("T", k, nb, 1., X, k, b, 1, 0., xb+i, 1);
        xtx_dgemm("T", "N", k, nb, k, 1., V, k, X, k, 0., Y, k);
        for (int r = 0; r < nb; r++) {
            xtx_len base = (xtx_len) r * k;
            long double sum = 0.;
            for (int j = 0; j < k; j++) sum += X[base + j] * Y[base + j];
            out[i + r] = (double) sum;
        }
    }
    return 1;
}

/* The selected columns of the terms that cancel are all +0: renumber the
   selection, V and b without them. Returns the number of columns left. */
static int needed_columns(const xtx_jrows *J, colsel *C, const int **cols, int k, const double **V, const double **b)
{
    char *listed = (char *) xtx_alloc(J->p > 0 ? J->p : 1, 1);
    memset(listed, 0, J->p);
    for (int t = 0; t < J->d[0]->nterm; t++) memset(listed + J->d[0]->term[t].off, 1, J->d[0]->term[t].count);
    int *at = (int *) xtx_alloc(k > 0 ? 2 * (size_t) k : 1, sizeof(int)), *left = at + k, m = 0;
    for (int j = 0; j < k; j++) {
        int c = *cols ? (*cols)[j] : j;
        if (!listed[c]) continue;
        left[m] = c;
        at[m++] = j;
    }
    if (m == k) return k;
    double *W = (double *) xtx_alloc(m > 0 ? (size_t) m * (m + 1) : 1, sizeof(double)), *y = W + (size_t) m * m;
    for (int j = 0; j < m; j++) {
        for (int i = 0; i < m; i++) W[i + (xtx_len) j * m] = (*V)[at[i] + (xtx_len) at[j] * k];
        if (b) y[j] = (*b)[at[j]];
    }
    *V = W;
    if (b) *b = y;
    *cols = left;
    *C = make_colsel(J->p, left, m);
    return m;
}

void xtx_rows_predict_sel(const xtx_jrows *J, const int *cols, int k,
                       const double *V, const double *outer, int nthreads, double *out,
                          const double *b, double *xb)
{
    xtx_len kk = (xtx_len) k * k;
    double vmax = abs_max(V, kk);
    colsel C = make_colsel(J->p, cols, k);
    double times = INFINITY;
    if (J->nd == 2 && xtx_core_all_finite(V, kk) && (!b || xtx_core_all_finite(b, k)) &&
        (!outer || xtx_core_all_finite(outer, J->n)))
        times = k * vmax * (outer ? fmax(1.0, abs_max(outer, J->n)) : 1.0);
    J = needed_terms(J, NULL, J->n, &C, NULL, times, nthreads);
    if (J->nd == 2) k = needed_columns(J, &C, &cols, k, &V, b ? &b : NULL);
    if (!k) { xtx_zero(out, J->n); if (xb) xtx_zero(xb,J->n); return; }
    /* Keep repeated columns on the ordered row path to avoid BLAS
       regrouping a cancellation. */
    int repeats = 0;
    for (int j = 0; j < k && !repeats; j++) {
        int h = cols ? cols[j] : j;
        repeats = C.start[h + 1] - C.start[h] > 1;
    }
    if (!repeats && quad_sel_dense(J, &C, k, V, outer, out, b, xb)) return;
    int T = xtx_worker_count(nthreads, J->n);
    scratch *S = alloc_scratch(T, J->p, J->nd);
    int *pos = (int *) xtx_alloc((size_t) T * k, sizeof(int));
    double *val = (double *) xtx_alloc((size_t) T * k, sizeof(double));
    xtx_len i;
#ifdef _OPENMP
#pragma omp parallel for if(T > 1) num_threads(T) schedule(static)
#endif
    for (i = 0; i < J->n; i++) {
        int t = xtx_thread_id();
        scratch *s = S + t;
        int *c = pos + (xtx_len) t * k;
        double *x = val + (xtx_len) t * k;
        int m = jac_entries(J, i, 0, s);
        int a = select_entries(&C, s->cols, s->vals, m, c, x);
        if (outer)
            for (int j = 0; j < a; j++) x[j] *= outer[i];
        /* Sparse entries arrive in parent order. Restore request order
           before accumulation without expanding omitted zeros. */
        for (int j = 1; j < a; j++) {
            int h = j, col = c[j];
            double value = x[j];
            while (h && c[h - 1] > col) {
                c[h] = c[h - 1];
                x[h] = x[h - 1];
                h--;
            }
            c[h] = col;
            x[h] = value;
        }
        /* Bound both the projection and its final product with the row. */
        double norm = abs_sum(x, a);
        if (!(norm * vmax * fmax(1., norm) < SAFE_BOUND) ||
            (outer && !isfinite(outer[i]))) {
            selected_row(J, &C, i, outer, s, x);
            for (int j = 0; j < k; j++) c[j] = j;
            a = k;
        }
        out[i] = b ? entries_predict(c,x,a,b,V,k,xb+i) : quad_row(c, x, a, V, k);
    }
}

/* The selected entries of the row in S, in pos and val; all of them, where
   they are, when C is NULL. */
static int row_selection(const colsel *C, const scratch *S, int m, int *pos, double *val,
			 const int **p, const double **v)
{
    *p = C ? pos : S->cols;
    *v = C ? val : S->vals;
    return C ? select_entries(C, S->cols, S->vals, m, pos, val) : m;
}

typedef struct {
    const xtx_jrows *A, *B;
    const colsel *CA, *CB;
    int na, nb, sym, same;
    const int *rows, *grp;
    const double *w;
    int G;
    const double **src;
} selgram;

typedef struct {
    const selgram *P;
    scratch *SA, *SB;
    int *pos;
    double *val;
    xtx_len kk;
} selgram_job;

/* Rows r0 .. r1 - 1 of the blocks, added to o (na x nb per group; the
   upper triangle only when symmetric).  A row lists every column of a
   factor whose selected entries meet a non-finite selected entry of the
   other factor or a non-finite weight: the dense block's 0 * Inf. */
static xtx_len selgram_rows(const void *ctx, int t, xtx_len r0, xtx_len r1,
                            double budget, double *o)
{
    const selgram_job *job = ctx;
    const selgram *P = job->P;
    scratch *SA = &job->SA[t], *SB = job->SB ? &job->SB[t] : NULL;
    xtx_len b = 2 * job->kk * t;
    int *posa = job->pos + b, *posb = posa + job->kk;
    double *vala = job->val + b, *valb = vala + job->kk;
    const int *pa = posa, *pb;
    const double *va = vala, *vb;
    int na = P->na, nb = P->nb;
    double scan = P->src ? JAC_ROW_COST : jac_scan_work(P->A);
    if (P->B) scan += jac_scan_work(P->B);
    xtx_len blk = (xtx_len) na * nb, r;
    for (r = r0; r < r1 && budget > 0; r++) {
        budget -= scan;
	int g = 0;
	if (P->grp) {
	    g = P->grp[r];
	    if (g < 1 || g > P->G) continue;
	    g -= 1;
	}
	xtx_len i = row_at(P->rows, r);
	double wi = P->w ? P->w[r] : 1.0;
	int badw = !isfinite(wi);
	double *og = o + blk * g;
	int m = 0, ka = na;
	if (P->src) {
	    for (int j = 0; j < na; j++) {
		posa[j] = j;
		vala[j] = P->src[j] ? P->src[j][i] : 1.;
	    }
	} else {
	    m = jac_entries(P->A, i, badw, SA);
	    ka = row_selection(P->CA, SA, m, posa, vala, &pa, &va);
	}
	if (P->sym) {
	    if (!P->src && !badw && any_nonfinite(va, ka)) {
		m = jac_entries(P->A, i, 1, SA);
		ka = row_selection(P->CA, SA, m, posa, vala, &pa, &va);
	    }
	    budget -= m + ka * (ka + 1.0);
	    int end = product_end(SA->resume, ka, ka);
	    for (int u = SA->resume; u < end; u++) {
		int exceptional = P->w && (exceptional_weight(wi)
		    || exceptional_entry(va[u]));
		double wu = P->w && !exceptional ? wi * va[u] : va[u];
		for (int t = 0; t < ka; t++) {
		    if (pa[t] < pa[u]) continue;
		    og[pa[u] + (xtx_len) pa[t] * na] += exceptional ? weighted_entry(wi, va[u], va[t])
			: wu * va[t];
		}
	    }
	    if (end < ka) { SA->resume = end; return r; }
	    SA->resume = 0;
	    continue;
	}
	int kb;
	if (P->same) {
	    kb = row_selection(P->CB, SA, m, posb, valb, &pb, &vb);
	    if (!badw && (any_nonfinite(va, ka) || any_nonfinite(vb, kb))) {
		m = jac_entries(P->A, i, 1, SA);
		ka = row_selection(P->CA, SA, m, posa, vala, &pa, &va);
		kb = row_selection(P->CB, SA, m, posb, valb, &pb, &vb);
	    }
	} else {
	    int mb = jac_entries(P->B, i, badw, SB);
	    kb = row_selection(P->CB, SB, mb, posb, valb, &pb, &vb);
	    if (!badw) {
		int bada = any_nonfinite(va, ka), badb = any_nonfinite(vb, kb);
		if (bada) {
		    mb = jac_entries(P->B, i, 1, SB);
		    kb = row_selection(P->CB, SB, mb, posb, valb, &pb, &vb);
		}
		if (badb) {
		    m = jac_entries(P->A, i, 1, SA);
		    ka = row_selection(P->CA, SA, m, posa, vala, &pa, &va);
		}
	    }
	    budget -= mb;
	}
	budget -= (double) m + ka + kb + (double) ka * kb;
	int end = product_end(SA->resume, ka, kb);
	for (int u = SA->resume; u < end; u++) {
	    int exceptional = P->w && (exceptional_weight(wi)
		|| exceptional_entry(va[u]));
	    double wu = P->w && !exceptional ? wi * va[u] : va[u];
	    double *oc = og + pa[u];
	    for (int t = 0; t < kb; t++)
		oc[(xtx_len) pb[t] * na] += exceptional ? weighted_entry(wi, va[u], vb[t]) : wu * vb[t];
	}
	if (end < ka) { SA->resume = end; return r; }
	SA->resume = 0;
    }
    return r;
}

/* The selected pass costs about 20 ns per row entry vs 6 ns per
   result entry for a structured product once the moments are made.
   Round 20 / 6 up to 4 to favor structured moments near the crossover.
   Restrict the selected kernel to blocks at least 16 times smaller,
   where skipping the full allocation yields substantial savings. For
   grouped products that saving applies to every group separately. */
static int small_gram_block(double pp, int na, int nb)
{
    return pp >= 4096 && 16.0 * na * nb <= pp;
}

int xtx_gram_select(double pp, int na, int nb, double n, double entries)
{
    if (!small_gram_block(pp, na, nb)) return 0;
    if (entries < 0) return -1;
    return pp > 4.0 * n * entries;
}

/* The structured loop wins at about 2,000 rows per group (50 columns,
   200,000 rows). Check both the upper bound and the selected batch.
   Larger-than-int row positions stay on the long-index row kernel. */
int xtx_gram_large_groups(xtx_len n, int G)
{
    return G > 0 && n / G >= 2000;
}

int xtx_gram_candidate(xtx_len n, int p, int na, int nb, int G)
{
    return n <= INT_MAX && xtx_gram_large_groups(n, G) && !small_gram_block((double) p * p, na, nb);
}

int xtx_gram_counts(int n, const int *codes, int G, const double *w, int *cuts)
{
    if (w && !xtx_core_safe_product(w, n)) return 0;
    memset(cuts, 0, ((size_t) G + 1) * sizeof(int));
    for (int i = 0; i < n; i++) {
	int g = codes[i];
	if (g > 0 && g <= G) cuts[g - 1]++;
    }
    for (int g = 1; g <= G; g++) cuts[g] += cuts[g - 1];
    return xtx_gram_large_groups(cuts[G], G);
}

void xtx_gram_order(int n, const int *codes, int G, int *cuts, int *order, int base)
{
    for (int i = n; i-- > 0;) {
	int g = codes[i];
	if (g > 0 && g <= G) order[--cuts[g - 1]] = i + base;
    }
}

/* Are the rows of two designs without scales the same? */
static int same_rows_of(const xtx_jrows *A, const xtx_jrows *B)
{
    const xtx_rows *a = A->d[0], *b = B->d[0];
    if (A->nd != 1 || A->s[0] || A->n != B->n || A->p != B->p || a->nterm != b->nterm) return 0;
    for (int t = 0; t < a->nterm; t++) {
	const rterm *u = &a->term[t], *v = &b->term[t];
	if (u->off != v->off || u->count != v->count || !same_layout(u, v)) return 0;
	for (xtx_len r0 = 0; r0 < A->n; r0 += SCAN_ROWS)
	    if (!same_values(u, v, A->n, NULL, r0, A->n - r0 < SCAN_ROWS ? (int) (A->n - r0) : SCAN_ROWS)) return 0;
    }
    return 1;
}

/* The scale of B as weights: multiplied into the rows of B, an extreme one
   takes them out of range where w x y is not. NULL when B has no such scale. */
static const double *extreme_scale(const xtx_jrows *B)
{
    const double *s = B->s[0];
    if (B->nd != 1 || !s || !B->n || xtx_core_safe_scale(s, B->scalar[0] ? 1 : B->n)) return NULL;
    if (!B->scalar[0]) return s;
    double *w = (double *) xtx_alloc((size_t) B->n, sizeof(double));
    for (xtx_len i = 0; i < B->n; i++) w[i] = s[0];
    return w;
}

void xtx_rows_gram_sel(const xtx_jrows *A, const int *ca, int na,
		       const xtx_jrows *B, const int *cb, int nb,
		       const int *rows, xtx_len n, const double *w,
		       const int *grp, int G, int nthreads_req, double *o)
{
    xtx_jrows plain;
    const double *scale = B && !w && !rows ? extreme_scale(B) : NULL;
    if (scale) {
	w = scale;
	plain = *B;
	plain.s[0] = NULL;
	plain.scalar[0] = 0;
	B = !ca && !cb && same_rows_of(A, &plain) ? NULL : &plain;
    }
    int same = B == NULL;
    int sym = same && cb == NULL;
    if (same) B = A;
    if (B->n != A->n) xtx_error("non-conformable arguments");
    check_rows(rows, n, A->n);
    if (!grp) G = 1;
    if (!ca) na = A->p;
    if (!cb) nb = sym ? na : B->p;
    colsel CA, CB;   /* unset when every column is taken */
    if (ca) CA = make_colsel(A->p, ca, na);
    if (cb) CB = make_colsel(B->p, cb, nb);
    /* The zeros of one design would meet the entries of another. */
    double times = same && (!w || xtx_core_all_finite(w, n)) ? 1.0 : INFINITY;
    A = needed_terms(A, rows, n, ca ? &CA : NULL, same && cb ? &CB : NULL, times, nthreads_req);
    B = same ? A : needed_terms(B, rows, n, cb ? &CB : NULL, NULL, INFINITY, nthreads_req);
    xtx_len len = (xtx_len) na * nb * G;
    xtx_clear_output(o, len);
    selgram P = {A, same ? NULL : B, ca ? &CA : NULL, cb ? &CB : NULL, na, nb, sym, same && !sym, rows, grp, w, G,
                 sym && ca ? numeric_sources(A, &CA, na) : NULL};
    int T = 1;
    if (xtx_worker_count(nthreads_req, n / XTX_RED_MIN_ROWS) > 1) {
        double ma = jac_head_entries(A, rows, n);
        int pa = listed_columns(A), pb = listed_columns(B);
        double fa = pa > 0 ? (double) na / pa : 0.0, fb = pb > 0 ? (double) nb / pb : 0.0;
        double work = (same ? 1 : 2) * JAC_ROW_COST + ma * fa * ma * fb + ma;
        T = xtx_reduce_threads(nthreads_req, n, n * work, (double) len);
    }
    int kmax = na > nb ? na : nb;
    scratch *SA = alloc_scratch(T, A->p, A->nd);
    scratch *SB = same ? NULL : alloc_scratch(T, B->p, B->nd);
    int *pos = (int *) xtx_alloc(2 * (size_t) T * (kmax > 0 ? kmax : 1), sizeof(int));
    double *val = (double *) xtx_alloc(2 * (size_t) T * (kmax > 0 ? kmax : 1), sizeof(double));
    xtx_len kk = kmax > 0 ? kmax : 1;
    selgram_job job = { &P, SA, SB, pos, val, kk };
    jac_reduce(n, T, len, o, selgram_rows, &job);
    if (sym) mirror_gram(o, na, G);
}
