/*
 *  XtX core: row-entry kernels for designs the structured kernels decline
 *  (Kata xrtg; see xtx_core.h).
 *
 *  Row i of the dense matrix is the intercept followed, for each term, by
 *  the product of its components' columns (numeric columns and contrast
 *  columns), the first component varying fastest.  xtx_row_entries() lists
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
#include "xtx_arithmetic.h"
#ifdef _OPENMP
#include <omp.h>
#ifndef _WIN32
#include <unistd.h>
#endif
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

long xtx_process_id(void)
{
#if defined(_OPENMP) && !defined(_WIN32)
    return (long)getpid();
#else
    return 1;
#endif
}

/* Not OpenMP's present maximum alone: a package that sets it to one for the
   whole process (mgcv::gam() does) must not undo a number that the user gave.
   The default of xtx_threads() follows it. */
int xtx_max_threads(long owner)
{
    (void)owner;
    int most = 1;
#ifdef _OPENMP
    /* A fork inherits the OpenMP runtime without its workers. Also
       constrain any BLAS using that runtime before querying its limits. */
    if (owner != xtx_process_id()) {
        omp_set_num_threads(1);
        return 1;
    }
    const char *set = getenv("OMP_NUM_THREADS");
    long given = set ? strtol(set, NULL, 10) : 0; /* (the first of a list: the outer level) */
    /* A launcher can narrow the CPU mask after OpenMP initializes.
       Its team size can still reflect the old mask. */
    if (given < 1 || given > INT_MAX) most = omp_get_num_procs();
    else {
        most = omp_get_max_threads();
        if (given > most) most = (int) given;
    }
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
        xtx_len longest = xtx_block_count(xtx_block_count(n, partition), T);
        longest = xtx_block_count(longest*partition, unit);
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
    double every = ceil(fmax(1.0, XTX_SUM_INTERVAL * cells / fmax(1.0, work) / BLOCK)) * BLOCK;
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
    /* The last merge can write directly to the caller's buffer. */
    for (int a = 0; a < S->count; a++) {
	const double *restrict total = S->total[a];
	double *restrict part = S->part[a];
	for (xtx_len j = 0; j < S->len[a]; j++) part[j] = total[j] + part[j];
    }
}

xtx_sums *xtx_sums_new(xtx_len rows, int T, double work, double *const *acc, xtx_len len)
{
    xtx_sums *S = (xtx_sums *) xtx_alloc((size_t) T, sizeof(xtx_sums));
    for (int t = 0; t < T; t++)
	xtx_sums_init(&S[t], xtx_chunk_start(rows, T, t + 1, 1) - xtx_chunk_start(rows, T, t, 1), work, 1, &acc[t], &len);
    return S;
}

/* One ordinary row block, reduced to fit the panel workspace. */
static int dense_block_rows(xtx_len n, int width)
{
    int limit = xtx_block_rows(width, XTX_BLAS_PANEL);
    if (limit > BLOCK) limit = BLOCK;
    return n > 0 && n < limit ? (int) n : limit;
}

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
    rcomp *comp;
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

xtx_rows *xtx_rows_for_product(const sctx *S, int order, double na)
{
    xtx_rows *K = xtx_alloc(1,sizeof(*K));
    *K = (xtx_rows){.design=*S,.n=S->n,.p=S->p,.nterm=S->nt,.order=order,.na=na};
    return K;
}

xtx_rows *xtx_rows_new(const sctx *S, int order, double na)
{
    xtx_rows *K = xtx_rows_for_product(S,order,na);
    K->term = (rterm *) xtx_alloc(S->nt > 0 ? S->nt : 1, sizeof(rterm));
    size_t count = 0;
    for (int t = 0; t < S->nt; t++) count += S->t[t].nf + S->t[t].nn;
    rcomp *components = xtx_alloc(count ? count : 1, sizeof(rcomp));
    for (int t = 0; t < S->nt; t++) {
	const sterm *T = &S->t[t];
	rterm *R = &K->term[t];
	R->ncomp = T->nf + T->nn;
	R->comp = components;
	components += R->ncomp;
	R->simple = !T->nf && T->nn > 0;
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
		if (C->nc != 1) R->simple = 0;
		/* The row kernel scans every numeric column before it
		   knows whether a factor has an empty contrast row. */
		R->work += C->nc;
	    }
	    C->stride = stride;
	    stride *= C->nc;
	}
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

/* All factor terms share the same missing-code, overflow and sparse
   contrast checks, including interactions with scalar numeric variables. */
static int component_entries(const xtx_rows *K, const rterm *T, xtx_len i, int force,
                             int *cols, double *vals)
{
    int m = 0, nc = T->ncomp;
    /* missing codes; can zero contrast entries be skipped safely? */
    int dense = force;
    int lev[SMAXC];
    double bound = 1.0;
    for (int c = 0; c < nc; c++) {
	const rcomp *C = &T->comp[c];
	if (C->isfac) {
	    int r = level_of(C, i);
	    lev[c] = r;
	    if (r < 0) {
		for (int j = 0; j < T->count; j++) {
		    cols[j] = T->off + j;
		    vals[j] = K->na;
		}
		return T->count;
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
    /* every running product is at most `bound` in absolute value */
    if (!(bound < SAFE_BOUND)) dense = 1;

    int nch[SMAXC], pos[SMAXC];
    for (int c = 0; c < nc; c++) {
	const rcomp *C = &T->comp[c];
	pos[c] = 0;
	if (C->isfac)
	    nch[c] = dense ? C->nc : (int) (C->cr->start[lev[c] + 1] - C->cr->start[lev[c]]);
	else
	    nch[c] = C->nc;
	if (nch[c] == 0) return 0;
    }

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
    return m;
}

/* Intercepts and scalar numeric products always list their entries,
   even when zero. Preserve the host's multiplication order. */
static inline int term_entries(const xtx_rows *K, int t, xtx_len i, int force, int *cols,
                               double *vals)
{
    const rterm *T = &K->term[t];
    if (T->ncomp == 0) {
        for (int j = 0; j < T->count; j++) {
            cols[j] = T->off + j;
            vals[j] = 1.0;
        }
        return T->count;
    }
    if (!T->simple) return component_entries(K, T, i, force, cols, vals);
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
int xtx_row_entries(const xtx_rows *K, xtx_len i, int force, int *cols, double *vals)
{
    int m = 0;
    for (int t = 0; t < K->nterm; t++) m += term_entries(K, t, i, force, cols + m, vals + m);
    return m;
}

/* ------------------------------------------------------------------------
   Jacobians
   ------------------------------------------------------------------------ */

static void check_scales(xtx_scales s, xtx_len n)
{
    if (s.count < 0 || (s.count && !s.items)) xtx_error("invalid scales");
    for (int k = 0; k < s.count; k++) {
        xtx_operand a = s.items[k];
        if ((a.n != 1 && a.n != n) || (a.n && !a.v))
            xtx_error("a scale needs one value or one per row");
    }
}

void xtx_jrows_init(xtx_jrows *J, const xtx_rows *d1, xtx_scales s1,
                    const xtx_rows *d2, xtx_scales s2, xtx_scales outer)
{
    if (d2 && (d2->p != d1->p || d2->n != d1->n))
        xtx_error("the two designs must have the same dimensions");
    if (!d2 && s2.count) xtx_error("scale without a second design");
    check_scales(s1,d1->n);
    check_scales(s2,d1->n);
    check_scales(outer,d1->n);
    *J = (xtx_jrows){.d={d1,d2}, .scale={s1,s2}, .outer=outer,
                     .nd=d2 ? 2 : 1, .p=d1->p, .n=d1->n};
}

/* Force a full row when an implicit zero would meet a nonfinite
   multiplier, even if a later multiplier is zero. */
static inline int force_scales(xtx_scales s, xtx_len row)
{
    for (int j = 0; j < s.count; j++) {
        xtx_operand a = s.items[j];
        if (!isfinite(a.v[a.n == 1 ? 0 : row])) return 1;
    }
    return 0;
}

static inline void scale_entries(xtx_scales s, xtx_len row, double *v, int m)
{
    for (int j = 0; j < s.count; j++) {
        xtx_operand a = s.items[j];
        double w = a.v[a.n == 1 ? 0 : row];
        for (int k = 0; k < m; k++) v[k] *= w;
    }
}

typedef struct xtx_jwork {
    const xtx_jrows *jac;
    int *cols;
    double *vals;
    int *where;   /* p entries, all -1 between calls */
    int *pcols;   /* the entries of the second design pending (p) */
    double *pvals;
    int aligned;  /* jac_aligned(), -1 before the first row */
} scratch;

static scratch *alloc_scratch(int nthreads, int p, int nd)
{
    size_t cap = (size_t) nd * at_least_one(p);
    scratch *S = (scratch *) xtx_alloc(nthreads, sizeof(scratch));
    for (int t = 0; t < nthreads; t++) {
	S[t].cols = (int *) xtx_alloc(cap, sizeof(int));
	S[t].vals = (double *) xtx_alloc(cap, sizeof(double));
	S[t].where = NULL;
	S[t].pcols = NULL;
	S[t].pvals = NULL;
	S[t].aligned = -1;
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
static int jac_entries_aligned(const xtx_jrows *J, xtx_len i, int f0, int f1, scratch *S)
{
    const xtx_rows *d0 = J->d[0], *d1 = J->d[1];
    int p = J->p, *cols = S->cols, *where = S->where;
    double *vals = S->vals;
    int *tc = cols + p;      /* the second design's term (the first takes at most p) */
    double *tv = vals + p;
    int m = 0, pend = 0;
    for (int t = 0; t < d0->nterm; t++) {
	int m1 = term_entries(d0, t, i, f0, cols + m, vals + m);
        scale_entries(J->scale[0],i,vals+m,m1);
        int m2 = term_entries(d1, t, i, f1, tc, tv);
        scale_entries(J->scale[1],i,tv,m2);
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
static int combined_entries(const xtx_jrows *J, xtx_len i, int force, scratch *S)
{
    int *cols = S->cols;
    double *vals = S->vals;
    int f0 = force || force_scales(J->scale[0],i);
    int f1 = force || force_scales(J->scale[1],i);
    if (J->nd == 2) {
        if (S->aligned < 0) S->aligned = jac_aligned(J);
        if (S->aligned) return jac_entries_aligned(J,i,f0,f1,S);
    }
    int m = xtx_row_entries(J->d[0],i,f0,cols,vals);
    scale_entries(J->scale[0],i,vals,m);
    if (J->nd == 1) return m;

    int *where = S->where;
    for (int u = 0; u < m; u++) where[cols[u]] = u;
    int m2 = xtx_row_entries(J->d[1], i, f1, cols + m, vals + m);
    scale_entries(J->scale[1],i,vals+m,m2);
    int out = m;
    for (int u = m; u < m + m2; u++) {
	int c = cols[u];
	double v = vals[u];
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

static int jac_entries(const xtx_jrows *J, xtx_len i, int force, scratch *S)
{
    int m = combined_entries(J,i,force || force_scales(J->outer,i),S);
    scale_entries(J->outer,i,S->vals,m);
    return m;
}

/* The physical reader can retain the parent width. Output panels and
   all arithmetic see the requested columns only, including repeats. */
typedef struct xtx_colsel {
    int *start, *pos;
    int width;
    const double **sources;
} colsel;

static int select_entries(const colsel *, const int *, const double *, int, int *, double *);

int xtx_jrows_width(const xtx_jrows *J)
{
    return J->selection ? J->selection->width : J->p;
}

xtx_jwork *xtx_jwork_new(const xtx_jrows *J)
{
    scratch *s = J->selection && J->selection->sources ? xtx_alloc(1,sizeof(*s))
                                                        : alloc_scratch(1,J->p,J->nd);
    s->jac = J;
    return s;
}

int xtx_jwork_entries(xtx_jwork *s, xtx_len row, int force, int *cols, double *vals)
{
    if (s->jac->gather) row = s->jac->gather[row];
    const colsel *c = s->jac->selection;
    if (c && c->sources) {
        for (int j = 0; j < c->width; j++) {
            cols[j] = j;
            vals[j] = c->sources[j] ? c->sources[j][row] : 1.0;
        }
        scale_entries(s->jac->scale[0],row,vals,c->width);
        scale_entries(s->jac->outer,row,vals,c->width);
        return c->width;
    }
    int m = jac_entries(s->jac,row,force,s);
    if (c) return select_entries(c,s->cols,s->vals,m,cols,vals);
    memcpy(cols,s->cols,(size_t)m*sizeof(*cols));
    memcpy(vals,s->vals,(size_t)m*sizeof(*vals));
    return m;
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
    double x[BLOCK], y[BLOCK];
    return a == b || !memcmp(rows_of(a, size, rows, r0, m, x), rows_of(b, size, rows, r0, m, y), m * size);
}

/* Nonfinite inputs cannot certify cancellation. */
static double largest(const double *x, int m)
{
    double top = 0;
    for (int i = 0; i < m; i++) {
        if (!isfinite(x[i])) return INFINITY;
        if (fabs(x[i]) > top) top = fabs(x[i]);
    }
    return top;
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
    double bound = 1.0, buf[BLOCK];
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
    double buf[2][BLOCK];
    const double *s[2];
    int step[2], opposite = 1;
    for (int d = 0; d < 2; d++) {
        /* Subtraction appends a sign without copying the vector.
           Only a scalar sign can be removed without another rounding. */
        xtx_scales sgn = J->scale[d];
        if (sgn.count > 1) {
            if (sgn.count != 2 || sgn.items[1].n != 1 || sgn.items[1].v[0] != -1.)
                return INFINITY;
            opposite ^= 1;
        }
        xtx_operand a = sgn.count ? sgn.items[0] : (xtx_operand){&one,1};
        step[d] = a.n != 1;
        s[d] = step[d] ? rows_of(a.v,sizeof(double),rows,r0,m,buf[d]) : a.v;
    }
    uint64_t a, b, other = 0;
    if (!step[0] && !step[1]) m = 1;
    for (int i = 0; i < m; i++) {
	memcpy(&a, s[0] + i * step[0], sizeof(a));
	memcpy(&b, s[1] + i * step[1], sizeof(b));
	other |= a ^ b ^ ((uint64_t)opposite << 63);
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
    xtx_len b, nblocks = xtx_block_count(n, BLOCK);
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
	xtx_len r0 = b * BLOCK;
	int m = n - r0 < BLOCK ? (int) (n - r0) : BLOCK;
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
   term has a column in the selection (NULL: every column) and does not
   cancel (see cancel_terms() for `times`). Returns how many it needs. */
static int mark_needed(const xtx_jrows *J, const int *rows, xtx_len n, const colsel *C1,
		       double times, int nthreads_req, char *need)
{
    const xtx_rows *K = J->d[0];
    int same_columns = J->nd == 1 || jac_aligned(J), kept = 0;
    for (int t = 0; t < K->nterm; t++) {
	int a = K->term[t].off, b = a + K->term[t].count;
	need[t] = !same_columns || !C1 || C1->start[b] > C1->start[a];
    }
    if (J->nd == 2 && same_columns && times < SAFE_BOUND && !J->outer.count)
        cancel_terms(J, rows, n, times, nthreads_req, need);
    for (int t = 0; t < K->nterm; t++) kept += need[t];
    return kept;
}

/* J with these terms only, on the same columns. */
static const xtx_jrows *needed_terms(const xtx_jrows *J, const int *rows, xtx_len n, const colsel *C1,
				     double times, int nthreads_req)
{
    if (J->nd == 1 && !C1) return J;
    char *need = (char *) xtx_alloc(J->d[0]->nterm > 0 ? J->d[0]->nterm : 1, 1);
    int kept = mark_needed(J, rows, n, C1, times, nthreads_req, need);
    if (kept == J->d[0]->nterm) return J;
    xtx_jrows *R = (xtx_jrows *) xtx_alloc(1, sizeof(xtx_jrows));
    *R = *J;
    for (int d = 0; d < J->nd; d++) R->d[d] = keep_terms(J->d[d], need, kept);
    return R;
}

int xtx_rows_needed(const xtx_jrows *J, double times, char *need)
{
    return mark_needed(J, NULL, J->n, NULL, times, 1, need);
}

/* Restore request order, including interleaved repeats. A different
   order can overflow before a cancellation. */
static void selected_row(const xtx_jrows *J, const colsel *C, xtx_len i,
                         scratch *s, double *x)
{
    int m = jac_entries(J, i, 1, s);
    for (int u = 0; u < m; u++) {
        int h = s->cols[u];
        double z = s->vals[u];
        for (int j = C->start[h]; j < C->start[h + 1]; j++) x[C->pos[j]] = z;
    }
}

static void project_rows(const xtx_jrows *J, const int *rows, xtx_len n, const double *b, int K,
		   int nthreads_req, double *o)
{
    int p = xtx_jrows_width(J);
    /* An infinite coefficient also multiplies the implicit zeros.
       Keep all other rows and right-hand sides on checked arithmetic. */
    int force = !xtx_core_all_finite(b,(xtx_len)p*K);
    if (!J->selection && !force) J = needed_terms(J,rows,n,NULL,ALONE,nthreads_req);
    /* Direct numeric selections need only the requested positions.
       Other readers may stage a full parent row per source, plus the
       second design's position map and pending columns. */
    const colsel *sel = J->selection;
    double entry = sizeof(int)+sizeof(double);
    double bytes = sel ? p*entry : 0;
    if (!sel || !sel->sources)
        bytes += J->p*(J->nd*entry + (J->nd == 2 ? entry+sizeof(int) : 0));
    int T = xtx_reduce_threads(nthreads_req,n,(double)n*p*K,bytes/sizeof(double));
    scratch **workers = xtx_alloc(T,sizeof(*workers));
    for (int t = 0; t < T; t++) workers[t] = xtx_jwork_new(J);
    int *index = J->selection ? xtx_alloc((size_t)T*p,sizeof(*index)) : NULL;
    double *value = J->selection ? xtx_alloc((size_t)T*p,sizeof(*value)) : NULL;
    xtx_len i;
#ifdef _OPENMP
#pragma omp parallel for if(T > 1) num_threads(T) schedule(static)
#endif
    for (i = 0; i < n; i++) {
        int t = xtx_thread_id();
        scratch *s = workers[t];
        int *c = index ? index + (xtx_len)t*p : s->cols;
        double *x = value ? value + (xtx_len)t*p : s->vals;
        xtx_len r = row_at(rows,i);
        int m = J->selection ? xtx_jwork_entries(s,r,force,c,x) : jac_entries(J,r,force,s);
        if (sel && !sel->sources && (force || any_nonfinite(x,m))) {
            selected_row(J,sel,r,s,x);
            for (int j = 0; j < p; j++) c[j] = j;
            m = p;
        }
        for (int k = 0; k < K; k++)
            o[i+n*k] = xtx_project_entries(m,c,x,b+(xtx_len)k*p,NULL);
    }
}

/* Fixed row overhead shared by interrupt accounting and scheduling. */
#define JAC_ROW_COST 32.0

static double jac_scan_work(const xtx_jrows *J)
{
    return JAC_ROW_COST + J->d[0]->scan_work + (J->nd == 2 ? J->d[1]->scan_work : 0.0);
}

/* A quadratic is the sum of rounded products of x and the rounded
   projections xV. The row norm bounds every partial dot by norm*vmax
   and the mass of all contributions by norm*vmax*norm. A term crosses
   at most 2d+2 rounding steps, including both sums. Allow for rounding
   the reference dots and products too, and for tiny intermediates. */
static inline int quad_accepted(double z, int d, double norm, double vmax)
{
    double projection = norm*vmax;
    double mass = projection*norm;
    double bound = (2.*d+6)*DBL_EPSILON*mass + (2.*d*DBL_MIN)*(norm+1.);
    if (!(projection < SAFE_BOUND && mass < SAFE_BOUND)) return 0;
    return norm == 0 || vmax == 0 || xtx_projection_accepted(z,bound);
}

/* The final sum can amplify a tiny projection error. On failure round
   each exact dot to binary64, multiply once, then sum those rounded
   products exactly. Restore implicit targets if their projection could
   overflow, since zero times infinity must propagate. */
static double replay_quad(const int *c, const double *x, int d, xtx_len stride,
                          const double *V, int p, double norm, double vmax)
{
    int expand = d < p && !(norm*vmax < SAFE_BOUND);
    xtx_exact sum = {0};
    double ordinary = 0;
    for (int t = 0; t < (expand ? p : d); t++) {
        int j = expand || !c ? t : c[t], k = t;
        if (expand) for (k = 0; k < d && c[k] != j; k++) {}
        double z = xtx_project_exact(d,c,x,stride,V+(xtx_len)j*p,NULL);
        double u = xtx_rounded_product(z,k < d ? x[k*stride] : 0.);
        xtx_exact_add(&sum,1,1,u);
        ordinary += u;
    }
    return sum.invalid ? ordinary : xtx_exact_value(&sum);
}

/* The active columns are the only terms of both sums. A repeated
   selection has a distinct coefficient position for each copy. */
static double quad_row(const int *c, const double *x, int d,
                       const double *V, int p, double vmax)
{
    double q = 0, norm = 0;
    for (int t = 0; t < d; t++) {
        const double *col = V+(xtx_len)c[t]*p;
        double z = 0;
        for (int j = 0; j < d; j++) z += x[j]*col[c[j]];
        q += xtx_rounded_product(x[t],z);
        norm += fabs(x[t]);
    }
    return quad_accepted(q,d,norm,vmax) ? q : replay_quad(c,x,d,1,V,p,norm,vmax);
}

double xtx_quad_entries(const int *col, const double *x, int count, const double *V, int p, double vmax)
{
    return quad_row(col,x,count,V,p,vmax);
}

int xtx_quad_accepted(double z, int d, double norm, double vmax)
{
    return quad_accepted(z,d,norm,vmax);
}

void xtx_quad_panel(const double *X, int m, int p, const double *V, double vmax,
                    double *work, double *out)
{
    double *norm = work+(xtx_len)m*p;
    xtx_dgemm("N","N",m,p,p,1,X,m,V,p,0,work,m);
    xtx_zero(out,m);
    xtx_zero(norm,m);
    for (int j = 0; j < p; j++) {
        const double *z = work+(xtx_len)j*m, *col = X+(xtx_len)j*m;
        for (int i = 0; i < m; i++) {
            out[i] += xtx_rounded_product(col[i],z[i]);
            norm[i] += fabs(col[i]);
        }
    }
    for (int i = 0; i < m; i++)
        if (!quad_accepted(out[i],p,norm[i],vmax))
            out[i] = replay_quad(NULL,X+i,p,m,V,p,norm[i],vmax);
}

/* The tile dispatcher supplies worker-local scratch for one sparse
   row. Do not start a nested reduction or allocate inside a worker. */
void xtx_rows_quad_block(const xtx_rows *K, xtx_len first, int m, const double *V,
                         double vmax, int *cols, double *vals, double *out)
{
    for (int i = 0; i < m; i++) {
        int k = xtx_row_entries(K,first+i,0,cols,vals);
        out[i] = quad_row(cols,vals,k,V,K->p,vmax);
    }
}

/* Compressed sparse columns in O(n + nnz + p): the rows are split into T
   chunks (boundaries fixed by n and T), each counted into its own p column
   counts; the fill then writes chunk t of column j from cp[j] plus the
   entries of the chunks before it, rows in order.  The result does not
   depend on T. Bound additional column counters by the row count, so
   the work and space for prefix sums stay O(n + p). */

struct xtx_sparse {
    const xtx_jrows *J;
    const double *matrix; /* plain matrix term already in column order */
    int T;
    scratch *work;  /* both passes enumerate the same rows */
    int64_t *cnt;   /* T x p: chunk t's counts at cnt + t p, then its cursors */
};

xtx_sparse *xtx_rows_sparse_count(const xtx_jrows *J, int nthreads_req, int64_t *cp)
{
    xtx_len n = J->n;
    int p = J->p;
    int T = xtx_reduce_threads(nthreads_req, n, n * jac_scan_work(J), p);
    if (p && T - 1 > n / p) T = 1 + (int) (n / p);
    J = needed_terms(J, NULL, n, NULL, ALONE, nthreads_req);
    xtx_sparse *P = (xtx_sparse *) xtx_alloc(1, sizeof(xtx_sparse));
    P->J = J;
    P->matrix = J->nd == 1 && !J->scale[0].count && !J->outer.count ? xtx_matrix_view(&J->d[0]->design) : NULL;
    P->T = T;
    P->cnt = (int64_t *) xtx_alloc((size_t) T * (p > 0 ? p : 1), sizeof(int64_t));
    P->work = P->matrix ? NULL : alloc_scratch(T, p, J->nd);
    int64_t *cnt = P->cnt;

    int t;
#ifdef _OPENMP
#pragma omp parallel for if(T > 1) num_threads(T) schedule(static, 1)
#endif
    for (t = 0; t < T; t++) {
	int64_t *c = cnt + (size_t) t * p;
	xtx_len i0 = xtx_chunk_start(n, T, t, 1), i1 = xtx_chunk_start(n, T, t + 1, 1);
	if (P->matrix) {
	    for (int j = 0; j < p; j++) {
		const double *x = P->matrix + j*n;
		int64_t count = 0;
		for (xtx_len i = i0; i < i1; i++) count += x[i] != 0;
		c[j] = count;
	    }
	    continue;
	}
	scratch *St = &P->work[t];
	for (int j = 0; j < p; j++) c[j] = 0;
	for (xtx_len i = i0; i < i1; i++) {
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
    int32_t *i32 = wide ? NULL : (int32_t *) ii;
    int64_t *i64 = wide ? (int64_t *) ii : NULL;

    int t;
#ifdef _OPENMP
#pragma omp parallel for if(T > 1) num_threads(T) schedule(static, 1)
#endif
    for (t = 0; t < T; t++) {
	int64_t *next = cnt + (size_t) t * p;
	xtx_len i0 = xtx_chunk_start(n, T, t, 1), i1 = xtx_chunk_start(n, T, t + 1, 1);
	if (P->matrix) {
	    for (int j = 0; j < p; j++) {
		const double *x = P->matrix + j*n;
		int64_t k = next[j];
		for (xtx_len i = i0; i < i1; i++) if (x[i] != 0) {
		    if (wide) i64[k] = (int64_t) i;
		    else i32[k] = (int32_t) i;
		    xx[k++] = x[i];
		}
	    }
	    continue;
	}
	scratch *St = &P->work[t];
	for (xtx_len i = i0; i < i1; i++) {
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
    int block = dense_block_rows(n, J->p);
    xtx_len nblocks = xtx_block_count(n, block);
    int p = J->p, nthreads = xtx_worker_count(nthreads_req, nblocks);
    J = needed_terms(J, NULL, n, NULL, ALONE, nthreads_req);
    scratch *S = alloc_scratch(nthreads, p, J->nd);
    double *buf = (double *) xtx_alloc((size_t) nthreads * block * (p > 0 ? p : 1),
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
	double *B = buf + (size_t) t * block * p;
	xtx_len i0 = b * block;
	int nb = (int) (n - i0 < block ? n - i0 : block);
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
    J = needed_terms(J, NULL, J->n, NULL, ALONE, 1);
    void *mark = xtx_mark();
    scratch *S = alloc_scratch(1, J->p, J->nd);
    double total = 0;
    for (xtx_len r = 0; r < k; r++) total += jac_entries(J, r, 0, S);
    xtx_release(mark);
    return k > 0 ? total / (double) k : 0.0;
}

void xtx_rows_finite(const xtx_jrows *J, int nthreads_req, int *o)
{
    xtx_len n = J->n;
    int p = J->p, nthreads = xtx_worker_count(nthreads_req, n);
    J = needed_terms(J, NULL, n, NULL, ALONE, nthreads_req);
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

static xtx_len jac_gram_reduce_rows(const xtx_jrows *J, const double *w,
                                    const double *beta, int nrhs, scratch *S,
                                    xtx_len r0, xtx_len r1, double budget, double *o)
{
    double scan = jac_scan_work(J);
    xtx_len r;
    for (r = r0; r < r1 && budget > 0; r++) {
        xtx_len i = r;
        double wi = w ? w[r] : 1.0;
        int m = jac_entries(J, i, !isfinite(wi), S);
        budget -= scan + 2.0 * nrhs * m;
        const int *c = S->cols;
        const double *v = S->vals;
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
    }
    return r;
}

void xtx_rows_gram_many(const xtx_jrows *J, const double *w, const double *beta,
                        int nrhs, int nthreads_req, double *o)
{
    xtx_len n = J->n;
    int p = J->p;
    if (J->nd == 1 && !J->scale[0].count && !J->outer.count) {
        const sctx *s = &J->d[0]->design;
        if (nrhs == 1 ? xtx_tiles_product(s,beta,w,nthreads_req,NULL,o)
                      : xtx_tiles_many(s,NULL,n,p,beta,w,nrhs,o)) return;
    }
    if (J->nd == 2 && (!w || xtx_core_all_finite(w, n)) &&
        xtx_core_all_finite(beta, (xtx_len) p * nrhs)) {
        double times = p * abs_max(beta, (xtx_len) p * nrhs) * (w ? fmax(1.0, abs_max(w, n)) : 1.0);
        J = needed_terms(J, NULL, n, NULL, times, nthreads_req);
    }
    xtx_len len = (xtx_len)p * nrhs;
    xtx_clear_output(o, len);
    int T = xtx_reduce_threads(nthreads_req, n, n * jac_scan_work(J) * nrhs, (double) len);
    scratch *S = alloc_scratch(T,p,J->nd);
    /* Charge actual entries and products against the interrupt budget. */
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
                xtx_len limit = from + xtx_sums_room(&sums[t], end - from);
                next[t] = jac_gram_reduce_rows(J,w,beta,nrhs,S+t,from,limit,budget,acc[t]);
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

static colsel make_colsel(int p, const int *cols, int nc)
{
    colsel S = {.width=nc};
    S.start = (int *) xtx_alloc((size_t) p + 1, sizeof(int));
    S.pos = (int *) xtx_alloc(nc > 0 ? (size_t) nc : 1, sizeof(int));
    memset(S.start, 0, sizeof(int) * ((size_t) p + 1));
    for (int k = 0; k < nc; k++) {
	int c = cols ? cols[k] : k;
	if (c < 0 || c >= p) xtx_error("internal error: column index out of range");
	S.start[c]++;
    }
    /* A stable backward scatter turns the inclusive ends into starts. */
    for (int c = 0; c < p; c++) S.start[c + 1] += S.start[c];
    for (int k = nc; k-- > 0;) S.pos[--S.start[cols ? cols[k] : k]] = k;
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

/* Resolve positions against the original term offsets. Numeric selections
   need neither a parent-width inverse map nor any discarded factor tables.
   A NULL source is an intercept. Only consecutive columns from one numeric
   buffer form a matrix view, irrespective of the addresses of other terms. */
static const double **numeric_sources(const xtx_jrows *J, const int *cols, int k,
                                      const double **matrix)
{
    if (J->nd != 1 || k <= 0) return NULL;
    const sctx *s = &J->d[0]->design;
    if (!s->nt) return NULL;
    void *mark = xtx_mark();
    const double **src = xtx_alloc(k,sizeof(*src));
    const sterm *t = NULL;
    int contiguous = 1;
    for (int j = 0; j < k; j++) {
        int c = cols ? cols[j] : j;
        if ((unsigned)c >= (unsigned)s->p) xtx_error("internal error: column index out of range");
        if (!t || c < t->off || c-t->off >= t->count) {
            t = s->t+xtx_term_at(s,c);
            if (c < t->off || c-t->off >= t->count || t->nf || t->dummy || t->nn > 1 ||
                (t->nn ? (!t->num[0] || t->nnc[0] != t->count) : t->count != 1)) {
                xtx_release(mark);
                return NULL;
            }
            if (j) contiguous = 0;
        }
        if (j && cols && c != cols[j-1]+1) contiguous = 0;
        src[j] = t->nn ? t->num[0]+(xtx_len)(c-t->off)*s->n : NULL;
    }
    if (matrix && contiguous && !J->gather && !J->scale[0].count && !J->outer.count)
        *matrix = src[0];
    return src;
}

static int mapped_quad(const xtx_jrows *J, const int *cols, int k, const double *V, int threads, double *out);

/* Plain matrices, numeric terms and selected columns share one packed
   panel. Factors stay sparse. A row is always evaluated in its requested
   positions, so repeated columns retain distinct coefficients of V. */
void xtx_rows_quad(const xtx_jrows *parent, const int *cols, int p,
                   const int *rows, xtx_len n, const double *V, int threads, double *out)
{
    if (rows && cols) xtx_error("invalid quadratic selection");
    if (!cols) p = parent->p;
    if (!rows) n = parent->n;
    if (!n || !p) { xtx_zero(out,n); return; }
    check_rows(rows,n,parent->n);
    if (!rows && mapped_quad(parent,cols,p,V,threads,out)) return;
    double vmax = abs_max(V,(xtx_len)p*p);
    colsel selected = {.width=p};
    xtx_jrows view = *parent;
    if (!view.selection) {
        selected.sources = numeric_sources(parent,cols,p,NULL);
        if (selected.sources) view.selection = &selected;
        else {
            if (cols) selected = make_colsel(parent->p,cols,p);
            view = *needed_terms(parent,rows,n,cols ? &selected : NULL,p*vmax,threads);
            if (cols) view.selection = &selected;
        }
    }
    const double **src = view.selection ? view.selection->sources : NULL;
    int direct = src && !view.scale[0].count && !view.outer.count && !view.gather;
    int dense = 1;
    if (!src) for (int d = 0; d < view.nd; d++) {
        const xtx_rows *r = view.d[d];
        for (int j = 0; j < r->nterm; j++)
            for (int f = 0; f < r->term[j].ncomp; f++)
                if (r->term[j].comp[f].isfac) dense = 0;
    }
    /* Unscaled factor rows already have the requested layout. Use the
       same sparse reader and checked quadratic as the tiled executor. */
    int sparse = !dense && view.nd == 1 && !view.selection && !view.gather &&
                 !rows && !view.scale[0].count && !view.outer.count;
    xtx_len width = 2*(xtx_len)p+1;
    int block = dense ? xtx_block_rows(width,XTX_BLAS_PANEL) : 1;
    if (sparse) {
        xtx_len span = xtx_block_count(n,xtx_worker_count(threads,n));
        block = span < BLOCK ? (int)span : BLOCK;
    }
    if (block > n) block = (int)n;
    xtx_len blocks = xtx_block_count(n,block);
    int T = xtx_worker_count(threads,blocks);
    scratch **workers = direct || sparse ? NULL : xtx_alloc(T,sizeof(*workers));
    if (workers) for (int t = 0; t < T; t++) workers[t] = xtx_jwork_new(&view);
    int *index = direct ? NULL : xtx_alloc((size_t)T*p,sizeof(int));
    double *value = direct ? NULL : xtx_alloc((size_t)T*p,sizeof(double));
    xtx_len size = dense ? block*width : 0;
    double *panel = dense ? xtx_alloc((size_t)T*size,sizeof(double)) : NULL;
    int blas = dense ? xtx_blas_begin() : 0;
    xtx_len b;
#ifdef _OPENMP
#pragma omp parallel for if(T > 1) num_threads(T) schedule(static)
#endif
    for (b = 0; b < blocks; b++) {
        int t = xtx_thread_id();
        xtx_len first = b*block;
        int m = n-first < block ? (int)(n-first) : block;
        if (sparse) {
            xtx_rows_quad_block(view.d[0],first,m,V,vmax,index+(xtx_len)t*p,
                                value+(xtx_len)t*p,out+first);
            continue;
        }
        double *X = dense ? panel+t*size : NULL;
        if (direct) {
            for (int j = 0; j < p; j++) {
                double *dest = X+(xtx_len)j*m;
                if (!src[j]) for (int i = 0; i < m; i++) dest[i] = 1;
                else if (!rows) memcpy(dest,src[j]+first,(size_t)m*sizeof(double));
                else for (int i = 0; i < m; i++) dest[i] = src[j][row_at(rows,first+i)];
            }
        } else {
            int *c = index+(xtx_len)t*p;
            double *x = value+(xtx_len)t*p;
            if (dense) xtx_zero(X,(xtx_len)m*p);
            for (int i = 0; i < m; i++) {
                xtx_len r = row_at(rows,first+i);
                int k = xtx_jwork_entries(workers[t],r,0,c,x);
                if (dense) {
                    for (int j = 0; j < k; j++) X[i+(xtx_len)m*c[j]] = x[j];
                    continue;
                }
                out[first+i] = quad_row(c,x,k,V,p,vmax);
            }
        }
        if (dense) xtx_quad_panel(X,m,p,V,vmax,X+(xtx_len)m*p,out+first);
    }
    if (dense) xtx_blas_end(blas);
}

int xtx_core_dense_quad(const double *X, xtx_len n, int p, const double *V, int threads, double *out)
{
    if (!n || !p) return 0;
    colsel columns = {.width=p,.sources=xtx_alloc(p,sizeof(*columns.sources))};
    for (int j = 0; j < p; j++) columns.sources[j] = X+j*n;
    xtx_jrows view = {.n=n,.p=p,.selection=&columns};
    xtx_rows_quad(&view,NULL,p,NULL,n,V,threads,out);
    return 1;
}

/* Native grouped row readers historically also accept an unmatched
   observation (NA for scores, out-of-set for selected groups). Normalize
   to the reducer's excluded code without copying ordinary memberships. */
static xtx_partition product_groups(const int *codes, xtx_len n, int G, int score)
{
    int *normalized = NULL;
    int omitted = 0;
    if (codes) for (xtx_len i = 0; i < n; i++) {
        int code = codes[i];
        if (code >= 1 && code <= G) continue;
        omitted = 1;
        if (!score && !code) continue;
        if (score && code != INT_MIN) xtx_error("group code out of range");
        if (!normalized) {
            normalized = xtx_alloc(n,sizeof(int));
            memcpy(normalized,codes,n*sizeof(int));
        }
        normalized[i] = 0;
    }
    xtx_partition by = xtx_group_membership(normalized ? normalized : codes,n,codes ? G : 1,omitted);
    by.checked = codes != NULL;
    return by;
}

static void row_tables(xtx_jrows *x)
{
    for (int j = 0; j < x->nd; j++) {
        const xtx_rows *r = x->d[j];
        if (!r->term) x->d[j] = xtx_rows_new(&r->design,r->order,r->na);
    }
}

const xtx_jrows *xtx_jrows_ready(const xtx_jrows *x)
{
    for (int j = 0; j < x->nd; j++) if (!x->d[j]->term) {
        xtx_jrows *z = xtx_alloc(1,sizeof(*z));
        *z = *x;
        row_tables(z);
        return z;
    }
    return x;
}

static int component_size(const sterm *t, int c)
{
    return t->ckind[c] ? t->nnc[t->cidx[c]] : t->fnc[t->cidx[c]];
}

/* The columns lo .. hi of a term of numbers alone. */
static sterm numeric_part(const sterm *t, int lo, int hi, xtx_len n)
{
    sterm z = *t;
    z.num = xtx_alloc(1,sizeof(*z.num));
    z.nnc = xtx_alloc(1,sizeof(int));
    z.num[0] = t->num[0]+lo*n;
    z.nnc[0] = z.ns = z.count = hi-lo+1;
    return z;
}

/* A term is a product of components, so its columns are all combinations of
   theirs. Keep the columns of each component that a request uses. */
static sterm narrow_term(const sterm *t, int order, const int *start, xtx_len n, int **map)
{
    sterm z = *t;
    int nc = t->nf+t->nn, contrasts = 0;
    for (int f = 0; f < t->nf; f++) contrasts |= t->cm[f] != NULL;
    for (int c = 0, step = 1; c < nc; step *= component_size(t,c++)) {
        int size = component_size(t,c);
        map[c] = xtx_alloc(size,sizeof(int));
        memset(map[c],0,(size_t)size*sizeof(int));
        for (int j = 0; j < t->count; j++)
            if (start[t->off+j] < start[t->off+j+1]) map[c][j/step%size] = 1;
        /* Formulaic multiplies variables with several columns first. A
           value must not depend on which of them are selected. */
        int whole = t->ckind[c] ? order == XTX_ROWS_FORMULAIC && (t->nn > 1 || contrasts)
                                : t->cm[t->cidx[c]] && nc > 1;
        if (whole) for (int j = 0; j < size; j++) map[c][j] = 1;
        else if (t->ckind[c]) {
            /* Columns of a matrix stay adjacent. */
            int lo = 0, hi = size-1;
            while (!map[c][lo]) lo++;
            while (!map[c][hi]) hi--;
            for (int j = lo; j <= hi; j++) map[c][j] = 1;
        }
        int width = 0;
        for (int j = 0; j < size; j++) map[c][j] = map[c][j] ? width++ : -1;
    }
    z.fnc = xtx_alloc((size_t)t->nf+1,sizeof(int));
    z.fstride = xtx_alloc((size_t)t->nf+1,sizeof(int));
    z.cm = xtx_alloc((size_t)t->nf+1,sizeof(*z.cm));
    z.cmap = xtx_alloc((size_t)t->nf+1,sizeof(*z.cmap));
    z.nnc = xtx_alloc((size_t)t->nn+1,sizeof(int));
    z.nstride = xtx_alloc((size_t)t->nn+1,sizeof(int));
    z.num = xtx_alloc((size_t)t->nn+1,sizeof(*z.num));
    z.kc = z.ns = z.count = 1;
    for (int c = 0; c < nc; c++) {
        int k = t->cidx[c], size = component_size(t,c), width = 0, lo = -1;
        const int *to = map[c];
        for (int j = 0; j < size; j++) if (to[j] >= 0) {
            if (lo < 0) lo = j;
            width++;
        }
        if (t->ckind[c]) {
            z.num[k] = t->num[k]+lo*n;
            z.nnc[k] = width;
            z.nstride[k] = z.count;
            z.ns *= width;
        } else {
            int levels = t->nrc[k];
            z.cm[k] = NULL;
            z.cmap[k] = NULL;
            if (t->cmap[k]) {
                int *level = xtx_alloc(levels,sizeof(int));
                for (int l = 0; l < levels; l++)
                    level[l] = t->cmap[k][l] < 0 ? -1 : to[t->cmap[k][l]];
                z.cmap[k] = level;
            } else if (width == size) z.cm[k] = t->cm[k];
            else {
                double *cm = xtx_alloc((size_t)levels*width,sizeof(double));
                for (int j = 0; j < size; j++) if (to[j] >= 0)
                    memcpy(cm+(xtx_len)to[j]*levels,t->cm[k]+(xtx_len)j*levels,levels*sizeof(double));
                z.cm[k] = cm;
            }
            z.fnc[k] = width;
            z.fstride[k] = z.count;
            z.kc *= width;
        }
        z.count *= width;
    }
    return z;
}

/* A selection is a design of its own: the requested terms, with as few
   other columns as their components allow. at[j] is the position there of
   requested column j. NULL if it would be much wider than the request. */
static const sctx *narrow_design(const sctx *s, int order, const int *cols, int k, int *at)
{
    colsel want = make_colsel(s->p,cols,k);
    sctx *z = xtx_alloc(1,sizeof(*z));
    *z = (sctx){.n=s->n,.t=xtx_alloc((size_t)s->nt+k,sizeof(sterm))};
    xtx_len width = 0;
    for (int i = 0; i < s->nt; i++) {
        const sterm *t = s->t+i;
        const int *start = want.start+t->off;
        if (start[0] == start[t->count]) continue;
        if (t->L < 1 || t->dummy) return NULL;
        int used = 0, nc = t->nf+t->nn;
        for (int j = 0; j < t->count; j++) used += start[j] < start[j+1];
        int **map = NULL, lo = 0;
        do {
            sterm part = *t;
            if (used < t->count && !t->nf && t->nn == 1) {
                /* Runs of columns of a matrix. */
                while (start[lo] == start[lo+1]) lo++;
                int hi = lo;
                while (hi+1 < t->count && start[hi+1] < start[hi+2]) hi++;
                part = numeric_part(t,lo,hi,s->n);
                used -= hi-lo+1;
            } else if (used < t->count) {
                map = xtx_alloc(nc,sizeof(*map));
                part = narrow_term(t,order,want.start,s->n,map);
                used = 0;
            } else used = 0;
            for (int j = lo, last = map ? t->count : lo+part.count; j < last; j++) {
                int to = map ? 0 : j-lo;
                if (map) for (int c = 0, from = 1, step = 1; c < nc; c++) {
                    int size = component_size(t,c), m = map[c][j/from%size];
                    if (m < 0) { to = -1; break; }
                    to += m*step;
                    from *= size;
                    step *= component_size(&part,c);
                }
                for (int e = start[j]; e < start[j+1]; e++) at[want.pos[e]] = (int)width+to;
            }
            lo += part.count;
            part.off = (int)width;
            width += part.count;
            if (width > 2*(xtx_len)k+8) return NULL;
            z->t[z->nt++] = part;
        } while (used);
    }
    z->p = (int)width;
    return z;
}

/* What the reducer reads for a side of a product. A selection of one design
   is a narrower design, and its scales are part of its columns. Requested
   column j is then column (*at)[j] of the product, or j if *at is NULL.
   Two designs, and gathered rows, have a reader of their own rows. */
static xtx_row_design select_view(xtx_jrows *x, colsel *selection, const int *cols, int k, int **at)
{
    *at = NULL;
    if (x->nd == 1 && !x->gather && !x->outer.count) {
        const xtx_rows *r = x->d[0];
        const sctx *s = &r->design;
        int *to = cols ? xtx_alloc(k,sizeof(int)) : NULL;
        if (!cols || (s = narrow_design(s,r->order,cols,k,to))) {
            if (cols) {
                x->d[0] = xtx_rows_for_product(s,r->order,r->na);
                x->p = s->p;
                int same = s->p == k;
                for (int j = 0; j < k && same; j++) same = to[j] == j;
                if (!same) *at = to;
            }
            xtx_row_design d = {.n=x->n,.p=s->p,.order=r->order};
            if (!x->scale[0].count && (d.matrix = xtx_matrix_view(s))) return d;
            d.S = s;
            d.composite = x;
            d.validated = x->validated;
            d.scale = x->scale[0].items;
            d.scales = x->scale[0].count;
            return d;
        }
    }
    xtx_row_design d = {.n=x->n,.p=cols ? k : x->p,.composite=x,.raw=1};
    if (cols) {
        const double **src = numeric_sources(x,cols,k,&d.matrix);
        if (src) {
            *selection = (colsel){.width=k,.sources=src};
            x->selection = selection;
            if (d.matrix) { d.composite = NULL; d.raw = 0; }
            return d;
        }
        row_tables(x);
        *selection = make_colsel(x->p,cols,k);
        *x = *needed_terms(x,NULL,x->n,selection,INFINITY,1);
        x->selection = selection;
    }
    return d;
}

/* The requested cells of a product of wider designs. */
static void copy_cells(const double *from, xtx_len p, const int *row, int na,
                       const int *col, int nb, xtx_len q, int G, double *out)
{
    for (int g = 0; g < G; g++, from += p*q) for (int j = 0; j < nb; j++, out += na) {
        const double *x = from+p*(col ? col[j] : j);
        if (!row) memcpy(out,x,na*sizeof(double));
        else for (int i = 0; i < na; i++) out[i] = x[row[i]];
    }
}

static double *wide_result(double *out, int wide, double p, double q, double G)
{
    if (!wide) return out;
    if (p*q*G > (double)PTRDIFF_MAX/sizeof(double)) xtx_error("the product is too large");
    return xtx_alloc((size_t)(p*q*G),sizeof(double));
}

/* Positions of distinct columns, or 0. */
static int distinct_columns(const int *at, int k, int p)
{
    char *used = xtx_alloc(p,1);
    memset(used,0,p);
    for (int j = 0; j < k; j++) {
        if (used[at[j]]) return 0;
        used[at[j]] = 1;
    }
    return 1;
}

static int mapped_quad(const xtx_jrows *J, const int *cols, int k, const double *V, int threads, double *out)
{
    void *mark = xtx_mark();
    xtx_jrows x = *J;
    colsel selection;
    int *at, done = 0;
    xtx_row_design d = select_view(&x,&selection,cols,k,&at);
    if (!d.raw && (!at || distinct_columns(at,k,d.p))) {
        if (at) {
            /* A column that nobody asked for has no coefficient. */
            double *wide = xtx_alloc((size_t)d.p*d.p,sizeof(double));
            xtx_zero(wide,(xtx_len)d.p*d.p);
            for (int j = 0; j < k; j++) for (int i = 0; i < k; i++)
                wide[at[i]+(xtx_len)d.p*at[j]] = V[i+(xtx_len)k*j];
            V = wide;
        }
        done = xtx_reduce_quadratic(&d,V,threads,out);
    }
    xtx_release(mark);
    return done;
}

void xtx_rows_project(const xtx_jrows *J, const int *cols, int k,
                      const int *rows, xtx_len n, const double *B, int K, int threads, double *out)
{
    if (rows && cols) xtx_error("invalid projection selection");
    if (!cols) k = J->p;
    if (!rows) n = J->n;
    check_rows(rows,n,J->n);
    if (!k || !K || !n) {
        xtx_clear_output(out,n*K);
        return;
    }
    void *mark = xtx_mark();
    xtx_jrows x = *J;
    colsel selection;
    int done = 0, *at = NULL;
    if (!rows) {
        xtx_row_design d = select_view(&x,&selection,cols,k,&at);
        const double *b = B;
        if (at && !distinct_columns(at,k,d.p)) b = NULL;
        else if (at) {
            /* A column that nobody asked for has no coefficient. */
            double *wide = xtx_alloc((size_t)d.p*K,sizeof(double));
            xtx_zero(wide,(xtx_len)d.p*K);
            for (int j = 0; j < K; j++) for (int i = 0; i < k; i++)
                wide[at[i]+(xtx_len)j*d.p] = B[i+(xtx_len)j*k];
            b = wide;
        }
        if (b && !d.raw) done = xtx_reduce_columns(&d,0,b,K,threads,out);
        if (at && done < K) {
            x = *J;
            row_tables(&x);
            selection = make_colsel(x.p,cols,k);
            x = *needed_terms(&x,NULL,x.n,&selection,INFINITY,1);
            x.selection = &selection;
        }
    }
    if (done < K) {
        if (!x.selection) row_tables(&x);
        project_rows(&x,rows,n,B+(xtx_len)done*k,K-done,threads,out+n*done);
    }
    xtx_release(mark);
}

static void cross_response(xtx_row_design d[2], const double *w, xtx_len n, int K,
                           xtx_partition by, int threads, double *out)
{
    d[1] = (xtx_row_design){.matrix=w,.n=n,.p=K};
    xtx_row_input response = {.real=K == 1 ? w : NULL,.length=n};
    xtx_reduce_product(d,K == 1 ? -1 : 1,response,XTX_ROW_ORDINARY,by,threads,out);
}

/* A column sum is a transpose product with the implicit unit column.
   An explicit response multiplies the completed design entries. */
void xtx_rows_crossprod(const xtx_jrows *J, const int *cols, int k,
                       const int *gather, xtx_len n, const double *w, int K,
                       const int *grp, int G, int threads, double *out)
{
    if (!grp) G = 1;
    if (!cols) k = J->p;
    if (!gather) n = J->n;
    else for (xtx_len i = 0; i < n; i++)
        if (gather[i] < 0 || gather[i] >= J->n) xtx_error("row index out of range");
    if (!n || !k || !K || !G) {
        xtx_clear_output(out,(xtx_len)k*K*G);
        return;
    }
    void *mark = xtx_mark();
    xtx_partition by = product_groups(grp,n,G,1);
    xtx_jrows x = *J;
    colsel selection;
    if (gather) {
        /* Select columns on the source. Apply row indices at the reader,
           including during replay. No copy of the gathered matrix. */
        x.gather = gather;
    }
    int *at;
    xtx_row_design d[2] = {select_view(&x,&selection,cols,k,&at)};
    x.n = d[0].n = n;
    double *final = out;
    int groups = K*G;
    out = wide_result(out,at != NULL,d[0].p,K,G);
    if (!w && K != 1) xtx_error("a unit response has one column");
    if (!grp && K > 1 && d[0].S && !xtx_packed_design(&d[0],0)) {
        /* A declined batch needs the complete row reader. Keep completed
           columns, including their checked cancellation and overflow. */
        int done = xtx_reduce_columns(d,1,w,K,threads,out);
        w += n*done;
        K -= done;
        double *rest = out+(xtx_len)d[0].p*done;
        if (K) cross_response(d,w,n,K,by,threads,rest);
    } else cross_response(d,w,n,K,by,threads,out);
    if (at) copy_cells(out,d[0].p,at,k,NULL,groups,groups,1,final);
    xtx_release(mark);
}

void xtx_rows_gram_diag(const xtx_jrows *J, const int *cols, int k, const double *w,
                        int threads, double *out)
{
    if (cols && !k) return;
    void *mark = xtx_mark();
    xtx_jrows x = *J;
    colsel selection;
    int *at;
    xtx_row_design d = select_view(&x,&selection,cols,k,&at);
    double *z = wide_result(out,at != NULL,d.p,1,1);
    xtx_reduce_diagonal(d,w,threads,z);
    if (at) copy_cells(z,d.p,at,k,NULL,1,1,1,out);
    xtx_release(mark);
}

static int same_scales(xtx_scales a, xtx_scales b)
{
    if (a.count != b.count) return 0;
    for (int i = 0; i < a.count; i++)
        if (a.items[i].v != b.items[i].v || a.items[i].n != b.items[i].n) return 0;
    return 1;
}

static int same_parent(const xtx_jrows *x, const xtx_jrows *y)
{
    if (x->nd != y->nd || x->p != y->p || !same_scales(x->outer,y->outer)) return 0;
    for (int i = 0; i < x->nd; i++)
        if (!same_scales(x->scale[i],y->scale[i]) ||
            x->d[i]->order != y->d[i]->order || x->d[i]->design.t != y->d[i]->design.t) return 0;
    return 1;
}

static int same_selection(const int *cx, const int *cy, int k)
{
    if (cx != cy) for (int i = 0; i < k; i++)
        if ((cx ? cx[i] : i) != (cy ? cy[i] : i)) return 0;
    return 1;
}

static xtx_scales *whole_scales(xtx_jrows *x)
{
    return x->nd == 1 && !x->outer.count ? &x->scale[0] : &x->outer;
}

/* An explicit weight multiplies two completed entries. Otherwise,
   paired whole-row scales belong to their operands. If one side has
   an unmatched outer multiplier, use that last factor as the weight.
   Storage identity only enables symmetry, never a different rounding. */
static xtx_row_input product_weight(xtx_jrows *x, xtx_jrows *y, const double *w, int *order)
{
    if (w) return (xtx_row_input){w,NULL,x->n};
    xtx_scales *a = whole_scales(x), *b = whole_scales(y);
    if (a->count == b->count) return (xtx_row_input){NULL,NULL,x->n};
    xtx_scales *s = a->count > b->count ? a : b;
    if (s == a) *order = XTX_ROW_SCALE_LEFT;
    xtx_operand last = s->items[--s->count];
    return (xtx_row_input){last.v,NULL,last.n};
}

void xtx_rows_gram_sel(const xtx_jrows *A, const int *ca, int na,
                       const xtx_jrows *B, const int *cb, int nb,
                       const double *w, const int *grp, int G, int threads, double *out)
{
    if (!ca) na = A->p;
    if (!B && !cb) { cb = ca; nb = na; }
    if (!B) B = A;
    if (!cb) nb = B->p;
    if (!grp) G = 1;
    xtx_len n = A->n;
    if (n != B->n) xtx_error("non-conformable arguments");
    if (!n || !na || !nb || !G) {
        xtx_clear_output(out,(xtx_len)na*nb*G);
        return;
    }
    void *mark = xtx_mark();
    xtx_jrows x = *A, y = *B;
    int order = XTX_ROW_ORDINARY;
    xtx_row_input weight = product_weight(&x,&y,w,&order);
    int same = na == nb && same_parent(&x,&y) && same_selection(ca,cb,na);
    colsel left, right;
    int *row, *col;
    xtx_row_design d[2] = {select_view(&x,&left,ca,na,&row)};
    if (!same) d[1] = select_view(&y,&right,cb,nb,&col);
    else col = row;
    xtx_len q = d[!same].p;
    double *z = wide_result(out,row || col,d[0].p,(double)q,G);
    xtx_reduce_product(d,!same,weight,order,product_groups(grp,n,G,0),threads,z);
    if (row || col) copy_cells(z,d[0].p,row,na,col,nb,q,G,out);
    xtx_release(mark);
}
