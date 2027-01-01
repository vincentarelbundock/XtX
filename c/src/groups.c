/*
 *  XtX core: groupings: codes, grouped sums, crosstabs, lookups, nesting (Kata a2yq; see xtx_core.h).
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

#include "xtx_core.h"
#include "xtx_arithmetic.h"
#include <string.h>
#include <stdlib.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

/* The integer NA of the hosts (R's NA_INTEGER, and the value NumPy's
   int32 arrays use for it by convention). */
#define XTX_NA_INT INT_MIN

/* ------------------------------------------------------------------------
   Codes: validity checks
   ------------------------------------------------------------------------ */

/* One branch-free pass over the codes, small next to the kernels that
   index by code. */
int xtx_codes_in_range(const int *c, xtx_len n, int G, int na_ok)
{
    xtx_partition p = xtx_group_membership(c,n,G,0);
    unsigned int g = G > 0 ? (unsigned int) G : 0u;
    int ok = 1;
    if (na_ok) {
	for (xtx_len i = 0; i < n; i++) ok &= (xtx_group_at(p,i) < g) | (c[i] == XTX_NA_INT);
    } else {
	for (xtx_len i = 0; i < n; i++) ok &= xtx_group_at(p,i) < g;
    }
    return ok;
}

void xtx_codes_check(const int *c, xtx_len n, int G)
{
    if (!xtx_codes_in_range(c, n, G, 0)) xtx_error("internal error: codes outside 1..G");
}

/* ------------------------------------------------------------------------
   Grouped sums of the columns of a matrix
   ------------------------------------------------------------------------ */

/* G x k sums of W (n x k) within codes 1..G. Workers own disjoint
   columns, or fixed row chunks combined in order for k = 1. */
static void gsum_rows(const int *codes, xtx_len n, int G, int k, const double *w, int stride,
		      xtx_len i0, xtx_len i1, double *o)
{
    xtx_partition p = xtx_group_membership(codes,n,G,0);
    /* Contiguous row-major inputs can be read in place. Partitions of
       columns retain the original row stride. */
    if (stride) {
        for (xtx_len i = i0; i < i1; i++) {
            double *row = o + xtx_group_at(p,i);
            for (int j = 0; j < k; j++) row[(xtx_len) j * G] += w[i * stride + j];
        }
        return;
    }
    for (int j = 0; j < k; j++) {
	const double *wj = w + (xtx_len) j * n;
	double *oj = o + (xtx_len) j * G;
	for (xtx_len i = i0; i < i1; i++) oj[xtx_group_at(p,i)] += wj[i];
    }
}

typedef struct {
    const int *codes;
    const double *w;
    double *out;
    xtx_len n;
    int G, k, stride, columns;
    xtx_sums sums;
} group_job;

static void group_batch(void *ctx, int t, xtx_len start, xtx_len end, int first, int last)
{
    group_job *jobs = ctx;
    int count = jobs->columns, j;
    if (first && t > 0) xtx_zero(jobs[t].out, jobs[t].G);
#ifdef _OPENMP
#pragma omp parallel for num_threads(count) schedule(static) if(count > 1)
#endif
    for (j = 0; j < count; j++) {
        group_job *p = &jobs[t + j];
        for (xtx_len i = start, m; i < end; i += m) {
            m = xtx_sums_room(&p->sums, end - i);
            gsum_rows(p->codes, p->n, p->G, p->k, p->w, p->stride, i, i + m, p->out);
            xtx_sums_add(&p->sums, m);
        }
        if (last) xtx_sums_end(&p->sums);
    }
}

void xtx_group_sum(const int *codes, xtx_len n, int G, int k, const double *w, int row_major, int ordered, int nt, double *o)
{
    xtx_codes_check(codes, n, G);
    xtx_len len = (xtx_len) G * k;
    memset(o, 0, sizeof(double) * (size_t) len);
    if (!n || !k) return;
    /* Prefer disjoint columns: workers write straight to the output
       and use no private copies. Split rows for a single column. */
    int T = xtx_reduce_threads(nt, k == 1 && !ordered ? n : k, (double) n * k, k == 1 ? G : 0);
    int rows = k == 1 ? T : 1, cols = k == 1 ? 1 : T;
    double **acc = rows > 1 ? xtx_chunk_acc(o, rows, len) : &o;
    group_job *jobs = (group_job *) xtx_alloc(T, sizeof(group_job));
    for (int t = 0; t < T; t++) {
        int r = rows == 1 ? 0 : t, c = cols == 1 ? 0 : t;
        xtx_len col = xtx_chunk_start(k, cols, c, 1);
        int width = (int) (xtx_chunk_start(k, cols, c + 1, 1) - col);
        xtx_len size = (xtx_len) width * G;
        xtx_len nr = xtx_chunk_start(n, rows, r + 1, 1) - xtx_chunk_start(n, rows, r, 1);
        jobs[t] = (group_job) { codes, w + col * (row_major ? 1 : n), acc[r] + col * G,
                                n, G, width, row_major ? k : 0, cols, {0} };
        if (!ordered) xtx_sums_init(&jobs[t].sums, nr, width, 1, &jobs[t].out, &size);
    }
    xtx_reduce_batches(n, rows, 1, 1, xtx_block_count(k, cols), group_batch, jobs);
    xtx_combine(acc, rows, len);
}

/* ------------------------------------------------------------------------
   Reductions within groups that need more than sums
   ------------------------------------------------------------------------ */

/* The variance of a group in a column: deviations from x0, its first value,
   so that a large offset costs nothing, with sums in pairs of doubles. */
typedef struct {
    double x0;     /* the first value */
    double m, me;  /* the sum of x - x0, then their mean (m), of scaled values with SHRINK */
    double s, se;  /* the sum of the squared deviations from the mean */
} stat_cell;

struct xtx_stat {
    int op, G, p, pass, squares, counted;   /* squares: the pass is over the squares */
    double na, *out;
    double *count;        /* rows, or frequencies, per group (var and sd) */
    stat_cell *cell;      /* G x p (var and sd) */
    unsigned char *flag;  /* G x p, except nobs */
};

enum { SEEN = 1, UNKNOWN = 2, VARIES = 4, SHRINK = 8, GROW = 16 };
#define STAT_SCALE 0x1p600

int xtx_stat_code(const char *name)
{
    static const char *const names[] = {"min", "max", "varying", "nobs", "var", "sd"};
    for (int k = 0; k < 6; k++)
	if (!strcmp(name, names[k])) return k;
    return -1;
}

#define STAT_HEAD ((sizeof(xtx_stat) + 7) / 8 * 8)
size_t xtx_stat_size(int op, int G, int p)
{
    if (op == XTX_STAT_NOBS) return STAT_HEAD;
    size_t count = op >= XTX_STAT_VAR ? sizeof(double) : 0;
    size_t cell = op >= XTX_STAT_VAR ? sizeof(stat_cell) + 1 : 1;
    if ((size_t)p > (SIZE_MAX-count)/cell) return SIZE_MAX;
    size_t row = count + (size_t)p*cell;
    if (row && (size_t)G > (SIZE_MAX-STAT_HEAD)/row) return SIZE_MAX;
    return STAT_HEAD + (size_t)G*row;
}

xtx_stat *xtx_stat_start(void *memory, int op, int G, int p, double na, double *out)
{
    xtx_stat *A = (xtx_stat *) memory;
    size_t cells = (size_t) G * (size_t) p;
    memset(A, 0, sizeof *A);
    A->op = op; A->G = G; A->na = na;
    char *next = (char *) memory + STAT_HEAD;
    if (op >= XTX_STAT_VAR) {
	A->count = (double *) (void *) next;
	A->cell = (stat_cell *) (void *) (A->count + G);
	next = (char *) (A->cell + cells);
	memset(A->count, 0, (size_t) G * sizeof(double));
    }
    if (op != XTX_STAT_NOBS) A->flag = (unsigned char *) next;
    xtx_stat_columns(A, p, out);
    return A;
}

void xtx_stat_columns(xtx_stat *A, int p, double *out)
{
    size_t cells = (size_t) A->G * (size_t) p;
    A->counted = A->pass > 0;
    A->pass = A->squares = 0;
    A->p = p;
    A->out = out;
    if (A->cell) memset(A->cell, 0, cells * sizeof(stat_cell));
    if (A->flag) memset(A->flag, 0, cells);
    for (size_t g = 0; g < cells; g++) out[g] = A->op == XTX_STAT_NOBS ? 0 : A->na;
}

static void stat_range(int op, const int *codes, xtx_len m, const double *x, double na, double *out, unsigned char *flag)
{
#define EACH_VALUE(change)						\
    for (xtx_len i = 0; i < m; i++) {					\
	int g = codes ? codes[i] - 1 : 0;				\
	double v = x[i];						\
	if (flag[g] == SEEN && !isnan(v)) { change; }			\
	else if (isnan(v)) { out[g] = na; flag[g] = SEEN | UNKNOWN; }	\
	else if (!flag[g]) { out[g] = v; flag[g] = SEEN; }		\
    }
    if (op == XTX_STAT_MIN) EACH_VALUE(if (v < out[g]) out[g] = v)
    else if (op == XTX_STAT_MAX) EACH_VALUE(if (v > out[g]) out[g] = v)
    else EACH_VALUE(if (v != out[g]) flag[g] |= VARIES)
#undef EACH_VALUE
}

/* The passes over the rows of var and sd.  The sums of a run of rows of one
   group stay in registers: sorted rows, or no groups.  With `again`, only
   the groups with SHRINK, whose sums were out of range: every value is
   scaled down before the subtractions, which can overflow too. */
static inline void stat_mean(const int *codes, xtx_len m, const double *x, const double *w, stat_cell *cell,
			     unsigned char *flag, int again)
{
    const double scale = again ? 1 / STAT_SCALE : 1;
    for (xtx_len i = 0; i < m;) {
	int code = codes ? codes[i] : 1;
	stat_cell *c = cell + (code - 1);
	unsigned char *known = flag + (code - 1);
	if (again && !(*known & SHRINK)) { i++; continue; }
	double x0 = c->x0, s = c->m, se = c->me;
	do {
	    double f = w ? w[i] : 1, d, e, r;
	    if (!f) continue;
	    if (!isfinite(x[i])) { *known |= UNKNOWN; continue; }
	    if (!*known) { *known = SEEN; x0 = x[i]; }
	    if (x[i] == x0) continue; /* exact zero deviation, common for indicators */
	    d = again ? xtx_two_sum(xtx_rounded_product(x[i],scale), -xtx_rounded_product(x0,scale), &e) : xtx_two_sum(x[i], -x0, &e);
	    s = xtx_two_sum(s, xtx_rounded_product(f,d), &r);
	    se += r + f * e;
	} while (++i < m && (!codes || codes[i] == code));
	c->x0 = x0; c->m = s; c->me = se;
    }
}

/* again: only the groups whose squares were out of range, scaled. */
static void stat_squares(const int *codes, xtx_len m, const double *x, const double *w, stat_cell *cell,
			 unsigned char *flag, int again)
{
    for (xtx_len i = 0; i < m;) {
	int code = codes ? codes[i] : 1, kind = flag[code - 1];
	if (again && !(kind & (SHRINK | GROW))) { i++; continue; }
	stat_cell *c = cell + (code - 1);
	double down = kind & SHRINK ? 1 / STAT_SCALE : 1, up = kind & GROW ? STAT_SCALE : 1;
	double x0 = xtx_rounded_product(c->x0,down), mean = c->m, s = c->s, se = c->se;
	int varies = 0;
	do {
	    double f = w ? w[i] : 1, d, e, r, u;
	    if (!f) continue;
	    d = xtx_two_sum(xtx_rounded_product(x[i],down), -x0, &e);
	    d = xtx_two_sum(d, -mean, &u);
	    d = (d + (e + u)) * up;
	    varies |= d != 0;
	    s = xtx_two_sum(s, xtx_rounded_product(xtx_rounded_product(f,d),d), &r);   /* (d * d alone can leave the range) */
	    se += r;
	} while (++i < m && (!codes || codes[i] == code));
	c->s = s; c->se = se;
	if (varies) flag[code - 1] |= VARIES;
    }
}

static void stat_add(xtx_stat *A, const int *codes, xtx_len m, const double *X, xtx_len ld, const double *w, int threads)
{
    int G = A->G;
    if (A->count && !A->pass && !A->counted) {
        for (xtx_len i = 0; i < m; i++) {
            double *count = A->count+(codes ? codes[i]-1 : 0);
            *count += w ? w[i] : 1;
            if (w && !isfinite(*count)) xtx_error("Group frequency total exceeds the finite range.");
        }
    }
    /* Codes and counts are shared. A column has its own accumulator and
       flags, and visits the rows in exactly the same order on every pass. */
    int j;
#ifdef _OPENMP
    int workers = xtx_reduce_threads(threads, A->p, (double) m * A->p, 0);
#pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
#else
    (void)threads;
#endif
    for (j = 0; j < A->p; j++) {
	const double *x = X + j * ld;
	xtx_len at = (xtx_len) j * G;
	double *out = A->out + at;
	if (A->op == XTX_STAT_NOBS) {
	    for (xtx_len i = 0; i < m; i++)
		if (!isnan(x[i])) out[codes ? codes[i] - 1 : 0]++;
	} else if (!A->count) stat_range(A->op, codes, m, x, A->na, out, A->flag + at);
	/* (two calls: each is compiled for its case) */
	else if (!A->pass) stat_mean(codes, m, x, w, A->cell + at, A->flag + at, 0);
	else if (!A->squares) stat_mean(codes, m, x, w, A->cell + at, A->flag + at, 1);
	else stat_squares(codes, m, x, w, A->cell + at, A->flag + at, A->squares > 1);
    }
}

/* A caller supplying successive panels can change codes at every
   call. The dense path owns a single binding for all panels and passes. */
void xtx_stat_add(xtx_stat *A, const int *codes, xtx_len m, const double *X, xtx_len ld, const double *w, int threads)
{
    if (m && (codes ? !xtx_codes_in_range(codes,m,A->G,0) : A->G != 1))
        xtx_error("Invalid group index.");
    stat_add(A,codes,m,X,ld,w,threads);
}

int xtx_stat_next(xtx_stat *A)
{
    xtx_len cells = (xtx_len) A->G * A->p;
    if (A->op == XTX_STAT_VARYING)
	for (xtx_len g = 0; g < cells; g++)
	    if (A->flag[g] && !(A->flag[g] & UNKNOWN)) A->out[g] = (A->flag[g] & VARIES) != 0;
    if (!A->count) return 0;
    int again = 0;
    if (!A->pass++) {
	/* a sum out of range depends on the order of the rows */
	for (xtx_len g = 0; g < cells; g++) {
	    stat_cell *c = A->cell + g;
	    if (!A->flag[g] || A->flag[g] & UNKNOWN || isfinite(c->m + c->me)) continue;
	    A->flag[g] |= SHRINK;
	    c->m = c->me = 0;
	    again = 1;
	}
	if (again) return 1;
    }
    if (!A->squares++) {
	for (xtx_len g = 0; g < cells; g++)
	    if (A->flag[g]) A->cell[g].m = (A->cell[g].m + A->cell[g].me) / A->count[g % A->G];
	return 1;
    }
    if (A->squares == 2) {
	for (xtx_len g = 0; g < cells; g++) {
	    stat_cell *c = A->cell + g;
	    if (!(A->flag[g] & VARIES) || A->flag[g] & (UNKNOWN | SHRINK)) continue;
	    double s = c->s + c->se;
	    if (s >= 0x1p-900 && s <= 0x1p1000) continue;
	    A->flag[g] |= s < 1 ? GROW : SHRINK;
	    if (!(s < 1)) c->m /= STAT_SCALE;
	    again = 1;
	}
	if (again) {
	    for (xtx_len g = 0; g < cells; g++)
		if (A->flag[g] & (SHRINK | GROW)) A->cell[g].s = A->cell[g].se = 0;
	    return 1;
	}
    }
    for (xtx_len g = 0; g < cells; g++) {
	double n = A->count[g % A->G], s = A->cell[g].s + A->cell[g].se;
	int flag = A->flag[g];
	if (n < 2 || flag & UNKNOWN) continue;
	double v = s / (n - 1), scale = flag & GROW ? 1 / STAT_SCALE : flag & SHRINK ? STAT_SCALE : 1;
	/* (differences beyond the range of a double) */
	if (!isfinite(v)) A->out[g] = INFINITY;
	else A->out[g] = A->op == XTX_STAT_SD ? sqrt(v) * scale : v * scale * scale;
    }
    return 0;
}

int xtx_stat_width(int op, int G, xtx_len n, int p, int threads)
{
    if (!p) return 0;
    size_t shared = xtx_stat_size(op,G,0);
    size_t one = xtx_stat_size(op,G,1);
    if (one > XTX_RED_MAX_BYTES) return 0;
    size_t extra = one - shared;
    int width = xtx_reduce_threads(threads,p,(double)n*p,0);
    if (extra && width > (XTX_RED_MAX_BYTES-shared)/extra)
        width = (int)((XTX_RED_MAX_BYTES-shared)/extra);
    return width;
}

/* Whole columns need no worker merge. All workers see the same counts
   and every column retains its serial update order, including retries. */
int xtx_stat_dense(int op, const double *x, xtx_len n, int p, const int *codes,
                   int G, const double *w, int threads, double na, double *out)
{
    if (G < 0 || p < 0 || n < 0 || (n && !G)) xtx_error("Invalid statistic dimensions.");
    if (!p || !G) return 1;
    int width = xtx_stat_width(op,G,n,p,threads);
    if (!width) return 0;
    if (n && (codes ? !xtx_codes_in_range(codes,n,G,0) : G != 1))
        xtx_error("Invalid group index.");
    void *mark = xtx_mark();
    void *memory = xtx_alloc(xtx_stat_size(op,G,width),1);
    xtx_stat *state = xtx_stat_start(memory,op,G,width,na,out);
    for (int j = 0; j < p;) {
        int cols = p-j < width ? p-j : width;
        if (j) xtx_stat_columns(state,cols,out+(xtx_len)j*G);
        do {
            for (xtx_len i = 0; i < n;) {
                xtx_len m = n-i;
                if (xtx_check_interrupt && m > XTX_OUTPUT_CHUNK) m = XTX_OUTPUT_CHUNK;
                stat_add(state,codes ? codes+i : NULL,m,x+n*j+i,n,w ? w+i : NULL,cols);
                i += m;
                if (xtx_check_interrupt) xtx_check_interrupt();
            }
        } while (xtx_stat_next(state));
        j += cols;
    }
    xtx_release(mark);
    return 1;
}

/* ------------------------------------------------------------------------
   Weighted crosstabs, as compressed sparse rows
   ------------------------------------------------------------------------ */

/* Crosstabs of codes a (1..Ga) with each of the codes b_1, ..., b_K
   (1..Gb_k), weights w (NULL for 1): for each k, the compressed rows (by
   a) of the Ga x Gb_k matrix of the sums of w, j 0-based and sorted
   within rows.  The rows are taken by level of a (in row order: as they
   come when a is sorted, as in panel data, otherwise after a stable
   counting sort); within a level, a marker array over b_k finds each
   pair's entry, so that every entry is the sum of its rows in row order,
   and the level's entries are then sorted by b_k.  On several threads,
   each takes a range of levels of a (about n / T rows): the entries are
   the same on any number of threads. */

/* In-place heapsort on the unique keys in a crosstab row. Move values
   with their keys so sorting needs no per-worker copy of the row. */
static void ct_sort(int *jj, double *xx, xtx_len m)
{
    xtx_len i = 1;
    while (i < m && jj[i - 1] < jj[i]) i++;
    if (i >= m) return;
    xtx_len root = m / 2;
    while (m > 1) {
        /* Build the max heap from the bottom up. Then repeatedly move
           the largest key to its final position and repair the heap. */
        xtx_len pos = root ? --root : --m;
        int j = jj[pos];
        double x = xx[pos];
        if (pos == m) {
            jj[m] = jj[0];
            xx[m] = xx[0];
            pos = 0;
        }
        while (pos < m / 2) {
            xtx_len child = 2 * pos + 1;
            if (child + 1 < m && jj[child + 1] > jj[child]) child++;
            if (jj[child] <= j) break;
            jj[pos] = jj[child];
            xx[pos] = xx[child];
            pos = child;
        }
        jj[pos] = j;
        xx[pos] = x;
    }
}

struct xtx_crosstab {
    xtx_len n;
    int Ga, K, T, sorted;
    const int *const *b;
    const int *Gb;
    xtx_len *start;     /* the rows of level g: start[g] .. start[g + 1] */
    int *ord;           /* ... in ord (NULL when a is sorted) */
    int *lv;            /* levels of thread t: lv[t] .. lv[t + 1] */
    int **mark;         /* per thread: a marker (level of a + 1) over b_k */
    xtx_len **pos;      /* ... and a position */
    double **total;     /* the sums of a long row */
};

#define CT_ROW(P, t) ((P)->sorted ? (t) : (xtx_len) (P)->ord[t])

xtx_crosstab *xtx_crosstab_begin(const int *a, xtx_len n, int Ga, int K, const int *const *b,
				 const int *Gb, int nthreads)
{
    xtx_codes_check(a, n, Ga);
    for (int k = 0; k < K; k++) xtx_codes_check(b[k], n, Gb[k]);
    xtx_crosstab *P = (xtx_crosstab *) xtx_alloc(1, sizeof(xtx_crosstab));
    P->n = n;
    P->Ga = Ga;
    P->K = K;
    P->b = b;
    P->Gb = Gb;
    xtx_len *start = (xtx_len *) xtx_alloc((size_t) Ga + 1, sizeof(xtx_len));
    memset(start, 0, sizeof(xtx_len) * ((size_t) Ga + 1));
    int sorted = 1;
    for (xtx_len i = 0; i < n; i++) {
	start[a[i]]++;
	if (i > 0 && a[i] < a[i - 1]) sorted = 0;
    }
    for (int g = 1; g <= Ga; g++) start[g] += start[g - 1];
    int *ord = NULL;
    if (!sorted) {
	if (n > INT_MAX) xtx_error("too many rows for the crosstab permutation");
	ord = (int *) xtx_alloc((size_t) n, sizeof(int));
	/* Reuse starts as cursors, then shift the resulting ends back. */
	for (xtx_len i = 0; i < n; i++) ord[start[a[i] - 1]++] = (int) i;
	memmove(start + 1, start, (size_t) Ga * sizeof(*start));
	start[0] = 0;
    }
    P->start = start;
    P->ord = ord;
    P->sorted = sorted;
    int T = xtx_worker_count(nthreads, n / XTX_RED_MIN_ROWS);
    if (T > Ga) T = Ga > 0 ? Ga : 1;
    P->T = T;
    int *lv = (int *) xtx_alloc((size_t) T + 1, sizeof(int));
    lv[0] = 0;
    for (int t = 1; t < T; t++) {
	xtx_len target = (xtx_len) ((double) n * t / T);
	int g = lv[t - 1];
	while (g < Ga && start[g] < target) g++;
	lv[t] = g;
    }
    lv[T] = Ga;
    P->lv = lv;
    int Gmax = 1;
    for (int k = 0; k < K; k++) if (Gb[k] > Gmax) Gmax = Gb[k];
    P->mark = (int **) xtx_alloc((size_t) T, sizeof(int *));
    P->pos = (xtx_len **) xtx_alloc((size_t) T, sizeof(xtx_len *));
    P->total = (double **) xtx_alloc((size_t) T, sizeof(double *));
    for (int t = 0; t < T; t++) {
	P->mark[t] = (int *) xtx_alloc((size_t) Gmax + 1, sizeof(int));
	P->pos[t] = (xtx_len *) xtx_alloc((size_t) Gmax + 1, sizeof(xtx_len));
	/* A row can have at most as many distinct b as observations or
	   levels. Only the largest row assigned to this worker matters. */
	xtx_len rows = 0;
	for (int g = lv[t]; g < lv[t + 1]; g++)
	    if (start[g + 1] - start[g] > rows) rows = start[g + 1] - start[g];
	xtx_len cells = rows < Gmax ? rows : Gmax;
	P->total[t] = rows > BLOCK ? (double *) xtx_alloc((size_t) cells, sizeof(double)) : NULL;
    }
    return P;
}

xtx_len xtx_crosstab_count(const xtx_crosstab *P, int k, int *pp)
{
    const int *bk = P->b[k];
    int Ga = P->Ga, T = P->T;
    const int *lv = P->lv;
    const xtx_len *start = P->start;
    pp[0] = 0;
    int t;
#ifdef _OPENMP
#pragma omp parallel for num_threads(T) schedule(static)
#endif
    for (t = 0; t < T; t++) {
	int *mk = P->mark[t];
	for (int g = 0; g <= P->Gb[k]; g++) mk[g] = 0;
	for (int g = lv[t]; g < lv[t + 1]; g++) {
	    int c = 0;
	    for (xtx_len q = start[g]; q < start[g + 1]; q++) {
		int bi = bk[CT_ROW(P, q)];
		if (mk[bi] != g + 1) { mk[bi] = g + 1; c++; }
	    }
	    pp[g + 1] = c;
	}
    }
    for (int g = 0; g < Ga; g++) {
	if (pp[g + 1] > INT_MAX - pp[g]) xtx_error("the crosstab has too many entries");
	pp[g + 1] += pp[g];
    }
    return pp[Ga];
}

void xtx_crosstab_fill(const xtx_crosstab *P, int k, const double *w, const int *pp, int *jj, double *xx)
{
    const int *bk = P->b[k];
    int T = P->T;
    const int *lv = P->lv;
    const xtx_len *start = P->start;
    int t;
#ifdef _OPENMP
#pragma omp parallel for num_threads(T) schedule(static)
#endif
    for (t = 0; t < T; t++) {
	int *mk = P->mark[t];
	xtx_len *ps = P->pos[t];
	double *total = P->total[t];
	for (int g = 0; g <= P->Gb[k]; g++) mk[g] = 0;
	for (int g = lv[t]; g < lv[t + 1]; g++) {
	    xtx_len e0 = pp[g], e = e0, cells = pp[g + 1] - e0;
	    /* long rows in two levels, as xtx_sums */
	    xtx_len every = XTX_SUM_INTERVAL * cells;
	    if (every < BLOCK) every = BLOCK;
	    if (!w || start[g + 1] - start[g] <= every) every = 0;
	    if (every) xtx_zero(total, cells);
	    for (xtx_len q = start[g]; q < start[g + 1]; q++) {
		xtx_len i = CT_ROW(P, q);
		int bi = bk[i];
		if (mk[bi] != g + 1) {
		    mk[bi] = g + 1;
		    ps[bi] = e;
		    jj[e] = bi - 1;
		    xx[e] = 0.0;
		    e++;
		}
		xx[ps[bi]] += w ? w[i] : 1.0;
		if (every && (q - start[g] + 1) % every == 0)
		    for (xtx_len c = 0; c < e - e0; c++) { total[c] += xx[e0 + c]; xx[e0 + c] = 0.0; }
	    }
	    if (every) for (xtx_len c = 0; c < cells; c++) xx[e0 + c] += total[c];
	    ct_sort(jj + e0, xx + e0, e - e0);
	}
    }
}

/* ------------------------------------------------------------------------
   Nesting and lookups
   ------------------------------------------------------------------------ */

/* Is code b nested in code a (each level of b in one level of a)? */
int xtx_group_nested(const int *a, const int *b, xtx_len n, int Gb)
{
    xtx_codes_check(b, n, Gb);
    int *first = (int *) xtx_alloc((size_t) Gb + 1, sizeof(int));
    for (int g = 0; g <= Gb; g++) first[g] = 0;
    for (xtx_len i = 0; i < n; i++) {
	int *f = first + b[i];
	if (!*f) *f = a[i];
	else if (*f != a[i]) return 0;
    }
    return 1;
}

/* values[codes], `na` for codes out of 1..G or NA. */
void xtx_group_lookup(const double *v, xtx_len G, int K, const int *c, xtx_len n, double na, double *o)
{
    for (int j = 0; j < K; j++) {
	const double *vj = v + (xtx_len) j * G;
	double *oj = o + (xtx_len) j * n;
	for (xtx_len i = 0; i < n; i++) {
	    int k = c[i];
	    oj[i] = (k == XTX_NA_INT || k < 1 || k > G) ? na : vj[k - 1];
	}
    }
}

/* ------------------------------------------------------------------------
   Groups of identical rows
   ------------------------------------------------------------------------ */

/* Two rows give the same row-wise results when every key column has the
   same bits in both: the codes of the factors, the values of the numeric
   variables, the per-row scales.  The rows are hashed, and every match is
   confirmed by comparing the bits exactly, so that a collision never merges
   two rows. */
typedef struct {
    int nint, ndbl;
    const int *const *ic;       /* integer key columns */
    const double *const *dc;    /* double key columns */
} rg_keys;

static inline uint64_t rg_mix(uint64_t h, uint64_t x)
{
    /* splitmix64 finaliser on the combination */
    h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27; h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
}

static inline uint64_t rg_bits(double x)
{
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static inline uint64_t rg_hash(const rg_keys *K, xtx_len i)
{
    uint64_t h = 0x1234567ULL;
    for (int j = 0; j < K->nint; j++) h = rg_mix(h, (uint64_t)(uint32_t) K->ic[j][i]);
    for (int j = 0; j < K->ndbl; j++) h = rg_mix(h, rg_bits(K->dc[j][i]));
    return h;
}

static inline int rg_same(const rg_keys *K, xtx_len a, xtx_len b)
{
    for (int j = 0; j < K->nint; j++)
	if (K->ic[j][a] != K->ic[j][b]) return 0;
    for (int j = 0; j < K->ndbl; j++)
	if (rg_bits(K->dc[j][a]) != rg_bits(K->dc[j][b])) return 0;
    return 1;
}

/* The patterns of the rows of K: each row's 1-based id in mp (in order of
   first appearance) if requested, and their number U; or -1 as soon as more than
   `limit` distinct rows are seen (then mp is partly written). */
static xtx_len rg_hash_rows(const rg_keys *K, xtx_len n, double limit, int *mp)
{
    /* Each slot holds a representative row + 1. Its group id is already
       stored in mp. Grow only when a new group would exceed half load. */
    xtx_len size = 128, mask = size - 1;
    int *slot = (int *) calloc((size_t) size, sizeof(int));
    if (!slot) xtx_error("cannot allocate the table of row groups");
    int U = 0;

    for (xtx_len i = 0; i < n; i++) {
	uint64_t h = rg_hash(K, i);
	xtx_len s = (xtx_len)(h & mask);
	while (slot[s] && !rg_same(K, slot[s] - 1, i))
	    s = (s + 1) & mask;
	if (slot[s]) {
	    if (mp) mp[i] = mp[slot[s] - 1];
	    continue;
	}
	if (++U > limit) {
	    free(slot);
	    return -1;
	}
	if (U > size / 2) {
	    xtx_len old_size = size;
	    size *= 2;
	    for (int step = 1; step < 3 && size / 2 < n && size / 2 < limit; step++) size *= 2;
	    mask = size - 1;
	    int *next = (int *) calloc((size_t) size, sizeof(int));
	    if (!next) {
		free(slot);
		xtx_error("cannot allocate the table of row groups");
	    }
	    for (xtx_len j = 0; j < old_size; j++) {
		int row = slot[j];
		if (!row) continue;
		xtx_len k = (xtx_len)(rg_hash(K, row - 1) & mask);
		while (next[k]) k = (k + 1) & mask;
		next[k] = row;
	    }
	    free(slot);
	    slot = next;
	    s = (xtx_len)(h & mask);
	    while (slot[s]) s = (s + 1) & mask;
	}
	slot[s] = (int) i + 1;
	if (mp) mp[i] = U;
    }
    free(slot);
    return U;
}

xtx_len xtx_group_rows(int nint, const int *const *ic, int ndbl, const double *const *dc,
		       xtx_len n, double limit, int *map, int **first)
{
    if (n > INT_MAX) xtx_error("too many rows");
    rg_keys K = {nint, ndbl, ic, dc};
    xtx_len U = rg_hash_rows(&K, n, limit, map);
    if (U < 0) return -1;

    int *fst = (int *) xtx_alloc((size_t) (U > 0 ? U : 1), sizeof(int));
    /* New ids occur in increasing order. Stop once the last one is found. */
    xtx_len seen = 0;
    for (xtx_len i = 0; seen < U; i++) {
	if (map[i] > seen) fst[seen++] = (int) i + 1;
    }
    *first = fst;
    return U;
}

/* Group 1-based integer codes in first-appearance order. Use a direct
   lookup if the product of levels fits cap, otherwise hash as above.
   Supply n ints at *ids for row ids. With *ids NULL the product must
   fit and the returned ids index the full grid, first factor fastest.
   Return -1 on exceeding cap or -2 for a code outside a direct lookup.
   Hashing compares raw integers and does not require in-range codes. */
xtx_len xtx_code_groups(int k, const int *const *codes, const int *levels, int n,
                        int cap, int **ids, int **first)
{
    if (k < 1 || cap < 1 || cap > n) xtx_error("invalid number of cells");
    int size = 1, *stride = (int *) xtx_alloc(k, sizeof(int));
    for (int j = 0; j < k; j++) {
        if (levels[j] < 1) xtx_error("missing factor levels");
        stride[j] = size;
        size = size > cap / levels[j] ? 0 : size * levels[j];
    }
    /* When the Cartesian product fits the search range, level codes
       provide a collision-free index. Allocate ids only for seen cells. */
    int *map = *ids;
    if (!size && !map) xtx_error("cell table exceeds capacity");
    if (!size) return xtx_group_rows(k, codes, 0, NULL, n, cap, map, first);
    int m = 0, *slot = (int *) xtx_alloc(size, sizeof(int)), *rows = (int *) xtx_alloc(size, sizeof(int));
    memset(slot, 0, size * sizeof(int));
    for (int i = 0; i < n; i++) {
        if (!(i & 65535) && xtx_check_interrupt) xtx_check_interrupt();
        int key = 0;
        for (int j = 0; j < k; j++) {
            int code = codes[j][i];
            if (code < 1 || code > levels[j]) return -2;
            key += (code - 1) * stride[j];
        }
        if (!slot[key]) {
            rows[m++] = i + 1;
            slot[key] = m;
        }
        if (map) map[i] = slot[key];
    }
    if (!map) *ids = slot;
    *first = rows;
    return m;
}

xtx_len xtx_group_distinct(int ndbl, const double *const *dc, xtx_len n, double limit)
{
    if (n > INT_MAX) xtx_error("too many rows");
    rg_keys K = {0, ndbl, NULL, dc};
    return rg_hash_rows(&K, n, limit, NULL);
}

/* Exact row patterns across batches. Unlike xtx_group_rows there is no
   row map and the source rows may disappear after each call. Store keys
   inline with counts and sums. The first index is local to the batch in
   which the pattern was inserted. */
struct xtx_patterns {
    size_t width, slots, capacity;
    int ni, nd, ns, limit, used;
    int *slot;
    double *cells;
};

xtx_patterns *xtx_patterns_new(int ni, int nd, int ns, int limit, double bytes)
{
    xtx_patterns *a = calloc(1, sizeof(*a));
    if (!a) xtx_error("cannot allocate row pattern table");
    a->ni = ni;
    a->nd = nd;
    a->ns = ns;
    a->width = (size_t) ni + nd + ns + 2;
    /* A power-of-two table at most half full needs at most four
       slots per cell of capacity. Bound the retained native storage. */
    double per = (double) a->width * sizeof(double) + 4 * sizeof(int);
    double cap = fmin(bytes, (double) SIZE_MAX / 2) / per;
    a->limit = cap < limit ? (int) cap : limit;
    return a;
}

void xtx_patterns_free(xtx_patterns *a)
{
    if (a) {
        free(a->slot);
        free(a->cells);
        free(a);
    }
}

static uint64_t pattern_hash(const xtx_patterns *a, const double *key)
{
    uint64_t h = 0x1234567ULL;
    for (int j = 0; j < a->ni; j++) h = rg_mix(h, (uint64_t)(uint32_t)(int)key[j]);
    for (int j = 0; j < a->nd; j++) h = rg_mix(h, rg_bits(key[a->ni+j]));
    return h;
}

static int pattern_same(const rg_keys *k, xtx_len i, const double *key)
{
    for (int j = 0; j < k->nint; j++)
        if (k->ic[j][i] != key[j]) return 0;
    for (int j = 0; j < k->ndbl; j++)
        if (rg_bits(k->dc[j][i]) != rg_bits(key[k->nint+j])) return 0;
    return 1;
}

static void pattern_grow(xtx_patterns *a)
{
    size_t cap = a->capacity ? 2*a->capacity : 64;
    if (cap > (size_t)a->limit) cap = a->limit;
    size_t slots = 2;
    while (slots < 2*cap) slots *= 2;
    double *cells = realloc(a->cells, cap*a->width*sizeof(double));
    if (!cells) xtx_error("cannot grow row pattern table");
    a->cells = cells;
    int *slot = calloc(slots, sizeof(int));
    if (!slot) xtx_error("cannot grow row pattern index");
    for (int j = 0; j < a->used; j++) {
        size_t s = pattern_hash(a, cells + j*a->width) & (slots-1);
        while (slot[s]) s = (s+1) & (slots-1);
        slot[s] = j+1;
    }
    free(a->slot);
    a->slot = slot;
    a->slots = slots;
    a->capacity = cap;
}

int xtx_patterns_add(xtx_patterns *a, int ni, const int *const *ic,
                     int nd, const double *const *dc, int ns,
                     const double *const *values, int n, const int *moments)
{
    if (ni != a->ni || nd != a->nd || ns != a->ns)
        xtx_error("pattern columns changed between batches");
    rg_keys keys = {ni, nd, ic, dc};
    /* Optional weighted Welford update. Reserve two trailing cells
       for the mean and centered sum of squares, outside ordinary sums. */
    int sums = ns - (moments ? 2 : 0);
    if (moments && (moments[0] < 0 || moments[0] >= sums ||
                    moments[1] < 0 || moments[1] >= sums))
        xtx_error("invalid moment indices");
    if (!a->limit) return 0;
    if (!a->capacity) pattern_grow(a);
    for (int i = 0; i < n; i++) {
        if (xtx_check_interrupt && i % XTX_DENSE_CHUNK == 0) xtx_check_interrupt();
        uint64_t hash = rg_hash(&keys,i);
        size_t s = hash & (a->slots-1);
        while (a->slot[s] && !pattern_same(&keys,i,a->cells+(a->slot[s]-1)*a->width))
            s = (s+1) & (a->slots-1);
        if (!a->slot[s]) {
            if (a->used == a->limit) return 0;
            if ((size_t)a->used == a->capacity) {
                pattern_grow(a);
                s = hash & (a->slots-1);
                while (a->slot[s]) s = (s+1) & (a->slots-1);
            }
            double *key = a->cells + a->used*a->width;
            for (int j = 0; j < ni; j++) key[j] = ic[j][i];
            for (int j = 0; j < nd; j++) key[ni+j] = dc[j][i];
            key[ni+nd] = i+1;
            xtx_zero(key+ni+nd+1, ns+1);
            a->slot[s] = ++a->used;
        }
        double *totals = a->cells + (a->slot[s]-1)*a->width + ni+nd+1;
        totals[0] += 1;
        if (moments) {
            double weight = values[moments[1]][i];
            if (weight > 0) {
                double old = totals[moments[1]+1], y = values[moments[0]][i];
                double *mean = totals+sums+1, *ss = mean+1;
                if (!old) *mean = y;
                else {
                    double delta = y - *mean;
                    double ratio = weight / (old + weight);
                    *mean += ratio * delta;
                    *ss += (old * ratio * delta) * delta;
                }
            }
        }
        for (int j = 0; j < sums; j++) totals[j+1] += values[j][i];
    }
    return 1;
}

int xtx_patterns_size(const xtx_patterns *a) { return a->used; }

void xtx_patterns_first(const xtx_patterns *a, int old, int *first)
{
    for (int j = old; j < a->used; j++)
        first[j-old] = (int)a->cells[j*a->width+a->ni+a->nd];
}

void xtx_patterns_totals(const xtx_patterns *a, int ns, double *out)
{
    if (ns != a->ns) xtx_error("wrong number of pattern sums");
    for (int i = 0; i < a->used; i++) {
        const double *t = a->cells+i*a->width+a->ni+a->nd+1;
        for (int j = 0; j <= ns; j++) out[i+(xtx_len)j*a->used] = t[j];
    }
}
