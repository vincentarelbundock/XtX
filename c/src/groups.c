/*
 *  XtX core: groupings: codes, grouped sums, crosstabs, lookups, nesting (Kata a2yq; see xtx_core.h).
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

#include "xtx_core.h"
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
    unsigned int g = G > 0 ? (unsigned int) G : 0u;
    int ok = 1;
    if (na_ok) {
	for (xtx_len i = 0; i < n; i++) ok &= (((unsigned int) c[i] - 1u) < g) | (c[i] == XTX_NA_INT);
    } else {
	for (xtx_len i = 0; i < n; i++) ok &= ((unsigned int) c[i] - 1u) < g;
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

/* G x k matrix of sums of the columns of W (n x k) within codes 1..G.  On
   several threads: fixed row chunks with their own sums, added in chunk
   order (xtx_reduce_threads()); one thread is the single-threaded pass. */
static void gsum_rows(const int *codes, xtx_len n, int G, int k, const double *w, int stride,
		      xtx_len i0, xtx_len i1, double *o)
{
    /* Contiguous row-major inputs can be read in place. When columns
       are split across workers k is one but the original stride remains. */
    if (stride) {
        for (xtx_len i = i0; i < i1; i++) {
            double *row = o + (codes[i] - 1);
            for (int j = 0; j < k; j++) row[(xtx_len) j * G] += w[i * stride + j];
        }
        return;
    }
    for (int j = 0; j < k; j++) {
	const double *wj = w + (xtx_len) j * n;
	double *oj = o + (xtx_len) j * G;
	for (xtx_len i = i0; i < i1; i++) oj[codes[i] - 1] += wj[i];
    }
}

typedef struct {
    const int *codes;
    const double *w;
    double **acc;
    xtx_len n;
    int G, k, column_threads, stride;
    xtx_sums *sums;   /* per worker, or per column */
} group_job;

static void group_rows(const group_job *job, int t, int k, const double *w, xtx_len start, xtx_len end, int last, double *o)
{
    for (xtx_len i = start, m; i < end; i += m) {
	m = xtx_sums_room(&job->sums[t], end - i);
	gsum_rows(job->codes, job->n, job->G, k, w, job->stride, i, i + m, o);
	xtx_sums_add(&job->sums[t], m);
    }
    if (last) xtx_sums_end(&job->sums[t]);
}

static void group_batch(void *ctx, int t, xtx_len start, xtx_len end, int first, int last)
{
    const group_job *job = ctx;
    if (job->column_threads > 1) {
        int j;
#ifdef _OPENMP
#pragma omp parallel for num_threads(job->column_threads) schedule(dynamic, 1)
#endif
        for (j = 0; j < job->k; j++)
            group_rows(job, j, 1, job->w + (xtx_len) j * (job->stride ? 1 : job->n), start, end, last,
                       job->acc[0] + (xtx_len) j * job->G);
    } else {
        if (first && t > 0) xtx_zero(job->acc[t], (xtx_len) job->G * job->k);
        group_rows(job, t, job->k, job->w, start, end, last, job->acc[t]);
    }
}

void xtx_group_sum(const int *codes, xtx_len n, int G, int k, const double *w, int row_major, int nt, double *o)
{
    xtx_codes_check(codes, n, G);
    xtx_len len = (xtx_len) G * k;
    memset(o, 0, sizeof(double) * (size_t) len);
    int T = xtx_reduce_threads(nt, n, (double) n * k, (double) len);
    if (!n || !k) return;
    /* Columns on threads (Tc of them, ceil(k / Tc) passes over the rows,
       no extra work, the sums of one thread) or chunks of rows (T, k / T
       passes, then T - 1 copies of the G x k sums to add up, each costing
       G k / n passes): the split with less work. */
    int Tc = n >= XTX_RED_MIN_ROWS ? xtx_worker_count(nt, k) : 1;
    double cost_col = (double) ((k + Tc - 1) / Tc),
	cost_row = (double) k / T + (double) (T - 1) * (double) len / (double) n;
    if (Tc > 1 && cost_col <= cost_row) T = 1;
    else Tc = 1;
    double **acc = T > 1 ? xtx_chunk_acc(o, T, len) : &o;
    group_job job = { codes, w, acc, n, G, k, Tc, row_major ? k : 0, NULL };
    if (Tc > 1) {
	job.sums = (xtx_sums *) xtx_alloc(k, sizeof(xtx_sums));
	for (int j = 0; j < k; j++) {
	    double *column = o + (xtx_len) j * G;
	    xtx_len size = G;
	    xtx_sums_init(&job.sums[j], n, 1, 1, &column, &size);
	}
    } else job.sums = xtx_sums_new(n, T, k, acc, len);
    xtx_reduce_batches(n, T, 1, 1, Tc > 1 ? cost_col : k, group_batch, &job);
    xtx_combine(acc, T, len);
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
    size_t cells = (size_t) G * (size_t) p, size = STAT_HEAD;
    if (op >= XTX_STAT_VAR) size += (size_t) G * sizeof(double) + cells * sizeof(stat_cell);
    return op == XTX_STAT_NOBS ? size : size + cells;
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

/* a + b = the sum returned + *e, exactly (Knuth) */
static inline double two_sum(double a, double b, double *e)
{
    double s = a + b, bb = s - a;
    *e = (a - (s - bb)) + (b - bb);
    return s;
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
	    d = again ? two_sum(x[i] * scale, -x0 * scale, &e) : two_sum(x[i], -x0, &e);
	    s = two_sum(s, f * d, &r);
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
	double x0 = c->x0 * down, mean = c->m, s = c->s, se = c->se;
	int varies = 0;
	do {
	    double f = w ? w[i] : 1, d, e, r, u;
	    if (!f) continue;
	    d = two_sum(x[i] * down, -x0, &e);
	    d = two_sum(d, -mean, &u);
	    d = (d + (e + u)) * up;
	    varies |= d != 0;
	    s = two_sum(s, (f * d) * d, &r);   /* (d * d alone can leave the range) */
	    se += r;
	} while (++i < m && (!codes || codes[i] == code));
	c->s = s; c->se = se;
	if (varies) flag[code - 1] |= VARIES;
    }
}

void xtx_stat_add(xtx_stat *A, const int *codes, xtx_len m, const double *X, xtx_len ld, const double *w)
{
    int G = A->G;
    if (m && (codes ? !xtx_codes_in_range(codes, m, G, 0) : G != 1)) xtx_error("Invalid group index.");
    if (A->count && !A->pass && !A->counted)
	for (xtx_len i = 0; i < m; i++) A->count[codes ? codes[i] - 1 : 0] += w ? w[i] : 1;
    for (int j = 0; j < A->p; j++) {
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
typedef struct { int j; double x; } ct_entry;

static int ct_cmp(const void *u, const void *v)
{
    int a = ((const ct_entry *) u)->j, b = ((const ct_entry *) v)->j;
    return (a > b) - (a < b);
}

/* sort entries jj[0..m), xx[0..m) by jj (unique) */
static void ct_sort(int *jj, double *xx, xtx_len m, ct_entry *tmp)
{
    int sorted = 1;
    for (xtx_len e = 1; e < m; e++) if (jj[e] < jj[e - 1]) { sorted = 0; break; }
    if (sorted) return;
    if (m <= 32) {
	for (xtx_len e = 1; e < m; e++) {
	    int jv = jj[e];
	    double xv = xx[e];
	    xtx_len f = e;
	    while (f > 0 && jj[f - 1] > jv) { jj[f] = jj[f - 1]; xx[f] = xx[f - 1]; f--; }
	    jj[f] = jv;
	    xx[f] = xv;
	}
	return;
    }
    for (xtx_len e = 0; e < m; e++) { tmp[e].j = jj[e]; tmp[e].x = xx[e]; }
    qsort(tmp, (size_t) m, sizeof(ct_entry), ct_cmp);
    for (xtx_len e = 0; e < m; e++) { jj[e] = tmp[e].j; xx[e] = tmp[e].x; }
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
    ct_entry **tmp;     /* sorting buffers for the largest level */
    double **total;     /* the sums of a long row, NULL when none is longer than BLOCK */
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
	xtx_len *pos = (xtx_len *) xtx_alloc((size_t) Ga + 1, sizeof(xtx_len));
	memcpy(pos, start, sizeof(xtx_len) * ((size_t) Ga + 1));
	ord = (int *) xtx_alloc((size_t) n, sizeof(int));
	for (xtx_len i = 0; i < n; i++) ord[pos[a[i] - 1]++] = (int) i;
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
    for (int t = 0; t < T; t++) {
	P->mark[t] = (int *) xtx_alloc((size_t) Gmax + 1, sizeof(int));
	P->pos[t] = (xtx_len *) xtx_alloc((size_t) Gmax + 1, sizeof(xtx_len));
    }
    xtx_len mmax = 0;
    for (int g = 0; g < Ga; g++) if (start[g + 1] - start[g] > mmax) mmax = start[g + 1] - start[g];
    P->tmp = (ct_entry **) xtx_alloc((size_t) T, sizeof(ct_entry *));
    for (int t = 0; t < T; t++)
	P->tmp[t] = mmax > 32 ? (ct_entry *) xtx_alloc((size_t) mmax, sizeof(ct_entry)) : NULL;
    P->total = (double **) xtx_alloc((size_t) T, sizeof(double *));
    for (int t = 0; t < T; t++)
	P->total[t] = mmax > BLOCK ? (double *) xtx_alloc((size_t) Gmax, sizeof(double)) : NULL;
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
    double nnz = 0.0;
    for (int g = 0; g < Ga; g++) nnz += pp[g + 1];
    if (nnz > INT_MAX) xtx_error("the crosstab has too many entries");
    for (int g = 0; g < Ga; g++) pp[g + 1] += pp[g];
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
	    xtx_len every = w && total && start[g + 1] - start[g] > (cells > 16 ? 128 * cells : BLOCK) ? (cells > 16 ? 128 * cells : BLOCK) : 0;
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
	    ct_sort(jj + e0, xx + e0, e - e0, P->tmp[t]);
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
   Codes of a grouping variable
   ------------------------------------------------------------------------ */

static inline uint64_t fe_mix(uint64_t h)
{
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

typedef struct { uint64_t key; int g; } fe_slot; /* g: level + 1, 0 empty */

int xtx_code_scan(int kind, const void *x, xtx_len n, double maxrange, double *lo_out, int *R_out)
{
    double lo, hi;
    if (n == 0) return 0;
    if (kind == XTX_KIND_INT) {
	const int *xi = (const int *) x;
	int a = xi[0], b = xi[0];
	for (xtx_len i = 0; i < n; i++) {
	    if (xi[i] == XTX_NA_INT) return 0;
	    if (xi[i] < a) a = xi[i];
	    if (xi[i] > b) b = xi[i];
	}
	lo = a; hi = b;
    } else if (kind == XTX_KIND_DOUBLE) {
	const double *xd = (const double *) x;
	lo = xd[0]; hi = xd[0];
	for (xtx_len i = 0; i < n; i++) {
	    double a = xd[i];
	    if (isnan(a)) return 0;
	    if (!isfinite(a) || fabs(a) > 4.5e15 || a != (double)(long long) a) return 2;
	    if (a < lo) lo = a;
	    if (a > hi) hi = a;
	}
    } else {
	return 2;
    }
    double range = hi - lo + 1;
    if (maxrange <= 0) maxrange = 4.0 * n > 1e6 ? 4.0 * n : 1e6;
    if (range > maxrange || range > INT_MAX / 2) return 2;
    *lo_out = lo;
    *R_out = (int) range;
    return 1;
}

int xtx_code_direct_count(int kind, const void *x, xtx_len n, double lo, int R, int *map)
{
    memset(map, 0, sizeof(int) * (size_t) R);
    /* map[r]: the rows with value lo + r */
    if (kind == XTX_KIND_INT) {
	const int *xi = (const int *) x;
	int a = (int) lo;
	for (xtx_len i = 0; i < n; i++) map[xi[i] - a]++;
    } else {
	const double *xd = (const double *) x;
	for (xtx_len i = 0; i < n; i++) map[(int) (xd[i] - lo)]++;
    }
    int G = 0;
    for (int r = 0; r < R; r++) if (map[r]) G++;
    return G;
}

void xtx_code_direct_levels(int kind, double lo, int R, int *map, int *counts, void *vals)
{
    int g = 0;
    for (int r = 0; r < R; r++) {
	if (!map[r]) continue;
	counts[g] = map[r];
	if (kind == XTX_KIND_DOUBLE) ((double *) vals)[g] = lo + r;
	else ((int *) vals)[g] = (int) lo + r;
	map[r] = ++g;
    }
}

void xtx_code_direct_fill(int kind, const void *x, xtx_len n, double lo, int R, int G, const int *map, int *cd)
{
    if (kind == XTX_KIND_INT) {
	const int *xi = (const int *) x;
	int a = (int) lo;
	if (G == R) for (xtx_len i = 0; i < n; i++) cd[i] = xi[i] - a + 1;
	else for (xtx_len i = 0; i < n; i++) cd[i] = map[xi[i] - a];
    } else {
	const double *xd = (const double *) x;
	if (G == R) for (xtx_len i = 0; i < n; i++) cd[i] = (int) (xd[i] - lo) + 1;
	else for (xtx_len i = 0; i < n; i++) cd[i] = map[(int) (xd[i] - lo)];
    }
}

int xtx_code_hash(int kind, const void *x, xtx_len n, const void *na, int *cd, xtx_len **first_out, int **counts_out)
{
    int isi = kind == XTX_KIND_INT, str = kind == XTX_KIND_PTR;
    const double *xd = kind == XTX_KIND_DOUBLE ? (const double *) x : NULL;
    const int *xi = isi ? (const int *) x : NULL;
    const void *const *sx = str ? (const void *const *) x : NULL;
    /* open addressing on the keys (pointers to cached strings, integers,
       or the bits of doubles with -0 as 0: equal keys, equal values),
       load at most 1/2; a run of equal keys skips the table */
    size_t cap = 1024;
    fe_slot *slot = (fe_slot *) calloc(cap, sizeof(fe_slot));
    xtx_len ucap = 1024;
    xtx_len *first = (xtx_len *) malloc((size_t) ucap * sizeof(xtx_len));
    uint64_t *ukey = (uint64_t *) malloc((size_t) ucap * sizeof(uint64_t));
    int *cnt = (int *) malloc((size_t) ucap * sizeof(int));
#define FE_FREE() do { free(slot); free(first); free(ukey); free(cnt); } while (0)
    if (!slot || !first || !ukey || !cnt) { FE_FREE(); xtx_error("cannot allocate the codes"); }
    int G = 0, bad = 0, glast = -1;
    uint64_t klast = 0;
    for (xtx_len i = 0; i < n; i++) {
	uint64_t key;
	if (str) {
	    if (sx[i] == na) { bad = 1; break; }
	    key = (uint64_t) (uintptr_t) sx[i];
	} else if (isi) {
	    if (xi[i] == XTX_NA_INT) { bad = 1; break; }
	    key = (uint64_t) (int64_t) xi[i];
	} else {
	    double a = xd[i];
	    if (isnan(a)) { bad = 1; break; }
	    if (a == 0.0) a = 0.0; /* -0 */
	    memcpy(&key, &a, sizeof(key));
	}
	int g;
	if (glast >= 0 && key == klast) {
	    g = glast;
	} else {
	    size_t mask = cap - 1, h = (size_t) fe_mix(key) & mask;
	    for (;;) {
		if (slot[h].g == 0) {
		    if (G == INT_MAX - 1) { bad = 1; break; }
		    if (G >= ucap) {
			ucap *= 2;
			xtx_len *f2 = (xtx_len *) realloc(first, (size_t) ucap * sizeof(xtx_len));
			if (f2) first = f2;
			uint64_t *k2 = (uint64_t *) realloc(ukey, (size_t) ucap * sizeof(uint64_t));
			if (k2) ukey = k2;
			int *c2 = (int *) realloc(cnt, (size_t) ucap * sizeof(int));
			if (c2) cnt = c2;
			if (!f2 || !k2 || !c2) { FE_FREE(); xtx_error("cannot allocate the codes"); }
		    }
		    first[G] = i;
		    ukey[G] = key;
		    cnt[G] = 0;
		    g = G++;
		    slot[h].key = key;
		    slot[h].g = g + 1;
		    if ((size_t) G * 2 > cap) {
			/* grow and rehash */
			size_t nc = cap * 2;
			fe_slot *ns = (fe_slot *) calloc(nc, sizeof(fe_slot));
			if (!ns) { FE_FREE(); xtx_error("cannot allocate the codes"); }
			for (int u = 0; u < G; u++) {
			    size_t hh = (size_t) fe_mix(ukey[u]) & (nc - 1);
			    while (ns[hh].g) hh = (hh + 1) & (nc - 1);
			    ns[hh].key = ukey[u];
			    ns[hh].g = u + 1;
			}
			free(slot);
			slot = ns;
			cap = nc;
		    }
		    break;
		}
		if (slot[h].key == key) { g = slot[h].g - 1; break; }
		h = (h + 1) & mask;
	    }
	    if (bad) break;
	    glast = g;
	    klast = key;
	}
	cd[i] = g + 1;
	cnt[g]++;
    }
    if (bad) {
	FE_FREE();
	return -1;
    }
    xtx_len *fo = (xtx_len *) xtx_alloc((size_t) G + 1, sizeof(xtx_len));
    int *co = (int *) xtx_alloc((size_t) G + 1, sizeof(int));
    memcpy(fo, first, sizeof(xtx_len) * (size_t) G);
    memcpy(co, cnt, sizeof(int) * (size_t) G);
    FE_FREE();
#undef FE_FREE
    *first_out = fo;
    *counts_out = co;
    return G;
}

void xtx_code_recode(const int *c, xtx_len n, const int *rank, int Gr, int *o)
{
    xtx_codes_check(c, n, Gr);
    for (xtx_len i = 0; i < n; i++) o[i] = rank[c[i] - 1];
}

/* Combined codes of two codings, a (1..Ga) and b (1..Gb), as the levels of
   the pairs (a, b) that occur, in lexicographic order (the order of
   (a - 1) Gb + b): codes 1..G, G, the first row of each level (1-based)
   and its number of rows. With codes sorted as levels, the result is
   sorted as the levels of the pairs; applied in turn, as the levels of a
   key of several variables. Direct indexing when the table of the Ga Gb
   pairs is no larger than the memory of a sort of the rows, else a
   counting sort of the rows by b, then (stably) by a, which lists them in
   the order of the pairs: no hashing, no comparison sort. */
int xtx_code_pair(const int *a, int Ga, const int *b, int Gb, xtx_len n, int *cd, int **first_out, int **counts_out)
{
    if (n > INT_MAX) xtx_error("too many rows");
    xtx_codes_check(a, n, Ga);
    xtx_codes_check(b, n, Gb);
    uint64_t P = (uint64_t) Ga * (uint64_t) Gb;
    int G = 0;
    int *first, *cnt;
    /* the direct table (P ints) when it takes no more memory than the
       counting sort (two orders of the rows and a count per level), and its
       keys are ints */
    if (P <= INT_MAX && P <= (uint64_t) 2 * (uint64_t) n + (uint64_t) (Ga > Gb ? Ga : Gb) + 1) {
	/* direct: map[key] counts the rows, then holds the level + 1 */
	int *map = (int *) xtx_alloc((size_t) P, sizeof(int));
	memset(map, 0, sizeof(int) * (size_t) P);
	for (xtx_len i = 0; i < n; i++) {
	    int k = (a[i] - 1) * Gb + (b[i] - 1);
	    cd[i] = k;
	    map[k]++;
	}
	for (uint64_t k = 0; k < P; k++) if (map[k]) G++;
	first = (int *) xtx_alloc((size_t) G + 1, sizeof(int));
	cnt = (int *) xtx_alloc((size_t) G + 1, sizeof(int));
	int g = 0;
	for (uint64_t k = 0; k < P; k++) {
	    if (!map[k]) continue;
	    cnt[g] = map[k];
	    map[k] = ++g;
	}
	for (int u = 0; u < G; u++) first[u] = 0;
	for (xtx_len i = 0; i < n; i++) {
	    int u = map[cd[i]];
	    cd[i] = u;
	    if (!first[u - 1]) first[u - 1] = (int) i + 1;
	}
    } else {
	/* counting sort: the rows by b, then stably by a, so in the order of
	   (a, b) and, within a pair, of the rows; a level is a run of equal
	   pairs, its first row the first of the run */
	int M = (Ga > Gb ? Ga : Gb) + 1;
	int *pos = (int *) xtx_alloc((size_t) M, sizeof(int));
	int *tmp = (int *) xtx_alloc((size_t) n, sizeof(int));
	int *ord = (int *) xtx_alloc((size_t) n, sizeof(int));
	memset(pos, 0, sizeof(int) * (size_t) M);
	for (xtx_len i = 0; i < n; i++) pos[b[i]]++;
	for (int k = 1, s = 0; k <= Gb; k++) { int c = pos[k]; pos[k] = s; s += c; }
	for (xtx_len i = 0; i < n; i++) tmp[pos[b[i]]++] = (int) i;
	memset(pos, 0, sizeof(int) * (size_t) M);
	for (xtx_len i = 0; i < n; i++) pos[a[i]]++;
	for (int k = 1, s = 0; k <= Ga; k++) { int c = pos[k]; pos[k] = s; s += c; }
	for (xtx_len r = 0; r < n; r++) { int i = tmp[r]; ord[pos[a[i]]++] = i; }
	/* levels: runs of equal pairs (at most n) */
	first = tmp;
	cnt = (int *) xtx_alloc((size_t) n, sizeof(int));
	int pa = 0, pb = 0;
	for (xtx_len r = 0; r < n; r++) {
	    int i = ord[r];
	    if (a[i] != pa || b[i] != pb) {
		pa = a[i];
		pb = b[i];
		first[G] = i + 1;
		cnt[G] = 0;
		G++;
	    }
	    cd[i] = G;
	    cnt[G - 1]++;
	}
    }
    *first_out = first;
    *counts_out = cnt;
    return G;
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
   first appearance), and their number U; or -1 as soon as more than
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
	    mp[i] = mp[slot[s] - 1];
	    continue;
	}
	if (++U > limit) {
	    free(slot);
	    return -1;
	}
	if (U > size / 2) {
	    xtx_len old_size = size;
	    size *= 2;
	    for (int step = 1; step < 3 && size < 2 * n; step++) size *= 2;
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
	mp[i] = U;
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

xtx_len xtx_group_distinct(int ndbl, const double *const *dc, xtx_len n, double limit)
{
    if (n > INT_MAX) xtx_error("too many rows");
    rg_keys K = {0, ndbl, NULL, dc};
    int *mp = (int *) xtx_alloc((size_t) (n > 0 ? n : 1), sizeof(int));
    return rg_hash_rows(&K, n, limit, mp);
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
