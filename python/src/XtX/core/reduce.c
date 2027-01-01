/* Local execution of ordinary primitives and compiled row programs.
   The tile callbacks and dense weighted kernel live in tiles.c. */
#include "xtx_core.h"
#include <float.h>
#include <math.h>
#include <string.h>

static double stable_expit(double x)
{
    /* At x <= -p, exp(x) < 2^-p for p bits of precision. The
       denominator in exp(x)/(1+exp(x)) rounds to one. This also
       avoids overflow and a sign-dependent branch near the origin. */
    if (x <= -DBL_MANT_DIG) return exp(x);
    return 1.0 / (1.0 + exp(-x));
}


/* The plan is independent of tile size, matrix storage and result count.
   One immutable dependency closure feeds every worker. */
typedef struct {
    int nd, nodes, nr, paired;
    double min_term, max_term;
    const xtx_row_design *design;
    const xtx_row_input *columns;
    const int *ops, *results;
    const int *codes;
    int groups;
    double **out;
    xtx_row_selection use;
    unsigned char gather[XTX_EXPR_MAX], unpack[XTX_EXPR_MAX], covered[XTX_EXPR_MAX], zero[XTX_EXPR_MAX];
    enum { COMPLETE, COPY_ROWS, DENSE_SCORE, MAPPED, GENERAL } route[XTX_EXPR_MAX];
    double *weights[XTX_EXPR_MAX];
    xtx_len offset[XTX_EXPR_MAX+1];
} row_pass;

/* In a mapped term each row selects one coefficient or none.
   Numeric columns have a fixed coefficient and indicators a unit value. */
typedef struct {
    const sterm *term;
    int col, *index;
    int shift, full;   /* full adds a bucket for the omitted level */
    const double *value;
} row_column;

typedef struct {
    row_column *columns;
    int active, intercept, first;  /* first term needed for products */
    const xtx_rows *terms;
    int *index, *count;
    double *value;
} row_panel;

enum { EXPR_VALUES = (64 * 1024) / sizeof(double) };

/* A mapped design may also appear in a product with a general
   design. Choose storage per contraction, not across the whole program. */
static void column_panel(row_panel *x, const sctx *design, int block)
{
    x->intercept = -1;
    x->columns = xtx_alloc(x->active,sizeof(row_column));
    row_column *c = x->columns;
    for (int j = 0; j < design->nt; j++) {
        const sterm *t = design->t+j;
        if (!t->nn && !t->nf) x->intercept = t->off;
        /* Identity and reference-first contrasts decode by subtraction. */
        int shift = -1;
        if (t->nf) {
            int levels = t->nrc[0];
            shift = levels-t->count;
            if ((unsigned)shift <= 1) {
                for (int i = 0; i < levels; i++) if (t->cmap[0][i] != i-shift) {
                    shift = -1;
                    break;
                }
            } else shift = -1;
        }
        for (int k = 0; k < (t->nf ? 1 : t->count); k++) {
            *c++ = (row_column){t,t->off+k,t->nf ? xtx_alloc(block,sizeof(int)) : NULL,shift,0,
                                t->nn ? t->num[0]+design->n*k : NULL};
        }
    }
}

/* The intercept is the sum of the indicators including the omitted
   level. Trade its slot for that level in one factor. Predictions
   still read the original coefficients in their original order.
   This requires both weight and product range screens so either can
   trigger a retry in row order. Only the paired path checks both. */
static void partition_intercept(row_panel *x, const sctx *q, int threads)
{
    if (x->intercept != 0 || x->columns[0].col != 0 || x->columns[0].index || x->columns[0].value) return;
    /* Bound the cost of summing level margins across a Gram by a
       row scan. Use only this design and the requested thread budget
       so that selecting other results cannot change the choice. */
    int workers = xtx_worker_count(threads,q->n);
    for (int k = 1; k < x->active; k++) {
        row_column *f = x->columns+k;
        if (f->index && !f->value && f->shift == 1 &&
            (double)f->term->nrc[0]*q->p*workers <= q->n) {
            x->first = f->full = 1;
            break;
        }
    }
}

static inline int cell_width(const row_column *a)
{
    return a->index ? a->term->count + a->full : 1;
}

/* One rectangle per pair of terms, one vector for the self-product of
   a mapped term. The complete partition supplies its own diagonal.
   The other binary diagonals are copied from their intercept products. */
static inline xtx_len pair_size(const row_column *a, const row_column *b, int intercept)
{
    if (a == b && a->index) return !a->full && !a->value && intercept >= 0 ? 0 : cell_width(a);
    return (xtx_len)cell_width(a)*cell_width(b);
}

/* Mapped and general products share a compensated accumulator.
   Keep the addition residual even when the larger term exceeds the
   mantissa of long double. Products retain the extended exponent. */
static inline void add_term(long double *total, long double *error, long double v)
{
    long double x = *total, sum = x+v;
    *error += fabsl(x) >= fabsl(v) ? (x-sum)+v : (v-sum)+x;
    *total = sum;
}

/* Unit indicators add the original double without multiplication.
   Keep both parts through the merge. If a partial sum exceeds double
   range, rerun only this output using the wide accumulator. */
typedef struct { double sum, correction; } weight_sum;

static inline void add_unit(weight_sum *cell, double w)
{
    double x = cell->sum;
    double sum = x+w, z = sum-x;
    cell->sum = sum;
    cell->correction += (x-(sum-z))+(w-z);
}

static inline void add_weight(long double *dst, double w)
{
    weight_sum cell;
    memcpy(&cell,dst,sizeof(cell));
    add_unit(&cell,w);
    memcpy(dst,&cell,sizeof(cell));
}

/* A product and the part lost in rounding are separate inputs to
   TwoSum. Combining them in the same correction can lose a small
   observation between opposite products. Each pair fits one existing
   scratch cell. The original wide arithmetic handles range exceptions. */
#if defined(__x86_64__) && defined(__GLIBC__) && defined(__GNUC__) && __GNUC__ >= 8 && \
    LDBL_MANT_DIG == 64 && DBL_MANT_DIG == 53 && FLT_EVAL_METHOD == 0
/* Keep the whole loop in a single instruction set. GCC emits a
   baseline copy too, selected automatically on CPUs without FMA. */
#define ROW_TARGETS __attribute__((target_clones("fma","default")))
#define ROW_INLINE inline __attribute__((always_inline))
typedef double dot_pair __attribute__((vector_size(16),may_alias,aligned(8)));
static int can_pair_products(void)
{
    return sizeof(dot_pair) == sizeof(long double) && __builtin_cpu_supports("fma");
}

static inline void add_pair(dot_pair *sum, dot_pair *error, dot_pair v)
{
    dot_pair prev = *sum, next = prev+v, z = next-prev;
    *error += (prev-(next-z))+(v-z);
    *sum = next;
}

static inline void add_dot(dot_pair *sum, dot_pair *error, double a, double b, double lo, double hi)
{
    double p = a*b;
    /* Report a range failure with the other nonfinite cells below. */
    if (fabs(p) > hi || (fabs(p) < lo && a && b)) p = NAN;
    add_pair(sum,error,(dot_pair){p,fma(a,b,-p)});
}

/* Four independent dots on consecutive rows. Keep the product and
   its FMA residual in separate compensated sums, as in add_dot.
   Merge the lanes into the same pair format before the next block.
   A range exception replays this score on every worker. */
static ROW_INLINE int packed_score(const double *x, const double *y, xtx_len m, long double *dst,
                                   xtx_len width, const row_pass *pass, int last)
{
    typedef double quad __attribute__((vector_size(32),aligned(8),may_alias));
    quad h = {0}, l = {0}, eh = {0}, el = {0};
    typedef long long mask __attribute__((vector_size(32)));
    mask bad = {0};
    xtx_len i = 0;
    for (; i+4 <= m; i+=4) {
        quad a = *(const quad *)(x+i), b = *(const quad *)(y+i), p = a*b, r;
        for (int j = 0; j < 4; j++) r[j] = fma(a[j], b[j], -p[j]);
        quad mag;
        for (int j = 0; j < 4; j++) mag[j] = fabs(p[j]);
        bad |= (mag > pass->max_term) | ((mag < pass->min_term) & (a != 0.0) & (b != 0.0));
        quad sum = h+p, z = sum-h;
        eh += (h-(sum-z))+(p-z);
        h = sum;
        sum = l+r;
        z = sum-l;
        el += (l-(sum-z))+(r-z);
        l = sum;
    }
    dot_pair s = *(dot_pair *)dst, c = *(dot_pair *)(dst+width);
    for (int j = 0; j < 4; j++) {
        if (bad[j]) return 0;
        add_pair(&s,&c,(dot_pair){h[j],l[j]});
        c += (dot_pair){eh[j],el[j]};
    }
    for (; i < m; i++) add_dot(&s,&c,x[i],y[i],pass->min_term,pass->max_term);
    *(dot_pair *)dst = s;
    *(dot_pair *)(dst+width) = c;
    return !last || (isfinite(s[0]) && isfinite(s[1]) && isfinite(c[0]) && isfinite(c[1]));
}

static ROW_INLINE int packed_product(const row_column *a, const row_column *b,
                          const double *x, const double *w, int m,
                          long double *dst, long double *error, xtx_len size, int last, const row_pass *pass)
{
    dot_pair *s = (dot_pair *)dst, *c = (dot_pair *)error;
    if (!a->index && !b->index)
        return packed_score(x,w,m,dst,error-dst,pass,last);
    if (a->index && b->index) {
        xtx_len rows = cell_width(a);
        for (int i = 0; i < m; i++) {
            int l = a->index[i], r = b->index[i];
            if (l < 0 || r < 0) continue;
            xtx_len at = l+rows*r;
            add_dot(s+at,c+at,w[i],x[i],pass->min_term,pass->max_term);
        }
    } else {
        const int *idx = a->index ? a->index : b->index;
        for (int i = 0; i < m; i++) if (idx[i] >= 0)
            add_dot(s+idx[i],c+idx[i],w[i],x[i],pass->min_term,pass->max_term);
    }
    if (last) for (xtx_len i = 0; i < size; i++)
        if (!isfinite(s[i][0]) || !isfinite(s[i][1]) || !isfinite(c[i][0]) || !isfinite(c[i][1])) return 0;
    return 1;
}
#else
#define ROW_TARGETS
#define ROW_INLINE inline
#define can_pair_products() 0
#define packed_score(...) 0
#define packed_product(...) 0
#endif

/* Exactly one numeric operand gives a dot product with the row weights.
   Indices select the destination, never the precision of the product. */
static inline int numeric_dot(const row_column *a, const row_column *b)
{
    return (a->value != NULL) != (b->value != NULL);
}

typedef struct {
    int workers;
    xtx_len offset, size;
    long double **part;
    int paired;
} row_totals;

/* Keep both parts separate until after the worker merge. An early
   conversion back to one wide value can undo compensation where
   equal and opposite products straddle a worker or level boundary.
   An intercept margin visits the same unrounded cells as its levels. */
static double merge_cells(const row_totals *r, xtx_len pos, int paired, xtx_len count, int stride)
{
    long double sum = 0, err = 0, low = 0, rem = 0;
    for (xtx_len i = 0; i < count; i++) for (int t = 0; t < r->workers; t++) {
        const long double *p = r->part[t]+r->offset+pos+i*stride;
        if (paired) {
            double s[2], c[2];
            memcpy(s,p,sizeof s);
            memcpy(c,p+r->size,sizeof c);
            add_term(&sum,&err,s[0]);
            add_term(&low,&rem,s[1]);
            err += c[0];
            rem += c[1];
        } else {
            add_term(&sum,&err,*p);
            err += p[r->size];
        }
    }
    if (!paired) return (double)(sum+err);
    add_term(&sum,&err,low);
    return (double)(sum+(err+rem));
}

/* Size and scatter in the same order. The worker buffers never contain
   the structural zeros of a factor diagonal or the reflected triangle. */
static xtx_len column_cells(const row_panel *x, const row_panel *y, int width,
                            const row_totals *totals, double *out)
{
    xtx_len pos = 0;
    for (int j = y->first; j < y->active; j++) {
        const row_column *b = y->columns+j;
        for (int k = x->first; k < (x == y ? j+1 : x->active); k++) {
            const row_column *a = x->columns+k;
            xtx_len size = pair_size(a,b,x->intercept);
            if (out && size) {
                int paired = totals->paired && numeric_dot(a,b);
                int rows = cell_width(a);
                for (xtx_len i = 0; i < size; i++) {
                    /* Bucket zero of a complete factor maps to the
                       intercept. Sum the column, row or whole rectangle
                       when one or both axes request that margin. */
                    int u = (int)(i%rows), v = a == b ? u : (int)(i/rows);
                    int left = a->full && !u, right = b->full && !v;
                    int row = left ? 0 : a->col+(u-a->full);
                    int col = right ? 0 : b->col+(v-b->full);
                    double z;
                    if (left) z = merge_cells(totals,pos+i,paired,right ? size : rows,1);
                    else if (right) z = merge_cells(totals,pos+i,paired,cell_width(b),rows);
                    else z = merge_cells(totals,pos+i,paired,1,1);
                    if (x == y && row > col) out[col+(xtx_len)width*row] = z;
                    else out[row+(xtx_len)width*col] = z;
                    if (a == b && a->full && u) out[(xtx_len)width*col] = z;
                }
            }
            pos += size;
        }
    }
    return pos;
}

static ROW_INLINE int column_product(const row_panel *x, const row_panel *y,
                          const double *w, long double *dst, xtx_len first, int m,
                          long double *error, int packed, int last, const row_pass *pass)
{
    if (packed) {
        /* Check the weights once for every unit indicator in this tile. */
        int bad = 0;
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd reduction(|:bad)
#endif
        for (int i = 0; i < m; i++) {
            double value = fabs(w[i]);
            bad |= (value > pass->max_term) | ((value < pass->min_term) & (value != 0));
        }
        if (bad) return 0;
    }
    for (int j = y->first; j < y->active; j++) {
        const row_column *b = y->columns+j;
        const double *v = b->value ? b->value+first : NULL;
        for (int k = x->first; k < (x == y ? j+1 : x->active); k++) {
            const row_column *a = x->columns+k;
            const double *u = a->value ? a->value+first : NULL;
            xtx_len size = pair_size(a,b,x->intercept);
            if (!size) continue;
            int unit = !u && !v;
            int simple = unit && packed && sizeof(weight_sum) <= sizeof(*dst) &&
                         LDBL_MANT_DIG == 64 && DBL_MANT_DIG == 53 && FLT_EVAL_METHOD == 0;
            if (pass->paired && packed && numeric_dot(a,b)) {
                if (!packed_product(a,b,u ? u : v,w,m,dst,error,size,last,pass)) return 0;
            } else if (!a->index && !b->index) {
                if (simple) {
                    weight_sum cell;
                    memcpy(&cell,dst,sizeof(cell));
                    for (int i = 0; i < m; i++) add_unit(&cell,w[i]);
                    memcpy(dst,&cell,sizeof(cell));
                } else {
                    long double sum = *dst, correction = *error;
                    for (int i = 0; i < m; i++)
                        add_term(&sum,&correction,(long double)w[i]*(u ? u[i] : 1)*(v ? v[i] : 1));
                    *dst = sum;
                    *error = correction;
                }
            } else {
                if (a == b || !a->index || !b->index) {
                    const int *idx = a->index ? a->index : b->index;
                    if (simple) {
                        for (int i = 0; i < m; i++) if (idx[i] >= 0) add_weight(dst+idx[i],w[i]);
                    } else for (int i = 0; i < m; i++) if (idx[i] >= 0)
                        add_term(dst+idx[i],error+idx[i],(long double)w[i]*(u ? u[i] : 1)*(v ? v[i] : 1));
                } else {
                    xtx_len rows = cell_width(a);
                    for (int i = 0; i < m; i++) {
                        int l = a->index[i], r = b->index[i];
                        if (l < 0 || r < 0) continue;
                        long double *cell = dst+l+rows*r;
                        if (simple) add_weight(cell,w[i]);
                        else add_term(cell,error+(cell-dst),(long double)w[i]*(u ? u[i] : 1)*(v ? v[i] : 1));
                    }
                }
            }
            if (simple && last) for (xtx_len i = 0; i < size; i++) {
                weight_sum cell;
                memcpy(&cell,dst+i,sizeof(cell));
                if (!isfinite(cell.sum) || !isfinite(cell.correction)) return 0;
                dst[i] = cell.sum;
                error[i] = cell.correction;
            }
            dst += size;
            error += size;
        }
    }
    return 1;
}

/* A projection and a transpose product are both dot products. During
   the column scan accumulate the sum of absolute contributions in the
   expression buffer. The first-order dot error estimate is
   (terms+2)*epsilon times this sum. Repeat a row in wide arithmetic
   when that estimate threatens half the significand (relative error
   sqrt(epsilon)), or when products may have underflowed. This also
   catches a nonfinite partial sum from finite inputs. */
ROW_TARGETS
static void project_rows(const xtx_row_design *d, const row_panel *x, const xtx_row_input *b,
                         xtx_len first, int m, double *restrict z, double *restrict magnitude)
{
    int terms = x->columns ? x->active : d->p;
    /* A leading intercept seeds both sums without clearing two panels.
       Keep the original term order, including on a wide retry. */
    int start = 0;
    if (x->columns && terms && !x->columns[0].index && !x->columns[0].value) {
        int col = x->columns[0].col;
        double v = b->real ? b->real[col] : b->integer[col];
        for (int i = 0; i < m; i++) {
            z[i] = 0.0 + v;
            magnitude[i] = fabs(v);
        }
        start = 1;
    } else {
        xtx_zero(z,m);
        xtx_zero(magnitude,m);
    }
    for (int t = start; t < terms; t++) {
        const row_column *c = x->columns ? x->columns+t : NULL;
        int col = c ? c->col : t;
        const double *u = c ? c->value : d->matrix+t*d->n;
        if (u) u += first;
        if (!c || !c->index) {
            double v = b->real ? b->real[col] : b->integer[col];
            if (u) {
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd
#endif
                for (int i = 0; i < m; i++) {
                    double term = u[i]*v;
                    z[i] += term;
                    magnitude[i] += fabs(term);
                }
            } else for (int i = 0; i < m; i++) {
                z[i] += v;
                magnitude[i] += fabs(v);
            }
        } else if (b->real && !u) {
            /* Each indicator selects one coefficient or the omitted level. */
            const double *beta = b->real+col;
            for (int i = 0; i < m; i++) {
                int k = c->index[i]-c->full;
                if (k >= 0) {
                    z[i] += beta[k];
                    magnitude[i] += fabs(beta[k]);
                }
            }
        } else for (int i = 0; i < m; i++) {
            int k = c->index[i]-c->full;
            if (k < 0) continue;
            double v = b->real ? b->real[col+k] : b->integer[col+k];
            double term = u ? u[i]*v : v;
            z[i] += term;
            magnitude[i] += fabs(term);
        }
    }
    double tol = (terms+2.0)*sqrt(DBL_EPSILON);
    /* Screen a panel at once. Negating > also catches NaN. */
    int retry = 0;
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd reduction(|:retry)
#endif
    for (int i = 0; i < m; i++)
        retry |= !(fabs(z[i]) > tol*magnitude[i] + terms*DBL_MIN);
    if (!retry) return;
    for (int i = 0; i < m; i++) {
        if (fabs(z[i]) > tol*magnitude[i] + terms*DBL_MIN) continue;
        long double sum = 0, error = 0;
        for (int t = 0; t < terms; t++) {
            const row_column *c = x->columns ? x->columns+t : NULL;
            int k = c && c->index ? c->index[i]-c->full : 0;
            if (k < 0) continue;
            int col = c ? c->col+k : t;
            const double *u = c ? c->value : d->matrix+t*d->n;
            double v = b->real ? b->real[col] : b->integer[col];
            add_term(&sum,&error,(u ? (long double)u[first+i] : 1)*v);
        }
        z[i] = (double)(sum+error);
    }
}

static int evaluate_chunk(const row_pass *p, const row_panel *panels, xtx_len first, int m,
                          double *tmp, const double **v)
{
    for (int j = 0; j < p->nodes; j++) {
        if (!p->use.live[j]) continue;
        int op = p->ops[3*j], a = p->ops[3*j+1], b = p->ops[3*j+2];
        double *z = tmp + j*m;
        v[j] = z;
        if (op == XTX_EXPR_ONE) {
            for (int i = 0; i < m; i++) z[i] = 1;
        } else if (op == XTX_EXPR_ETA || op == XTX_EXPR_QUAD) {
            const row_panel *x = panels+a;
            const xtx_row_input *coef = p->columns+b;
            const xtx_row_design *d = p->design+a;
            if (op == XTX_EXPR_ETA && p->zero[j]) {
                /* A zero starting vector cannot cancel. Borrowed dense
                   values still have to be checked, including 0 * NaN. */
                if (d->matrix && !d->validated) for (int k = 0; k < d->p; k++)
                    if (!xtx_core_all_finite(d->matrix+first+k*d->n,m)) return 0;
                xtx_zero(z,m);
                continue;
            }
            if (op == XTX_EXPR_ETA && (x->columns || d->matrix)) {
                project_rows(d,x,coef,first,m,z,tmp+p->nodes*m);
            } else for (int i = 0; i < m; i++) {
                xtx_len start = (xtx_len)i*p->design[a].p;
                if (op == XTX_EXPR_QUAD) {
                    z[i] = xtx_quad_row(x->index+start,x->value+start,x->count[i],coef->real,p->design[a].p);
                    continue;
                }
                long double sum = 0, error = 0;
                for (int t = 0; t < x->count[i]; t++) {
                    int k = x->index[start+t];
                    add_term(&sum,&error,(long double)x->value[start+t] *
                             (coef->real ? coef->real[k] : coef->integer[k]));
                }
                z[i] = (double)(sum+error);
            }
        } else if (op == XTX_EXPR_INPUT) {
            const xtx_row_input *column = &p->columns[a];
            if (column->length == 1) {
                /* Broadcast to the current chunk. */
                if (column->integer && *column->integer == INT_MIN) return 0;
                double scalar = column->integer ? *column->integer : *column->real;
                for (int i = 0; i < m; i++) z[i] = scalar;
            } else if (column->integer) {
                const int *src = column->integer + first;
                int bad = 0;
                for (int i = 0; i < m; i++) {
                    bad |= src[i] == INT_MIN;
                    z[i] = (double)src[i];
                }
                if (bad) return 0;
                continue;
            } else v[j] = column->real + first;
        } else {
            const double *x = v[a], *y = b < 0 ? NULL : v[b];
/* Every instruction writes fresh storage. Different rows never
   depend on one another. Keep strict floating-point semantics within
   a row and leave the reductions in their original order. */
#if defined(_OPENMP) && _OPENMP >= 201307
#define XTX_EXPR_SIMD _Pragma("omp simd")
#else
#define XTX_EXPR_SIMD
#endif
#define EXPR_OP(code, expr) case XTX_EXPR_##code: XTX_EXPR_SIMD for (int i = 0; i < m; i++) z[i] = (expr); break
            switch (op) {
            EXPR_OP(ADD, x[i] + y[i]);
            EXPR_OP(SUB, x[i] - y[i]);
            EXPR_OP(MUL, x[i] * y[i]);
            EXPR_OP(DIV, x[i] / y[i]);
            EXPR_OP(NEG, -x[i]);
            EXPR_OP(EXP, exp(x[i]));
            EXPR_OP(LOG, log(x[i]));
            EXPR_OP(LOG1P, log1p(x[i]));
            EXPR_OP(EXPM1, expm1(x[i]));
            EXPR_OP(SQRT, sqrt(x[i]));
            EXPR_OP(ABS, fabs(x[i]));
            EXPR_OP(LT, x[i] < y[i]);
            EXPR_OP(EXPIT, stable_expit(x[i]));
            EXPR_OP(MAXIMUM, fmax(x[i], y[i]));
            default: return 0;
            }
#undef EXPR_OP
#undef XTX_EXPR_SIMD
        }
        if (!p->covered[j] && !xtx_core_all_finite(v[j],m)) return 0;
    }
    return 1;
}

/* A missing design contributes the scalar one. Sums, transpose products,
   symmetric and rectangular products therefore share the same loop. */
ROW_TARGETS
static int run_rows(const row_pass *p, row_panel *panels, long double *acc,
                    xtx_len first, xtx_len end, int block, unsigned char *retry, int replay)
{
    int status = 1;
    int unit_count = 1, unit_index = 0;
    double unit_value = 1, tmp[EXPR_VALUES];
    const double *v[XTX_EXPR_MAX];
    row_column one = {0};
    row_panel unit = {.columns=&one,.active=1,.index=&unit_index,.count=&unit_count,.value=&unit_value};
    for (xtx_len at = first; at < end; ) {
        int m = end-at < block ? (int)(end-at) : block;
        for (int j = 0; j < p->nd; j++) if (p->gather[j]) {
            const xtx_row_design *d = p->design+j;
            row_panel *x = panels+j;
            if (x->columns) {
                for (int t = 0; t < x->active; t++) {
                    row_column *c = x->columns+t;
                    if (!c->index) continue;
                    const sterm *term = c->term;
                    const int *code = term->code[0]+at, *map = term->cmap[0];
                    unsigned lo = (unsigned)(1-term->adj[0]), top = (unsigned)term->nrc[0], bad = 0;
                    if (c->shift >= 0) {
                        int *restrict index = c->index;
                        int shift = c->shift-c->full;
                        for (int i = 0; i < m; i++) {
                            unsigned level = (unsigned)code[i]-lo;
                            bad |= level >= top;
                            index[i] = (int)(level & INT_MAX)-shift;
                        }
                    } else for (int i = 0; i < m; i++) {
                        unsigned level = (unsigned)code[i]-lo;
                        int idx = map[level < top ? level : 0];
                        bad |= (level >= top) | (idx >= term->count);
                        c->index[i] = idx;
                    }
                    if (bad) return 0;
                }
                if (!x->count) continue;
            }
            for (int i = 0; i < m; i++) {
                xtx_len start = (xtx_len)i*d->p;
                if (d->S) x->count[i] = xtx_row_entries(x->terms,at+i,0,x->index+start,x->value+start);
                else {
                    x->count[i] = d->p;
                    for (int k = 0; k < d->p; k++) {
                        x->index[start+k] = k;
                        x->value[start+k] = d->matrix[at+i+d->n*k];
                    }
                }
                if (!xtx_core_all_finite(x->value+start,x->count[i])) return 0;
            }
        }
        if (p->codes) for (int i = 0; i < m; i++)
            if ((unsigned)p->codes[at+i] >= (unsigned)p->groups) return 0;
        if (!evaluate_chunk(p,panels,at,m,tmp,v)) return 0;
        for (int k = 0; k < p->nr; k++) {
            if (p->route[k] == COMPLETE || replay != retry[k]) continue;
            const int *r = p->results + XTX_RESULT_WORDS*k;
            int a = r[1], b = r[2];
            if (p->route[k] == COPY_ROWS) {
                double *target = p->weights[k] ? p->weights[k] : p->out[k];
                memcpy(target+at,v[r[3]],m*sizeof(double));
                continue;
            }
            if (p->route[k] == DENSE_SCORE) {
                const xtx_row_design *d = p->design+a;
                /* A contiguous response is already available for the whole
                   worker. Only computed values need the expression buffer. */
                xtx_len rows = m;
                const int *op = p->ops+3*r[3];
                if (!p->codes && op[0] == XTX_EXPR_INPUT && p->columns[op[1]].real &&
                    p->columns[op[1]].length == d->n) {
                    if (at != first) continue;
                    rows = end-first;
                }
                for (int j = 0; j < d->p; j++) {
                    const double *col = d->matrix+at+j*d->n;
                    long double *dst = acc+p->offset[k]+(xtx_len)j*p->groups;
                    if (p->codes) {
                        /* The same wide sums as the row loop, in column order.
                           Keep each column's group totals adjacent until the merge. */
                        xtx_len size = (xtx_len)d->p*p->groups;
                        for (int i = 0; i < m; i++) {
                            long double *cell = dst+p->codes[at+i];
                            add_term(cell,cell+size,(long double)v[r[3]][i]*col[i]);
                        }
                        continue;
                    }
                    if (p->paired && !replay) {
                        if (!packed_score(col,v[r[3]],rows,dst,d->p,p,at+rows == end)) {
                            retry[k] = 1;
                            status = -1;
                            break;
                        }
                        continue;
                    }
                    long double sum = *dst, correction = dst[d->p];
                    for (xtx_len i = 0; i < rows; i++) add_term(&sum,&correction,(long double)col[i]*v[r[3]][i]);
                    *dst = sum;
                    dst[d->p] = correction;
                }
                continue;
            }
            const row_panel *x = a < 0 ? &unit : panels+a;
            const row_panel *y = b < 0 ? &unit : panels+b;
            xtx_len width = a < 0 ? 1 : p->design[a].p;
            if (p->route[k] == MAPPED) {
                long double *dst = acc+p->offset[k];
                xtx_len len = p->offset[k+1]-p->offset[k];
                if (!column_product(x,y,v[r[3]],dst,at,m,dst+len/2,!replay,at+m == end,p)) {
                    retry[k] = 1;
                    status = -1;
                }
                continue;
            }
            xtx_len stride = width * (b < 0 ? 1 : p->design[b].p);
            for (int i = 0; i < m; i++) {
                int g = p->codes ? p->codes[at+i] : 0;
                long double *dst = acc + p->offset[k] + stride*g;
                xtx_len xi = a < 0 ? 0 : i*width, yi = b < 0 ? 0 : (xtx_len)i*p->design[b].p;
                long double w = v[r[3]][i];
                for (int j = 0; j < y->count[b < 0 ? 0 : i]; j++) {
                    xtx_len col = width*y->index[yi+j];
                    for (int t = 0; t < x->count[a < 0 ? 0 : i]; t++) {
                        if (a == b && t > j) break;
                        long double *cell = dst+col+x->index[xi+t];
                        add_term(cell,cell+stride*p->groups,w*x->value[xi+t]*y->value[yi+j]);
                    }
                }
            }
        }
        at += m;
    }
    return status;
}

/* The same range scan that certifies a column for BLAS also gives
   ||x||_2 <= sqrt(n) max |x|. For a rectangular product this avoids
   a second traversal just to decide which entries need wide replay.
   A Gram supplies tighter bounds through its own diagonal. */
static int product_bounds(const xtx_row_design *d, int threads, long double *bounds)
{
    if (!bounds && d->validated) return 1;
    int j, ok = 1;
    long double root = sqrtl(d->n);
#ifdef _OPENMP
    int T = xtx_reduce_threads(threads,d->p,(double)d->n*d->p,0);
#pragma omp parallel for if(T > 1) num_threads(T) schedule(static) reduction(&:ok)
#else
    (void) threads;
#endif
    for (j = 0; j < d->p; j++) {
        double lo, hi;
        if (!xtx_core_range_scan(d->matrix+j*d->n,d->n,&lo,&hi) ||
            lo < XTX_PRODUCT_LO || hi > XTX_PRODUCT_HI) ok = 0;
        else if (bounds) bounds[j] = root*hi;
    }
    return ok;
}

/* BLAS rounds a scaled column before it adds the products. When
   cancellation can erase the entire result, redo just that entry.
   Cauchy-Schwarz bounds the sum of absolute terms by the product
   of the column norms under |w|. For nonnegative weights the Gram
   diagonal usually supplies those norms. A diagonal formed from
   subnormal products can round to zero even for a nonzero column.
   Reconstruct its norm before screening incident off-diagonals. */
static long double *column_norms(const xtx_row_design *d, const double *w, const double *gram)
{
    xtx_len n = d->n, p = d->p;
    if (w) for (xtx_len i = 0; i < n; i++) if (w[i] < 0) {
        gram = NULL;
        break;
    }
    long double *norm = xtx_alloc(p,sizeof(*norm));
    for (xtx_len j = 0; j < p; j++) {
        const double *x = d->matrix+j*n;
        long double scale = 0;
        if (gram && (!w || gram[j+j*p] >= n * DBL_MIN)) scale = gram[j+j*p];
        else for (xtx_len i = 0; i < n; i++)
            scale += (w ? (long double)fabs(w[i]) : 1)*x[i]*x[i];
        norm[j] = sqrtl(scale);
    }
    return norm;
}

static void check_product(const xtx_row_design *a, const xtx_row_design *b, const double *w, double *out,
                          const long double *left, const long double *right)
{
    xtx_len n = a->n;
    if (a == b) left = right = column_norms(a,w,out);
    long double tol = ((long double)n+2)*DBL_EPSILON;
    /* A sum of n individually underflowing products may be representable.
       Check that absolute range as well as the relative cancellation bound. */
    double tiny = w ? n * DBL_MIN : 0;
    for (xtx_len j = 0; j < b->p; j++) for (xtx_len k = 0; k < (a == b ? j+1 : a->p); k++) {
        double *cell = out+k+j*a->p;
        if (!left[k] || !right[j] || (fabs(*cell) > tiny && fabs(*cell) > tol*left[k]*right[j])) continue;
        const double *x = a->matrix+k*n, *y = b->matrix+j*n;
        long double sum = 0, error = 0;
        for (xtx_len i = 0; i < n; i++)
            add_term(&sum,&error,(w ? (long double)w[i] : 1)*x[i]*y[i]);
        *cell = (double)(sum+error);
        if (a == b) out[j+k*a->p] = *cell;
    }
}

static int plain_product(const xtx_row_design *a, const xtx_row_design *b, int threads, double *out)
{
    void *mark = xtx_mark();
    long double *left = NULL, *right = NULL;
    int n = (int)a->n;
    if (a != b) {
        left = xtx_alloc(a->p,sizeof(*left));
        right = xtx_alloc(b->p,sizeof(*right));
    }
    int ok = product_bounds(a,threads,left) && (a == b || product_bounds(b,threads,right));
    if (ok) {
        if (a == b) {
            xtx_dsyrk("U","T",a->p,n,1,a->matrix,n,0,out,a->p);
            xtx_mirror_upper(out,a->p);
        } else {
            xtx_dgemm("T","N",a->p,b->p,n,1,a->matrix,n,b->matrix,n,0,out,a->p);
        }
        check_product(a,b,NULL,out,left,right);
    }
    xtx_release(mark);
    return ok;
}

/* Prepared results must be finite even if the weighted kernel itself
   completed. Ordinary algebra can fall back to host overflow semantics. */
static int dense_reduction(const xtx_row_design *d, const double *w, int threads, double *out)
{
    void *mark = xtx_mark();
    int done = xtx_tile_gram(d,w,threads,out);
    if (done) check_product(d,d,w,out,NULL,NULL);
    xtx_release(mark);
    return done && xtx_core_all_finite(out,(xtx_len)d->p*d->p);
}

static int retry_dense(const xtx_row_design *d, const double *weights, double *out, int threads);

static int reduce_rows(int nd, const xtx_row_design *d, int nc, const xtx_row_input *columns,
                    int nodes, const int *ops, int nr, const int *results, double **out, int threads,
                    const int *codes, int G, int use_dense)
{
    row_pass p = {.nd=nd,.design=d,.columns=columns,.nodes=nodes,.ops=ops,.nr=nr,.results=results,.codes=codes,.groups=G,.out=out};
    if (!xtx_row_dependencies(&p.use,nd,nc,nodes,ops,nr,results) || !d || !out || (nc && !columns)) return 0;
    xtx_len n = d[0].n, width = 0;
    if (n <= 0 || G < 1 || (!codes && G != 1)) return 0;
    for (int j = 0; j < nd; j++) {
        if (d[j].n != n || d[j].p <= 0 || (!d[j].matrix && !d[j].S) ||
            (d[j].S && (d[j].S->n != n || d[j].S->p != d[j].p)) ||
            (d[j].matrix && n > PTRDIFF_MAX / (xtx_len)sizeof(double) / d[j].p)) return 0;
        p.gather[j] = p.use.design[j] && !d[j].matrix;
    }
    for (int j = 0; j < nodes; j++) if (p.use.live[j]) {
        int op = ops[3*j], a = ops[3*j+1], b = ops[3*j+2];
        /* A live add, subtract or multiply propagates every NaN or
           infinity, including zero times infinity. Its result check also
           checks both operands. Other consumers can hide a bad input
           (e.g. fmax(NaN,0)), so leave their input checks in place.
           Operations preserving finiteness need only input checks. */
        switch (op) {
        case XTX_EXPR_ADD: case XTX_EXPR_SUB: case XTX_EXPR_MUL:
            p.covered[a] = p.covered[b] = 1;
            continue;
        case XTX_EXPR_NEG: case XTX_EXPR_ABS: case XTX_EXPR_LT:
        case XTX_EXPR_EXPIT: case XTX_EXPR_MAXIMUM: case XTX_EXPR_ONE:
            p.covered[j] = 1;
            continue;
        }
        if (op != XTX_EXPR_ETA && op != XTX_EXPR_QUAD && op != XTX_EXPR_INPUT) continue;
        const xtx_row_input *x = columns + (op == XTX_EXPR_INPUT ? a : b);
        if ((x->real == NULL) == (x->integer == NULL)) return 0;
        if (op == XTX_EXPR_INPUT) {
            if (x->length != 1 && x->length != n) return 0;
        } else {
            xtx_len width = d[a].p;
            if (op == XTX_EXPR_QUAD) {
                p.gather[a] = p.unpack[a] = 1;
                if (!x->real || width > PTRDIFF_MAX/width) return 0;
                width *= width;
            }
            if (x->length != width) return 0;
            if (op == XTX_EXPR_QUAD) {
                if (!xtx_core_all_finite(x->real,width)) return 0;
            } else if (x->real) {
                double lo, hi;
                if (!xtx_core_range_scan(x->real,width,&lo,&hi)) return 0;
                p.zero[j] = hi == 0;
            } else {
                p.zero[j] = 1;
                for (int i = 0; i < d[a].p; i++) {
                    if (x->integer[i] == INT_MIN) return 0;
                    if (x->integer[i]) p.zero[j] = 0;
                }
            }
        }
    }
    /* Divide the same scratch space among the program's instructions.
       Use the full program shape so selecting outputs keeps row boundaries. */
    for (int j = 0; j < nd; j++) {
        if (d[j].p >= PTRDIFF_MAX-width) return 0;
        width += d[j].p;
    }
    /* A lone dense projection streams its columns. No row panel is stored. */
    int stream = !codes && nr == 1 && results[1] == XTX_ROW_OUTPUT &&
                 nodes == 1 && ops[0] == XTX_EXPR_ETA && d[ops[1]].matrix;
    int block = stream ? EXPR_VALUES : xtx_block_rows(1+width,XTX_BLAS_PANEL);
    /* All projections can reuse a single vector of absolute sums. */
    int slots = nodes;
    for (int j = 0; j < nodes; j++) if (ops[3*j] == XTX_EXPR_ETA) { slots++; break; }
    if (block > EXPR_VALUES/slots) block = EXPR_VALUES/slots;
    row_panel base[XTX_EXPR_MAX] = {0};
    p.paired = can_pair_products();
    if (!codes) for (int j = 0; j < nd; j++) {
        if (!p.gather[j] || !d[j].S || !d[j].validated) continue;
        const sctx *terms = xtx_mapped_terms(d[j].S,&base[j].active);
        if (!terms) continue;
        column_panel(base+j,terms,block);
        if (p.paired) partition_intercept(base+j,terms,threads);
    }
    /* Retain computed dense weights only within a shared budget.
       Mixed contractions also need general rows of any mapped operand. */
    double budget = XTX_RED_MAX_BYTES;
    int complete = 0;
    for (int k = 0; k < nr; k++) {
        int a = results[XTX_RESULT_WORDS*k+1], b = results[XTX_RESULT_WORDS*k+2], root = results[XTX_RESULT_WORDS*k+3];
        xtx_len rows = a < 0 ? 1 : d[a].p, cols = b < 0 ? 1 : d[b].p;
        if (!out[k] || (codes && a == XTX_ROW_OUTPUT)) return 0;
        if (rows > (PTRDIFF_MAX/(xtx_len)sizeof(long double)-p.offset[k])/cols/G) return 0;
        p.route[k] = GENERAL;
        if (!codes && n <= INT_MAX && a >= 0 && b >= 0 && ops[3*root] == XTX_EXPR_ONE && d[a].matrix && d[b].matrix &&
            d[a].p <= PTRDIFF_MAX/(xtx_len)sizeof(double)/d[b].p &&
            plain_product(d+a,d+b,threads,out[k])) {
            if (!xtx_core_all_finite(out[k],(xtx_len)d[a].p*d[b].p)) return 0;
            p.route[k] = COMPLETE;
        } else if (use_dense && !codes && a >= 0 && a == b && d[a].matrix) {
            /* A real row input is contiguous for this call. Only computed
               weights, broadcasts and conversions need a staging buffer. */
            const xtx_row_input *w = ops[3*root] == XTX_EXPR_INPUT ? columns+ops[3*root+1] : NULL;
            if (w && w->real && w->length == n) {
                if (dense_reduction(d+a,w->real,threads,out[k])) p.route[k] = COMPLETE;
                else if (nr > 1) {
                    /* Preserve the other results' partition on a wide retry. */
                    if (!retry_dense(d+a,w->real,out[k],threads)) return 0;
                    p.route[k] = COMPLETE;
                }
            } else if ((!w || nr > 1) && (double)n*sizeof(double) <= budget) {
                p.weights[k] = xtx_alloc(n,sizeof(double));
                budget -= (double)n*sizeof(double);
            }
        }
        if (p.route[k] == COMPLETE) {
            p.offset[k+1] = p.offset[k];
            complete++;
            continue;
        }
        xtx_len size = rows*cols*G;
        if (a == XTX_ROW_OUTPUT || p.weights[k]) {
            p.route[k] = COPY_ROWS;
            size = 0;
        } else if (a >= 0 && b < 0 && d[a].matrix) {
            p.route[k] = DENSE_SCORE;
        } else if (!codes && (a < 0 || base[a].columns) && (b < 0 || base[b].columns)) {
            p.route[k] = MAPPED;
            if (b >= 0) size = column_cells(base+a,base+b,d[a].p,NULL,NULL);
        } else {
            p.route[k] = GENERAL;
            if (a >= 0) p.gather[a] = p.unpack[a] = 1;
            if (b >= 0) p.gather[b] = p.unpack[b] = 1;
        }
        if (size) {
            if (size > (PTRDIFF_MAX/(xtx_len)sizeof(long double)-p.offset[k])/2) return 0;
            size *= 2; /* sums followed by corrections, charged to the worker budget */
        }
        p.offset[k+1] = p.offset[k] + size;
    }
    if (complete == nr) return XTX_ROW_OK;
    xtx_len len = p.offset[nr];
    /* Partition by row. A large expression buffer need not serialize a
       short input. Only gathered rows need private copies of the design. */
    double scratch = len;
    for (int j = 0; j < nd; j++) if (p.gather[j]) scratch += (double)d[j].p*block;
    int T = xtx_reduce_threads(threads,n,(double)n*(nodes+len/G+width),2.0*scratch);
    row_panel *panels = xtx_alloc((size_t)T*nd,sizeof(row_panel));
    memset(panels,0,(size_t)T*nd*sizeof(row_panel));
    long double **part = xtx_alloc(T,sizeof(long double *));
    for (int t = 0; t < T; t++) {
        part[t] = xtx_alloc(len ? len : 1,sizeof(long double));
        memset(part[t],0,len*sizeof(long double));
        for (int j = 0; j < nd; j++) if (p.gather[j]) {
            row_panel *x = panels+(size_t)t*nd+j;
            *x = base[j];
            if (x->columns) {
                if (t || x->first) {
                    x->columns = xtx_alloc(x->active,sizeof(row_column));
                    memcpy(x->columns,base[j].columns,x->active*sizeof(row_column));
                    if (t) for (int i = 0; i < x->active; i++)
                        if (x->columns[i].index) x->columns[i].index = xtx_alloc(block,sizeof(int));
                }
                if (!p.unpack[j]) continue;
            }
            x->terms = !d[j].S ? NULL : t ? panels[j].terms : xtx_rows_new(d[j].S,d[j].order,NAN);
            x->count = xtx_alloc(block,sizeof(int));
            x->index = xtx_alloc((size_t)d[j].p*block,sizeof(int));
            x->value = xtx_alloc((size_t)d[j].p*block,sizeof(double));
        }
    }
    /* Second-order losses in a double correction grow on the scale
       (n*epsilon)^2 times the largest term. Use the wide path when
       nonzero contributions leave a reciprocal interval whose ratio
       reaches that scale. This screens risk, not all rounding errors. */
    p.min_term = (double)n*DBL_EPSILON;
    p.max_term = 1.0/p.min_term;
    /* Opposite products on different workers must use the same
       precision. A range failure replays that result on every worker. */
    unsigned char wide[XTX_EXPR_MAX] = {0};
    for (int replay = 0; replay <= 1; replay++) {
        int ok = 1, again = 0, worker;
#ifdef _OPENMP
#pragma omp parallel for if(T > 1) num_threads(T) schedule(static) reduction(&:ok) reduction(|:again)
#endif
        for (worker = 0; worker < T; worker++) {
            int t = worker;
            xtx_len first = xtx_chunk_start(n,T,t,1), end = xtx_chunk_start(n,T,t+1,1);
            row_panel *local = panels+(size_t)t*nd;
            /* A wide retry also restores row order for intercepts.
               Grouping extreme magnitudes by level can erase a unit
               even in extended precision. The two layouts have equal
               size, and base retains the layout of successful outputs. */
            if (replay) for (int j = 0; j < nd; j++) if (local[j].first) {
                local[j].first = 0;
                for (int i = 0; i < local[j].active; i++) local[j].columns[i].full = 0;
            }
            unsigned char retry[XTX_EXPR_MAX] = {0};
            if (replay) for (int k = 0; k < nr; k++) if (wide[k]) {
                xtx_len length = p.offset[k+1]-p.offset[k];
                memset(part[t]+p.offset[k],0,length*sizeof(long double));
                retry[k] = 1;
            }
            int rc = run_rows(&p,local,part[t],first,end,block,retry,replay);
            ok &= rc != 0;
            if (rc < 0) {
                again = 1;
#ifdef _OPENMP
#pragma omp critical(xtx_retry)
#endif
                {
                    for (int k = 0; k < nr; k++) wide[k] |= retry[k];
                }
            }
        }
        if (!ok || (again && replay)) return 0;
        if (!again) break;
    }
    for (int k = 0; k < nr; k++) {
        int a = results[XTX_RESULT_WORDS*k+1], b = results[XTX_RESULT_WORDS*k+2];
        if (p.weights[k]) {
            if (!dense_reduction(d+a,p.weights[k],threads,out[k]) &&
                !retry_dense(d+a,p.weights[k],out[k],threads)) return 0;
            continue;
        }
        xtx_len size = (p.offset[k+1]-p.offset[k])/2;
        if (!size) continue;
        row_totals totals = {T,p.offset[k],size,part,p.paired && !wide[k]};
        if (a >= 0 && p.route[k] == MAPPED) {
            row_column one = {0};
            row_panel unit = {.columns=&one,.active=1};
            size = (xtx_len)d[a].p*(b < 0 ? 1 : d[b].p);
            if (b >= 0) xtx_zero(out[k],size);
            const row_panel *layout = wide[k] ? panels : base;
            column_cells(layout+a,b < 0 ? &unit : layout+b,d[a].p,&totals,out[k]);
        } else if (codes && p.route[k] == DENSE_SCORE) {
            for (xtx_len j = 0; j < d[a].p; j++)
                for (xtx_len g = 0; g < G; g++)
                    out[k][j+g*d[a].p] = merge_cells(&totals,g+j*G,0,1,1);
        } else {
            int paired = totals.paired && p.route[k] == DENSE_SCORE;
            for (xtx_len j = 0; j < size; j++) out[k][j] = merge_cells(&totals,j,paired,1,1);
        }
        if (a >= 0 && a == b) {
            xtx_len cols = d[a].p;
            if (panels[a].columns && panels[a].intercept >= 0) {
                int h = panels[a].intercept;
                for (int j = 0; j < panels[a].active; j++) {
                    const row_column *c = panels[a].columns+j;
                    if (!c->index || c->value) continue;
                    for (int l = 0; l < c->term->count; l++) {
                        int i = c->col+l;
                        out[k][i+i*cols] = out[k][i < h ? i+h*cols : h+i*cols];
                    }
                }
            }
            for (int g = 0; g < G; g++) {
                double *z = out[k] + g*cols*cols;
                for (xtx_len j = 0; j < cols; j++)
                    for (xtx_len i = 0; i < j; i++) z[j+i*cols] = z[i+j*cols];
            }
        }
        if (!xtx_core_all_finite(out[k],size))
            return nr == 1 && a >= 0 && b >= 0 && !codes ? XTX_ROW_OVERFLOW : XTX_ROW_DECLINED;
    }
    return 1;
}

/* Retry just this contraction with the extended accumulator. */
static int retry_dense(const xtx_row_design *d, const double *weights, double *out, int threads)
{
    xtx_row_input w = {weights,NULL,d->n};
    int input[] = {XTX_EXPR_INPUT,0,-1}, product[] = {0,0,0,0};
    return reduce_rows(1,d,1,&w,1,input,1,product,&out,threads,NULL,1,0) == XTX_ROW_OK;
}

int xtx_reduce_rows(int nd, const xtx_row_design *d, int nc, const xtx_row_input *columns,
                    int nodes, const int *ops, int nr, const int *results, double **out, int threads,
                    const int *codes, int G)
{
    /* A formula consisting of one untransformed real variable already
       contains the whole column-major matrix. Borrow it for this call.
       Structured eligibility is not a certificate of dense ownership,
       so retain the normal range checks on borrowed arrays. */
    xtx_row_design views[XTX_EXPR_MAX];
    if (d && nd > 0 && nd <= XTX_EXPR_MAX) {
        for (int j = 0; j < nd; j++) {
            const sctx *s = d[j].S;
            const double *matrix = xtx_matrix_view(s);
            if (!matrix || s->n != d[j].n || s->p != d[j].p) continue;
            if (d != views) {
                memcpy(views,d,nd*sizeof(*d));
                d = views;
            }
            views[j].matrix = matrix;
            views[j].S = NULL;
            views[j].validated = 0;
        }
    }
    return reduce_rows(nd,d,nc,columns,nodes,ops,nr,results,out,threads,codes,G,1);
}
