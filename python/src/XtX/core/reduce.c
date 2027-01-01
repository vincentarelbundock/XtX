/* Local execution of ordinary primitives and compiled row programs.
   The tile callbacks and dense weighted kernel live in tiles.c. */
#include "xtx_core.h"
#include "xtx_arithmetic.h"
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


/* Each membership has one or more encodings. Only identical support
   on the whole domain gives a common accumulator layout. */
typedef struct encoding {
    const int *map;
    int domain, width, shift;
    int *indices;
    struct encoding *next;
} encoding;

typedef struct partition {
    xtx_partition rows;
    encoding *maps;
    struct partition *next;
} partition;

/* The plan is independent of tile size, matrix storage and result count.
   One immutable dependency closure feeds every worker. */
typedef struct {
    int nd, nodes, nr, paired;
    double min_term, max_term;
    const xtx_row_design *design;
    const xtx_row_input *columns;
    const int *ops, *results;
    xtx_partition by;
    double **out;
    xtx_row_selection use;
    partition *partitions;
    unsigned char gather[XTX_EXPR_MAX], unpack[XTX_EXPR_MAX], covered[XTX_EXPR_MAX], zero[XTX_EXPR_MAX];
    enum { COMPLETE, COPY_ROWS, DENSE_SCORE, MAPPED, GENERAL } route[XTX_EXPR_MAX];
    double *weights[XTX_EXPR_MAX];
    xtx_len offset[XTX_EXPR_MAX+1];
    xtx_residual *low[XTX_EXPR_MAX]; /* only on wide product replay */
    const xtx_len *slots[2][XTX_EXPR_MAX]; /* normal and wide moment layouts */
} row_pass;

/* In a mapped term each row selects one coefficient or none.
   Numeric columns have a fixed coefficient and indicators a unit value. */
typedef struct {
    const encoding *levels;
    int col, *index;
    int full;   /* include the omitted level only for this consumer */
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

static const encoding *bind_encoding(row_pass *p, const sterm *t, xtx_len n)
{
    xtx_partition rows = xtx_membership(t,0,n);
    partition *q = p->partitions;
    while (q && !xtx_same_partition(q->rows,rows)) q = q->next;
    if (!q) {
        q = xtx_alloc(1,sizeof(*q));
        *q = (partition){rows,NULL,p->partitions};
        p->partitions = q;
    }
    const int *map = t->cmap[0];
    for (encoding *e = q->maps; e; e = e->next)
        if (e->width == t->count && (e->map == map ||
            !memcmp(e->map,map,(size_t)rows.domain*sizeof(int)))) return e;
    int shift = rows.domain-t->count;
    if ((unsigned)shift <= 1) {
        for (int i = 0; i < rows.domain; i++) if (map[i] != i-shift) {
            shift = -1;
            break;
        }
    } else shift = -1;
    encoding *e = xtx_alloc(1,sizeof(*e));
    *e = (encoding){map,rows.domain,t->count,shift,NULL,q->maps};
    return q->maps = e;
}

static void column_panel(row_pass *p, row_panel *x, const sctx *design)
{
    x->intercept = -1;
    x->columns = xtx_alloc(x->active,sizeof(row_column));
    row_column *c = x->columns;
    for (int j = 0; j < design->nt; j++) {
        const sterm *t = design->t+j;
        if (!t->nn && !t->nf) x->intercept = t->off;
        const encoding *levels = t->nf ? bind_encoding(p,t,design->n) : NULL;
        for (int k = 0; k < (t->nf ? 1 : t->count); k++)
            *c++ = (row_column){levels,t->off+k,NULL,0,t->nn ? t->num[0]+design->n*k : NULL};
    }
}

static int decode_levels(const partition *q, xtx_len at, int m, size_t start)
{
    xtx_partition rows = q->rows;
    const encoding *only = q->maps;
    if (!only->next && only->shift >= 0) {
        unsigned bad = 0;
        int *restrict index = only->indices+start;
        for (int i = 0; i < m; i++) {
            unsigned level = xtx_group_at(rows,at+i);
            bad |= level >= (unsigned)rows.domain;
            index[i] = (int)(level & INT_MAX)-only->shift;
        }
        return !bad;
    }
    for (int i = 0; i < m; i++) {
        unsigned level = xtx_group_at(rows,at+i);
        if (level >= (unsigned)rows.domain) return 0;
        for (const encoding *e = only; e; e = e->next) {
            int idx = e->map[level];
            if (idx >= e->width) return 0;
            e->indices[start+i] = idx < 0 ? -1 : idx;
        }
    }
    return 1;
}

/* The intercept is the sum of the indicators including the omitted
   level. Trade its slot for that level in one factor. Predictions
   still read the original coefficients in their original order.
   This requires both weight and product range screens so either can
   trigger a retry in row order. Only the paired path checks both. */
static void partition_intercept(row_panel *x, const sctx *q, int threads)
{
    if (x->intercept != 0 || x->columns[0].col != 0 || x->columns[0].levels || x->columns[0].value) return;
    /* Bound the cost of summing level margins across a Gram by a
       row scan. Use only this design and the requested thread budget
       so that selecting other results cannot change the choice. */
    int workers = xtx_worker_count(threads,q->n);
    for (int k = 1; k < x->active; k++) {
        row_column *f = x->columns+k;
        if (f->levels && !f->value && f->levels->shift == 1 &&
            (double)f->levels->domain*q->p*workers <= q->n) {
            x->first = f->full = 1;
            break;
        }
    }
}

static inline int cell_width(const row_column *a)
{
    return a->levels ? a->levels->width + a->full : 1;
}

/* Identical one-hot maps on the same partition overlap only
   on their diagonal. A full indicator paired with a reduced slope still excludes
   the reference row. Other partitions retain rectangular addressing. */
typedef struct {
    int i, j;
    const row_column *a, *b;
    const encoding *factor;
    xtx_len size, offset, next;
    int diagonal, full, shared;
    const xtx_len *slots;
} moment;

static moment first_moment(const row_panel *x, const row_panel *y, const xtx_len *slots)
{
    return (moment){.i=x->first,.j=y->first,.slots=slots};
}

/* The same walk sizes storage, accumulates and scatters. Without an
   alias table the representation is streamed in constant space. */
static inline int next_moment(moment *m, const row_panel *x, const row_panel *y)
{
    while (m->j < y->active) {
        if (m->i >= (x == y ? m->j+1 : x->active)) {
            m->i = x->first;
            m->j++;
            continue;
        }
        const row_column *a = m->a = x->columns+m->i++;
        const row_column *b = m->b = y->columns+m->j;
        /* Indicator squares are copied from their intercept products. */
        if (a == b && a->levels && !a->full && !a->value && x->intercept >= 0) continue;
        m->diagonal = a->levels && a->levels == b->levels;
        m->factor = m->diagonal || !b->levels ? a->levels : !a->levels ? b->levels : NULL;
        m->full = m->diagonal ? a->full && b->full : a->full || b->full;
        m->size = m->diagonal ? a->levels->width + m->full :
                  (xtx_len)cell_width(a)*cell_width(b);
        m->offset = m->slots ? *m->slots++ : m->next;
        m->shared = m->offset < 0;
        if (m->shared) m->offset = -1-m->offset;
        else m->next += m->size;
        return 1;
    }
    return 0;
}

/* A moment key is local to a single result and arithmetic mode. Drop
   unit multipliers but never permute numeric operands. The nonreference
   suffix of a complete partition is usable by a reduced operand. */
typedef struct {
    xtx_len offset;
    int full;
} moment_slot;

static xtx_len moment_layout(const row_panel *x, const row_panel *y, const xtx_len **slots,
                             double *logical, double *budget)
{
    moment m = first_moment(x,y,NULL);
    xtx_len entries = 0, vectors = 0, saved = 0;
    while (next_moment(&m,x,y)) {
        entries++;
        if (m.factor) vectors++;
        if (m.diagonal && m.a != m.b)
            saved += (xtx_len)cell_width(m.a)*cell_width(m.b)-m.size;
    }
    /* Compaction must not alter the number or boundaries of workers. */
    if (logical) *logical += 2.0*(m.next+saved);
    /* Bound metadata by the storage removed from one worker. In a
       numeric or non-overlapping product no table is needed. */
    /* The key set uses at most four hash slots per key. */
    double bytes = entries*(double)sizeof(xtx_len) +
                   vectors*(double)(sizeof(moment_slot)+4*sizeof(int)+sizeof(xtx_len)+3*sizeof(uintptr_t)) +
                   sizeof(xtx_len)+sizeof(uintptr_t);
    if (!vectors || bytes > *budget || bytes > 2.0*saved*sizeof(long double)) return m.next;
    /* Some hosts only reclaim scratch when the entire call returns. */
    *budget -= bytes;
    void *start = xtx_mark();
    xtx_len *offsets = xtx_alloc(entries,sizeof(*offsets));
    void *mark = xtx_mark();
    xtx_keyset keys = xtx_keyset_new(vectors,3*vectors);
    moment_slot *table = xtx_alloc(vectors,sizeof(*table));
    xtx_len used = 0, i = 0;
    m = first_moment(x,y,NULL);
    while (next_moment(&m,x,y)) {
        xtx_len pos = used;
        if (m.factor) {
            const double *u = m.a->value ? m.a->value : m.b->value;
            const double *v = m.a->value ? m.b->value : NULL;
            uintptr_t key[] = {(uintptr_t)m.factor, (uintptr_t)u, (uintptr_t)v};
            int seen = keys.n;
            int id = xtx_keyset_id(&keys,key,3);
            moment_slot *slot = table+id;
            if (id < seen && slot->full >= m.full)
                pos = -1-(slot->offset+slot->full-m.full);
            else *slot = (moment_slot){used,m.full};
        }
        offsets[i++] = pos;
        if (pos >= 0) used += m.size;
    }
    if (used == m.next) {
        xtx_release(start);
    } else {
        xtx_release(mark);
        *slots = offsets;
    }
    return used;
}

/* Unit indicators add the original double without multiplication.
   Keep both parts through the merge. If a partial sum exceeds double
   range, rerun only this output using the wide accumulator. */
typedef struct { double sum, correction; } weight_sum;

static inline void add_unit(weight_sum *cell, double w)
{
    XTX_TWO_SUM(double,cell->sum,cell->correction,w);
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
    XTX_TWO_SUM(dot_pair,*sum,*error,v);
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
        XTX_TWO_SUM(quad,h,eh,p);
        XTX_TWO_SUM(quad,l,el,r);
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

static ROW_INLINE int packed_product(const moment *cell,
                          const double *x, const double *w, int m,
                          long double *dst, long double *error, int last, const row_pass *pass)
{
    const row_column *a = cell->a, *b = cell->b;
    dot_pair *s = (dot_pair *)dst, *c = (dot_pair *)error;
    if (!a->index && !b->index)
        return packed_score(x,w,m,dst,error-dst,pass,last);
    if (!cell->factor) {
        xtx_len rows = cell_width(a);
        for (int i = 0; i < m; i++) {
            int l = a->index[i]+a->full, r = b->index[i]+b->full;
            if (l < 0 || r < 0) continue;
            xtx_len at = l+rows*r;
            add_dot(s+at,c+at,w[i],x[i],pass->min_term,pass->max_term);
        }
    } else {
        const int *idx = a->index ? a->index : b->index;
        for (int i = 0; i < m; i++) {
            int k = idx[i]+cell->full;
            if (k >= 0) add_dot(s+k,c+k,w[i],x[i],pass->min_term,pass->max_term);
        }
    }
    if (last) for (xtx_len i = 0; i < cell->size; i++)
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
    const xtx_residual *low;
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
            xtx_add(&sum,&err,s[0]);
            xtx_add(&low,&rem,s[1]);
            err += c[0];
            rem += c[1];
        } else {
            xtx_add(&sum,&err,*p);
            err += p[r->size];
            if (r->low) {
                const xtx_residual *tail = r->low+t*r->size+pos+i*stride;
                xtx_add(&low,&rem,tail->sum);
                rem += tail->error;
            }
        }
    }
    return xtx_dot_value(sum,err,low,rem);
}

/* Merge in bucket order. Keep the margin of an ordinary rectangle as
   an unrounded reduction. On a diagonal the margin is just its entry. */
static inline void scatter(double *out, xtx_len width, int symmetric, int row, int col, double v)
{
    if (symmetric && row > col) out[col+width*row] = v;
    else out[row+width*col] = v;
}

static void scatter_moments(const row_panel *x, const row_panel *y, int width,
                            const row_totals *totals, double *out, const xtx_len *slots)
{
    moment m = first_moment(x,y,slots);
    while (next_moment(&m,x,y)) {
        const row_column *a = m.a, *b = m.b;
        int paired = totals->paired && numeric_dot(a,b);
        if (m.diagonal) {
            if (m.full) out[0] = merge_cells(totals,m.offset,paired,m.size,1);
            for (int i = 0; i < m.factor->width; i++) {
                double z = merge_cells(totals,m.offset+m.full+i,paired,1,1);
                scatter(out,width,x == y,a->col+i,b->col+i,z);
                if (a->full) scatter(out,width,x == y,0,b->col+i,z);
                if (b->full && a != b) scatter(out,width,x == y,a->col+i,0,z);
            }
            continue;
        }
        int rows = cell_width(a);
        for (xtx_len i = 0; i < m.size; i++) {
            int u = (int)(i%rows), v = (int)(i/rows);
            int left = a->full && !u, right = b->full && !v;
            int row = left ? 0 : a->col+(u-a->full);
            int col = right ? 0 : b->col+(v-b->full);
            double z;
            if (left) z = merge_cells(totals,m.offset+i,paired,right ? m.size : rows,1);
            else if (right) z = merge_cells(totals,m.offset+i,paired,cell_width(b),rows);
            else z = merge_cells(totals,m.offset+i,paired,1,1);
            scatter(out,width,x == y,row,col,z);
        }
    }
}

static ROW_INLINE int column_product(const row_panel *x, const row_panel *y,
                          const double *w, long double *sums, xtx_len first, int m,
                          long double *corrections, int packed, int last, const row_pass *pass,
                          const xtx_len *slots, xtx_residual *low)
{
    if (packed) {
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
    moment cell = first_moment(x,y,slots);
    while (next_moment(&cell,x,y)) {
        if (cell.shared) continue;
        const row_column *a = cell.a, *b = cell.b;
        const double *u = a->value ? a->value+first : NULL;
        const double *v = b->value ? b->value+first : NULL;
        long double *dst = sums+cell.offset, *error = corrections+cell.offset;
        xtx_residual *tail = low ? low+cell.offset : NULL;
        int simple = !u && !v && packed && sizeof(weight_sum) <= sizeof(*dst) &&
                     LDBL_MANT_DIG == 64 && DBL_MANT_DIG == 53 && FLT_EVAL_METHOD == 0;
        if (pass->paired && packed && numeric_dot(a,b)) {
            if (!packed_product(&cell,u ? u : v,w,m,dst,error,last,pass)) return 0;
        } else if (!a->index && !b->index) {
            if (simple) {
                weight_sum sum;
                memcpy(&sum,dst,sizeof(sum));
                for (int i = 0; i < m; i++) add_unit(&sum,w[i]);
                memcpy(dst,&sum,sizeof(sum));
            } else {
                long double sum = *dst, correction = *error;
                for (int i = 0; i < m; i++)
                    if (!xtx_dot_add(&sum,&correction,tail,w[i],u ? u[i] : 1,v ? v[i] : 1)) return 0;
                *dst = sum;
                *error = correction;
            }
        } else if (cell.factor) {
            const int *idx = a->index ? a->index : b->index;
            for (int i = 0; i < m; i++) {
                int k = idx[i]+cell.full;
                if (k < 0) continue;
                if (simple) add_weight(dst+k,w[i]);
                else if (!xtx_dot_add(dst+k,error+k,tail ? tail+k : NULL,w[i],u ? u[i] : 1,v ? v[i] : 1)) return 0;
            }
        } else {
            xtx_len rows = cell_width(a);
            for (int i = 0; i < m; i++) {
                int l = a->index[i]+a->full, r = b->index[i]+b->full;
                if (l < 0 || r < 0) continue;
                xtx_len k = l+rows*r;
                if (simple) add_weight(dst+k,w[i]);
                else if (!xtx_dot_add(dst+k,error+k,tail ? tail+k : NULL,w[i],u ? u[i] : 1,v ? v[i] : 1)) return 0;
            }
        }
        if (simple && last) for (xtx_len i = 0; i < cell.size; i++) {
            weight_sum sum;
            memcpy(&sum,dst+i,sizeof(sum));
            if (!isfinite(sum.sum) || !isfinite(sum.correction)) return 0;
            dst[i] = sum.sum;
            error[i] = sum.correction;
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
                int k = c->index[i];
                if (k >= 0) {
                    z[i] += beta[k];
                    magnitude[i] += fabs(beta[k]);
                }
            }
        } else for (int i = 0; i < m; i++) {
            int k = c->index[i];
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
            int k = c && c->index ? c->index[i] : 0;
            if (k < 0) continue;
            int col = c ? c->col+k : t;
            const double *u = c ? c->value : d->matrix+t*d->n;
            double v = b->real ? b->real[col] : b->integer[col];
            xtx_add(&sum,&error,xtx_product(u ? u[first+i] : 1,v));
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
                    xtx_add(&sum,&error,xtx_product(x->value[start+t],
                             coef->real ? coef->real[k] : coef->integer[k]));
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
                    xtx_len first, xtx_len end, int block, unsigned char *retry, int replay, int worker, int last)
{
    int status = 1;
    int unit_count = 1, unit_index = 0;
    double unit_value = 1, tmp[EXPR_VALUES];
    const double *v[XTX_EXPR_MAX];
    row_column one = {0};
    row_panel unit = {.columns=&one,.active=1,.index=&unit_index,.count=&unit_count,.value=&unit_value};
    for (xtx_len at = first; at < end; ) {
        int m = end-at < block ? (int)(end-at) : block;
        for (const partition *q = p->partitions; q; q = q->next)
            if (!decode_levels(q,at,m,(size_t)worker*block)) return 0;
        for (int j = 0; j < p->nd; j++) if (p->gather[j]) {
            const xtx_row_design *d = p->design+j;
            row_panel *x = panels+j;
            if (!x->count) continue;
            for (int i = 0; i < m; i++) {
                xtx_len start = (xtx_len)i*d->p;
                if (x->terms) x->count[i] = xtx_row_entries(x->terms,at+i,0,x->index+start,x->value+start);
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
        if (p->by.codes) for (int i = 0; i < m; i++)
            if (xtx_group_at(p->by,at+i) >= (unsigned)p->by.domain) return 0;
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
                if (!p->by.codes && op[0] == XTX_EXPR_INPUT && p->columns[op[1]].real &&
                    p->columns[op[1]].length == d->n) {
                    if (at != first) continue;
                    rows = end-first;
                }
                for (int j = 0; j < d->p; j++) {
                    const double *col = d->matrix+at+j*d->n;
                    long double *dst = acc+p->offset[k]+(xtx_len)j*p->by.domain;
                    if (p->by.codes) {
                        /* The same wide sums as the row loop, in column order.
                           Keep each column's group totals adjacent until the merge. */
                        xtx_len size = (xtx_len)d->p*p->by.domain;
                        for (int i = 0; i < m; i++) {
                            long double *cell = dst+(int)xtx_group_at(p->by,at+i);
                            xtx_add(cell,cell+size,xtx_product(v[r[3]][i],col[i]));
                        }
                        continue;
                    }
                    if (p->paired && !replay) {
                        if (!packed_score(col,v[r[3]],rows,dst,d->p,p,last && at+rows == end)) {
                            retry[k] = 1;
                            status = -1;
                            break;
                        }
                        continue;
                    }
                    long double sum = *dst, correction = dst[d->p];
                    for (xtx_len i = 0; i < rows; i++) xtx_add(&sum,&correction,xtx_product(col[i],v[r[3]][i]));
                    *dst = sum;
                    dst[d->p] = correction;
                }
                continue;
            }
            const row_panel *x = a < 0 ? &unit : panels+a;
            const row_panel *y = b < 0 ? &unit : panels+b;
            xtx_len width = a < 0 ? 1 : p->design[a].p;
            xtx_len len = p->offset[k+1]-p->offset[k];
            xtx_residual *low = p->low[k] ? p->low[k]+worker*(len/2) : NULL;
            if (p->route[k] == MAPPED) {
                long double *dst = acc+p->offset[k];
                if (!column_product(x,y,v[r[3]],dst,at,m,dst+len/2,!replay,last && at+m == end,p,p->slots[replay][k],low)) {
                    retry[k] = 1;
                    status = -1;
                }
                continue;
            }
            xtx_len stride = width * (b < 0 ? 1 : p->design[b].p);
            for (int i = 0; i < m; i++) {
                int g = p->by.codes ? (int)xtx_group_at(p->by,at+i) : 0;
                long double *dst = acc + p->offset[k] + stride*g;
                xtx_len xi = a < 0 ? 0 : i*width, yi = b < 0 ? 0 : (xtx_len)i*p->design[b].p;
                double w = v[r[3]][i];
                for (int j = 0; j < y->count[b < 0 ? 0 : i]; j++) {
                    xtx_len col = width*y->index[yi+j];
                    for (int t = 0; t < x->count[a < 0 ? 0 : i]; t++) {
                        if (a == b && t > j) break;
                        long double *cell = dst+col+x->index[xi+t];
                        xtx_residual *tail = low ? low+(cell-(acc+p->offset[k])) : NULL;
                        if (!xtx_dot_add(cell,cell+stride*p->by.domain,tail,w,x->value[xi+t],y->value[yi+j])) {
                            retry[k] = 1;
                            status = -1;
                        }
                    }
                }
            }
        }
        at += m;
    }
    return status;
}

/* Keep the accumulator and retry set with the row chunk, including
   across interrupt checks. No worker writes another worker's state. */
typedef struct {
    row_panel *panels;
    long double *part;
    unsigned char retry[XTX_EXPR_MAX];
    int status;
} row_worker;

typedef struct {
    const row_pass *pass;
    row_worker *workers;
    int block, replay;
} row_batch;

static void accumulate_rows(void *ctx, int t, xtx_len start, xtx_len end, int first, int last)
{
    const row_batch *batch = ctx;
    row_worker *worker = batch->workers+t;
    if (!first && worker->status == 0) return;
    int rc = run_rows(batch->pass,worker->panels,worker->part,start,end,batch->block,
                      worker->retry,batch->replay,t,last);
    if (first || rc <= 0) worker->status = rc;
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
            scale += xtx_weighted_product(w ? fabs(w[i]) : 1,x[i],x[i]);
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
        xtx_residual low = {0};
        for (xtx_len i = 0; i < n; i++)
            xtx_dot_add(&sum,&error,&low,w ? w[i] : 1,x[i],y[i]);
        *cell = xtx_dot_value(sum,error,low.sum,low.error);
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

static int dense_reduction(const xtx_row_design *d, const double *w, int threads, double *out);

typedef struct {
    double weights, metadata; /* scratch bytes still available */
    double logical;           /* accumulator size before moment sharing */
    int complete;
} row_budget;

/* A primitive is a program with a single result. Select its kernel from
   the same operand, weight and grouping descriptors used by every other
   program. Finish direct dense products here. Stage only row expressions
   that need evaluation or conversion, within the shared scratch budget. */
static int route_product(row_pass *p, int k, const row_panel *base,
                         const row_panel *retry_layout, row_budget *budget,
                         int threads, int use_dense)
{
    const xtx_row_design *d = p->design;
    const int *r = p->results + XTX_RESULT_WORDS*k, *ops = p->ops;
    xtx_len n = d->n;
    int G = p->by.domain;
    int a = r[1], b = r[2], root = r[3];
    xtx_len rows = a < 0 ? 1 : d[a].p, cols = b < 0 ? 1 : d[b].p;
    if (!p->out[k] || (p->by.codes && a == XTX_ROW_OUTPUT)) return XTX_ROW_DECLINED;
    if (rows > (PTRDIFF_MAX/(xtx_len)sizeof(long double)-p->offset[k])/cols/G) return XTX_ROW_DECLINED;
    p->route[k] = GENERAL;
    if (!p->by.codes && n <= INT_MAX && a >= 0 && b >= 0 && ops[3*root] == XTX_EXPR_ONE && d[a].matrix && d[b].matrix &&
        d[a].p <= PTRDIFF_MAX/(xtx_len)sizeof(double)/d[b].p &&
        plain_product(d+a,d+b,threads,p->out[k])) {
        if (xtx_core_all_finite(p->out[k],(xtx_len)d[a].p*d[b].p)) p->route[k] = COMPLETE;
    } else if (use_dense && !p->by.codes && a >= 0 && a == b && d[a].matrix && ops[3*root] != XTX_EXPR_ONE) {
        /* A real row input is contiguous for this call. Only computed
           weights, broadcasts and conversions need a staging buffer. */
        const xtx_row_input *w = ops[3*root] == XTX_EXPR_INPUT ? p->columns+ops[3*root+1] : NULL;
        if (w && w->real && w->length == n) {
            int status = dense_reduction(d+a,w->real,threads,p->out[k]);
            if (status != XTX_ROW_OK) return status;
            p->route[k] = COMPLETE;
        } else if ((double)n*sizeof(double) <= budget->weights) {
            p->weights[k] = xtx_alloc(n,sizeof(double));
            budget->weights -= (double)n*sizeof(double);
        }
    }
    if (p->route[k] == COMPLETE) {
        p->offset[k+1] = p->offset[k];
        budget->complete++;
        return XTX_ROW_OK;
    }
    xtx_len size = rows*cols*G;
    if (a == XTX_ROW_OUTPUT || p->weights[k]) {
        p->route[k] = COPY_ROWS;
        size = 0;
    } else if (a >= 0 && b < 0 && d[a].matrix) {
        p->route[k] = DENSE_SCORE;
    } else if (!p->by.codes && (a < 0 || base[a].columns) && (b < 0 || base[b].columns)) {
        p->route[k] = MAPPED;
        if (b >= 0) {
            size = moment_layout(base+a,base+b,&p->slots[0][k],&budget->logical,&budget->metadata);
            p->slots[1][k] = p->slots[0][k];
            if (base[a].first || base[b].first) {
                p->slots[1][k] = NULL;
                xtx_len retry = moment_layout(retry_layout+a,retry_layout+b,&p->slots[1][k],NULL,&budget->metadata);
                if (retry > size) size = retry;
            }
        }
    } else {
        p->route[k] = GENERAL;
        if (a >= 0) p->gather[a] = p->unpack[a] = 1;
        if (b >= 0) p->gather[b] = p->unpack[b] = 1;
    }
    if (size) {
        if (p->route[k] != MAPPED || b < 0) budget->logical += 2.0*size;
        if (size > (PTRDIFF_MAX/(xtx_len)sizeof(long double)-p->offset[k])/2) return XTX_ROW_DECLINED;
        size *= 2; /* sums followed by corrections, charged to the worker budget */
    }
    p->offset[k+1] = p->offset[k] + size;
    return XTX_ROW_OK;
}

static int reduce_rows(int nd, const xtx_row_design *d, int nc, const xtx_row_input *columns,
                    int nodes, const int *ops, int nr, const int *results, double **out, int threads,
                    const int *codes, int G, int use_dense)
{
    row_pass p = {.nd=nd,.design=d,.columns=columns,.nodes=nodes,.ops=ops,.nr=nr,.results=results,.by={codes,0,1,G},.out=out};
    if (!xtx_row_dependencies(&p.use,nd,nc,nodes,ops,nr,results) || !d || !out || (nc && !columns)) return 0;
    xtx_len n = d[0].n, width = 0;
    p.by.n = n;
    if (n <= 0 || G < 1 || (!codes && G != 1)) return 0;
    for (int j = 0; j < nd; j++) {
        if (d[j].n != n || d[j].p <= 0 || (!d[j].matrix && !d[j].S && !d[j].entries) ||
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
    row_panel base[XTX_EXPR_MAX] = {0}, retry_layout[XTX_EXPR_MAX] = {0};
    p.paired = can_pair_products();
    if (!codes) for (int j = 0; j < nd; j++) {
        if (!p.gather[j] || !d[j].S || !d[j].validated) continue;
        const sctx *terms = xtx_mapped_terms(d[j].S,&base[j].active);
        if (!terms) continue;
        column_panel(&p,base+j,terms);
        retry_layout[j] = base[j];
        if (p.paired) partition_intercept(base+j,terms,threads);
        if (base[j].first) {
            row_panel *r = retry_layout+j;
            r->columns = xtx_alloc(r->active,sizeof(row_column));
            memcpy(r->columns,base[j].columns,r->active*sizeof(row_column));
            for (int i = 0; i < r->active; i++) r->columns[i].full = 0;
        }
    }
    row_budget budget = {.weights=XTX_RED_MAX_BYTES,.metadata=XTX_RED_MAX_BYTES};
    for (int k = 0; k < nr; k++) {
        int status = route_product(&p,k,base,retry_layout,&budget,threads,use_dense);
        if (status != XTX_ROW_OK) return status;
    }
    if (budget.complete == nr) return XTX_ROW_OK;
    xtx_len len = p.offset[nr];
    /* Partition by row. A large expression buffer need not serialize a
       short input. Only gathered rows need private copies of the design. */
    double scratch = budget.logical;
    for (int j = 0; j < nd; j++) if (p.gather[j]) scratch += (double)d[j].p*block;
    int T = xtx_reduce_threads(threads,n,(double)n*(nodes+floor(budget.logical/G)+width),2.0*scratch);
    if ((size_t)T > SIZE_MAX/sizeof(row_panel)/nd ||
        (p.partitions && (size_t)T > SIZE_MAX/sizeof(int)/block)) return XTX_ROW_DECLINED;
    for (partition *q = p.partitions; q; q = q->next)
        for (encoding *e = q->maps; e; e = e->next)
            e->indices = xtx_alloc((size_t)T*block,sizeof(int));
    row_panel *panels = xtx_alloc((size_t)T*nd,sizeof(row_panel));
    memset(panels,0,(size_t)T*nd*sizeof(row_panel));
    long double **part = xtx_alloc(T,sizeof(long double *));
    row_worker *workers = xtx_alloc(T,sizeof(row_worker));
    for (int t = 0; t < T; t++) {
        part[t] = xtx_alloc(len ? len : 1,sizeof(long double));
        memset(part[t],0,len*sizeof(long double));
        workers[t] = (row_worker){.panels=panels+(size_t)t*nd,.part=part[t]};
        for (int j = 0; j < nd; j++) if (p.gather[j]) {
            row_panel *x = panels+(size_t)t*nd+j;
            *x = base[j];
            if (x->columns) {
                if (t || x->first) {
                    x->columns = xtx_alloc(x->active,sizeof(row_column));
                    memcpy(x->columns,base[j].columns,x->active*sizeof(row_column));
                }
                for (int i = 0; i < x->active; i++) {
                    row_column *c = x->columns+i;
                    if (c->levels) c->index = c->levels->indices+(size_t)t*block;
                }
                if (!p.unpack[j]) continue;
            }
            x->terms = t ? panels[j].terms : d[j].entries;
            if (!x->terms && d[j].S) x->terms = xtx_rows_new(d[j].S,d[j].order,NAN);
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
        if (replay) for (int k = 0; k < nr; k++) if (wide[k] && p.route[k] != DENSE_SCORE) {
            xtx_len cells = (p.offset[k+1]-p.offset[k])/2;
            if ((size_t)cells > SIZE_MAX/sizeof(xtx_residual)/T) return XTX_ROW_DECLINED;
            size_t count = (size_t)cells*T;
            p.low[k] = xtx_alloc(count,sizeof(xtx_residual));
            memset(p.low[k],0,count*sizeof(xtx_residual));
        }
        if (replay) for (int t = 0; t < T; t++) {
            /* Restore row order for intercepts. Grouping extreme values
               by level can erase a unit even in extended precision. */
            row_panel *local = workers[t].panels;
            for (int j = 0; j < nd; j++) if (local[j].first) {
                local[j].first = 0;
                for (int i = 0; i < local[j].active; i++) local[j].columns[i].full = 0;
            }
            for (int k = 0; k < nr; k++) if (wide[k]) {
                xtx_len length = p.offset[k+1]-p.offset[k];
                memset(part[t]+p.offset[k],0,length*sizeof(long double));
                workers[t].retry[k] = 1;
            }
        }
        row_batch batch = {&p,workers,block,replay};
        xtx_reduce_batches(n,T,1,block,nodes+width+budget.logical/G,accumulate_rows,&batch);
        int again = 0;
        for (int t = 0; t < T; t++) {
            if (!workers[t].status) return XTX_ROW_DECLINED;
            if (workers[t].status < 0) {
                if (replay) return XTX_ROW_DECLINED;
                for (int k = 0; k < nr; k++) wide[k] |= workers[t].retry[k];
                again = 1;
            }
        }
        if (!again) break;
    }
    for (int k = 0; k < nr; k++) {
        int a = results[XTX_RESULT_WORDS*k+1], b = results[XTX_RESULT_WORDS*k+2];
        if (p.weights[k]) {
            int status = dense_reduction(d+a,p.weights[k],threads,out[k]);
            if (status != XTX_ROW_OK) return status;
            continue;
        }
        xtx_len size = (p.offset[k+1]-p.offset[k])/2;
        if (!size) continue;
        row_totals totals = {T,p.offset[k],size,part,p.paired && !wide[k],p.low[k]};
        if (a >= 0 && p.route[k] == MAPPED) {
            row_column one = {0};
            row_panel unit = {.columns=&one,.active=1};
            size = (xtx_len)d[a].p*(b < 0 ? 1 : d[b].p);
            if (b >= 0) xtx_zero(out[k],size);
            const row_panel *layout = wide[k] ? retry_layout : base;
            scatter_moments(layout+a,b < 0 ? &unit : layout+b,d[a].p,&totals,out[k],p.slots[wide[k]][k]);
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
                    for (int l = 0; l < c->levels->width; l++) {
                        int i = c->col+l;
                        out[k][i+i*cols] = out[k][i < h ? i+h*cols : h+i*cols];
                    }
                }
            }
            for (int g = 0; g < G; g++) xtx_mirror_upper(out[k]+g*cols*cols,cols);
        }
        if (!xtx_core_all_finite(out[k],size)) {
            if (a < 0 || b < 0 || codes) return XTX_ROW_DECLINED;
            /* A finite sum can overflow when rounded to double. NaN
               signals failed accumulation, never a completed product. */
            for (xtx_len i = 0; i < size; i++) if (isnan(out[k][i])) return XTX_ROW_DECLINED;
            return XTX_ROW_OVERFLOW;
        }
    }
    return XTX_ROW_OK;
}

/* Supplied and computed weights share the same range screen and retry.
   Replay only this contraction so other results retain their row order. */
static int dense_reduction(const xtx_row_design *d, const double *w, int threads, double *out)
{
    void *mark = xtx_mark();
    int done = xtx_tile_gram(d,w,threads,out);
    if (done) check_product(d,d,w,out,NULL,NULL);
    xtx_release(mark);
    if (!done) return XTX_ROW_DECLINED;
    if (xtx_core_all_finite(out,(xtx_len)d->p*d->p)) return XTX_ROW_OK;
    xtx_row_input weights = {w,NULL,d->n};
    int input[] = {XTX_EXPR_INPUT,0,-1}, product[] = {0,0,0,0};
    mark = xtx_mark();
    int status = reduce_rows(1,d,1,&weights,1,input,1,product,&out,threads,NULL,1,0);
    xtx_release(mark);
    return status;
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
    int status = reduce_rows(nd,d,nc,columns,nodes,ops,nr,results,out,threads,codes,G,1);
    /* Only a complete single product can be returned with infinite cells. */
    return nr > 1 && status == XTX_ROW_OVERFLOW ? XTX_ROW_DECLINED : status;
}
