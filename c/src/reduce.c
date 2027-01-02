/* Local execution of ordinary primitives and compiled row programs.
   The tile callbacks and dense weighted kernel live in tiles.c. */
#include "xtx_core.h"
#include "xtx_arithmetic.h"
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static double stable_expit(double x)
{
    /* At x <= -p, exp(x) < 2^-p for p bits of precision. The
       denominator in exp(x)/(1+exp(x)) rounds to one. This also
       avoids overflow and a sign-dependent branch near the origin. */
    if (x <= -DBL_MANT_DIG) return exp(x);
    return 1.0 / (1.0 + exp(-x));
}


/* Encodings on the same axis enumerate levels in the same order.
   The natural order may omit its first level. Other maps must agree
   everywhere to share an axis. Identity is local to this binding. */
typedef struct encoding {
    const void *axis;
    const int *map;
    int domain, width, shift;
    int *indices;
    struct encoding *next;
} encoding;

/* Two sparse views of an exact sign change. Projection visits columns
   of one level in order. Reduction visits levels of one column. Signed
   one-based positions keep zero out of the nonzero lists. */
typedef struct {
    const double *data;
    int levels, width;
    const int *rows, *cols;
} sign_table;

static int *sign_view(const double *x, int n, int p, xtx_len di, xtx_len dj, int nnz, int square)
{
    int *v = xtx_alloc((size_t)n+1+nnz,sizeof(int));
    int k = v[0] = n+1;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < p; j++) {
            double a = x[di*i+dj*j];
            if (a != 0) v[k++] = square || a > 0 ? j+1 : -1-j;
        }
        v[i+1] = k;
    }
    return v;
}

static const sign_table *signed_levels(const sterm *t, double *budget, int diagonal)
{
    const double *x = t->cm[0];
    int n = t->nrc[0], p = t->kc;
    xtx_len count = 0;
    for (xtx_len j = 0; j < (xtx_len)n*p; j++) {
        if (x[j] == 0) continue;
        if (fabs(x[j]) != 1.) return NULL;
        count++;
    }
    double bytes = (2.*count+n+p+2)*sizeof(int)+sizeof(sign_table);
    if (bytes > *budget) return NULL;
    *budget -= bytes;
    sign_table *s = xtx_alloc(1,sizeof(*s));
    /* A diagonal uses the support of each column with both signs
       squared to +1. Keep the original table for exact row replay. */
    *s = (sign_table){x,n,p,sign_view(x,n,p,1,n,(int)count,0),
                            sign_view(x,p,n,n,1,(int)count,diagonal)};
    return s;
}

typedef struct partition {
    xtx_partition rows;
    const sterm *crossed;  /* ordered indicator components, instead of a code buffer */
    encoding *maps;
    struct partition *next;
    unsigned char design[XTX_EXPR_MAX];
} partition;

/* The plan is independent of tile size, matrix storage and result count.
   One immutable dependency closure feeds every worker. */
typedef struct {
    int nd, nc, nodes, threads, status, propagate, diagonal, groups_checked;
    long double error_scale;
    double sign_bytes;
    const xtx_row_design *design;
    const xtx_row_input *columns;
    const int *ops, *results;
    xtx_partition by;
    double **out;
    xtx_row_selection use;
    partition *partitions;
    xtx_layouts *layouts;
    unsigned char unpack[XTX_EXPR_MAX], zero[XTX_EXPR_MAX];
    enum { COMPLETE, COPY_ROWS, DENSE_SCORE, MAPPED, GENERAL, STRIPED } route[XTX_EXPR_MAX];
    double *weights[XTX_EXPR_MAX];
    xtx_len width[XTX_EXPR_MAX]; /* output cells per group, independent of compact scratch */
    xtx_len offset[XTX_EXPR_MAX+1];
    const xtx_len *slots[XTX_EXPR_MAX];
} row_pass;

/* A mapped term selects one level per row. The encoding determines
   its coefficient positions and signs. An indicator has unit value.
   A product of variables has its values for the current rows alone, in
   `local`. Its `value` is then only an identity (see column_values()). */
typedef struct {
    /* A level either varies inside a group or is fixed by its key.
       Both use the original indices for prediction. Only the varying
       map contributes a dimension to the reduction. */
    const encoding *levels, *fixed;
    const sign_table *signs;
    int col, *index;
    int full;   /* include the omitted level only for this consumer */
    int step;   /* between the coefficients of successive levels */
    const double *value, *local;
} row_column;

static inline const double *column_values(const row_column *c, xtx_len first)
{
    return c->local ? c->local : c->value ? c->value+first : NULL;
}

/* The numeric part of a term, shared by the terms with the same one. */
typedef struct {
    const sterm *term;
    int at;     /* its first column in the buffer of the panel */
} shared_product;

typedef struct {
    row_column *columns;
    int active, intercept, first;  /* first term needed for products */
    int score_width;
    double support;  /* largest mean support of a signed column, zero for plain maps */
    const shared_product *products;
    int nproducts, width;  /* width: columns of `local` */
    double *local;
    const xtx_rows *terms;
    xtx_jwork *composite;
    int *index, *count;
    double *value;
} row_panel;

enum { EXPR_VALUES = (64 * 1024) / sizeof(double) };

/* Column positions in a crossed term depend on all maps and strides.
   Only identical positions can share a decoder and diagonal moments.
   The numeric slope is separate and may differ between consumers. */
static int same_crossing(const sterm *a, const sterm *b, xtx_len n)
{
    if (!a || a->nf != b->nf) return 0;
    for (int f = 0; f < a->nf; f++) {
        if (!xtx_same_partition(xtx_membership(a,f,n),xtx_membership(b,f,n)) ||
            a->fnc[f] != b->fnc[f]) return 0;
        if (a->cmap[f] != b->cmap[f] &&
            memcmp(a->cmap[f],b->cmap[f],(size_t)a->nrc[f]*sizeof(int))) return 0;
    }
    return 1;
}

static const encoding *bind_encoding(row_pass *p, const sterm *t, xtx_len n, int design)
{
    int crossed = t->nf > 1;
    xtx_partition rows = crossed ? (xtx_partition){.n=n} : xtx_membership(t,0,n);
    partition *q = p->partitions;
    while (q && !(crossed ? same_crossing(q->crossed,t,n) : xtx_same_partition(q->rows,rows)))
        q = q->next;
    if (!q) {
        q = xtx_alloc(1,sizeof(*q));
        *q = (partition){.rows=rows,.next=p->partitions};
        if (crossed) {
            q->crossed = t;
            q->maps = xtx_alloc(1,sizeof(encoding));
            *q->maps = (encoding){.axis=q,.width=t->kc,.shift=-1};
        }
        p->partitions = q;
    }
    q->design[design] = 1;
    if (crossed) return q->maps;
    const int *map = t->cmap[0];
    int width = map ? t->kc : rows.domain;
    int shift = rows.domain-width;
    if (map && (unsigned)shift <= 1) {
        for (int i = 0; i < rows.domain; i++) if (map[i] != i-shift) {
            shift = -1;
            break;
        }
    } else if (map) shift = -1;
    for (encoding *e = q->maps; e; e = e->next)
        if (e->width == width && (e->map == map || (shift >= 0 && e->shift == shift) ||
            (map && e->map && !memcmp(e->map,map,(size_t)rows.domain*sizeof(int))))) return e;
    encoding *e = xtx_alloc(1,sizeof(*e));
    const void *axis = shift >= 0 ? (const void *)q : e;
    *e = (encoding){axis,map,rows.domain,width,shift,NULL,q->maps};
    return q->maps = e;
}

static inline int level_index(const encoding *e, int level)
{
    return e->map ? e->map[level] : level;
}

static int same_product(const sterm *a, const sterm *b)
{
    if (a->nn != b->nn) return 0;
    for (int c = 0; c < a->nn; c++)
        if (a->num[c] != b->num[c] || a->nnc[c] != b->nnc[c]) return 0;
    return 1;
}

static int column_panel(row_pass *p, row_panel *x, const sctx *design, int id, int block)
{
    x->intercept = -1;
    x->columns = xtx_alloc(x->active,sizeof(row_column));
    /* Check the whole encoding before publishing any shared membership.
       Never build a level expansion larger than the row domain. */
    double allowance = XTX_RED_MAX_BYTES/p->nd, budget = allowance;
    int width = 0;
    row_column *c = x->columns;
    for (int j = 0; j < design->nt; j++) {
        const sterm *t = design->t+j;
        int size = t->count;
        const sign_table *table = NULL;
        if (t->nf && !t->cmap[0]) {
            size = t->nrc[0];
            if (size > design->n || !(table = signed_levels(t,&budget,p->diagonal))) return 0;
            double average = (table->cols[t->kc]-table->cols[0])/(double)t->kc;
            if (xtx_same_partition(p->by,xtx_membership(t,0,design->n))) average = 1;
            x->support = fmax(x->support,fmax(average,1));
        }
        if (size > (INT_MAX-width)/(t->nf ? t->ns : 1)) return 0;
        width += size*(t->nf ? t->ns : 1);
        for (int u = 0; u < t->ns; u++) c++->signs = table;
    }
    p->sign_bytes += allowance-budget;
    shared_product *products = xtx_alloc(design->nt,sizeof(*products));
    int count = 0, *shared = xtx_alloc(design->nt,sizeof(int));
    for (int j = 0; j < design->nt; j++) {
        const sterm *t = design->t+j;
        shared[j] = -1;
        if (t->nn < 2) continue;
        int k = 0;
        while (k < count && !same_product(products[k].term,t)) k++;
        if (k == count) {
            products[count++] = (shared_product){t,x->width};
            x->width += t->ns;
        }
        shared[j] = products[k].at;
    }
    x->products = products;
    x->nproducts = count;
    if (count) x->local = xtx_alloc((size_t)x->width*block,sizeof(double));
    c = x->columns;
    for (int j = 0; j < design->nt; j++) {
        const sterm *t = design->t+j;
        if (!t->nn && !t->nf) x->intercept = t->off;
        const encoding *levels = t->nf ? bind_encoding(p,t,design->n,id) : NULL;
        const encoding *fixed = NULL;
        if (t->nf == 1 && xtx_same_partition(p->by,xtx_membership(t,0,design->n))) {
            /* Every row in group g selects map[g], or no column. The
               accumulator can ignore this axis and scatter it once. */
            fixed = levels;
            levels = NULL;
        }
        x->score_width += t->ns*(levels ? levels->width : 1);
        const sign_table *table = c->signs;
        for (int u = 0; u < t->ns; u++) {
            const double *local = shared[j] < 0 ? NULL : x->local+(size_t)(shared[j]+u)*block;
            *c++ = (row_column){.levels=levels,.fixed=fixed,.signs=table,.col=t->off+num_offset(t,u),
                                .step=t->nf ? t->fstride[0] : 1,.local=local,
                                .value=local ? local : t->nn ? t->num[0]+design->n*u : NULL};
        }
    }
    return 1;
}

static int decode_levels(const partition *q, xtx_len at, int m, size_t start)
{
    xtx_partition rows = q->rows;
    const encoding *only = q->maps;
    if (q->crossed) {
        /* Compute output offsets directly in this worker's panel. No
           table over the Cartesian domain or per-observation joint key.
           Check every code even if an earlier map omitted this row. */
        const sterm *t = q->crossed;
        int *index = only->indices+start, stride = 1;
        for (int f = 0; f < t->nf; stride *= t->fnc[f++]) {
            xtx_partition axis = xtx_membership(t,f,rows.n);
            const int *map = t->cmap[f];
            for (int i = 0; i < m; i++) {
                unsigned level = xtx_group_at(axis,at+i);
                if (level >= (unsigned)axis.domain) return 0;
                int j = map[level], base = f ? index[i] : 0;
                if (j >= t->fnc[f]) return 0;
                index[i] = j < 0 || base < 0 ? -1 : base+j*stride;
            }
        }
        return 1;
    }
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
            int idx = level_index(e,(int)level);
            if (idx >= e->width) return 0;
            e->indices[start+i] = idx < 0 ? -1 : idx;
        }
    }
    return 1;
}

/* The intercept is the sum of the indicators including the omitted
   level. Trade its slot for that level in one factor. Predictions
   still read the original coefficients in their original order.
   The sum and its absolute scale travel together, even for margins. */
static void partition_intercept(row_panel *x, const sctx *q, int threads, int groups)
{
    if (x->intercept != 0 || x->columns[0].col != 0 || x->columns[0].levels || x->columns[0].value) return;
    /* Bound the cost of summing level margins across a Gram by a
       row scan. Use only this design and the requested thread budget
       so that selecting other results cannot change the choice. */
    int workers = xtx_worker_count(threads,q->n);
    for (int k = 1; k < x->active; k++) {
        row_column *f = x->columns+k;
        if (f->levels && !f->value && f->levels->shift == 1 &&
            (double)f->levels->domain*q->p*workers*groups <= q->n) {
            x->first = f->full = 1;
            break;
        }
    }
}

static inline int cell_width(const row_column *a)
{
    return a->levels ? a->levels->width + a->full : 1;
}

/* One bucket per level on a shared axis, otherwise one per pair.
   Signs and omitted levels remain specific to each output. */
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
        if (a == b && a->levels && !a->signs && !a->full && !a->value && x->intercept >= 0) continue;
        m->diagonal = a->levels && b->levels && a->levels->axis == b->levels->axis;
        if (m->diagonal) {
            /* Use the wider decoder when one map omits the reference.
               Keep that bucket for other consumers of the same sum. */
            m->factor = a->levels->width >= b->levels->width ? a->levels : b->levels;
            m->full = a->full && b->full;
            m->size = m->factor->width + m->full;
        } else {
            m->factor = !b->levels ? a->levels : !a->levels ? b->levels : NULL;
            m->full = a->full || b->full;
            m->size = (xtx_len)cell_width(a)*cell_width(b);
        }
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
    xtx_len offset, width;
} moment_slot;

/* Cache only offsets for an ordered pair with demonstrable sharing.
   A compiled function keeps at most one immutable entry per pair. A new
   binding with a different structure takes the normal layout path. */
typedef struct xtx_moment_layout {
    struct xtx_moment_layout *next;
    int a, b;
    xtx_len plain, used;
    double charge;
    size_t words;
    xtx_len data[];   /* structural key, then optional signed offsets */
} moment_layout_entry;

void xtx_free_layouts(xtx_layouts *layouts)
{
    while (layouts->first) {
        moment_layout_entry *entry = layouts->first;
        layouts->first = entry->next;
        free(entry);
    }
    layouts->bytes = 0;
}

/* next_moment depends on column order and width, omitted levels, and
   equality of level axes and numeric columns. bind_encoding establishes
   partition and map identity afresh. Number these equivalence classes
   locally. No pointer, row value or unverified hash survives the call. */
static size_t shape_words(const row_panel *x)
{
    return 3 + 4*(size_t)x->active;
}

static xtx_len *panel_key(xtx_len *key, xtx_keyset *ids, const row_panel *x)
{
    *key++ = x->active;
    *key++ = x->first;
    *key++ = x->intercept >= 0;
    for (int i = 0; i < x->active; i++) {
        const row_column *c = x->columns+i;
        const encoding *e = c->levels;
        uintptr_t axis = e ? (uintptr_t)e->axis : 0, value = (uintptr_t)c->value;
        *key++ = c->full + 2*(c->signs != NULL);
        *key++ = e ? e->width : 0;
        *key++ = e ? 1+xtx_keyset_id(ids,&axis,1) : 0;
        *key++ = c->value ? 1+xtx_keyset_id(ids,&value,1) : 0;
    }
    return key;
}

/* Optional scratch is released immediately even on hosts whose arena
   lasts for the whole call. Allocation failure is an ordinary miss. */
static xtx_len *shape_key(const row_panel *x, const row_panel *y, size_t words, double available)
{
    size_t count = 2*((size_t)x->active+(x == y ? 0 : (size_t)y->active));
    if (available < (double)words*sizeof(xtx_len) || count > INT_MAX) return NULL;
    size_t cap = xtx_key_capacity(count);
    double bytes = (double)cap*sizeof(int)+count*(double)sizeof(uintptr_t)+
                   (words+count+1)*(double)sizeof(xtx_len);
    if (bytes > available) return NULL;
    xtx_keyset ids = {.mask=cap-1,.slot=calloc(cap,sizeof(int)),
        .keys=malloc(count*sizeof(uintptr_t)),.start=calloc(count+1,sizeof(xtx_len))};
    xtx_len *key = ids.slot && ids.keys && ids.start ? malloc(words*sizeof(*key)) : NULL;
    if (key) {
        xtx_len *next = panel_key(key,&ids,x);
        if (x != y) panel_key(next,&ids,y);
    }
    free(ids.slot);
    free(ids.keys);
    free(ids.start);
    return key;
}

static xtx_len moment_layout(const row_panel *base, int a, int b, const xtx_len **slots,
                             double *budget, xtx_len capacity, xtx_layouts *layouts)
{
    const row_panel *x = base+a, *y = base+b;
    size_t words = shape_words(x)+(x == y ? 0 : shape_words(y));
    if (layouts) {
        for (const moment_layout_entry *e = layouts->first; e; e = e->next) {
            if (e->a != a || e->b != b) continue;
            layouts = NULL;
            /* A hit still pays the original metadata and cell budgets. */
            if (e->words != words || e->plain > capacity || e->charge > *budget) break;
            xtx_len *key = shape_key(x,y,words,*budget);
            int same = key && !memcmp(e->data,key,words*sizeof(*key));
            free(key);
            if (!same) break;
            *budget -= e->charge;
            if (e->used != e->plain) *slots = e->data+words;
            return e->used;
        }
    }
    moment m = first_moment(x,y,NULL);
    xtx_len entries = 0, vectors = 0, saved = 0;
    while (next_moment(&m,x,y)) {
        entries++;
        if (m.factor) vectors++;
        if (m.diagonal && m.a != m.b)
            saved += (xtx_len)cell_width(m.a)*cell_width(m.b)-m.size;
    }
    /* Bound metadata by the storage removed from one worker. In a
       numeric or non-overlapping product no table is needed. */
    /* The key set uses at most four hash slots per key. */
    double bytes = entries*(double)sizeof(xtx_len) +
                   vectors*(double)(sizeof(moment_slot)+4*sizeof(int)+sizeof(xtx_len)+3*sizeof(uintptr_t)) +
                   sizeof(xtx_len)+sizeof(uintptr_t);
    if (m.next > capacity || !vectors || bytes > *budget || bytes > (double)saved*sizeof(xtx_dot)) return m.next;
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
            /* An axis is either one exact map, or a natural partition
               and its nonreference suffix. The wider range contains
               the narrower one. No other encoding shares this axis. */
            uintptr_t key[] = {(uintptr_t)m.factor->axis, (uintptr_t)u, (uintptr_t)v};
            int seen = keys.n;
            int id = xtx_keyset_id(&keys,key,3);
            moment_slot *slot = table+id;
            if (id < seen && slot->width >= m.size)
                pos = -1-(slot->offset+slot->width-m.size);
            else *slot = (moment_slot){used,m.size};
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
    /* Publish only after all fallible scratch work. A missed allocation
       changes the cost of the next call only. */
    if (layouts) {
        size_t count = used == m.next ? 0 : (size_t)entries;
        if (words > (SIZE_MAX-sizeof(moment_layout_entry))/sizeof(xtx_len)-count) return used;
        size_t keep = sizeof(moment_layout_entry)+(words+count)*sizeof(xtx_len);
        if (keep <= (double)saved*sizeof(xtx_dot) && keep <= XTX_RED_MAX_BYTES-layouts->bytes) {
            xtx_len *key = shape_key(x,y,words,*budget-keep);
            moment_layout_entry *e = key ? malloc(keep) : NULL;
            if (e) {
                *e = (moment_layout_entry){layouts->first,a,b,m.next,used,bytes,words};
                memcpy(e->data,key,words*sizeof(xtx_len));
                if (count) memcpy(e->data+words,*slots,count*sizeof(xtx_len));
                layouts->first = e;
                layouts->bytes += keep;
            }
            free(key);
        }
    }
    return used;
}

typedef struct {
    row_panel *panels;
    xtx_dot *part;
    int valid;
} row_worker;

typedef struct {
    int count;
    row_worker *workers;
    xtx_len offset;
    long double error_scale;
} row_totals;

/* A margin merges the same unrounded cells as its constituent levels.
   A doubtful result is marked for one direct, exact evaluation. */
static double merge_cells(const row_totals *r, xtx_len pos, xtx_len count)
{
    if (count == 1 && r->count == 1)
        return xtx_dot_value(r->workers->part+r->offset+pos,r->error_scale);
    xtx_dot sum = {0};
    for (xtx_len i = 0; i < count; i++)
        for (int t = 0; t < r->count; t++)
            xtx_dot_merge(&sum,r->workers[t].part+r->offset+pos+i);
    return xtx_dot_value(&sum,r->error_scale);
}

/* Structural zeros are already final. Store each computed cell and its
   transpose together. A doubtful cell needs only one upper-triangle
   mark for the existing exact replay, which mirrors after repair. */
static inline int scatter(double *out, xtx_len width, int symmetric, int row, int col, double v)
{
    int valid = isfinite(v);
    if (symmetric && row != col) {
        if (row > col) { int tmp = row; row = col; col = tmp; }
        if (valid) out[col+width*row] = v;
    }
    out[row+width*col] = v;
    return valid;
}

/* One output gathers a signed set of level buckets. A map selects
   one bucket, a margin a contiguous range, and a contrast a sparse
   column. Within a fixed group a contrast is just a scalar sign. */
typedef struct {
    int out, length, first;
    const int *list;
} support;

static support select_levels(const moment *m, const row_column *a, int j, int group)
{
    const sign_table *s = a->signs;
    if (s) {
        if (a->fixed) {
            int sign = (int)s->data[group+(xtx_len)j*s->levels];
            return (support){a->col+j*a->step,sign != 0,sign,NULL};
        }
        return (support){a->col+j*a->step,s->cols[j+1]-s->cols[j],0,s->cols+s->cols[j]};
    }
    if (a->fixed) {
        int k = level_index(a->fixed,group);
        if (k >= a->fixed->width) xtx_error("Invalid level map.");
        return (support){a->col+(k >= 0 ? k : 0)*a->step,k >= 0,1,NULL};
    }
    if (a->full && !j) return (support){0,cell_width(a),1,NULL};
    /* A reduced map starts at the second bucket of a full axis.
       A margin already occupies its first position when a->full. */
    int skip = m->diagonal && m->size > cell_width(a);
    return (support){a->col+(j-a->full)*a->step,1,j+1+skip,NULL};
}

static inline int level_at(support a, int i)
{
    return a.list ? a.list[i] : a.first+i;
}

static void add_signed(xtx_dot *sum, const row_totals *r, xtx_len pos, int negative)
{
    for (int t = 0; t < r->count; t++) {
        xtx_dot term = r->workers[t].part[r->offset+pos];
        if (negative) { term.sum = -term.sum; term.error = -term.error; }
        xtx_dot_merge(sum,&term);
    }
}

/* With common membership the supports intersect. Otherwise every
   pair of levels is possible. Each row contributes at most once. */
static double gather_levels(const row_totals *r, const moment *m, support a, support b)
{
    xtx_dot sum = {0};
    if (m->diagonal) {
        for (int i = 0, j = 0; i < a.length && j < b.length;) {
            int x = level_at(a,i), y = level_at(b,j);
            if (abs(x) == abs(y))
                add_signed(&sum,r,m->offset+abs(x)-1,(x < 0) != (y < 0));
            i += abs(x) <= abs(y);
            j += abs(y) <= abs(x);
        }
    } else {
        xtx_len width = cell_width(m->a);
        for (int j = 0; j < b.length; j++) {
            int y = level_at(b,j);
            for (int i = 0; i < a.length; i++) {
                int x = level_at(a,i);
                add_signed(&sum,r,m->offset+abs(x)-1+width*(abs(y)-1),(x < 0) != (y < 0));
            }
        }
    }
    return xtx_dot_value(&sum,r->error_scale);
}

static int scatter_moments(const row_panel *x, const row_panel *y, int width,
                            const row_totals *totals, double *out, const xtx_len *slots, int group)
{
    int valid = 1;
    moment m = first_moment(x,y,slots);
    while (next_moment(&m,x,y)) {
        const row_column *a = m.a, *b = m.b;
        if (m.diagonal && !a->signs && !b->signs) {
            /* Only the same level can be active on both sides. Each
               side omits at most the first bucket of this axis. */
            if (m.full) valid &= scatter(out,width,x == y,0,0,merge_cells(totals,m.offset,m.size));
            for (int k = 0; k < m.size; k++) {
                int i = k-(int)(m.size-a->levels->width);
                int j = k-(int)(m.size-b->levels->width);
                double z = merge_cells(totals,m.offset+k,1);
                int row = a->col+i*a->step, col = b->col+j*b->step;
                if (i >= 0 && j >= 0) valid &= scatter(out,width,x == y,row,col,z);
                if (a->full && j >= 0) valid &= scatter(out,width,x == y,0,col,z);
                if (b->full && i >= 0 && a != b) valid &= scatter(out,width,x == y,row,0,z);
            }
            continue;
        }
        int rows = a->signs ? a->signs->width : cell_width(a);
        int cols = b->signs ? b->signs->width : cell_width(b);
        for (int j = 0; j < cols; j++) {
            support right = select_levels(&m,b,j,group);
            for (int i = 0; i < rows && (a != b || i <= j); i++) {
                support left = select_levels(&m,a,i,group);
                valid &= scatter(out,width,x == y,left.out,right.out,gather_levels(totals,&m,left,right));
            }
        }
    }
    return valid;
}

/* A grouping replicates the same compact layout in each group.
   load_rows checks all codes, including the optional zero sentinel. */
static inline void add_cell(xtx_dot *dst, xtx_len k, const double *w, const double *u,
                            const double *v, int i, xtx_partition by, xtx_len row, xtx_len stride, int count)
{
    if (by.codes) {
        if (by.omit_zero && !by.codes[row]) return;
        k += stride*xtx_group_at(by,row);
    }
    if (count) dst[k].sum += 1.;
    else xtx_dot_input(dst+k,w,u,v,i);
}

/* Accelerate the explicit fma() residual where the CPU supports it.
   Both variants use the same dot product and the same reduction tree.
   No automatic contraction of the compensation steps is permitted. */
#if defined(__x86_64__) && defined(__GLIBC__) && defined(__GNUC__) && __GNUC__ >= 8
#define XTX_FMA_DISPATCH __attribute__((target_clones("fma","default")))
#else
#define XTX_FMA_DISPATCH
#endif

enum { LANES = 4 };

/* Keep high sums, corrections and bounds contiguous across independent
   lanes. Inline with known arity to avoid shuffling structs or branching
   on absent factors in the vector loop. */
#if defined(__GNUC__)
__attribute__((always_inline))
#endif
static inline void dot_lanes(xtx_dot *dst, const double *a, const double *b,
                             const double *c, ptrdiff_t n)
{
    double hi[LANES] = {0}, lo[LANES] = {0}, risk[LANES] = {0};
    ptrdiff_t i = 0;
    for (; n-i >= LANES; i += LANES) {
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd
#endif
        for (int k = 0; k < LANES; k++) {
            xtx_dot s = {hi[k],lo[k],risk[k]};
            xtx_dot_input(&s,a,b,c,i+k);
            hi[k] = s.sum;
            lo[k] = s.error;
            risk[k] = s.risk;
        }
    }
    for (int k = 0; k < LANES; k++) {
        xtx_dot s = {hi[k],lo[k],risk[k]};
        if (i+k < n) xtx_dot_input(&s,a,b,c,i+k);
        xtx_dot_merge(dst,&s);
    }
}

XTX_FMA_DISPATCH
static void xtx_dot_block(xtx_dot *dst, const double *a, const double *b,
                          const double *c, ptrdiff_t n)
{
    xtx_dot_operands(&a,&b,&c);
    if (c) dot_lanes(dst,a,b,c,n);
    else if (b) dot_lanes(dst,a,b,NULL,n);
    else if (a) dot_lanes(dst,a,NULL,NULL,n);
    else dot_lanes(dst,NULL,NULL,NULL,n);
}

/* Only validated direct columns of a mapped design reach this loop.
   Their first product cannot underflow or overflow. Accumulate a
   checked block in the same lane order as dot_lanes. The depth and
   underflow charges are derived in ARITHMETIC.md. */
#if defined(__GNUC__)
__attribute__((always_inline))
#endif
static inline void mapped_triple(xtx_dot *dst, const double *w, const double *x,
                                 const double *y, int m)
{
    double high[LANES] = {0}, magnitude[LANES] = {0};
    int i = 0;
    for (; m-i >= LANES; i += LANES) {
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd
#endif
        for (int k = 0; k < LANES; k++) {
            double z = xtx_rounded_product(xtx_rounded_product(x[i+k],y[i+k]),w[i+k]);
            high[k] += z;
            magnitude[k] += fabs(z);
        }
    }
    double sum = 0, total = 0;
    for (int k = 0; k < LANES; k++) {
        if (i+k < m) {
            double z = xtx_rounded_product(xtx_rounded_product(x[i+k],y[i+k]),w[i+k]);
            high[k] += z;
            magnitude[k] += fabs(z);
        }
        sum += high[k];
        total += magnitude[k];
    }
    /* Distinguish genuine zeros from products lost to underflow. */
    if (total == 0) {
        xtx_dot_block(dst,w,x,y,m);
        return;
    }
    int depth = (m+LANES-1)/LANES + LANES + 2;
    xtx_dot part = {sum,0,0.5*depth*total + m*(DBL_MIN/DBL_EPSILON)};
    xtx_dot_merge(dst,&part);
}

/* A unit moment receives at most one contribution per row per bucket.
   Up to 2^53 rows every subtotal is exact and both correction fields
   remain zero. Test the entire partition, never just the current panel. */
#if defined(__GNUC__)
__attribute__((always_inline))
#endif
static inline void mapped_updates(moment cell, xtx_dot *dst, const double *s,
                                  const double *u, const double *v, xtx_len first,
                                  int m, xtx_partition by, xtx_len stride, int count)
{
    const row_column *a = cell.a, *b = cell.b;
    if (cell.factor || (!a->levels && !b->levels)) {
        const int *index = NULL;
        if (cell.factor) index = cell.factor == a->levels ? a->index : b->index;
        for (int i = 0; i < m; i++) {
            int k = index ? index[i]+cell.full : 0;
            if (k >= 0) add_cell(dst,k,s,u,v,i,by,first+i,stride,count);
        }
    } else {
        xtx_len rows = cell_width(a);
        for (int i = 0; i < m; i++) {
            int l = a->index[i]+a->full, r = b->index[i]+b->full;
            if (l >= 0 && r >= 0) add_cell(dst,l+rows*r,s,u,v,i,by,first+i,stride,count);
        }
    }
}

XTX_FMA_DISPATCH
static void column_product(const row_panel *x, const row_panel *y,
                           const double *w, xtx_dot *sums, xtx_len first, int m,
                           const xtx_len *slots, xtx_partition by, xtx_len stride, int diagonal)
{
    moment cell = first_moment(x,y,slots);
    while (next_moment(&cell,x,y)) {
        if (cell.shared) continue;
        const row_column *a = cell.a, *b = cell.b;
        const double *u = column_values(a,first);
        const double *v = diagonal ? u : column_values(b,first);
        xtx_dot *dst = sums+cell.offset;
        int count = !w && !u && !v && by.n <= INT64_C(9007199254740992);
        if (!a->index && !b->index && !by.codes) {
            if (count) dst->sum += m;
            else if (x == y && w && u && v && !diagonal && !a->local && !b->local)
                mapped_triple(dst,w,u,v,m);
            else xtx_dot_block(dst,w,u,v,m);
            continue;
        }
        const double *s = w;
        xtx_dot_operands(&s,&u,&v);
        if (count)
            mapped_updates(cell,dst,NULL,NULL,NULL,first,m,by,stride,1);
        else
            mapped_updates(cell,dst,s,u,v,first,m,by,stride,0);
    }
}

static inline double signed_coefficient(const xtx_row_input *b, const row_column *c, int index)
{
    int k = c->col+(abs(index)-1)*c->step;
    double v = b->real ? b->real[k] : b->integer[k];
    return index < 0 ? -v : v;
}

/* A numeric operand of BLAS: a matrix, or columns packed by blocks. */
static int dense_operand(const xtx_row_design *d, int gram)
{
    return d->matrix || xtx_packed_design(d,gram);
}

/* Two operands for a BLAS product. With packing, the sums of a worker and
   its panel must fit the reduction budget. Wider results use strips. */
static int dense_pair(const xtx_row_design *a, const xtx_row_design *b)
{
    if (!dense_operand(a,a == b) || !dense_operand(b,a == b)) return 0;
    return (a->matrix && b->matrix) || 2.*a->p*b->p*sizeof(double) <= XTX_RED_MAX_BYTES;
}

/* Rows at .. at+m-1 of a numeric column, of which a matrix has all in
   place. Products are computed for at most COLUMN_ROWS rows, in buf. */
enum { COLUMN_ROWS = 1024 };

static xtx_len column_rows(const xtx_row_design *d, xtx_len at)
{
    xtx_len left = d->n-at;
    return d->matrix || left < COLUMN_ROWS ? left : COLUMN_ROWS;
}

static const double *dense_column(const xtx_row_design *d, int j, xtx_len at, xtx_len m, double *buf)
{
    if (d->matrix) return d->matrix+j*d->n+at;
    const sterm *t = d->S->t+xtx_term_at(d->S,j);
    return xtx_numeric_column(t,j-t->off,d->n,d->order,at,(int)m,buf);
}

static double exact_projection(const xtx_row_design *d, const row_column *columns, int terms,
                               const xtx_row_input *b, xtx_len first, int i)
{
    xtx_exact sum = {0};
    for (int t = 0; t < terms; t++) {
        const row_column *c = columns ? columns+t : NULL;
        int k = c && c->index ? c->index[i] : 0;
        if (k < 0) continue;
        double entry;
        const double *u = c ? column_values(c,first+i) : dense_column(d,t,first+i,1,&entry);
        if (c && c->local) u += i;
        if (c && c->signs) {
            const int *rows = c->signs->rows;
            for (int j = rows[k]; j < rows[k+1]; j++)
                xtx_exact_add(&sum,1,u ? *u : 1,signed_coefficient(b,c,rows[j]));
            continue;
        }
        int col = c ? c->col+k*c->step : t;
        double v = b->real ? b->real[col] : b->integer[col];
        xtx_exact_add(&sum,1,u ? *u : 1,v);
    }
    return xtx_exact_value(&sum);
}

/* A projection and a transpose product are both dot products. During
   the column scan accumulate the sum of absolute contributions in the
   expression buffer. The first-order dot error estimate is
   (terms+2)*epsilon times this sum. Repeat a row in exact arithmetic
   when that estimate threatens half the significand (relative error
   sqrt(epsilon)), or when products may have underflowed. This also
   catches a nonfinite partial sum from finite inputs. */
static void project_rows(const xtx_row_design *d, const row_panel *x, const xtx_row_input *b,
                         xtx_len first, int m, double *restrict z, double *restrict magnitude)
{
    int terms = x->columns ? x->active : d->p;
    /* A leading intercept seeds both sums without clearing two panels.
       Keep the original term order, including on an exact retry. */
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
        const double *u = c ? column_values(c,first) : d->matrix+t*d->n+first;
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
        } else if (c->signs) {
            const int *rows = c->signs->rows;
            for (int i = 0; i < m; i++) {
                int k = c->index[i];
                for (int j = rows[k]; j < rows[k+1]; j++) {
                    double v = signed_coefficient(b,c,rows[j]);
                    double term = u ? u[i]*v : v;
                    z[i] += term;
                    magnitude[i] += fabs(term);
                }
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
            k = col+k*c->step;
            double v = b->real ? b->real[k] : b->integer[k];
            double term = u ? u[i]*v : v;
            z[i] += term;
            magnitude[i] += fabs(term);
        }
    }
    int length = x->support ? d->p : terms;
    /* Screen a panel at once, then revisit only uncertain rows. */
    int retry = 0;
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd reduction(|:retry)
#endif
    for (int i = 0; i < m; i++)
        retry |= !xtx_projection_accepted(z[i],xtx_projection_bound(length,magnitude[i]));
    if (!retry) return;
    for (int i = 0; i < m; i++) {
        if (xtx_projection_accepted(z[i],xtx_projection_bound(length,magnitude[i]))) continue;
        z[i] = exact_projection(d,x->columns,terms,b,first,i);
    }
}

/* An included row with a value that is not finite. */
static int included_nonfinite(xtx_partition by, const double *x, xtx_len at, int m)
{
    if (xtx_core_all_finite(x,m)) return 0;
    if (!by.omit_zero) return 1;
    for (int i = 0; i < m; i++) if (by.codes[at+i] && !isfinite(x[i])) return 1;
    return 0;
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
        } else if (op == XTX_EXPR_ETA) {
            const row_panel *x = panels+a;
            const xtx_row_input *coef = p->columns+b;
            const xtx_row_design *d = p->design+a;
            if (p->zero[j]) {
                /* A zero starting vector cannot cancel. Borrowed dense
                   values still have to be checked, including 0 * NaN. */
                if (d->matrix && !d->validated) for (int k = 0; k < d->p; k++)
                    if (!xtx_core_all_finite(d->matrix+first+k*d->n,m)) return 0;
                xtx_zero(z,m);
                continue;
            }
            if (x->columns || d->matrix) {
                project_rows(d,x,coef,first,m,z,tmp+p->nodes*m);
            } else for (int i = 0; i < m; i++) {
                xtx_len start = (xtx_len)i*p->design[a].p;
                z[i] = xtx_project_entries(x->count[i],x->index+start,x->value+start,
                                           coef->real,coef->integer);
            }
        } else if (op == XTX_EXPR_INPUT) {
            const xtx_row_input *column = &p->columns[a];
            if (column->length == 1) {
                /* Broadcast to the current chunk. */
                double scalar = column->real ? *column->real :
                    *column->integer == INT_MIN ? NAN : (double)*column->integer;
                for (int i = 0; i < m; i++) z[i] = scalar;
            } else if (column->integer) {
                const int *src = column->integer + first;
                int bad = 0;
                for (int i = 0; i < m; i++) {
                    bad |= src[i] == INT_MIN;
                    z[i] = src[i] == INT_MIN ? NAN : (double)src[i];
                }
                if (!bad) continue;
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
        if (!p->propagate && !p->use.covered[j] && included_nonfinite(p->by,v[j],first,m)) return 0;
    }
    return 1;
}

/* A missing operand contributes one. The general row loop also
   evaluates a strip of a very large result or revisits uncertain
   cells. No second set of factor layouts or worker retries. */
enum strip_mode { STRIP_CHECKED, STRIP_EXACT, STRIP_HOST };

typedef struct {
    xtx_len first, end;
    enum strip_mode mode;
    xtx_dot *fast;
    xtx_exact *exact;
    const int *slot; /* number of marked cells before each position, including end */
} row_strip;

static inline int read_entries(const row_panel *x, xtx_len row, int force, xtx_len pos)
{
    return x->composite ? xtx_jwork_entries(x->composite,row,force,x->index+pos,x->value+pos)
                        : xtx_row_entries(x->terms,row,force,x->index+pos,x->value+pos);
}

static int row_product(const row_pass *p, const row_panel *panels, int k,
                        xtx_len at, int m, const double *weights, row_strip strip)
{
    const int *r = p->results+XTX_RESULT_WORDS*k;
    int a = r[1], b = r[2];
    const row_panel *x = a < 0 ? NULL : panels+a, *y = b < 0 ? NULL : panels+b;
    xtx_len width = x ? p->design[a].p : 1, cols = y ? p->design[b].p : 1;
    for (int i = 0; i < m; i++) {
        if (p->by.omit_zero && !p->by.codes[at+i]) continue;
        xtx_len g = p->by.codes ? xtx_group_at(p->by,at+i) : 0;
        xtx_len start = p->width[k]*g;
        if (start >= strip.end || start+p->width[k] <= strip.first) continue;
        xtx_len xi = i*width, yi = i*cols;
        int nx, ny;
        if (x && !x->count) {
            /* A mapped score or Gram repair needs just the current row. */
            xi = yi = 0;
            nx = read_entries(x,at+i,0,0);
            ny = y ? nx : 1;
            if (!xtx_core_all_finite(x->value,nx)) return 0;
        } else {
            nx = x ? x->count[i] : 1;
            ny = y ? y->count[i] : 1;
        }
        /* A missing or infinite operand also multiplies the implicit
           zeros on the other side. Expand just those sparse rows. */
        if (strip.mode == STRIP_HOST || (p->propagate && (!isfinite(weights[i]) ||
            (x && !xtx_core_all_finite(x->value+xi,nx)) ||
            (y && x != y && !xtx_core_all_finite(y->value+yi,ny))))) {
            if (x && nx < width) nx = read_entries(x,at+i,1,xi);
            if (x == y) ny = nx;
            else if (y && ny < cols) ny = read_entries(y,at+i,1,yi);
        }
        for (int j = 0; j < ny; j++) {
            xtx_len col = start + (y ? width*y->index[yi+j] : 0);
            xtx_len lo = col < strip.first ? strip.first : col;
            xtx_len hi = col+width > strip.end ? strip.end : col+width;
            if (lo >= hi) continue;
            /* Equal prefix counts mean no cell in this column needs replay. */
            if (strip.slot && strip.slot[lo-strip.first] == strip.slot[hi-strip.first]) continue;
            double v = y ? y->value[yi+j] : 1;
            for (int t = 0; t < nx; t++) {
                int row = x ? x->index[xi+t] : 0;
                if (x && a == b && strip.mode != STRIP_HOST && row > y->index[yi+j]) continue;
                xtx_len pos = col+row;
                if (pos < strip.first || pos >= strip.end) continue;
                double u = x ? x->value[xi+t] : 1;
                /* A diagonal contracts matching columns in a vector.
                   Keep the two original factors until the final sum. */
                if (p->diagonal) v = u;
                xtx_len cell = pos-strip.first;
                if (strip.fast) {
                    xtx_dot *s = strip.fast+cell;
                    if (!x) xtx_dot_term(s,weights[i]);
                    else if (!y && !p->diagonal) xtx_dot_pair(s,weights[i],u);
                    else if (p->ops[3*r[3]] == XTX_EXPR_ONE) xtx_dot_pair(s,u,v);
                    else xtx_dot_add(s,weights[i],u,v);
                } else if (strip.slot[cell] != strip.slot[cell+1]) {
                    if (strip.exact) xtx_exact_add(strip.exact+strip.slot[cell],weights[i],u,v);
                    else {
                        /* A finite input can itself overflow during
                           scaling. Replay every term of this exceptional
                           cell, including zeros and both orientations. */
                        double left = p->propagate == XTX_ROW_SCALE_LEFT ?
                            xtx_rounded_product(weights[i],u) : u;
                        double right = p->propagate == XTX_ROW_SCALE_LEFT ?
                            v : xtx_rounded_product(weights[i],v);
                        p->out[k][pos] += xtx_rounded_product(left,right);
                    }
                }
            }
        }
    }
    return 1;
}

/* Gather only when row entries are needed. Mapped and dense columns
   remain available for projections even in an exact pass. */
static void row_storage(row_panel *x, const xtx_row_design *d, int block)
{
    if (x->count) return;
    if (d->composite) x->composite = xtx_jwork_new(d->composite);
    else if (!x->terms) x->terms = d->entries ? d->entries : d->S ? xtx_rows_new(d->S,d->order,NAN) : NULL;
    /* With no panel the product reads one row on demand, after the
       column-based evaluator has regenerated the block of weights. */
    if (block) x->count = xtx_alloc(block,sizeof(int));
    else block = 1;
    x->index = xtx_alloc((size_t)d->p*block,sizeof(int));
    x->value = xtx_alloc((size_t)d->p*block,sizeof(double));
}

/* Check a contiguous slice before indexing any group table. Only a
   selected batch accepts zero as an excluded row. */
static int valid_groups(xtx_partition by, xtx_len at, xtx_len n)
{
    int ok = 1;
    for (xtx_len i = 0; i < n; i++)
        ok &= (xtx_group_at(by,at+i) < (unsigned)by.domain) |
              (by.omit_zero & (by.codes[at+i] == 0));
    return ok;
}

static int load_rows(const row_pass *p, row_panel *panels, xtx_len at, int m, int block,
                     size_t start, double *tmp, const double **v)
{
    int checked = p->groups_checked;
    for (const partition *q = p->partitions; q; q = q->next) {
        for (int j = 0; j < p->nd; j++) if (p->use.design[j] && q->design[j]) {
            if (!decode_levels(q,at,m,start)) return 0;
            checked |= xtx_same_partition(q->rows,p->by);
            break;
        }
    }
    for (int j = 0; j < p->nd; j++) if (p->use.design[j]) {
        const xtx_row_design *d = p->design+j;
        row_panel *x = panels+j;
        /* Finite variables can have an infinite product. The row loop
           then also multiplies it by the zeros that the maps skip. */
        for (int k = 0; x->columns && k < x->nproducts; k++) {
            const sterm *t = x->products[k].term;
            for (int u = 0; u < t->ns; u++) {
                double *z = x->local+(size_t)(x->products[k].at+u)*block;
                xtx_numeric_column(t,u,d->n,d->order,at,m,z);
                if (included_nonfinite(p->by,z,at,m)) return 0;
            }
        }
        if (!x->count) continue;
        for (int i = 0; i < m; i++) {
            if (p->by.omit_zero && !p->by.codes[at+i]) {
                x->count[i] = 0;
                continue;
            }
            xtx_len pos = (xtx_len)i*d->p;
            if (x->terms || x->composite) x->count[i] = read_entries(x,at+i,0,pos);
            else {
                x->count[i] = d->p;
                for (int k = 0; k < d->p; k++) {
                    x->index[pos+k] = k;
                    x->value[pos+k] = d->matrix[at+i+d->n*k];
                }
            }
            if (!p->propagate && !xtx_core_all_finite(x->value+pos,x->count[i])) return 0;
        }
    }
    if (p->by.codes && !checked && !valid_groups(p->by,at,m)) return 0;
    return evaluate_chunk(p,panels,at,m,tmp,v);
}

typedef struct {
    const row_pass *pass;
    row_worker *workers;
    int block, begin, limit;
} row_batch;

/* A grouped transpose owns one sum per group in each column.
   Row programs supply a chunk of weights. A direct column can use
   the same update over its entire length. */
XTX_FMA_DISPATCH
static void group_column(xtx_dot *cells, xtx_partition by, xtx_len at, int m,
                         const double *x, const double *w)
{
    for (int i = 0; i < m; i++) add_cell(cells,0,x,w,NULL,i,by,at+i,1,0);
}

static void accumulate_rows(void *ctx, int t, xtx_len start, xtx_len end, int first, int last)
{
    (void)last;
    const row_batch *batch = ctx;
    const row_pass *p = batch->pass;
    row_worker *worker = batch->workers+t;
    if (first) worker->valid = 1;
    if (!worker->valid) return;
    row_panel *panels = worker->panels;
    row_column one = {0};
    row_panel unit = {.columns=&one,.active=1};
    double tmp[EXPR_VALUES];
    const double *v[XTX_EXPR_MAX];
    int block = batch->block;
    for (xtx_len at = start; at < end; ) {
        int m = end-at < block ? (int)(end-at) : block;
        if (!load_rows(p,panels,at,m,block,(size_t)t*block,tmp,v)) {
            worker->valid = 0;
            return;
        }
        for (int k = batch->begin; k < batch->limit; k++) {
            if (p->route[k] == COMPLETE || p->route[k] == STRIPED) continue;
            const int *r = p->results+XTX_RESULT_WORDS*k;
            int a = r[1], b = r[2];
            const double *w = v[r[3]];
            if (p->route[k] == COPY_ROWS) {
                double *target = p->weights[k] ? p->weights[k] : p->out[k];
                memcpy(target+at,w,m*sizeof(double));
                continue;
            }
            xtx_dot *dst = worker->part+(p->offset[k]-p->offset[batch->begin]);
            /* X'1 is a sum. A scalar one multiplies exactly, including
               subnormal entries, and needs no product residual. */
            const int *op = p->ops+3*r[3];
            int ones = op[0] == XTX_EXPR_ONE ||
                       (op[0] == XTX_EXPR_INPUT && p->columns[op[1]].length == 1 && w[0] == 1);
            if (p->route[k] == DENSE_SCORE) {
                const xtx_row_design *d = p->design+a;
                for (int j = 0; j < d->p; j++) {
                    const double *col = d->matrix+at+j*d->n;
                    xtx_dot *cells = dst+(xtx_len)j*p->by.domain;
                    if (p->by.codes) {
                        group_column(cells,p->by,at,m,col,ones ? NULL : w);
                    } else {
                        xtx_dot_block(cells,ones ? NULL : w,col,p->diagonal ? col : NULL,m);
                    }
                }
            } else if (p->route[k] == MAPPED) {
                const double *scale = ones ? NULL : w;
                xtx_len stride = (p->offset[k+1]-p->offset[k])/p->by.domain;
                column_product(a < 0 ? &unit : panels+a,b < 0 ? &unit : panels+b,
                               scale,dst,at,m,p->slots[k],p->by,stride,p->diagonal);
            } else {
                row_strip strip = {.end=p->offset[k+1]-p->offset[k],.fast=dst};
                if (!row_product(p,panels,k,at,m,w,strip)) {
                    worker->valid = 0;
                    return;
                }
            }
        }
        at += m;
    }
}

/* Visit only strips containing a requested cell. A bounded strip of
   ordinary sums handles products wider than the worker budget. The
   same traversal resolves marked cells exactly from original inputs. */
static int scan_strips(row_pass *p, const row_panel *base, int workers, int block, int k, xtx_len size,
                       enum strip_mode mode, xtx_len mirror)
{
    const int *r = p->results+XTX_RESULT_WORDS*k;
    if (!xtx_row_dependencies(&p->use,p->nd,p->nc,p->nodes,p->ops,1,r)) return 0;
    double *out = p->out[k];
    void *mark = xtx_mark();
    row_panel panels[XTX_EXPR_MAX];
    memcpy(panels,base,p->nd*sizeof(*panels));
    int single = p->route[k] == MAPPED && (r[2] < 0 || r[1] == r[2]);
    if (r[1] >= 0) row_storage(panels+r[1],p->design+r[1],single ? 0 : block);
    if (r[2] >= 0 && r[2] != r[1]) row_storage(panels+r[2],p->design+r[2],block);

    double tmp[EXPR_VALUES], work = 0;
    const double *v[XTX_EXPR_MAX];
    xtx_len n = p->design->n;
    int replay = mode != STRIP_CHECKED;
    size_t bytes = mode == STRIP_EXACT ? sizeof(xtx_exact) : replay ? 0 : sizeof(xtx_dot);
    xtx_len capacity = replay ? (xtx_len)((XTX_RED_MAX_BYTES-sizeof(int))/(bytes+sizeof(int)))
                              : (xtx_len)(XTX_RED_MAX_BYTES/bytes);
    int ok = 1;
    for (xtx_len first = 0; ok && first < size; ) {
        if (replay) while (first < size && !isnan(out[first])) first++;
        if (first == size) break;
        xtx_len end = size-first < capacity ? size : first+capacity;
        if (replay) while (!isnan(out[end-1])) end--;
        void *scratch = xtx_mark();
        xtx_len count = end-first;
        row_strip strip = {.first=first,.end=end,.mode=mode};
        if (replay) {
            /* Bound the index space as well as the exact cells. Two
               distant marks need only two large accumulators. */
            int *slot = xtx_alloc(count+1,sizeof(int));
            count = 0;
            for (xtx_len j = first; j < end; j++) {
                slot[j-first] = (int)count;
                if (isnan(out[j])) {
                    count++;
                    out[j] = 0;
                }
            }
            slot[end-first] = (int)count;
            strip.slot = slot;
        }
        if (bytes) {
            void *cells = xtx_alloc(count,bytes);
            memset(cells,0,(size_t)count*bytes);
            if (mode == STRIP_EXACT) strip.exact = cells;
            else strip.fast = cells;
        }
        /* Match accumulate_rows, including the short block at each
           worker boundary. A regenerated weight must see the same
           expression loop and tail as in the original evaluation. */
        xtx_len at = 0;
        for (int t = 0; ok && t < workers; t++) {
            xtx_len limit = xtx_chunk_start(n,workers,t+1,1);
            while (at < limit) {
                int m = limit-at < block ? (int)(limit-at) : block;
                if (!load_rows(p,panels,at,m,block,0,tmp,v) ||
                    !row_product(p,panels,k,at,m,v[r[3]],strip)) {
                    ok = 0;
                    break;
                }
                xtx_contraction_work(&work,(double)m*(p->nodes+end-first));
                at += m;
            }
        }
        if (ok && bytes) for (xtx_len j = first; j < end; j++) {
            if (strip.fast) out[j] = xtx_dot_value(strip.fast+(j-first),p->error_scale);
            else if (strip.slot[j-first] != strip.slot[j-first+1]) {
                out[j] = xtx_exact_value(strip.exact+strip.slot[j-first]);
                if (isinf(out[j])) p->status = XTX_ROW_OVERFLOW;
                if (mirror) {
                    /* Each mark is upper triangular. Its transpose precedes
                       it within the same group, even across strip boundaries. */
                    if (isnan(out[j])) { ok = 0; break; }
                    xtx_len pos = j % (mirror*mirror);
                    out[j-pos+(pos%mirror)*mirror+pos/mirror] = out[j];
                }
            }
        }
        xtx_release(scratch);
        first = end;
    }
    xtx_release(mark);
    return ok;
}

/* Return the column maxima from the scan that certifies a matrix for
   BLAS. Both orientations can bound their dots using those maxima.
   A Gram supplies tighter bounds through its own diagonal. */
enum { PRODUCT_READY = 0, PRODUCT_RANGE = 1, PRODUCT_NONFINITE = 2 };

static int product_bounds(const xtx_row_design *d, int threads, long double *bounds)
{
    if (!bounds && d->matrix && d->validated) return PRODUCT_READY;
    int j, flags = PRODUCT_READY;
#ifdef _OPENMP
    int T = xtx_reduce_threads(threads,d->p,(double)d->n*d->p,0);
#pragma omp parallel for if(T > 1) num_threads(T) schedule(static) reduction(|:flags)
#else
    (void) threads;
#endif
    for (j = 0; j < d->p; j++) {
        double lo = INFINITY, hi = 0, buf[COLUMN_ROWS];
        for (xtx_len at = 0, m; at < d->n; at += m) {
            double least, most;
            m = column_rows(d,at);
            if (!xtx_core_range_scan(dense_column(d,j,at,m,buf),m,&least,&most)) {
                flags |= PRODUCT_NONFINITE;
                break;
            }
            if (least < lo) lo = least;
            if (most > hi) hi = most;
        }
        if (lo < XTX_PRODUCT_LO || hi > XTX_PRODUCT_HI) flags |= PRODUCT_RANGE;
        else if (bounds) bounds[j] = hi;
    }
    return flags;
}

/* Upper bound for the absolute weighted sum of squares.
   Return zero to request the original wide reconstruction. */
static long double mixed_square_bound(const xtx_row_design *d, const double *w, int j)
{
#if FLT_EVAL_METHOD == 0
    /* See Dense contractions in ARITHMETIC.md for the rounding bound. */
    xtx_len n = d->n;
    long double cost = (n+2.L)*DBL_EPSILON;
    if (cost >= 1) return 0;
    double total = 0, buf[COLUMN_ROWS];
    for (xtx_len at = 0, m; at < n; at += m) {
        m = column_rows(d,at);
        const double *x = dense_column(d,j,at,m,buf);
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd reduction(+:total)
#endif
        for (xtx_len i = 0; i < m; i++)
            total += fabs((w[at+i]*x[i])*x[i]);
    }
    if (isfinite(total) && total >= n*DBL_MIN)
        return ((long double)total + 2.L*n*DBL_MIN)/(1-cost);
#endif
    return 0;
}

/* BLAS rounds a scaled column before it adds the products. When
   cancellation can erase the entire result, redo just that entry.
   Cauchy-Schwarz bounds the sum of absolute terms by the product
   of the column norms under |w|. For weights of either uniform sign
   the absolute diagonal supplies those norms. A diagonal formed from
   subnormal products can round to zero even for a nonzero column.
   Reconstruct its norm before screening incident off-diagonals. */
static long double squared_norm(const xtx_row_design *d, const double *w, int j)
{
    long double scale = 0;
    double buf[COLUMN_ROWS];
    for (xtx_len at = 0, m; at < d->n; at += m) {
        m = column_rows(d,at);
        const double *x = dense_column(d,j,at,m,buf);
        for (xtx_len i = 0; i < m; i++) {
            double weight = fabs(w[at+i]);
            long double term = xtx_weighted_product(weight,x[i],x[i]);
            /* A zero norm may skip a dot only for a genuine zero
               column on the weight support. */
            if (term < LDBL_MIN && x[i] && weight) return INFINITY;
            scale += term;
        }
    }
    return scale;
}

static long double *column_norms(const xtx_row_design *d, const double *w, const double *gram)
{
    xtx_len n = d->n, p = d->p;
    if (w) {
        int positive = 0, negative = 0;
        for (xtx_len i = 0; i < n; i++) {
            positive |= w[i] > 0;
            negative |= w[i] < 0;
            if (positive && negative) { gram = NULL; break; }
        }
    }
    long double *norm = xtx_alloc(p,sizeof(*norm));
    for (xtx_len j = 0; j < p; j++) {
        long double scale = gram ? fabs(gram[j+j*p]) : mixed_square_bound(d,w,(int)j);
        if (w && !(scale >= n * DBL_MIN)) scale = squared_norm(d,w,(int)j);
        norm[j] = sqrtl(scale);
    }
    return norm;
}

/* A dot with enough cancellation to defeat a BLAS error estimate can
   still be well resolved by compensation. Independent cells may run in
   parallel. Always read original operands, never a scaled BLAS panel. */
typedef struct {
    const xtx_row_design *a, *b;
    const double *w;
    double *out;
    long double scale;
    xtx_len *cell;
} dense_repairs;

static void repair_cells(void *ctx, int worker, xtx_len start, xtx_len end, int first, int last)
{
    (void)worker; (void)first; (void)last;
    dense_repairs *r = ctx;
    xtx_len n = r->a->n, p = r->a->p;
    for (xtx_len k = start; k < end; k++) {
        xtx_len pos = r->cell[k], i = pos%p, j = pos/p;
        xtx_dot sum = {0};
        xtx_exact exact;
        double z = 0, left[COLUMN_ROWS], right[COLUMN_ROWS];
        for (int replay = 0; replay < 2; replay++) {
            if (replay) memset(&exact,0,sizeof(exact));
            for (xtx_len at = 0, m; at < n; at += m) {
                m = column_rows(r->a,at);
                if (column_rows(r->b,at) < m) m = column_rows(r->b,at);
                const double *w = r->w ? r->w+at : NULL;
                const double *x = dense_column(r->a,(int)i,at,m,left);
                const double *y = dense_column(r->b,(int)j,at,m,right);
                if (!replay) xtx_dot_block(&sum,w,x,y,m);
                else for (xtx_len u = 0; u < m; u++) xtx_exact_add(&exact,w ? w[u] : 1,x[u],y[u]);
            }
            z = replay ? xtx_exact_value(&exact) : xtx_dot_value(&sum,r->scale);
            if (!isnan(z)) break;
        }
        r->out[pos] = z;
        if (r->a == r->b) r->out[j+i*p] = z;
    }
}

static void repair_batch(dense_repairs *r, int count, int threads)
{
    int T = xtx_reduce_threads(threads,count,(double)r->a->n*count,0);
    xtx_reduce_batches(count,T,1,1,r->a->n,repair_cells,r);
}

static void check_product(const xtx_row_design *a, const xtx_row_design *b, const double *w, double *out,
                          const long double *left, const long double *right, int ready, int threads,
                          xtx_len depth)
{
    xtx_len n = a->n;
    if (ready && a == b) left = right = column_norms(a,w,out);
    long double tol = ((long double)depth+2)*DBL_EPSILON;
    if (a != b) tol *= n; /* sum |x y| <= n max|x| max|y| */
    /* A sum of n individually underflowing products may be representable. */
    double tiny = w ? n * DBL_MIN : 0;
    xtx_len cells[EXPR_VALUES];
    dense_repairs batch = {a,b,w,out,xtx_dot_error_scale(n),cells};
    int count = 0;
    for (xtx_len j = 0; j < b->p; j++) for (xtx_len k = 0; k < (a == b ? j+1 : a->p); k++) {
        xtx_len pos = k+j*a->p;
        if (ready) {
            if ((!left[k] || !right[j]) && out[pos] == 0) continue;
            if (xtx_dot_accepted(out[pos],tol*left[k]*right[j]+tiny)) continue;
        }
        cells[count++] = pos;
        if (count == EXPR_VALUES) {
            repair_batch(&batch,count,threads);
            if (xtx_check_interrupt) xtx_check_interrupt();
            count = 0;
        }
    }
    if (count) repair_batch(&batch,count,threads);
}

/* A finite-input result may overflow when rounded. Keep all its other
   cells in ordinary algebra. NaN still requires host exceptional semantics. */
static int result_status(const double *out, xtx_len size)
{
    if (xtx_core_all_finite(out,size)) return XTX_ROW_OK;
    for (xtx_len i = 0; i < size; i++) if (isnan(out[i])) return XTX_ROW_DECLINED;
    return XTX_ROW_OVERFLOW;
}

/* Never expose a partial set of results. A completed overflow can be
   returned only once all other cells have finished their own repairs. */
static int completed(row_pass *p, int status)
{
    if (status == XTX_ROW_OVERFLOW) p->status = status;
    return status != XTX_ROW_DECLINED;
}

typedef struct {
    const xtx_row_design *a, *b;
    int rows;
    double **sum, *partial, *pack;  /* pack: of one worker, rows*width */
    xtx_len width;
} rectangle;

/* Rows at .. at+m-1 as BLAS reads them, and their leading dimension. */
static const double *dense_rows(const xtx_row_design *d, xtx_len at, int m, double *pack, int *ld)
{
    *ld = d->matrix ? (int)d->n : m;
    if (d->matrix) return d->matrix+at;
    xtx_pack_numeric(d->S,d->order,at,m,pack);
    return pack;
}

static xtx_len packed_width(const xtx_row_design *d)
{
    return d->matrix ? 0 : d->p;
}

static void product_tile(const xtx_row_design *a, const xtx_row_design *b,
                         xtx_len at, int m, double *pack, double *out)
{
    int p = a->p, lda, ldb;
    const double *x = dense_rows(a,at,m,pack,&lda);
    if (a == b) xtx_dsyrk("U","T",p,m,1,x,lda,0,out,p);
    else {
        const double *y = dense_rows(b,at,m,pack+packed_width(a)*m,&ldb);
        xtx_dgemm("T","N",p,b->p,m,1,x,lda,y,ldb,0,out,p);
    }
}

static void rectangle_tiles(void *ctx, int worker, xtx_len start, xtx_len end, int first, int last)
{
    rectangle *r = ctx;
    xtx_len p = r->a->p, q = r->b->p;
    double *sum = r->sum[worker], *part = r->partial+worker*p*q;
    double *pack = r->pack+worker*r->width*r->rows;
    for (xtx_len i = start; i < end; i += r->rows) {
        int m = end-i < r->rows ? (int)(end-i) : r->rows;
        product_tile(r->a,r->b,i,m,pack,first ? sum : part);
        if (!first) for (xtx_len j = 0; j < q; j++) {
            xtx_len count = r->a == r->b ? j+1 : p;
            for (xtx_len k = j*p; k < j*p+count; k++) sum[k] += part[k];
        }
        first = 0;
    }
    /* SYRK writes only the upper triangle. The worker merge reads both. */
    if (last && r->a == r->b) xtx_mirror_upper(sum,p);
}

/* Start each tile from zero. With beta = 1 the previous sum could
   participate in every row. For a Gram, use at least p rows so that
   a tile reads at least as many entries as its output has cells.
   Columns to pack are only ever packed one tile at a time. */
static xtx_len rectangular_product(const xtx_row_design *a, const xtx_row_design *b,
                                   int threads, double *out)
{
    int n = (int)a->n, p = a->p, q = b->p;
    xtx_len cells = (xtx_len)p*q;
    int rows = xtx_block_rows(a == b ? p : (xtx_len)p+q,XTX_BLAS_PANEL);
    if (a == b && rows < p) rows = p;
    /* T partials and T-1 extra sums share the reduction budget.
       A rectangle also keeps its existing single-panel cell limit. */
    xtx_len panels = (xtx_len)(XTX_RED_MAX_BYTES/sizeof(double))/cells;
    xtx_len width = packed_width(a)+(a == b ? 0 : packed_width(b));
    if (rows >= n || (!width && (!panels || (a != b && cells > XTX_BLAS_PANEL)))) {
        product_tile(a,b,0,n,xtx_alloc(width*n+1,sizeof(double)),out);
        if (a == b) xtx_mirror_upper(out,p);
        return n;
    }
    xtx_len blocks = xtx_block_count(n,rows);
    int T = xtx_reduce_threads(threads,blocks,(double)n*cells,2*cells);
    int each = width ? 3 : 2;  /* a packed panel can be as large as a partial */
    if (T > (panels+1)/each) T = (int)((panels+1)/each);
    double *pack = xtx_alloc((size_t)T*width*rows+1,sizeof(double));
    rectangle r = {a,b,rows,xtx_chunk_acc(out,T,cells),xtx_alloc(T*cells,sizeof(double)),pack,width};
    xtx_reduce_batches(n,T,rows,rows,cells,rectangle_tiles,&r);
    xtx_combine(r.sum,T,cells);
    return (rows-1) + blocks;
}

/* Column pairs that cannot start with BLAS start with compensation.
   Their row order is independent of other products in the program. */
static int dense_product(const xtx_row_design *a, const xtx_row_design *b, const double *w,
                         int threads, double *out)
{
    void *mark = xtx_mark();
    long double *left = NULL, *right = NULL;
    int ready = 1;
    xtx_len depth = a->n;
    if (w) {
        if (a != b || !xtx_tile_gram(a,w,threads,out,&depth)) {
            xtx_release(mark);
            return XTX_ROW_DECLINED;
        }
    } else {
        if (a != b) {
            left = xtx_alloc(a->p,sizeof(*left));
            right = xtx_alloc(b->p,sizeof(*right));
        }
        int flags = product_bounds(a,threads,left);
        if (a != b && !(flags & PRODUCT_NONFINITE)) flags |= product_bounds(b,threads,right);
        if (flags & PRODUCT_NONFINITE) {
            xtx_release(mark);
            return XTX_ROW_DECLINED;
        }
        ready = flags == PRODUCT_READY;
        if (ready) depth = rectangular_product(a,b,threads,out);
    }
    check_product(a,b,w,out,left,right,ready,threads,depth);
    xtx_release(mark);
    return result_status(out,(xtx_len)a->p*b->p);
}

typedef struct {
    double metadata;
    int workers;
    xtx_len capacity;         /* maximum ordinary cells per worker */
} row_budget;

/* The full bucket rectangle bounds every compact layout, including
   sums of skipped cells. For independent signed tables, combine buckets
   only if the mean number of merges per output stays within a row pass. */
static int mapped_product(const row_panel *x, const row_panel *y, int G, int workers, xtx_len n)
{
    if ((x && !x->columns) || (y && !y->columns)) return 0;
    if (x && y && x->score_width > PTRDIFF_MAX / y->score_width) return 0;
    double a = x && x->support ? x->support : 1;
    double b = y && y->support ? y->support : 1;
    return (a == 1 && b == 1) || a*b*G*workers <= n;
}

typedef struct {
    const xtx_row_design *d;
    xtx_partition by;
    const double *w;
    xtx_dot *sums;
    long double scale;
    double *out;
} column_task;

/* Assign complete columns. A worker reuses one table for all of its
   columns, even when an interrupt check splits a column into chunks. */
static void group_columns(void *ctx, int t, xtx_len at, xtx_len end, int first, int last)
{
    (void)first; (void)last;
    column_task *job = ctx;
    xtx_len n = job->d->n, p = job->d->p, G = job->by.domain;
    xtx_dot *s = job->sums+t*G;
    while (at < end) {
        xtx_len j = at/n, row = at%n;
        int m = (int)(n-row < end-at ? n-row : end-at);
        if (row == 0) memset(s,0,(size_t)G*sizeof(*s));
        group_column(s,job->by,row,m,job->d->matrix+at,job->w ? job->w+row : NULL);
        if (row+m == n) for (xtx_len g = 0; g < G; g++)
            job->out[j+p*g] = xtx_dot_value(s+g,job->scale);
        at += m;
    }
}

/* Independent columns need no copies of the full group table and
   no worker merge. Keep computed weights in the shared row program.
   Any uncertain cell goes through the general checked route below. */
static int grouped_score(row_pass *p, const xtx_row_design *d, int root,
                         const row_budget *budget, double *out)
{
    xtx_len n = d->n, G = p->by.domain;
    const int *op = p->ops+3*root;
    const double *w = NULL;
    if (op[0] == XTX_EXPR_INPUT) {
        const xtx_row_input *x = p->columns+op[1];
        if (x->length == 1) {
            if ((x->real ? x->real[0] : x->integer[0]) != 1) return 0;
        } else {
            if (!x->real) return 0;
            w = x->real;
        }
    } else if (op[0] != XTX_EXPR_ONE) return 0;
    if (n > INT_MAX) return 0;
    xtx_len cap = (xtx_len)(XTX_RED_MAX_BYTES/sizeof(xtx_dot))/G;
    if (!cap) return 0;
    int T = xtx_reduce_threads(p->threads,d->p,(double)n*d->p,0);
    if (T > cap) T = (int)cap;
    /* Count updates on the longest worker plus serial merges. When
       columns leave workers idle a row split can still do less work. */
    int rows = budget->workers;
    double row_work = (xtx_block_count(n,rows)+(double)(rows-1)*G)*d->p;
    double col_work = (double)xtx_block_count(d->p,T)*n;
    if (d->p <= budget->capacity/G && row_work < col_work) return 0;
    /* All results in this call share a pinned partition. A successful
       full check covers the remaining columns, row batches and retries. */
    if (!p->groups_checked) {
        if (!valid_groups(p->by,0,n)) return 0;
        p->groups_checked = 1;
    }
    void *mark = xtx_mark();
    column_task job = {d,p->by,w,xtx_alloc(T*G,sizeof(xtx_dot)),p->error_scale,out};
    /* Include initialization and finalization, even for empty groups. */
    xtx_reduce_batches(n*d->p,T,(int)n,1,1+2.*G/n,group_columns,&job);
    xtx_release(mark);
    /* Every active nonfinite weight or entry also leaves a nonfinite
       cell. Let the row program perform exact or host replay. */
    return xtx_core_all_finite(out,G*d->p);
}

/* A primitive is a program with a single result. Select its kernel from
   the same operand, weight and grouping descriptors used by every other
   program. Finish direct dense products here. Stage only row expressions
   that need evaluation or conversion, within the shared scratch budget. */
static int route_product(row_pass *p, int k, const row_panel *base,
                         row_budget *budget)
{
    const xtx_row_design *d = p->design;
    const int *r = p->results + XTX_RESULT_WORDS*k, *ops = p->ops;
    xtx_len n = d->n;
    int G = p->by.domain;
    int a = r[1], b = r[2], root = r[3];
    xtx_row_shape shape;
    if (!p->out[k] || !xtx_result_shape(&shape,r,p->nd,d,p->nodes,p->by.codes ? G : 0) ||
        shape.width > PTRDIFF_MAX/(xtx_len)sizeof(double)/G) return XTX_ROW_DECLINED;
    p->width[k] = shape.width;
    p->route[k] = GENERAL;
    if (!p->by.codes && a >= 0 && b >= 0 && dense_pair(d+a,d+b)) {
        /* A failed range scan for a raw product can leave just one
           invalid column. Keep the original descriptors and scale side
           for the general row loop, including same-design identity. */
        int op = ops[3*root];
        const xtx_row_input *w = op == XTX_EXPR_INPUT ? p->columns+ops[3*root+1] : NULL;
        if ((op == XTX_EXPR_ONE && n <= INT_MAX) ||
            (a == b && w && w->real && w->length == n)) {
            int status = dense_product(d+a,d+b,w ? w->real : NULL,p->threads,p->out[k]);
            if (completed(p,status)) p->route[k] = COMPLETE;
            else if (!p->propagate) return XTX_ROW_DECLINED;
        } else if (a == b && op != XTX_EXPR_ONE && !p->propagate &&
                   (double)n*sizeof(double) <= XTX_RED_MAX_BYTES) {
            /* Computed weights arrive as a contiguous vector after
               evaluating the active row instructions. */
            p->route[k] = COPY_ROWS;
        }
    }
    if (p->by.codes && a >= 0 && b < 0 && d[a].matrix && !p->diagonal &&
        grouped_score(p,d+a,root,budget,p->out[k])) p->route[k] = COMPLETE;
    if (p->route[k] == COMPLETE) {
        p->offset[k+1] = p->offset[k];
        return XTX_ROW_OK;
    }
    xtx_len size = shape.width*G;
    if (a == XTX_ROW_OUTPUT || p->route[k] == COPY_ROWS) {
        p->route[k] = COPY_ROWS;
        size = 0;
    } else if (a >= 0 && b < 0 && d[a].matrix) {
        p->route[k] = DENSE_SCORE;
    } else if (mapped_product(a < 0 ? NULL : base+a,b < 0 ? NULL : base+b,G,budget->workers,n)) {
        /* The mapped loop skips structural zeros. Its weights must
           be finite or the ordinary caller will use raw rows. */
        p->propagate = 0;
        p->route[k] = MAPPED;
        if (a >= 0) {
            xtx_len cap = budget->capacity/G;
            xtx_len cells = b < 0 ? base[a].score_width :
                moment_layout(base,a,b,&p->slots[k],&budget->metadata,cap,p->layouts);
            size = cells > cap ? budget->capacity+1 : G*cells;
        }
    }
    if (size > budget->capacity) {
        p->route[k] = STRIPED;
        size = 0;
    } else if (p->route[k] == GENERAL) {
        if (a >= 0) p->unpack[a] = 1;
        if (b >= 0) p->unpack[b] = 1;
    }
    p->offset[k+1] = p->offset[k] + size;
    return XTX_ROW_OK;
}

/* Complete mapped products as they scatter. Indicator diagonals copy
   checked intercept products. Only an uncertain result needs replay. */
static void merge_product(row_pass *p, int k, const row_panel *base, row_totals totals)
{
    const int *r = p->results+XTX_RESULT_WORDS*k;
    int a = r[1], b = r[2], G = p->by.domain;
    xtx_len size = p->offset[k+1]-p->offset[k];
    double *out = p->out[k];
    if (a >= 0 && p->route[k] == MAPPED) {
        row_column one = {0};
        row_panel unit = {.columns=&one,.active=1};
        const xtx_row_design *d = p->design+a;
        if (d->score_parent) {
            /* Gather before checking for replay. An unrequested bucket
               may overflow or need exact work without affecting the score. */
            int width = d->score_parent->p;
            double *all = xtx_alloc(width,sizeof(double));
            scatter_moments(base+a,&unit,width,&totals,all,NULL,0);
            for (int i = 0; i < d->p; i++) out[i] = all[d->score_cols[i]];
            return;
        }
        xtx_len width = d->p;
        xtx_len length = p->width[k];
        int valid = 1;
        if (b >= 0 || p->by.codes) xtx_zero(out,length*G);
        for (int g = 0; g < G; g++, out += length, totals.offset += size/G) {
            valid &= scatter_moments(base+a,b < 0 ? &unit : base+b,(int)width,&totals,out,p->slots[k],g);
            int h = base[a].intercept;
            if (a == b && h >= 0) {
                for (int j = 0; j < base[a].active; j++) {
                    const row_column *c = base[a].columns+j;
                    if (!c->levels || c->signs || c->value) continue;
                    for (int l = 0; l < c->levels->width; l++) {
                        int i = c->col+l;
                        out[i+i*width] = out[i < h ? i+h*width : h+i*width];
                    }
                }
            }
        }
        if (valid) p->route[k] = COMPLETE;
    } else if (p->by.codes && p->route[k] == DENSE_SCORE) {
        xtx_len width = p->design[a].p;
        for (xtx_len j = 0; j < width; j++)
            for (xtx_len g = 0; g < G; g++)
                out[j+g*width] = merge_cells(&totals,g+j*G,1);
    } else {
        for (xtx_len j = 0; j < size; j++) out[j] = merge_cells(&totals,j,1);
    }
}

/* Split only at result boundaries. Additional outputs can change when
   a result runs, never its worker boundaries or arithmetic. */
static int run_batch(row_pass *p, row_worker *workers, int T, int block, double work, int begin, int limit)
{
    xtx_len n = p->design->n, length = p->offset[limit]-p->offset[begin];
    /* Completed contractions and strips have independent traversals.
       Their inputs must not be evaluated again as part of this batch. */
    int records[XTX_EXPR_MAX * XTX_RESULT_WORDS], nr = 0;
    for (int k = begin; k < limit; k++) {
        if (p->route[k] == COMPLETE || p->route[k] == STRIPED) continue;
        const int *r = p->results+XTX_RESULT_WORDS*k;
        memcpy(records+XTX_RESULT_WORDS*nr++,r,XTX_RESULT_WORDS*sizeof(int));
        if (p->route[k] == COPY_ROWS && r[1] >= 0) p->weights[k] = xtx_alloc(n,sizeof(double));
    }
    if (!nr) return XTX_ROW_OK;
    if (!xtx_row_dependencies(&p->use,p->nd,p->nc,p->nodes,p->ops,nr,records))
        return XTX_ROW_DECLINED;
    for (int t = 0; t < T; t++) {
        workers[t].part = xtx_alloc(length ? length : 1,sizeof(xtx_dot));
        memset(workers[t].part,0,(size_t)length*sizeof(xtx_dot));
    }
    row_batch batch = {p,workers,block,begin,limit};
    xtx_reduce_batches(n,T,1,block,work,accumulate_rows,&batch);
    for (int t = 0; t < T; t++) if (!workers[t].valid) return XTX_ROW_DECLINED;
    for (int k = begin; k < limit; k++) {
        if (p->weights[k]) {
            int a = p->results[XTX_RESULT_WORDS*k+1];
            int status = dense_product(p->design+a,p->design+a,p->weights[k],p->threads,p->out[k]);
            if (!completed(p,status)) return XTX_ROW_DECLINED;
        } else if (p->offset[k] != p->offset[k+1]) {
            row_totals totals = {T,workers,p->offset[k]-p->offset[begin],p->error_scale};
            merge_product(p,k,workers->panels,totals);
        }
    }
    return XTX_ROW_OK;
}

static int reduce_rows(int nd, const xtx_row_design *d, int nc, const xtx_row_input *columns,
                    int nodes, const int *ops, int nr, const int *results, double **out, int threads,
                    xtx_partition by, int ordinary, int diagonal, xtx_layouts *layouts)
{
    row_pass p = {.nd=nd,.nc=nc,.design=d,.columns=columns,.nodes=nodes,.ops=ops,
                  .results=results,.by=by,.out=out,.threads=threads,.status=XTX_ROW_OK,.diagonal=diagonal,
                  .groups_checked=by.checked,.layouts=layouts};
    if (!xtx_row_dependencies(&p.use,nd,nc,nodes,ops,nr,results) || !d || !out || (nc && !columns)) return 0;
    const int *codes = by.codes;
    int G = by.domain;
    /* Only a direct sum of products can defer exceptional arithmetic to
       its affected cells. Prepared expressions retain strict validation. */
    if (ordinary && nr == 1 && nodes == 1 && results[1] >= 0 &&
        (ops[0] == XTX_EXPR_ONE || ops[0] == XTX_EXPR_INPUT))
        p.propagate = ordinary;
    xtx_len n = d[0].n, width = 0;
    if (by.n != n || by.origin != 1 || n <= 0 || G < 1 || (!codes && G != 1)) return 0;
    /* Size panels from the whole program to keep row boundaries stable
       across output selections. Only live inputs require data checks. */
    for (int j = 0; j < nd; j++) {
        if (d[j].n != n || d[j].p <= 0 || d[j].p >= PTRDIFF_MAX-width ||
            (p.use.design[j] && !d[j].matrix && !d[j].S && !d[j].entries && !d[j].composite) ||
            (d[j].S && (d[j].S->n != n || d[j].S->p != d[j].p)) ||
            (d[j].composite && (d[j].composite->n != n || xtx_jrows_width(d[j].composite) != d[j].p)) ||
            (d[j].matrix && n > PTRDIFF_MAX / (xtx_len)sizeof(double) / d[j].p)) return 0;
        width += d[j].p;
    }
    int slots = nodes;
    for (int j = 0; j < nodes; j++) {
        int op = ops[3*j], a = ops[3*j+1], b = ops[3*j+2];
        if (op == XTX_EXPR_ETA) slots = nodes+1; /* shared absolute sums */
        if (!p.use.live[j] || (op != XTX_EXPR_ETA && op != XTX_EXPR_INPUT)) continue;
        const xtx_row_input *x = columns + (op == XTX_EXPR_INPUT ? a : b);
        if ((x->real == NULL) == (x->integer == NULL)) return 0;
        if (op == XTX_EXPR_INPUT) {
            if (x->length != 1 && x->length != n) return 0;
        } else {
            p.unpack[a] = !d[a].matrix;
            if (x->length != d[a].p) return 0;
            if (x->real) {
                double lo, hi;
                if (!xtx_core_range_scan(x->real,d[a].p,&lo,&hi)) return 0;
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
    /* A lone dense projection streams its columns. No row panel is stored. */
    int stream = !codes && nr == 1 && results[1] == XTX_ROW_OUTPUT &&
                 nodes == 1 && ops[0] == XTX_EXPR_ETA && d[ops[1]].matrix;
    int block = stream ? EXPR_VALUES : xtx_block_rows(1+width,XTX_BLAS_PANEL);
    if (block > EXPR_VALUES/slots) block = EXPR_VALUES/slots;
    row_panel base[XTX_EXPR_MAX] = {0};
    for (int j = 0; j < nd; j++) {
        if (!p.use.design[j]) continue;
        const sctx *s = d[j].score_parent ? d[j].score_parent : d[j].validated ? d[j].S : NULL;
        if (!s) continue;
        void *mark = xtx_mark();
        const sctx *terms = xtx_mapped_terms(s,&base[j].active);
        if (!terms || !column_panel(&p,base+j,terms,j,block)) {
            xtx_release(mark);
            base[j] = (row_panel){0};
            continue;
        }
        p.unpack[j] = 0; /* the mapped panel also serves projections */
        partition_intercept(base+j,terms,threads,G);
    }
    /* The full program determines the row partition, even when the
       caller selects only a score or only an objective. */
    double work = (double)width+nodes;
    double panel_bytes = (double)width*(sizeof(row_column)+(double)block*(sizeof(int)+sizeof(double)));
    int T = xtx_reduce_threads(threads,n,(double)n*work,stream ? 0 : panel_bytes/sizeof(double));
    p.error_scale = xtx_dot_error_scale(n);
    row_budget budget = {.metadata=XTX_RED_MAX_BYTES-p.sign_bytes,.workers=T,
                         .capacity=(xtx_len)(XTX_RED_MAX_BYTES/sizeof(xtx_dot)/T)};
    int serial = 1, complete = 0;
    for (int k = 0; k < nr; k++) {
        int status = route_product(&p,k,base,&budget);
        if (status != XTX_ROW_OK) return status;
        if (p.route[k] == COMPLETE) complete++;
        else if (p.route[k] != STRIPED) serial = 0;
    }
    if (complete == nr) return p.status;
    if (serial) T = 1;
    if ((size_t)T > SIZE_MAX/sizeof(row_panel)/nd ||
        (p.partitions && (size_t)T > SIZE_MAX/sizeof(int)/block)) return XTX_ROW_DECLINED;
    for (partition *q = p.partitions; q; q = q->next)
        for (encoding *e = q->maps; e; e = e->next)
            e->indices = xtx_alloc((size_t)T*block,sizeof(int));
    row_worker *workers = xtx_alloc(T,sizeof(*workers));
    for (int t = 0; t < T; t++) {
        row_panel *panels = xtx_alloc(nd,sizeof(*panels));
        memcpy(panels,base,nd*sizeof(*panels));
        workers[t] = (row_worker){.panels=panels};
        for (int j = 0; j < nd; j++) if (base[j].columns || p.unpack[j]) {
            row_panel *x = panels+j;
            if (x->columns) {
                if (t) {
                    x->columns = xtx_alloc(x->active,sizeof(row_column));
                    memcpy(x->columns,base[j].columns,x->active*sizeof(row_column));
                    if (x->local) x->local = xtx_alloc((size_t)x->width*block,sizeof(double));
                }
                for (int i = 0; i < x->active; i++) {
                    row_column *c = x->columns+i;
                    if (c->local) c->local = x->local+(c->local-base[j].local);
                    const encoding *e = c->levels ? c->levels : c->fixed;
                    if (e) c->index = e->indices+(size_t)t*block;
                }
                if (!p.unpack[j]) continue;
            }
            if (t) x->terms = workers->panels[j].terms;
            row_storage(x,d+j,block);
        }
    }
    for (int begin = 0; begin < nr; ) {
        double bytes = 0;
        int limit = begin;
        for (; limit < nr; limit++) {
            double next = (double)(p.offset[limit+1]-p.offset[limit])*T*sizeof(xtx_dot);
            if (p.route[limit] == COPY_ROWS && results[XTX_RESULT_WORDS*limit+1] >= 0)
                next = (double)n*sizeof(double);
            if (limit > begin && bytes+next > XTX_RED_MAX_BYTES) break;
            bytes += next;
        }
        void *mark = xtx_mark();
        int status = run_batch(&p,workers,T,block,work+(p.offset[limit]-p.offset[begin])/(double)G,begin,limit);
        xtx_release(mark);
        if (status != XTX_ROW_OK) return status;
        begin = limit;
    }
    for (int k = 0; k < nr; k++) {
        if (p.route[k] == COMPLETE) continue;
        const int *r = results+XTX_RESULT_WORDS*k;
        int a = r[1], b = r[2];
        if (p.route[k] == COPY_ROWS) {
            if (a == XTX_ROW_OUTPUT && ops[3*r[3]] == XTX_EXPR_ETA &&
                !completed(&p,result_status(out[k],n))) return XTX_ROW_DECLINED;
            continue;
        }
        xtx_len size = p.width[k]*G;
        xtx_len symmetric = a >= 0 && a == b ? d[a].p : 0;
        if (p.route[k] == STRIPED && !scan_strips(&p,workers->panels,T,block,k,size,STRIP_CHECKED,0))
            return XTX_ROW_DECLINED;
        /* Finite mapped Grams are already complete. For the others,
           only the marked upper cells and their transposes need work. */
        xtx_len mirror = p.route[k] == MAPPED ? symmetric : 0;
        int status = XTX_ROW_OK;
        if (mirror || !xtx_core_all_finite(out[k],size)) {
            if (!scan_strips(&p,workers->panels,T,block,k,size,STRIP_EXACT,mirror)) return XTX_ROW_DECLINED;
            if (mirror) continue;
            status = result_status(out[k],size);
        }
        if (symmetric)
            for (int g = 0; g < G; g++) xtx_mirror_upper(out[k]+g*p.width[k],symmetric);
        if (p.propagate && status == XTX_ROW_DECLINED) {
            /* After exact finite evaluation only cells with a nonfinite
               operand remain marked. They need the full host operation
               on their own rows, after symmetry has copied the marks. */
            if (!scan_strips(&p,workers->panels,T,block,k,size,STRIP_HOST,0)) return XTX_ROW_DECLINED;
        } else if (!completed(&p,status)) return XTX_ROW_DECLINED;
    }
    return p.status;
}

int xtx_reduce_rows(int nd, const xtx_row_design *d, int nc, const xtx_row_input *columns,
                    int nodes, const int *ops, int nr, const int *results, double **out, int threads,
                    xtx_partition by, int ordinary, xtx_layouts *layouts)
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
    return reduce_rows(nd,d,nc,columns,nodes,ops,nr,results,out,threads,by,ordinary,0,layouts);
}

/* GEMM reads X in its original layout. For every row the sum of
   absolute contributions is at most sum_j max_i |X_ij| |b_j|.
   Share one such bound per direction and revisit only doubtful dots.
   The range checks exclude product underflow, including in the bound. */
typedef struct {
    const xtx_row_design *d;
    const double *b;
    int k, rows;
    double *pack, *out;
} projection;

static void projection_tiles(void *ctx, int worker, xtx_len start, xtx_len end, int first, int last)
{
    (void)first; (void)last;
    projection *r = ctx;
    int p = r->d->p, n = (int)r->d->n;
    double *pack = r->pack+(xtx_len)worker*r->rows*p;
    for (xtx_len i = start; i < end; i += r->rows) {
        int ld, m = end-i < r->rows ? (int)(end-i) : r->rows;
        const double *x = dense_rows(r->d,i,m,pack,&ld);
        xtx_dgemm("N","N",m,r->k,p,1,x,ld,r->b,p,0,r->out+i,n);
    }
}

static int dense_projection(const xtx_row_design *d, const double *b, int k,
                            int threads, double *out)
{
    int n = (int)d->n, p = d->p;
    if (!xtx_core_safe_product(b,(xtx_len)p*k)) return 0;
    void *mark = xtx_mark();
    long double *maxima = xtx_alloc(p,sizeof(*maxima));
    if (product_bounds(d,threads,maxima) != PRODUCT_READY) {
        xtx_release(mark);
        return 0;
    }
    if (d->matrix) xtx_dgemm("N","N",n,k,p,1,d->matrix,n,b,p,0,out,n);
    else {
        int rows = xtx_block_rows((xtx_len)p+k,XTX_BLAS_PANEL);
        int workers = xtx_reduce_threads(threads,xtx_block_count(n,rows),(double)n*p*k,0);
        projection r = {d,b,k,rows,xtx_alloc((size_t)workers*rows*p,sizeof(double)),out};
        xtx_reduce_batches(n,workers,rows,rows,(double)p*k,projection_tiles,&r);
    }
    int j;
#ifdef _OPENMP
    int T = xtx_reduce_threads(threads,k,(double)n*k,0);
#pragma omp parallel for if(T > 1) num_threads(T) schedule(static)
#endif
    for (j = 0; j < k; j++) {
        xtx_row_input beta = {b+(xtx_len)j*p,NULL,p};
        double *z = out+(xtx_len)j*n;
        long double magnitude = 0;
        for (int t = 0; t < p; t++) magnitude += maxima[t]*fabs(beta.real[t]);
        if (!magnitude) continue;
        long double bound = (p+2.)*DBL_EPSILON*magnitude;
        /* The same acceptance interval applies to every row. With
           regular operands and p <= INT_MAX, a nonzero bound exceeds
           DBL_MIN and is smaller than one ulp at DBL_MAX. A strict
           comparison is conservative even if the cast rounds down. */
        double cutoff = (double)(bound/XTX_DOT_RELATIVE);
        for (int i = 0; i < n; i++) {
            double value = fabs(z[i]);
            if (!(value > cutoff && value < DBL_MAX))
                z[i] = exact_projection(d,NULL,p,&beta,0,i);
        }
    }
    xtx_release(mark);
    return 1;
}

/* Share the decoder across directions, in the same bounded instruction
   batches as a prepared program. The input and output strides swap for
   the adjoint. Only the final shape distinguishes a map from a score. */
int xtx_reduce_columns(const xtx_row_design *d, int transpose, const double *b,
                       int k, int threads, double *out)
{
    if (dense_operand(d,0) && !transpose && k > 1 && d->n <= INT_MAX &&
        dense_projection(d,b,k,threads,out)) return k;
    xtx_len in = transpose ? d->n : d->p, result = transpose ? d->p : d->n;
    xtx_row_input inputs[XTX_EXPR_MAX];
    int ops[3*XTX_EXPR_MAX], results[XTX_RESULT_WORDS*XTX_EXPR_MAX];
    double *dest[XTX_EXPR_MAX];
    for (int first = 0; first < k; ) {
        int nr = k-first < XTX_EXPR_MAX ? k-first : XTX_EXPR_MAX;
        for (int j = 0; j < nr; j++) {
            int pos = first+j;
            inputs[j] = (xtx_row_input){b+in*pos,NULL,in};
            int op[] = {transpose ? XTX_EXPR_INPUT : XTX_EXPR_ETA,transpose ? j : 0,transpose ? -1 : j};
            int record[] = {j,transpose ? 0 : XTX_ROW_OUTPUT,-1,j};
            memcpy(ops+3*j,op,sizeof(op));
            memcpy(results+XTX_RESULT_WORDS*j,record,sizeof(record));
            dest[j] = out+result*pos;
        }
        void *mark = xtx_mark();
        int status = xtx_reduce_rows(1,d,nr,inputs,nr,ops,nr,results,dest,threads,
                                     xtx_group_membership(NULL,d->n,1,0),XTX_ROW_ORDINARY,NULL);
        xtx_release(mark);
        if (status == XTX_ROW_DECLINED) return first;
        first += nr;
        if (first < k && xtx_check_interrupt) xtx_check_interrupt();
    }
    return k;
}

/* select_view already borrows a plain matrix. Scores, Grams and
   diagonals share their input record and exceptional-value retry. */
static void ordinary_product(xtx_row_design *d, int right, xtx_row_input w, int order,
                             xtx_partition by, int threads, double *out, int diagonal)
{
    int weighted = w.real != NULL;
    int input[] = {weighted ? XTX_EXPR_INPUT : XTX_EXPR_ONE,weighted ? 0 : -1,-1};
    int product[] = {0,0,right,0};
    int count = right == 1 ? 2 : 1;
    for (;;) {
        void *mark = xtx_mark();
        int status = reduce_rows(count,d,weighted,&w,1,input,1,product,&out,threads,by,order,diagonal,NULL);
        xtx_release(mark);
        if (status != XTX_ROW_DECLINED) return;
        /* Mapped terms skip structural zeros. Replay nonfinite operands
           with all entries present and the original scale order. */
        if (!d[0].score_parent && !d[0].validated && (count == 1 || !d[1].validated))
            xtx_error("invalid row product");
        d[0].score_parent = NULL;
        for (int j = 0; j < count; j++) d[j].validated = 0;
    }
}

void xtx_reduce_product(xtx_row_design d[2], int right, xtx_row_input w, int order,
                        xtx_partition by, int threads, double *out)
{
    ordinary_product(d,right,w,order,by,threads,out,0);
}

/* A diagonal has the shape and storage of a score. Its second factor
   is the same entry, including during exact and exceptional replay. */
void xtx_reduce_diagonal(xtx_row_design d, const double *w, int threads, double *out)
{
    if (!d.n || !d.p) {
        xtx_clear_output(out,d.p);
        return;
    }
    ordinary_product(&d,-1,(xtx_row_input){w,NULL,d.n},XTX_ROW_SCALE_LEFT,
                     xtx_group_membership(NULL,d.n,1,0),threads,out,1);
}

void xtx_dense_gram_diag(const double *x, xtx_len n, int p, const double *w, int threads, double *out)
{
    xtx_reduce_diagonal((xtx_row_design){.matrix=x,.n=n,.p=p},w,threads,out);
}
