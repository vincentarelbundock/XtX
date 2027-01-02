/* Local execution of ordinary primitives and compiled row programs.
   The tile callbacks and dense weighted kernel live in tiles.c. */
#include "xtx_core.h"
#include "xtx_arithmetic.h"
#include "xtx_blocks.h"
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


/* Level l of a factor adds to bucket l of its axis, and column j is
   bucket j+skip. In the natural order the columns may omit the first
   level, and share an axis with those that do not (shift is 1 or 0).
   Any other map has its own axis (shift is -1), where bucket 0 gets the
   rows without a column. No loop over rows ever skips one. Other maps
   must agree everywhere to share an axis. Identity is local to this
   binding. */
typedef struct encoding {
    const void *axis;
    const int *map;
    int domain, width, shift;
    int buckets, skip;
    int *bucket;    /* of each level, or NULL to check the map at each row */
    struct partition *of;
    int used;       /* a pass reads `indices`, and not the levels alone */
    int *indices;   /* by worker, the bucket of each row of a block */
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
    struct partition **part;  /* .. of it, and the bucket of each combination of levels */
    int *table;               /* .. if there are few enough */
    encoding *maps;
    int *levels;           /* by worker, the codes of a block from zero */
    struct partition *next;
    unsigned char design[XTX_EXPR_MAX];
} partition;

/* The plan is independent of tile size, matrix storage and result count.
   One immutable dependency closure feeds every worker. */
typedef struct {
    int nd, nc, nodes, threads, status, propagate, diagonal, groups_checked, block, all;
    long double error_scale;
    const xtx_row_design *design;
    const xtx_row_input *columns;
    const int *ops, *results;
    xtx_partition by;
    double **out;
    xtx_row_selection use;
    partition *partitions;
    unsigned char unpack[XTX_EXPR_MAX], zero[XTX_EXPR_MAX];
    double *direct[XTX_EXPR_MAX];       /* the output that holds the values of a node */
    unsigned char weight[XTX_EXPR_MAX]; /* inputs and ones that only multiply mapped products, which check them */
    enum { COMPLETE, COPY_ROWS, MAPPED, GENERAL, STRIPED } route[XTX_EXPR_MAX];
    xtx_len width[XTX_EXPR_MAX]; /* output cells per group, independent of compact scratch */
    xtx_len offset[XTX_EXPR_MAX+1];
    struct product_plan *plan[XTX_EXPR_MAX];  /* of a MAPPED result */
    struct linear *linear[XTX_EXPR_MAX];      /* of a projection */
    struct quadratic *quadratic[XTX_EXPR_MAX];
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
    int step;   /* between the coefficients of successive levels */
    const double *value, *local;
} row_column;

static inline const double *column_values(const row_column *c, xtx_len first)
{
    return c->local ? c->local : c->value ? c->value+first : NULL;
}

/* Values to compute by block: products of variables, and scaled columns.
   Terms with the same numeric part share them. */
typedef struct {
    const sterm *term;
    int at;     /* its first column in the buffer of the panel */
    int plain;  /* no column with levels uses it */
} shared_product;

typedef struct {
    row_column *columns;
    int active;
    /* Numeric columns (`plains`) have a position in a packed block, and
       those of ones share it. Columns with levels come after: column i is
       plain[slot[i]], or levelled[slot[i]-dense]. */
    int plains, dense, *slot, *plain, *levelled;
    double *pack;       /* lead x dense values, from row `packed` */
    xtx_len lead, packed;
    const double *matrix;  /* all columns in place, `lead` apart */
    int unchecked;         /* values of any range, or not finite, */
    int *value_of, values; /* .. and the columns that hold them all: */
    int levelled_values;   /* first those that columns with levels use */
    int late;              /* compute the others one column at a time */
    int score_width;
    double support;  /* largest mean support of a signed column, zero for plain maps */
    const shared_product *products;
    int nproducts, width;  /* width: columns of `local` */
    double *local;
    double *gather;     /* entries and coefficients of one row */
    double *most;       /* by column, the largest size in this block, or -1 */
    double *work;       /* of a quadratic form */
    const xtx_rows *terms;
    const xtx_jrows *view;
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

static partition *bind_partition(row_pass *p, xtx_partition rows, int design)
{
    partition *q = p->partitions;
    while (q && (q->crossed || !xtx_same_partition(q->rows,rows))) q = q->next;
    if (!q) {
        q = xtx_alloc(1,sizeof(*q));
        *q = (partition){.rows=rows,.next=p->partitions};
        p->partitions = q;
    }
    q->design[design] = 1;
    return q;
}

static const encoding *bind_crossing(row_pass *p, const sterm *t, xtx_len n, int design)
{
    partition *q = p->partitions;
    while (q && !same_crossing(q->crossed,t,n)) q = q->next;
    if (!q) {
        q = xtx_alloc(1,sizeof(*q));
        *q = (partition){.rows={.n=n},.crossed=t,.part=xtx_alloc(t->nf,sizeof(*q->part))};
        double cells = 1;
        for (int f = 0; f < t->nf; f++) cells *= t->nrc[f];
        if (4*cells <= n) {
            /* The table costs little beside the rows. */
            q->table = xtx_alloc((size_t)cells,sizeof(int));
            for (int k = 0; k < cells; k++) {
                int index = 0, missing = 0, rest = k;
                for (int f = 0, step = 1; f < t->nf; step *= t->fnc[f++]) {
                    int j = t->cmap[f][rest%t->nrc[f]];
                    if (j >= t->fnc[f]) xtx_error("Invalid level map.");
                    missing |= j < 0;
                    index += j*step;
                    rest /= t->nrc[f];
                }
                q->table[k] = missing ? 0 : index+1;
            }
        }
        q->maps = xtx_alloc(1,sizeof(encoding));
        *q->maps = (encoding){.axis=q,.width=t->kc,.shift=-1,.buckets=t->kc+1,.skip=1,.of=q};
        for (int f = 0; f < t->nf; f++) q->part[f] = bind_partition(p,xtx_membership(t,f,n),design);
        q->next = p->partitions;
        p->partitions = q;
    }
    q->design[design] = 1;
    for (int f = 0; f < t->nf; f++) q->part[f]->design[design] = 1;
    return q->maps;
}

/* A map read once per level needs no check at each row. */
static int *level_buckets(const int *map, int domain, int width, xtx_len n)
{
    if (domain > n) return NULL;
    int *bucket = xtx_alloc(domain ? domain : 1,sizeof(int));
    for (int i = 0; i < domain; i++) {
        if (map[i] >= width) return NULL;
        bucket[i] = map[i] < 0 ? 0 : map[i]+1;
    }
    return bucket;
}

static const encoding *bind_encoding(row_pass *p, const sterm *t, xtx_len n, int design)
{
    if (t->nf > 1) return bind_crossing(p,t,n,design);
    xtx_partition rows = xtx_membership(t,0,n);
    partition *q = bind_partition(p,rows,design);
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
    *e = (encoding){.axis=axis,.map=map,.domain=rows.domain,.width=width,.shift=shift,.next=q->maps,
                    .buckets=shift >= 0 ? rows.domain : width+1,.skip=shift >= 0 ? shift : 1,
                    .bucket=shift >= 0 ? NULL : level_buckets(map,rows.domain,width,n),.of=q};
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

static void index_columns(row_panel *x)
{
    x->slot = xtx_alloc((size_t)x->active,sizeof(int));
    x->plain = xtx_alloc((size_t)x->active,sizeof(int));
    x->levelled = xtx_alloc((size_t)x->active,sizeof(int));
    int ones = -1, levels = 0;
    x->dense = x->plains = 0;
    for (int i = 0; i < x->active; i++) {
        const row_column *c = x->columns+i;
        if (c->levels) {
            x->levelled[levels++] = i;
            continue;
        }
        x->plains++;
        if (!c->value && ones >= 0) {
            x->slot[i] = ones;
            continue;
        }
        if (!c->value) ones = x->dense;
        x->plain[x->dense] = i;
        x->slot[i] = x->dense++;
    }
    for (int k = 0; k < levels; k++) x->slot[x->levelled[k]] = x->dense+k;
    if (!x->unchecked) return;
    x->value_of = xtx_alloc((size_t)x->active,sizeof(int));
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < x->active; i++) {
            const row_column *c = x->columns+i;
            int seen = !c->value || (c->levels != NULL) == pass;
            /* Slopes often repeat the value of another column. */
            for (int k = 0; k < (pass ? x->levelled_values : x->values) && !seen; k++)
                seen = x->columns[x->value_of[k]].value == c->value;
            if (!seen) x->value_of[x->values++] = i;
        }
        if (!pass) x->levelled_values = x->values;
    }
}

/* A matrix is a design of numeric columns. The caller owns its values. */
static void matrix_panel(row_panel *x, const xtx_row_design *d)
{
    x->active = d->p;
    x->columns = xtx_alloc(d->p,sizeof(row_column));
    for (int j = 0; j < d->p; j++) x->columns[j] = (row_column){.col=j,.value=d->matrix+j*d->n};
    x->matrix = d->matrix;
    x->unchecked = !d->validated;
    x->score_width = d->p;
    index_columns(x);
}

/* A scale of its own needs no product: an indicator takes its values. */
static const double *scale_vector(const xtx_row_design *d)
{
    return d->scales == 1 && d->scale->n == d->n ? d->scale->v : NULL;
}

static int panel_columns(row_pass *p, row_panel *x, const sctx *design)
{
    x->columns = xtx_alloc(x->active,sizeof(row_column));
    /* Check the whole encoding before publishing any shared membership.
       Never build a level expansion larger than the row domain. */
    double budget = XTX_RED_MAX_BYTES/p->nd;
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
    return 1;
}

static void bind_columns(row_pass *p, row_panel *x, const sctx *design, int id, int block)
{
    const xtx_row_design *d = p->design+id;
    const double *scale = scale_vector(d);
    x->unchecked = !d->validated || d->scales;
    shared_product *products = xtx_alloc(design->nt,sizeof(*products));
    int count = 0, *shared = xtx_alloc(design->nt,sizeof(int));
    for (int j = 0; j < design->nt; j++) {
        const sterm *t = design->t+j;
        shared[j] = -1;
        if (t->nn < 2 && (!d->scales || (!t->nn && scale))) continue;
        int k = 0;
        while (k < count && !same_product(products[k].term,t)) k++;
        if (k == count) {
            products[count++] = (shared_product){t,x->width,1};
            x->width += t->ns;
        }
        if (t->nf) products[k].plain = 0;
        shared[j] = products[k].at;
    }
    x->products = products;
    x->nproducts = count;
    if (count) x->local = xtx_alloc((size_t)x->width*block,sizeof(double));
    row_column *c = x->columns;
    for (int j = 0; j < design->nt; j++) {
        const sterm *t = design->t+j;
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
                                .value=local ? local : t->nn ? t->num[0]+design->n*u : scale};
        }
    }
    index_columns(x);
}

static int decode_levels(const partition *q, xtx_len at, int m, size_t start, int all)
{
    int *restrict level = q->levels+start;
    if (q->table) {
        /* The levels of the components are already there. */
        if (!q->maps->used && !all) return 1;
        int *restrict index = q->maps->indices+start;
        memcpy(level,q->part[0]->levels+start,(size_t)m*sizeof(int));
        for (int f = 1, step = q->crossed->nrc[0]; f < q->crossed->nf; step *= q->crossed->nrc[f++])
            xtx_add_index(level,q->part[f]->levels+start,step,m);
        for (int i = 0; i < m; i++) index[i] = q->table[level[i]];
        return 1;
    }
    if (q->crossed) {
        /* Compute output offsets directly in this worker's panel. No
           table over the Cartesian domain or per-observation joint key.
           Check every code even if an earlier map omitted this row. */
        const sterm *t = q->crossed;
        int *restrict index = q->maps->indices+start, stride = 1, bad = 0;
        for (int f = 0; f < t->nf; stride *= t->fnc[f++]) {
            xtx_partition axis = xtx_membership(t,f,q->rows.n);
            if (!xtx_block_levels(level,axis.codes+at,axis.origin,axis.domain,m)) return 0;
            const int *map = t->cmap[f];
            for (int i = 0; i < m; i++) {
                int j = map[level[i]], base = f ? index[i] : 0;
                bad |= j >= t->fnc[f];
                index[i] = (j < 0) | (base < 0) ? -1 : base+j*stride;
            }
        }
        for (int i = 0; i < m; i++) index[i]++;
        return !bad;
    }
    if (!xtx_block_levels(level,q->rows.codes+at,q->rows.origin,q->rows.domain,m)) return 0;
    for (const encoding *e = q->maps; e; e = e->next) {
        if (e->shift >= 0 || (!e->used && !all)) continue;   /* its buckets are the levels */
        int *restrict index = e->indices+start, bad = 0;
        if (e->bucket) {
            for (int i = 0; i < m; i++) index[i] = e->bucket[level[i]];
            continue;
        }
        for (int i = 0; i < m; i++) {
            int k = e->map[level[i]];
            bad |= k >= e->width;
            index[i] = k < 0 ? 0 : k+1;
        }
        if (bad) return 0;
    }
    return 1;
}

/* ------------------------------------------------------------------------
   Products of mapped designs

   The result of X' diag(w) Y is a set of blocks. Numeric columns meet in
   one block that BLAS computes on tiles of rows. A factor meets all the
   numeric columns at once, one whole row added at its level. Two factors
   meet in a table of their levels. A group is one more index of a table.
   Pairs of columns whose sums are the same share them.

   Every block adds first, and bounds its error afterwards (read_cell()).
   A cell that fails is computed again from the original operands, with
   compensation, and at last exactly (repair_product()).
   ------------------------------------------------------------------------ */

/* A numeric operand: one column of a side, or ones (column < 0). */
typedef struct { int side, column; } operand;

/* Sums of u*v by level: of no factor, one, or two, and by group. */
typedef struct {
    enum { UNPLACED, COUNT, SPLIT, TABLE, ROWS, DERIVED } kind;
    const encoding *axis[2];
    /* The levels of `parts` factors, where those identify the cells. Such a
       set has the sums of any set with fewer factors, or of their maps. */
    partition **part;
    int parts;
    int derived, source;   /* adds the cells of the source, and not rows */
    int pair, next;        /* sets with the same values */
    operand value[2];
    xtx_len cells;         /* of one group */
    xtx_len base;          /* in the storage of a worker, in doubles */
    int term;              /* SPLIT: its products */
    int job, at;           /* ROWS: the block and the column */
    int *slot;             /* cells under repair, or NULL */
} cell_set;

/* Numeric columns `first`.. of a side, by level, times `scale`. */
typedef struct {
    int side, first, width, stride, buckets, rounded;
    const encoding *axis;
    operand scale;
    xtx_len base, mass;
} row_job;

typedef struct {
    int id;
    int diagonal;          /* both columns have the levels of one axis */
    xtx_len step[2];       /* between levels of the first and second column */
} cell_ref;

/* A column whose values are all multiples of 2^grid below 2^top has exact
   products and sums, zeros included, when these ranges fit 53 bits. */
typedef struct { int known, off, top, grid; } grid_range;

typedef struct {
    int exponent, moves;   /* of the split, and how often it changed */
    double tail;           /* sum of the |low parts| */
    double most;
    int positive, negative;
} term_state;

/* What one worker adds up for a result. */
typedef struct {
    double *cells;
    double *sum, *error;   /* of the pairs of numeric columns, by tile */
    double *norms[2];      /* sum of |w| x^2 of the numeric columns */
    int mixed;             /* the norms are added up, not read from a diagonal */
    int tiled;             /* the sums of tiles have started */
    int irregular;         /* a product can have underflowed, */
    double most;           /* .. and then this multiplied the loss at most */
    int nonfinite;
    xtx_extent weight;
    grid_range *grid[2], *scales, weights;
    term_state *terms;
    double *moved, *bound; /* by set, of SPLIT: |sums| that moved to low parts */
    xtx_len rows;
} product_state;

typedef struct product_plan {
    const row_panel *side[2];
    int same, unit, diagonal, weighted, grouped, groups, excluded, depth, bits, logn;
    /* Numeric columns by numeric columns: tiles for BLAS, or one dot product
       for each pair where they are vectors. */
    enum { NO_BLOCK, TILES, DOTS } block_kind;
    int tile;              /* rows */
    int lazy;              /* look at the range of a column only if its dot is doubtful */
    int lazy_weight;       /* and at that of the weight, which has no other use */
    enum xtx_effort effort; /* of dot products */
    int deferred[2];       /* or if the norms of the columns of a side do not vouch for it */
    int factors;           /* of a product: columns and the weight */
    int width, workers, block, overflow;
    long double error_scale;
    int nsets, njobs, nterms;
    cell_set *sets;
    row_job *jobs;
    operand (*terms)[2];
    int *uses;             /* by term, the sets that add it */
    cell_ref *level[2], *plain;
    int in_place;            /* the sums of tiles are in the result */
    int split;               /* threads that share the columns of each tile, and not the rows */
    xtx_len tile_base, rows, total;  /* rows of a worker, and all of them */
    double size, tiles;      /* doubles for a worker, and those of numeric pairs among them */
    product_state *states;
    xtx_keyset keys, pairs;
    int *last;             /* by pair of values, the last set that others can use */
    /* repair */
    int *slot, tier;       /* slot: of the numeric block */
    int marked[2], limit;  /* cells of sets, and of the numeric block */
    void **fixes[2];       /* by worker: xtx_dot and xtx_wide, or xtx_exact */
} product_plan;

/* The one column of a sum without a second design. */
static const row_column unit_column;
static int unit_plain;
static const row_panel unit_panel = {.columns=(row_column *)&unit_column,.active=1,.plains=1,.dense=1,
                                     .slot=&unit_plain,.plain=&unit_plain};

static const row_column *operand_column(const row_panel *const *side, operand u)
{
    return u.column < 0 ? &unit_column : side[u.side]->columns+u.column;
}

static uintptr_t operand_id(const product_plan *q, operand u)
{
    return (uintptr_t)operand_column(q->side,u)->value;
}

static int cell_key(product_plan *q, const encoding *a, const encoding *b, operand u, operand v)
{
    if (a && b && a->axis == b->axis) b = NULL;
    if (!a) { a = b; b = NULL; }
    if (b && (uintptr_t)b->axis < (uintptr_t)a->axis) {
        const encoding *e = a; a = b; b = e;
    }
    uintptr_t x = operand_id(q,u), y = operand_id(q,v);
    uintptr_t key[] = {a ? (uintptr_t)a->axis : 0,b ? (uintptr_t)b->axis : 0,x < y ? x : y,x < y ? y : x};
    int seen = q->keys.n, id = xtx_keyset_id(&q->keys,key,4);
    if (id == seen) {
        q->sets[id] = (cell_set){.axis={a,b},.value={u,v},
            .cells=(a ? (xtx_len)a->buckets : 1)*(b ? b->buckets : 1)};
        q->nsets = id+1;
    }
    return id;
}

static int value_pair(product_plan *q, operand u, operand v)
{
    uintptr_t x = operand_id(q,u), y = operand_id(q,v), key[] = {x < y ? x : y,x < y ? y : x};
    int seen = q->pairs.n, id = xtx_keyset_id(&q->pairs,key,2);
    if (id == seen) q->last[id] = -1;
    return id;
}

/* All cells of a split table share a bound. With n products of magnitude up
   to M, the low parts are below n M 2^-51 and their sums are off by less than
   B = n^3 M 2^-103. A cell of m products of both signs, spread like M/4, is
   then within 2^26 B of zero, and so in doubt, with probability
   n^3 2^-75/sqrt(m). If no such cell is expected, its additions are the
   cheapest. Otherwise each cell has a bound of its own. */
static int shared_bound(const product_plan *q, double cells)
{
    double n = (double)q->total, filled = fmin(cells,n);
    return filled*n*n*n*0x1p-75 < sqrt(n/filled);
}

static void place_cells(product_plan *q, cell_set *c)
{
    if (c->kind != UNPLACED) return;
    double cells = (double)c->cells*(q->groups+q->excluded);
    int ones = !operand_id(q,c->value[0]) && !operand_id(q,c->value[1]) && !q->weighted;
    c->base = (xtx_len)fmin(q->size,(double)PTRDIFF_MAX/2);
    if (ones) {
        c->kind = COUNT;
        q->size += 2*cells;
    } else if (!shared_bound(q,cells)) {
        c->kind = TABLE;
        q->size += 3*cells;
    } else {
        c->kind = SPLIT;
        q->size += 2*cells;
        uintptr_t x = operand_id(q,c->value[0]), y = operand_id(q,c->value[1]);
        int t = 0;
        for (; t < q->nterms; t++) {
            uintptr_t a = operand_id(q,q->terms[t][0]), b = operand_id(q,q->terms[t][1]);
            if ((a == x && b == y) || (a == y && b == x)) break;
        }
        if (t == q->nterms) {
            memcpy(q->terms[q->nterms++],c->value,sizeof(c->value));
            q->uses[t] = 0;
        }
        q->uses[t]++;
        c->term = t;
    }
}

/* Does the block of numeric columns have the cells of the result? */
static int in_order(const row_panel *x)
{
    if (x->active != x->dense) return 0;
    for (int i = 0; i < x->active; i++) if (x->columns[i].col != i) return 0;
    return 1;
}

static void place_block(product_plan *q, int kind, double cells)
{
    q->block_kind = kind;
    q->tile_base = (xtx_len)fmin(q->size,(double)PTRDIFF_MAX/2);
    q->in_place = kind == TILES && !q->grouped && in_order(q->side[0]) && in_order(q->side[1]);
    q->tiles = cells*(kind == DOTS ? sizeof(xtx_wide)/sizeof(double) : q->in_place ? 1 : 2);
    q->size += q->tiles;
}

/* The factors whose levels decide the buckets of an encoding. Returns their
   number with those already in `part`, or -1 if they are too many. */
static int add_parts(const encoding *e, partition **part, int count)
{
    if (!e) return count;
    partition *q = e->of;
    if (q->crossed && !q->table) return -1;
    for (int f = 0; f < (q->crossed ? q->crossed->nf : 1); f++) {
        partition *one = q->crossed ? q->part[f] : q;
        int k = 0;
        while (k < count && part[k] != one) k++;
        if (k == count) part[count++] = one;
    }
    return count;
}

/* The values and the factors that tell which sets hold the sums of others. */
static void describe_set(product_plan *q, cell_set *c)
{
    int room = 0;
    for (int k = 0; k < 2; k++) if (c->axis[k]) room += c->axis[k]->of->crossed ? c->axis[k]->of->crossed->nf : 1;
    c->part = xtx_alloc((size_t)room+1,sizeof(*c->part));
    c->pair = value_pair(q,c->value[0],c->value[1]);
    c->parts = add_parts(c->axis[0],c->part,0);
    if (c->parts >= 0) c->parts = add_parts(c->axis[1],c->part,c->parts);
}

static void publish(product_plan *q, int id)
{
    cell_set *c = q->sets+id;
    c->next = q->last[c->pair];
    q->last[c->pair] = id;
}

/* Numeric columns lo .. hi-1 of a side by the levels of one factor (or by
   group alone). A full vector of columns is worth adding whole rows. */
static void request_rows(product_plan *q, int side, const encoding *axis, operand scale,
                         int lo, int hi, cell_ref *out, int step)
{
    const row_panel *x = q->side[side];
    int first = -1, last = -1, missing = 0;
    /* Counting alone can spare the column of ones, and with it a vector. */
    int alone = !q->weighted && !operand_id(q,scale) && hi-lo > 1 && !x->columns[x->plain[lo]].value &&
        xtx_padded(hi-lo-1) < xtx_padded(hi-lo);
    for (int k = lo; k < hi; k++) {
        int id = cell_key(q,axis,NULL,scale,(operand){side,x->plain[k]});
        out[(xtx_len)k*step] = (cell_ref){.id=id,.step={1,0}};
        if (q->sets[id].kind != UNPLACED || (alone && k == lo)) continue;
        if (!missing++) first = k;
        last = k;
    }
    if (missing < XTX_BLOCK_LANES) return;
    if (axis) ((encoding *)axis)->used = 1;
    int width = last-first+1, stride = xtx_table_stride(width), buckets = axis ? axis->buckets : 1;
    double rows = (double)buckets*(q->groups+q->excluded);
    int factors = q->weighted+(operand_id(q,scale) != 0);
    row_job *job = q->jobs+q->njobs;
    *job = (row_job){.side=side,.first=first,.width=width,.stride=stride,.buckets=buckets,
        .axis=axis,.scale=scale,.rounded=q->unit ? factors > 1 : factors > 0,
        .base=(xtx_len)fmin(q->size,(double)PTRDIFF_MAX/2),
        .mass=(xtx_len)fmin(q->size+rows*2*stride,(double)PTRDIFF_MAX/2)};
    q->size += rows*(2.*stride+1);
    for (int k = first; k <= last; k++) {
        cell_set *c = q->sets+out[(xtx_len)k*step].id;
        if (c->kind != UNPLACED) continue;
        c->kind = ROWS;
        c->job = q->njobs;
        c->at = k-first;
        describe_set(q,c);
        if (c->parts >= 0 && (!axis || axis->shift >= 0)) publish(q,out[(xtx_len)k*step].id);
        else c->parts = 0;
    }
    q->njobs++;
}

/* Sums by fewer levels can add the cells of a table, or the rows again. Each
   takes one addition in two parts. */
static int fewer_cells(const product_plan *q, double cells)
{
    return cells*(q->groups+q->excluded) < q->rows;
}

/* A set with the values of a pair and all of these factors. */
static int find_source(const product_plan *q, int pair, partition *const *part, int parts)
{
    for (int id = q->last[pair]; id >= 0; id = q->sets[id].next) {
        const cell_set *s = q->sets+id;
        int found = 0;
        for (int i = 0; i < parts; i++) for (int k = 0; k < s->parts; k++) found += part[i] == s->part[k];
        if (found == parts && fewer_cells(q,(double)s->cells)) return id;
    }
    return -1;
}

/* Does the set have only factors of the other one, and the same values? */
static int within(const cell_set *c, const cell_set *other)
{
    if (c->kind != UNPLACED || c->pair != other->pair || c->parts < 0) return 0;
    for (int k = 0; k < c->parts; k++) {
        int i = 0;
        while (i < other->parts && other->part[i] != c->part[k]) i++;
        if (i == other->parts) return 0;
    }
    return 1;
}

/* One pass over the rows serves all sets of the same values whose factors
   are among those of another one. Those with the most factors come first. */
static void place_sets(product_plan *q)
{
    int count = q->nsets, most = 0;
    for (int i = 0; i < count; i++) {
        cell_set *c = q->sets+i;
        if (c->kind != UNPLACED) continue;
        describe_set(q,c);
        if (c->parts > most) most = c->parts;
    }
    for (int parts = most; parts >= -1; parts--) for (int i = 0; i < count; i++) {
        cell_set *c = q->sets+i;
        if (c->kind != UNPLACED || c->parts != parts) continue;
        int source = parts < 0 ? -1 : find_source(q,c->pair,c->part,parts), raw = parts >= 0, crossed = 0;
        for (int k = 0; k < 2; k++) if (c->axis[k]) {
            raw &= c->axis[k]->shift >= 0;
            crossed |= c->axis[k]->of->crossed != NULL;
        }
        if (source < 0 && parts >= 0 && crossed) {
            /* The joint levels of a crossed factor can be a set of their own.
               Workers clear, fill and merge it, and then its cells are added
               for each user. Without it they do the same with the larger table
               of the crossed factor, and other users take one more pass. */
            double cells = 1, groups = q->groups+q->excluded;
            int users = 0;
            for (int k = 0; k < parts; k++) cells *= c->part[k]->rows.domain;
            for (int j = 0; j < count; j++) users += within(q->sets+j,c);
            if ((2+users)*cells*groups < (users > 1)*(double)q->rows + c->cells*groups) {
                uintptr_t key[] = {(uintptr_t)c,1,0};
                source = xtx_keyset_id(&q->keys,key,3);
                q->sets[source] = (cell_set){.value={c->value[0],c->value[1]},.cells=(xtx_len)cells,
                                             .part=c->part,.parts=parts,.pair=c->pair};
                q->nsets = source+1;
                place_cells(q,q->sets+source);
                publish(q,source);
            }
        }
        if (source >= 0) {
            c->kind = DERIVED;
            c->derived = 1;
            c->source = source;
            c->base = (xtx_len)fmin(q->size,(double)PTRDIFF_MAX/2);
            q->size += 3.*c->cells*(q->groups+q->excluded);
            continue;
        }
        place_cells(q,c);
        for (int k = 0; k < 2; k++) if (c->axis[k]) ((encoding *)c->axis[k])->used = 1;
        if (raw) publish(q,i);
        else c->parts = 0;
    }
}

static const row_column *level_column(const row_panel *x, int k)
{
    return x->columns+x->levelled[k];
}

/* Blocks of a result and where the sums of each pair of columns are. The
   plan depends on the structure of the operands alone, never on values.
   Returns zero if a worker's sums would not fit `capacity` bytes. */
/* Tiles and sums over rows bound their errors by the norms of columns. A
   norm also shows a value that is not finite, or far from one. Without
   another use of these values, their ranges can wait for a doubt. */
static void defer_ranges(product_plan *q)
{
    for (int k = 0; k < (q->same ? 1 : 2); k++) {
        const row_panel *x = q->side[k];
        int used = q->block_kind == TILES;
        for (int j = 0; j < q->njobs; j++) used |= q->jobs[j].side == k;
        q->deferred[k] = used && q->block_kind != DOTS && !x->nproducts && x->values > x->levelled_values;
    }
    for (int i = 0; i < q->nsets; i++) {
        const cell_set *c = q->sets+i;
        if (c->kind == ROWS || c->kind == DERIVED) continue;
        for (int k = 0; k < 2; k++) {
            operand v = c->value[k];
            if (v.column < 0) continue;
            int side = q->same ? 0 : v.side;
            const row_column *column = q->side[side]->columns+v.column;
            if (column->value && !column->levels) q->deferred[side] = 0;
        }
    }
}

static product_plan *plan_product(const row_panel *x, const row_panel *y, int diagonal, int weighted,
                                  xtx_partition by, int workers, double capacity)
{
    xtx_len n = by.n;
    int same = x == y, unit = !y;
    if (unit) y = &unit_panel;
    int nx = x->active, ny = y->active, fx = nx-x->plains, fy = ny-y->plains;
    int grouped = by.codes != NULL;
    product_plan *q = xtx_alloc(1,sizeof(*q));
    *q = (product_plan){.side={x,y},.tile=xtx_tile_height(n),.same=same,.unit=unit,.diagonal=diagonal,.weighted=weighted,.grouped=grouped,
                        .groups=by.domain,.excluded=by.omit_zero != 0,.rows=n/workers,.total=n,
                        .factors=weighted+(unit && !diagonal ? 1 : 2),.width=1,.effort=XTX_USUAL};
    /* Pairs with a level, then those of numeric columns by group. */
    double pairs = (double)fx*(y->dense+fy) + (same ? 0 : (double)fy*x->dense);
    double numeric = diagonal ? x->dense : (double)x->dense*y->dense;
    int block = !grouped && numeric > 0;
    if (!block) pairs += numeric;
    if (pairs*2*sizeof(*q->sets) > capacity) return NULL;
    /* Numeric columns may need no pass of their own: the sum of all rows is
       also that of any set with their values. Each pair with a level has one
       pair of values, so there must be as many of them. */
    int few = numeric <= pairs;
    size_t count = (size_t)pairs+(block && few ? (size_t)numeric : 0)+1;
    /* A set can need another one to derive from. */
    q->sets = xtx_alloc(2*count,sizeof(*q->sets));
    q->terms = xtx_alloc(count,sizeof(*q->terms));
    q->uses = xtx_alloc(count,sizeof(int));
    q->last = xtx_alloc(count,sizeof(int));
    q->pairs = xtx_keyset_new((xtx_len)count,2*(xtx_len)count);
    q->jobs = xtx_alloc((size_t)fx+fy+y->dense+1,sizeof(*q->jobs));
    q->keys = xtx_keyset_new(2*(xtx_len)count,8*(xtx_len)count);
    int slots = y->dense+fy;
    q->level[0] = xtx_alloc((size_t)fx*slots+1,sizeof(cell_ref));
    q->level[1] = same ? q->level[0] : xtx_alloc((size_t)fy*x->dense+1,sizeof(cell_ref));
    const operand ones = {0,-1};
    if (diagonal) {
        /* Each column with itself. */
        q->plain = xtx_alloc((size_t)x->dense+1,sizeof(cell_ref));
        for (int k = 0; k < fx; k++) {
            operand u = {0,x->levelled[k]};
            int id = cell_key(q,level_column(x,k)->levels,NULL,u,u);
            q->level[0][k] = (cell_ref){.id=id,.step={1,0}};
        }
        if (grouped) for (int k = 0; k < x->dense; k++) {
            operand u = {0,x->plain[k]};
            int id = cell_key(q,NULL,NULL,u,u);
            q->plain[k] = (cell_ref){.id=id};
        } else {
            q->plain = NULL;
            place_block(q,DOTS,numeric);
        }
        place_sets(q);
        return q->size*sizeof(double) > capacity ? NULL : q;
    }
    /* Indicators first: their rows hold the sums of numeric columns that
       interactions need again. */
    for (int slope = 0; slope < 2; slope++) {
        for (int k = 0; k < fx; k++) {
            const row_column *a = level_column(x,k);
            if ((a->value != NULL) == slope)
                request_rows(q,1,a->levels,(operand){0,x->levelled[k]},0,y->dense,q->level[0]+(xtx_len)k*slots,1);
        }
        if (!same) for (int k = 0; k < fy; k++) {
            const row_column *b = level_column(y,k);
            if ((b->value != NULL) == slope)
                request_rows(q,0,b->levels,(operand){1,y->levelled[k]},0,x->dense,q->level[1]+(xtx_len)k*x->dense,1);
        }
    }
    for (int i = 0; i < fx; i++) for (int j = same ? i : 0; j < fy; j++) {
        const encoding *a = level_column(x,i)->levels, *b = level_column(y,j)->levels;
        int id = cell_key(q,a,b,(operand){0,x->levelled[i]},(operand){1,y->levelled[j]});
        const cell_set *c = q->sets+id;
        cell_ref r = {.id=id,.diagonal=a->axis == b->axis,.step={1,0}};
        if (!r.diagonal) {
            int swapped = c->axis[0]->axis != a->axis;
            r.step[swapped] = 1;
            r.step[!swapped] = c->axis[0]->buckets;
        }
        q->level[0][(xtx_len)i*slots+y->dense+j] = r;
    }
    place_sets(q);
    if (q->size*sizeof(double) > capacity) return NULL;
    if (numeric > 0) {
        int found = few;
        if (found || grouped) q->plain = xtx_alloc((size_t)numeric,sizeof(cell_ref));
        for (int j = 0; j < y->dense && found; j++) for (int i = 0; i < (same ? j+1 : x->dense) && found; i++)
            found = find_source(q,value_pair(q,(operand){0,x->plain[i]},(operand){1,y->plain[j]}),NULL,0) >= 0;
        for (int j = 0; j < y->dense && found; j++) for (int i = 0; i < (same ? j+1 : x->dense); i++) {
            int id = cell_key(q,NULL,NULL,(operand){0,x->plain[i]},(operand){1,y->plain[j]});
            q->plain[i+(xtx_len)x->dense*j] = (cell_ref){.id=id};
        }
        if (!found && grouped) for (int j = 0; j < y->dense; j++) {
            operand v = {1,y->plain[j]};
            request_rows(q,0,NULL,unit ? ones : v,0,same ? j+1 : x->dense,q->plain+(xtx_len)x->dense*j,1);
        } else if (!found) {
            q->plain = NULL;
            place_block(q,unit || numeric == 1 ? DOTS : TILES,numeric);
            q->lazy = unit;
        }
        place_sets(q);
    }
    defer_ranges(q);
    /* A single worker needs no more than another copy of the result. */
    if (q->in_place && workers == 1) return q;
    return (q->size+(q->in_place ? numeric : 0))*sizeof(double) > capacity ? NULL : q;
}

static int log2_above(double x)
{
    int e;
    return frexp(x,&e) == 0.5 ? e-1 : e;
}

static void start_product(product_plan *q, const row_pass *p, int workers, int block, double *out)
{
    xtx_len n = p->by.n;
    q->logn = log2_above((double)n);
    q->bits = (DBL_MANT_DIG-1-q->logn)/q->factors;
    q->error_scale = p->error_scale;
    q->depth = q->logn+1;
    q->states = xtx_alloc(workers,sizeof(*q->states));
    int nx = q->side[0]->dense, ny = q->side[1]->dense;
    size_t doubles = (size_t)q->size+2*(size_t)q->nsets+nx+ny;
    for (int t = 0; t < workers; t++) {
        /* The first worker adds in the result itself. */
        size_t copy = q->in_place && t ? (size_t)nx*ny : 0;
        double *at = xtx_alloc(doubles+copy+1,sizeof(double));
        product_state *s = q->states+t;
        *s = (product_state){.cells=at,.weight={INFINITY,0,0,0,1},.most=XTX_VALUE_MOST};
        s->moved = at+(size_t)q->size;
        s->bound = s->moved+q->nsets;
        s->norms[0] = s->bound+q->nsets;
        s->norms[1] = q->same ? s->norms[0] : s->norms[0]+nx;
        if (q->block_kind == TILES) {
            s->error = at+q->tile_base+(q->in_place ? 0 : (size_t)nx*ny);
            s->sum = !q->in_place ? at+q->tile_base : t ? at+doubles : out;
        }
        grid_range *grid = xtx_alloc((size_t)nx+ny+q->njobs+1,sizeof(*grid));
        memset(grid,0,((size_t)nx+ny+q->njobs)*sizeof(*grid));
        s->grid[0] = grid;
        s->grid[1] = q->same ? grid : grid+nx;
        s->scales = grid+nx+ny;
        s->terms = xtx_alloc((size_t)q->nterms+1,sizeof(*s->terms));
        memset(s->terms,0,(size_t)q->nterms*sizeof(*s->terms));
        for (int k = 0; k < q->nterms; k++) s->terms[k].exponent = INT_MIN;
        /* Each worker touches its own pages first (add_product()). */
    }
}

static void observe_grid(grid_range *g, const double *x, int m, int bits)
{
    if (g->off || !x) return;
    if (!g->known) {
        double most = xtx_block_extent(x,m).most;
        if (!(most > 0)) return;
        int e;
        frexp(most,&e);
        g->known = 1;
        g->top = e+1;
        g->grid = g->top-bits;
    }
    if (bits < 1 || !xtx_on_grid(x,m,g->grid,g->top)) g->off = 1;
}

/* The rows of a block as BLAS reads them. Several results can share them. */
static const double *pack_columns(row_panel *x, xtx_len first, int m)
{
    if (x->matrix) return x->matrix+first;
    if (x->packed != first) {
        for (int k = 0; k < x->dense; k++) {
            const double *v = column_values(x->columns+x->plain[k],first);
            double *to = x->pack+(xtx_len)k*x->lead;
            if (v) memcpy(to,v,(size_t)m*sizeof(double));
            else for (int i = 0; i < m; i++) to[i] = 1;
        }
        x->packed = first;
    }
    return x->pack;
}

/* Is a factor of a product far from one? A loss by underflow is below
   DBL_MIN, times at most one other factor. */
static void observe_range(product_state *s, xtx_extent e, double least, double most)
{
    if (e.finite && e.least >= least && e.most <= most) return;
    s->irregular = 1;
    if (e.most > s->most) s->most = e.most;
    s->nonfinite |= !e.finite;
}

/* Buffers of a worker for one block of rows. */
typedef struct {
    int *group, *index, *slot;
    double *tile;
    xtx_terms terms;
} row_scratch;

static void group_index(const row_pass *p, xtx_len first, int m, int *group)
{
    const int *codes = p->by.codes+first;
    if (p->by.omit_zero) for (int i = 0; i < m; i++) group[i] = codes[i] ? codes[i]-1 : p->by.domain;
    else for (int i = 0; i < m; i++) group[i] = codes[i]-1;
}

/* Cell of each row in a set, for m rows from row `at` of the block. NULL if
   all rows share the only cell. */
static const int *cell_index(const row_pass *p, const encoding *a, const encoding *b, xtx_len cells,
                             size_t start, int at, int m, row_scratch *z);

/* The same for the levels of several factors. */
static const int *set_index(const row_pass *p, const cell_set *c, size_t start, int at, int m, row_scratch *z)
{
    if (c->axis[0] || !c->parts) return cell_index(p,c->axis[0],c->axis[1],c->cells,start,at,m,z);
    memcpy(z->index,c->part[0]->levels+start+at,(size_t)m*sizeof(int));
    for (int k = 1, step = c->part[0]->rows.domain; k < c->parts; step *= c->part[k++]->rows.domain)
        xtx_add_index(z->index,c->part[k]->levels+start+at,step,m);
    if (p->by.codes) xtx_add_index(z->index,z->group+at,(int)c->cells,m);
    return z->index;
}

static const int *cell_index(const row_pass *p, const encoding *a, const encoding *b, xtx_len cells,
                             size_t start, int at, int m, row_scratch *z)
{
    const int *level = a ? a->indices+start+at : NULL, *group = z->group+at;
    if (!b && !p->by.codes) return level;
    if (!a && cells == 1) return group;
    int *index = z->index;
    if (level) memcpy(index,level,(size_t)m*sizeof(int));
    else memset(index,0,(size_t)m*sizeof(int));
    if (b) xtx_add_index(index,b->indices+start+at,a->buckets,m);
    if (p->by.codes) xtx_add_index(index,group,(int)cells,m);
    return index;
}

static const double *operand_values(row_panel *const *side, operand u, xtx_len first)
{
    return u.column < 0 ? NULL : column_values(side[u.side]->columns+u.column,first);
}

static xtx_split *split_cells(const product_plan *q, const product_state *s, int id)
{
    return (xtx_split *)(s->cells+q->sets[id].base);
}

static xtx_len all_cells(const product_plan *q, int id)
{
    return q->sets[id].cells*(q->groups+q->excluded);
}

static void regrid_sets(const product_plan *q, product_state *s, int term, int exponent)
{
    term_state *t = s->terms+term;
    if (t->exponent != INT_MIN && t->exponent != exponent) {
        t->moves++;
        for (int i = 0; i < q->nsets; i++) if (q->sets[i].kind == SPLIT && q->sets[i].term == term)
            s->moved[i] += xtx_regrid_split(split_cells(q,s,i),all_cells(q,i),exponent);
    }
    t->exponent = exponent;
}

/* The bounds of the split sums of a worker: one rounding of the low parts
   for each row and move, and the products to second order. */
static void bound_sets(const product_plan *q, product_state *s)
{
    for (int i = 0; i < q->nsets; i++) if (q->sets[i].kind == SPLIT) {
        const term_state *t = s->terms+q->sets[i].term;
        s->bound[i] = DBL_EPSILON*(double)(s->rows+t->moves+2)*(t->tail+s->moved[i])
                    + 4*DBL_EPSILON*DBL_EPSILON*(double)s->rows*t->most;
    }
}

static void add_tiles(const product_plan *q, product_state *s, row_panel *const *side, const double *w,
                      xtx_len first, int m, size_t start, const row_pass *p, row_scratch *z)
{
    const double *pack[2];
    for (int k = 0; k < 2; k++) {
        int used = q->block_kind == TILES;
        for (int j = 0; j < q->njobs; j++) used |= q->jobs[j].side == k;
        pack[k] = !used || q->side[k] == &unit_panel ? NULL : pack_columns(side[k],first,m);
        if (!pack[k] || (k && q->same)) continue;
        for (int c = 0; c < side[k]->dense; c++) observe_grid(s->grid[k]+c,pack[k]+(xtx_len)c*side[k]->lead,m,q->bits);
    }
    observe_grid(&s->weights,w,m,q->bits);
    int nx = q->side[0]->dense, ny = q->side[1]->dense, sweep[2] = {-1,-1};
    for (int j = 0; j < q->njobs; j++) {
        const row_job *job = q->jobs+j;
        const double *u = operand_values(side,job->scale,first);
        observe_grid(s->scales+j,u,m,q->bits);
        /* A pass over all columns can add their squares too. */
        if (!w && !u && !job->first && job->width == side[job->side]->dense) sweep[q->same ? 0 : job->side] = j;
    }
    double scale[XTX_BLOCK_ROWS], size[XTX_BLOCK_ROWS];
    for (int at = 0; at < m; at += q->tile) {
        int rows = m-at < q->tile ? m-at : q->tile;
        const double *h = w ? w+at : NULL;
        if (s->mixed) for (int k = 0; k < (q->same ? 1 : 2); k++)
            if (pack[k] && sweep[k] < 0)
                xtx_block_norms(s->norms[k],pack[k]+at,(int)side[k]->lead,side[k]->dense,h,rows);
        if (q->block_kind == TILES) {
            xtx_tile_product(pack[0]+at,nx,(int)side[0]->lead,q->same ? NULL : pack[1]+at,ny,(int)side[1]->lead,h,
                             rows,!s->tiled,q->split,z->tile,s->sum,s->error);
            s->tiled = 1;
        }
        for (int j = 0; j < q->njobs; j++) {
            const row_job *job = q->jobs+j;
            const row_panel *x = side[job->side];
            const double *u = operand_values(side,job->scale,first), *a = h;
            if (u) {
                u += at;
                for (int i = 0; i < rows; i++) {
                    scale[i] = h ? h[i]*u[i] : u[i];
                    size[i] = fabs(scale[i]*u[i]);
                }
                a = scale;
            } else if (h) for (int i = 0; i < rows; i++) size[i] = fabs(h[i]);
            const int *index = cell_index(p,job->axis,NULL,job->buckets,start,at,rows,z);
            xtx_scatter_columns(s->cells+job->base,s->cells+job->mass,index,a,a ? size : NULL,
                                pack[job->side]+(xtx_len)job->first*x->lead+at,(int)x->lead,job->width,job->stride,rows,
                                !job->rounded,
                                s->mixed && (sweep[0] == j || sweep[1] == j) ? s->norms[job->side] : NULL);
        }
    }
}

static const double *compute_values(const xtx_row_design *d, const row_panel *x, int k, int u,
                                    xtx_len at, int m, double *z);

/* Rows of a column of a panel whose products wait for their use, from row
   `from` of the block. They take turns in the buffer of the first one,
   which stays in cache. */
static const double *late_values(const xtx_row_design *d, const row_panel *x, int column,
                                 xtx_len first, int from, int m, int block)
{
    const row_column *c = x->columns+column;
    if (!c->local) return column_values(c,first)+from;
    int at = (int)((c->local-x->local)/block), k = 0;
    while (at >= x->products[k].at+x->products[k].term->ns) k++;
    if (!x->products[k].plain) return c->local+from;
    int shared = 0;
    while (!x->products[shared].plain) shared++;
    return compute_values(d,x,k,at-x->products[k].at,first+from,m,x->local+(size_t)x->products[shared].at*block);
}

/* Rows at .. at+m-1 of a block in the cells of all sets. A long run of a
   column suits the dot products, but here each row also takes scratch. */
static void add_sets(const row_pass *p, const product_plan *q, product_state *s, row_panel *const *side,
                     const double *w, xtx_extent scale, xtx_len first, int at, int m, size_t start, row_scratch *z)
{
    for (int t = 0; t < q->nterms; t++) {
        term_state *state = s->terms+t;
        const double *f[3] = {w,operand_values(side,q->terms[t][0],first),operand_values(side,q->terms[t][1],first)};
        for (int k = 0; k < 3; k++) if (f[k]) f[k] += at;
        xtx_dot_operands(f,f+1,f+2);
        xtx_terms v = z->terms;
        const xtx_extent *extent = &v.extent;
        if (f[1]) xtx_block_terms(&v,f[0],f[1],f[2],m);
        else {
            v.value = (double *)f[0];
            v.low = NULL;
            if (w && v.value == w+at) extent = &scale;
            else v.extent = xtx_block_extent(v.value,m);
        }
        int e;
        frexp(extent->most,&e);
        if (extent->most > state->most) state->most = extent->most;
        state->positive |= extent->positive;
        state->negative |= extent->negative;
        if (!extent->finite || e+q->depth > DBL_MAX_EXP-4) {
            state->most = INFINITY;
            continue;
        }
        /* One more bit leaves room for the next blocks. Products that are all
           zero, maybe by underflow, still mark their cells. */
        int least = DBL_MIN_EXP+2*DBL_MANT_DIG, exponent = extent->most > 0 && e+q->depth+1 > least ? e+q->depth+1 : least;
        if (exponent-1 > state->exponent) regrid_sets(q,s,t,exponent);
        xtx_block_split(&v,state->exponent,m);
        state->tail += v.tail;
        for (int i = 0; i < q->nsets; i++) {
            const cell_set *c = q->sets+i;
            if (c->kind != SPLIT || c->term != t) continue;
            xtx_scatter_split(split_cells(q,s,i),set_index(p,c,start,at,m,z),v.split,m);
        }
    }
    for (int i = 0; i < q->nsets; i++) {
        const cell_set *c = q->sets+i;
        if (c->kind == COUNT || c->kind == TABLE) {
            const int *index = set_index(p,c,start,at,m,z);
            if (c->kind == COUNT) xtx_scatter_count((xtx_split *)(s->cells+c->base),index,m);
            else {
                const double *x = operand_values(side,c->value[0],first), *y = operand_values(side,c->value[1],first);
                xtx_scatter_dots((xtx_dot *)(s->cells+c->base),index,w ? w+at : NULL,x ? x+at : NULL,y ? y+at : NULL,m);
            }
        }
    }
}

static void add_product(const row_pass *p, const product_plan *q, product_state *s, row_panel *panels,
                        int a, int b, const double *w, xtx_len first, int m, size_t start, row_scratch *z)
{
    row_panel *side[2] = {a < 0 ? (row_panel *)&unit_panel : panels+a,b < 0 ? (row_panel *)&unit_panel : panels+b};
    if (!s->rows) {
        size_t doubles = (size_t)q->size+2*(size_t)q->nsets+q->side[0]->dense+q->side[1]->dense;
        xtx_zero(s->cells,(xtx_len)doubles);
        for (int i = 0; i < q->nsets; i++) if (q->sets[i].kind == SPLIT) xtx_empty_split(split_cells(q,s,i),all_cells(q,i));
        s->mixed = !(q->block_kind == TILES && q->same);
        s->tiled = 0;
    }
    s->rows += m;
    /* The coordinates of a validated column are within 1e50 of one. */
    for (int k = 0; k < (q->same || q->unit ? 1 : 2); k++)
        for (int c = 0; c < (q->lazy || q->deferred[k] ? side[k]->levelled_values : side[k]->values); c++)
        observe_range(s,xtx_block_extent(column_values(side[k]->columns+side[k]->value_of[c],first),m),XTX_VALUE_LEAST,XTX_VALUE_MOST);
    xtx_extent scale = {INFINITY,0,0,0,1};
    if (w && !q->lazy_weight) {
        xtx_extent e = scale = xtx_block_extent(w,m);
        xtx_extent_join(&s->weight,e);
        observe_range(s,e,XTX_WEIGHT_LEAST,XTX_WEIGHT_MOST);
        if (!s->mixed && s->weight.positive && s->weight.negative) {
            /* So far the diagonal is the sum of squares. */
            xtx_len d = q->side[0]->dense;
            for (xtx_len k = 0; k < d; k++) s->norms[0][k] = s->tiled ? fabs(s->sum[k+k*d]+s->error[k+k*d]) : 0;
            s->mixed = 1;
        }
    }
    if (p->by.codes) group_index(p,first,m,z->group);
    if (q->block_kind == DOTS) {
        xtx_wide *cells = (xtx_wide *)(s->cells+q->tile_base);
        const row_panel *x = side[0], *y = q->diagonal ? x : side[1];
        for (int j = 0; j < (q->diagonal ? 1 : y->dense); j++) for (int i = 0; i < x->dense; i++) {
            const double *v = column_values(y->columns+y->plain[q->diagonal ? i : j],first);
            /* A late product is used in the first cache, where it was written. */
            int run = x->late && x->columns[x->plain[i]].local ? XTX_BLOCK_ROWS : m;
            for (int r = 0; r < m; r += run) {
                int rows = m-r < run ? m-r : run;
                const double *u = x->late ? late_values(p->design+a,x,x->plain[i],first,r,rows,p->block)
                                          : column_values(x->columns+x->plain[i],first);
                xtx_wide_dot(cells,w ? w+r : NULL,u,v ? v+r : NULL,rows,q->effort);
            }
            cells++;
        }
    }
    if (q->block_kind == TILES || q->njobs) add_tiles(q,s,side,w,first,m,start,p,z);
    for (int at = 0; q->nsets && at < m; at += XTX_BLOCK_ROWS)
        add_sets(p,q,s,side,w,scale,first,at,m-at < XTX_BLOCK_ROWS ? m-at : XTX_BLOCK_ROWS,start,z);
}

/* ------------------------------------------------------------------------
   Certified cells
   ------------------------------------------------------------------------ */

/* A sum of cells in two parts, and a bound of its error. Zero means exact. */
typedef struct { double sum, error, bound; } estimate;

static void add_estimate(estimate *s, estimate v, int negative)
{
    if (negative) { v.sum = -v.sum; v.error = -v.error; }
    double residual;
    s->sum = xtx_two_sum(s->sum,v.sum,&residual);
    s->bound += v.bound + DBL_EPSILON*(fabs(s->error)+fabs(v.error)+fabs(residual));
    s->error += v.error+residual;
}

/* The value, or NaN if its relative error can exceed the target. */
static inline double finish_estimate(const estimate *s)
{
    double z = s->sum+s->error;
    if (s->bound == 0 && s->error == 0) return fabs(z) <= DBL_MAX ? z : NAN;
    return xtx_dot_accepted(z,(long double)s->bound+DBL_EPSILON*fabs(z)) ? z : NAN;
}

/* Sums of worker v joined to those of the first one. */
static void join_sets(product_plan *q, product_state *s, product_state *v)
{
    for (int t = 0; t < q->nterms; t++) {
        int exponent = s->terms[t].exponent > v->terms[t].exponent ? s->terms[t].exponent : v->terms[t].exponent;
        regrid_sets(q,s,t,exponent);
        regrid_sets(q,v,t,exponent);
    }
    for (int i = 0; i < q->nsets; i++) {
        const cell_set *c = q->sets+i;
        xtx_len cells = all_cells(q,i);
        if (c->kind == TABLE) {
            xtx_dot *to = (xtx_dot *)(s->cells+c->base);
            const xtx_dot *from = (const xtx_dot *)(v->cells+c->base);
            for (xtx_len k = 0; k < cells; k++) xtx_dot_merge(to+k,from+k);
        } else if (c->kind == SPLIT || c->kind == COUNT) {
            xtx_join_split(split_cells(q,s,i),split_cells(q,v,i),cells);
            if (c->kind == COUNT) continue;
            s->moved[i] += v->moved[i];
            s->bound[i] += v->bound[i];
        }
    }
}

static void join_range(grid_range *a, const grid_range *b)
{
    a->off |= b->off;
    if (!b->known) return;
    if (!a->known) { int off = a->off; *a = *b; a->off |= off; return; }
    if (b->top > a->top) a->top = b->top;
    if (b->grid < a->grid) a->grid = b->grid;
}

/* After this the first state holds the sums of all rows, the square roots
   of the norms, and zero exponents for columns of zeros. */
/* Threads for a pass over the cells of the tiles, by column. */
static int cell_threads(const product_plan *q, int threads, int reads)
{
    xtx_len d = q->side[0]->dense, e = q->side[1]->dense;
    return xtx_reduce_threads(threads,e,(double)d*e*reads,0);
}

static void join_tiles(product_plan *q, int workers)
{
    xtx_len d = q->side[0]->dense, e = q->side[1]->dense;
    product_state *s = q->states;
    int j, T = cell_threads(q,workers,workers);
    (void)T;
#ifdef _OPENMP
#pragma omp parallel for if(T > 1) num_threads(T) schedule(static,8)
#endif
    for (j = 0; j < (int)e; j++) for (int t = 1; t < workers; t++) {
        xtx_join_cells(s->sum+j*d,s->error+j*d,s[t].sum+j*d,s[t].error+j*d,q->same ? j+1 : d);
    }
}

static void finish_states(product_plan *q, int workers, int block)
{
    product_state *s = q->states;
    xtx_len d = q->side[0]->dense, e = q->side[1]->dense, groups = q->groups+q->excluded;
    for (int t = 0; t < workers; t++) {
        product_state *v = q->states+t;
        bound_sets(q,v);
        if (!v->mixed) {
            for (xtx_len k = 0; k < d; k++) v->norms[0][k] = fabs(v->sum[k+k*d]+v->error[k+k*d]);
        }
        if (!t) continue;
        join_sets(q,s,v);
        if (q->block_kind == DOTS) for (xtx_len k = 0; k < (q->diagonal ? d : d*e); k++)
            xtx_wide_merge((xtx_wide *)(s->cells+q->tile_base)+k,(const xtx_wide *)(v->cells+q->tile_base)+k);
        for (int j = 0; j < q->njobs; j++) {
            const row_job *job = q->jobs+j;
            xtx_len rows = job->buckets*groups, width = job->stride;
            for (xtx_len r = 0; r < rows; r++) {
                xtx_len at = job->base+2*width*r;
                xtx_join_cells(s->cells+at,s->cells+at+width,v->cells+at,v->cells+at+width,width);
                s->cells[job->mass+r] += v->cells[job->mass+r];
            }
            join_range(s->scales+j,v->scales+j);
        }
        for (int k = 0; k < (q->same ? 1 : 2); k++) for (int c = 0; c < q->side[k]->dense; c++) {
            s->norms[k][c] += v->norms[k][c];
            join_range(s->grid[k]+c,v->grid[k]+c);
        }
        join_range(&s->weights,&v->weights);
        xtx_extent_join(&s->weight,v->weight);
        for (int k = 0; k < q->nterms; k++) {
            term_state *a = s->terms+k;
            const term_state *b = v->terms+k;
            a->tail += b->tail;
            if (b->moves > a->moves) a->moves = b->moves;
            a->most = fmax(a->most,b->most);
            a->positive |= b->positive;
            a->negative |= b->negative;
        }
        s->irregular |= v->irregular;
        s->nonfinite |= v->nonfinite;
        if (v->most > s->most) s->most = v->most;
        if (v->rows > s->rows) s->rows = v->rows;
    }
    /* After the diagonal of each worker was read. */
    if (q->block_kind == TILES && workers > 1) join_tiles(q,workers);
    for (int k = 0; k < (q->same ? 1 : 2); k++)
        for (int c = 0; c < q->side[k]->dense; c++) s->norms[k][c] = sqrt(s->norms[k][c]);
    for (int j = 0; j < q->njobs; j++) {
        const row_job *job = q->jobs+j;
        for (xtx_len r = 0; r < job->buckets*groups; r++) s->cells[job->mass+r] = sqrt(s->cells[job->mass+r]);
    }
}

static int exact_range3(const product_plan *q, const grid_range *a, const grid_range *b)
{
    const grid_range *w = &q->states->weights;
    if (a->off | b->off | w->off) return 0;
    /* A column of zeros has no range, and no error. Two factors can
       underflow where all three would not. */
    int u = a->grid, v = b->grid, z = w->grid;
    return a->top+b->top+w->top + q->logn - (u+v+z) <= DBL_MANT_DIG &&
        u+v+z > DBL_MIN_EXP && u+v > DBL_MIN_EXP && u+z > DBL_MIN_EXP && v+z > DBL_MIN_EXP;
}

/* First order: the roundings of a term and of the sums in a tile, or none
   where products keep their residual. Second order: those of the corrections. */
static double row_bound(const product_plan *q, const row_job *job)
{
    const product_state *s = q->states;
    double depth = (double)(s->rows+q->workers+2)*DBL_EPSILON;
    return (job->rounded ? 4*DBL_EPSILON : 0) + depth*depth;
}

/* What a product can lose by underflow is then multiplied by at most one
   more factor. Ranges that were not recorded are below 1e50. */
static double underflow(const product_plan *q)
{
    const product_state *s = q->states;
    return s->irregular ? (double)q->total*DBL_MIN*fmax(XTX_VALUE_MOST,fmax(s->most,s->weight.most)) : 0;
}

/* The squares of a norm underflow too, and can all be lost where products
   with a larger column are not. */
static void widen_norms(const product_plan *q)
{
    const product_state *s = q->states;
    double lost = sqrt(underflow(q));
    if (lost == 0) return;
    for (int k = 0; k < (q->same ? 1 : 2); k++)
        for (int c = 0; c < q->side[k]->dense; c++) s->norms[k][c] += lost;
    for (int j = 0; j < q->njobs; j++) {
        const row_job *job = q->jobs+j;
        for (xtx_len r = 0; r < job->buckets*(q->groups+q->excluded); r++) s->cells[job->mass+r] += lost;
    }
}

static estimate wide_cell(const product_plan *q, const xtx_wide *d)
{
    return (estimate){d->sum,d->error,d->bound+underflow(q)};
}

static estimate block_cell(const product_plan *q, xtx_len i, xtx_len j)
{
    const product_state *s = q->states;
    xtx_len d = q->side[0]->dense;
    if (q->block_kind == DOTS) return wide_cell(q,(const xtx_wide *)(s->cells+q->tile_base)+i+j*d);
    estimate v = {s->sum[i+j*d],s->error[i+j*d],0};
    if (!exact_range3(q,s->grid[0]+i,s->grid[1]+j))
        /* Each term meets at most one rounding per row of its tile and two
           in the product, of half an epsilon. The rest covers the norms
           and the sums of tiles, which keep their errors. */
        v.bound = (q->tile+16)*(DBL_EPSILON/2)*s->norms[0][i]*s->norms[1][j]+underflow(q);
    return v;
}

/* The bound of sums that were split: a part that all cells of a set share,
   and another relative to the cell, if its terms have one sign. */
typedef struct { double shared, relative; } split_bound;

static split_bound bound_split(const product_plan *q, int id)
{
    const cell_set *c = q->sets+id;
    const product_state *s = q->states;
    if (c->kind == COUNT) return (split_bound){0,0};
    const term_state *t = s->terms+c->term;
    split_bound b = {0,INFINITY};
    if (!(t->most <= DBL_MAX)) return (split_bound){INFINITY,INFINITY};
    /* The bound of a source covers any sum of its cells. Workers and cells
       add up the low parts again. */
    int rows = c->derived ? c->source : id;
    double low = t->tail+s->moved[rows], more = q->workers+(c->derived ? (double)q->sets[rows].cells : 0);
    if (low > 0) {
        b.shared = s->bound[rows]+2*DBL_EPSILON*more*low;
        /* A low part is no larger than its product, nor is a move than the sum. */
        if (!(t->positive && t->negative))
            b.relative = DBL_EPSILON*(s->rows+t->moves+2*more+8)*(t->moves+1);
    }
    return b;
}

static estimate read_split(const xtx_split *d, split_bound b, double lost)
{
    estimate v = {d->high,d->low,b.shared};
    if (xtx_blank_cell(d->high,d->low) && b.shared < INFINITY) return (estimate){0};
    if (b.relative < INFINITY) v.bound = fmin(v.bound,b.relative*fabs(d->high+d->low));
    v.bound += lost;
    return v;
}

static estimate read_cell(const product_plan *q, int id, xtx_len cell)
{
    const cell_set *c = q->sets+id;
    const product_state *s = q->states;
    const double *at = s->cells+c->base;
    estimate v = {0};
    if (c->kind == DERIVED) v = (estimate){at[3*cell],at[3*cell+1],at[3*cell+2]};
    else if (c->kind == TABLE) {
        const xtx_dot *d = (const xtx_dot *)at+cell;
        v = (estimate){d->sum,d->error,d->risk == 0 ? 0 : (double)(q->error_scale*d->risk)};
    } else if (c->kind == ROWS) {
        const row_job *job = q->jobs+c->job;
        xtx_len row = cell;
        const double *sum = s->cells+job->base+2*(xtx_len)job->stride*row+c->at;
        v = (estimate){sum[0],sum[job->stride],0};
        int k = job->side;
        if (!xtx_blank_cell(v.sum,v.error) && !exact_range3(q,s->scales+c->job,s->grid[k]+job->first+c->at))
            v.bound = row_bound(q,job)*s->cells[job->mass+row]*s->norms[k][job->first+c->at]+underflow(q);
    } else {
        v = read_split((const xtx_split *)at+cell,bound_split(q,id),c->kind == COUNT ? 0 : underflow(q));
    }
    return v;
}

/* The bucket of an encoding in each cell of a set by levels. */
static void source_buckets(const cell_set *s, const encoding *e, int step, int *bucket)
{
    const partition *q = e->of;
    void *mark = xtx_mark();
    int *level = xtx_alloc(s->cells,sizeof(int)), count = 1;
    level[0] = 0;
    /* The levels of the first factor vary fastest. */
    for (int k = 0; k < s->parts; k++) {
        int weight = 0, domain = s->part[k]->rows.domain;
        for (int f = 0, size = 1; f < (q->crossed ? q->crossed->nf : 1); f++) {
            const partition *one = q->crossed ? q->part[f] : q;
            if (one == s->part[k]) weight = size;
            size *= one->rows.domain;
        }
        for (int d = 1; d < domain; d++) for (int i = 0; i < count; i++) level[d*count+i] = level[i]+d*weight;
        count *= domain;
    }
    for (int i = 0; i < count; i++) {
        int k = level[i];
        if (q->table) k = q->table[k];
        else if (e->shift < 0) k = e->map[k] < 0 ? 0 : e->map[k]+1;
        bucket[i] += k*step;
    }
    xtx_release(mark);
}

/* Sums by fewer levels, from those by more: another table of the same kind,
   where the cells of the first one take the place of rows. */
static void derive_sets(product_plan *q)
{
    product_state *s = q->states;
    for (int id = 0; id < q->nsets; id++) {
        cell_set *c = q->sets+id;
        if (!c->derived) continue;
        const cell_set *from = q->sets+c->source;
        xtx_len cells = from->cells, groups = q->groups+q->excluded;
        void *mark = xtx_mark();
        int *bucket = xtx_alloc(cells,sizeof(int));
        memset(bucket,0,(size_t)cells*sizeof(int));
        for (int k = 0; k < 2; k++) if (c->axis[k]) source_buckets(from,c->axis[k],k ? c->axis[0]->buckets : 1,bucket);
        double *to = s->cells+c->base;
        if (from->kind == SPLIT || from->kind == COUNT) {
            c->kind = from->kind;
            c->term = from->term;
            xtx_empty_split((xtx_split *)to,c->cells*groups);
            for (xtx_len g = 0; g < groups; g++)
                xtx_scatter_split((xtx_split *)to+g*c->cells,bucket,split_cells(q,s,c->source)+g*cells,(int)cells);
        } else {
            xtx_zero(to,3*c->cells*groups);
            for (xtx_len g = 0; g < groups; g++) for (xtx_len i = 0; i < cells; i++)
                add_estimate((estimate *)to+g*c->cells+bucket[i],read_cell(q,c->source,i+g*cells),0);
        }
        xtx_release(mark);
    }
}

/* ------------------------------------------------------------------------
   Assembly
   ------------------------------------------------------------------------ */

/* Structural zeros are already final. Store each computed cell and its
   transpose together. A doubtful cell needs only one upper-triangle
   mark, which the repair mirrors. */
static inline int scatter(double *out, xtx_len width, int symmetric, int row, int col, double v)
{
    int valid = !isnan(v);
    if (symmetric && row != col) {
        if (row > col) { int tmp = row; row = col; col = tmp; }
        if (valid) out[col+width*row] = v;
    }
    out[row+width*col] = v;
    return valid;
}

/* One output gathers a signed set of level buckets: a map selects one and
   a contrast a sparse column. Within a fixed group a contrast is just a
   scalar sign. Positions are signed, from one. */
typedef struct {
    int out, length, first;
    const int *list;
} support;

static int support_count(const row_column *a)
{
    return a->signs ? a->signs->width : a->levels ? a->levels->width : 1;
}

static support select_levels(const row_column *a, int j, int group)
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
    return (support){a->col+j*a->step,1,a->levels ? j+a->levels->skip+1 : 1,NULL};
}

static inline int level_at(support a, int i)
{
    return a.list ? a.list[i] : a.first+i;
}

/* What to do with the cells of an output. */
typedef struct {
    enum { ESTIMATE, MARK, REPAIRED, EXACT } mode;
    estimate value;
    xtx_exact *exact;
    int missing;           /* a cell was not repaired in this round */
} reading;

static xtx_len block_cells(const product_plan *q)
{
    return q->diagonal ? q->side[0]->dense : (xtx_len)q->side[0]->dense*q->side[1]->dense;
}

static void visit_cell(product_plan *q, int id, xtx_len cell, int negative, reading *r)
{
    int **slots = id < 0 ? &q->slot : &q->sets[id].slot;
    if (r->mode == ESTIMATE) {
        add_estimate(&r->value,id < 0 ? block_cell(q,cell%q->side[0]->dense,cell/q->side[0]->dense)
                                      : read_cell(q,id,cell),negative);
    } else if (r->mode == MARK) {
        if (!*slots) {
            xtx_len cells = id < 0 ? block_cells(q)
                                   : q->sets[id].cells*(q->groups+q->excluded);
            *slots = xtx_alloc(cells,sizeof(int));
            for (xtx_len k = 0; k < cells; k++) (*slots)[k] = -1;
        }
        if ((*slots)[cell] < 0) (*slots)[cell] = q->marked[id < 0]++;
    } else if (!*slots || (*slots)[cell] < 0) {
        r->missing = 1;
    } else if (r->mode == EXACT) {
        xtx_exact_merge(r->exact,(const xtx_exact *)q->fixes[id < 0][0]+(*slots)[cell],negative);
    } else {
        /* A sum over all rows used lanes, and the others a cell per level. */
        estimate v;
        if (id < 0) {
            const xtx_wide *d = (const xtx_wide *)q->fixes[1][0]+(*slots)[cell];
            v = wide_cell(q,d);
        } else {
            const xtx_dot *d = (const xtx_dot *)q->fixes[0][0]+(*slots)[cell];
            v = (estimate){d->sum,d->error,d->risk == 0 ? 0 : (double)(q->error_scale*d->risk)};
        }
        add_estimate(&r->value,v,negative);
    }
}

/* With common membership the supports intersect. Otherwise every pair of
   levels is possible. Each row contributes at most once. */
static void visit_levels(product_plan *q, cell_ref ref, xtx_len offset, support a, support b, reading *r)
{
    if (ref.diagonal) {
        for (int i = 0, j = 0; i < a.length && j < b.length;) {
            int x = level_at(a,i), y = level_at(b,j);
            if (abs(x) == abs(y)) visit_cell(q,ref.id,offset+abs(x)-1,(x < 0) != (y < 0),r);
            i += abs(x) <= abs(y);
            j += abs(y) <= abs(x);
        }
    } else for (int j = 0; j < b.length; j++) {
        int y = level_at(b,j);
        for (int i = 0; i < a.length; i++) {
            int x = level_at(a,i);
            visit_cell(q,ref.id,offset+ref.step[0]*(abs(x)-1)+ref.step[1]*(abs(y)-1),(x < 0) != (y < 0),r);
        }
    }
}

static cell_ref pair_cells(const product_plan *q, int i, int j)
{
    const row_panel *x = q->side[0], *y = q->side[1];
    int a = x->slot[i], b = y->slot[j];
    xtx_len slots = y->dense+(y->active-y->plains);
    if (a >= x->dense && b >= y->dense && q->same && a > b) {
        cell_ref r = q->level[0][(b-x->dense)*slots+a];
        xtx_len step = r.step[0]; r.step[0] = r.step[1]; r.step[1] = step;
        return r;
    }
    if (a >= x->dense) return q->level[0][(a-x->dense)*slots+b];
    if (b >= y->dense) {
        cell_ref r = q->same ? q->level[0][(b-x->dense)*slots+a] : q->level[1][(b-y->dense)*(xtx_len)x->dense+a];
        r.step[1] = r.step[0];
        r.step[0] = 0;
        return r;
    }
    if (q->same && a > b) { int t = a; a = b; b = t; }
    if (!q->plain) return (cell_ref){.id=-1,.step={0,0}};
    return q->plain[a+(xtx_len)x->dense*b];
}

/* Does a column have one sign, and a range where no product underflows?
   Most columns show both signs within a few rows. */
static int one_sign(const product_plan *q, const row_column *c)
{
    if (!c->value) return 1;
    if (c->local) return 0;
    xtx_extent e = {INFINITY,0,0,0,1};
    for (xtx_len at = 0, m = 64; at < q->total; at += m, m = 4096) {
        xtx_extent_join(&e,xtx_block_extent(c->value+at,(int)(q->total-at < m ? q->total-at : m)));
        if (e.positive && e.negative) return 0;
    }
    return e.finite && e.least >= XTX_VALUE_LEAST && e.most <= XTX_VALUE_MOST;
}

/* Without cancellation an error is relative to the sum itself. That settles
   the marked cells of two columns of one sign, as where splines do not
   overlap. Their values wait below the diagonal. */
static int settle_signs(const product_plan *q, double *out, xtx_len width)
{
    const row_panel *x = q->side[0];
    const xtx_extent *w = &q->states->weight;
    if (q->weighted && ((w->positive && w->negative) || !(w->least >= XTX_WEIGHT_LEAST && w->most <= XTX_WEIGHT_MOST))) return 0;
    signed char *sign = xtx_alloc(x->dense,1);
    memset(sign,-1,(size_t)x->dense);
    int settled = 0;
    for (int j = 0; j < x->dense; j++) for (int i = 0; i <= j; i++) {
        const row_column *a = x->columns+x->plain[i], *b = x->columns+x->plain[j];
        int row = a->col < b->col ? a->col : b->col, col = a->col < b->col ? b->col : a->col;
        double *cell = out+row+width*col;
        if (i == j || !isnan(*cell)) continue;
        if (sign[j] < 0) sign[j] = one_sign(q,b);
        if (!sign[j]) break;
        if (sign[i] < 0) sign[i] = one_sign(q,a);
        double z = out[col+width*row];
        if (!sign[i] || !(fabs(z) < 0.5*DBL_MAX)) continue;
        *cell = z;
        settled++;
    }
    return settled;
}

/* Numeric columns by numeric columns, and a map by numeric columns, are
   most of the cells of a wide design. Write these blocks directly. */
static int assemble_tile(product_plan *q, double *out, xtx_len width, int threads)
{
    const row_panel *x = q->side[0], *y = q->side[1];
    int j, left = 0, T = cell_threads(q,threads,1);
    (void)T;
#ifdef _OPENMP
#pragma omp parallel for if(T > 1) num_threads(T) schedule(static,8) reduction(+:left)
#endif
    for (j = 0; j < y->dense; j++) for (int i = 0; i < (q->same ? j+1 : x->dense); i++) {
        estimate v = block_cell(q,i,j);
        int row = x->columns[x->plain[i]].col, col = y->columns[y->plain[j]].col;
        double z = v.sum+v.error;
        if (scatter(out,width,q->same && !q->in_place,row,col,finish_estimate(&v))) continue;
        left++;
        if (q->same && row != col) out[row < col ? col+width*row : row+width*col] = z;
    }
    if (left && q->same && !q->grouped && q->block_kind == TILES) left -= settle_signs(q,out,width);
    if (q->in_place && q->same) xtx_mirror_upper(out,width);
    return left;
}

static int assemble_rows(product_plan *q, const row_column *a, cell_ref ref, double *out, xtx_len width,
                         xtx_len length, int col, int swapped)
{
    const cell_set *c = q->sets+ref.id;
    const row_job *job = q->jobs+c->job;
    const product_state *s = q->states;
    const grid_range *grid = s->grid[job->side]+job->first+c->at;
    int exact = exact_range3(q,s->scales+c->job,grid), left = 0;
    double tiny = underflow(q), scale = exact ? 0 : row_bound(q,job)*s->norms[job->side][job->first+c->at];
    for (int g = 0; g < q->groups; g++, out += length) {
        xtx_len first = c->cells*g+a->levels->skip;
        const double *mass = s->cells+job->mass+first;
        const double *sum = s->cells+job->base+2*(xtx_len)job->stride*first+c->at;
        for (int k = 0; k < a->levels->width; k++, sum += 2*job->stride) {
            int sure = exact || xtx_blank_cell(sum[0],sum[job->stride]);
            estimate v = {sum[0],sum[job->stride],sure ? 0 : scale*mass[k]+tiny};
            int row = a->col+k*a->step;
            double z = finish_estimate(&v);
            left += swapped ? !scatter(out,width,q->same,col,row,z) : !scatter(out,width,q->same,row,col,z);
        }
    }
    return left;
}

/* The sums of numeric columns by group: one row of cells for each group.
   Columns that are side by side in a table are read together. */
static int assemble_groups(product_plan *q, double *out, xtx_len width)
{
    enum { RUN = 64 };
    const row_panel *x = q->side[0];
    const product_state *s = q->states;
    int left = 0, regular = underflow(q) == 0;
    for (int i = 0, next; i < x->dense; i = next) {
        const cell_set *c = q->sets+q->plain[i].id;
        int col = x->columns[x->plain[i]].col;
        next = i+1;
        if (c->kind == ROWS && regular) {
            const row_job *job = q->jobs+c->job;
            double bound[RUN];
            for (int k = i; k < x->dense && k-i < RUN; next = ++k) {
                const cell_set *d = q->sets+q->plain[k].id;
                if (d->kind != ROWS || d->job != c->job || d->at != c->at+k-i || x->columns[x->plain[k]].col != col+k-i) break;
                int exact = exact_range3(q,s->scales+d->job,s->grid[job->side]+job->first+d->at);
                bound[k-i] = exact ? 0 : row_bound(q,job)*s->norms[job->side][job->first+d->at];
            }
            left += (int)xtx_table_totals(out+col,width,s->cells+job->base+c->at,next-i,job->stride,s->cells+job->mass,
                                          bound,q->groups);
            continue;
        }
        for (int k = i; k < next; k++, col++) for (int g = 0; g < q->groups; g++) {
            estimate e = read_cell(q,q->plain[k].id,g);
            left += !scatter(out+width*g,width,0,col,0,finish_estimate(&e));
        }
    }
    return left;
}

/* Maps alone: each output is one cell. */
static int assemble_levels(product_plan *q, const row_column *a, const row_column *b, cell_ref ref,
                           double *out, xtx_len width, xtx_len length, int upper)
{
    int rows = a->levels ? a->levels->width : 1, cols = b->levels ? b->levels->width : 1, left = 0;
    int skip = a->levels ? a->levels->skip : 0, other = b->levels ? b->levels->skip : 0;
    const cell_set *c = q->sets+ref.id;
    int split = c->kind == SPLIT || c->kind == COUNT;
    split_bound bound = split ? bound_split(q,ref.id) : (split_bound){0,0};
    double lost = c->kind == SPLIT ? underflow(q) : 0;
    const double *at = q->states->cells+c->base;
    for (int g = 0; g < q->groups; g++, out += length) for (int v = 0; v < cols; v++) {
        int lo = 0, hi = upper ? v+1 : rows, col = b->col+v*b->step;
        if (ref.diagonal) {
            lo = v+other-skip;
            if (lo < 0 || lo >= hi) continue;
            hi = lo+1;
        }
        xtx_len first = c->cells*g+ref.step[0]*skip+(ref.diagonal ? 0 : ref.step[1]*(v+other));
        for (int u = lo; u < hi; u++) {
            xtx_len cell = first+ref.step[0]*u, row = a->col+u*a->step;
            double z, size, error = INFINITY;
            if (split) {
                const xtx_split *d = (const xtx_split *)at+cell;
                size = fabs(z = d->high+d->low);
                error = xtx_blank_cell(d->high,d->low) && bound.shared < INFINITY ? 0 :
                    (bound.relative*size < bound.shared ? bound.relative*size : bound.shared)+lost;
            } else if (c->kind == TABLE) {
                const xtx_dot *d = (const xtx_dot *)at+cell;
                size = fabs(z = d->sum+d->error);
                error = d->risk == 0 ? 0 : (double)(q->error_scale*d->risk);
            } else size = fabs(z = 0);
            /* The same decision as below, in binary64 with some slack. */
            if (error <= XTX_SURE_RELATIVE*size && size < 0.5*DBL_MAX) {
                out[row+width*col] = z;
                if (q->same) out[col+width*row] = z;
                continue;
            }
            estimate e = read_cell(q,ref.id,cell);
            left += !scatter(out,width,q->same,(int)row,col,finish_estimate(&e));
        }
    }
    return left;
}

static int any_marks(const double *out, xtx_len length)
{
    int found = 0;
    for (xtx_len j = 0; j < length; j++) found |= out[j] != out[j];
    return found;
}

static int direct_pair(const product_plan *q, int i, int j)
{
    const row_column *a = q->side[0]->columns+i, *b = q->side[1]->columns+j;
    return !a->signs && !b->signs && !a->fixed && !b->fixed && pair_cells(q,i,j).id >= 0;
}

/* Returns the number of outputs still marked. In the repairs, only those
   already marked are of interest. */
static int assemble(product_plan *q, double *out, xtx_len width, int mode, int threads)
{
    const row_panel *x = q->side[0], *y = q->side[1];
    xtx_len length = q->unit ? width : width*q->width;
    xtx_exact exact;
    reading r = {.mode=mode,.exact=&exact};
    int left = 0, others = mode != ESTIMATE, sums = 0;
    if (mode == ESTIMATE && q->grouped && q->unit && !q->diagonal && q->plain) {
        sums = 1;
        for (int i = 0; i < x->dense; i++) sums &= !x->columns[x->plain[i]].fixed && !x->columns[x->plain[i]].signs;
        if (sums) left = assemble_groups(q,out,width);
    }
    /* A pair without signs has one cell for each output: all groups at once. */
    if (mode == ESTIMATE) for (int j = 0; j < y->active; j++) for (int i = 0; i < (q->same ? j+1 : x->active); i++) {
        const row_column *a = x->columns+i, *b = y->columns+j;
        int first = x->slot[i] < x->dense, second = y->slot[j] < y->dense;
        if (sums && first && x->plain[x->slot[i]] == i) continue;
        if (!direct_pair(q,i,j)) {
            others = 1;
            continue;
        }
        cell_ref ref = pair_cells(q,i,j);
        if (q->sets[ref.id].kind == ROWS && first != second)
            left += first ? assemble_rows(q,b,ref,out,width,length,a->col,1) : assemble_rows(q,a,ref,out,width,length,b->col,0);
        else left += assemble_levels(q,a,b,ref,out,width,length,q->same && i == j);
    }
    if (!others) return left;
    for (int g = 0; g < q->groups; g++, out += length) {
        /* Few groups have marks. */
        if (mode != ESTIMATE && q->groups > 1 && !any_marks(out,length)) continue;
        int tiled = mode == ESTIMATE && !q->plain && q->block_kind != NO_BLOCK;
        if (tiled) left += assemble_tile(q,out,width,threads);
        if (tiled && x->active == x->dense && y->active == y->dense) continue;
        for (int j = 0; j < y->active; j++) for (int i = 0; i < (q->same ? j+1 : x->active); i++) {
            const row_column *a = x->columns+i, *b = y->columns+j;
            if (mode != ESTIMATE && !a->levels && !b->levels && !a->fixed && !b->fixed && !a->signs && !b->signs) {
                /* Few cells of a block have marks. */
                int upper = q->same && a->col > b->col;
                if (!isnan(out[upper ? b->col+width*a->col : a->col+width*b->col])) continue;
            }
            int plains = (x->slot[i] < x->dense)+(y->slot[j] < y->dense), plain = plains == 2;
            /* The block has one column of ones, for all those of the design. */
            if (plain && tiled && x->plain[x->slot[i]] == i && y->plain[y->slot[j]] == j) continue;
            if (mode == ESTIMATE && (direct_pair(q,i,j) || (sums && plain && x->plain[x->slot[i]] == i))) continue;
            cell_ref ref = pair_cells(q,i,j);
            xtx_len offset = ref.id < 0 ? 0 : q->sets[ref.id].cells*g;
            if (ref.id < 0) {
                int s = x->slot[i], t = y->slot[j];
                if (q->same && s > t) { int u = s; s = t; t = u; }
                offset = s+(xtx_len)x->dense*t;
            }
            int rows = support_count(a), cols = support_count(b);
            for (int v = 0; v < cols; v++) {
                support right = select_levels(b,v,g);
                if (!right.length) continue;
                int lo = 0, hi = q->same && i == j ? v+1 : rows;
                if (ref.diagonal && !a->signs && !b->signs) {
                    /* Only the same level can be active on both sides. */
                    lo = v+b->levels->skip-a->levels->skip;
                    if (lo < 0 || lo >= hi) continue;
                    hi = lo+1;
                }
                for (int u = lo; u < hi; u++) {
                    support left_side = select_levels(a,u,g);
                    if (!left_side.length) continue;
                    int row = left_side.out, col = right.out;
                    if (mode != ESTIMATE) {
                        xtx_len at = q->same && row > col ? col+width*row : row+width*col;
                        if (!isnan(out[at])) continue;
                        left++;
                        if (mode == MARK && q->marked[0]+q->marked[1] && (double)q->marked[0]+q->marked[1]+(double)left_side.length*right.length > q->limit) continue;
                    }
                    r.value = (estimate){0};
                    r.missing = 0;
                    if (mode == EXACT) memset(&exact,0,sizeof(exact));
                    visit_levels(q,ref,offset,left_side,right,&r);
                    if (mode == MARK || r.missing) continue;
                    double z = mode == EXACT ? xtx_exact_value(&exact) : finish_estimate(&r.value);
                    if (mode == EXACT && isnan(z)) return -1;
                    if (isinf(z)) q->overflow = 1;
                    int done = scatter(out,width,q->same,row,col,z);
                    left += mode == ESTIMATE ? !done : -done;
                }
            }
        }
    }
    return left;
}

/* Buffers and sums of one thread. */
typedef struct {
    row_panel *panels;
    xtx_dot *part;
    int valid;
    row_scratch scratch;
} row_worker;

typedef struct {
    int count;
    row_worker *workers;
    xtx_len offset;
    long double error_scale;
} row_totals;

/* A doubtful result is marked for one direct, exact evaluation. */
static double merge_cells(const row_totals *r, xtx_len pos)
{
    if (r->count == 1) return xtx_dot_value(r->workers->part+r->offset+pos,r->error_scale);
    xtx_dot sum = {0};
    for (int t = 0; t < r->count; t++) xtx_dot_merge(&sum,r->workers[t].part+r->offset+pos);
    return xtx_dot_value(&sum,r->error_scale);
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
/* Rows at .. at+m-1 of a numeric column, of which a matrix has all in
   place. Products are computed for at most XTX_BLOCK_ROWS rows, in buf. */

static xtx_len column_rows(const xtx_row_design *d, xtx_len at)
{
    xtx_len left = d->n-at;
    return d->matrix || left < XTX_BLOCK_ROWS ? left : XTX_BLOCK_ROWS;
}

static const double *dense_column(const xtx_row_design *d, int j, xtx_len at, xtx_len m, double *buf)
{
    if (d->matrix) return d->matrix+j*d->n+at;
    const sterm *t = d->S->t+xtx_term_at(d->S,j);
    return xtx_numeric_column(t,j-t->off,d->n,d->order,at,(int)m,buf);
}

/* X b by block. Numeric columns are added several at a time, and a level
   looks up its coefficient. Ones and omitted levels have constants. */
typedef struct linear {
    int numeric;
    int *column;           /* of the panel, or of a matrix */
    double *coef;
    double **table;        /* by column of the panel: coefficients by bucket */
    double *most;          /* by column of the panel: the largest |coefficient| */
    int first;             /* the column whose table starts the sums, or -1 */
} linear;

static inline double coefficient(const xtx_row_input *b, int k)
{
    return b->real ? b->real[k] : b->integer[k];
}

static linear *bind_linear(const xtx_row_design *d, const row_panel *x, const xtx_row_input *b)
{
    int terms = x->columns ? x->active : d->p;
    linear *l = xtx_alloc(1,sizeof(*l));
    *l = (linear){.first=-1,.column=xtx_alloc(terms,sizeof(int)),.coef=xtx_alloc(terms,sizeof(double))};
    if (x->columns) {
        l->table = xtx_alloc(terms,sizeof(*l->table));
        l->most = xtx_alloc(terms,sizeof(double));
    }
    for (int t = 0; t < terms; t++) {
        const row_column *c = x->columns ? x->columns+t : NULL;
        const encoding *e = !c ? NULL : c->levels ? c->levels : c->fixed;
        if (!e) {
            if (c) l->most[t] = fabs(coefficient(b,c->col));
            if (c && !c->value) continue;
            l->column[l->numeric] = t;
            l->coef[l->numeric++] = coefficient(b,c ? c->col : t);
            continue;
        }
        double most = 0;
        int width = c->signs ? c->signs->width : e->width;
        if (!c->signs) {
            l->table[t] = xtx_alloc(e->buckets,sizeof(double));
            memset(l->table[t],0,(size_t)e->buckets*sizeof(double));
        } else l->table[t] = NULL;
        for (int k = 0; k < width; k++) {
            double v = coefficient(b,c->col+k*c->step);
            /* A contrast adds several of them in a row. */
            most = c->signs ? most+fabs(v) : fmax(most,fabs(v));
            if (!c->signs) l->table[t][k+e->skip] = v;
        }
        l->most[t] = most;
    }
    /* A first table can include the constant before it. */
    if (x->columns && !l->numeric) {
        const row_column *c = x->columns;
        int t = !c->levels && !c->fixed && !c->value;
        double constant = t ? 0.0+coefficient(b,c->col) : 0;
        c += t;
        const encoding *e = t == terms ? NULL : c->levels ? c->levels : c->fixed;
        if (e && !c->signs && !c->value) {
            l->first = t;
            for (int k = 0; k < e->buckets; k++) l->table[t][k] = constant+l->table[t][k];
        }
    }
    return l;
}

/* Entries and coefficients of one row, without those that add zero. */
static int row_terms(const xtx_row_design *d, const row_column *columns, int terms,
                     const xtx_row_input *b, xtx_len first, int i, double *entry, double *coef)
{
    int count = 0;
    for (int t = 0; t < terms; t++) {
        const row_column *c = columns ? columns+t : NULL;
        const encoding *e = !c ? NULL : c->levels ? c->levels : c->fixed;
        int k = e ? c->index[i]-e->skip : 0;
        if (k < 0) continue;
        double one;
        const double *u = c ? column_values(c,first) : dense_column(d,t,first+i,1,&one);
        double x = !u ? 1 : c ? u[i] : *u;
        int begin = 0, end = 1;
        if (c && c->signs) {
            begin = c->signs->rows[k];
            end = c->signs->rows[k+1];
        }
        for (int j = begin; j < end; j++) {
            double v = c && c->signs ? signed_coefficient(b,c,c->signs->rows[j])
                                     : coefficient(b,c ? c->col+k*c->step : t);
            if (v == 0 && isfinite(x)) continue;
            entry[count] = x;
            coef[count++] = v;
        }
    }
    return count;
}

static double careful_projection(const double *entry, const double *coef, int count)
{
    if (!count) return 0;
    xtx_wide s = {0};
    xtx_wide_dot(&s,entry,coef,NULL,count,XTX_USUAL);
    double z = s.sum+s.error;
    if (xtx_dot_accepted(z,s.bound+count*DBL_MIN+DBL_EPSILON*fabs(z))) return z;
    xtx_exact e = {0};
    xtx_exact_block(&e,NULL,NULL,entry,coef,count);
    return xtx_exact_value(&e);
}

static double column_most(const row_panel *x, int c, const double *values, int m)
{
    if (x->most[c] < 0) x->most[c] = xtx_block_most(values,m);
    return x->most[c];
}

/* One bound holds for all rows of the block, from the largest magnitudes of
   the columns and coefficients. With k terms the error is below
   (k + 2) epsilon M, where M bounds the sum of absolute terms. Underflow of
   products adds less than k DBL_MIN. Rows too close to zero for this bound
   have a compensated sum of their own, or at last an exact one. */
static void project_rows(const xtx_row_design *d, const row_panel *x, const xtx_row_input *b, const linear *l,
                         xtx_len first, int m, double *restrict z, double *scratch)
{
    enum { AT_ONCE = 16 };
    const double *values[AT_ONCE];
    double constant = 0, mass = 0;
    int terms = x->columns ? x->active : d->p;
    /* A leading constant starts the sums. Any other one adds to them. */
    int start = 0;
    if (x->columns && terms && !x->columns->index && !x->columns->value) {
        constant = 0.0+coefficient(b,x->columns->col);
        mass = fabs(constant);
        start = 1;
    }
    int taken = l->numeric ? -1 : l->first;
    if (taken >= 0) xtx_block_take(z,l->table[taken],x->columns[taken].index,m);
    else if (!l->numeric) xtx_block_project(z,&constant,NULL,NULL,0,m);
    for (int k = 0; k < l->numeric; k += AT_ONCE) {
        int count = l->numeric-k < AT_ONCE ? l->numeric-k : AT_ONCE;
        for (int j = 0; j < count; j++) {
            int c = l->column[k+j];
            values[j] = x->columns ? column_values(x->columns+c,first) : d->matrix+c*d->n+first;
            if (l->coef[k+j] != 0) mass += column_most(x,c,values[j],m)*fabs(l->coef[k+j]);
        }
        xtx_block_project(z,k ? NULL : &constant,values,l->coef+k,count,m);
    }
    if (x->columns) for (int t = start; t < terms; t++) {
        const row_column *c = x->columns+t;
        const double *u = column_values(c,first);
        if (!c->index) {
            if (u) continue;
            double v = coefficient(b,c->col);
            for (int i = 0; i < m; i++) z[i] += v;
            mass += fabs(v);
            continue;
        }
        mass += l->most[t]*(u ? column_most(x,t,u,m) : 1);
        if (t == taken) continue;
        if (!c->signs) {
            xtx_block_lookup(z,l->table[t],c->index,u,m);
            continue;
        }
        const int *rows = c->signs->rows;
        for (int i = 0; i < m; i++) {
            int k = c->index[i];
            for (int j = rows[k]; j < rows[k+1]; j++) {
                double v = signed_coefficient(b,c,rows[j]);
                z[i] += u ? u[i]*v : v;
            }
        }
    }
    double bound = xtx_projection_bound(x->support ? d->p : terms,mass);
    /* Screen a panel at once, then revisit only uncertain rows. */
    if (xtx_block_accept(z,bound,m)) return;
    for (int i = 0; i < m; i++) if (!xtx_projection_accepted(z[i],bound))
        z[i] = careful_projection(scratch,scratch+d->p,
                                  row_terms(d,x->columns,terms,b,first,i,scratch,scratch+d->p));
}

/* ------------------------------------------------------------------------
   Quadratic forms

   x' V x splits by the columns that hold a value in every row, and those of
   one level. The first meet V in a product of matrices. A level then adds a
   row of coefficients on them, and a constant, and so does a pair of levels.
   ------------------------------------------------------------------------ */

typedef struct quadratic {
    int numeric, levels, ones, stride, count;
    int *column, *level;   /* of the panel: with values alone, and by level */
    double *square;        /* V of the numeric columns */
    double *linear, constant;
    double **along;        /* by level column: buckets x stride */
    double **alone, **pair;
    double most;
} quadratic;

/* The coefficients that a bucket selects, and their signs. */
static int bucket_columns(const row_column *c, int bucket, int *col, int *sign)
{
    const encoding *e = c->levels ? c->levels : c->fixed;
    int k = bucket-e->skip;
    if (k < 0) return 0;
    if (!c->signs) {
        *col = c->col+k*c->step;
        *sign = 1;
        return 1;
    }
    int n = 0;
    for (int j = c->signs->rows[k]; j < c->signs->rows[k+1]; j++, n++) {
        int index = c->signs->rows[j];
        col[n] = c->col+(abs(index)-1)*c->step;
        sign[n] = index < 0 ? -1 : 1;
    }
    return n;
}

static int column_buckets(const row_column *c)
{
    return (c->levels ? c->levels : c->fixed)->buckets;
}

static quadratic *bind_quadratic(const row_panel *x, int p, const double *V)
{
    int terms = x->active, *ones = xtx_alloc(terms,sizeof(int));
    quadratic *q = xtx_alloc(1,sizeof(*q));
    *q = (quadratic){.column=xtx_alloc(terms,sizeof(int)),.level=xtx_alloc(terms,sizeof(int))};
    int support = 1;
    for (int t = 0; t < terms; t++) {
        const row_column *c = x->columns+t;
        if (c->levels || c->fixed) {
            q->level[q->levels++] = t;
            if (c->signs && c->signs->width > support) support = c->signs->width;
        } else if (c->value) q->column[q->numeric++] = t;
        else ones[q->ones++] = c->col;
    }
    int d = q->numeric, a = q->levels;
#define SYMMETRIC(i, j) (V[(i)+(xtx_len)p*(j)]+V[(j)+(xtx_len)p*(i)])
    for (xtx_len k = 0; k < (xtx_len)p*p; k++) q->most = fmax(q->most,fabs(V[k]));
    for (int i = 0; i < q->ones; i++) for (int j = 0; j < q->ones; j++) q->constant += V[ones[i]+(xtx_len)p*ones[j]];
    q->square = xtx_alloc((size_t)d*d+1,sizeof(double));
    q->linear = xtx_alloc((size_t)d+1,sizeof(double));
    for (int j = 0; j < d; j++) {
        int col = x->columns[q->column[j]].col;
        for (int i = 0; i < d; i++) q->square[i+(xtx_len)j*d] = V[x->columns[q->column[i]].col+(xtx_len)p*col];
        q->linear[j] = 0;
        for (int i = 0; i < q->ones; i++) q->linear[j] += SYMMETRIC(ones[i],col);
    }
    q->stride = xtx_padded(d);
    q->along = xtx_alloc((size_t)a+1,sizeof(double *));
    q->alone = xtx_alloc((size_t)a+1,sizeof(double *));
    q->pair = xtx_alloc((size_t)a*a+1,sizeof(double *));
    int *col = xtx_alloc((size_t)4*support,sizeof(int)), *sign = col+support, *col2 = sign+support, *sign2 = col2+support;
    for (int t = 0; t < a; t++) {
        const row_column *c = x->columns+q->level[t];
        int buckets = column_buckets(c);
        double *along = q->along[t] = xtx_alloc((size_t)buckets*q->stride+1,sizeof(double));
        double *alone = q->alone[t] = xtx_alloc(buckets,sizeof(double));
        double *self = q->pair[t+t*a] = xtx_alloc(buckets,sizeof(double));
        xtx_zero(along,(xtx_len)buckets*q->stride);
        for (int b = 0; b < buckets; b++) {
            int n = bucket_columns(c,b,col,sign);
            alone[b] = self[b] = 0;
            for (int k = 0; k < n; k++) {
                for (int j = 0; j < d; j++)
                    along[j+(xtx_len)b*q->stride] += sign[k]*SYMMETRIC(x->columns[q->column[j]].col,col[k]);
                for (int j = 0; j < q->ones; j++) alone[b] += sign[k]*SYMMETRIC(ones[j],col[k]);
                for (int j = 0; j < n; j++) self[b] += sign[k]*sign[j]*V[col[j]+(xtx_len)p*col[k]];
            }
            /* An indicator is its own square. */
            if (!c->value) alone[b] += self[b];
        }
        for (int u = 0; u < t; u++) {
            const row_column *e = x->columns+q->level[u];
            int other = column_buckets(e);
            double *pair = q->pair[u+t*a] = xtx_alloc((size_t)buckets*other,sizeof(double));
            for (int b = 0; b < buckets; b++) {
                int n = bucket_columns(c,b,col,sign);
                for (int g = 0; g < other; g++) {
                    int l = bucket_columns(e,g,col2,sign2);
                    double sum = 0;
                    for (int k = 0; k < n; k++) for (int j = 0; j < l; j++)
                        sum += sign[k]*sign2[j]*SYMMETRIC(col2[j],col[k]);
                    pair[g+(xtx_len)b*other] = sum;
                }
            }
        }
    }
#undef SYMMETRIC
    /* Additions in the order below, and those of the tables. */
    q->count = d+a+a*a+q->ones*(a+1)+support*support+4;
    return q;
}

/* Rows of all numeric columns, side by side. */
static int panel_rows(const quadratic *q, int block)
{
    int rows = xtx_block_rows(q->stride+XTX_BLOCK_LANES,XTX_BLAS_PANEL);
    return rows < block ? rows : block;
}

static size_t quadratic_work(const quadratic *q, int block)
{
    return 2*(size_t)block*(q->numeric+1)+(panel_rows(q,block)+1)*((size_t)q->stride+XTX_BLOCK_LANES)+2*(size_t)block;
}

static void quadratic_rows(const xtx_row_design *d, const row_panel *x, const quadratic *q, const double *V,
                           xtx_len first, int m, int block, double *restrict z)
{
    int n = q->numeric, ld = block, a = q->levels;
    double *pack = x->work, *product = pack+(size_t)block*n, *rows = product+(size_t)block*n;
    double *scale = rows+(panel_rows(q,block)+1)*((size_t)q->stride+XTX_BLOCK_LANES);
    const double *values = pack;
    double norm = q->ones;
    if (x->matrix) {
        values = x->matrix+first;
        ld = (int)d->n;
    } else for (int j = 0; j < n; j++)
        memcpy(pack+(size_t)j*ld,column_values(x->columns+q->column[j],first),(size_t)m*sizeof(double));
    for (int j = 0; j < n; j++) norm += xtx_block_most(values+(size_t)j*ld,m);
    for (int i = 0; i < m; i++) z[i] = q->constant;
    if (n) {
        xtx_dgemm("N","N",m,n,n,1,values,ld,q->square,n,0,product,block);
        xtx_block_contract(z,values,ld,product,block,q->linear,n,m);
    }
    for (int t = 0; t < a; t++) {
        const row_column *c = x->columns+q->level[t];
        const double *u = column_values(c,first);
        norm += (c->signs ? c->signs->width : 1)*(u ? xtx_block_most(u,m) : 1);
        xtx_block_lookup(z,q->alone[t],c->index,u,m);
        if (u) {
            for (int i = 0; i < m; i++) scale[i] = u[i]*u[i];
            xtx_block_lookup(z,q->pair[t+t*a],c->index,scale,m);
        }
        for (int s = 0; s < t; s++) {
            const row_column *e = x->columns+q->level[s];
            const double *v = column_values(e,first), *w = u ? u : v;
            const double *pair = q->pair[s+t*a];
            int other = column_buckets(e);
            if (u && v) {
                for (int i = 0; i < m; i++) scale[i] = u[i]*v[i];
                w = scale;
            }
            for (int i = 0; i < m; i++) {
                double y = pair[e->index[i]+(xtx_len)other*c->index[i]];
                z[i] += w ? w[i]*y : y;
            }
        }
    }
    if (n) for (int at = 0, tall = panel_rows(q,block); at < m && a; at += tall) {
        int count = m-at < tall ? m-at : tall;
        xtx_tile_rows(values+at,ld,count,n,q->stride,rows);
        for (int t = 0; t < a; t++) {
            const row_column *c = x->columns+q->level[t];
            const double *u = column_values(c,first);
            xtx_rows_lookup(z+at,rows,q->stride,q->along[t],q->stride,c->index+at,u ? u+at : NULL,count);
        }
    }
    /* One bound for the block. A row that fails it has its own. */
    int *col = NULL;
    for (int i = 0; i < m; i++) {
        if (xtx_quad_accepted(z[i],q->count,norm,q->most)) continue;
        if (!col) col = (int *)scale;
        int count = 0;
        double *entry = x->gather;
        for (int t = 0; t < x->active; t++) {
            const row_column *c = x->columns+t;
            const double *u = column_values(c,first);
            double v = u ? u[i] : 1;
            if (!c->index) {
                entry[count] = v;
                col[count++] = c->col;
                continue;
            }
            int k = c->index[i]-(c->levels ? c->levels : c->fixed)->skip;
            if (k < 0) continue;
            int begin = c->signs ? c->signs->rows[k] : 0, end = c->signs ? c->signs->rows[k+1] : 1;
            for (int j = begin; j < end; j++) {
                int index = c->signs ? c->signs->rows[j] : k+1;
                entry[count] = index < 0 ? -v : v;
                col[count++] = c->col+(abs(index)-1)*c->step;
            }
        }
        z[i] = xtx_quad_entries(col,entry,count,V,d->p,q->most);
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

static void scale_rows(double *z, const double *v, xtx_operand s, xtx_len at, int m)
{
    if (s.n == 1) {
        double a = *s.v;
        for (int i = 0; i < m; i++) z[i] = v ? v[i]*a : a;
        return;
    }
    const double *a = s.v+at;
    if (v && v != z) xtx_block_scale(z,v,a,m);
    else if (v) for (int i = 0; i < m; i++) z[i] *= a[i];
    else memcpy(z,a,(size_t)m*sizeof(double));
}

/* Column u of product k. */
static const double *compute_values(const xtx_row_design *d, const row_panel *x, int k, int u,
                                    xtx_len at, int m, double *z)
{
    const sterm *t = x->products[k].term;
    const double *v = t->nn ? xtx_numeric_column(t,u,d->n,d->order,at,m,z) : NULL;
    for (int j = 0; j < d->scales; j++, v = z) scale_rows(z,v,d->scale[j],at,m);
    return z;
}

static int evaluate_chunk(const row_pass *p, const row_panel *panels, xtx_len first, int m,
                          double *tmp, const double **v)
{
    for (int j = 0; j < p->nodes; j++) {
        if (!p->use.live[j]) continue;
        int op = p->ops[3*j], a = p->ops[3*j+1], b = p->ops[3*j+2];
        double *z = p->direct[j] ? p->direct[j]+first : tmp+j*m;
        v[j] = z;
        if (op == XTX_EXPR_ONE) {
            if (!p->weight[j]) for (int i = 0; i < m; i++) z[i] = 1;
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
                /* A level skips the zeros that must meet such a value. */
                if (x->active > x->plains) for (int k = 0; k < x->values; k++)
                    if (!xtx_core_all_finite(column_values(x->columns+x->value_of[k],first),m)) return 0;
                project_rows(d,x,coef,p->linear[j],first,m,z,x->gather);
            } else for (int i = 0; i < m; i++) {
                xtx_len start = (xtx_len)i*p->design[a].p;
                z[i] = xtx_project_entries(x->count[i],x->index+start,x->value+start,
                                           coef->real,coef->integer);
            }
        } else if (op == XTX_EXPR_QUAD) {
            const row_panel *x = panels+a;
            if (!x->columns) return 0;
            for (int k = 0; k < x->values; k++)
                if (!xtx_core_all_finite(column_values(x->columns+x->value_of[k],first),m)) return 0;
            quadratic_rows(p->design+a,x,p->quadratic[j],p->columns[b].real,first,m,p->block,z);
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
        if (!p->propagate && !p->use.covered[j] && !p->weight[j] && included_nonfinite(p->by,v[j],first,m)) return 0;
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

/* Can finite entries of a row overflow in the scale order of the host? */
static int scale_overflows(const row_pass *p, double w, const double *x, int nx, const double *y, int ny)
{
    const double *z = p->propagate == XTX_ROW_SCALE_LEFT ? x : y;
    int n = z == x ? nx : ny;
    for (int i = 0; z && i < n; i++) if (!isfinite(xtx_rounded_product(w,z[i]))) return 1;
    return 0;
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
        if (p->propagate && (!isfinite(weights[i]) ||
            (x && !xtx_core_all_finite(x->value+xi,nx)) ||
            (y && x != y && !xtx_core_all_finite(y->value+yi,ny)) ||
            (strip.mode == STRIP_HOST && scale_overflows(p,weights[i],x ? x->value+xi : NULL,nx,y ? y->value+yi : NULL,ny)))) {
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
    if (d->composite) {
        if (!x->view) x->view = xtx_jrows_ready(d->composite);
        x->composite = xtx_jwork_new(x->view);
    } else if (!x->terms) x->terms = d->entries ? d->entries : d->S ? xtx_rows_new(d->S,d->order,NAN) : NULL;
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
    for (int crossed = 0; crossed < 2; crossed++) for (const partition *q = p->partitions; q; q = q->next) {
        if ((q->crossed != NULL) != crossed) continue;
        for (int j = 0; j < p->nd; j++) if (p->use.design[j] && q->design[j]) {
            if (!decode_levels(q,at,m,start,p->all)) return 0;
            checked |= xtx_same_partition(q->rows,p->by);
            break;
        }
    }
    for (int j = 0; j < p->nd; j++) if (p->use.design[j]) {
        const xtx_row_design *d = p->design+j;
        row_panel *x = panels+j;
        for (int c = 0; x->most && c < (x->columns ? x->active : d->p); c++) x->most[c] = -1;
        /* Finite variables can have an infinite product. The row loop
           then also multiplies it by the zeros that the maps skip. */
        for (int k = 0; x->columns && k < x->nproducts; k++) {
            if (x->late && x->products[k].plain) continue;
            for (int u = 0; u < x->products[k].term->ns; u++) {
                const double *z = compute_values(d,x,k,u,at,m,x->local+(size_t)(x->products[k].at+u)*block);
                if (x->unchecked && included_nonfinite(p->by,z,at,m)) return 0;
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
                if (w != p->out[k]+at) memcpy(p->out[k]+at,w,m*sizeof(double));
                continue;
            }
            xtx_dot *dst = worker->part+(p->offset[k]-p->offset[batch->begin]);
            /* X'1 is a sum. A scalar one multiplies exactly, including
               subnormal entries, and needs no product residual. */
            const int *op = p->ops+3*r[3];
            int ones = op[0] == XTX_EXPR_ONE ||
                       (op[0] == XTX_EXPR_INPUT && p->columns[op[1]].length == 1 && w[0] == 1);
            if (p->route[k] == MAPPED) {
                add_product(p,p->plan[k],p->plan[k]->states+t,panels,a,b,ones ? NULL : w,at,m,
                            (size_t)t*block,&worker->scratch);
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


/* ------------------------------------------------------------------------
   Repairs
   ------------------------------------------------------------------------ */

typedef struct {
    const row_pass *pass;
    product_plan *plan;
    row_worker *workers;
    int result, block;
} repair_pass;

static size_t fix_size(const product_plan *q, int numeric)
{
    return q->tier == EXACT ? sizeof(xtx_exact) : numeric ? sizeof(xtx_wide) : sizeof(xtx_dot);
}

/* The marked cells alone, from the original operands. A cell of all rows
   has a dot product of its own, and the others share a pass by level. */
static void repair_rows(void *ctx, int t, xtx_len start, xtx_len end, int first, int last)
{
    (void)last;
    const repair_pass *r = ctx;
    const row_pass *p = r->pass;
    const product_plan *q = r->plan;
    row_worker *worker = r->workers+t;
    row_scratch *z = &worker->scratch;
    const int *record = p->results+XTX_RESULT_WORDS*r->result;
    int a = record[1], b = record[2], exact = q->tier == EXACT;
    row_panel *side[2] = {a < 0 ? (row_panel *)&unit_panel : worker->panels+a,
                          b < 0 ? (row_panel *)&unit_panel : worker->panels+b};
    if (first) {
        worker->valid = 1;
        /* The marked cells share the columns of a block. */
        for (int k = 0; k < p->nd; k++) worker->panels[k].late = 0;
        for (int k = 0; k < 2; k++) memset(q->fixes[k][t],0,(size_t)q->marked[k]*fix_size(q,k));
    }
    if (!worker->valid) return;
    double tmp[EXPR_VALUES];
    const double *v[XTX_EXPR_MAX];
    int block = r->block;
    size_t at_index = (size_t)t*block;
    for (xtx_len at = start; at < end; ) {
        int m = end-at < block ? (int)(end-at) : block;
        if (!load_rows(p,worker->panels,at,m,block,at_index,tmp,v)) {
            worker->valid = 0;
            return;
        }
        const double *w = q->weighted ? v[record[3]] : NULL;
        if (p->by.codes) group_index(p,at,m,z->group);
        for (int i = 0; i < q->nsets; i++) {
            const cell_set *c = q->sets+i;
            if (!c->slot) continue;
            const double *x = operand_values(side,c->value[0],at), *y = operand_values(side,c->value[1],at);
            for (int from = 0, rows; from < m; from += rows) {
                rows = m-from < XTX_BLOCK_ROWS ? m-from : XTX_BLOCK_ROWS;
                const int *index = cell_index(p,c->axis[0],c->axis[1],c->cells,at_index,from,rows,z);
                for (int k = 0; k < rows; k++) z->slot[k] = c->slot[index ? index[k] : 0];
                const double *f[3] = {w ? w+from : NULL,x ? x+from : NULL,y ? y+from : NULL};
                if (exact) xtx_exact_block(q->fixes[0][t],z->slot,f[0],f[1],f[2],rows);
                else xtx_scatter_dots(q->fixes[0][t],z->slot,f[0],f[1],f[2],rows);
            }
        }
        if (q->slot) for (xtx_len u = 0; u < block_cells(q); u++) {
            int k = q->slot[u], i = (int)(u%side[0]->dense), j = (int)(u/side[0]->dense);
            if (k < 0) continue;
            const double *x = column_values(side[0]->columns+side[0]->plain[i],at);
            const double *y = q->diagonal ? x : column_values(side[1]->columns+side[1]->plain[j],at);
            if (exact) xtx_exact_block((xtx_exact *)q->fixes[1][t]+k,NULL,w,x,y,m);
            else xtx_wide_dot((xtx_wide *)q->fixes[1][t]+k,w,x,y,m,XTX_CAREFUL);
        }
        at += m;
    }
}

/* Which columns are not zero in the rows of a cell of a job: a bit for each. */
typedef struct {
    row_pass *pass;
    product_plan *plan;
    row_worker *workers;
    int result, block;
    uint64_t ***seen;    /* by worker and job, or NULL */
} blank_pass;

static int mask_words(const row_job *job) { return (job->width+63)/64; }

static void blank_rows(void *ctx, int t, xtx_len start, xtx_len end, int first, int last)
{
    (void)last;
    const blank_pass *r = ctx;
    const row_pass *p = r->pass;
    const product_plan *q = r->plan;
    row_worker *worker = r->workers+t;
    const int *record = p->results+XTX_RESULT_WORDS*r->result;
    row_panel *side[2] = {record[1] < 0 ? (row_panel *)&unit_panel : worker->panels+record[1],
                          record[2] < 0 ? (row_panel *)&unit_panel : worker->panels+record[2]};
    if (first) {
        worker->valid = 1;
        for (int k = 0; k < p->nd; k++) worker->panels[k].late = 0;
        for (int j = 0; j < q->njobs; j++) if (r->seen[t][j]) {
            const row_job *job = q->jobs+j;
            memset(r->seen[t][j],0,(size_t)job->buckets*(q->groups+q->excluded)*mask_words(job)*sizeof(uint64_t));
        }
    }
    if (!worker->valid) return;
    double tmp[EXPR_VALUES];
    const double *v[XTX_EXPR_MAX];
    uint64_t mask[XTX_BLOCK_ROWS];
    int block = r->block;
    size_t at_index = (size_t)t*block;
    for (xtx_len at = start; at < end; ) {
        int m = end-at < block ? (int)(end-at) : block;
        if (!load_rows(p,worker->panels,at,m,block,at_index,tmp,v)) {
            worker->valid = 0;
            return;
        }
        if (p->by.codes) group_index(p,at,m,worker->scratch.group);
        for (int j = 0; j < q->njobs; j++) if (r->seen[t][j]) {
            const row_job *job = q->jobs+j;
            const row_panel *x = side[job->side];
            int words = mask_words(job);
            for (int from = 0, rows; from < m; from += rows) {
                rows = m-from < XTX_BLOCK_ROWS ? m-from : XTX_BLOCK_ROWS;
                const int *index = cell_index(p,job->axis,NULL,job->buckets,at_index,from,rows,&worker->scratch);
                for (int u = 0; u < words; u++) {
                    memset(mask,0,(size_t)rows*sizeof(*mask));
                    for (int c = 64*u; c < job->width && c < 64*(u+1); c++) {
                        const double *z = column_values(x->columns+x->plain[job->first+c],at);
                        if (z) xtx_nonzero_rows(mask,z+from,c-64*u,rows);
                        else for (int i = 0; i < rows; i++) mask[i] |= (uint64_t)1 << (c-64*u);
                    }
                    for (int i = 0; i < rows; i++) r->seen[t][j][(size_t)(index ? index[i] : 0)*words+u] |= mask[i];
                }
            }
        }
        at += m;
    }
}

/* A table of levels by numeric columns can have many cells without any
   nonzero term, as for dummy variables by cluster. Their sums are zero,
   but a bound from the whole column cannot tell. One pass over the signs
   of life of the columns settles them all. Returns the number of cells. */
static int settle_blanks(row_pass *p, product_plan *q, row_worker *workers, int T, int block, double work, int k)
{
    int found = 0, wanted = 0;
    blank_pass pass = {p,q,workers,k,block,xtx_alloc(T,sizeof(*pass.seen))};
    for (int t = 0; t < T; t++) {
        pass.seen[t] = xtx_alloc(q->njobs,sizeof(**pass.seen));
        for (int j = 0; j < q->njobs; j++) pass.seen[t][j] = NULL;
    }
    for (int j = 0; j < q->njobs; j++) {
        const row_job *job = q->jobs+j;
        xtx_len cells = (xtx_len)job->buckets*(q->groups+q->excluded);
        const double *table = q->states->cells+job->base;
        int zero = 0;
        for (xtx_len r = 0; r < cells && !zero; r++) for (int c = 0; c < job->width; c++)
            zero |= table[2*job->stride*r+c] == 0 && table[2*job->stride*r+job->stride+c] == 0;
        if (!zero || (double)cells*mask_words(job)*T*sizeof(uint64_t) > XTX_RED_MAX_BYTES) continue;
        for (int t = 0; t < T; t++) pass.seen[t][j] = xtx_alloc((size_t)cells*mask_words(job),sizeof(uint64_t));
        wanted = 1;
    }
    if (!wanted) return 0;
    xtx_reduce_batches(p->by.n,T,1,block,work,blank_rows,&pass);
    for (int t = 0; t < T; t++) if (!workers[t].valid) return 0;
    for (int j = 0; j < q->njobs; j++) if (pass.seen[0][j]) {
        const row_job *job = q->jobs+j;
        xtx_len cells = (xtx_len)job->buckets*(q->groups+q->excluded);
        double *table = q->states->cells+job->base;
        int words = mask_words(job);
        for (int t = 1; t < T; t++) for (xtx_len i = 0; i < cells*words; i++) pass.seen[0][j][i] |= pass.seen[t][j][i];
        for (xtx_len r = 0; r < cells; r++) for (int c = 0; c < job->width; c++) {
            double *sum = table+2*job->stride*r+c, *error = sum+job->stride;
            if (*sum != 0 || *error != 0 || (pass.seen[0][j][r*words+c/64] >> c%64 & 1)) continue;
            *error = -0.0;
            found++;
        }
    }
    return found;
}

static void join_fixes(const product_plan *q, int workers)
{
    for (int t = 1; t < workers; t++) for (int k = 0; k < 2; k++) for (int i = 0; i < q->marked[k]; i++) {
        void *to = q->fixes[k][0];
        const void *from = q->fixes[k][t];
        if (q->tier == EXACT) xtx_exact_merge((xtx_exact *)to+i,(const xtx_exact *)from+i,0);
        else if (k) xtx_wide_merge((xtx_wide *)to+i,(const xtx_wide *)from+i);
        else xtx_dot_merge((xtx_dot *)to+i,(const xtx_dot *)from+i);
    }
}

static void clear_marks(product_plan *q)
{
    q->marked[0] = q->marked[1] = 0;
    q->slot = NULL;
    for (int i = 0; i < q->nsets; i++) q->sets[i].slot = NULL;
}

static int repair_product(row_pass *p, product_plan *q, row_worker *workers, int T, int block, double work,
                          int k, double *out, xtx_len width)
{
    repair_pass job = {p,q,workers,k,block};
    for (int tier = REPAIRED; tier <= EXACT; tier++) {
        q->tier = tier;
        q->limit = (int)fmin(INT_MAX/2,XTX_RED_MAX_BYTES/(double)fix_size(q,1)/T);
        for (int left = 1; left; ) {
            void *mark = xtx_mark();
            clear_marks(q);
            if (!assemble(q,out,width,MARK,1)) {
                xtx_release(mark);
                clear_marks(q);
                return XTX_ROW_OK;
            }
            for (int i = 0; i < 2; i++) {
                q->fixes[i] = xtx_alloc(T,sizeof(*q->fixes[i]));
                for (int t = 0; t < T; t++) q->fixes[i][t] = xtx_alloc((size_t)q->marked[i]+1,fix_size(q,i));
            }
            /* A careful or exact sum takes several times the work. */
            xtx_reduce_batches(p->by.n,T,1,block,8*work,repair_rows,&job);
            for (int t = 0; t < T; t++) if (!workers[t].valid) return XTX_ROW_DECLINED;
            join_fixes(q,T);
            left = assemble(q,out,width,tier,1);
            xtx_release(mark);
            if (left < 0) return XTX_ROW_DECLINED;
            if (tier != EXACT) break;
        }
    }
    clear_marks(q);
    return XTX_ROW_OK;
}

/* Visit only strips containing a requested cell. A bounded strip of
   ordinary sums handles products wider than the worker budget. The
   same traversal resolves marked cells exactly from original inputs. */
static int scan_strips(row_pass *p, const row_panel *base, int workers, int block, int k, xtx_len size,
                       enum strip_mode mode)
{
    const int *r = p->results+XTX_RESULT_WORDS*k;
    if (!xtx_row_dependencies(&p->use,p->nd,p->nc,p->nodes,p->ops,1,r)) return 0;
    double *out = p->out[k];
    void *mark = xtx_mark();
    row_panel panels[XTX_EXPR_MAX];
    memcpy(panels,base,p->nd*sizeof(*panels));
    if (r[1] >= 0) row_storage(panels+r[1],p->design+r[1],block);
    if (r[2] >= 0 && r[2] != r[1]) row_storage(panels+r[2],p->design+r[2],block);

    /* Rows are read one at a time here, with all of their weights. */
    memset(p->weight,0,sizeof(p->weight));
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
        double lo = INFINITY, hi = 0, buf[XTX_BLOCK_ROWS];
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

/* Rows at .. at+m-1 as BLAS reads them, and their leading dimension. */
static const double *dense_rows(const xtx_row_design *d, xtx_len at, int m, double *pack, int *ld)
{
    *ld = d->matrix ? (int)d->n : m;
    if (d->matrix) return d->matrix+at;
    xtx_pack_numeric(d->S,d->order,at,m,pack);
    return pack;
}

typedef struct {
    int workers;
    xtx_len capacity;         /* maximum ordinary cells per worker */
} row_budget;

/* For independent signed tables, combine buckets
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
    const row_pass *pass;
    const xtx_row_design *d;
    const double *w;
    double most, *out;        /* most: of |w| */
    int rounded;              /* sums of the entries w x of a scaled matrix */
    /* By worker: `size` is known after its first strip. */
    struct { double *table, *count, *size, norms[XTX_BLOCK_LANES]; uint64_t *seen; int sized; } *workers;
} column_task;

/* One column at a time, with an estimate for each sum. */
static void finish_columns(const column_task *job, int t, int j, int width)
{
    const row_pass *p = job->pass;
    xtx_len n = job->d->n, G = p->by.domain;
    double *out = job->out+j;
    xtx_dot *s = (xtx_dot *)job->workers[t].table;
    if (job->rounded) out[0] = NAN;    /* this needs the general route */
    else for (int k = 0; k < width; k++) {
        memset(s,0,(size_t)G*sizeof(*s));
        group_column(s,p->by,0,(int)n,job->d->matrix+n*(j+k),job->w);
        for (xtx_len g = 0; g < G; g++) out[k+job->d->p*g] = xtx_dot_value(s+g,p->error_scale);
    }
}

/* Mark the cells of a strip that met only zeros, as settle_blanks() does.
   Returns their number. */
static xtx_len blank_strip(const column_task *job, int t, int j, int width)
{
    const row_pass *p = job->pass;
    xtx_len n = job->d->n, rows = (xtx_len)p->by.domain+1, found = 0;
    double *table = job->workers[t].table;
    uint64_t *seen = job->workers[t].seen;
    memset(seen,0,(size_t)rows*sizeof(*seen));
    int group[XTX_BLOCK_ROWS];
    uint64_t mask[XTX_BLOCK_ROWS];
    for (xtx_len at = 0; at < n; at += XTX_BLOCK_ROWS) {
        int m = n-at < XTX_BLOCK_ROWS ? (int)(n-at) : XTX_BLOCK_ROWS;
        group_index(p,at,m,group);
        memset(mask,0,(size_t)m*sizeof(*mask));
        for (int k = 0; k < width; k++) xtx_nonzero_rows(mask,job->d->matrix+n*(j+k)+at,k,m);
        for (int i = 0; i < m; i++) seen[group[i]] |= mask[i];
    }
    for (xtx_len g = 0; g < rows; g++) for (int k = 0; k < width; k++) {
        double *sum = table+2*XTX_BLOCK_LANES*g+k, *error = sum+XTX_BLOCK_LANES;
        if (*sum != 0 || *error != 0 || (seen[g] >> k & 1)) continue;
        *error = -0.0;
        found++;
    }
    return found;
}

/* One strip of columns, from its table. With m rows in a group, its
   compensated sum is off by less than (m epsilon)^2 times the sum of
   |w x|, which is below max |w| sqrt(m) |x|. */
static void finish_strip(const column_task *job, int t, int j, int width)
{
    const row_pass *p = job->pass;
    xtx_len n = job->d->n, G = p->by.domain;
    const double *count = job->workers[t].count;
    double *size = job->workers[t].size, *out = job->out+j, bound[XTX_BLOCK_LANES];
    if (!job->workers[t].sized)
        for (xtx_len g = 0; g < G; g++) size[g] = (count[g]+3)*(count[g]+3)*sqrt(count[g]);
    job->workers[t].sized = 1;
    int ok = 1;
    for (int k = 0; k < width; k++) {
        double norm = sqrt(job->workers[t].norms[k]);
        bound[k] = DBL_EPSILON*DBL_EPSILON*job->most*norm;
        /* The squares of a small column can all have underflowed. */
        ok &= norm > XTX_VALUE_LEAST && norm < XTX_VALUE_MOST;
    }
    if (ok && xtx_table_totals(out,job->d->p,job->workers[t].table,width,XTX_BLOCK_LANES,size,bound,G))
        ok = blank_strip(job,t,j,width) && !xtx_table_totals(out,job->d->p,job->workers[t].table,width,XTX_BLOCK_LANES,size,bound,G);
    if (!ok) finish_columns(job,t,j,width);
}

/* Assign strips of columns. A worker reuses one table for all of its
   strips, even when an interrupt check splits a strip into chunks. */
static void group_columns(void *ctx, int t, xtx_len at, xtx_len end, int first, int last)
{
    (void)first; (void)last;
    column_task *job = ctx;
    const row_pass *p = job->pass;
    const xtx_row_design *d = job->d;
    xtx_len n = d->n, rows = (xtx_len)p->by.domain+1;
    double *table = job->workers[t].table, *count = job->workers[t].count;
    int group[XTX_BLOCK_ROWS];
    while (at < end) {
        int j = (int)(at/n)*XTX_BLOCK_LANES, width = d->p-j < XTX_BLOCK_LANES ? d->p-j : XTX_BLOCK_LANES;
        xtx_len row = at%n;
        int m = (int)(n-row < end-at ? n-row : end-at);
        if (m > XTX_BLOCK_ROWS) m = XTX_BLOCK_ROWS;
        if (width == 1 && !job->rounded) {
            /* A smaller table, which more often fits the caches. */
            if (!row) finish_columns(job,t,j,1);
            at += n-row < end-at ? n-row : end-at;
            continue;
        }
        if (!row) {
            memset(table,0,2*XTX_BLOCK_LANES*(size_t)rows*sizeof(double));
            memset(job->workers[t].norms,0,sizeof job->workers[t].norms);
        }
        group_index(p,row,m,group);
        xtx_scatter_columns(table,job->workers[t].sized ? NULL : count,group,job->w ? job->w+row : NULL,NULL,d->matrix+n*j+row,(int)n,width,
                            XTX_BLOCK_LANES,m,!job->rounded,job->workers[t].norms);
        if (row+m == n) finish_strip(job,t,j,width);
        at += m;
    }
}

/* Each worker has a copy of the sums, to clear and to merge. With n updates
   in all and s sums, T workers take n/T + T s steps, least at sqrt(n/s). */
static int best_workers(double updates, double sums, int workers)
{
    double most = sqrt(updates/fmax(1,sums));
    return most < 1 ? 1 : most < workers ? (int)most : workers;
}

/* Independent columns need no copies of the full group table and
   no worker merge. Keep computed weights in the shared row program.
   Any uncertain cell goes through the general checked route below. */
static int grouped_score(row_pass *p, const xtx_row_design *d, int root,
                         const row_budget *budget, double *out)
{
    xtx_len n = d->n, G = p->by.domain;
    const int *op = p->ops+3*root;
    const double *w = NULL, *scale = d->S ? scale_vector(d) : NULL;
    xtx_row_design plain = *d;
    if (!d->matrix) {
        /* A matrix times a vector, like the scores of a regression. The
           sums are those of its rounded entries. */
        const double *matrix = scale && !d->raw ? xtx_matrix_view(d->S) : NULL;
        if (!matrix || d->S->n != n || d->S->p != d->p) return 0;
        plain = (xtx_row_design){.matrix=matrix,.n=n,.p=d->p};
        d = &plain;
    }
    if (op[0] == XTX_EXPR_INPUT) {
        const xtx_row_input *x = p->columns+op[1];
        if (x->length == 1) {
            if ((x->real ? x->real[0] : x->integer[0]) != 1) return 0;
        } else {
            if (!x->real) return 0;
            w = x->real;
        }
    } else if (op[0] != XTX_EXPR_ONE) return 0;
    if (n > INT_MAX || (w && scale)) return 0;
    if (scale) w = scale;
    size_t cells = 2*XTX_BLOCK_LANES*((size_t)G+1);
    xtx_len cap = (xtx_len)(XTX_RED_MAX_BYTES/sizeof(double)/cells);
    if (!cap) return 0;
    int strips = (d->p+XTX_BLOCK_LANES-1)/XTX_BLOCK_LANES, T = xtx_reduce_threads(p->threads,strips,(double)n*d->p,0);
    if (T > cap) T = (int)cap;
    /* Count steps on the longest worker. When columns leave workers idle
       a row split can still do less work, with a table for each worker. */
    double sums = 2.*G;
    int rows = best_workers(n,sums,budget->workers);
    double row_work = (xtx_block_count(n,rows)+rows*sums)*d->p;
    double col_work = fmin(d->p,(double)xtx_block_count(strips,T)*XTX_BLOCK_LANES)*(n+sums);
    if (d->p <= budget->capacity/G && row_work < col_work) return 0;
    /* All results in this call share a pinned partition. A successful
       full check covers the remaining columns, row batches and retries. */
    if (!p->groups_checked) {
        if (!valid_groups(p->by,0,n)) return 0;
        p->groups_checked = 1;
    }
    xtx_extent weights = w ? xtx_block_extent(w,(int)n) : (xtx_extent){1,1,1,0,1};
    if (!weights.finite || weights.most > XTX_WEIGHT_MOST || weights.least < XTX_WEIGHT_LEAST) return 0;
    void *mark = xtx_mark();
    column_task job = {.pass=p,.d=d,.w=w,.most=weights.most,.out=out,.rounded=scale != NULL,
                       .workers=xtx_alloc(T,sizeof(*job.workers))};
    for (int t = 0; t < T; t++) {
        /* A row of the table is a line of the cache. */
        job.workers[t].table = xtx_alloc(cells+8,sizeof(double));
        job.workers[t].table += (64-(uintptr_t)job.workers[t].table%64)%64/sizeof(double);
        job.workers[t].count = xtx_alloc(2*((size_t)G+1),sizeof(double));
        job.workers[t].size = job.workers[t].count+G+1;
        job.workers[t].seen = xtx_alloc((size_t)G+1,sizeof(uint64_t));
        memset(job.workers[t].count,0,((size_t)G+1)*sizeof(double));
        job.workers[t].sized = 0;
    }
    /* Include initialization and finalization, even for empty groups. */
    xtx_reduce_batches(n*strips,T,(int)n,1,4+8.*G/n,group_columns,&job);
    xtx_release(mark);
    /* Every active nonfinite weight or entry also leaves a nonfinite
       cell. Let the row program perform exact or host replay. */
    return xtx_core_all_finite(out,G*d->p);
}

/* Workers that share the rows each need a copy of the result, to clear and
   to merge. They share the columns of a wide product instead, without any
   copy, if its longest strip is no more than the work of one of them: 1/T of
   the p^2/2 cells of X'X. This depends on the product alone: the numbers do
   not change with the other results of the pass. */
static void share_work(const row_pass *p, product_plan *q, const row_panel *x, const row_panel *y, int threads)
{
    q->workers = threads;
    q->split = 0;
    if (threads < 2 || p->by.codes || !y || x->active != x->dense || y->active != y->dense) return;
    /* Two parts of each sum, and the sums of a tile. */
    double fits = XTX_RED_MAX_BYTES/(3*sizeof(double)*x->dense*y->dense);
    if (y->dense >= 2*threads*xtx_strip(x->dense)) {
        q->workers = 1;
        q->split = threads;
    } else if (fits < threads) q->workers = fits < 1 ? 1 : (int)fits;
}

/* Tables can be large for their few updates. Sums of numeric pairs take an
   update of all of them for each row. */
static int useful_workers(const product_plan *q)
{
    double updates = 0;
    for (int i = 0; i < q->nsets; i++) updates += q->sets[i].kind != ROWS && q->sets[i].kind != DERIVED;
    for (int j = 0; j < q->njobs; j++) updates += q->jobs[j].width;
    return updates > 0 ? best_workers(q->total*updates,q->size-q->tiles,q->workers) : q->workers;
}

static int row_workers(const row_pass *p, int k, int threads)
{
    return p->plan[k] ? p->plan[k]->workers : threads;
}

/* Arithmetic on inputs costs no more than to read them. */
static int cheap_node(const row_pass *p, int node)
{
    const int *op = p->ops+3*node;
    switch (op[0]) {
    case XTX_EXPR_ONE: case XTX_EXPR_INPUT: return 1;
    case XTX_EXPR_ADD: case XTX_EXPR_SUB: case XTX_EXPR_MUL: case XTX_EXPR_DIV: case XTX_EXPR_NEG:
    case XTX_EXPR_SQRT: case XTX_EXPR_ABS: case XTX_EXPR_LT: case XTX_EXPR_MAXIMUM:
        return cheap_node(p,op[1]) && (xtx_row_arity(op[0]) < 2 || cheap_node(p,op[2]));
    default: return 0;
    }
}

/* A primitive is a program with a single result. Select its kernel from
   the same operand, weight and grouping descriptors used by every other
   program. Finish direct dense products here. Stage only row expressions
   that need evaluation or conversion, within the shared scratch budget. */
static int route_product(row_pass *p, int k, row_panel *base, const row_budget *budget)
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
    xtx_len size = shape.width*G;
    /* One row of sums per group leaves the caches if there are many groups.
       The sums of a few columns can still fit. */
    if (p->by.codes && a >= 0 && b < 0 && !p->diagonal &&
        grouped_score(p,d+a,root,budget,p->out[k])) {
        p->route[k] = COMPLETE;
        p->offset[k+1] = p->offset[k];
        return XTX_ROW_OK;
    }
    if (a != XTX_ROW_OUTPUT && mapped_product(a < 0 ? NULL : base+a,b < 0 ? NULL : base+b,G,budget->workers,n)) {
        const row_panel *x = a < 0 ? &unit_panel : base+a, *y = b < 0 ? NULL : base+b;
        /* X'1 is a sum. A scalar one multiplies exactly, including
           subnormal entries, and needs no product residual. */
        const int *op = ops+3*root;
        const xtx_row_input *w = op[0] == XTX_EXPR_INPUT ? p->columns+op[1] : NULL;
        int ones = op[0] == XTX_EXPR_ONE ||
                   (w && w->length == 1 && (w->real ? *w->real : *w->integer) == 1);
        product_plan shared;
        share_work(p,&shared,x,y,budget->workers);
        product_plan *q;
        for (int planned = 0; ; planned = 1) {
            void *mark = xtx_mark();
            q = plan_product(x,y,p->diagonal,!ones,p->by,shared.workers,XTX_RED_MAX_BYTES/shared.workers);
            if (q) q->workers = shared.workers;
            /* A large table can fit, or take less time, with fewer copies. */
            int fewer = q ? useful_workers(q) : 1;
            if (planned || shared.split || fewer >= shared.workers) break;
            shared.workers = fewer;
            xtx_release(mark);
        }
        if (q) {
            q->split = shared.split;
            /* Most scores are far from zero, and the others need another
               pass. That one should not take long to compute the weight. */
            if (q->unit && !ones && cheap_node(p,root)) q->effort = XTX_LIGHT;
            q->lazy_weight = q->effort == XTX_LIGHT && !q->nsets && w && w->real && w->length != 1;
            /* The mapped loop skips structural zeros. Its weights must
               be finite or the ordinary caller will use raw rows. */
            if (!x->matrix || (y && !y->matrix)) p->propagate = 0;
            p->route[k] = MAPPED;
            p->plan[k] = q;
            for (int side = 0; side < 2; side++) {
                int used = q->block_kind == TILES;
                for (int j = 0; j < q->njobs; j++) used |= q->jobs[j].side == side;
                int id = side && b >= 0 ? b : a;
                if (used && id >= 0) base[id].lead = 1;
            }
            p->offset[k+1] = p->offset[k];
            return XTX_ROW_OK;
        }
        size = budget->capacity+1;
    }
    if (a == XTX_ROW_OUTPUT) {
        p->route[k] = COPY_ROWS;
        size = 0;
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

static xtx_extent column_extent(const double *v, xtx_len n)
{
    xtx_extent e = {INFINITY,0,0,0,1};
    for (xtx_len at = 0; at < n; at += 65536) xtx_extent_join(&e,xtx_block_extent(v+at,n-at < 65536 ? (int)(n-at) : 65536));
    return e;
}

/* The dot product of a column and the weight shows its own overflow. It can
   lose terms by underflow only if it is tiny. Then look at the range. */
static void inspect_columns(const row_pass *p, product_plan *q, const row_panel *x, int a, int block,
                            const double *weight)
{
    product_state *s = q->states;
    const xtx_wide *cells = (const xtx_wide *)(s->cells+q->tile_base);
    for (int i = 0; i < x->dense; i++) {
        const row_column *c = x->columns+x->plain[i];
        int tiny = q->weighted && cells[i].base != 0 && !(fabs(cells[i].sum+cells[i].error) >= DBL_MIN/DBL_EPSILON);
        if (isfinite(cells[i].bound) && !tiny) continue;
        if (weight) {
            s->weight = column_extent(weight,p->by.n);
            observe_range(s,s->weight,XTX_WEIGHT_LEAST,XTX_WEIGHT_MOST);
            weight = NULL;
        }
        if (c->value) for (xtx_len at = 0; at < p->by.n; at += block) {
            int m = p->by.n-at < block ? (int)(p->by.n-at) : block;
            observe_range(s,xtx_block_extent(late_values(p->design+a,x,x->plain[i],at,0,m,block),m),XTX_VALUE_LEAST,XTX_VALUE_MOST);
        }
    }
}

/* A loss by underflow is far below the bound of a cell if all norms, and
   the weights, are near one. The bound then needs no range. */
static int vouched(const product_plan *q)
{
    const product_state *s = q->states;
    if (s->irregular) return 0;
    for (int k = 0; k < (q->same ? 1 : 2); k++) for (int c = 0; q->deferred[k] && c < q->side[k]->dense; c++) {
        double norm = s->norms[k][c];
        if (q->side[k]->columns[q->side[k]->plain[c]].value && !(norm >= XTX_VALUE_LEAST && norm <= XTX_VALUE_MOST)) return 0;
    }
    return 1;
}

/* The ranges that were left out of the pass. */
static void observe_deferred(product_plan *q, int threads)
{
    for (int k = 0; k < (q->same ? 1 : 2); k++) if (q->deferred[k]) {
        const row_panel *x = q->side[k];
        int first = x->levelled_values, count = x->values-first, c;
        xtx_extent *e = xtx_alloc(count,sizeof(*e));
#ifdef _OPENMP
        int T = xtx_reduce_threads(threads,count,(double)q->total*count,0);
#pragma omp parallel for if(T > 1) num_threads(T) schedule(static)
#else
        (void)threads;
#endif
        for (c = 0; c < count; c++) {
            e[c] = column_extent(x->columns[x->value_of[first+c]].value,q->total);
        }
        for (c = 0; c < count; c++) observe_range(q->states,e[c],XTX_VALUE_LEAST,XTX_VALUE_MOST);
        q->deferred[k] = 0;
    }
}

static int finish_product(row_pass *p, int k, row_worker *workers, int T, int block, double work)
{
    product_plan *q = p->plan[k];
    int a = p->results[XTX_RESULT_WORDS*k+1];
    xtx_len width = a < 0 ? 1 : p->design[a].p;
    finish_states(q,q->workers,block);
    if (!vouched(q)) observe_deferred(q,p->threads);
    /* A level skips the zeros of a row, which must meet such a value. */
    if (q->states->nonfinite && !(q->side[0]->matrix && (q->same || q->unit || q->side[1]->matrix)))
        return XTX_ROW_DECLINED;
    q->width = (int)(p->width[k]/width);
    if (q->lazy && a >= 0) {
        const int *op = p->ops+3*p->results[XTX_RESULT_WORDS*k+3];
        inspect_columns(p,q,workers->panels+a,a,block,q->lazy_weight ? p->columns[op[1]].real : NULL);
    }
    if (q->states->nonfinite && !q->side[0]->matrix) return XTX_ROW_DECLINED;
    if (!q->in_place) xtx_zero(p->out[k],p->width[k]*p->by.domain);
    widen_norms(q);
    derive_sets(q);
    int doubts = assemble(q,p->out[k],width,ESTIMATE,T);
    if (doubts && (q->deferred[0] || q->deferred[1])) {
        observe_deferred(q,p->threads);
        if (q->states->irregular) {
            /* All bounds now count the loss by underflow. */
            widen_norms(q);
            derive_sets(q);
            if (q->in_place) for (xtx_len j = 0; j < p->width[k]; j++) p->out[k][j] = NAN;
            else assemble(q,p->out[k],width,ESTIMATE,T);
        }
    }
    if (doubts && !q->in_place && !q->states->nonfinite) {
        p->all = 1;
        void *mark = xtx_mark();
        int settled = settle_blanks(p,q,workers,T,block,work,k);
        xtx_release(mark);
        p->all = 0;
        if (settled) doubts = assemble(q,p->out[k],width,ESTIMATE,T);
    }
    if (doubts) {
        p->all = 1;
        int status = q->states->nonfinite ? XTX_ROW_DECLINED :
            repair_product(p,q,workers,T,block,work,k,p->out[k],width);
        p->all = 0;
        /* The marks stay for the host's own arithmetic. */
        if (status == XTX_ROW_DECLINED && p->propagate) return XTX_ROW_OK;
        if (status != XTX_ROW_OK) return status;
        if (q->overflow) p->status = XTX_ROW_OVERFLOW;
    }
    p->route[k] = COMPLETE;
    return XTX_ROW_OK;
}

static void merge_product(row_pass *p, int k, row_totals totals)
{
    xtx_len size = p->offset[k+1]-p->offset[k];
    double *out = p->out[k];
    for (xtx_len j = 0; j < size; j++) out[j] = merge_cells(&totals,j);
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
    }
    if (!nr) return XTX_ROW_OK;
    if (!xtx_row_dependencies(&p->use,p->nd,p->nc,p->nodes,p->ops,nr,records))
        return XTX_ROW_DECLINED;
    for (int t = 0; t < T; t++) {
        workers[t].part = xtx_alloc(length ? length : 1,sizeof(xtx_dot));
        memset(workers[t].part,0,(size_t)length*sizeof(xtx_dot));
    }
    int rows = row_workers(p,begin,T);
    for (int k = begin; k < limit; k++) if (p->plan[k]) start_product(p->plan[k],p,rows,block,p->out[k]);
    /* The work of a mapped product is not in the size of its output. */
    for (int k = begin; k < limit; k++) if (p->plan[k]) {
        const product_plan *q = p->plan[k];
        work += (double)q->side[0]->active*q->side[1]->active/(q->same ? 2 : 1);
    }
    row_batch batch = {p,workers,block,begin,limit};
    xtx_reduce_batches(n,rows,1,block,work,accumulate_rows,&batch);
    for (int t = 0; t < rows; t++) if (!workers[t].valid) return XTX_ROW_DECLINED;
    for (int k = begin; k < limit; k++) {
        if (p->plan[k]) {
            int status = finish_product(p,k,workers,T,block,work);
            if (status != XTX_ROW_OK) return status;
        } else if (p->offset[k] != p->offset[k+1]) {
            row_totals totals = {T,workers,p->offset[k]-p->offset[begin],p->error_scale};
            merge_product(p,k,totals);
        }
    }
    return XTX_ROW_OK;
}

/* Of one worker. This does not depend on the use of the design. Numeric
   products can take turns in the buffer of a single one (late_values()). */
static double scratch_bytes(const xtx_row_design *d, int mapped, int block, int turns)
{
    if (!d->S || (d->matrix && d->n <= INT_MAX)) return 0;
    if (!mapped) return (double)block*d->p*(sizeof(int)+sizeof(double));
    double row = 0, most = 0;
    for (int j = 0; j < d->S->nt; j++) {
        const sterm *t = d->S->t+j;
        double values = t->nn > 1 || (t->nn && d->scales) ? (double)t->ns*sizeof(double) : 0;
        if (t->nf) row += sizeof(int);
        if (turns && !t->nf && values) most = sizeof(double);
        else row += values;
    }
    return (row+most)*block;
}

static int reduce_rows(int nd, const xtx_row_design *d, int nc, const xtx_row_input *columns,
                    int nodes, const int *ops, int nr, const int *results, double **out, int threads,
                    xtx_partition by, int ordinary, int diagonal)
{
    row_pass p = {.nd=nd,.nc=nc,.design=d,.columns=columns,.nodes=nodes,.ops=ops,
                  .results=results,.by=by,.out=out,.threads=threads,.status=XTX_ROW_OK,.diagonal=diagonal,
                  .groups_checked=by.checked};
    if (!xtx_row_dependencies(&p.use,nd,nc,nodes,ops,nr,results) || !d || !out || (nc && !columns)) return 0;
    const int *codes = by.codes;
    int G = by.domain;
    /* Only a direct sum of products can defer exceptional arithmetic to
       its affected cells. Prepared expressions retain strict validation. */
    if (ordinary && nr == 1 && nodes == 1 && results[1] >= 0 &&
        (ops[0] == XTX_EXPR_ONE || ops[0] == XTX_EXPR_INPUT))
        p.propagate = ordinary;
    xtx_len n = d[0].n;
    if (by.n != n || by.origin != 1 || n <= 0 || G < 1 || (!codes && G != 1)) return 0;
    /* Only live inputs require data checks. */
    for (int j = 0; j < nd; j++) {
        if (d[j].n != n || d[j].p <= 0 || d[j].p >= PTRDIFF_MAX/nd ||
            (p.use.design[j] && !d[j].matrix && !d[j].S && !d[j].entries && !d[j].composite) ||
            (d[j].S && (d[j].S->n != n || d[j].S->p != d[j].p)) ||
            (d[j].composite && (d[j].composite->n != n || xtx_jrows_width(d[j].composite) != d[j].p)) ||
            (d[j].matrix && n > PTRDIFF_MAX / (xtx_len)sizeof(double) / d[j].p)) return 0;
    }
    int slots = nodes;
    for (int j = 0; j < nodes; j++) {
        int op = ops[3*j], a = ops[3*j+1], b = ops[3*j+2];
        if (op == XTX_EXPR_QUAD && (!columns[b].real || columns[b].length != (xtx_len)d[a].p*d[a].p)) return 0;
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
    /* A mapped term stores a few columns of a row, whatever its number of
       levels. Size blocks from the columns stored by all designs, also those
       without a use, so that the outputs asked for do not move the
       boundaries of blocks. */
    row_panel base[XTX_EXPR_MAX] = {0};
    const sctx *mapped_terms[XTX_EXPR_MAX] = {0};
    xtx_len width = 0;
    int mapped[XTX_EXPR_MAX], actives[XTX_EXPR_MAX];
    for (int j = 0; j < nd; j++) {
        int active = d[j].p;
        mapped[j] = 0;
        if (d[j].S && !d[j].raw && !(d[j].matrix && n <= INT_MAX)) {
            void *mark = xtx_mark();
            const sctx *terms = xtx_mapped_terms(d[j].S,&base[j].active);
            int fits = mapped[j] = terms && panel_columns(&p,base+j,terms);
            if (fits) active = base[j].active;
            if (fits && p.use.design[j]) mapped_terms[j] = terms;
            else {
                xtx_release(mark);
                base[j] = (row_panel){0};
            }
        }
        width += active;
        actives[j] = active;
    }
    int block = stream ? EXPR_VALUES : xtx_block_rows(1+width,XTX_BLAS_PANEL);
    int tall = width < XTX_BLOCK_ROWS ? (int)width : XTX_BLOCK_ROWS;
    if (!stream && block < tall) block = tall;
    if (block > EXPR_VALUES/slots) block = EXPR_VALUES/slots;
    if (!stream && block > XTX_BLOCK_ROWS) block = XTX_BLOCK_ROWS;
    /* The sums of one product with a vector read each column in place. A
       longer run of it suits the memory, if the worker keeps little else. */
    if (ordinary != XTX_ROW_STRICT && nr == 1 && !by.codes && results[1] >= 0 && results[2] < 0) {
        double row = sizeof(double)+scratch_bytes(d+results[1],mapped[results[1]],1,1);
        int longest = (int)(XTX_BLAS_PANEL*sizeof(double)/2/row);
        if (longest > EXPR_VALUES/slots) longest = EXPR_VALUES/slots;
        if (longest > block) block = longest;
    }
    for (int j = 0; j < nd; j++) {
        if (!p.use.design[j]) continue;
        if (d[j].matrix && n <= INT_MAX) matrix_panel(base+j,d+j);
        else if (mapped_terms[j]) {
            bind_columns(&p,base+j,mapped_terms[j],j,block);
            p.unpack[j] = 0; /* the mapped panel also serves projections */
        }
    }
    /* The full program determines the row partition, even when the
       caller selects only a score or only an objective. */
    double work = (double)width+nodes;
    for (int j = 0; j < nodes; j++) if (ops[3*j] == XTX_EXPR_QUAD) {
        double active = base[ops[3*j+1]].active;
        if (!base[ops[3*j+1]].columns) return XTX_ROW_DECLINED;
        work += active*active;
    }
    p.block = block;
    /* A worker keeps the indices of factors and its own products. Other
       columns are read in place. BLAS multiplies several pairs at once.
       A program counts all pairs of designs, for the same reason. */
    double panel_bytes = 0, pairs = 0;
    for (int j = 0; j < nd; j++) panel_bytes += scratch_bytes(d+j,mapped[j],block,0);
    if (ordinary == XTX_ROW_STRICT) {
        for (int j = 0; j < nd; j++) for (int k = j; k < nd; k++) pairs += (double)actives[j]*actives[k]/8;
    } else for (int k = 0; k < nr; k++) {
        const int *r = results+XTX_RESULT_WORDS*k;
        if (r[1] >= 0 && r[2] >= 0) pairs += (double)actives[r[1]]*actives[r[2]]/8;
    }
    int T = xtx_reduce_threads(threads,n,(double)n*(work+pairs),stream ? 0 : panel_bytes/sizeof(double));
    p.error_scale = xtx_dot_error_scale(n);
    row_budget budget = {.workers=T,
                         .capacity=(xtx_len)(XTX_RED_MAX_BYTES/sizeof(xtx_dot)/T)};
    int serial = 1, complete = 0;
    for (int k = 0; k < nr; k++) {
        int status = route_product(&p,k,base,&budget);
        if (status != XTX_ROW_OK) return status;
        if (p.route[k] == COMPLETE) complete++;
        else if (p.route[k] != STRIPED) serial = 0;
    }
    if (complete == nr) return p.status;
    for (int k = 0; k < nr; k++) if (p.route[k] == COPY_ROWS && results[XTX_RESULT_WORDS*k+1] == XTX_ROW_OUTPUT)
        p.direct[results[XTX_RESULT_WORDS*k+3]] = out[k];
    if (!by.omit_zero) for (int j = 0; j < nodes; j++) {
        int used = ops[3*j] != XTX_EXPR_INPUT && ops[3*j] != XTX_EXPR_ONE;
        for (int k = 0; k < nr; k++) used |= results[XTX_RESULT_WORDS*k+3] == j && !p.plan[k];
        for (int i = j+1; i < nodes; i++)
            used |= xtx_row_arity(ops[3*i]) && (ops[3*i+1] == j || ops[3*i+2] == j);
        p.weight[j] = !used;
    }
    if (serial) T = 1;
    if ((size_t)T > SIZE_MAX/sizeof(row_panel)/nd ||
        (p.partitions && (size_t)T > SIZE_MAX/sizeof(int)/block)) return XTX_ROW_DECLINED;
    for (partition *q = p.partitions; q; q = q->next) {
        q->levels = xtx_alloc((size_t)T*block,sizeof(int));
        for (encoding *e = q->maps; e; e = e->next)
            e->indices = e->shift >= 0 ? q->levels : xtx_alloc((size_t)T*block,sizeof(int));
    }
    for (int j = 0; j < nodes; j++) if (p.use.live[j] && ops[3*j] == XTX_EXPR_ETA && !p.zero[j]) {
        int a = ops[3*j+1];
        if (base[a].columns || d[a].matrix) p.linear[j] = bind_linear(d+a,base+a,columns+ops[3*j+2]);
    } else if (ops[3*j] == XTX_EXPR_QUAD)
        p.quadratic[j] = bind_quadratic(base+ops[3*j+1],d[ops[3*j+1]].p,columns[ops[3*j+2]].real);
    for (int j = 0; j < nodes; j++) if (p.linear[j] || p.quadratic[j]) {
        const row_panel *x = base+ops[3*j+1];
        for (int i = 0; x->columns && i < x->active; i++) {
            const encoding *e = x->columns[i].levels ? x->columns[i].levels : x->columns[i].fixed;
            if (e) ((encoding *)e)->used = 1;
        }
    }
    /* Columns are never a power of two apart, which would map a row of
       them to a few sets of the cache. */
    xtx_len lead = ((xtx_len)block+7)/8*8+8, tile = 0, own = 0;
    int plans = 0, terms = 0, run = block < XTX_BLOCK_ROWS ? block : XTX_BLOCK_ROWS;
    for (int k = 0; k < nr; k++) if (p.plan[k]) {
        const product_plan *q = p.plan[k];
        xtx_len nx = q->side[0]->dense, ny = q->side[1]->dense;
        plans = 1;
        terms |= q->nterms > 0;
        xtx_len size = q->block_kind != TILES ? 0 : q->split ? q->split*xtx_strip_work((int)nx,(int)ny) :
            xtx_tile_work((int)nx,(int)ny,q->same && !q->weighted);
        if (size > tile) tile = size;
        if (!q->split && size > own) own = size;
    }
    row_worker *workers = xtx_alloc(T,sizeof(*workers));
    for (int t = 0; t < T; t++) {
        row_panel *panels = xtx_alloc(nd,sizeof(*panels));
        memcpy(panels,base,nd*sizeof(*panels));
        workers[t] = (row_worker){.panels=panels};
        row_scratch *z = &workers[t].scratch;
        if (plans) {
            if (terms) {
                double *buf = xtx_alloc(4*(size_t)run,sizeof(double));
                z->terms = (xtx_terms){.value=buf,.low=buf+run,.split=(xtx_split *)(buf+2*(size_t)run)};
            }
            z->group = xtx_alloc(2*(size_t)run+(by.codes ? block : 0),sizeof(int));
            z->index = z->group+(by.codes ? block : 0);
            z->slot = z->index+run;
            /* The first worker calls the threads that share a tile. */
            if (t ? own : tile) z->tile = xtx_alloc(t ? own : tile,sizeof(double));
        }
        for (int j = 0; j < nodes; j++) {
            row_panel *x = panels+ops[3*j+1];
            if ((p.linear[j] || p.quadratic[j]) && !x->gather) {
                x->gather = xtx_alloc(3*(size_t)d[ops[3*j+1]].p,sizeof(double));
                x->most = x->gather+2*(size_t)d[ops[3*j+1]].p;
            }
            if (p.quadratic[j]) x->work = xtx_alloc(quadratic_work(p.quadratic[j],block)+d[ops[3*j+1]].p,sizeof(double));
        }
        for (int j = 0; j < nd; j++) if (base[j].columns || p.unpack[j]) {
            row_panel *x = panels+j;
            if (x->columns) {
                x->late = nr == 1 && p.plan[0] && p.plan[0]->lazy;
                if (x->lead && x->matrix) x->lead = n;
                else if (x->lead) {
                    x->lead = lead;
                    x->pack = xtx_alloc((size_t)lead*x->dense,sizeof(double));
                    x->packed = -1;
                }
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
            if (t) {
                x->terms = workers->panels[j].terms;
                x->view = workers->panels[j].view;
            }
            row_storage(x,d+j,block);
        }
    }
    for (int begin = 0; begin < nr; ) {
        double bytes = 0;
        int limit = begin;
        for (; limit < nr; limit++) {
            double next = (double)(p.offset[limit+1]-p.offset[limit])*T*sizeof(xtx_dot);
            if (p.plan[limit]) next = p.plan[limit]->size*T*sizeof(double);
            if (limit > begin && (bytes+next > XTX_RED_MAX_BYTES ||
                                  row_workers(&p,limit,T) != row_workers(&p,begin,T))) break;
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
        if (p.route[k] == STRIPED && !scan_strips(&p,workers->panels,T,block,k,size,STRIP_CHECKED))
            return XTX_ROW_DECLINED;
        int status = XTX_ROW_OK;
        if (!xtx_core_all_finite(out[k],size)) {
            if (!scan_strips(&p,workers->panels,T,block,k,size,STRIP_EXACT)) return XTX_ROW_DECLINED;
            status = result_status(out[k],size);
        }
        if (symmetric)
            for (int g = 0; g < G; g++) xtx_mirror_upper(out[k]+g*p.width[k],symmetric);
        if (p.propagate && status == XTX_ROW_DECLINED) {
            /* After exact finite evaluation only cells with a nonfinite
               operand remain marked. They need the full host operation
               on their own rows, after symmetry has copied the marks. */
            if (!scan_strips(&p,workers->panels,T,block,k,size,STRIP_HOST)) return XTX_ROW_DECLINED;
        } else if (!completed(&p,status)) return XTX_ROW_DECLINED;
    }
    return p.status;
}

int xtx_reduce_rows(int nd, const xtx_row_design *d, int nc, const xtx_row_input *columns,
                    int nodes, const int *ops, int nr, const int *results, double **out, int threads,
                    xtx_partition by, int ordinary)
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
            if (!matrix || d[j].scales || d[j].raw || s->n != d[j].n || s->p != d[j].p) continue;
            if (d != views) {
                memcpy(views,d,nd*sizeof(*d));
                d = views;
            }
            views[j].matrix = matrix;
            views[j].S = NULL;
            views[j].validated = 0;
        }
    }
    return reduce_rows(nd,d,nc,columns,nodes,ops,nr,results,out,threads,by,ordinary,0);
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
    int j, T = xtx_reduce_threads(threads,k,(double)n*k,0);
    double *gather = xtx_alloc((size_t)T*2*p,sizeof(double));
#ifdef _OPENMP
#pragma omp parallel for if(T > 1) num_threads(T) schedule(static)
#endif
    for (j = 0; j < k; j++) {
        double *entry = gather+(xtx_len)xtx_thread_id()*2*p;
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
                z[i] = careful_projection(entry,entry+p,row_terms(d,NULL,p,&beta,0,i,entry,entry+p));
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
                                     xtx_group_membership(NULL,d->n,1,0),XTX_ROW_ORDINARY);
        xtx_release(mark);
        if (status == XTX_ROW_DECLINED) return first;
        first += nr;
        if (first < k && xtx_check_interrupt) xtx_check_interrupt();
    }
    return k;
}

int xtx_reduce_quadratic(const xtx_row_design *d, const double *V, int threads, double *out)
{
    void *mark = xtx_mark();
    xtx_row_input input = {V,NULL,(xtx_len)d->p*d->p};
    int op[] = {XTX_EXPR_QUAD,0,0}, record[] = {0,XTX_ROW_OUTPUT,-1,0};
    int blas = xtx_blas_begin();
    int status = reduce_rows(1,d,1,&input,1,op,1,record,&out,threads,
                             xtx_group_membership(NULL,d->n,1,0),0,0);
    xtx_blas_end(blas);
    xtx_release(mark);
    return status == XTX_ROW_OK && xtx_core_all_finite(out,d->n);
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
        int status = reduce_rows(count,d,weighted,&w,1,input,1,product,&out,threads,by,order,diagonal);
        xtx_release(mark);
        if (status != XTX_ROW_DECLINED) return;
        /* Mapped terms skip structural zeros. Replay nonfinite operands
           with all entries present and the original scale order. */
        int raw = 1;
        for (int j = 0; j < count; j++) {
            raw &= d[j].raw || d[j].matrix;
            d[j].raw = 1;
            d[j].validated = 0;
        }
        if (raw) xtx_error("invalid row product");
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
