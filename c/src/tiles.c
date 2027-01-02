/* Fused row reductions on a prepared design. The host owns all
   inputs and outputs. Scratch is allocated before starting workers. */
#include "xtx_core.h"
#include "xtx_arithmetic.h"
#include <math.h>
#include <limits.h>
#include <float.h>
#include <string.h>

struct xtx_tiles {
    xtx_len n;
    int p, order, rows, indexed, active;
    int packed;  /* numeric terms, multiplied in the row order `entries` */
    int entries;
    xtx_len scratch;
    const double *matrix;
    xtx_tile_buffer buffer;
    void *owner;
    const sctx *design;
    const double *beta, *offset;
    double *eta;
    /* A map with optional varying slopes. Group zero is the reference. */
    const sterm *group, *interaction;
    const double *slope;
    int slope_col, groups;
    const xtx_reductions *extra;
    const double *weights;      /* dense symmetric product without a callback */
    const xtx_reductions *fused; /* extra products gathered with the upper triangle */
    const double *V;
    double *quadratic;
    double vmax;
    const xtx_rows *sparse;
    int *cols;
    double **level;  /* per term with a factor: its coefficient at each level (0 at the reference) */
    int dense_validated;  /* private matrix passed xtx_core_safe_product */
    int structured;       /* the products can be regrouped (xtx_core_struct_ok()) */
    int general;          /* structured, with terms that none of the layouts above has */
    xtx_row_pass *pass;   /* structured_tile(): X b and X'g of its blocks of rows */
    xtx_gram_sum *gram;   /* and X'diag(h)X, for a Hessian */
    int worker;
    xtx_tile_callback fn;
    const void *context;
};
typedef struct xtx_tiles plan;

/* One classifier for dense panels, per-group moments and sparse
   products. A general index-coded layout can accumulate derivatives
   without ever materializing indicator columns. */
static int layout(plan *a, const sctx *s, int reductions)
{
    a->design = s;
    sctx *mapped = NULL;
    int intercept = 0, first = 0, factors = 0, slopes = 0, numeric = 0;
    for (int j = 0; j < s->nt; j++) {
        const sterm *t = s->t+j;
        if (t->L < 1 || t->count < 1 || (!reductions && (t->nf > 1 || t->nn > 1))) return 0;
        if (t->nf) {
            if (t->count != t->kc*(reductions ? t->ns : 1)) return 0;
            /* The levels of a numeric column are a constant step apart,
               except around a numeric component between two factors. */
            for (int f = 0, step = t->fstride[0]; f < t->nf; step *= t->fnc[f++])
                if (t->fstride[f] != step) return 0;
            /* An explicit indicator matrix and its compact map must
               select the same arithmetic, even under cancellation.
               Only copy the term descriptors when a conversion is needed. */
            for (int f = 0; f < t->nf; f++) {
                if (t->cmap[f]) continue;
                if (!t->cm[f]) return 0;
                int levels = t->nrc[f];
                int *col = xtx_alloc(levels, sizeof(int));
                double *val = xtx_alloc(levels, sizeof(double));
                int units = xtx_core_selection(t->cm[f],NULL,levels,t->fnc[f],col,val);
                for (int k = 0; units && k < levels; k++)
                    if (col[k] >= 0 && val[k] != 1) units = 0;
                /* Signed tables have a separate single-factor decoder.
                   A crossed term must select at most one column per row. */
                if (!units) {
                    if (!reductions || t->nf > 1) return 0;
                    continue;
                }
                if (!mapped) {
                    mapped = xtx_alloc(1,sizeof(sctx));
                    *mapped = *s;
                    mapped->t = xtx_alloc(s->nt,sizeof(sterm));
                    memcpy(mapped->t,s->t,s->nt*sizeof(sterm));
                    a->design = mapped;
                }
                if (t == s->t+j) {
                    mapped->t[j].cmap = xtx_alloc(t->nf,sizeof(*t->cmap));
                    memcpy(mapped->t[j].cmap,t->cmap,t->nf*sizeof(*t->cmap));
                    t = mapped->t+j;
                }
                t->cmap[f] = col;
            }
            if (t->nn) {
                if (!reductions && t->nnc[0] != 1) return 0;
                slopes += t->ns;
                a->interaction = t;
            } else {
                factors++;
                a->group = t;
            }
        } else if (t->nn) {
            if (t->ns != t->count) return 0;
            numeric += t->count;
            a->slope = t->num[0];
            a->slope_col = t->off;
        } else {
            intercept++;
            first |= !t->off;
        }
    }
    /* One active level per mapped factor or interaction. Row reductions
       may expand that level into several signed entries. */
    a->active = intercept + numeric + factors + slopes;
    if (reductions || (!factors && !slopes)) return 1;
    const sterm *f = a->group, *i = a->interaction;
    /* group_tile() and expand() read the coefficient of one intercept, in the first column. */
    if (intercept == 1 && first && factors == 1 && numeric == slopes && slopes <= 1 &&
        (!i || (i->fvar[0] == f->fvar[0] && i->fsel[0] == f->fsel[0] &&
                i->num[0] == a->slope && i->count == f->count && i->off > f->off &&
                i->off > a->slope_col && i->nrc[0] == f->nrc[0] &&
                !memcmp(i->cmap[0],f->cmap[0],i->nrc[0]*sizeof(int))))) {
        a->groups = f->count + 1;
        return 1;
    }
    a->group = NULL;
    a->indexed = 1;
    return 1;
}

/* A mapped term selects at most one column per row. Treat each
   (column, group) as one group in the ordinary two-pass variance kernel.
   Compress identical zeros and ones by their exact counts. A varying
   slope contributes its original values in row order, never raw squares. */
static int stat_factor(const sterm *t, xtx_len n, const int *codes, int G,
                       const double *total, xtx_stat *a)
{
    int cells = t->count*G;
    if (t->nn && !xtx_core_all_finite(t->num[0],n)) return 0;
    double *active = xtx_alloc(cells,sizeof(double));
    xtx_zero(active,cells);
    const int *map = t->cmap[0], *level = t->code[0];
    unsigned low = 1-t->adj[0];
    for (xtx_len i = 0; i < n; i++) {
        unsigned l = (unsigned)level[i]-low;
        if (l >= (unsigned)t->nrc[0] || map[l] >= t->count) return 0;
        if (map[l] >= 0) active[map[l]*G+(codes ? codes[i]-1 : 0)]++;
    }
    int key[BLOCK];
    double x[BLOCK], f[BLOCK];
    do {
        /* Include implicit zeros before the active values. A zero
           frequency leaves the first real observation as the origin. */
        for (int start = 0; start < cells;) {
            int m = cells-start < BLOCK ? cells-start : BLOCK;
            for (int i = 0; i < m; i++) {
                int j = start+i;
                key[i] = j+1;
                x[i] = 0;
                f[i] = total[j%G]-active[j];
            }
            xtx_stat_add(a,key,m,x,m,f,1);
            if (!t->nn) {
                for (int i = 0; i < m; i++) x[i] = 1;
                xtx_stat_add(a,key,m,x,m,active+start,1);
            }
            start += m;
        }
        if (t->nn) for (xtx_len i = 0; i < n;) {
            int m = 0;
            for (; i < n && m < BLOCK; i++) {
                int j = map[(unsigned)level[i]-low];
                if (j < 0) continue;
                key[m] = j*G+(codes ? codes[i] : 1);
                x[m++] = t->num[0][i];
            }
            xtx_stat_add(a,key,m,x,m,NULL,1);
        }
    } while (xtx_stat_next(a));
    return 1;
}

int xtx_stat_design(const sctx *s, int op, const int *codes, int G, int threads,
                    double na, double *out)
{
    plan q = {0};
    /* Counts are supplied as double frequencies and must be exact. */
    if ((op != XTX_STAT_VAR && op != XTX_STAT_SD) || G < 1 ||
        (!codes && G != 1) || s->n <= 0 || s->n > (INT64_C(1)<<DBL_MANT_DIG) ||
        !layout(&q,s,0) || (!q.group && !q.indexed)) return 0;
    if (codes && !xtx_codes_in_range(codes,s->n,G,0)) xtx_error("Invalid group index.");
    s = q.design;
    /* The cell key must fit an int and the scratch must fit the shared
       reduction budget. Otherwise the caller streams column panels. */
    int width = 1;
    for (int k = 0; k < s->nt; k++) {
        const sterm *t = s->t+k;
        if (t->count > INT_MAX/G || (t->nn && !t->num[0])) return 0;
        if (t->count > width) width = t->count;
    }
    int cells = width*G;
    double counts = ((double)G+cells)*sizeof(double);
    if (counts > XTX_RED_MAX_BYTES || xtx_stat_size(op,cells,1)+counts > XTX_RED_MAX_BYTES) return 0;
    double *total = xtx_alloc(G,sizeof(double));
    xtx_zero(total,G);
    for (xtx_len i = 0; i < s->n; i++) total[codes ? codes[i]-1 : 0]++;
    for (int k = 0; k < s->nt; k++) {
        const sterm *t = s->t+k;
        double *dest = out+(xtx_len)t->off*G;
        if (!t->nf && !t->nn) {
            for (int g = 0; g < G; g++) dest[g] = total[g] < 2 ? na : 0;
            continue;
        }
        void *mark = xtx_mark();
        int groups = t->nf ? t->count*G : G, cols = t->nf ? 1 : t->count;
        void *mem = xtx_alloc(1,xtx_stat_size(op,groups,cols));
        xtx_stat *a = xtx_stat_start(mem,op,groups,cols,na,dest);
        if (t->nf) {
            if (!stat_factor(t,s->n,codes,G,total,a)) return 0;
        } else {
            do xtx_stat_add(a,codes,s->n,t->num[0],s->n,NULL,threads);
            while (xtx_stat_next(a));
        }
        xtx_release(mark);
    }
    return 1;
}

static void size_panel(plan *a)
{
    xtx_len width = 1+a->order;
    if (a->V) width += a->sparse ? 1 : 2;
    if (!a->group && !a->indexed && !a->pass) width += (xtx_len)a->p * (a->V ? 2 : 1);
    a->rows = a->pass ? BLOCK : xtx_block_rows(width,XTX_BLAS_PANEL);
    if (a->rows > a->n) a->rows = (int)a->n;
    a->scratch = width * a->rows;
}

void xtx_tiles_quadratic(xtx_tiles *a, const double *V, double *out)
{
    a->V = V;
    a->quadratic = out;
    for (xtx_len j = 0; j < (xtx_len)a->p*a->p; j++)
        if (fabs(V[j]) > a->vmax) a->vmax = fabs(V[j]);
    if (a->group || a->indexed)
        a->sparse = xtx_rows_new(a->design,XTX_ROWS_SEQUENTIAL,NAN);
    size_panel(a);
}

xtx_tiles *xtx_tiles_new(const sctx *S, const double *matrix, xtx_len n, int p, int order, int validated)
{
    if (n <= 0 || p <= 0 || order < 0 || order > 2 || (!S && !matrix)) return NULL;
    plan init = {0};
    init.n = n;
    init.p = p;
    init.order = order;
    init.matrix = matrix;
    init.structured = S && validated;
    init.dense_validated = !S && validated;
    if (S && !layout(&init,S,0)) {
        if (!validated) return NULL;
        init.design = S;
        init.general = 1;
    }
    size_panel(&init);
    plan *a = xtx_alloc(1,sizeof(plan));
    *a = init;
    return a;
}

int xtx_tiles_general(const xtx_tiles *a)
{
    return a->general;
}

void xtx_tiles_workspace(xtx_tiles *a, xtx_tile_buffer buffer, void *owner)
{
    a->buffer = buffer;
    a->owner = owner;
}

static int group_index(const sterm *, xtx_len);

/* A column can be dense, all ones, or selected by one factor code.
   A matrix of right hand sides shares the same factor lookup. */
static int collect(const plan *a, xtx_len first, int m, const double *X,
                   const double *g, const double *h)
{
    const xtx_reductions *z = a->extra;
    if (z->curvature) memcpy(z->curvature+first,h,m*sizeof(double));
    /* indexed_info accumulates the scores as it gathers each row. */
    if (a->fused || (!z->scores && !z->diagonal)) return 1;
    int count = X ? a->p : a->design->nt;
    for (int j = 0; j < count; j++) {
        const sterm *t = X ? NULL : a->design->t+j;
        int indexed = t && t->nf;
        int cols = t && !indexed ? t->count : 1;
        for (int k = 0; k < cols; k++) {
            int col = X ? j : t->off+k;
            const double *x = X ? X+(xtx_len)j*m :
                t->nn ? t->num[0]+first+(xtx_len)k*a->n : NULL;
            double d = 0;
            for (int i = 0; i < m; i++) {
                xtx_len r = first+i;
                int c = col;
                if (indexed) {
                    int level = group_index(t,r);
                    if (level < 0 || level > t->count) return 0;
                    if (!level) continue;
                    c += level-1;
                }
                double v = x ? x[i] : 1;
                if (z->diagonal) {
                    double u = v*(h[i]*v);
                    if (indexed) z->diagonal[c] += u;
                    else d += u;
                }
                if (z->scores)
                    z->scores[(xtx_len)c*z->groups + (z->by[r]-1)] += v*g[i];
            }
            if (!indexed && z->diagonal) z->diagonal[col] += d;
        }
    }
    return 1;
}

static int extra_h(const plan *a)
{
    return a->extra && a->beta && a->order < 2 &&
        (a->extra->diagonal || a->extra->curvature);
}

/* Scratch follows the ordinary tile. Dense X is still unweighted.
   Sparse layouts reuse the compressed row kernel without forming XV. */
static double *quadratic_tile(const plan *a, xtx_len first, int m, double *e,
                              const double *X)
{
    int p = a->p;
    double *q = e + (1+a->order+extra_h(a)+(X ? (xtx_len)p : 0))*m;
    double *tmp = q + m;
    if (X) {
        xtx_quad_panel(X,m,p,a->V,a->vmax,tmp,q);
    } else {
        xtx_rows_quad_block(a->sparse,first,m,a->V,a->vmax,a->cols,tmp,q);
    }
    if (a->quadratic) memcpy(a->quadratic+first,q,m*sizeof(double));
    return q;
}

static int indexed_row(const plan *a, xtx_len r, double *values)
{
    const sctx *s = a->design;
    int *cols = a->cols;
    int n = 0;
    for (int j = 0; j < s->nt; j++) {
        const sterm *t = s->t+j;
        int k = t->nf ? group_index(t,r) : 1;
        if (k < 0 || k > t->count) return -1;
        if (!k) continue;
        cols[n] = t->off+k-1;
        values[n++] = t->nn ? t->num[0][r] : 1;
        if (!t->nf) for (int u = 1; u < t->count; u++) {
            cols[n] = t->off+u;
            values[n++] = t->num[0][r+(xtx_len)u*a->n];
        }
    }
    return n;
}

static double evaluate(const plan *a, xtx_len first, int m, double *e, double *g,
                       double *h, const double *X)
{
    const xtx_reductions *z = a->extra;
    if (!a->beta) {
        quadratic_tile(a,first,m,e,X);
        return 0;
    }
    if (a->offset) for (int i = 0; i < m; i++) e[i] += a->offset[first+i];
    if (a->eta) memcpy(a->eta+first,e,m*sizeof(double));
    double *q = a->V ? quadratic_tile(a,first,m,e,X) : NULL;
    double value = a->fn ? a->fn(a->context,first,m,e,q,g,h) : 0;
    if (z && isfinite(value) && !collect(a,first,m,X,g,h)) return NAN;
    return value;
}

static void pack_numeric(const plan *a, xtx_len first, int m, double *X)
{
    if (a->packed) xtx_pack_numeric(a->design,a->entries,first,m,X);
    else if (a->design) xtx_core_numeric_block(a->design,first,m,m,X);
    else for (int j = 0; j < a->p; j++)
        memcpy(X+(xtx_len)j*m, a->matrix+(xtx_len)j*a->n+first,m*sizeof(double));
}

/* A strip of columns amortizes each BLAS call while bounding redundant
   work below the diagonal. The last strip can be short. */
enum { GRAM_STRIP = 32 };

static int gram_strip(int p)
{
    return p < GRAM_STRIP ? p : GRAM_STRIP;
}

/* Accumulate just the rectangles covering the upper triangle. Weight
   the right operand once, for either sign. Scaling both by sqrt(w)
   can change exact cancellations even with small integral weights. */
static int weighted_tile(int m, int p, const double *X, int ld, const double *h,
                         double *scaled, double *H, int validated)
{
    int regular = xtx_core_safe_product(h,m);
    if (!regular && !xtx_core_all_finite(h,m)) return 0;
    /* A BLAS update with beta=1 could feed the running total into
       every multiply-add. Start a fresh sum for each tile instead. */
    double *partial = scaled + (xtx_len)gram_strip(p)*m;
    for (int j = 0; j < p; ) {
        int width = gram_strip(p-j);
        int redo[GRAM_STRIP] = {0};
        for (int k = 0; k < width; k++) {
            const double *col = X + (xtx_len)(j+k)*ld;
            double *dst = scaled + (xtx_len)k*m;
            if (regular && (validated || xtx_core_safe_product(col,m))) {
                for (int i = 0; i < m; i++) dst[i] = col[i]*h[i];
            } else {
                for (int i = 0; i < m; i++) {
                    if (!isfinite(col[i])) return 0;
                    dst[i] = col[i]*h[i];
                    if ((!isfinite(dst[i]) || fabs(dst[i]) < DBL_MIN) && col[i] && h[i])
                        redo[k] = 1;
                }
                if (redo[k]) xtx_zero(dst,m);
            }
        }
        xtx_dgemm("T","N",j+width,width,m,1,X,ld,scaled,m,0,partial,p);
        for (int k = 0; k < width; k++) {
            const double *col = X + (xtx_len)(j+k)*ld;
            double *target = H + (xtx_len)(j+k)*p;
            double *tile = partial + (xtx_len)k*p;
            /* A column that lost range in packing needs the original
               three operands. It still contributes just one tile sum. */
            if (redo[k]) for (int u = 0; u <= j+k; u++) {
                const double *left = X + (xtx_len)u*ld;
                double total = 0;
                for (int i = 0; i < m; i++)
                    total += (double)xtx_weighted_product(h[i],col[i],left[i]);
                tile[u] = total;
            }
            for (int u = 0; u <= j+k; u++) target[u] += tile[u];
        }
        j += width;
    }
    return 1;
}

/* Reductions with additional consumers need a contiguous packed X.
   For a plain column-major matrix BLAS can read a row range in place. */
static int borrow_matrix(const plan *a)
{
    return a->matrix && a->n <= INT_MAX && !a->V && !a->extra;
}

static double numeric_tile(const plan *a, xtx_len first, int m, double *buf,
                           double *grad, double *H)
{
    int p = a->p;
    double *e = buf, *g = a->order ? e+m : NULL;
    double *h = H ? g+m : extra_h(a) ? e+(1+a->order)*m : NULL;
    double *panel = e + (1+a->order+extra_h(a))*m;
    int borrow = borrow_matrix(a);
    if (!borrow) pack_numeric(a,first,m,panel);
    const double *X = borrow ? a->matrix+first : panel;
    int ld = borrow ? (int)a->n : m;
    double *scaled = borrow ? panel : buf + a->scratch;
    if (a->weights)
        return weighted_tile(m,p,X,ld,a->weights+first,scaled,H,a->dense_validated) ? 0 : NAN;
    if (a->beta) xtx_dgemv("N",m,p,1,X,ld,a->beta,1,0,e,1);
    double value = evaluate(a,first,m,e,g,h,X);
    if (!isfinite(value)) return value;
    if (g && a->beta)
        xtx_dgemv("T",m,p,1,X,ld,g,1,1,grad,1);
    if (H && !weighted_tile(m,p,X,ld,h,scaled,H,a->dense_validated)) return NAN;
    return value;
}

static int group_index(const sterm *f, xtx_len r)
{
    int code = f->code[0][r], lo = 1 - f->adj[0];
    if (code < lo || code-lo >= f->nrc[0]) return -1;
    int k = f->cmap[0][code-lo];
    return k < 0 ? 0 : k+1;
}

/* One set of first and second moments per group. No per-worker p^2
   storage, even when the caller requests the full information matrix. */
static double group_tile(const plan *a, xtx_len first, int m, double *buf, double *mom)
{
    const sterm *f = a->group;
    const double *b = a->beta;
    double *e = buf, *g = a->order ? e+m : NULL, *h = a->order==2 ? g+m : NULL;
    if (extra_h(a)) h = e+(1+a->order)*m;
    if (b) for (int i = 0; i < m; i++) {
        xtx_len r = first+i;
        int k = group_index(f,r);
        if (k < 0 || k >= a->groups) return NAN;
        double z = b[0];
        if (k && (!a->slope || f->off < a->slope_col)) z += b[f->off+k-1];
        if (a->slope) {
            double x = a->slope[r];
            z += x*b[a->slope_col];
            if (k && f->off > a->slope_col) z += b[f->off+k-1];
            if (k) z += x*b[a->interaction->off+k-1];
        }
        e[i] = z;
    }
    double value = evaluate(a,first,m,e,g,h,NULL);
    if (!isfinite(value)) return value;
    const double *score = b ? g : NULL;
    if (g) for (int i = 0; i < m; i++) {
        xtx_len r = first+i;
        int k = group_index(f,r);
        if (k < 0 || k >= a->groups) return NAN;
        double *u = mom + 5*(xtx_len)k;
        if (score) u[0] += score[i];
        if (h) u[2] += h[i];
        if (a->slope) {
            double x = a->slope[r];
            if (score) u[1] += x*score[i];
            if (h) { u[3] += x*h[i]; u[4] += x*(x*h[i]); }
        }
    }
    return value;
}

static void expand(const plan *a, const double *mom, double *grad, double *H)
{
    xtx_zero(grad,a->p);
    if (H) xtx_zero(H,(xtx_len)a->p*a->p);
    int d = a->slope ? 2 : 1;
    for (int k = 0; k < a->groups; k++, mom+=5) {
        int ix[4] = {0,a->slope_col,0,0};
        if (k) {
            ix[d] = a->group->off+k-1;
            if (d==2) ix[3] = a->interaction->off+k-1;
        }
        int count = k ? 2*d : d;
        for (int j = 0; j < count; j++) {
            grad[ix[j]] += mom[j%d];
            if (H) for (int l = 0; l < count; l++)
                H[ix[j]+(xtx_len)ix[l]*a->p] += mom[2+j%d+l%d];
        }
    }
}

/* Plain matrix-vector products require model-column addition order.
   Use the same term traversal in the transpose direction for mixed
   index-coded designs. Invalid codes and exceptional values ask the
   caller to restart with the general row kernels. */
static int terms(const plan *a, xtx_len first, int m, double *e, double *grad)
{
    const sctx *s = a->design;
    if (!grad) xtx_zero(e,m);
    for (int j = 0; j < s->nt; j++) {
        const sterm *t = s->t+j;
        if (!t->nf) {
            for (int k = 0; k < t->count; k++) {
                const double *x = t->nn ? t->num[0] + first + (xtx_len)k*a->n : NULL;
                int col = t->off+k;
                if (grad) {
                    double v = grad[col];
                    for (int r = 0; r < m; r++) v += x ? x[r]*e[r] : e[r];
                    grad[col] = v;
                } else {
                    double b = a->beta[col];
                    for (int r = 0; r < m; r++) e[r] += x ? x[r]*b : b;
                }
            }
        } else {
            const double *x = t->nn ? t->num[0]+first : NULL;
            if (!grad) {
                const double *v = a->level[j];
                const int *code = t->code[0]+first;
                unsigned lo = (unsigned)(1-t->adj[0]), top = (unsigned)t->nrc[0], bad = 0;
                for (int r = 0; r < m; r++) {
                    unsigned l = (unsigned)code[r]-lo;
                    bad |= l >= top;
                    double b = v[l < top ? l : 0];
                    e[r] += x ? x[r]*b : b;
                }
                if (bad || (x && !xtx_core_all_finite(x,m))) return 0;
                continue;
            }
            for (int r = 0; r < m; r++) {
                int k = group_index(t,first+r);
                if (k < 0 || (x && !isfinite(x[r]))) return 0;
                if (k) grad[t->off+k-1] += x ? e[r]*x[r] : e[r];
            }
        }
    }
    return 1;
}

/* The layout check guarantees one active column per factor term and
   contiguous columns for each numeric term. Gather one row in model
   order and update only the upper triangle of its active columns. */
static int indexed_info(const plan *a, xtx_len first, int m, const double *g,
                        const double *h, double *grad, double *H, double *values)
{
    const xtx_reductions *extra = a->fused;
    int *cols = a->cols;
    for (int i = 0; i < m; i++) {
        xtx_len r = first + i;
        int n = indexed_row(a,r,values);
        if (n < 0) return 0;
        if (extra) {
            double *u = extra->scores + (extra->by[r]-1);
            for (int j = 0; j < n; j++) u[(xtx_len)cols[j]*extra->groups] += values[j]*g[i];
        }
        for (int j = 0; j < n; j++) {
            int c = cols[j];
            if (grad) grad[c] += g[i]*values[j];
            double w = h[i]*values[j];
            double *out = H+(xtx_len)c*a->p;
            for (int k = 0; k <= j; k++) out[cols[k]] += values[k]*w;
        }
    }
    return 1;
}

static double indexed_tile(const plan *a, xtx_len first, int m, double *e,
                           double *grad, double *H)
{
    if (a->beta && !terms(a,first,m,e,NULL)) return NAN;
    double *g = grad ? e+m : NULL;
    double *h = H ? g+m : extra_h(a) ? e+(1+a->order)*m : NULL;
    double value = evaluate(a,first,m,e,g,h,NULL);
    if (!isfinite(value)) return value;
    if (H) {
        if (!indexed_info(a,first,m,g,h,a->beta ? grad : NULL,H,h+m)) return NAN;
    } else if (g && !terms(a,first,m,g,grad)) return NAN;
    return value;
}

/* A structured design and a loss, for the outputs that need no other pass
   over the entries of a row: the kernels of X b, X'g and X'diag(h)X of the
   separate products, on blocks of rows whose predictor, derivatives and
   variables stay in cache from one to the next. As in crossprod(), a row
   updates a cell of factor levels for each pair of terms or fewer, a column
   at a time, and the matrix is assembled once; indexed_info() gathers the
   row and updates the matrix at every pair of its entries. */
static double structured_tile(const plan *a, xtx_len first, int m, double *e)
{
    double *g = a->order ? e+m : NULL;
    double *h = a->gram ? g+m : extra_h(a) ? e+(1+a->order)*m : NULL;
    xtx_row_pass_mult(a->pass,a->worker,first,m,e);
    double value = evaluate(a,first,m,e,g,h,NULL);
    if (!isfinite(value)) return value;
    if (a->gram) xtx_gram_sum_rows(a->gram,a->worker,first,first+m,h,0);
    if (g) xtx_row_pass_xty(a->pass,a->worker,first,m,g);
    return value;
}

typedef struct {
    long double value;
    double *buf, *grad, *H, *mom;
    int *cols;
    xtx_sums sums;
} worker;

typedef struct { const plan *a; worker *w; } job;
static void run(void *ctx, int t, xtx_len first, xtx_len end, int initial, int last)
{
    job *J = ctx;
    worker *w = J->w+t;
    plan local = *J->a;
    local.cols = w->cols;
    local.worker = t;
    const plan *a = &local;
    if (initial) {
        w->value = 0;
        if (a->pass) xtx_row_pass_clear(a->pass,t);
        if (a->gram) xtx_gram_sum_rows(a->gram,t,first,first,NULL,1);
    }
    for (xtx_len i = first; i < end; i += a->rows) {
        int m = end-i < a->rows ? (int)(end-i) : a->rows;
        w->value += a->pass ? structured_tile(a,i,m,w->buf) :
                    a->indexed ? indexed_tile(a,i,m,w->buf,w->grad,w->H) :
                    a->group ? group_tile(a,i,m,w->buf,w->mom)
                        : numeric_tile(a,i,m,w->buf,w->grad,w->H);
        xtx_sums_add(&w->sums,m);
    }
    if (last) xtx_sums_end(&w->sums);
}

void xtx_mirror_upper(double *A, xtx_len p)
{
    if (A) for (xtx_len j = 0; j < p; j++)
        for (xtx_len i = 0; i < j; i++) A[i*p+j] = A[j*p+i];
}

double xtx_tiles_collect(const xtx_tiles *tiles, const double *beta, const double *offset,
                         int threads, xtx_tile_callback fn, const void *context,
                         double *eta, double *g, double *H, const xtx_reductions *z)
{
    int by_row = !z || !(z->scores || z->diagonal);
    if (z) {
        /* Extra accumulators are shared. Do not replicate potentially
           large groups x columns matrices per worker. */
        if (!by_row) threads = 1;
        if (z->scores) xtx_zero(z->scores,(xtx_len)tiles->p*z->groups);
        if (z->diagonal) xtx_zero(z->diagonal,tiles->p);
    }
    if (!beta && !tiles->weights && !tiles->V)
        xtx_error("missing reduction inputs");
    plan a = *tiles;
    a.extra = z;
    a.beta = beta;
    a.offset = offset;
    a.fn = fn;
    a.context = context;
    a.eta = eta;
    int order = a.order;
    if ((order && ((!fn && beta) || (!g && !a.weights))) || (order == 2 && !H) || (order != 2 && H) || (!order && g))
        xtx_error("inconsistent tile outputs");
    if (!fn && !z && !a.V && beta && !a.group && a.design) a.indexed = 1;
    /* Without factors, numeric_tile() shares the dense weighted update. */
    if (a.structured && beta && fn && !a.V && by_row &&
        (a.general || a.group || a.indexed || order < 2)) {
        a.group = NULL;
        a.indexed = 0;
        a.pass = xtx_row_pass_new(a.design,beta);
        if (H) a.gram = xtx_gram_sum_new(a.design);
        size_panel(&a);
    } else if (a.general) xtx_error("invalid outputs for these tiles");
    if (a.indexed && H && z && z->scores && !z->diagonal) a.fused = z;
    if (beta && a.indexed) {
        const sctx *s = a.design;
        a.level = (double **) xtx_alloc(s->nt, sizeof(double *));
        for (int j = 0; j < s->nt; j++) {
            const sterm *t = s->t+j;
            a.level[j] = NULL;
            if (!t->nf) continue;
            a.level[j] = (double *) xtx_alloc(t->nrc[0], sizeof(double));
            for (int l = 0; l < t->nrc[0]; l++)
                a.level[j][l] = t->cmap[0][l] < 0 ? 0 : beta[t->off + t->cmap[0][l]];
        }
    }
    xtx_len p = a.p;
    xtx_len size = a.indexed || a.pass ? (1+order)*(xtx_len)a.rows : a.scratch;
    int row_scratch = a.sparse || (a.indexed && H);
    if (row_scratch) size = a.scratch + p;
    if (extra_h(&a)) size += a.rows;
    if (H && !a.indexed && !a.group && !a.pass) {
        /* Borrowed X needs no packed copy. Each worker retains only
           one scaled strip and its independent product. */
        if (borrow_matrix(&a)) size = (1+order)*(xtx_len)a.rows;
        size += (xtx_len)gram_strip(a.p)*(a.rows+p);
    }
    xtx_len ng = g && !a.pass ? p : 0, nh = order == 2 && !a.pass ? p*p : 0;
    xtx_len nm = a.group && order ? (xtx_len)5*a.groups : 0;
    /* Bound sparse work by active entries and their upper triangle.
       Group moments update only the intercept and slope. */
    double acc = a.group ? nm : ng+nh, more = 0;
    double work = p + ng + nh;
    if (a.pass) work = xtx_row_pass_work(a.pass,&acc);
    else if (a.group || a.indexed) {
        double d = a.group ? 1 + (a.slope != NULL) : a.active;
        work = a.active + (ng ? d : 0) + (nh ? d*(d+1)/2 : 0);
    }
    if (a.gram) work += xtx_gram_sum_work(a.gram,&more);
    int T = xtx_reduce_threads(threads,xtx_block_count(a.n,a.rows),work*a.n,acc+more);
    double **G = !a.group && ng ? xtx_chunk_acc(g,T,ng) : NULL;
    double **B = !a.group && nh ? xtx_chunk_acc(H,T,nh) : NULL;
    double **M = nm ? xtx_chunk_acc((double *)xtx_alloc(nm,sizeof(double)),T,nm) : NULL;
    worker *w = (worker *)xtx_alloc(T,sizeof(worker));
    double *panels = a.buffer && !a.group && !a.indexed && size <= PTRDIFF_MAX/T
        ? a.buffer(a.owner,size*T) : NULL;
    for (int t = 0; t < T; t++) {
        w[t].cols = row_scratch ? xtx_alloc(p,sizeof(int)) : NULL;
        w[t].buf = panels ? panels + t*size : (double *)xtx_alloc(size,sizeof(double));
        w[t].grad = G ? G[t] : NULL;
        w[t].H = B ? B[t] : NULL;
        w[t].mom = M ? M[t] : NULL;
        if (G) xtx_zero(G[t],ng);
        if (B) xtx_zero(B[t],nh);
        if (M) xtx_zero(M[t],nm);
        /* The sums that gather one row at a time; the others add the sums of a tile. */
        double *part[5];
        xtx_len len[5];
        int m = 0;
        if (M) { part[m] = M[t]; len[m++] = nm; }
        if (G && a.indexed) { part[m] = G[t]; len[m++] = ng; }
        if (B && a.indexed) { part[m] = B[t]; len[m++] = nh; }
        if (z && z->scores) { part[m] = z->scores; len[m++] = p*z->groups; }
        if (z && (a.indexed || a.group)) {
            if (z->diagonal) { part[m] = z->diagonal; len[m++] = p; }
        }
        xtx_sums_init(&w[t].sums,xtx_chunk_start(a.n,T,t+1,a.rows)-xtx_chunk_start(a.n,T,t,a.rows),32,m,part,len);
    }
    if (a.pass) xtx_row_pass_begin(a.pass,T);
    if (a.gram) xtx_gram_sum_begin(a.gram,T);
    job J = {&a,w};
    xtx_reduce_batches(a.n,T,a.rows,a.rows,work,run,&J);
    if (G) xtx_combine(G,T,ng);
    if (B) {
        xtx_combine(B,T,nh);
        xtx_mirror_upper(H,p);
    }
    if (a.pass && g) xtx_row_pass_end(a.pass,g);
    if (a.gram) xtx_gram_sum_end(a.gram,H);
    if (M) {
        xtx_combine(M,T,nm);
        expand(&a,M[0],g,H);
    }
    double value = 0;
    for (int t = 0; t < T; t++) value += (double)w[t].value;
    return value;
}

double xtx_tile_weighted(const void *ctx, xtx_len first, int m, const double *eta,
                       const double *q, double *g, double *h)
{
    const double *w = ctx;
    for (int i = 0; i < m; i++) {
        g[i] = w ? w[first+i]*eta[i] : eta[i];
        if (!isfinite(g[i])) return NAN;
    }
    return 0;
}

int xtx_tiles_product(const sctx *S, const double *beta, const double *w,
                      int threads, double *prediction, double *product)
{
    xtx_tiles *a = xtx_tiles_new(S,NULL,S->n,S->p,product != NULL,0);
    if (!a) return 0;
    double v = xtx_tiles_collect(a,beta,NULL,threads,product ? xtx_tile_weighted : NULL,
                                 w,prediction,product,NULL,NULL);
    return isfinite(v) && xtx_core_all_finite(product ? product : prediction,
                                              product ? S->p : S->n);
}

/* Reuse a numeric panel across all directions. The temporary weighted
   predictions have one row per panel row, never one per observation
   in a large source. BLAS owns parallelism inside each matrix product. */
int xtx_tiles_many(const sctx *S, const double *matrix, xtx_len n, int p,
                   const double *beta, const double *w, int nrhs, double *out)
{
    plan *a = xtx_tiles_new(S,matrix,n,p,1,0);
    if (!a || a->group || a->indexed) return 0;
    xtx_len width = (xtx_len)p + nrhs;
    int rows = xtx_block_rows(width,XTX_BLAS_PANEL);
    if (rows > n) rows = (int)n;
    double *X = xtx_alloc(width*rows,sizeof(double));
    double *Y = X+(xtx_len)rows*p;
    for (xtx_len i=0; i<n; i+=rows) {
        if (xtx_check_interrupt) xtx_check_interrupt();
        int m = n-i < rows ? (int)(n-i) : rows;
        pack_numeric(a,i,m,X);
        xtx_dgemm("N","N",m,nrhs,p,1,X,m,beta,p,0,Y,m);
        if (w) for (int j=0; j<nrhs; j++)
            for (int r=0; r<m; r++) Y[(xtx_len)j*m+r] *= w[i+r];
        xtx_dgemm("T","N",p,nrhs,m,1,X,m,Y,m,i ? 1 : 0,out,p);
    }
    return 1;
}

/* Share layout classification without exposing callback state to the row executor. */
const sctx *xtx_mapped_terms(const sctx *s, int *active)
{
    plan q = {0};
    if (!layout(&q,s,1)) return NULL;
    *active = q.active;
    return q.design;
}

int xtx_tile_gram(const xtx_row_design *d, const double *w, int threads, double *out, xtx_len *depth)
{
    plan *a = xtx_alloc(1,sizeof(plan));
    *a = (plan){.n=d->n,.p=d->p,.order=2,.matrix=d->matrix,.weights=w,
                .dense_validated=d->matrix && d->validated};
    if (!d->matrix) {
        a->design = d->S;
        a->packed = 1;
        a->entries = d->order;
    }
    size_panel(a);
    /* At most one rounding per additional nonempty tile, including
       merges between workers. Adding the first sum to zero is exact. */
    *depth = (a->rows-1) + xtx_block_count(a->n,a->rows);
    return isfinite(xtx_tiles_collect(a,NULL,NULL,threads,NULL,NULL,NULL,NULL,out,NULL));
}
