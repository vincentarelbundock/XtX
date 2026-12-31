/* Fused row reductions on a prepared design. The host owns all
   inputs and outputs. Scratch is allocated before starting workers. */
#include "xtx_core.h"
#include <math.h>
#include <limits.h>
#include <float.h>
#include <string.h>

/* The tile callback is one physical layout for a reduction set. Only
   this backend assigns roots to fixed gradient and curvature buffers. */
typedef struct {
    int nodes;
    const int *ops;
    int uses_eta, g, h, sum;
} xtx_row_program;
typedef struct {
    xtx_row_program code;
    xtx_len n;
    const xtx_row_input *columns;
    unsigned char live[XTX_EXPR_MAX];
} xtx_bound_rows;

struct xtx_tiles {
    xtx_len n;
    int p, order, rows, indexed, active;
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
    int direct_info;             /* read supplied weights and RHS in place */
    const xtx_reductions *fused; /* extra products gathered with the upper triangle */
    const double *V;
    double *quadratic;
    const xtx_rows *sparse;
    int *cols;
    double **level;  /* per term with a factor: its coefficient at each level (0 at the reference) */
    int validated_dense;  /* private snapshot passed xtx_core_safe_product() */
    int structured;       /* the products can be regrouped (xtx_core_struct_ok()) */
    int general;          /* structured, with terms that none of the layouts above has */
    xtx_row_pass *pass;   /* structured_tile(): X b and X'g of its blocks of rows */
    xtx_gram_sum *gram;   /* and X'diag(h)X, for a Hessian */
    int worker;
    const xtx_bound_rows *expr;
    xtx_tile_callback fn;
    const void *context;
};
typedef struct xtx_tiles plan;

/* One classifier for dense panels, per-group moments and sparse
   products. A general index-coded layout can accumulate derivatives
   without ever materializing indicator columns. */
static int layout(plan *a, const sctx *s)
{
    a->design = s;
    sctx *mapped = NULL;
    int intercept = 0, first = 0, factors = 0, slopes = 0, numeric = 0;
    for (int j = 0; j < s->nt; j++) {
        const sterm *t = s->t+j;
        if (t->L < 1 || t->count < 1 || t->nf > 1 || t->nn > 1) return 0;
        if (t->nf) {
            if (t->count != t->fnc[0]) return 0;
            /* An explicit indicator matrix and its compact map must
               select the same arithmetic, even under cancellation.
               Only copy the term descriptors when a conversion is needed. */
            if (!t->cmap[0]) {
                if (!t->cm[0]) return 0;
                int levels = t->nrc[0];
                int *col = xtx_alloc(levels, sizeof(int));
                double *val = xtx_alloc(levels, sizeof(double));
                if (!xtx_core_selection(t->cm[0],NULL,levels,t->fnc[0],col,val)) return 0;
                for (int k = 0; k < levels; k++)
                    if (col[k] >= 0 && val[k] != 1) return 0;
                if (!mapped) {
                    mapped = xtx_alloc(1,sizeof(sctx));
                    *mapped = *s;
                    mapped->t = xtx_alloc(s->nt,sizeof(sterm));
                    memcpy(mapped->t,s->t,s->nt*sizeof(sterm));
                    a->design = mapped;
                }
                mapped->t[j].cmap = xtx_alloc(1,sizeof(int *));
                mapped->t[j].cmap[0] = col;
                t = mapped->t+j;
            }
            if (t->nn) {
                if (t->nnc[0] != 1) return 0;
                slopes++;
                a->interaction = t;
            } else {
                factors++;
                a->group = t;
            }
        } else if (t->nn) {
            if (t->nnc[0] != t->count) return 0;
            numeric += t->count;
            a->slope = t->num[0];
            a->slope_col = t->off;
        } else {
            intercept++;
            first |= !t->off;
        }
    }
    /* One nonzero at most per mapped factor or interaction. */
    a->active = intercept + numeric + factors + slopes;
    if (!factors && !slopes) return 1;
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

static void size_panel(plan *a)
{
    xtx_len width = 1+a->order;
    if (a->V) width++;
    if (!a->group && !a->indexed && !a->pass) width += (xtx_len)a->p * (a->V ? 2 : 1);
    a->rows = a->pass ? BLOCK : xtx_block_rows(width,XTX_BLAS_PANEL);
    if (a->rows > a->n) a->rows = (int)a->n;
    a->scratch = width * a->rows;
}

void xtx_tiles_quadratic(xtx_tiles *a, const double *V, double *out)
{
    a->V = V;
    a->quadratic = out;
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
    init.validated_dense = !S && validated;
    if (S && !layout(&init,S)) {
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
    if (a->fused) return 1;
    if (z->transpose && X)
        xtx_dgemm("T","N",a->p,z->nrhs,m,1,X,m,z->rhs+first,(int)a->n,1,z->transpose,a->p);
    if (!z->scores && !z->diagonal && (!z->transpose || X)) return 1;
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
                if (!X && z->transpose)
                    for (int l = 0; l < z->nrhs; l++)
                        z->transpose[(xtx_len)l*a->p+c] += v*z->rhs[(xtx_len)l*a->n+r];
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
        xtx_dgemm("N","N",m,p,p,1,X,m,a->V,p,0,tmp,m);
        xtx_zero(q,m);
        for (int j = 0; j < p; j++) {
            xtx_len k = (xtx_len)j*m;
            for (int i = 0; i < m; i++) q[i] += X[k+i]*tmp[k+i];
        }
    } else {
        xtx_rows_quad_block(a->sparse,first,m,a->V,a->cols,tmp,q);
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
        if (a->V) quadratic_tile(a,first,m,e,X);
        const double *w = z->weights ? z->weights+first : NULL;
        if (h) memcpy(h,w,m*sizeof(double));
        return collect(a,first,m,X,z->rhs ? z->rhs+first : NULL,w) ? 0 : NAN;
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
    if (a->design) xtx_core_numeric_block(a->design,first,m,m,X);
    else for (int j = 0; j < a->p; j++)
        memcpy(X+(xtx_len)j*m, a->matrix+(xtx_len)j*a->n+first,m*sizeof(double));
}

/* A strip of columns amortizes each BLAS call while bounding redundant
   work below the diagonal. The last strip can be short. */
static int gram_strip(int p)
{
    return p < 32 ? p : 32;
}

/* Accumulate just the rectangles covering the upper triangle. Weight
   the right operand once, for either sign. Scaling both by sqrt(w)
   can change exact cancellations even with small integral weights. */
static int weighted_tile(int m, int p, const double *X, int ld, const double *h,
                         double *scaled, double *H, int check)
{
    int regular = !check || xtx_core_safe_product(h,m);
    if (!regular && !xtx_core_all_finite(h,m)) return 0;
    for (int j = 0; j < p; ) {
        int width = gram_strip(p-j);
        for (int k = 0; k < width; k++) {
            const double *col = X + (xtx_len)(j+k)*ld;
            double *dst = scaled + (xtx_len)k*m;
            if (!check || (regular && xtx_core_safe_product(col,m))) {
                for (int i = 0; i < m; i++) dst[i] = col[i]*h[i];
            } else {
                /* If even one scaled entry loses range, accumulate this
                   column in row order. Pulling only the exceptional terms
                   ahead of BLAS can overflow before a cancellation. */
                int exceptional = 0;
                for (int i = 0; i < m; i++) {
                    if (!isfinite(col[i])) return 0;
                    dst[i] = col[i]*h[i];
                    if ((!isfinite(dst[i]) || fabs(dst[i]) < DBL_MIN) && col[i] && h[i])
                        exceptional = 1;
                }
                if (exceptional) {
                    for (int u = 0; u <= j+k; u++) {
                        const double *left = X + (xtx_len)u*ld;
                        double *sum = H + (xtx_len)(j+k)*p+u;
                        for (int i = 0; i < m; i++)
                            *sum += xtx_weighted_entry(h[i],col[i],left[i]);
                    }
                    xtx_zero(dst,m);
                }
            }
        }
        xtx_dgemm("T","N",j+width,width,m,1,X,ld,scaled,m,1,H+(xtx_len)j*p,p);
        j += width;
    }
    return 1;
}

/* Reductions with additional consumers need a contiguous packed X.
   For a plain column-major matrix BLAS can read a row range in place. */
static int borrow_matrix(const plan *a)
{
    return a->matrix && a->n <= INT_MAX && !a->V && (!a->extra || a->direct_info);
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
    if (a->direct_info)
        return weighted_tile(m,p,X,ld,a->extra->weights+first,scaled,H,1) ? 0 : NAN;
    /* Check borrowed inputs where consumed. A prepared request by itself
       guarantees nothing about storage ownership or range. */
    const xtx_bound_rows *expr = a->expr;
    if (expr && a->matrix && !a->validated_dense)
        for (int j = 0; j < p; j++)
            if (!xtx_core_safe_product(X+(xtx_len)j*ld,m)) return NAN;
    if (a->beta && (!expr || expr->code.uses_eta))
        xtx_dgemv("N",m,p,1,X,ld,a->beta,1,0,e,1);
    double value = evaluate(a,first,m,e,g,h,X);
    if (!isfinite(value)) return value;
    if (g && a->beta && (!expr || expr->code.g >= 0))
        xtx_dgemv("T",m,p,1,X,ld,g,1,1,grad,1);
    if (H && !weighted_tile(m,p,X,ld,h,scaled,H,!expr)) return NAN;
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
        /* The first RHS uses the gradient accumulator. Any remaining
           columns and grouped scores use these same active entries. */
        if (extra) {
            if (extra->transpose) for (int l = 1; l < extra->nrhs; l++) {
                double *u = extra->transpose + (xtx_len)l*a->p;
                double v = extra->rhs[(xtx_len)l*a->n+r];
                for (int j = 0; j < n; j++) u[cols[j]] += values[j]*v;
            }
            if (extra->scores) {
                double *u = extra->scores + (extra->by[r]-1);
                for (int j = 0; j < n; j++) u[(xtx_len)cols[j]*extra->groups] += values[j]*g[i];
            }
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
    /* Direct X'WX and X'y reuse the information and gradient updates.
       Read the inputs in place instead of copying a panel of weights. */
    if (a->direct_info) {
        const xtx_reductions *z = a->extra;
        const double *rhs = z->rhs ? z->rhs+first : NULL;
        return indexed_info(a,first,m,rhs,z->weights+first,z->transpose,H,e) ? 0 : NAN;
    }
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

double xtx_tiles_run(const xtx_tiles *tiles, const double *beta, const double *offset,
                     int threads, xtx_tile_callback fn, const void *context,
                     double *eta, double *g, double *H)
{
    return xtx_tiles_collect(tiles,beta,offset,threads,fn,context,eta,g,H,NULL);
}

static void mirror_upper(double *A, xtx_len p)
{
    if (A) for (xtx_len j = 0; j < p; j++)
        for (xtx_len i = 0; i < j; i++) A[i*p+j] = A[j*p+i];
}

double xtx_tiles_collect(const xtx_tiles *tiles, const double *beta, const double *offset,
                         int threads, xtx_tile_callback fn, const void *context,
                         double *eta, double *g, double *H, const xtx_reductions *z)
{
    int by_row = !z || !(z->transpose || z->scores || z->diagonal);
    if (z) {
        /* Extra accumulators are shared. Do not replicate potentially
           large groups x columns matrices per worker. */
        if (!by_row) threads = 1;
        if (z->transpose) xtx_zero(z->transpose,(xtx_len)tiles->p*z->nrhs);
        if (z->scores) xtx_zero(z->scores,(xtx_len)tiles->p*z->groups);
        if (z->diagonal) xtx_zero(z->diagonal,tiles->p);
    }
    if (!beta && (!z || (tiles->order && !z->weights)))
        xtx_error("missing reduction inputs");
    plan a = *tiles;
    a.extra = z;
    a.beta = beta;
    a.offset = offset;
    a.fn = fn;
    a.context = context;
    a.eta = eta;
    int order = a.order;
    if ((order && ((!fn && beta) || (!g && !a.direct_info))) || (order == 2 && !H) || (order != 2 && H) || (!order && g))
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
    if (a.indexed && H) {
        if (!beta && !z->diagonal && !z->curvature) {
            a.direct_info = 1;
            if (z->nrhs > 1) a.fused = z;
        } else if (beta && z && z->scores && !z->diagonal && !z->transpose) {
            a.fused = z;
        }
    }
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
    if (row_scratch) size = (a.direct_info ? 0 : a.scratch) + p;
    if (extra_h(&a)) size += a.rows;
    if (H && !a.indexed && !a.group && !a.pass && !borrow_matrix(&a))
        size += (xtx_len)gram_strip(a.p)*a.rows;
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
        double *part[6];
        xtx_len len[6];
        int m = 0;
        if (M) { part[m] = M[t]; len[m++] = nm; }
        if (G && a.indexed) { part[m] = G[t]; len[m++] = ng; }
        if (B && a.indexed) { part[m] = B[t]; len[m++] = nh; }
        if (z && z->scores) { part[m] = z->scores; len[m++] = p*z->groups; }
        if (z && (a.indexed || a.group)) {
            if (z->transpose && z->transpose != g) { part[m] = z->transpose; len[m++] = p*z->nrhs; }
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
        mirror_upper(H,p);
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

/* Check a borrowed dense operand in parallel. Keep a single BLAS call
   with the host's original shape so validation cannot regroup dot products.
   A result check alone misses invalid entries skipped by a zero multiplier. */
int xtx_dense_vector(const double *X, int n, int p, const double *v, int transpose, int threads, double *out)
{
    if (!X || !out || !v || n <= 0 || p <= 0 || n > PTRDIFF_MAX/p ||
        !xtx_core_all_finite(v,transpose ? n : p)) return 0;
    xtx_len size = (xtx_len)n*p;
    int t, T = xtx_reduce_threads(threads,size,size,0), ok = 1;
#ifdef _OPENMP
#pragma omp parallel for if(T > 1) num_threads(T) schedule(static) reduction(&:ok)
#endif
    for (t = 0; t < T; t++) {
        xtx_len start = xtx_chunk_start(size,T,t,1);
        ok &= xtx_core_all_finite(X+start,xtx_chunk_start(size,T,t+1,1)-start);
    }
    if (!ok) return 0;
    xtx_dgemv(transpose ? "T" : "N",n,p,1,X,n,v,1,0,out,1);
    return xtx_core_all_finite(out,transpose ? p : n);
}

int xtx_dense_weighted(const double *X, xtx_len n, int p, const double *w, int threads, double *out)
{
    if (!X || !w || !out || n <= 0 || p <= 0 || n > PTRDIFF_MAX/p || p > PTRDIFF_MAX/p) return 0;
    xtx_tiles *tiles = xtx_tiles_new(NULL,X,n,p,2,0);
    tiles->direct_info = 1;
    xtx_reductions z = {0};
    z.weights = w;
    double value = xtx_tiles_collect(tiles,NULL,NULL,threads,NULL,NULL,NULL,NULL,out,&z);
    return isfinite(value);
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
    double v = xtx_tiles_run(a,beta,NULL,threads,product ? xtx_tile_weighted : NULL,
                             w,prediction,product,NULL);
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

static double stable_expit(double x)
{
    /* At x <= -p, exp(x) < 2^-p for p bits of precision. The
       denominator in exp(x)/(1+exp(x)) rounds to one. This also
       avoids overflow and a sign-dependent branch near the origin. */
    if (x <= -DBL_MANT_DIG) return exp(x);
    return 1.0 / (1.0 + exp(-x));
}


/* A tiny derivative need not be added separately from a cancelling
   neighbour. On retry, find the largest magnitude in each reduction.
   Scale as many rows together as possible, starting at that magnitude.
   Only values still too small after scaling need another pass. */
typedef struct {
    double peak[2], *remaining;
    int shift[2];
} product_range;

static int scaled_copy(double *dst, const double *src, int n, product_range *r, int k)
{
    /* A negative shift denotes the initial measurement. */
    for (int i = 0; i < n; i++) {
        double x = src[i], a = fabs(x);
        if (!(a <= XTX_PRODUCT_HI)) return 0;
        dst[i] = 0;
        if (a > r->peak[k]) continue;
        double z = r->shift[k] < 0 ? 0 : scalbn(x,r->shift[k]);
        if (fabs(z) >= XTX_PRODUCT_LO) dst[i] = z;
        else if (a > r->remaining[k]) r->remaining[k] = a;
    }
    return 1;
}

enum { EXPR_ROWS = (64 * 1024) / (XTX_EXPR_MAX * sizeof(double)) };

/* Both execution strategies use this arithmetic interpreter. A tile
   supplies one vector of predictions, a general row one scalar per ETA. */
static int evaluate_chunk(const xtx_bound_rows *bound, xtx_len first, int m,
                          const double *eta, const double *projections, int check_range,
                          double tmp[][EXPR_ROWS], const double **v)
{
    const xtx_row_program *p = &bound->code;
    for (int j = 0; j < p->nodes; j++) {
        if (!bound->live[j]) continue;
        int op = p->ops[3*j], a = p->ops[3*j+1], b = p->ops[3*j+2];
        double *z = tmp[j];
        v[j] = z;
        if (op == XTX_EXPR_ETA) v[j] = eta ? eta : projections + j;
        else if (op == XTX_EXPR_INPUT) {
            const xtx_row_input *column = &bound->columns[a];
            if (column->length == 1) {
                /* Broadcast to the current chunk. */
                if (column->integer && *column->integer == INT_MIN) return 0;
                double scalar = column->integer ? *column->integer : *column->real;
                for (int i = 0; i < m; i++) z[i] = scalar;
            } else if (column->integer) {
                const int *src = column->integer + first;
                for (int i = 0; i < m; i++) {
                    if (src[i] == INT_MIN) return 0;
                    z[i] = (double)src[i];
                }
                continue;
            } else v[j] = column->real + first;
        } else {
            const double *x = v[a], *y = b < 0 ? NULL : v[b];
#define EXPR_OP(code, expr) case XTX_EXPR_##code: for (int i = 0; i < m; i++) z[i] = (expr); break
            switch (op) {
            EXPR_OP(ADD, x[i] + y[i]);
            EXPR_OP(SUB, x[i] - y[i]);
            EXPR_OP(MUL, x[i] * y[i]);
            EXPR_OP(DIV, x[i] / y[i]);
            case XTX_EXPR_POW:
                if (p->ops[3*b] == XTX_EXPR_INPUT &&
                    bound->columns[p->ops[3*b+1]].length == 1 && y[0] == 2.0)
                    for (int i = 0; i < m; i++) z[i] = x[i] * x[i];
                else for (int i = 0; i < m; i++) z[i] = pow(x[i], y[i]);
                break;
            EXPR_OP(NEG, -x[i]);
            EXPR_OP(EXP, exp(x[i]));
            EXPR_OP(LOG, log(x[i]));
            EXPR_OP(LOG1P, log1p(x[i]));
            EXPR_OP(EXPM1, expm1(x[i]));
            EXPR_OP(SQRT, sqrt(x[i]));
            EXPR_OP(ABS, fabs(x[i]));
            /* A captured reciprocal can round to zero before log()
               or division. Its host warning must remain observable.
               EXPIT instead preserves representable negative tails. */
            EXPR_OP(PLOGIS, 1.0 / (1.0 + exp(-x[i])));
            EXPR_OP(SIGN, (x[i] > 0) - (x[i] < 0));
            EXPR_OP(LT, x[i] < y[i]);
            EXPR_OP(EXPIT, stable_expit(x[i]));
            EXPR_OP(MAXIMUM, fmax(x[i], y[i]));
            default: return 0;
            }
#undef EXPR_OP
        }
        /* Reject invalid intermediates even if a later operation
           masks the error, e.g. sqrt(-1) raised to the power zero. */
        if (check_range && (j == p->g || j == p->h)) {
            if (!xtx_core_safe_product(v[j], m)) return 0;
        } else if (!xtx_core_all_finite(v[j], m)) return 0;
    }
    return 1;
}

static double evaluate_expr(const xtx_bound_rows *bound, xtx_len first, int n,
                            const double *eta, double *g, double *h, product_range *range)
{
    const xtx_row_program *p = &bound->code;
    if (!p->nodes || first < 0 || n < 0 || first > bound->n - n ||
        (n && p->uses_eta && !eta)) return NAN;
    const double *v[XTX_EXPR_MAX];
    double tmp[XTX_EXPR_MAX][EXPR_ROWS];
    long double total = 0;
    for (int off = 0; off < n; ) {
        int m = n-off < EXPR_ROWS ? n-off : EXPR_ROWS;
        if (!evaluate_chunk(bound,first+off,m,eta ? eta+off : NULL,NULL,!range,tmp,v)) return NAN;
        if (g) {
            if (p->g < 0) memset(g+off, 0, m*sizeof(double));
            else if (!range) memcpy(g+off, v[p->g], m*sizeof(double));
            else if (!scaled_copy(g+off,v[p->g],m,range,0)) return NAN;
        }
        if (h) {
            if (p->h < 0) memset(h+off, 0, m*sizeof(double));
            else if (!range) memcpy(h+off, v[p->h], m*sizeof(double));
            else if (!scaled_copy(h+off,v[p->h],m,range,1)) return NAN;
        }
        if (p->sum >= 0) {
            const double *z = v[p->sum];
            for (int i = 0; i < m; i++) total += z[i];
        }
        off += m;
    }
    return (double)total;
}

typedef struct {
    const xtx_bound_rows *program;
    product_range *range;
} recipe_part;

static double tile_part(const void *context, xtx_len first, int n,
                        const double *eta, const double *q, double *g, double *h)
{
    const recipe_part *part = context;
    (void)q;
    if (!part->range)
        return evaluate_expr(part->program,first,n,eta,g,h,NULL);
    double remaining[2] = {0};
    product_range local = *part->range;
    local.remaining = remaining;
    double value = evaluate_expr(part->program,first,n,eta,g,h,&local);
#ifdef _OPENMP
#pragma omp critical(xtx_product_range)
#endif
    {
        for (int k = 0; k < 2; k++)
            if (remaining[k] > part->range->remaining[k])
                part->range->remaining[k] = remaining[k];
    }
    return value;
}

static double expr_pass(const xtx_tiles *tiles, const double *beta, int threads,
                        product_range *range, double *g, double *H)
{
    recipe_part part = {tiles->expr, range};
    void *mark = xtx_mark();
    double value = xtx_tiles_run(tiles,beta,NULL,threads,tile_part,&part,NULL,g,H);
    xtx_release(mark);
    return value;
}

/* Lower a compatible reduction set to the existing tile callback. */
static double xtx_expr_run(const xtx_tiles *tiles, const double *beta, int threads,
                    const xtx_bound_rows *program, double *g, double *H)
{
    if (!tiles || !program || !program->code.nodes || program->n != tiles->n ||
        (program->code.uses_eta && !beta) ||
        (program->code.g >= 0 && !g) || (program->code.h >= 0 && !H))
        return NAN;
    xtx_len p = tiles->p, nh = H ? p*p : 0;
    if (!program->code.uses_eta) beta = NULL;
    if (beta) {
        if (!xtx_core_safe_product(beta,p)) return NAN;
    } else {
        /* A non-null coefficient pointer selects the callback path.
           Numeric tiles skip the unused projection. */
        double *zero = xtx_alloc(p,sizeof(double));
        xtx_zero(zero,p);
        beta = zero;
    }
    plan layout = *tiles;
    layout.expr = program;
    /* For numeric terms, keep projection order and panel height
       fixed when selecting outputs, even under cancellation. */
    if (!layout.general && !layout.group && !layout.indexed) {
        layout.structured = 0;
        int rows = xtx_block_rows(p+3,XTX_BLAS_PANEL);
        if (layout.rows > rows) layout.rows = rows;
    }
    double value = expr_pass(&layout,beta,threads,NULL,g,H);
    if (!isfinite(value) && g) {
        double remaining[2] = {0};
        product_range r = {{XTX_PRODUCT_HI,XTX_PRODUCT_HI},remaining,{-1,-1}};
        value = expr_pass(&layout,beta,threads,&r,g,H);
        if (!isfinite(value)) return NAN;
        double *dg = xtx_alloc(p,sizeof(double));
        double *dH = H ? xtx_alloc(nh,sizeof(double)) : NULL;
        /* Each shift covers at least 663 binary exponents. The full
           supported range needs at most three nonempty passes. */
        for (int pass = 0; remaining[0] || remaining[1]; pass++) {
            if (pass == 3) return NAN;
            for (int k = 0; k < 2; k++) {
                double hi = r.peak[k] = remaining[k];
                remaining[k] = 0;
                r.shift[k] = 0;
                if (hi) {
                    int shift = ilogb(XTX_PRODUCT_HI) - ilogb(hi);
                    r.shift[k] = shift - (scalbn(hi,shift) > XTX_PRODUCT_HI);
                }
            }
            double v = expr_pass(&layout,beta,threads,&r,dg,dH);
            if (!isfinite(v)) return NAN;
            for (xtx_len i = 0; i < p; i++) g[i] += scalbn(dg[i],-r.shift[0]);
            for (xtx_len i = 0; i < nh; i++) H[i] += scalbn(dH[i],-r.shift[1]);
        }
    }
    if (!isfinite(value) || (g && !xtx_core_all_finite(g,p)) ||
        (H && !xtx_core_all_finite(H,nh))) return NAN;
    return value;
}


/* General reduction algebra. An absent design contributes the scalar 1.
   Each design row and each live expression is evaluated once per row,
   regardless of how many results consume it. */
typedef struct {
    const xtx_rows *terms;
    int count, *index;
    double *value;
} row_view;

static int reduce_collection(const xtx_bound_rows *bound, int nd, const xtx_row_design *d,
                             const int *used, int nr, const int *results, double **out)
{
    const xtx_row_program *code = &bound->code;
    row_view rows[XTX_EXPR_MAX] = {0};
    int zero = 0;
    double one = 1;
    row_view unit = {NULL,1,&zero,&one};
    for (int j = 0; j < nd; j++) if (used[j]) {
        row_view *x = rows+j;
        x->index = xtx_alloc(d[j].p,sizeof(int));
        x->value = xtx_alloc(d[j].p,sizeof(double));
        if (d[j].S) x->terms = xtx_rows_new(d[j].S,d[j].order,NAN);
        else {
            x->count = d[j].p;
            for (int k = 0; k < x->count; k++) x->index[k] = k;
        }
    }
    long double *acc[XTX_EXPR_MAX];
    xtx_len sizes[XTX_EXPR_MAX];
    for (int k = 0; k < nr; k++) {
        int a = results[6*k+1], b = results[6*k+2];
        xtx_len width = a < 0 ? 1 : d[a].p, cols = b < 0 ? 1 : d[b].p;
        if (width > PTRDIFF_MAX / (xtx_len)sizeof(long double) / cols) return 0;
        sizes[k] = width * cols;
        acc[k] = xtx_alloc(sizes[k],sizeof(long double));
        memset(acc[k],0,sizes[k]*sizeof(long double));
    }
    double eta[XTX_EXPR_MAX], tmp[XTX_EXPR_MAX][EXPR_ROWS];
    const double *values[XTX_EXPR_MAX];
    for (xtx_len i = 0; i < bound->n; i++) {
        for (int j = 0; j < nd; j++) if (used[j]) {
            row_view *x = rows+j;
            if (x->terms) x->count = xtx_row_entries(x->terms,i,0,x->index,x->value);
            else for (int t = 0; t < x->count; t++) x->value[t] = d[j].matrix[i+bound->n*t];
            if (!xtx_core_all_finite(x->value,x->count)) return 0;
        }
        for (int j = 0; j < code->nodes; j++) if (bound->live[j] && code->ops[3*j] == XTX_EXPR_ETA) {
            const row_view *x = rows + code->ops[3*j+1];
            const xtx_row_input *b = bound->columns + code->ops[3*j+2];
            double v = 0;
            for (int t = 0; t < x->count; t++) {
                int h = x->index[t];
                v += x->value[t] * (b->real ? b->real[h] : b->integer[h]);
            }
            eta[j] = v;
        }
        if (!evaluate_chunk(bound,i,1,NULL,eta,0,tmp,values)) return 0;
        for (int k = 0; k < nr; k++) {
            const int *r = results + 6*k;
            const row_view *x = r[1] < 0 ? &unit : rows+r[1];
            const row_view *y = r[2] < 0 ? &unit : rows+r[2];
            xtx_len width = r[1] < 0 ? 1 : d[r[1]].p;
            long double w = *values[r[3]];
            for (int v = 0; v < y->count; v++)
                for (int u = 0; u < x->count; u++) {
                    if (x == y && u > v) break;
                    acc[k][x->index[u] + width*y->index[v]] += w*x->value[u]*y->value[v];
                }
        }
    }
    for (int k = 0; k < nr; k++) {
        int a = results[6*k+1], b = results[6*k+2];
        for (xtx_len j = 0; j < sizes[k]; j++) out[k][j] = (double)acc[k][j];
        if (a >= 0 && a == b) {
            xtx_len p = d[a].p;
            for (xtx_len j = 0; j < p; j++)
                for (xtx_len i = 0; i < j; i++) out[k][j+i*p] = out[k][i+j*p];
        }
        if (!xtx_core_all_finite(out[k],sizes[k])) return 0;
    }
    return 1;
}

/* Bind selected roots to one dependency closure. The fixed-buffer tile
   kernel is eligible only if the selected work fits that layout. */
int xtx_reduce_rows(int nd, const xtx_row_design *d, int nc, const xtx_row_input *columns,
                    int nodes, const int *ops, int nr, const int *results, double **out, int threads)
{
    if (nd < 1 || nd > XTX_EXPR_MAX || nc < 0 || nc > XTX_EXPR_MAX ||
        nodes < 1 || nodes > XTX_EXPR_MAX || nr < 1 || nr > XTX_EXPR_MAX ||
        !d || !ops || !results || !out || (nc && !columns)) return 0;
    xtx_len n = d[0].n;
    if (n <= 0) return 0;
    xtx_bound_rows bound = {.n=n,.columns=columns,.code={nodes,ops,0,-1,-1,-1}};
    int used[XTX_EXPR_MAX] = {0};
    int tile = nd == 1;
    double *g = NULL, *H = NULL, *total = NULL;
    const double *beta = NULL;
    for (int j = 0; j < nd; j++)
        if (d[j].n != n || d[j].p <= 0 || (!d[j].matrix && !d[j].S) ||
            (d[j].S && (d[j].S->n != n || d[j].S->p != d[j].p)) ||
            (d[j].matrix && n > PTRDIFF_MAX / (xtx_len)sizeof(double) / d[j].p)) return 0;
    for (int j = 0; j < nc; j++)
        if ((columns[j].real == NULL) == (columns[j].integer == NULL)) return 0;
    for (int j = 0; j < nr; j++) {
        const int *r = results + 6*j;
        int a = r[1], b = r[2], root = r[3];
        if (!out[j] || a < -1 || a >= nd || b < -1 || b >= nd || (a < 0 && b >= 0) ||
            root < 0 || root >= nodes) return 0;
        if (a >= 0) used[a] = 1;
        if (b >= 0) used[b] = 1;
        bound.live[root] = 1;
        double **dest = a < 0 ? &total : b < 0 ? &g : &H;
        if (*dest) tile = 0;
        *dest = out[j];
        int *slot = a < 0 ? &bound.code.sum : b < 0 ? &bound.code.g : &bound.code.h;
        *slot = root;
    }
    for (int j = nodes-1; j >= 0; j--) {
        int op = ops[3*j], a = ops[3*j+1], b = ops[3*j+2];
        if (op == XTX_EXPR_ETA) {
            if (a < 0 || a >= nd || b < 0 || b >= nc || columns[b].length != d[a].p) return 0;
            if (!bound.live[j]) continue;
            used[a] = 1;
            if (bound.code.uses_eta || !columns[b].real) tile = 0;
            bound.code.uses_eta = 1;
            beta = columns[b].real;
            if (beta) {
                if (!xtx_core_all_finite(beta,d[a].p)) return 0;
            } else for (int k = 0; k < d[a].p; k++) if (columns[b].integer[k] == INT_MIN) return 0;
        } else if (op == XTX_EXPR_INPUT) {
            if (a < 0 || a >= nc || b != -1 || (columns[a].length != 1 && columns[a].length != n)) return 0;
        } else {
            int arity = xtx_row_arity(op);
            if (!arity || a < 0 || a >= j || (arity == 2 ? b < 0 || b >= j : b != -1)) return 0;
            if (bound.live[j]) {
                bound.live[a] = 1;
                if (arity == 2) bound.live[b] = 1;
            }
        }
    }
    if (!tile) return reduce_collection(&bound,nd,d,used,nr,results,out);
    xtx_tiles *tiles = xtx_tiles_new(d->S,d->matrix,n,d->p,H ? 2 : g != NULL,d->validated);
    if (!tiles) return 0;
    if (H && !g) g = xtx_alloc(d->p,sizeof(double));
    double value = xtx_expr_run(tiles,beta,threads,&bound,g,H);
    if (total) *total = value;
    return isfinite(value);
}
