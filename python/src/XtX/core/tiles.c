/* Fused row reductions on a prepared design. The host owns all
   inputs and outputs. Scratch is allocated before starting workers. */
#include "xtx_core.h"
#include <math.h>
#include <limits.h>
#include <string.h>

struct xtx_tiles {
    xtx_len n;
    int p, order, rows, indexed, active;
    xtx_len scratch;
    xtx_dense_input matrix;
    int borrow; /* X is read directly, without a private writable panel */
    int v_row_major;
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
    int structured;       /* the products can be regrouped (xtx_core_struct_ok()) */
    int general;          /* structured, with terms that none of the layouts above has */
    xtx_row_pass *pass;   /* structured_tile(): X b and X'g of its blocks of rows */
    xtx_gram_sum *gram;   /* and X'diag(h)X, for a Hessian */
    int worker, serial_update;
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

void xtx_tiles_quadratic(xtx_tiles *a, xtx_dense_input V, double *out)
{
    a->V = V.data;
    a->v_row_major = V.row_major;
    a->quadratic = out;
    if (a->group || a->indexed)
        a->sparse = xtx_rows_new(a->design,XTX_ROWS_SEQUENTIAL,NAN);
    size_panel(a);
}

xtx_tiles *xtx_tiles_new(const sctx *S, xtx_dense_input matrix, xtx_len n, int p, int order, int structured)
{
    if (n <= 0 || p <= 0 || order < 0 || order > 2 || (!S && !matrix.data)) return NULL;
    plan init = {0};
    init.n = n;
    init.p = p;
    init.order = order;
    init.matrix = matrix;
    init.structured = S && structured;
    if (S && !layout(&init,S)) {
        if (!structured) return NULL;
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

/* A C-order m by p row interval is a column-major p by m matrix.
   A Fortran interval retains the parent leading dimension. */
static int can_borrow(xtx_dense_input X, xtx_len n)
{
    return X.data && (X.row_major || n <= INT_MAX);
}

static int row_major(const plan *a) { return a->borrow && a->matrix.row_major; }
static int leading_dim(const plan *a, int m)
{
    return !a->borrow ? m : a->matrix.row_major ? a->p : (int)a->n;
}

static void panel_mv(const plan *a, int m, const double *X, int transpose,
                     const double *v, double *out)
{
    int c = row_major(a);
    xtx_dgemv(c != transpose ? "T" : "N",c ? a->p : m,c ? m : a->p,1,
              X,leading_dim(a,m),v,1,transpose ? 1 : 0,out,1);
}

/* Scratch follows the ordinary tile. Dense X is still unweighted.
   Sparse layouts reuse the compressed row kernel without forming XV. */
static double *quadratic_tile(const plan *a, xtx_len first, int m, double *e,
                              const double *X)
{
    int p = a->p;
    double *q = e + (1+a->order+extra_h(a)+(X && !a->borrow ? (xtx_len)p : 0))*m;
    double *tmp = q + m;
    if (X) {
        int c = row_major(a), ld = leading_dim(a,m);
        xtx_dgemm(c ? "T" : "N",a->v_row_major ? "T" : "N",m,p,p,1,X,ld,a->V,p,0,tmp,m);
        xtx_zero(q,m);
        for (int j = 0; j < p; j++) {
            const double *y = tmp + (xtx_len)j*m;
            const double *x = X + (c ? j : (xtx_len)j*ld);
            for (int i = 0; i < m; i++) q[i] += x[(xtx_len)i*(c ? ld : 1)]*y[i];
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

static const double *numeric_block(const plan *a, xtx_len first, int m, double *X)
{
    if (a->borrow) return a->matrix.data + first*(a->matrix.row_major ? a->p : 1);
    if (a->design) xtx_core_numeric_block(a->design,first,m,m,X);
    else if (a->matrix.row_major) {
        for (int i = 0; i < m; i++)
            for (int j = 0; j < a->p; j++)
                X[(xtx_len)j*m+i] = a->matrix.data[(first+i)*a->p+j];
    } else for (int j = 0; j < a->p; j++)
        memcpy(X+(xtx_len)j*m, a->matrix.data+(xtx_len)j*a->n+first,m*sizeof(double));
    return X;
}

/* A Hessian scales columns in place, so it keeps a private panel. */
static double numeric_tile(const plan *a, xtx_len first, int m, double *buf,
                           double *grad, double *H)
{
    int p = a->p;
    double *e = buf, *g = a->order ? e+m : NULL;
    double *h = H ? g+m : extra_h(a) ? e+(1+a->order)*m : NULL;
    double *packed = e + (1+a->order+extra_h(a))*m;
    const double *X = numeric_block(a,first,m,packed);
    /* The compiled expression has no host side effects. Its private
       Hessian panel is contiguous, and a late failure discards all outputs. */
    if (H && a->matrix.data && a->fn == xtx_tile_expr &&
        !xtx_core_safe_product(X, (xtx_len) m*p)) return NAN;
    if (a->beta) panel_mv(a,m,X,0,a->beta,e);
    double value = evaluate(a,first,m,e,g,h,X);
    if (!isfinite(value)) return value;
    /* A one-worker callback can exit through the host. Only restrict the
       BLAS inside the numerical update, after the callback has returned. */
    int saved = a->serial_update ? xtx_blas_begin() : 0;
    if (g && a->beta) panel_mv(a,m,X,1,g,grad);
    if (H) {
        int positive = 1;
        for (int i = 0; i < m; i++) if (h[i] < 0) { positive = 0; break; }
        if (positive) {
            /* Deliberately round sqrt(h) on both sides for SYRK. Near
               cancellation this can differ from X' (h X). */
            for (int i = 0; i < m; i++) h[i] = sqrt(h[i]);
            for (int j = 0; j < p; j++) {
                double *col = packed + (xtx_len)j*m;
                for (int i = 0; i < m; i++) col[i] *= h[i];
            }
            xtx_dsyrk("U","T",p,m,1,X,m,1,H,p);
        } else {
            /* Signed curvature has no real square root. Reuse the
               predictor as one weighted column after evaluation. */
            for (int j = 0; j < p; j++) {
                const double *col = X + (xtx_len)j*m;
                for (int i = 0; i < m; i++) e[i] = h[i]*col[i];
                xtx_dgemv("T",m,j+1,1,X,m,e,1,1,H+(xtx_len)j*p,1);
            }
        }
    }
    if (a->serial_update) xtx_blas_end(saved);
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

static void mirror_upper(double *A, xtx_len p, int T)
{
    xtx_len i;
#ifdef _OPENMP
#pragma omp parallel for num_threads(T) schedule(static) if(T > 1)
#endif
    for (i = 0; i < p; i++) {
        xtx_len j;
        for (j = i+1; j < p; j++) A[i*p+j] = A[j*p+i];
    }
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
    if ((order && ((!fn && beta) || !g)) || (order == 2 && !H) || (order != 2 && H) || (!order && g))
        xtx_error("inconsistent tile outputs");
    if (!fn && !z && !a.V && beta && !a.group && a.design) a.indexed = 1;
    /* Without a Hessian, tiles can borrow strided input. Check it once. */
    if (!H && a.matrix.data && fn == xtx_tile_expr &&
        !xtx_core_safe_product(a.matrix.data, a.n * (xtx_len) a.p)) return NAN;
    /* Without factors, the Hessian is the product of a dense matrix with
       itself: numeric_tile() computes one half of it, with dsyrk(). */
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
    a.borrow = !H && by_row && can_borrow(a.matrix,a.n);
    if (a.borrow) size -= p*a.rows;
    int row_scratch = a.sparse || (a.indexed && H);
    if (row_scratch) size = (a.direct_info ? 0 : a.scratch) + p;
    if (extra_h(&a)) size += a.rows;
    xtx_len ng = order && !a.pass ? p : 0, nh = order == 2 && !a.pass ? p*p : 0;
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
    /* When the Hessian fits within the panel's footprint, avoid starting
       a BLAS team for each update. Let the BLAS parallelize larger outputs
       even when a second private Hessian would exceed the worker budget. */
    a.serial_update = T == 1 && B && p <= a.rows;
    xtx_reduce_batches(a.n,T,a.rows,a.rows,work,run,&J);
    if (G) xtx_combine(G,T,ng);
    if (B) {
        xtx_combine(B,T,nh);
        mirror_upper(H,p,T);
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
    xtx_tiles *a = xtx_tiles_new(S,(xtx_dense_input){0},S->n,S->p,product != NULL,0);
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
    plan *a = xtx_tiles_new(S,(xtx_dense_input){matrix,0},n,p,1,0);
    if (!a || a->group || a->indexed) return 0;
    xtx_len width = (xtx_len)p + nrhs;
    int rows = xtx_block_rows(width,XTX_BLAS_PANEL);
    if (rows > n) rows = (int)n;
    double *X = xtx_alloc(width*rows,sizeof(double));
    double *Y = X+(xtx_len)rows*p;
    for (xtx_len i=0; i<n; i+=rows) {
        if (xtx_check_interrupt) xtx_check_interrupt();
        int m = n-i < rows ? (int)(n-i) : rows;
        numeric_block(a,i,m,X);
        xtx_dgemm("N","N",m,nrhs,p,1,X,m,beta,p,0,Y,m);
        if (w) for (int j=0; j<nrhs; j++)
            for (int r=0; r<m; r++) Y[(xtx_len)j*m+r] *= w[i+r];
        xtx_dgemm("T","N",p,nrhs,m,1,X,m,Y,m,i ? 1 : 0,out,p);
    }
    return 1;
}

/* Row expression programs are immutable after validation. Instructions
   borrow their input vectors. A zero stride in a broadcasts one scalar. */
enum { CHECK_NONE, CHECK_FINITE, CHECK_PRODUCT };

int xtx_expr_init(xtx_expr_program *p, xtx_len n, int nodes, const int *ops,
                  int inputs, const double *const *values, const int *const *integers,
                  const xtx_len *lengths, int g, int h, int sum)
{
    if (!p) return 0;
    p->nodes = 0;
    p->stores = NULL;
    if (n < 0 || n > PTRDIFF_MAX / (xtx_len)sizeof(double) ||
        !ops || nodes < 1 || nodes > XTX_EXPR_MAX ||
        inputs < 0 || inputs > XTX_EXPR_MAX || (inputs && (!values || !lengths)) ||
        g < -1 || g >= nodes || h < -1 || h >= nodes || sum < -1 || sum >= nodes)
        return 0;
    for (int j = 0; j < inputs; j++) {
        int integer = integers && integers[j];
        if ((lengths[j] != 1 && lengths[j] != n) ||
            (integer ? values[j] != NULL : lengths[j] && !values[j])) return 0;
    }
    p->uses_eta = 0;
    for (int j = 0; j < nodes; j++) {
        int op = ops[3*j], a = ops[3*j+1], b = ops[3*j+2];
        const double *input = NULL;
        const int *integer = NULL;
        if (op == XTX_EXPR_ETA) {
            if (a != -1 || b != -1) return 0;
            p->uses_eta = 1;
        } else if (op == XTX_EXPR_INPUT) {
            if (a < 0 || a >= inputs || b != -1) return 0;
            input = values[a];
            if (integers) integer = integers[a];
            a = lengths[a] != 1;
        } else {
            if (op < XTX_EXPR_ADD || op > XTX_EXPR_LT || a < 0 || a >= j) return 0;
            if ((op <= XTX_EXPR_POW || op == XTX_EXPR_LT) ? (b < 0 || b >= j) : b != -1) return 0;
        }
        /* A nonfinite operand necessarily makes these results nonfinite.
           A check on any such path covers the input, even if another
           consumer masks it. Keep checks at every leaf of the execution
           graph and before operations that can turn infinity into zero
           (e.g. the denominator of a division). Always range-check the
           final product multipliers separately. */
        if (op == XTX_EXPR_ADD || op == XTX_EXPR_SUB || op == XTX_EXPR_MUL) {
            p->steps[a].check = CHECK_NONE;
            p->steps[b].check = CHECK_NONE;
        } else if (op == XTX_EXPR_NEG || op == XTX_EXPR_ABS || op == XTX_EXPR_DIV ||
                   op == XTX_EXPR_LOG || op == XTX_EXPR_LOG1P || op == XTX_EXPR_SQRT) {
            p->steps[a].check = CHECK_NONE;
        }
        p->steps[j].check = CHECK_FINITE;
        p->steps[j].op = op;
        p->steps[j].a = a;
        p->steps[j].b = b;
        p->steps[j].input = input;
        p->steps[j].integer = integer;
    }
    if (g >= 0) p->steps[g].check = CHECK_PRODUCT;
    if (h >= 0) p->steps[h].check = CHECK_PRODUCT;
    p->n = n;
    p->g = g;
    p->h = h;
    p->sum = sum;
    p->nodes = nodes;
    return 1;
}

/* Bound stack scratch for the longest legal program on every worker.
   The caller discards all partial reductions on a nonfinite return. */
static double eval_expr(const xtx_expr_program *p, xtx_len first, int n,
                        const double *eta, double *g, double *h, double **save)
{
    if (!p || !p->nodes || first < 0 || n < 0 || first > p->n - n ||
        (n && p->uses_eta && !eta)) return NAN;
    const double *v[XTX_EXPR_MAX];
    enum { EXPR_ROWS = (64 * 1024) / (XTX_EXPR_MAX * sizeof(double)) };
    double tmp[XTX_EXPR_MAX][EXPR_ROWS];
    long double total = 0;
    for (int off = 0; off < n; ) {
        int m = n-off < EXPR_ROWS ? n-off : EXPR_ROWS;
        for (int j = 0; j < p->nodes; j++) {
            const xtx_expr_step *s = p->steps + j;
            double *z = tmp[j];
            v[j] = z;
            if (s->op == XTX_EXPR_ETA) v[j] = eta + off;
            else if (s->op == XTX_EXPR_INPUT) {
                if (!s->a) {
                    /* Broadcast scalars once, including the shorter tail. */
                    if (off) continue;
                    if (s->integer && *s->integer == INT_MIN) return NAN;
                    double scalar = s->integer ? *s->integer : *s->input;
                    for (int i = 0; i < m; i++) z[i] = scalar;
                } else if (s->integer) {
                    const int *src = s->integer + first + off;
                    for (int i = 0; i < m; i++) {
                        if (src[i] == INT_MIN) return NAN;
                        z[i] = (double)src[i];
                    }
                    continue;
                } else v[j] = s->input + first + off;
            } else {
                const double *x = v[s->a], *y = s->b < 0 ? NULL : v[s->b];
#define EXPR_OP(code, expr) case XTX_EXPR_##code: for (int i = 0; i < m; i++) z[i] = (expr); break
                switch (s->op) {
                EXPR_OP(ADD, x[i] + y[i]);
                EXPR_OP(SUB, x[i] - y[i]);
                EXPR_OP(MUL, x[i] * y[i]);
                EXPR_OP(DIV, x[i] / y[i]);
                case XTX_EXPR_POW:
                    if (p->steps[s->b].op == XTX_EXPR_INPUT && !p->steps[s->b].a && y[0] == 2.0)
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
                EXPR_OP(PLOGIS, 1.0 / (1.0 + exp(-x[i])));
                EXPR_OP(SIGN, (x[i] > 0) - (x[i] < 0));
                EXPR_OP(LT, x[i] < y[i]);
                default: return NAN;
                }
#undef EXPR_OP
            }
            /* Reject invalid intermediates even if a later operation
               masks the error, e.g. sqrt(-1) raised to the power zero. */
            if (s->check == CHECK_PRODUCT) {
                if (!xtx_core_safe_product(v[j], m)) return NAN;
            } else if (s->check && !xtx_core_all_finite(v[j], m)) return NAN;
        }
        if (save) for (int j = 0; j < p->nodes; j++)
            if (save[j]) memcpy(save[j]+off, v[j], m*sizeof(double));
        if (p->stores) for (int j = 0; j < p->nodes; j++)
            if (p->stores[j]) memcpy(p->stores[j]+first+off, v[j], m*sizeof(double));
        if (g) {
            if (p->g < 0) memset(g+off, 0, m*sizeof(double));
            else memcpy(g+off, v[p->g], m*sizeof(double));
        }
        if (h) {
            if (p->h < 0) memset(h+off, 0, m*sizeof(double));
            else memcpy(h+off, v[p->h], m*sizeof(double));
        }
        if (p->sum >= 0) total = xtx_accumulate(total,v[p->sum],m);
        off += m;
    }
    return (double)total;
}

double xtx_tile_expr(const void *context, xtx_len first, int n,
                     const double *eta, const double *q, double *g, double *h)
{
    (void)q;
    return eval_expr(context, first, n, eta, g, h, NULL);
}

xtx_len xtx_panel_length(int kind, xtx_len n, int p)
{
    switch (kind) {
    case XTX_OP_PRODUCT: return n;
    case XTX_OP_SUM: return 1;
    case XTX_OP_CROSS: case XTX_OP_COLSUM: case XTX_OP_GRAM_DIAGONAL: return p;
    default: return 0;
    }
}

/* The expression bytecode runs once per panel. Borrow ordinary input
   vectors and save only computed roots. The column reductions share a
   flush schedule since each accumulates one number per column. */
typedef struct {
    int kind, root;
    double *out, **acc;
    long double *total;
} consumer;

typedef struct {
    plan layout;
    const xtx_expr_program *prog;
    int count, *slot, *bad;
    consumer *ops;
    xtx_sums *sums;
    double **buf;
} panel_job;

/* Preserve the four independent chains and tail of xtx_block_dot. */
static inline double column_sum(const double *x, xtx_len stride, int m, const double *v, int linear)
{
    if (!v && stride == 1) return xtx_block_dot(linear ? NULL : x,x,m);
    double z[4] = {0};
    int r = 0;
    for (; r+4 <= m; r += 4)
        for (int u = 0; u < 4; u++) {
            double a = x[(r+u)*stride];
            z[u] += v ? (a*v[r+u])*a : linear ? a : a*a;
        }
    for (; r < m; r++) {
        double a = x[r*stride];
        z[0] += v ? (a*v[r])*a : linear ? a : a*a;
    }
    return (z[0]+z[1]) + (z[2]+z[3]);
}

static void panel_batch(void *ctx, int t, xtx_len start, xtx_len end, int first, int last)
{
    panel_job *job = ctx;
    const plan *a = &job->layout;
    const xtx_expr_program *prog = job->prog;
    int p = a->p, B = a->rows;
    double *packed = job->buf[t], *eta = packed + (a->borrow ? 0 : (xtx_len)p*B);
    double *scratch = eta + (prog->uses_eta ? B : 0);
    double *save[XTX_EXPR_MAX];
    for (int j = 0; j < prog->nodes; j++)
        save[j] = job->slot[j] < 0 ? NULL : scratch + (xtx_len) B*job->slot[j];
    if (first) for (int k = 0; k < job->count; k++) {
        consumer *c = job->ops+k;
        if (c->acc) xtx_zero(c->acc[t],p);
        if (c->total) c->total[t] = 0;
    }
    for (xtx_len i = start; i < end && !job->bad[t]; ) {
        int m = end-i < B ? (int)(end-i) : B;
        m = (int)xtx_sums_room(job->sums+t,m);
        const double *X = numeric_block(a,i,m,packed);
        if (prog->uses_eta) panel_mv(a,m,X,0,a->beta,eta);
        if (prog->nodes && !isfinite(eval_expr(prog,i,m,eta,NULL,NULL,save))) {
            job->bad[t] = 1;
            return;
        }
        for (int k = 0; k < job->count; k++) {
            consumer *c = job->ops+k;
            int j = c->root;
            const double *v = j < 0 ? NULL : save[j] ? save[j] :
                prog->steps[j].op == XTX_EXPR_ETA ? eta : prog->steps[j].input+i;
            if (c->kind == XTX_OP_PRODUCT) {
                memcpy(c->out+i,v,sizeof(double)*m);
            } else if (c->kind == XTX_OP_SUM) {
                c->total[t] = xtx_accumulate(c->total[t],v,m);
            } else {
                double *o = c->acc[t];
                if (c->kind == XTX_OP_CROSS) panel_mv(a,m,X,1,v,o);
                else {
                    int ld = leading_dim(a,m), linear = c->kind == XTX_OP_COLSUM;
                    /* Keep unit stride visible to the vectorizer for both
                       packed designs and borrowed column-major inputs. */
                    if (row_major(a)) {
                        for (int h = 0; h < p; h++) o[h] += column_sum(X+h,ld,m,v,linear);
                    } else {
                        for (int h = 0; h < p; h++) o[h] += column_sum(X+(xtx_len)h*ld,1,m,v,linear);
                    }
                }
            }
        }
        xtx_sums_add(job->sums+t,m);
        i += m;
    }
    if (last && !job->bad[t]) xtx_sums_end(job->sums+t);
}

/* Check all external inputs before a nonfinite operand can waste a
   whole traversal. Only direct multipliers need product bounds. In particular
   the R host can decline before converting every integer column. */
int xtx_panel_inputs(xtx_expr_program *prog, int count, const int *kind, const int *root)
{
    if (count < 1 || count > XTX_EXPR_MAX || prog->nodes < 0 || prog->nodes > XTX_EXPR_MAX) return 0;
    /* Validate a computed register once at its producer, even when
       multiple reductions read it. Direct inputs are checked here. */
    for (int k = 0; k < count; k++) {
        int j = root[k];
        if (j < -1 || j >= prog->nodes) return 0;
        if (j >= 0 && (kind[k] == XTX_OP_CROSS || kind[k] == XTX_OP_GRAM_DIAGONAL))
            prog->steps[j].check = CHECK_PRODUCT;
    }
    for (int j = 0; j < prog->nodes; j++) {
        xtx_expr_step *s = prog->steps+j;
        if (s->op != XTX_EXPR_INPUT) continue;
        xtx_len len = s->a ? prog->n : 1;
        if (s->input) {
            if (s->check == CHECK_PRODUCT ? !xtx_core_safe_product(s->input,len) :
                                            !xtx_core_all_finite(s->input,len)) return 0;
        } else {
            for (xtx_len i = 0; i < len; i++) if (s->integer[i] == INT_MIN) return 0;
        }
        s->check = CHECK_NONE;
    }
    return 1;
}

int xtx_panel_run(const sctx *S, xtx_dense_input matrix, xtx_len n, int p,
                  const double *beta, const xtx_expr_program *prog, int count,
                  const int *kind, const int *root, double **out, int threads)
{
    if (n < 1 || p < 1 || count < 1 || count > XTX_EXPR_MAX ||
        (prog->nodes && prog->n != n) || (prog->uses_eta && (!beta || !xtx_core_safe_product(beta,p)))) return 0;
    if (S) {
        if (S->n != n || S->p != p) return 0;
        for (int i = 0; i < S->nt; i++) if (S->t[i].nf) return 0;
    } else if (!matrix.data) return 0;
    int slot[XTX_EXPR_MAX], slots = 0, reductions = 0;
    for (int j = 0; j < prog->nodes; j++) slot[j] = -1;
    consumer *ops = xtx_alloc(count,sizeof(consumer));
    for (int k = 0; k < count; k++) {
        int j = root[k], op = kind[k];
        if (!xtx_panel_length(op,n,p) || j < -1 || j >= prog->nodes ||
            (j >= 0 && op == XTX_OP_COLSUM) ||
            (j < 0 && op != XTX_OP_COLSUM && op != XTX_OP_GRAM_DIAGONAL)) return 0;
        if (j >= 0) {
            const xtx_expr_step *s = prog->steps+j;
            if (s->op != XTX_EXPR_ETA && !(s->op == XTX_EXPR_INPUT && s->input && s->a) &&
                slot[j] < 0) slot[j] = slots++;
        }
        reductions += op != XTX_OP_PRODUCT && op != XTX_OP_SUM;
        ops[k] = (consumer){.kind=op,.root=j,.out=out[k]};
    }
    if (!S && !xtx_core_safe_product(matrix.data,n*p)) return 0;
    xtx_len width = (xtx_len)p + slots + prog->uses_eta;
    int B = xtx_block_rows(width,XTX_BLAS_PANEL);
    if (n < B) B = (int)n;
    double work = (double)p*(1+reductions+prog->uses_eta) + prog->nodes;
    double acc = (double)p*reductions;
    int T = xtx_reduce_threads(threads,n,n*work,acc);
    /* Keep the same reduction partitions when borrowing a dense input. */
    int borrow = can_borrow(matrix,n);
    if (borrow) width -= p;
    /* Include packed rows and worst-case secondary totals. */
    double bytes = (width*B + 2*acc)*sizeof(double);
    if (bytes > XTX_RED_MAX_BYTES) return 0;
    if (T*bytes > XTX_RED_MAX_BYTES) T = (int)(XTX_RED_MAX_BYTES/bytes);
    panel_job job = {.layout={.design=S,.matrix=matrix,.borrow=borrow,.n=n,.p=p,.rows=B,.beta=beta},
                     .prog=prog,.count=count,.slot=slot,.ops=ops};
    job.bad = xtx_alloc(T,sizeof(int));
    job.buf = xtx_alloc(T,sizeof(double *));
    for (int t = 0; t < T; t++) {
        job.bad[t] = 0;
        job.buf[t] = xtx_alloc(at_least_one(width*B),sizeof(double));
    }
    for (int k = 0; k < count; k++) {
        consumer *c = ops+k;
        if (c->kind == XTX_OP_SUM) c->total = xtx_alloc(T,sizeof(long double));
        else if (c->kind != XTX_OP_PRODUCT) c->acc = xtx_chunk_acc(c->out,T,p);
    }
    job.sums = xtx_alloc(T,sizeof(xtx_sums));
    for (int t = 0; t < T; t++) {
        double *part[XTX_EXPR_MAX];
        xtx_len len[XTX_EXPR_MAX];
        int j = 0;
        for (int k = 0; k < count; k++) if (ops[k].acc) {
            part[j] = ops[k].acc[t];
            len[j++] = p;
        }
        xtx_len rows = xtx_chunk_start(n,T,t+1,1) - xtx_chunk_start(n,T,t,1);
        xtx_sums_init(job.sums+t,rows,acc,j,part,len);
    }
    xtx_reduce_batches(n,T,1,1,work,panel_batch,&job);
    for (int t = 0; t < T; t++) if (job.bad[t]) return 0;
    for (int k = 0; k < count; k++) {
        consumer *c = ops+k;
        if (c->acc) xtx_combine(c->acc,T,p);
        if (c->total) {
            long double s = 0;
            for (int t = 0; t < T; t++) s += c->total[t];
            *c->out = (double)s;
        }
        /* An unchanged register has already been checked. Only reductions
           can introduce new nonfinite values after expression evaluation. */
        if (c->kind != XTX_OP_PRODUCT && !xtx_core_all_finite(c->out,xtx_panel_length(c->kind,n,p))) return 0;
    }
    return 1;
}
