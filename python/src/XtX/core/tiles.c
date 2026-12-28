/* Fused row reductions on a prepared design. The host owns all
   inputs and outputs. Scratch is allocated before starting workers. */
#include "xtx_core.h"
#include <math.h>
#include <string.h>

struct xtx_tiles {
    xtx_len n;
    int p, order, rows, indexed;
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
static int layout(plan *a, const sctx *s)
{
    a->design = s;
    sctx *mapped = NULL;
    int intercept = 0, factors = 0, slopes = 0, numeric = 0;
    for (int j = 0; j < s->nt; j++) {
        const sterm *t = s->t+j;
        if (t->L < 0 || t->nf > 1 || t->nn > 1) return 0;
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
                if (!xtx_core_selection(t->cm[0],levels,t->fnc[0],col,val)) return 0;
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
        } else intercept = 1;
    }
    if (!factors && !slopes) return 1;
    const sterm *f = a->group, *i = a->interaction;
    if (intercept && factors == 1 && numeric == slopes && slopes <= 1 &&
        (!i || (i->fvar[0] == f->fvar[0] && i->fsel[0] == f->fsel[0] &&
                i->num[0] == a->slope && i->count == f->count && i->off > f->off &&
                i->off > a->slope_col && i->nrc[0] == f->nrc[0] &&
                (i->cmap[0] == f->cmap[0] ||
                 !memcmp(i->cmap[0],f->cmap[0],i->nrc[0]*sizeof(int)))))) {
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
    a->rows = xtx_block_rows(width,XTX_BLAS_PANEL);
    if (a->pass) a->rows = BLOCK; /* that of its kernels */
    if (a->rows > a->n) a->rows = (int)a->n;
    a->scratch = width * a->rows;
}

void xtx_tiles_quadratic(xtx_tiles *a, const double *V, double *out)
{
    a->V = V;
    a->quadratic = out;
    if (a->group || a->indexed)
        a->sparse = xtx_rows_new(a->design,XTX_ROWS_SEQUENTIAL,NAN,NULL,NULL);
    size_panel(a);
}

xtx_tiles *xtx_tiles_new(const sctx *S, const double *matrix, xtx_len n, int p, int order, int structured)
{
    if (n <= 0 || p <= 0 || order < 0 || order > 2 || (!S && !matrix)) return NULL;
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

int xtx_tiles_grouped(const xtx_tiles *a)
{
    return a->group != NULL;
}

static int group_index(const sterm *, xtx_len);

/* A column can be dense, all ones, or selected by one factor code.
   A matrix of right hand sides shares the same factor lookup. */
static int collect(const plan *a, xtx_len first, int m, const double *X,
                   const double *g, const double *h)
{
    const xtx_reductions *z = a->extra;
    if (z->slope) memcpy(z->slope+first,g,m*sizeof(double));
    if (z->curvature) memcpy(z->curvature+first,h,m*sizeof(double));
    /* indexed_info accumulates the scores as it gathers each row. */
    if (a->fused) return 1;
    if (z->transpose && X)
        xtx_dgemm("T","N",a->p,z->nrhs,m,1,X,m,z->rhs+first,(int)a->n,1,z->transpose,a->p);
    if (!z->scores && !z->diagonal && (!z->transpose || X)) return 1;
    int count = X ? a->p : a->design->nt;
    for (int j = 0; j < count; j++) {
        const sterm *t = X ? NULL : a->design->t+j;
        if (t && !t->count) continue;
        int indexed = t && t->nf;
        int cols = t && !indexed ? t->count : 1;
        for (int k = 0; k < cols; k++) {
            int col = X ? j : t->off+k;
            const double *x = X ? X+(xtx_len)j*m :
                t->nn ? t->num[0]+first+(xtx_len)k*a->n : NULL;
            if (X && !z->scores) {
                double d = 0;
                for (int i = 0; i < m; i++) d += x[i]*(h[i]*x[i]);
                z->diagonal[col] += d;
                continue;
            }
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
        if (!t->count) continue;
        if (t->nf) {
            int k = group_index(t,r);
            if (k < 0 || k > t->count) return -1;
            if (!k) continue;
            cols[n] = t->off+k-1;
            values[n++] = t->nn ? t->num[0][r] : 1;
        } else {
            cols[n] = t->off;
            values[n++] = t->nn ? t->num[0][r] : 1;
            for (int k = 1; k < t->count; k++) {
                cols[n] = t->off+k;
                values[n++] = t->num[0][r+(xtx_len)k*a->n];
            }
        }
    }
    return n;
}

/* Reuse the active entries already gathered for the Hessian. No dense
   indicator columns or weighted copies of the response are needed. */
static void row_products(const plan *a, xtx_len r, int n, const double *v)
{
    const xtx_tile_products *u = a->extra->products;
    const int *cols = a->cols;
    for (int b = 0; b <= (u->w != NULL); b++) {
        const xtx_moments_block *t = b ? &u->weighted : &u->plain;
        double w = b ? u->w[r] : 1;
        if (t->xy) for (int l = 0; l < u->k; l++) {
            double y = w*u->y[(xtx_len)l*a->n+r];
            double *out = t->xy + (xtx_len)l*a->p;
            for (int j = 0; j < n; j++) out[cols[j]] += v[j]*y;
        }
        if (t->gram || t->diag) for (int j = 0; j < n; j++) {
            int c = cols[j];
            double z = w*v[j];
            if (t->diag) t->diag[c] += v[j]*z;
            if (t->gram) {
                double *out = t->gram + (xtx_len)c*a->p;
                for (int k = 0; k <= j; k++) out[cols[k]] += v[k]*z;
            }
        }
    }
}

/* Dense panels stay unmodified until the objective has used them.
   One scratch column suffices even with signed weights and multiple Y. */
static int panel_products(const plan *a, xtx_len first, int m, const double *X,
                          double *e)
{
    const xtx_tile_products *u = a->extra->products;
    int p = a->p;
    if (u->xb) memcpy(u->xb+first,e,m*sizeof(double));
    double *tmp = e + a->scratch + extra_h(a)*a->rows;
    for (int b = 0; b <= (u->w != NULL); b++) {
        const xtx_moments_block *t = b ? &u->weighted : &u->plain;
        const double *w = b ? u->w+first : NULL;
        if (t->yy || (X && t->xy)) for (int l = 0; l < u->k; l++) {
            const double *col = u->y+first+(xtx_len)l*a->n;
            if (w) {
                for (int i = 0; i < m; i++) tmp[i] = w[i]*col[i];
                col = tmp;
            }
            if (X && t->xy) xtx_dgemv("T",m,p,1,X,m,col,1,1,t->xy+(xtx_len)l*p,1);
            if (t->yy) xtx_dgemv("T",m,l+1,1,u->y+first,(int)a->n,col,1,1,t->yy+(xtx_len)l*u->k,1);
        }
        if (!X) continue;
        if (t->gram && !w) xtx_dsyrk("U","T",p,m,1,X,m,1,t->gram,p);
        if (t->diag || (t->gram && w)) for (int j = 0; j < p; j++) {
            const double *col = X+(xtx_len)j*m;
            if (t->diag) {
                double sum = 0;
                for (int i = 0; i < m; i++) sum += col[i]*(w ? w[i]*col[i] : col[i]);
                t->diag[j] += sum;
            } else {
                for (int i = 0; i < m; i++) tmp[i] = w[i]*col[i];
                xtx_dgemv("T",m,j+1,1,X,m,tmp,1,1,t->gram+(xtx_len)j*p,1);
            }
        }
    }
    /* indexed_info will consume these rows when computing a Hessian. */
    if (!X && !(a->indexed && a->order == 2) &&
        (u->plain.gram || u->plain.xy || u->plain.diag ||
         u->weighted.gram || u->weighted.xy || u->weighted.diag)) {
        for (int i = 0; i < m; i++) {
            int n = indexed_row(a,first+i,tmp);
            if (n < 0) return 0;
            row_products(a,first+i,n,tmp);
        }
    }
    return 1;
}

static double evaluate(const plan *a, xtx_len first, int m, double *e, double *g,
                       double *h, const double *X)
{
    const xtx_reductions *z = a->extra;
    if (z && z->products && !panel_products(a,first,m,X,e)) return NAN;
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

/* The only BLAS operands are private packed panels and the read-only
   coefficient vector. No n by p copy is required. */
static double numeric_tile(const plan *a, xtx_len first, int m, double *buf,
                           double *grad, double *H)
{
    int p = a->p;
    double *e = buf, *g = a->order ? e+m : NULL;
    double *h = H ? g+m : extra_h(a) ? e+(1+a->order)*m : NULL;
    double *X = e + (1+a->order+extra_h(a))*m;
    if (a->design) xtx_core_numeric_block(a->design,first,m,m,X);
    else for (int j = 0; j < p; j++)
        memcpy(X+(xtx_len)j*m, a->matrix+(xtx_len)j*a->n+first,m*sizeof(double));
    if (a->beta) xtx_dgemv("N",m,p,1,X,m,a->beta,1,0,e,1);
    double value = evaluate(a,first,m,e,g,h,X);
    if (!isfinite(value)) return value;
    if (g && a->beta) xtx_dgemv("T",m,p,1,X,m,g,1,1,grad,1);
    if (H) {
        int positive = 1;
        for (int i = 0; i < m; i++) if (h[i] < 0) { positive = 0; break; }
        if (positive) {
            for (int i = 0; i < m; i++) h[i] = sqrt(h[i]);
            for (int j = 0; j < p; j++) {
                double *col = X + (xtx_len)j*m;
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
    const xtx_reductions *z = a->extra;
    int compact = z && z->cross;
    double value = compact ? 0 : evaluate(a,first,m,e,g,h,NULL);
    if (!isfinite(value)) return value;
    const double *score = b ? g : compact && z->rhs ? z->rhs+first : NULL;
    const double *weight = compact ? z->weights+first : h;
    if (g) for (int i = 0; i < m; i++) {
        xtx_len r = first+i;
        int k = group_index(f,r);
        if (k < 0 || k >= a->groups) return NAN;
        double *u = mom + 5*(xtx_len)k;
        if (score) u[0] += score[i];
        if (weight) u[2] += weight[i];
        if (a->slope) {
            double x = a->slope[r];
            if (score) u[1] += x*score[i];
            if (weight) { u[3] += x*weight[i]; u[4] += x*(x*weight[i]); }
        }
    }
    return value;
}

static void expand(const plan *a, const double *mom, double *grad, double *H)
{
    const xtx_reductions *z = a->extra;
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
            if (z && z->cross) {
                z->diagonal[ix[j]] += mom[2+2*(j%d)];
                z->cross[ix[j]] += mom[3];
            }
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
        if (!t->count) continue;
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
            if (!grad && a->level) {
                const double *v = a->level[j];
                const int *code = t->code[0]+first;
                unsigned lo = (unsigned) (1 - t->adj[0]), top = (unsigned) t->nrc[0], bad = 0;
                double odd = 0;
                if (x) for (int r = 0; r < m; r++) {
                    unsigned l = (unsigned) code[r] - lo, out = l >= top;
                    bad |= out;
                    odd += x[r]*0.0;
                    e[r] += x[r]*v[out ? 0 : l];
                } else for (int r = 0; r < m; r++) {
                    unsigned l = (unsigned) code[r] - lo, out = l >= top;
                    bad |= out;
                    e[r] += v[out ? 0 : l];
                }
                if (bad || odd != 0) return 0;
                continue;
            }
            for (int r = 0; r < m; r++) {
                int k = group_index(t,first+r);
                if (k < 0 || (x && !isfinite(x[r]))) return 0;
                if (k) {
                    int col = t->off+k-1;
                    if (grad) grad[col] += x ? e[r]*x[r] : e[r];
                    else e[r] += x ? x[r]*a->beta[col] : a->beta[col];
                }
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
        if (a->extra && a->extra->products)
            row_products(a,r,n,values);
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
            for (int k = 0; k < j; k++) out[cols[k]] += values[k]*w;
            out[c] += values[j]*w;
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
} worker;

typedef struct { const plan *a; worker *w; } job;
static void run(void *ctx, int t, xtx_len first, xtx_len end, int initial, int last)
{
    job *J = ctx;
    const plan *a = J->a;
    worker *w = J->w+t;
    plan local;
    if (w->cols || a->pass) {
        local = *a;
        local.cols = w->cols;
        local.worker = t;
        a = &local;
    }
    if (initial) w->value = 0;
    if (initial && a->pass) xtx_row_pass_clear(a->pass,t);
    if (initial && a->gram) xtx_gram_sum_rows(a->gram,t,first,first,NULL,1);
    for (xtx_len i = first; i < end; i += a->rows) {
        int m = end-i < a->rows ? (int)(end-i) : a->rows;
        w->value += a->pass ? structured_tile(a,i,m,w->buf) :
                    a->indexed ? indexed_tile(a,i,m,w->buf,w->grad,w->H) :
                    a->group ? group_tile(a,i,m,w->buf,w->mom)
                        : numeric_tile(a,i,m,w->buf,w->grad,w->H);
    }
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
    int by_row = !z || !(z->transpose || z->scores || z->diagonal || z->cross || z->products);
    if (z) {
        /* Extra accumulators are shared. Do not replicate potentially
           large groups x columns matrices per worker. */
        if (!by_row) threads = 1;
        if (z->slope && !tiles->order) xtx_error("the derivative needs an order");
        if (z->cross) {
            if (beta || !tiles->group || tiles->order != 1 || !z->diagonal ||
                !z->weights || z->nrhs > 1 || z->scores) xtx_error("invalid block moments");
            xtx_zero(z->cross,tiles->p);
        }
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
            if (z->scores || z->nrhs > 1) a.fused = z;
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
            if (!t->nf || !t->count) continue;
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
    const xtx_tile_products *products = z ? z->products : NULL;
    if (products) {
        if (!row_scratch && (a.indexed || a.group)) { row_scratch = 1; size += p; }
        if (products->w && size < a.scratch + (1+extra_h(&a))*a.rows)
            size = a.scratch + (1+extra_h(&a))*a.rows;
    }
    xtx_len ng = order && !a.pass ? p : 0, nh = order == 2 && !a.pass ? p*p : 0;
    xtx_len nm = a.group && order ? (xtx_len)5*a.groups : 0;
    double work = a.group || a.indexed || a.pass ? 32 : p + ng + nh, acc = (double)(a.group ? nm : ng+nh), more = 0;
    if (a.pass) work += xtx_row_pass_work(a.pass,&acc);
    if (a.gram) work += xtx_gram_sum_work(a.gram,&more);
    work *= a.n;
    int T = xtx_reduce_threads(threads,a.n,work,acc+more);
    T = xtx_worker_count(T,xtx_block_count(a.n,a.rows));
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
    }
    if (a.pass) xtx_row_pass_begin(a.pass,T);
    if (a.gram) xtx_gram_sum_begin(a.gram,T);
    job J = {&a,w};
    xtx_reduce_batches(a.n,T,a.rows,a.rows,work/a.n,run,&J);
    if (G) xtx_combine(G,T,ng);
    if (B) xtx_combine(B,T,nh);
    if (B) mirror_upper(H,p);
    if (a.pass && g) xtx_row_pass_end(a.pass,g);
    if (a.gram) xtx_gram_sum_end(a.gram,H);
    if (products) {
        mirror_upper(products->plain.gram,p);
        mirror_upper(products->weighted.gram,p);
        mirror_upper(products->plain.yy,products->k);
        mirror_upper(products->weighted.yy,products->k);
    }
    if (M) {
        xtx_combine(M,T,nm);
        expand(&a,M[0],g,H);
        if (z && z->cross && z->transpose) memcpy(z->transpose,g,p*sizeof(double));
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
        if (S) xtx_core_numeric_block(S,i,m,m,X);
        else for (int j=0; j<p; j++)
            memcpy(X+(xtx_len)j*m,matrix+(xtx_len)j*n+i,m*sizeof(double));
        xtx_dgemm("N","N",m,nrhs,p,1,X,m,beta,p,0,Y,m);
        if (w) for (int j=0; j<nrhs; j++)
            for (int r=0; r<m; r++) Y[(xtx_len)j*m+r] *= w[i+r];
        xtx_dgemm("T","N",p,nrhs,m,1,X,m,Y,m,i ? 1 : 0,out,p);
    }
    return 1;
}

/* LOSS_ROWS rows at a time, a loop for each step: next to a call of exp()
   nothing stays in registers, and the sum in long double would go through
   memory at every row. The link of a zero-weight row is not evaluated (in
   particular exp on a large offset), and the row adds nothing. */
#define LOSS_ROWS 256
double xtx_rows_loss(const xtx_loss *loss, xtx_len first, xtx_len n,
                      const double *eta, double *g, double *h)
{
    int kind = loss->kind;
    double delta = loss->delta, t[LOSS_ROWS], v[LOSS_ROWS], d1[LOSS_ROWS], d2[LOSS_ROWS];
    long double value = 0.0;
    for (xtx_len start = 0; start < n; start += LOSS_ROWS) {
        int m = n-start < LOSS_ROWS ? (int)(n-start) : LOSS_ROWS;
        const double *y = loss->y+first+start, *w = loss->w ? loss->w+first+start : NULL;
        const double *e = eta+start;
        if (kind == XTX_POISSON)
            for (int i = 0; i < m; i++) t[i] = w && w[i] == 0.0 ? 1.0 : exp(e[i]);
        if (kind == XTX_LOGIT) {
            for (int i = 0; i < m; i++) t[i] = w && w[i] == 0.0 ? 1.0 : exp(-fabs(e[i]));
            for (int i = 0; i < m; i++) v[i] = log1p(t[i]);
        }
        if (kind == XTX_GAUSSIAN) for (int i = 0; i < m; i++) {
            double r = e[i]-y[i];
            v[i] = 0.5*r*r;
            d1[i] = r;
            d2[i] = 1.0;
        } else if (kind == XTX_LOGIT) for (int i = 0; i < m; i++) {
            double inv = 1.0/(1.0+t[i]), p = t[i]*inv;
            v[i] += e[i] >= 0 ? (1.0-y[i])*e[i] : -y[i]*e[i];
            d1[i] = e[i] >= 0 ? (1.0-y[i])-p : p-y[i];
            d2[i] = p*inv;
        } else if (kind == XTX_POISSON) for (int i = 0; i < m; i++) {
            v[i] = t[i]-y[i]*e[i];
            d1[i] = t[i]-y[i];
            d2[i] = t[i];
        } else for (int i = 0; i < m; i++) {
            double r = e[i]-y[i], a = fabs(r), b = a < delta ? a : delta;
            v[i] = b*(a-0.5*b);
            d1[i] = copysign(b,r);
            d2[i] = a < delta ? 1.0 : 0.0;
        }
        if (w) for (int i = 0; i < m; i++) {
            int skip = w[i] == 0.0;
            v[i] = skip ? 0.0 : w[i]*v[i];
            d1[i] = skip ? 0.0 : w[i]*d1[i];
            d2[i] = skip ? 0.0 : w[i]*d2[i];
        }
        /* (two rows per addition to the sum) */
        for (int i = 0; i+1 < m; i += 2) value += (long double)v[i]+v[i+1];
        if (m & 1) value += v[m-1];
        if (g) memcpy(g+start,d1,m*sizeof(double));
        if (h) memcpy(h+start,d2,m*sizeof(double));
    }
    return (double)value;
}

double xtx_tile_loss(const void *context, xtx_len first, int n,
                           const double *eta, const double *q, double *g, double *h)
{
    const xtx_loss *loss = context;
    if (first+n > loss->n) return NAN;
    if (!xtx_core_all_finite(eta,n)) return NAN;
    return xtx_rows_loss(loss,first,n,eta,g,h);
}
