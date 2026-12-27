/* Tiled additive objectives. Layout and storage are resolved on the R
   thread. The numeric and grouped kernels share the same row callback. */
#include <R.h>
#include <Rversion.h>
#include <Rinternals.h>
#include <R_ext/Utils.h>
#include <string.h>
#include <math.h>
#include "xtx.h"
#include "structured.h"
#include "../inst/include/xtx_tiles.h"

static SEXP field(SEXP x, const char *name)
{
    SEXP names = getAttrib(x, R_NamesSymbol);
    for (int i = 0; i < length(names); i++)
        if (!strcmp(CHAR(STRING_ELT(names,i)), name)) return VECTOR_ELT(x,i);
    return R_NilValue;
}

/* Only native evaluations use this cache. An R callback can reenter
   the same plan, so it always gets call-local buffers. A weak reference
   keyed by the plan environment keeps scratch out of serialized plans. */
typedef struct { SEXP env; int *np; } panel_cache;

static double *panel_buffer(void *owner, xtx_len n)
{
    panel_cache *cache = owner;
    SEXP env = cache->env, key = install("panel");
#if R_VERSION >= R_Version(4, 5, 0)
    SEXP ref = R_getVarEx(key,env,FALSE,R_NilValue);
#else
    SEXP ref = findVarInFrame(env,key);
#endif
    SEXP buf = TYPEOF(ref) == WEAKREFSXP && R_WeakRefKey(ref) == env
        ? R_WeakRefValue(ref) : R_NilValue;
    if (!isReal(buf) || XLENGTH(buf) < n) {
        buf = PROTECT(allocVector(REALSXP,n));
        SEXP fresh = PROTECT(R_MakeWeakRef(env,buf,R_NilValue,FALSE));
        defineVar(key,fresh,env);
        UNPROTECT(1);
    } else PROTECT(buf);
    (*cache->np)++;
    return REAL(buf);
}

/* Allocate only the requested algebraic blocks. These live alongside
   the existing loss outputs and are filled by the same tile traversal. */
static SEXP product_buffers(SEXP request, int n, int p, int projected, xtx_tile_products *u)
{
    SEXP y = field(request,"y"), w = field(request,"w"), names = field(request,"outputs");
    if (!isNull(y)) {
        if (!isReal(y) || !isMatrix(y) || nrows(y)!=n || ncols(y)<1) error("Invalid y");
        u->k = ncols(y);
        u->y = REAL_RO(y);
    }
    if (!isNull(w)) {
        if (!isReal(w) || XLENGTH(w)!=n) error("Invalid w");
        u->w = REAL_RO(w);
    }
    if (!isString(names)) error("Invalid product names");
    SEXP ans = PROTECT(allocVector(VECSXP,length(names)));
    setAttrib(ans,R_NamesSymbol,names);
    for (int i = 0; i < length(names); i++) {
        const char *name = CHAR(STRING_ELT(names,i));
        int weighted = strchr(name,'w') != NULL;
        if (weighted && !u->w) error("Missing w");
        xtx_moments_block *b = weighted ? &u->weighted : &u->plain;
        double **ptr;
        int nr = p, nc = 0;
        if (!strcmp(name,"xb") && projected) { ptr = &u->xb; nr = n; }
        else if (!strcmp(name,"xtx") || !strcmp(name,"xtwx")) { ptr = &b->gram; nc = p; }
        else if (!strcmp(name,"diag_xtx") || !strcmp(name,"diag_xtwx")) ptr = &b->diag;
        else if (u->y && (!strcmp(name,"xty") || !strcmp(name,"xtwy"))) { ptr = &b->xy; nc = u->k; }
        else if (u->y && (!strcmp(name,"yty") || !strcmp(name,"ytwy"))) { ptr = &b->yy; nr = nc = u->k; }
        else error("Invalid product request");
        SEXP buf = nc ? allocMatrix(REALSXP,nr,nc) : allocVector(REALSXP,nr);
        SET_VECTOR_ELT(ans,i,buf);
        *ptr = REAL(buf);
        if (ptr != &u->xb) xtx_zero(*ptr,XLENGTH(buf));
    }
    UNPROTECT(1);
    return ans;
}

static SEXP tile_call(SEXP x, SEXP beta, SEXP offset, int order, int predictors,
                      int threads, xtx_tile_fn fn, const void *context,
                      int diagonal, int curvature, SEXP by, int groups,
                      SEXP rhs, SEXP weights, SEXP V, int keep_q, SEXP request)
{
    int objective = !isNull(beta);
    struct { int n, p; const double *matrix; } a = {0};
    const sctx *design = NULL;
    sctx s;
    int np = 0;
    panel_cache cache = {R_NilValue,&np};
    if (isNewList(x) && inherits(x,"xtx_execution")) {
        cache.env = field(x,"cells");
        x = field(x,"x");
    }
    if (isMatrix(x) && isReal(x)) {
        a.n = nrows(x);
        a.p = ncols(x);
        a.matrix = REAL_RO(x);
    } else if (isNewList(x) && inherits(x,"xtx_matrix") && isNull(field(x,"design"))) {
        SEXP setup = field(x,"setup"), vars = field(x,"vars");
        if (isNull(setup) || !length(vars)) return R_NilValue;
        /* Skip general interactions before constructing the term context.
           They may exceed the component limit of the structured kernels. */
        SEXP factors = VECTOR_ELT(setup,XTX_SETUP_FACTORS);
        if (isMatrix(factors)) {
            const int *codes = INTEGER_RO(factors);
            int nv = nrows(factors);
            for (int j = 0; j < ncols(factors); j++) {
                int components = 0;
                for (int i = 0; i < nv; i++)
                    if (codes[(R_xlen_t)j*nv+i] && ++components > 2) return R_NilValue;
            }
        }
        PROTECT(build_sctx(&s,setup,vars)); np++;
        a.n = s.n; a.p = s.p;
        design = &s;
    } else return R_NilValue;
    if (!a.n || !a.p) { UNPROTECT(np); return R_NilValue; }
    if (order < 0 || order > 2 || (objective && (!isReal(beta) || XLENGTH(beta)!=a.p)) ||
        (!isNull(offset) && (!isReal(offset) || XLENGTH(offset)!=a.n)))
        error("Invalid tile arguments");
    xtx_tiles *tiles = xtx_tiles_new(design,a.matrix,a.n,a.p,order);
    if (!tiles) { UNPROTECT(np); return R_NilValue; }

    if ((keep_q || !isNull(V)) &&
        (!isReal(V) || !isMatrix(V) || nrows(V)!=a.p || ncols(V)!=a.p))
        error("Invalid quadratic form");
    xtx_reductions z = {0};
    if (!isNull(by)) {
        if (!isInteger(by) || XLENGTH(by)!=a.n || groups < 1 || groups > a.n ||
            (objective ? !order : isNull(rhs))) error("Invalid groups");
        z.by = INTEGER_RO(by);
        z.groups = groups;
        for (int i = 0; i < a.n; i++)
            if (z.by[i]<1 || z.by[i]>groups) error("Invalid group index");
    }
    if (!isNull(rhs)) {
        if (!isReal(rhs) || (isMatrix(rhs) ? nrows(rhs)!=a.n || ncols(rhs)<1 : XLENGTH(rhs)!=a.n))
            error("Invalid right hand sides");
        z.rhs = REAL_RO(rhs);
        z.nrhs = isMatrix(rhs) ? ncols(rhs) : 1;
    }
    if (!objective && (order || diagonal)) {
        if (!isReal(weights) || XLENGTH(weights)!=a.n) error("Invalid weights");
        z.weights = REAL_RO(weights);
    }
    /* With one or no right hand side, the existing grouped moment
       kernel supplies the whole compact operator from a single scan. */
    int compact = !objective && !order && diagonal && !z.by && z.nrhs <= 1 && xtx_tiles_grouped(tiles);
    if (compact) {
        order = 1;
        tiles = xtx_tiles_new(design,a.matrix,a.n,a.p,order);
    }
    R_xlen_t ng = order ? a.p : 0, nh = order == 2 ? (R_xlen_t)a.p*a.p : 0;
    const char *labels[12] = {"value"};
    int next = 1;
    if (ng) labels[next++] = "gradient";
    if (nh) labels[next++] = "info";
    if (predictors) labels[next++] = "eta";
    if (diagonal) labels[next++] = "diagonal";
    if (curvature) labels[next++] = "curvature";
    if (z.by) labels[next++] = "scores";
    if (z.rhs) labels[next++] = "transpose";
    if (compact) labels[next++] = "cross";
    if (keep_q) labels[next++] = "quadratic";
    if (!isNull(request)) labels[next++] = "products";
    labels[next] = "";
    SEXP out = PROTECT(Rf_mkNamed(VECSXP,labels)); np++;
    next = 1;
    double *g = ng ? REAL(SET_VECTOR_ELT(out,next++,allocVector(REALSXP,ng))) : NULL;
    double *H = nh ? REAL(SET_VECTOR_ELT(out,next++,allocMatrix(REALSXP,a.p,a.p))) : NULL;
    double *eta = NULL;
    if (predictors) eta = REAL(SET_VECTOR_ELT(out,next++,allocVector(REALSXP,a.n)));
    if (diagonal) z.diagonal = REAL(SET_VECTOR_ELT(out,next++,allocVector(REALSXP,a.p)));
    if (curvature) z.curvature = REAL(SET_VECTOR_ELT(out,next++,allocVector(REALSXP,a.n)));
    if (z.by) z.scores = REAL(SET_VECTOR_ELT(out,next++,allocMatrix(REALSXP,groups,a.p)));
    if (z.rhs) z.transpose = REAL(SET_VECTOR_ELT(out,next++,allocMatrix(REALSXP,a.p,z.nrhs)));
    if (compact) z.cross = REAL(SET_VECTOR_ELT(out,next++,allocVector(REALSXP,a.p)));
    if (!isNull(V)) {
        double *q = keep_q ? REAL(SET_VECTOR_ELT(out,next++,allocVector(REALSXP,a.n))) : NULL;
        xtx_tiles_quadratic(tiles,REAL_RO(V),q);
    }
    xtx_tile_products u = {0};
    if (!isNull(request)) {
        SET_VECTOR_ELT(out,next++,product_buffers(request,a.n,a.p,objective,&u));
        z.products = &u;
    }
    if (isEnvironment(cache.env)) xtx_tiles_workspace(tiles,panel_buffer,&cache);
    double value = xtx_tiles_collect(tiles,objective ? REAL_RO(beta) : NULL,
        isNull(offset) ? NULL : REAL_RO(offset),threads,fn,context,eta,g,H,
        diagonal || curvature || z.by || z.products || !objective ? &z : NULL);
    SET_VECTOR_ELT(out,0,ScalarReal(value));
    UNPROTECT(np);
    return out;
}

SEXP xtx_eval_v4(SEXP x, SEXP beta, SEXP offset, int order, int predictors,
                 int threads, xtx_tile_fn fn, const void *context,
                 int diagonal, int curvature, SEXP by, int groups, SEXP V, int keep_q)
{
    if (!fn) error("Missing tile callback");
    if (!threads) {
        SEXP name = PROTECT(mkString("XtX"));
        SEXP ns = PROTECT(R_FindNamespace(name));
        SEXP call = PROTECT(lang1(install("design_threads")));
        threads = asInteger(eval(call, ns));
        UNPROTECT(3);
    }
    return tile_call(x,beta,offset,order,predictors,threads,fn,context,
                     diagonal,curvature,by,groups,R_NilValue,R_NilValue,V,keep_q,R_NilValue);
}

SEXP xtx_products(SEXP x, SEXP rhs, SEXP weights, SEXP info, SEXP diagonal,
                  SEXP by, SEXP groups)
{
    return tile_call(x,R_NilValue,R_NilValue,asLogical(info) ? 2 : 0,0,1,NULL,NULL,
                     asLogical(diagonal),0,by,asInteger(groups),rhs,weights,R_NilValue,0,R_NilValue);
}

/* R callbacks always run serially. Validation and coercion are shared
   with the R fallback for other design layouts. */
static double r_quad(const void *context, R_xlen_t first, int m, const double *eta, const double *q,
                     double *g, double *h)
{
    SEXP e = PROTECT(allocVector(REALSXP,m));
    memcpy(REAL(e),eta,m*sizeof(double));
    SEXP start = PROTECT(ScalarInteger((int)first+1));
    SEXP quad = PROTECT(q ? allocVector(REALSXP,m) : R_NilValue);
    if (q) memcpy(REAL(quad),q,m*sizeof(double));
    SEXP call = PROTECT(lang4((SEXP)context,e,start,quad));
    SEXP ans = PROTECT(eval(call,R_BaseEnv));
    if (TYPEOF(ans)!=VECSXP || XLENGTH(ans)!=3 ||
        (g && (!isReal(VECTOR_ELT(ans,1)) || XLENGTH(VECTOR_ELT(ans,1))!=m)) ||
        (h && (!isReal(VECTOR_ELT(ans,2)) || XLENGTH(VECTOR_ELT(ans,2))!=m)))
        error("Invalid tile result");
    double value = asReal(VECTOR_ELT(ans,0));
    if (g) memcpy(g,REAL_RO(VECTOR_ELT(ans,1)),m*sizeof(double));
    if (h) memcpy(h,REAL_RO(VECTOR_ELT(ans,2)),m*sizeof(double));
    UNPROTECT(5);
    return value;
}

SEXP xtx_eval_mult(SEXP x, SEXP v, SEXP w, SEXP threads)
{
    if (!isMatrix(x) || !isReal(x)) return R_NilValue;
    if (!isNull(w) && XLENGTH(w) != nrows(x)) error("Invalid weight length");
    if (isMatrix(v)) {
        if (!isReal(v) || nrows(v)!=ncols(x) || ncols(v)<1) error("Invalid directions");
        SEXP z = PROTECT(allocMatrix(REALSXP,ncols(x),ncols(v)));
        int ok = xtx_tiles_many(NULL,REAL_RO(x),nrows(x),ncols(x),REAL_RO(v),
                                isNull(w) ? NULL : REAL_RO(w),ncols(v),REAL(z));
        UNPROTECT(1);
        return ok ? z : R_NilValue;
    }
    SEXP out = PROTECT(xtx_eval_v4(x,v,R_NilValue,1,0,asInteger(threads),xtx_tile_weighted,
                                   isNull(w) ? NULL : REAL_RO(w),0,0,R_NilValue,0,R_NilValue,0));
    SEXP result = isNull(out) || !R_FINITE(asReal(VECTOR_ELT(out,0))) ? R_NilValue : VECTOR_ELT(out,1);
    UNPROTECT(1);
    return result;
}

/* Loss, score and curvature with respect to eta, in one pass. The order
   of the four cases matches row_kernel(). Zero-weight rows are skipped
   before evaluating the link (in particular exp on a large offset). */
typedef struct {
    const double *y, *w;
    R_xlen_t n;
    int kind;
    double delta;
} xtx_loss;

/* Shared by the vector objective and the native XtX row callback. */
static double xtx_rows_loss(const xtx_loss *loss, R_xlen_t first, R_xlen_t n,
                      const double *eta, double *g, double *h)
{
    const double *y = loss->y + first, *w = loss->w ? loss->w + first : NULL;
    int kind = loss->kind;
    double delta = loss->delta;
    long double value = 0.0;
    for (R_xlen_t i = 0; i < n; i++) {
        double weight = w ? w[i] : 1.0;
        if (weight == 0.0) {
            if (g) g[i] = 0.0;
            if (h) h[i] = 0.0;
            continue;
        }
        double e = eta[i], r = e - y[i];
        if (kind == 1) {
            value += weight * (0.5 * r * r);
            if (g) g[i] = weight * r;
            if (h) h[i] = weight;
        } else if (kind == 2) {
            double t = exp(-fabs(e)), inv = 1.0 / (1.0 + t);
            value += weight * ((e >= 0 ? (1.0 - y[i]) * e : -y[i] * e) + log1p(t));
            if (g) g[i] = weight * (e >= 0 ? (1.0 - y[i]) - t * inv : t * inv - y[i]);
            if (h) h[i] = weight * t * inv * inv;
        } else if (kind == 3) {
            double mu = exp(e);
            value += weight * (mu - y[i] * e);
            if (g) g[i] = weight * (mu - y[i]);
            if (h) h[i] = weight * mu;
        } else {
            double a = fabs(r), b = fmin(a, delta);
            value += weight * (b * (a - 0.5 * b));
            if (g) g[i] = weight * copysign(b, r);
            if (h) h[i] = a < delta ? weight : 0.0;
        }
    }
    return (double)value;
}

static double xtx_tile_loss(const void *context, R_xlen_t first, int n,
                           const double *eta, const double *q, double *g, double *h)
{
    const xtx_loss *loss = context;
    if (first+n > loss->n) return NAN;
    for (int i = 0; i < n; i++) if (!isfinite(eta[i])) return NAN;
    return xtx_rows_loss(loss,first,n,eta,g,h);
}


/* The R closure owns the validated response and weights. Resolve
   pointers on the main thread before any worker runs. */
static xtx_loss bound_loss(SEXP spec)
{
    if (TYPEOF(spec) != VECSXP || XLENGTH(spec) != 4) error("Invalid row kernel");
    SEXP y = VECTOR_ELT(spec,1), w = VECTOR_ELT(spec,2);
    int kind = asInteger(VECTOR_ELT(spec,0));
    if (!isReal(y) || (!isNull(w) && (!isReal(w) || XLENGTH(w)!=XLENGTH(y))) || kind<1 || kind>4)
        error("Invalid row kernel arguments");
    xtx_loss loss = {REAL_RO(y),isNull(w) ? NULL : REAL_RO(w),XLENGTH(y),kind,asReal(VECTOR_ELT(spec,3))};
    return loss;
}

SEXP xtx_row_eval(SEXP spec, SEXP eta)
{
    xtx_loss loss = bound_loss(spec);
    R_xlen_t n = loss.n;
    if (!isReal(eta) || XLENGTH(eta)!=n) error("Expected one predictor per response");
    const char *names[] = {"value", "gradient", "hessian", ""};
    SEXP out = PROTECT(Rf_mkNamed(VECSXP,names));
    double *g = REAL(SET_VECTOR_ELT(out,1,allocVector(REALSXP,n)));
    double *h = REAL(SET_VECTOR_ELT(out,2,allocVector(REALSXP,n)));
    double value = xtx_rows_loss(&loss,0,n,REAL_RO(eta),g,h);
    SET_VECTOR_ELT(out,0,ScalarReal(value));
    UNPROTECT(1);
    return out;
}

SEXP xtx_eval_r(SEXP x, SEXP beta, SEXP offset, SEXP order, SEXP predictors, SEXP fun,
                SEXP diagonal, SEXP curvature, SEXP by, SEXP groups, SEXP V, SEXP keep_q,
                SEXP request, SEXP threads)
{
    xtx_loss loss;
    xtx_tile_fn fn = NULL;
    const void *context = NULL;
    int workers = isNull(fun) ? asInteger(threads) : 1;
    if (isFunction(fun)) {
        fn = r_quad;
        context = fun;
    } else if (!isNull(fun)) {
        loss = bound_loss(fun);
        fn = xtx_tile_loss;
        context = &loss;
        workers = asInteger(threads);
    }
    if (fn && isNull(beta)) error("Missing coefficients");
    return tile_call(x,beta,offset,asInteger(order),asLogical(predictors),workers,fn,context,
                     asLogical(diagonal),asLogical(curvature),by,asInteger(groups),
                     R_NilValue,R_NilValue,V,asLogical(keep_q),request);
}
