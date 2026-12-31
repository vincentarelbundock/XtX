/* Tiled additive objectives. Layout and storage are resolved on the R
   thread. The numeric and grouped kernels share the same row callback. */
#include <R.h>
#include <Rversion.h>
#include <Rinternals.h>
#include <R_ext/Utils.h>
#include <string.h>
#include <math.h>
#include <limits.h>
#include "xtx.h"
#include "structured.h"
#include "../inst/include/xtx_tiles.h"

/* A weak reference keeps scratch out of serialized plans. */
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

static int namespace_int(const char *fun, SEXP x)
{
    SEXP name = PROTECT(mkString("XtX"));
    SEXP ns = PROTECT(R_FindNamespace(name));
    SEXP call = PROTECT(x ? lang2(install(fun),x) : lang1(install(fun)));
    int ans = asInteger(eval(call, ns));
    UNPROTECT(3);
    return ans;
}

/* The protected field owns ordinary R storage. Only this constructor
   gives a snapshot the private address, and no data pointer escapes. */
static char dense_marker;

static int dense_shape(SEXP x)
{
    return isMatrix(x) && !isObject(x) && nrows(x) > 0 && ncols(x) > 0 &&
        XLENGTH(x) == (R_xlen_t)nrows(x) * ncols(x);
}

SEXP xtx_dense_snapshot(SEXP x)
{
    if ((!isReal(x) && !isInteger(x) && !isLogical(x)) || !dense_shape(x))
        error("Expected a plain numeric matrix with at least one row and one column.");
    SEXP copy = PROTECT(allocMatrix(REALSXP,nrows(x),ncols(x)));
    R_xlen_t len = XLENGTH(x);
    double *dst = REAL(copy);
    if (isReal(x)) {
        memcpy(dst,REAL_RO(x),(size_t)len * sizeof(double));
    } else {
        const int *src = isLogical(x) ? LOGICAL_RO(x) : INTEGER_RO(x);
        for (R_xlen_t i = 0; i < len; i++)
            dst[i] = src[i] == NA_INTEGER ? NA_REAL : (double)src[i];
    }
    if (!xtx_core_safe_product(dst,len))
        error("Non-finite design entries or unsupported product range.");
    SEXP owner = R_MakeExternalPtr(&dense_marker,install("xtx_dense_snapshot"),copy);
    UNPROTECT(1);
    return owner;
}

/* Resolve storage on the R thread. Keep the converted variables of
   each term context protected until all reductions have finished. */
enum tile_mode { TILE_PRODUCTS, TILE_CALLBACK, TILE_ROWS };
static int tile_design(SEXP x, enum tile_mode mode, xtx_row_design *d, sctx *s, int *np)
{
    *d = (xtx_row_design){.order = XTX_ROWS_SEQUENTIAL};
    if (mode == TILE_ROWS && TYPEOF(x) == EXTPTRSXP) {
        /* Serialization drops the address. A restored payload is usable,
           but must pass the same checks as any borrowed matrix. */
        void *addr = R_ExternalPtrAddr(x);
        SEXP payload = R_ExternalPtrProtected(x);
        if (R_ExternalPtrTag(x) != install("xtx_dense_snapshot") ||
            (addr && addr != &dense_marker) || !isReal(payload) || !dense_shape(payload))
            error("Invalid dense snapshot. Prepare the function again.");
        d->validated = addr == &dense_marker;
        x = payload;
    }
    if (isNewList(x) && inherits(x,"xtx_matrix")) {
        SEXP dense = xtx_field(x,"dense");
        if (isReal(dense) && isMatrix(dense)) x = dense;
    }
    if (isMatrix(x) && isReal(x)) {
        d->n = nrows(x);
        d->p = ncols(x);
        d->matrix = REAL_RO(x);
    } else if (isNewList(x) && inherits(x,"xtx_matrix") && isNull(xtx_field(x,"design"))) {
        SEXP setup = xtx_field(x,"setup");
        if (isNull(setup) || !length(xtx_field(x,"vars"))) return 0;
        d->validated = mode != TILE_PRODUCTS && namespace_int("xtx_struct_ok",x) == 1;
        if (mode == TILE_ROWS && !d->validated) return 0;
        /* Skip general interactions before constructing the term context.
           They may exceed the component limit of the structured kernels. */
        SEXP factors = VECTOR_ELT(setup,XTX_SETUP_FACTORS);
        if (!d->validated && isMatrix(factors)) {
            const int *codes = INTEGER_RO(factors);
            int nv = nrows(factors);
            for (int j = 0; j < ncols(factors); j++) {
                int components = 0;
                for (int i = 0; i < nv; i++)
                    if (codes[(R_xlen_t)j*nv+i] && ++components > 2) return 0;
            }
        }
        PROTECT(build_sctx(s,x)); (*np)++;
        d->n = s->n; d->p = s->p;
        d->S = s;
    } else return 0;
    return d->n > 0 && d->p > 0;
}

static SEXP tile_call(SEXP x, SEXP beta, SEXP offset, int order, int predictors,
                      int threads, xtx_tile_fn fn, const void *context,
                      int diagonal, int curvature, SEXP by, int groups,
                      SEXP rhs, SEXP weights, SEXP V, int keep_q)
{
    int objective = !isNull(beta), np = 0;
    panel_cache cache = {R_NilValue,&np};
    if (isNewList(x) && inherits(x,"xtx_matrix")) cache.env = xtx_field(x,"cache");
    xtx_row_design a;
    sctx s;
    if (!tile_design(x,fn ? TILE_CALLBACK : TILE_PRODUCTS,&a,&s,&np)) {
        UNPROTECT(np);
        return R_NilValue;
    }
    if (order < 0 || order > 2 || (!isNull(beta) && (!isReal(beta) || XLENGTH(beta)!=a.p)) ||
        (!isNull(offset) && (!isReal(offset) || XLENGTH(offset)!=a.n)))
        error("Invalid tile arguments");
    xtx_tiles *tiles = xtx_tiles_new(a.S,a.matrix,a.n,a.p,order,a.validated);
    if (!tiles || (xtx_tiles_general(tiles) &&
                   (diagonal || !isNull(by) || !isNull(rhs) || !isNull(V)))) {
        UNPROTECT(np);
        return R_NilValue;
    }

    if (isEnvironment(cache.env)) xtx_tiles_workspace(tiles,panel_buffer,&cache);
    const double *b = isNull(beta) ? NULL : REAL_RO(beta);
    if ((keep_q || !isNull(V)) &&
        (!isReal(V) || !isMatrix(V) || nrows(V)!=a.p || ncols(V)!=a.p))
        error("Invalid quadratic form");
    xtx_reductions z = {0};
    if (!isNull(by)) {
        if (!isInteger(by) || XLENGTH(by)!=a.n || groups < 1 || groups > a.n ||
            !objective || !order) error("Invalid groups");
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
    R_xlen_t ng = order ? a.p : 0, nh = order == 2 ? (R_xlen_t)a.p*a.p : 0;
    const char *labels[10] = {"value"};
    int next = 1;
    if (ng) labels[next++] = "gradient";
    if (nh) labels[next++] = "info";
    if (predictors) labels[next++] = "eta";
    if (diagonal) labels[next++] = "diagonal";
    if (curvature) labels[next++] = "curvature";
    if (z.by) labels[next++] = "scores";
    if (z.rhs) labels[next++] = "transpose";
    if (keep_q) labels[next++] = "quadratic";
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
    if (!isNull(V)) {
        double *q = keep_q ? REAL(SET_VECTOR_ELT(out,next++,allocVector(REALSXP,a.n))) : NULL;
        xtx_tiles_quadratic(tiles,REAL_RO(V),q);
    }
    double value = xtx_tiles_collect(tiles,b,
        isNull(offset) ? NULL : REAL_RO(offset),threads,fn,context,eta,g,H,
        diagonal || curvature || z.by || !objective ? &z : NULL);
    SET_VECTOR_ELT(out,0,ScalarReal(value));
    UNPROTECT(np);
    return out;
}

SEXP xtx_eval_v4(SEXP x, SEXP beta, SEXP offset, int order, int predictors,
                 int threads, xtx_tile_fn fn, const void *context,
                 int diagonal, int curvature, SEXP by, int groups, SEXP V, int keep_q)
{
    if (!fn) error("Missing tile callback");
    if (!threads) threads = namespace_int("design_threads",NULL);
    return tile_call(x,beta,offset,order,predictors,threads,fn,context,
                     diagonal,curvature,by,groups,R_NilValue,R_NilValue,V,keep_q);
}

SEXP xtx_products(SEXP x, SEXP rhs, SEXP weights, SEXP info, SEXP diagonal)
{
    return tile_call(x,R_NilValue,R_NilValue,asLogical(info) ? 2 : 0,0,1,NULL,NULL,
                     asLogical(diagonal),0,R_NilValue,0,rhs,weights,R_NilValue,0);
}

/* Copy numeric payloads into ordinary storage. An ALTREP duplicate can
   share mutable external backing. The setup contains one nested list per
   contrast set. The kernels need only names, dimensions and index maps. */
static SEXP snapshot_value(SEXP x, int depth)
{
    int type = TYPEOF(x);
    if (type == VECSXP && depth) {
        SEXP out = PROTECT(allocVector(VECSXP, XLENGTH(x)));
        for (R_xlen_t i = 0; i < XLENGTH(x); i++) {
            SEXP v = PROTECT(VECTOR_ELT(x, i));
            SET_VECTOR_ELT(out, i, snapshot_value(v, depth - 1));
            UNPROTECT(1);
        }
        SEXP names = PROTECT(duplicate(getAttrib(x, R_NamesSymbol)));
        setAttrib(out, R_NamesSymbol, names);
        UNPROTECT(2);
        return out;
    }
    if (type != REALSXP && type != INTSXP && type != LGLSXP) return duplicate(x);
    R_xlen_t n = XLENGTH(x);
    SEXP out = PROTECT(allocVector(type, n));
    size_t width = type == REALSXP ? sizeof(double) : sizeof(int);
    void *dst = type == REALSXP ? (void *) REAL(out) :
        type == INTSXP ? (void *) INTEGER(out) : (void *) LOGICAL(out);
    if (n) memcpy(dst, DATAPTR_RO(x), (size_t) n * width);
    if (xtx_is_cmap(x)) DUPLICATE_ATTRIB(out, x);
    else if (isMatrix(x)) {
        SEXP dims = PROTECT(duplicate(getAttrib(x, R_DimSymbol)));
        setAttrib(out, R_DimSymbol, dims);
        UNPROTECT(1);
    }
    UNPROTECT(1);
    return out;
}

SEXP xtx_snapshot(SEXP x)
{
    return snapshot_value(x, 2);
}

/* The host supplies instruction triples and six integers per result:
   output node, left and right designs, root, rank and logical flag.
   A missing design is -1. XTX_ROW_OUTPUT on the left keeps each row.
   Keep the requested order and allocate only the requested outputs. */
SEXP xtx_graph_tiles(SEXP designs, SEXP columns, SEXP ops, SEXP results, SEXP threads,
                     SEXP codes, SEXP groups)
{
    if (TYPEOF(designs)!=VECSXP || !XLENGTH(designs) || XLENGTH(designs)>XTX_EXPR_MAX ||
        TYPEOF(columns)!=VECSXP || XLENGTH(columns)>XTX_EXPR_MAX ||
        !isInteger(ops) || isArray(ops) || !XLENGTH(ops) ||
        XLENGTH(ops)>3*XTX_EXPR_MAX || XLENGTH(ops)%3 ||
        !isInteger(results) || isArray(results) || !XLENGTH(results) ||
        XLENGTH(results)>6*XTX_EXPR_MAX || XLENGTH(results)%6) return R_NilValue;
    int nd = length(designs), nc = length(columns), nodes = length(ops)/3, nr = length(results)/6;
    int np = 0;
    xtx_row_design d[XTX_EXPR_MAX];
    sctx contexts[XTX_EXPR_MAX];
    xtx_row_input inputs[XTX_EXPR_MAX] = {0};
    double *buffers[XTX_EXPR_MAX];
    for (int i = 0; i < nd; i++) {
        SEXP x = PROTECT(VECTOR_ELT(designs,i)); np++;
        if (!tile_design(x,TILE_ROWS,d+i,contexts+i,&np) || d[i].n != d[0].n) goto decline;
    }
    for (int i = 0; i < nc; i++) {
        SEXP v = PROTECT(VECTOR_ELT(columns,i)); np++;
        if (isObject(v)) goto decline;
        if (isReal(v)) inputs[i].real = REAL_RO(v);
        else if (TYPEOF(v) == INTSXP) inputs[i].integer = INTEGER_RO(v);
        else if (TYPEOF(v) == LGLSXP) inputs[i].integer = LOGICAL_RO(v);
        else goto decline;
        inputs[i].length = XLENGTH(v);
    }
    int G = 1;
    const int *by = NULL;
    if (!isNull(codes)) {
        if (!isInteger(codes) || isArray(codes) || XLENGTH(codes) != d[0].n ||
            !isInteger(groups) || XLENGTH(groups) != 1 || (G = asInteger(groups)) < 1) goto decline;
        by = INTEGER_RO(codes);
    }
    const int *r = INTEGER_RO(results);
    R_xlen_t width[XTX_EXPR_MAX];
    for (int i = 0; i < nr; i++) {
        int left = r[6*i+1], right = r[6*i+2], root = r[6*i+3];
        if (root < 0 || root >= nodes) goto decline;
        if (left == XTX_ROW_OUTPUT) {
            if (by || right != -1) goto decline;
            width[i] = d[0].n;
            continue;
        }
        if (left < -1 || left >= nd || right < -1 || right >= nd ||
            (left < 0 && right >= 0)) goto decline;
        width[i] = left < 0 ? 1 : d[left].p;
        if (right >= 0) {
            if (width[i] > R_XLEN_T_MAX / d[right].p) goto decline;
            width[i] *= d[right].p;
        }
        if (by && (width[i] > INT_MAX || width[i] > R_XLEN_T_MAX / G)) goto decline;
    }
    SEXP out = PROTECT(allocVector(VECSXP,nr)); np++;
    for (int i = 0; i < nr; i++) {
        int left = r[6*i+1], right = r[6*i+2];
        SEXP value = by ? allocMatrix(REALSXP,G,(int)width[i]) :
            right >= 0 ? allocMatrix(REALSXP,d[left].p,d[right].p) : allocVector(REALSXP,width[i]);
        buffers[i] = REAL(SET_VECTOR_ELT(out,i,value));
    }
    if (!xtx_reduce_rows(nd,d,nc,inputs,nodes,INTEGER_RO(ops),nr,r,buffers,asInteger(threads),by,G))
        goto decline;
    /* The core stores each group contiguously. In R each row of the
       returned matrix is one group, with products flattened by column. */
    if (by && G > 1) for (int i = 0; i < nr; i++) {
        if (width[i] == 1) continue;
        SEXP value = PROTECT(allocMatrix(REALSXP,G,(int)width[i]));
        double *dst = REAL(value);
        for (int g = 0; g < G; g++)
            for (R_xlen_t j = 0; j < width[i]; j++)
                dst[j*G + g] = buffers[i][g*width[i] + j];
        SET_VECTOR_ELT(out,i,value);
        UNPROTECT(1);
    }
    UNPROTECT(np);
    return out;
decline:
    UNPROTECT(np);
    return R_NilValue;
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

/* list(xb = X b, diag_xvxt = diag(X V X')) of a double matrix, or NULL when the core declines. */
SEXP xtx_dense_predict(SEXP X, SEXP b, SEXP V, SEXP threads)
{
    if (!isReal(X) || !isMatrix(X) || !isReal(b) || XLENGTH(b) != ncols(X) || !isReal(V) ||
        XLENGTH(V) != (R_xlen_t) ncols(X) * ncols(X)) error("Invalid prediction dimensions");
    const char *labels[] = {"xb", "diag_xvxt", ""};
    SEXP out = PROTECT(Rf_mkNamed(VECSXP, labels));
    double *xb = REAL(SET_VECTOR_ELT(out, 0, allocVector(REALSXP, nrows(X))));
    double *q = REAL(SET_VECTOR_ELT(out, 1, allocVector(REALSXP, nrows(X))));
    int ok = xtx_core_dense_quad(REAL_RO(X), nrows(X), ncols(X), REAL_RO(V), asInteger(threads), q, REAL_RO(b), xb);
    UNPROTECT(1);
    return ok ? out : R_NilValue;
}
