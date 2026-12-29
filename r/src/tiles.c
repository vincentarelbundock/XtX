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

static int product_range(SEXP x)
{
    return isReal(x) && xtx_core_safe_product(REAL_RO(x), XLENGTH(x));
}

static SEXP tile_call(SEXP x, SEXP beta, SEXP offset, int order, int predictors,
                      int threads, xtx_tile_fn fn, const void *context,
                      int diagonal, int curvature, SEXP by, int groups,
                      SEXP rhs, SEXP weights, SEXP V, int keep_q)
{
    int objective = !isNull(beta), structured = 0;
    struct { int n, p; const double *matrix; } a = {0};
    const sctx *design = NULL;
    sctx s;
    int np = 0;
    panel_cache cache = {R_NilValue,&np};
    if (isNewList(x) && inherits(x,"xtx_execution")) {
        cache.env = field(x,"cells");
        x = field(x,"x");
    }
    if (isNewList(x) && inherits(x,"xtx_matrix")) {
        if (isNull(cache.env)) cache.env = field(x,"cache");
        SEXP dense = field(x,"dense");
        if (isReal(dense) && isMatrix(dense)) x = dense;
    }
    if (isMatrix(x) && isReal(x)) {
        if (fn == xtx_tile_expr && !product_range(x)) return R_NilValue;
        a.n = nrows(x);
        a.p = ncols(x);
        a.matrix = REAL_RO(x);
    } else if (isNewList(x) && inherits(x,"xtx_matrix") && isNull(field(x,"design"))) {
        SEXP setup = field(x,"setup"), vars = field(x,"vars");
        if (isNull(setup) || !length(vars)) return R_NilValue;
        structured = fn && namespace_int("xtx_struct_ok",x) == 1;
        if (fn == xtx_tile_expr && !structured) return R_NilValue;
        /* Skip general interactions before constructing the term context.
           They may exceed the component limit of the structured kernels. */
        SEXP factors = VECTOR_ELT(setup,XTX_SETUP_FACTORS);
        if (!structured && isMatrix(factors)) {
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
    if (fn == xtx_tile_expr) {
        const xtx_expr_program *program = context;
        if (program->n != a.n || (objective && XLENGTH(beta) != a.p) ||
            (!objective && program->uses_eta)) {
            UNPROTECT(np);
            return R_NilValue;
        }
        /* A missing predictor still needs the callback reductions. */
        if (!objective) {
            beta = PROTECT(allocVector(REALSXP,a.p)); np++;
            xtx_zero(REAL(beta),a.p);
            objective = 1;
        }
    }
    if (order < 0 || order > 2 || (objective && (!isReal(beta) || XLENGTH(beta)!=a.p)) ||
        (!isNull(offset) && (!isReal(offset) || XLENGTH(offset)!=a.n)))
        error("Invalid tile arguments");
    xtx_tiles *tiles = xtx_tiles_new(design,a.matrix,a.n,a.p,order,structured);
    if (!tiles || (xtx_tiles_general(tiles) &&
                   (diagonal || !isNull(by) || !isNull(rhs) || !isNull(V)))) {
        UNPROTECT(np);
        return R_NilValue;
    }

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
        tiles = xtx_tiles_new(design,a.matrix,a.n,a.p,order,structured);
    }
    R_xlen_t ng = order ? a.p : 0, nh = order == 2 ? (R_xlen_t)a.p*a.p : 0;
    const char *labels[13] = {"value"};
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
    if (isEnvironment(cache.env)) xtx_tiles_workspace(tiles,panel_buffer,&cache);
    double value = xtx_tiles_collect(tiles,objective ? REAL_RO(beta) : NULL,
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

SEXP xtx_products(SEXP x, SEXP rhs, SEXP weights, SEXP info, SEXP diagonal,
                  SEXP by, SEXP groups)
{
    return tile_call(x,R_NilValue,R_NilValue,asLogical(info) ? 2 : 0,0,1,NULL,NULL,
                     asLogical(diagonal),0,by,asInteger(groups),rhs,weights,R_NilValue,0);
}

/* The graph uses one-based instruction and input indices (zero for
   absent operands), and orders the roots as optional Gram, RHS, optional sum.
   The core callback writes the RHS first, then the Gram weights. */
SEXP xtx_graph_tiles(SEXP x, SEXP beta, SEXP ops, SEXP inputs, SEXP roots,
                     SEXP rows, SEXP threads)
{
    if (!isInteger(ops) || !isMatrix(ops) || ncols(ops)!=3 ||
        nrows(ops)<1 || nrows(ops)>XTX_EXPR_MAX || TYPEOF(inputs)!=VECSXP ||
        XLENGTH(inputs)>XTX_EXPR_MAX || !isInteger(roots) || XLENGTH(roots)!=3 ||
        (!isNull(beta) && !product_range(beta))) return R_NilValue;
    int n = asInteger(rows), nodes = nrows(ops), count = length(inputs);
    const int *op = INTEGER_RO(ops), *r = INTEGER_RO(roots);
    if (n<1 || r[0]<0 || r[1]<1 || r[2]<0) return R_NilValue;
    int code[3*XTX_EXPR_MAX];
    const double *values[XTX_EXPR_MAX] = {0};
    const int *integers[XTX_EXPR_MAX] = {0};
    xtx_len lengths[XTX_EXPR_MAX];
    for (int i = 0; i < nodes; i++) {
        if (op[nodes+i]<0 || op[2*nodes+i]<0) return R_NilValue;
        code[3*i] = op[i];
        code[3*i+1] = op[nodes+i]-1;
        code[3*i+2] = op[2*nodes+i]-1;
    }
    for (int i = 0; i < count; i++) {
        SEXP v = VECTOR_ELT(inputs,i);
        if (OBJECT(v)) return R_NilValue;
        if (isReal(v)) values[i] = REAL_RO(v);
        else if (TYPEOF(v) == INTSXP) integers[i] = INTEGER_RO(v);
        else if (TYPEOF(v) == LGLSXP) integers[i] = LOGICAL_RO(v);
        else return R_NilValue;
        lengths[i] = XLENGTH(v);
    }
    xtx_expr_program program;
    if (!xtx_expr_init_mixed(&program,n,nodes,code,count,values,integers,lengths,
                             r[1]-1,r[0]-1,r[2]-1))
        return R_NilValue;
    SEXP out = PROTECT(xtx_eval_v4(x,beta,R_NilValue,r[0] ? 2 : 1,0,asInteger(threads),
                                   xtx_tile_expr,&program,0,0,R_NilValue,0,R_NilValue,0));
    if (!isNull(out) && !R_FINITE(asReal(VECTOR_ELT(out,0)))) out = R_NilValue;
    UNPROTECT(1);
    return out;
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

SEXP xtx_dense_predict(SEXP x, SEXP b, SEXP V, SEXP threads)
{
    SEXP dense = isNewList(x) ? field(x,"dense") : R_NilValue;
    if (!inherits(x,"xtx_matrix") || !isReal(dense) || !isMatrix(dense) ||
        !isReal(b) || XLENGTH(b)!=ncols(dense) || !isReal(V) || !isMatrix(V) ||
        nrows(V)!=ncols(dense) || ncols(V)!=ncols(dense))
        error("Invalid prediction dimensions");
    return tile_call(x,b,R_NilValue,0,1,asInteger(threads),NULL,NULL,
                     0,0,R_NilValue,0,R_NilValue,R_NilValue,V,1);
}
