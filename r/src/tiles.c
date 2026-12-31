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

static SEXP tile_call(SEXP x, SEXP beta, SEXP offset, int order, int predictors,
                      int threads, xtx_tile_fn fn, const void *context,
                      int diagonal, int curvature, SEXP by, int groups,
                      SEXP rhs, SEXP weights, SEXP V, int keep_q,
                      const xtx_expr_program *program, int prepared)
{
    int objective = program || !isNull(beta), structured = 0;
    struct { int n, p; const double *matrix; } a = {0};
    const sctx *design = NULL;
    sctx s;
    int np = 0;
    panel_cache cache = {R_NilValue,&np};
    int verified_dense = 0;
    if (program && prepared && TYPEOF(x) == EXTPTRSXP) {
        /* Serialization drops the address. A restored payload is usable,
           but must pass the same tile checks as any borrowed matrix. */
        void *addr = R_ExternalPtrAddr(x);
        SEXP payload = R_ExternalPtrProtected(x);
        if (R_ExternalPtrTag(x) != install("xtx_dense_snapshot") ||
            (addr && addr != &dense_marker) || !isReal(payload) || !dense_shape(payload))
            error("Invalid dense snapshot. Prepare the function again.");
        verified_dense = addr == &dense_marker;
        x = payload;
    }
    if (isNewList(x) && inherits(x,"xtx_matrix")) {
        cache.env = xtx_field(x,"cache");
        SEXP dense = xtx_field(x,"dense");
        if (isReal(dense) && isMatrix(dense)) x = dense;
    }
    if (isMatrix(x) && isReal(x)) {
        a.n = nrows(x);
        a.p = ncols(x);
        a.matrix = REAL_RO(x);
    } else if (isNewList(x) && inherits(x,"xtx_matrix") && isNull(xtx_field(x,"design"))) {
        SEXP setup = xtx_field(x,"setup");
        if (isNull(setup) || !length(xtx_field(x,"vars"))) return R_NilValue;
        structured = (fn || program) && namespace_int("xtx_struct_ok",x) == 1;
        if (program && !structured) return R_NilValue;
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
        PROTECT(build_sctx(&s,x)); np++;
        a.n = s.n; a.p = s.p;
        design = &s;
    } else return R_NilValue;
    if (!a.n || !a.p) { UNPROTECT(np); return R_NilValue; }
    /* Reject inconsistent input shapes before allocating a possible
       p by p result, including a missing active projection. */
    if (program && (program->n != a.n || (isNull(beta) ? program->uses_eta :
                   XLENGTH(beta) != a.p))) {
        UNPROTECT(np);
        return R_NilValue;
    }
    if (order < 0 || order > 2 || (!isNull(beta) && (!isReal(beta) || XLENGTH(beta)!=a.p)) ||
        (!isNull(offset) && (!isReal(offset) || XLENGTH(offset)!=a.n)))
        error("Invalid tile arguments");
    xtx_tiles *tiles = xtx_tiles_new(design,a.matrix,a.n,a.p,order,structured || verified_dense);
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
    if (isEnvironment(cache.env)) xtx_tiles_workspace(tiles,panel_buffer,&cache);
    const double *b = isNull(beta) ? NULL : REAL_RO(beta);
    double value = program
        ? xtx_expr_run(tiles,b,threads,program,g,H,prepared)
        : xtx_tiles_collect(tiles,b,
        isNull(offset) ? NULL : REAL_RO(offset),threads,fn,context,eta,g,H,
        diagonal || curvature || z.by || !objective ? &z : NULL);
    if (program && !R_FINITE(value)) {
        UNPROTECT(np);
        return R_NilValue;
    }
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
                     diagonal,curvature,by,groups,R_NilValue,R_NilValue,V,keep_q,NULL,0);
}

SEXP xtx_products(SEXP x, SEXP rhs, SEXP weights, SEXP info, SEXP diagonal)
{
    return tile_call(x,R_NilValue,R_NilValue,asLogical(info) ? 2 : 0,0,1,NULL,NULL,
                     asLogical(diagonal),0,R_NilValue,0,rhs,weights,R_NilValue,0,NULL,0);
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

/* Keep the graph's instruction format. Remap input slots once per output
   set, so inactive columns need not even materialize in the R process. */
static SEXP recipe_code(const xtx_row_program *v)
{
    const char *labels[] = {"ops", "roots", "slots", "uses_beta", ""};
    SEXP code = PROTECT(Rf_mkNamed(VECSXP, labels));
    SEXP ops = PROTECT(allocMatrix(INTSXP, v->nodes, 3));
    SEXP roots = PROTECT(allocVector(INTSXP, 3));
    INTEGER(roots)[0] = v->h + 1;
    INTEGER(roots)[1] = v->g + 1;
    INTEGER(roots)[2] = v->sum + 1;
    SEXP slots = PROTECT(allocVector(INTSXP, v->inputs));
    for (int j = 0; j < v->inputs; j++) INTEGER(slots)[j] = v->slots[j] + 1;
    for (int i = 0; i < v->nodes; i++) {
        const int *op = v->ops + 3*i;
        INTEGER(ops)[i] = op[0];
        INTEGER(ops)[i + v->nodes] = op[1] + 1;
        INTEGER(ops)[i + 2*v->nodes] = op[2] + 1;
    }
    SET_VECTOR_ELT(code, 0, ops);
    SET_VECTOR_ELT(code, 1, roots);
    SET_VECTOR_ELT(code, 2, slots);
    SET_VECTOR_ELT(code, 3, ScalarLogical(v->uses_eta));
    UNPROTECT(4);
    return code;
}

static int recipe_size(SEXP x, int limit)
{
    if (TYPEOF(x) != VECSXP || XLENGTH(x) != 3) error("Expected three instruction fields");
    R_xlen_t n = XLENGTH(VECTOR_ELT(x,0));
    if (n < 1 || n > limit || XLENGTH(VECTOR_ELT(x,1)) != n || XLENGTH(VECTOR_ELT(x,2)) != n)
        error("Expected 1 to %d entries in each instruction field", limit);
    return (int)n;
}

SEXP xtx_compile_recipe(SEXP code, SEXP outputs_in, SEXP count)
{
    xtx_recipe_source src = {0};
    src.nodes = recipe_size(code,XTX_EXPR_MAX);
    src.outputs = recipe_size(outputs_in,3);
    src.inputs = asInteger(count);
    SEXP op = VECTOR_ELT(code,0), a = VECTOR_ELT(code,1), b = VECTOR_ELT(code,2);
    SEXP labels = VECTOR_ELT(outputs_in,0), kinds = VECTOR_ELT(outputs_in,1);
    SEXP roots = VECTOR_ELT(outputs_in,2);
    if (!isString(op) || !isReal(a) || !isReal(b) ||
        !isString(labels) || !isString(kinds) || !isReal(roots))
        error("Invalid instruction field types");
    int np = 0;
    for (int i = 0; i < src.nodes; i++) {
        SEXP name = PROTECT(STRING_ELT(op,i)); np++;
        if (name == NA_STRING) error("Missing operation");
        src.op[i] = CHAR(name);
        src.a[i] = REAL_ELT(a,i);
        src.b[i] = REAL_ELT(b,i);
    }
    for (int i = 0; i < src.outputs; i++) {
        SEXP name = PROTECT(STRING_ELT(labels,i)); np++;
        SEXP kind = PROTECT(STRING_ELT(kinds,i)); np++;
        if (name == NA_STRING || kind == NA_STRING) error("Missing output declaration");
        src.names[i] = CHAR(name);
        src.kinds[i] = CHAR(kind);
        src.roots[i] = REAL_ELT(roots,i);
    }
    xtx_recipe *r = (xtx_recipe *) R_alloc(1, sizeof(xtx_recipe));
    char msg[256];
    if (!xtx_recipe_compile(r,&src,msg)) error("%s",msg);
    UNPROTECT(np);

    const char *fields[] = {"outputs", "constants", "variants", ""};
    const char *results[] = {"value", "gradient", "info"};
    SEXP out = PROTECT(Rf_mkNamed(VECSXP, fields));
    SEXP outputs = PROTECT(allocVector(STRSXP, r->outputs));
    SEXP names = PROTECT(allocVector(STRSXP, r->outputs));
    for (int i = 0; i < r->outputs; i++) {
        SET_STRING_ELT(outputs, i, mkChar(results[r->kinds[i]]));
        SET_STRING_ELT(names, i, mkChar(r->names[i]));
    }
    setAttrib(outputs, R_NamesSymbol, names);
    SEXP constants = PROTECT(allocVector(VECSXP, r->constants));
    for (int i = 0; i < r->constants; i++)
        SET_VECTOR_ELT(constants, i, ScalarReal(r->values[i]));
    int masks = (1 << r->outputs) - 1;
    SEXP variants = PROTECT(allocVector(VECSXP, masks));
    for (int mask = 1; mask <= masks; mask++)
        SET_VECTOR_ELT(variants, mask-1, recipe_code(&r->variants[mask]));
    SET_VECTOR_ELT(out, 0, outputs);
    SET_VECTOR_ELT(out, 1, constants);
    SET_VECTOR_ELT(out, 2, variants);
    UNPROTECT(5);
    return out;
}

/* The graph uses one-based instruction and input indices (zero for
   absent operands), and orders the roots as Gram, RHS, sum (each optional).
   The core callback writes the RHS first, then the Gram weights. */
SEXP xtx_graph_tiles(SEXP x, SEXP beta, SEXP ops, SEXP inputs, SEXP roots,
                     SEXP rows, SEXP threads, SEXP recipe)
{
    if (!isInteger(ops) || !isMatrix(ops) || ncols(ops)!=3 ||
        nrows(ops)<1 || nrows(ops)>XTX_EXPR_MAX || TYPEOF(inputs)!=VECSXP ||
        XLENGTH(inputs)>XTX_EXPR_MAX || !isInteger(roots) || XLENGTH(roots)!=3 ||
        (!isNull(beta) && !isReal(beta))) return R_NilValue;
    int n = asInteger(rows), nodes = nrows(ops), count = length(inputs);
    const int *op = INTEGER_RO(ops), *r = INTEGER_RO(roots);
    if (n<1 || r[0]<0 || r[1]<0 || r[2]<0 || !(r[0] || r[1] || r[2])) return R_NilValue;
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
        if (isObject(v)) return R_NilValue;
        if (isReal(v)) values[i] = REAL_RO(v);
        else if (TYPEOF(v) == INTSXP) integers[i] = INTEGER_RO(v);
        else if (TYPEOF(v) == LGLSXP) integers[i] = LOGICAL_RO(v);
        else return R_NilValue;
        lengths[i] = XLENGTH(v);
    }
    xtx_expr_program program;
    if (!xtx_expr_init(&program,n,nodes,code,count,values,integers,lengths,
                       r[1]-1,r[0]-1,r[2]-1))
        return R_NilValue;
    /* Order zero needs no gradient or Gram storage. At order two the
       engine also uses a scratch gradient, zero when the RHS is absent. */
    int prepared = asLogical(recipe) == TRUE;
    int order = r[0] ? 2 : r[1] || !prepared ? 1 : 0;
    return tile_call(x,beta,R_NilValue,order,0,asInteger(threads),
                     NULL,NULL,0,0,R_NilValue,0,R_NilValue,R_NilValue,R_NilValue,0,
                     &program,prepared);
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
