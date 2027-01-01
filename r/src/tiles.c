/* Tiled additive objectives. Layout and storage are resolved on the R
   thread. The numeric and grouped kernels share the same row callback. */
#include <R.h>
#include <Rversion.h>
#include <Rinternals.h>
#include <R_ext/Utils.h>
#include <stdlib.h>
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

SEXP xtx_dense_snapshot(SEXP x, SEXP owner)
{
    if ((!isReal(x) && !isInteger(x) && !isLogical(x)) || !dense_shape(x))
        error("Expected a plain numeric matrix with at least one row and one column.");
    /* A private matrix can have borrowed neighbours. Restored frames
       have no live slots, and borrowed columns have no slot of their own. */
    SEXP slots = isReal(x) ? xtx_frame_slots(owner) : R_NilValue;
    SEXP slot = R_NilValue;
    if (!isNull(slots)) {
        SEXP vars = xtx_frame_vars(owner);
        for (R_xlen_t i = 0; i < XLENGTH(slots); i++) {
            if (VECTOR_ELT(vars,i) != x || isNull(VECTOR_ELT(slots,i))) continue;
            slot = VECTOR_ELT(slots,i);
            SEXP saved = VECTOR_ELT(slot,XTX_SLOT_DENSE);
            if (!isNull(saved) && R_ExternalPtrAddr(saved) == &dense_marker &&
                R_ExternalPtrProtected(saved) == x) return saved;
            break;
        }
    }
    SEXP copy = PROTECT(isNull(slot) ? allocMatrix(REALSXP,nrows(x),ncols(x)) : x);
    R_xlen_t len = XLENGTH(x);
    if (isReal(x)) {
        if (isNull(slot)) memcpy(REAL(copy),REAL_RO(x),(size_t)len * sizeof(double));
    } else {
        double *dst = REAL(copy);
        const int *src = isLogical(x) ? LOGICAL_RO(x) : INTEGER_RO(x);
        for (R_xlen_t i = 0; i < len; i++)
            dst[i] = src[i] == NA_INTEGER ? NA_REAL : (double)src[i];
    }
    /* Reuse the buffer bounds, applying the dense product limits even
       if a structured operation on the same matrix declined. */
    SEXP scan = isNull(slot) ? R_NilValue : VECTOR_ELT(slot,XTX_SLOT_SCAN);
    int safe = isReal(scan) ? XLENGTH(scan) == XTX_SLOT_BOUNDS &&
        REAL_RO(scan)[XTX_SLOT_LO] >= XTX_PRODUCT_LO &&
        REAL_RO(scan)[XTX_SLOT_HI] <= XTX_PRODUCT_HI :
        xtx_core_safe_product(REAL_RO(copy),len);
    if (!safe) error("Non-finite design entries or unsupported product range.");
    SEXP snapshot = PROTECT(R_MakeExternalPtr(&dense_marker,install("xtx_dense_snapshot"),copy));
    if (!isNull(slot)) SET_VECTOR_ELT(slot,XTX_SLOT_DENSE,snapshot);
    UNPROTECT(2);
    return snapshot;
}

/* Resolve storage on the R thread. Keep the converted variables of
   each term context protected until all reductions have finished. */
enum tile_mode { TILE_CALLBACK, TILE_ROWS, TILE_PRODUCT, TILE_SHAPE };
static int tile_design(SEXP x, enum tile_mode mode, xtx_row_design *d, sctx *s, int *np)
{
    *d = (xtx_row_design){.order = XTX_ROWS_SEQUENTIAL};
    /* A slot unreachable from every final output keeps its original
       dimensions for row alignment and partitioning, never its values. */
    if (mode == TILE_SHAPE && TYPEOF(x) == INTSXP && !isObject(x) && !isArray(x) && XLENGTH(x) == 2) {
        d->n = INTEGER_RO(x)[0];
        d->p = INTEGER_RO(x)[1];
        return d->n > 0 && d->p > 0;
    }
    if (mode != TILE_CALLBACK && TYPEOF(x) == EXTPTRSXP) {
        /* Serialization drops the address. A restored payload is usable,
           but must pass the same checks as any borrowed matrix. */
        void *addr = R_ExternalPtrAddr(x);
        SEXP payload = R_ExternalPtrProtected(x);
        if (R_ExternalPtrTag(x) != install("xtx_dense_snapshot") ||
            (addr && addr != &dense_marker) || !isReal(payload) || !dense_shape(payload))
            error("Invalid dense snapshot. Prepare the function again.");
        d->validated = mode == TILE_ROWS && addr == &dense_marker;
        x = payload;
    }
    if (isNewList(x) && inherits(x,"xtx_matrix")) {
        SEXP dense = xtx_field(x,"dense");
        if (isReal(dense) && isMatrix(dense)) x = dense;
    }
    if (isMatrix(x) && isReal(x)) {
        d->n = nrows(x);
        d->p = ncols(x);
        if (mode != TILE_SHAPE) d->matrix = REAL_RO(x);
    } else if (isNewList(x) && inherits(x,"xtx_matrix") && isNull(xtx_field(x,"design"))) {
        SEXP setup = xtx_layout(xtx_field(x,"setup"));
        SEXP frame = xtx_frame_vars(xtx_field(x,"vars"));
        if (TYPEOF(setup) != VECSXP || XLENGTH(setup) != XTX_SETUP_LEN ||
            TYPEOF(frame) != VECSXP || !XLENGTH(frame)) return 0;
        if (mode == TILE_SHAPE) {
            d->n = nrows(VECTOR_ELT(frame,0));
            d->p = LENGTH(VECTOR_ELT(setup,XTX_SETUP_XNAMES));
            return d->n > 0 && d->p > 0;
        }
        d->validated = namespace_int(mode == TILE_CALLBACK ? "xtx_struct_ok" : "xtx_row_layout_ok",x) == 1;
        if (!d->validated && mode == TILE_ROWS) return 0;
        int entries = !d->validated && mode == TILE_PRODUCT;
        if (entries && namespace_int("kernel_ok",x) != 1) return 0;
        if (!d->validated && !entries) {
            /* A callback may still handle a small general interaction. */
            xtx_design design;
            xtx_read_design(&design,x);
            if (design.max_components > 2) return 0;
            SEXP vars = PROTECT(xtx_design_vars(&design)); (*np)++;
            xtx_bind_terms(s,&design,vars);
        } else {
            PROTECT(build_sctx(s,x)); (*np)++;
        }
        d->n = s->n; d->p = s->p;
        /* A raw self-product uses one descriptor and separate scales. */
        if (entries) d->entries = xtx_rows_new(s,XTX_ROWS_SEQUENTIAL,NA_REAL);
        else d->S = s;
    } else return 0;
    return d->n > 0 && d->p > 0;
}

SEXP xtx_eval_v4(SEXP x, SEXP beta, SEXP offset, int order, int predictors,
                 int threads, xtx_tile_fn fn, const void *context,
                 int diagonal, int curvature, SEXP by, int groups,
                 SEXP V, int keep_q)
{
    if (!fn || isNull(beta)) error("Supply a tile callback and coefficients");
    if (!threads) threads = namespace_int("design_threads",NULL);
    int np = 0;
    panel_cache cache = {R_NilValue,&np};
    if (isNewList(x) && inherits(x,"xtx_matrix")) cache.env = xtx_field(x,"cache");
    xtx_row_design a;
    sctx s;
    if (!tile_design(x,TILE_CALLBACK,&a,&s,&np)) {
        UNPROTECT(np);
        return R_NilValue;
    }
    if (order < 0 || order > 2 || !isReal(beta) || XLENGTH(beta)!=a.p ||
        (!isNull(offset) && (!isReal(offset) || XLENGTH(offset)!=a.n)))
        error("Invalid tile arguments");
    xtx_tiles *tiles = xtx_tiles_new(a.S,a.matrix,a.n,a.p,order,a.validated);
    if (!tiles || (xtx_tiles_general(tiles) &&
                   (diagonal || !isNull(by) || !isNull(V)))) {
        UNPROTECT(np);
        return R_NilValue;
    }

    if (isEnvironment(cache.env)) xtx_tiles_workspace(tiles,panel_buffer,&cache);
    const double *b = REAL_RO(beta);
    if ((keep_q || !isNull(V)) &&
        (!isReal(V) || !isMatrix(V) || nrows(V)!=a.p || ncols(V)!=a.p))
        error("Invalid quadratic form");
    xtx_reductions z = {0};
    if (!isNull(by)) {
        if (!isInteger(by) || XLENGTH(by)!=a.n || groups < 1 || groups > a.n ||
            !order) error("Invalid groups");
        z.by = INTEGER_RO(by);
        z.groups = groups;
        for (int i = 0; i < a.n; i++)
            if (z.by[i]<1 || z.by[i]>groups) error("Invalid group index");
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
    if (!isNull(V)) {
        double *q = keep_q ? REAL(SET_VECTOR_ELT(out,next++,allocVector(REALSXP,a.n))) : NULL;
        xtx_tiles_quadratic(tiles,REAL_RO(V),q);
    }
    double value = xtx_tiles_collect(tiles,b,
        isNull(offset) ? NULL : REAL_RO(offset),threads,fn,context,eta,g,H,
        diagonal || curvature || z.by ? &z : NULL);
    SET_VECTOR_ELT(out,0,ScalarReal(value));
    UNPROTECT(np);
    return out;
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
        if (depth == 2 && asLogical(getAttrib(x, install("xtx_blocks"))) == TRUE)
            setAttrib(out, install("xtx_blocks"), ScalarLogical(TRUE));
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

/* One handle per compiled function, shared by its bindings. The core
   validates the layout keys on each use and retains no input buffers. */
SEXP xtx_new_layouts(void)
{
    return R_MakeExternalPtr(NULL, install("xtx_row_layouts"), R_NilValue);
}

static void finalize_layouts(SEXP ptr)
{
    xtx_layouts *layouts = R_ExternalPtrAddr(ptr);
    if (!layouts) return;
    R_ClearExternalPtr(ptr);
    xtx_free_layouts(layouts);
    free(layouts);
}

static xtx_layouts *row_layouts(SEXP ptr)
{
    if (TYPEOF(ptr) != EXTPTRSXP || R_ExternalPtrTag(ptr) != install("xtx_row_layouts"))
        error("Invalid row layout cache");
    xtx_layouts *layouts = R_ExternalPtrAddr(ptr);
    /* Serialization resets the address. Register before allocating so
       a failed registration cannot strand a native allocation. */
    if (!layouts) {
        R_RegisterCFinalizerEx(ptr, finalize_layouts, TRUE);
        layouts = calloc(1, sizeof(*layouts));
        R_SetExternalPtrAddr(ptr, layouts);
    }
    return layouts;
}

/* The host supplies instruction triples and four integers per result:
   output node, left and right designs and root.
   A missing design is -1. XTX_ROW_OUTPUT on the left keeps each row.
   Keep the requested order and allocate only the requested outputs. */
SEXP xtx_graph_tiles(SEXP designs, SEXP columns, SEXP ops, SEXP results, SEXP threads,
                     SEXP codes, SEXP groups, SEXP control, SEXP cache)
{
    if (!xtx_row_packet(designs,columns,ops,results) || !isLogical(control) ||
        XLENGTH(control) < 1 || XLENGTH(control) > 3) return R_NilValue;
    int direct = LOGICAL_RO(control)[0];
    int omit_zero = XLENGTH(control) >= 2 ? LOGICAL_RO(control)[1] : FALSE;
    int left = XLENGTH(control) == 3 ? LOGICAL_RO(control)[2] : FALSE;
    if (direct == NA_LOGICAL || omit_zero == NA_LOGICAL || left == NA_LOGICAL ||
        (omit_zero && isNull(codes)) || (left && !direct)) return R_NilValue;
    int arithmetic = left ? XTX_ROW_SCALE_LEFT : direct ? XTX_ROW_ORDINARY : XTX_ROW_STRICT;
    int nd = length(designs), nc = length(columns), nodes = length(ops)/3, nr = length(results)/XTX_RESULT_WORDS;
    /* A pointer request can force an entire ALTREP vector. Keep the original
       slots and design widths so selection cannot change the row blocks. */
    xtx_row_selection use;
    const int *r = INTEGER_RO(results);
    if (!xtx_row_dependencies(&use,nd,nc,nodes,INTEGER_RO(ops),nr,r)) return R_NilValue;
    int np = 0;
    xtx_row_design d[XTX_EXPR_MAX];
    sctx contexts[XTX_EXPR_MAX];
    xtx_row_input inputs[XTX_EXPR_MAX] = {0};
    double *buffers[XTX_EXPR_MAX];
    for (int i = 0; i < nd; i++) {
        SEXP x = PROTECT(VECTOR_ELT(designs,i)); np++;
        enum tile_mode mode = !use.design[i] ? TILE_SHAPE :
            direct && nr == 1 && r[2] >= 0 ? TILE_PRODUCT : TILE_ROWS;
        /* A plain column already has the storage of an n by 1 matrix.
           Attaching dimensions in R could copy the entire input. */
        if (direct && nd == 1 && nr == 1 && r[1] == 0 && r[2] == -1 &&
            isReal(x) && !isObject(x) && !isArray(x) && XLENGTH(x)) {
            d[i] = (xtx_row_design){.n = XLENGTH(x), .p = 1, .matrix = REAL_RO(x),
                                    .order = XTX_ROWS_SEQUENTIAL};
        } else if (!tile_design(x,mode,d+i,contexts+i,&np)) goto decline;
        if (d[i].n != d[0].n) goto decline;
    }
    for (int i = 0; i < nc; i++) if (use.input[i]) {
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
        if (TYPEOF(codes) != INTSXP || isArray(codes) || XLENGTH(codes) != d[0].n ||
            !isInteger(groups) || XLENGTH(groups) != 1 || (G = asInteger(groups)) < 1) goto decline;
        by = INTEGER_RO(codes);
    }
    SEXP out = PROTECT(allocVector(VECSXP,nr)); np++;
    for (int i = 0; i < nr; i++) {
        xtx_row_shape shape;
        if (!xtx_result_shape(&shape,r+XTX_RESULT_WORDS*i,nd,d,nodes,by ? G : 0) ||
            shape.width > R_XLEN_T_MAX / G || shape.cols > INT_MAX) goto decline;
        SEXP value = shape.rank == 2 ? allocMatrix(REALSXP,(int)shape.rows,(int)shape.cols)
                                     : allocVector(REALSXP,shape.rows);
        buffers[i] = REAL(SET_VECTOR_ELT(out,i,value));
    }
    xtx_partition partition = xtx_group_membership(by,d[0].n,G,omit_zero);
    xtx_layouts *layouts = !direct && !isNull(cache) ? row_layouts(cache) : NULL;
    int status = xtx_reduce_rows(nd,d,nc,inputs,nodes,INTEGER_RO(ops),nr,r,buffers,asInteger(threads),
                                 partition,arithmetic,layouts);
    if (!xtx_row_accepted(status,direct)) goto decline;
    /* Ordinary grouped products use the native p x q x G layout.
       Prepared results present groups as rows of a G x (p*q) matrix. */
    if (by && G > 1 && !direct) for (int i = 0; i < nr; i++) {
        int width = ncols(VECTOR_ELT(out,i));
        if (width == 1) continue;
        SEXP value = PROTECT(allocMatrix(REALSXP,G,width));
        double *dst = REAL(value);
        for (int g = 0; g < G; g++)
            for (R_xlen_t j = 0; j < width; j++)
                dst[j*G + g] = buffers[i][(R_xlen_t)g*width + j];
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
