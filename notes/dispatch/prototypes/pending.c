/* R prototype, loaded from .dispatch only. Track how R asks for numbers,
   including callers that require a raw pointer as their first read. */
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Altrep.h>
#include <R_ext/Rdynload.h>
static R_altrep_class_t cls;

static R_xlen_t pending_len(SEXP x)
{
    SEXP data = R_altrep_data2(x);
    return data == R_NilValue ?
        (R_xlen_t) REAL_ELT(VECTOR_ELT(R_altrep_data1(x), 1), 0) : XLENGTH(data);
}

static SEXP get_value(SEXP x, const char *how)
{
    SEXP data = R_altrep_data2(x);
    if (data != R_NilValue) return data;
    SEXP mode = PROTECT(Rf_mkString(how));
    SEXP call = PROTECT(Rf_lang2(VECTOR_ELT(R_altrep_data1(x), 0), mode));
    data = PROTECT(Rf_eval(call, R_GlobalEnv));
    if (TYPEOF(data) != REALSXP || XLENGTH(data) != pending_len(x))
        Rf_error("Unexpected result for a remote aggregate.");
    /* Avoid sharing a writable buffer with the result of another query. */
    SEXP buf = PROTECT(Rf_allocVector(REALSXP, XLENGTH(data)));
    for (R_xlen_t i = 0; i < XLENGTH(data); ++i) REAL(buf)[i] = REAL_ELT(data, i);
    R_set_altrep_data2(x, buf);
    R_set_altrep_data1(x, R_NilValue);
    UNPROTECT(4);
    return buf;
}

static void *pending_ptr(SEXP x, Rboolean write)
{
    return REAL(get_value(x, "Dataptr"));
}
static const void *pending_ptr_null(SEXP x)
{
    SEXP data = R_altrep_data2(x);
    return data == R_NilValue ? NULL : REAL_RO(data);
}
static double pending_elt(SEXP x, R_xlen_t i)
{
    return REAL_ELT(get_value(x, "Elt"), i);
}
static R_xlen_t pending_region(SEXP x, R_xlen_t i, R_xlen_t n, double *dst)
{
    return REAL_GET_REGION(get_value(x, "Get_region"), i, n, dst);
}
static SEXP pending_subset(SEXP x, SEXP idx, SEXP call)
{
    get_value(x, "Extract_subset");
    return NULL; /* use default subset logic */
}
static SEXP pending_duplicate(SEXP x, Rboolean deep)
{
    SEXP out = PROTECT(Rf_duplicate(get_value(x, "Duplicate")));
    DUPLICATE_ATTRIB(out, x);
    UNPROTECT(1);
    return out;
}

SEXP pending_new(SEXP fun, SEXP n, SEXP dims, SEXP labels)
{
    SEXP info = PROTECT(Rf_allocVector(VECSXP, 2));
    SET_VECTOR_ELT(info, 0, fun);
    SET_VECTOR_ELT(info, 1, n);
    SEXP x = PROTECT(R_new_altrep(cls, info, R_NilValue));
    if (dims != R_NilValue) Rf_setAttrib(x, R_DimSymbol, dims);
    if (labels != R_NilValue)
        Rf_setAttrib(x, dims == R_NilValue ? R_NamesSymbol : R_DimNamesSymbol, labels);
    UNPROTECT(2);
    return x;
}
SEXP pending_weak(SEXP req) { return R_MakeWeakRef(req, R_NilValue, R_NilValue, FALSE); }
SEXP pending_key(SEXP ref) { return R_WeakRefKey(ref); }
SEXP pending_pointer(SEXP x) { return Rf_ScalarReal(REAL_RO(x)[0]); }
SEXP pending_loaded(SEXP x) { return Rf_ScalarLogical(DATAPTR_OR_NULL(x) != NULL); }

void R_init_pending(DllInfo *dll)
{
    cls = R_make_altreal_class("remote_result", "pending", dll);
    R_set_altrep_Length_method(cls, pending_len);
    R_set_altrep_Duplicate_method(cls, pending_duplicate);
    R_set_altvec_Dataptr_method(cls, pending_ptr);
    R_set_altvec_Dataptr_or_null_method(cls, pending_ptr_null);
    R_set_altvec_Extract_subset_method(cls, pending_subset);
    R_set_altreal_Elt_method(cls, pending_elt);
    R_set_altreal_Get_region_method(cls, pending_region);
}
