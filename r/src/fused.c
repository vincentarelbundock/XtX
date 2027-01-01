/* Kernels in memory that replace several R vector operations, and the
   n-length temporaries between them, by one pass that allocates only its
   result (Kata design.matrix#bg3b).  Results are those of the R code. */

#include <R.h>
#include <Rinternals.h>
#include <math.h>
#include <string.h>
#include "xtx.h"

/* xtx_c_ifelse() in memory: `no` (recycled) with `yes` (recycled) where test
   is TRUE and NA where test is NA.  test logical; yes, no doubles. */
SEXP xtx_ifelse(SEXP test_, SEXP yes_, SEXP no_)
{
    R_xlen_t n = XLENGTH(test_), ny = XLENGTH(yes_), nn = XLENGTH(no_);
    const int *t = LOGICAL_RO(test_);
    const double *y = REAL_RO(yes_), *no = REAL_RO(no_);
    SEXP out = PROTECT(allocVector(REALSXP, n));
    double *o = REAL(out);
    if (n > 0 && (ny == 0 || nn == 0)) error("internal error: empty `yes` or `no`");
    for (R_xlen_t i = 0; i < n; i++) {
	int ti = t[i];
	if (ti == NA_LOGICAL) o[i] = NA_REAL;
	else if (ti) o[i] = ny == 1 ? y[0] : y[i % ny];
	else o[i] = nn == 1 ? no[0] : no[i % nn];
    }
    UNPROTECT(1);
    return out;
}

/* xtx_c_notnan() in memory: TRUE where x is present, FALSE where it is NA
   or NaN (as !is.na(x) gives). */
SEXP xtx_notnan(SEXP x_)
{
    R_xlen_t n = XLENGTH(x_);
    SEXP out = PROTECT(allocVector(LGLSXP, n));
    int *o = LOGICAL(out);
    if (TYPEOF(x_) == REALSXP) {
	const double *x = REAL_RO(x_);
	for (R_xlen_t i = 0; i < n; i++) o[i] = !ISNAN(x[i]);
    } else if (TYPEOF(x_) == INTSXP || TYPEOF(x_) == LGLSXP) {
	const int *x = TYPEOF(x_) == INTSXP ? INTEGER_RO(x_) : LOGICAL_RO(x_);
	for (R_xlen_t i = 0; i < n; i++) o[i] = x[i] != NA_INTEGER;
    } else {
	error("internal error: xtx_notnan() of a non-numeric vector");
    }
    UNPROTECT(1);
    return out;
}

/* The design exposes a handle, never the list containing its columns.
   R owns and serializes the protected payload. Its address is only a
   provenance check: after restoration the values are still readable,
   but no cached checks or column ownership marks are trusted. */
static char vars_marker;

enum { FRAME_VARS, FRAME_SLOTS, FRAME_BORROWED, FRAME_SIZE };

static SEXP frame_payload(SEXP ptr)
{
    SEXP payload = R_ExternalPtrProtected(ptr);
    void *addr = R_ExternalPtrAddr(ptr);
    if (R_ExternalPtrTag(ptr) != install("xtx_frame") || (addr && addr != &vars_marker) ||
        TYPEOF(payload) != VECSXP || XLENGTH(payload) != FRAME_SIZE ||
        TYPEOF(VECTOR_ELT(payload, FRAME_VARS)) != VECSXP)
        error("Invalid model frame handle.");
    return payload;
}

SEXP xtx_frame_vars(SEXP x)
{
    return TYPEOF(x) == EXTPTRSXP ? VECTOR_ELT(frame_payload(x), FRAME_VARS) : x;
}

SEXP xtx_frame_slots(SEXP x)
{
    if (TYPEOF(x) != EXTPTRSXP || R_ExternalPtrAddr(x) != &vars_marker) return R_NilValue;
    return R_WeakRefValue(VECTOR_ELT(frame_payload(x), FRAME_SLOTS));
}

/* A slot belongs to a single immutable buffer. A replacement or a
   detached frame shares slots for its unchanged buffers. Borrowed
   columns have no slot, even when their neighbours are owned. */
SEXP xtx_seal_vars(SEXP vars, SEXP marks, SEXP prior)
{
    if (TYPEOF(vars) != VECSXP || (!isNull(marks) &&
        (TYPEOF(marks) != VECSXP || XLENGTH(marks) != XLENGTH(vars))))
        error("Invalid model frame.");
    SEXP old = xtx_frame_slots(prior);
    SEXP payload = PROTECT(allocVector(VECSXP, FRAME_SIZE));
    SEXP slots = PROTECT(allocVector(VECSXP, XLENGTH(vars)));
    for (R_xlen_t i = 0; i < XLENGTH(vars); i++) {
        if (!isNull(marks) && isNull(VECTOR_ELT(marks, i))) continue;
        SEXP slot = R_NilValue;
        if (!isNull(old) && i < XLENGTH(old)) {
            SEXP candidate = VECTOR_ELT(old, i), v = VECTOR_ELT(vars, i);
            if (!isNull(candidate) && (v == VECTOR_ELT(xtx_frame_vars(prior), i) ||
                                       v == VECTOR_ELT(candidate, XTX_SLOT_NUMERIC)))
                slot = candidate;
        }
        if (isNull(slot)) slot = allocVector(VECSXP, XTX_SLOT_SIZE);
        SET_VECTOR_ELT(slots, i, slot);
    }
    SET_VECTOR_ELT(payload, FRAME_VARS, vars);
    SET_VECTOR_ELT(payload, FRAME_BORROWED, ScalarLogical(!isNull(marks)));
    SEXP ptr = PROTECT(R_MakeExternalPtr(&vars_marker, install("xtx_frame"), payload));
    /* Converted columns and scans live as long as their owner. They
       carry no authority after restoration, so omit them from saves. */
    SET_VECTOR_ELT(payload, FRAME_SLOTS, R_MakeWeakRef(ptr, slots, R_NilValue, FALSE));
    UNPROTECT(3);
    return ptr;
}

/* A schema stores no observations or addresses. It is private even
   after serialization. The frame alone holds the storage identity. */
SEXP xtx_seal_layout(SEXP layout)
{
    layout = xtx_layout(layout);
    if (TYPEOF(layout) != VECSXP || XLENGTH(layout) != XTX_SETUP_LEN)
        error("Invalid matrix schema.");
    return R_MakeExternalPtr(NULL, install("xtx_layout"), layout);
}

SEXP xtx_layout(SEXP x)
{
    if (TYPEOF(x) == EXTPTRSXP) {
        if (R_ExternalPtrTag(x) != install("xtx_layout")) error("Invalid matrix schema.");
        x = R_ExternalPtrProtected(x);
    }
    /* Older setups stored a redundant response index. Earlier versions
       also used a dense integer matrix in place of the sparse schema. */
    if (TYPEOF(x) == VECSXP && (XLENGTH(x) == XTX_SETUP_LEN + 1 ||
        (XLENGTH(x) == XTX_SETUP_LEN && TYPEOF(VECTOR_ELT(x, XTX_SETUP_SCHEMA)) == INTSXP)))
        error("Obsolete XtX design format. Rebuild the design or plan with design_matrix().");
    return x;
}

SEXP xtx_public_vars(SEXP ptr)
{
    if (TYPEOF(ptr) != EXTPTRSXP) return ptr;
    if (R_ExternalPtrTag(ptr) == install("xtx_layout")) return duplicate(xtx_layout(ptr));
    if (R_ExternalPtrTag(ptr) != install("xtx_frame")) return ptr;
    return duplicate(xtx_frame_vars(ptr));
}

int xtx_owned_frame(SEXP x)
{
    return TYPEOF(x) == EXTPTRSXP && R_ExternalPtrAddr(x) == &vars_marker &&
           !asLogical(VECTOR_ELT(frame_payload(x), FRAME_BORROWED));
}

/* Constant-time validity check for an owned frame. For combinations,
   compare the fields of the two parents before detaching them together. */
SEXP xtx_same_storage(SEXP x, SEXP owner)
{
    if (TYPEOF(x) == EXTPTRSXP)
        return ScalarLogical(x == owner && xtx_owned_frame(x));
    if (TYPEOF(x) != VECSXP || TYPEOF(owner) != VECSXP || XLENGTH(x) != XLENGTH(owner))
        return ScalarLogical(0);
    for (R_xlen_t j = 0; j < XLENGTH(x); j++)
        if (VECTOR_ELT(x,j) != VECTOR_ELT(owner,j)) return ScalarLogical(0);
    return ScalarLogical(1);
}

/* A caller can update a model-frame column by reference, bypassing
   R's copy-on-modify. Own each vector before caching its range. Keep
   whole matrices borrowed until binding, except for ALTREP storage.
   A replacement inherits ownership only for identical column objects. */
SEXP xtx_unwrap_vars(SEXP vars, SEXP prior, SEXP detach_)
{
    if (TYPEOF(vars) != VECSXP) return vars;
    SEXP slots = xtx_frame_slots(prior);
    if (TYPEOF(prior) == EXTPTRSXP)
        prior = isNull(slots) ? R_NilValue : xtx_frame_vars(prior);
    R_xlen_t nv = XLENGTH(vars);
    int detach = !isNull(detach_), borrowed = 0;
    SEXP owned = PROTECT(allocVector(VECSXP, nv));
    /* Even a frame of borrowed columns has its own list of references. */
    SEXP out = PROTECT(shallow_duplicate(vars));
    for (R_xlen_t j = 0; j < nv; j++) {
	SEXP v = VECTOR_ELT(vars, j);
	int t = TYPEOF(v);
        if (TYPEOF(prior) == VECSXP && j < XLENGTH(prior) && VECTOR_ELT(prior,j) == v &&
            (isNull(slots) || !isNull(VECTOR_ELT(slots, j)))) {
            SET_VECTOR_ELT(owned,j,v);
            continue;
        }
        if (t != INTSXP && t != REALSXP && t != LGLSXP) {
            SET_VECTOR_ELT(out,j,duplicate(v));
            SET_VECTOR_ELT(owned,j,VECTOR_ELT(out,j));
            continue;
        }
        if (!detach && isMatrix(v) && !ALTREP(v)) {
            borrowed = 1;
            continue;
        }
	R_xlen_t n = XLENGTH(v);
	SEXP c = PROTECT(allocVector(t, n));
	size_t sz = t == REALSXP ? sizeof(double) : sizeof(int);
	void *dst = t == REALSXP ? (void *) REAL(c) : (t == INTSXP ? (void *) INTEGER(c) : (void *) LOGICAL(c));
	if (n > 0) memcpy(dst, DATAPTR_RO(v), sz * (size_t) n);
	DUPLICATE_ATTRIB(c, v);
	SET_VECTOR_ELT(out, j, c);
        SET_VECTOR_ELT(owned,j,c);
        UNPROTECT(1);
    }
    SEXP res = PROTECT(allocVector(VECSXP,3));
    SET_VECTOR_ELT(res,0,out);
    SET_VECTOR_ELT(res,1,owned);
    SET_VECTOR_ELT(res,2,ScalarLogical(borrowed));
    UNPROTECT(3);
    return res;
}

/* Does factor x (integer codes, L levels) leave a level unused, as
   length(unique(x[!is.na(x)])) < length(levels(x)) tells?  NA when a code
   is out of range (then the R code decides). */
SEXP xtx_levels_unused(SEXP x_, SEXP L_)
{
    R_xlen_t n = XLENGTH(x_);
    int L = asInteger(L_);
    const int *x = INTEGER_RO(x_);
    if (L == NA_INTEGER || L < 0) return ScalarLogical(NA_LOGICAL);
    char *seen = (char *) R_alloc((size_t) L + 1, 1);
    memset(seen, 0, (size_t) L + 1);
    int distinct = 0;
    for (R_xlen_t i = 0; i < n; i++) {
	int c = x[i];
	if (c == NA_INTEGER) continue;
	if (c < 1 || c > L) return ScalarLogical(NA_LOGICAL);
	if (!seen[c]) { seen[c] = 1; distinct++; }
    }
    return ScalarLogical(distinct < L);
}
