/* In-memory conditional arithmetic and private model frame storage. */

#include <R.h>
#include <Rinternals.h>
#include <string.h>
#include <limits.h>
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

/* Return first positions by object identity. Sharing a slot requires
   the same input object, never an equality scan of its values. */
SEXP xtx_slot_ids(SEXP x)
{
    if (TYPEOF(x) != VECSXP || ALTREP(x)) error("Expected an ordinary list of columns.");
    int n = LENGTH(x);
    SEXP out = PROTECT(allocVector(INTSXP,n));
    xtx_keyset seen = xtx_keyset_new(n,n);
    int *first = (int *) R_alloc(n,sizeof(int));
    for (int i = 0; i < n; i++) {
        uintptr_t key = (uintptr_t)VECTOR_ELT(x,i);
        int count = seen.n;
        int id = xtx_keyset_id(&seen,&key,1);
        if (id == count) first[id] = i+1;
        INTEGER(out)[i] = first[id];
    }
    UNPROTECT(1);
    return out;
}

/* Replacement retains positions within a frame. Column binding can
   instead give each column a source frame and a one-based position.
   Either way only the exact original buffer or its private numerical
   conversion can carry validation into the new frame. */
static SEXP source_slot(SEXP prior, R_xlen_t i, SEXP value)
{
    if (isNull(prior) || isNull(value)) return R_NilValue;
    if (TYPEOF(prior) == VECSXP) {
        if (i >= XLENGTH(prior)) error("Missing column source.");
        SEXP src = VECTOR_ELT(prior,i);
        if (isNull(src)) return R_NilValue;
        if (TYPEOF(src) != VECSXP || XLENGTH(src) != 2 ||
            TYPEOF(VECTOR_ELT(src,1)) != INTSXP || XLENGTH(VECTOR_ELT(src,1)) != 1)
            error("Invalid column source.");
        int pos = INTEGER_RO(VECTOR_ELT(src,1))[0];
        if (pos < 1) error("Invalid column source index.");
        i = pos - 1;
        prior = VECTOR_ELT(src,0);
    }
    SEXP slots = xtx_frame_slots(prior);
    if (isNull(slots) || i >= XLENGTH(slots)) return R_NilValue;
    SEXP slot = VECTOR_ELT(slots,i);
    if (isNull(slot)) return R_NilValue;
    return value == VECTOR_ELT(xtx_frame_vars(prior),i) ||
           value == VECTOR_ELT(slot,XTX_SLOT_NUMERIC) ? slot : R_NilValue;
}

/* A slot belongs to a single immutable buffer. A replacement or a
   detached frame shares slots for its unchanged buffers. Borrowed
   columns have no slot, even when their neighbours are owned. */
SEXP xtx_seal_vars(SEXP vars, SEXP marks, SEXP prior)
{
    if (TYPEOF(vars) != VECSXP || (!isNull(marks) &&
        (TYPEOF(marks) != VECSXP || XLENGTH(marks) != XLENGTH(vars))))
        error("Invalid model frame.");
    SEXP payload = PROTECT(allocVector(VECSXP, FRAME_SIZE));
    SEXP slots = PROTECT(allocVector(VECSXP, XLENGTH(vars)));
    for (R_xlen_t i = 0; i < XLENGTH(vars); i++) {
        if (!isNull(marks) && isNull(VECTOR_ELT(marks, i))) continue;
        SEXP slot = source_slot(prior, i, VECTOR_ELT(vars,i));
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
    R_xlen_t nv = XLENGTH(vars);
    int detach = !isNull(detach_), borrowed = 0;
    SEXP owned = PROTECT(allocVector(VECSXP, nv));
    /* Even a frame of borrowed columns has its own list of references. */
    SEXP out = PROTECT(shallow_duplicate(vars));
    /* Several encodings may reference one membership buffer. Match the
       original objects before copying, never the contents or labels. */
    SEXP ids = PROTECT(nv > 1 && nv <= INT_MAX && !ALTREP(vars) ? xtx_slot_ids(vars) : R_NilValue);
    const int *first = isNull(ids) ? NULL : INTEGER_RO(ids);
    for (R_xlen_t j = 0; j < nv; j++) {
	SEXP v = VECTOR_ELT(vars, j);
	int t = TYPEOF(v);
        if (!isNull(source_slot(prior, j, v))) {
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
        if (first && first[j] - 1 < j) {
            SEXP copy = VECTOR_ELT(owned, first[j] - 1);
            if (!isNull(copy)) {
                SET_VECTOR_ELT(out, j, copy);
                SET_VECTOR_ELT(owned, j, copy);
                continue;
            }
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
    UNPROTECT(4);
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
