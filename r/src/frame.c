#include <string.h>
#include <stdint.h>
#include <R.h>
#include <Rinternals.h>
#include <Rversion.h>
#include "xtx.h"

/* Are all the codes of an integer vector NA or in 1..k? (No allocation.) */
SEXP xtx_codes_ok(SEXP x, SEXP k_)
{
    if (TYPEOF(x) != INTSXP) return ScalarLogical(0);
    const int *v = INTEGER_RO(x);
    int k = asInteger(k_);
    R_xlen_t n = XLENGTH(x);
    for (R_xlen_t i = 0; i < n; i++) {
	int c = v[i];
	if (c != NA_INTEGER && (c < 1 || c > k)) return ScalarLogical(0);
    }
    return ScalarLogical(1);
}

/* Are the values of an integer vector all different, none of them NA?
   TRUE or FALSE, decided with a bit set over [min, max]; NA when that
   range is too wide for one (more than 64 values per element). */
SEXP xtx_int_unique(SEXP x)
{
    if (TYPEOF(x) != INTSXP) return ScalarLogical(NA_LOGICAL);
    const int *v = INTEGER_RO(x);
    R_xlen_t n = XLENGTH(x);
    if (n == 0) return ScalarLogical(1);
    int lo = v[0], hi = v[0];
    for (R_xlen_t i = 0; i < n; i++) {
	int c = v[i];
	if (c == NA_INTEGER) return ScalarLogical(0);
	if (c < lo) lo = c;
	if (c > hi) hi = c;
    }
    double range = (double) hi - (double) lo + 1.0;
    if (range > 64.0 * (double) n + 1024.0) return ScalarLogical(NA_LOGICAL);
    size_t nbytes = (size_t) (range / 8.0) + 1;
    unsigned char *seen = (unsigned char *) R_alloc(nbytes, sizeof(unsigned char));
    memset(seen, 0, nbytes);
    for (R_xlen_t i = 0; i < n; i++) {
	size_t k = (size_t) ((double) v[i] - (double) lo);
	unsigned char bit = (unsigned char) (1u << (k & 7));
	if (seen[k >> 3] & bit) return ScalarLogical(0);
	seen[k >> 3] |= bit;
    }
    return ScalarLogical(1);
}

/* Are the strings of a character vector all different, none of them NA?
   R keeps one copy of each string, so that two strings with the same
   encoding mark are equal only if they are the same object: a set of
   pointers decides. Strings with different marks can be equal after
   translation: NA (not decided here) when the marks are not all the same. */
SEXP xtx_str_unique(SEXP x)
{
    if (TYPEOF(x) != STRSXP) return ScalarLogical(NA_LOGICAL);
    R_xlen_t n = XLENGTH(x);
    if (n == 0) return ScalarLogical(1);
    cetype_t ce = getCharCE(STRING_ELT(x, 0));
    size_t size = 16;
    while (size < 2 * (size_t) n) size *= 2;
    size_t mask = size - 1;
    SEXP *seen = (SEXP *) R_alloc(size, sizeof(SEXP));
    memset(seen, 0, size * sizeof(SEXP));
    for (R_xlen_t i = 0; i < n; i++) {
	SEXP s = STRING_ELT(x, i);
	if (s == NA_STRING) return ScalarLogical(0);
	if (getCharCE(s) != ce) return ScalarLogical(NA_LOGICAL);
	size_t h = (size_t) (((uintptr_t) s >> 4) * (uintptr_t) 0x9E3779B97F4A7C15ULL) & mask;
	while (seen[h] != NULL) {
	    if (seen[h] == s) return ScalarLogical(0);
	    h = (h + 1) & mask;
	}
	seen[h] = s;
    }
    return ScalarLogical(1);
}

/* The arguments that nothing has used yet, which reading them would evaluate:
   see fuse_block.R. R has functions for this from 4.6.0; those of the older
   versions are not part of its API from then on. */

#if R_VERSION < R_Version(4, 5, 0)
#define R_ParentEnv(e) ENCLOS(e)
#endif
#if R_VERSION < R_Version(4, 6, 0)
/* The promise itself, when its code is another one. */
static SEXP block_promise(SEXP x)
{
    while (PRVALUE(x) == R_UnboundValue && TYPEOF(R_PromiseExpr(x)) == PROMSXP) x = R_PromiseExpr(x);
    return x;
}
#endif

/* list(frame), or list(frame, code, the frame of the code) if not used. */
static SEXP block_binding(SEXP home, SEXP code, SEXP env)
{
    SEXP out = PROTECT(allocVector(VECSXP, code == NULL ? 1 : 3));
    SET_VECTOR_ELT(out, 0, home);
    if (code != NULL) {
	SET_VECTOR_ELT(out, 1, code);
	SET_VECTOR_ELT(out, 2, env);
    }
    UNPROTECT(1);
    return out;
}

/* What a name is in one frame. 0: nothing; 1: a value, in `value`; 2: a
   missing argument or an active binding; 3: not used, `value` is its code. */
static int block_find(SEXP sym, SEXP frame, SEXP *value, SEXP *env)
{
#if R_VERSION >= R_Version(4, 6, 0)
    switch (R_GetBindingType(sym, frame)) {
    case R_BindingTypeUnbound:
	return 0;
    case R_BindingTypeValue:
    case R_BindingTypeForced:
	*value = R_getVarEx(sym, frame, FALSE, R_NilValue);
	return 1;
    case R_BindingTypeDelayed:
	*value = R_DelayedBindingExpression(sym, frame);
	*env = R_DelayedBindingEnvironment(sym, frame);
	return 3;
    default:
	return 2;
    }
#else
    if (!R_existsVarInFrame(frame, sym)) return 0;
    if (R_BindingIsActive(sym, frame)) return 2;
    SEXP x = findVarInFrame(frame, sym);
    if (x == R_MissingArg) return 2;
    if (TYPEOF(x) == PROMSXP) x = block_promise(x);
    if (TYPEOF(x) == PROMSXP && PRVALUE(x) == R_UnboundValue) {
	*value = R_PromiseExpr(x);
	*env = PRENV(x);
	return 3;
    }
    *value = TYPEOF(x) == PROMSXP ? PRVALUE(x) : x;
    return 1;
#endif
}

/* For each name, its first binding in `env` or around it, up to the global
   environment or a namespace: NULL unless it is not used yet, or can hold a
   deferred value (an environment or a list; a function too if `functions`).
   NULL if there is none. */
SEXP xtx_block_bindings(SEXP names, SEXP env, SEXP functions_)
{
    int functions = asLogical(functions_), any = 0;
    R_xlen_t n = XLENGTH(names);
    SEXP out = PROTECT(allocVector(VECSXP, n));
    for (R_xlen_t i = 0; i < n; i++) {
	SEXP sym = installTrChar(STRING_ELT(names, i)), value = R_NilValue, code_env = R_NilValue;
	if (sym == R_DotsSymbol) continue;
	for (SEXP e = env; e != R_GlobalEnv && e != R_EmptyEnv && e != R_BaseEnv && !R_IsNamespaceEnv(e); e = R_ParentEnv(e)) {
	    int what = block_find(sym, e, &value, &code_env);
	    if (what == 0) continue;
	    PROTECT(value);
	    PROTECT(code_env);
	    int type = TYPEOF(value);
	    if (what == 3 || (what == 1 && (type == ENVSXP || type == VECSXP || (functions && type == CLOSXP)))) {
		SET_VECTOR_ELT(out, i, block_binding(e, what == 3 ? value : NULL, code_env));
		any = 1;
	    }
	    UNPROTECT(2);
	    break;
	}
    }
    UNPROTECT(1);
    return any ? out : R_NilValue;
}

/* For each element of `...` seen from `env`: list(code, the frame of the
   code) if nothing has used it, else NULL. */
SEXP xtx_block_given(SEXP env)
{
#if R_VERSION >= R_Version(4, 6, 0)
    env = R_findDotsEnv(env);
    if (env == R_EmptyEnv) return R_NilValue;
    int n = R_DotsLength(env);
    SEXP out = PROTECT(allocVector(VECSXP, n));
    for (int i = 1; i <= n; i++) {
	if (R_GetDotType(i, env) != R_DotTypeDelayed) continue;
	SEXP at = allocVector(VECSXP, 2);
	SET_VECTOR_ELT(out, i - 1, at);
	SET_VECTOR_ELT(at, 0, R_DotDelayedExpression(i, env));
	SET_VECTOR_ELT(at, 1, R_DotDelayedEnvironment(i, env));
    }
#else
    SEXP dots = findVar(R_DotsSymbol, env);
    if (TYPEOF(dots) != DOTSXP) return R_NilValue;
    int n = length(dots);
    SEXP out = PROTECT(allocVector(VECSXP, n));
    for (int i = 0; i < n; i++, dots = CDR(dots)) {
	SEXP x = CAR(dots);
	if (TYPEOF(x) != PROMSXP) continue;
	x = block_promise(x);
	if (PRVALUE(x) != R_UnboundValue) continue;
	SEXP at = allocVector(VECSXP, 2);
	SET_VECTOR_ELT(out, i, at);
	SET_VECTOR_ELT(at, 0, R_PromiseExpr(x));
	SET_VECTOR_ELT(at, 1, PRENV(x));
    }
#endif
    UNPROTECT(1);
    return out;
}
