/* gram_operator(): the R side of core/cells.c. The plan (integers) and the
   numbers (doubles) are the arrays of that file. */
#include <R.h>
#include <Rinternals.h>
#include <string.h>
#include "xtx.h"
#include "structured.h"

/* setup: NULL for a matrix without terms. */
SEXP xtx_gop_plan(SEXP setup, SEXP vars, SEXP size, SEXP moments)
{
    sctx S;
    int terms = !isNull(setup), *plan;
    PROTECT(terms ? build_sctx(&S, setup, vars) : R_NilValue);
    xtx_len len = xtx_core_gop_plan(terms ? &S : NULL, asInteger(size), asInteger(moments), &plan);
    SEXP out = PROTECT(allocVector(INTSXP, len));
    memcpy(INTEGER(out), plan, (size_t) len * sizeof(int));
    UNPROTECT(2);
    return out;
}

/* list(numbers, diag(X'WX), X' rhs or NULL), or NULL when a sum is not
   finite. diag: needed when the products read the rows. */
SEXP xtx_gop_build(SEXP plan, SEXP setup, SEXP vars, SEXP solver, SEXP weights, SEXP ridge, SEXP rhs, SEXP diag)
{
    sctx S;
    int kind = INTEGER_RO(plan)[XTX_GOP_KIND], p = INTEGER_RO(plan)[XTX_GOP_NCOL], nrhs = isNull(rhs) ? 0 : ncols(rhs);
    PROTECT(kind ? build_sctx(&S, setup, vars) : R_NilValue);
    if (!isReal(ridge) || length(ridge) != p || (kind && ((nrhs && (!isReal(rhs) || nrows(rhs) != S.n)) ||
                                    (!isNull(weights) && (!isReal(weights) || XLENGTH(weights) != S.n)))) ||
        (!kind && (!isReal(diag) || length(diag) != p)))
        error("internal error: invalid arguments of a Gram operator");
    SEXP out = PROTECT(allocVector(VECSXP, 3));
    SET_VECTOR_ELT(out, 0, allocVector(REALSXP, xtx_core_gop_size(INTEGER_RO(plan), XLENGTH(plan), asInteger(solver))));
    SET_VECTOR_ELT(out, 1, kind ? allocVector(REALSXP, p) : duplicate(diag));
    if (kind != XTX_GOP_CELLS) nrhs = 0;
    if (nrhs) SET_VECTOR_ELT(out, 2, allocMatrix(REALSXP, p, nrhs));
    int ok = xtx_core_gop_build(INTEGER_RO(plan), XLENGTH(plan), kind ? &S : NULL, asInteger(solver),
                                isNull(weights) ? NULL : REAL_RO(weights), REAL_RO(ridge), nrhs,
                                nrhs ? REAL_RO(rhs) : NULL, REAL(VECTOR_ELT(out, 1)),
                                nrhs ? REAL(VECTOR_ELT(out, 2)) : NULL, REAL(VECTOR_ELT(out, 0)));
    UNPROTECT(2);
    return ok ? out : R_NilValue;
}

/* The product with v, or the approximate solution (NULL: negative weights). */
SEXP xtx_gop_apply(SEXP plan, SEXP numbers, SEXP v, SEXP solve)
{
    const int *P = INTEGER_RO(plan);
    int ok = 1;
    if (!isReal(v) || !isReal(numbers) || nrows(v) != P[XTX_GOP_NCOL])
        error("internal error: invalid arguments of a Gram operator");
    SEXP out = PROTECT(isMatrix(v) ? allocMatrix(REALSXP, nrows(v), ncols(v)) : allocVector(REALSXP, length(v)));
    if (asLogical(solve))
        ok = xtx_core_gop_solve(P, XLENGTH(plan), REAL_RO(numbers), XLENGTH(numbers), ncols(v), REAL_RO(v), REAL(out));
    else xtx_core_gop_mult(P, XLENGTH(plan), REAL_RO(numbers), XLENGTH(numbers), ncols(v), REAL_RO(v), REAL(out));
    UNPROTECT(1);
    return ok ? out : R_NilValue;
}
