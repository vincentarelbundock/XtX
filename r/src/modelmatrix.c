/*
 *  xtx: exact, faster construction of model matrices.
 *
 *  xtx_setup() and xtx_fill() are a port of modelmatrix() from R's
 *  src/library/stats/src/model.c:
 *
 *    Copyright (C) 1997--2025  The R Core Team
 *    Copyright (C) 1995, 1996  Robert Gentleman and Ross Ihaka
 *
 *  The port splits R's single function in two.  xtx_setup() performs every
 *  check, contrast evaluation, warning and column-name computation in the
 *  same order as R.  xtx_fill() allocates and fills the matrix.  The fill
 *  performs exactly the same floating point operations, cell by cell, as
 *  R does; only the order in which rows are visited changes (row chunks,
 *  optionally on several threads), so the result is bitwise identical.
 *
 *  This program is free software; you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation; either version 2 of the License, or
 *  (at your option) any later version.
 */

#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <R.h>
#include <Rinternals.h>
#include "xtx.h"

#ifdef _OPENMP
#include <omp.h>
#endif

/* Use stats' own message catalogue so messages are identical to stats.
   macOS builds of R define ENABLE_NLS, but the SDK lacks <libintl.h> unless
   CRAN's gettext is installed; fall back to untranslated messages then. */
#if defined(ENABLE_NLS) && defined(__has_include)
# if __has_include(<libintl.h>)
#  include <libintl.h>
#  define XTX_HAVE_LIBINTL 1
# endif
#endif

#ifdef XTX_HAVE_LIBINTL
#define _(String) dgettext("stats", String)
#else
#define _(String) (String)
#endif

static R_INLINE int isUnordered_int(SEXP s)
{
    return (TYPEOF(s) == INTSXP && inherits(s, "factor") && !inherits(s, "ordered"));
}

static R_INLINE int isOrdered_int(SEXP s)
{
    return (TYPEOF(s) == INTSXP && inherits(s, "factor") && inherits(s, "ordered"));
}

#define BUFSIZE 4096

static char *AppendString(char *buf, const char *str)
{
    while (*str)
	*buf++ = *str++;
    *buf = '\0';
    return buf;
}

static char *AppendInteger(char *buf, int i)
{
    char str[32];
    snprintf(str, sizeof(str), "%d", i);
    return AppendString(buf, str);
}

static SEXP ColumnNames(SEXP x)
{
    SEXP dn = getAttrib(x, R_DimNamesSymbol);
    if (dn == R_NilValue || length(dn) < 2)
	return R_NilValue;
    else
	return VECTOR_ELT(dn, 1);
}

/* ---- Index maps (xtx#1qr7): the contrasts that contrasts() would give as
   stats::contr.treatment(levels) (the first level dropped) or .Diag(levels)
   (contrasts = FALSE), held as the 0-based column of each level's single 1
   (-1 for none): an integer vector of class "xtx_cmap" with attributes
   "ncol", "colnames" and "levels" (the rows), instead of the dense matrix. */

int xtx_is_cmap(SEXP m)
{
    return TYPEOF(m) == INTSXP && inherits(m, "xtx_cmap");
}

int xtx_cm_nrow(SEXP m)
{
    return xtx_is_cmap(m) ? LENGTH(m) : nrows(m);
}

int xtx_cm_ncol(SEXP m)
{
    return xtx_is_cmap(m) ? asInteger(getAttrib(m, install("ncol"))) : ncols(m);
}

static SEXP cmap_new(SEXP levels, int base)
{
    int L = LENGTH(levels), k = base >= 0 ? L - 1 : L;
    SEXP m = PROTECT(allocVector(INTSXP, L)), cn = PROTECT(allocVector(STRSXP, k));
    int *mp = INTEGER(m);
    for (int a = 0, j = 0; a < L; a++) {
	if (a == base) { mp[a] = -1; continue; }
	SET_STRING_ELT(cn, j, STRING_ELT(levels, a));
	mp[a] = j++;
    }
    setAttrib(m, install("ncol"), ScalarInteger(k));
    setAttrib(m, install("colnames"), cn);
    setAttrib(m, install("levels"), levels);
    classgets(m, mkString("xtx_cmap"));
    UNPROTECT(2);
    return m;
}

/* Index maps on, unless options(xtx.implicit_contrasts = FALSE) (tests). */
static int cmap_enabled(void)
{
    SEXP o = GetOption1(install("xtx.implicit_contrasts"));
    return isNull(o) || asLogical(o) != 0;
}

/* The index map of contrasts(x) for a factor x whose contrasts() would call
   stats::contr.treatment, found as contrasts() finds its function (the
   "contrasts" attribute, else getOption("contrasts"), looked up from rho);
   else R_NilValue, and the caller evaluates contrasts(). */
static SEXP cmap_treatment(SEXP x, int ordered, SEXP rho)
{
    if (!isFactor(x) || nlevels(x) < 2) return R_NilValue;
    SEXP ctr = getAttrib(x, install("contrasts"));
    if (isNull(ctr)) {
	SEXP o = GetOption1(install("contrasts"));
	if (!isString(o) || XLENGTH(o) < (ordered ? 2 : 1)) return R_NilValue;
	ctr = ScalarString(STRING_ELT(o, ordered ? 1 : 0));
    }
    if (!isString(ctr) || XLENGTH(ctr) != 1 || STRING_ELT(ctr, 0) == NA_STRING) return R_NilValue;
    PROTECT(ctr);
    SEXP call = PROTECT(lang4(install("get0"), ctr, rho, mkString("function")));
    SEXP fn = PROTECT(eval(call, R_BaseEnv));
    SEXP ns = PROTECT(R_FindNamespace(mkString("stats")));
    SEXP tr = PROTECT(eval(install("contr.treatment"), ns));
    SEXP out = fn == tr ? cmap_new(getAttrib(x, R_LevelsSymbol), 0) : R_NilValue;
    UNPROTECT(5);
    return out;
}

/* Same result as R's internal R_typeToChar(), which is not part of the C API
   and is not declared in the installed headers of R >= 4.6.0. S4SXP, isS4()
   and type2char() are API in all R versions. */
static const char *type_name(SEXP x)
{
    if (TYPEOF(x) == S4SXP)
	return isS4(x) ? "S4" : "object";
    return type2char(TYPEOF(x));
}

/* Names of the elements of the list returned by xtx_setup() (slots in xtx.h). */
static const char *setup_names[XTX_SETUP_LEN + 1] = {
    [XTX_SETUP_FACTORS] = "factors", [XTX_SETUP_CONTR1] = "contr1",
    [XTX_SETUP_CONTR2] = "contr2", [XTX_SETUP_NLEVS] = "nlevs",
    [XTX_SETUP_COLUMNS] = "columns", [XTX_SETUP_COUNT] = "count",
    [XTX_SETUP_RHS_RESPONSE] = "rhs_response", [XTX_SETUP_INTERCEPT] = "intercept",
    [XTX_SETUP_XNAMES] = "xnames", [XTX_SETUP_ASSIGN] = "assign",
    [XTX_SETUP_NVAR] = "nVar", [XTX_SETUP_NTERMS] = "nterms",
    [XTX_SETUP_CONTRAST_ROWS] = "contrast_rows", [XTX_SETUP_LEN] = ""
};

/* .Call(C_xtx_setup, terms, vars, rho)
 * The body follows R's modelmatrix() up to (but excluding) the allocation
 * of the design matrix. */
SEXP xtx_setup(SEXP terms, SEXP vars, SEXP rho)
{
    SEXP factors, vnames, assign, xnames, count, contr1, contr2, nlevs,
	ordered, columns, variable, var_i, expr, x;
    int fik, first, i, j, k, kk, ll, n, nc, nterms, nVar;
    int intrcept, risponse, indx, rhs_response;
    double dk, dnc;
    char buf[BUFSIZE] = "\0";
    char *bufp;
    const char *addp;

    intrcept = asLogical(getAttrib(terms, install("intercept")));
    if (intrcept == NA_INTEGER)
	intrcept = 0;

    risponse = asLogical(getAttrib(terms, install("response")));
    if (risponse == NA_INTEGER)
	risponse = 0;

    nVar = nterms = 0;
    PROTECT(factors = duplicate(getAttrib(terms, install("factors"))));
    if (length(factors) == 0) {
	nVar = 1;
	nterms = 0;
    }
    else if (isInteger(factors) && isMatrix(factors)) {
	nVar = nrows(factors);
	nterms = ncols(factors);
    }
    else error(_("invalid '%s' argument"), "terms");

    vnames = getAttrib(factors, R_DimNamesSymbol);
    if (length(factors) > 0) {
	if (length(vnames) < 1 ||
	    (nVar - intrcept > 0 && !isString(VECTOR_ELT(vnames, 0))))
	    error(_("invalid '%s' argument"), "terms");
	vnames = VECTOR_ELT(vnames, 0);
    }
    PROTECT(vnames);

    if (!isNewList(vars) || length(vars) < nVar)
	error(_("invalid model frame"));
    if (length(vars) == 0)
	error(_("do not know how many cases"));

    n = nrows(VECTOR_ELT(vars, 0));

    PROTECT(variable = allocVector(VECSXP, nVar));
    PROTECT(nlevs = allocVector(INTSXP, nVar));
    PROTECT(ordered = allocVector(LGLSXP, nVar));
    PROTECT(columns = allocVector(INTSXP, nVar));

    for (i = 0; i < nVar; i++) {
	var_i = SET_VECTOR_ELT(variable, i, VECTOR_ELT(vars, i));
	if (nrows(var_i) != n)
	    error(_("variable lengths differ (found for variable %d)"), i);
	if (isOrdered_int(var_i)) {
	    LOGICAL(ordered)[i] = 1;
	    if ((INTEGER(nlevs)[i] = nlevels(var_i)) < 1)
		error(_("variable %d has no levels"), i + 1);
	    INTEGER(columns)[i] = ncols(var_i);
	}
	else if (isUnordered_int(var_i)) {
	    LOGICAL(ordered)[i] = 0;
	    if ((INTEGER(nlevs)[i] = nlevels(var_i)) < 1)
		error(_("variable %d has no levels"), i + 1);
	    INTEGER(columns)[i] = ncols(var_i);
	}
	else if (isLogical(var_i)) {
	    LOGICAL(ordered)[i] = 0;
	    INTEGER(nlevs)[i] = 2;
	    INTEGER(columns)[i] = ncols(var_i);
	}
	else if (isNumeric(var_i)) {
	    /* R coerces here; we only need the column count, and xtx_vars()
	       performs the same coercion when the values are needed. */
	    LOGICAL(ordered)[i] = 0;
	    INTEGER(nlevs)[i] = 0;
	    INTEGER(columns)[i] = ncols(var_i);
	}
	else {
	    LOGICAL(ordered)[i] = 0;
	    INTEGER(nlevs)[i] = 0;
	    INTEGER(columns)[i] = ncols(var_i);
	}
    }

    /* No intercept: the first factor found is coded by dummy variables. */
    if (!intrcept) {
	for (j = 0; j < nterms; j++) {
	    for (i = risponse; i < nVar; i++) {
		if (INTEGER(nlevs)[i] > 1
		    && INTEGER(factors)[i + j * nVar] > 0) {
		    INTEGER(factors)[i + j * nVar] = 2;
		    goto alldone;
		}
	    }
	}
    }
 alldone:
    ;

    PROTECT(contr1 = allocVector(VECSXP, nVar));
    PROTECT(contr2 = allocVector(VECSXP, nVar));

    PROTECT(expr = lang3(install("contrasts"), R_NilValue, allocVector(LGLSXP, 1)));

    for (i = 0; i < nVar; i++) {
	if (INTEGER(nlevs)[i]) {
	    k = 0;
	    for (j = 0; j < nterms; j++) {
		if (INTEGER(factors)[i + j * nVar] == 1)
		    k |= 1;
		else if (INTEGER(factors)[i + j * nVar] == 2)
		    k |= 2;
	    }
	    SETCADR(expr, VECTOR_ELT(variable, i));
	    int implicit = cmap_enabled();
	    if (k & 1) {
		SEXP m = implicit ? cmap_treatment(VECTOR_ELT(variable, i), LOGICAL(ordered)[i], rho) : R_NilValue;
		if (isNull(m)) {
		    LOGICAL(CADDR(expr))[0] = 1;
		    m = eval(expr, rho);
		}
		SET_VECTOR_ELT(contr1, i, m);
	    }
	    if (k & 2) {
		/* contrasts(x, FALSE) is .Diag(levels(x)) */
		if (implicit && isFactor(VECTOR_ELT(variable, i)))
		    SET_VECTOR_ELT(contr2, i, cmap_new(getAttrib(VECTOR_ELT(variable, i), R_LevelsSymbol), -1));
		else {
		    LOGICAL(CADDR(expr))[0] = 0;
		    SET_VECTOR_ELT(contr2, i, eval(expr, rho));
		}
	    }
	}
    }

    rhs_response = -1;
    if (risponse > 0)
	for (j = 0; j < nterms; j++)
	    if (INTEGER(factors)[risponse - 1 + j * nVar]) {
		for (i = 0, k = 0; i < nVar; i++)
		    k += INTEGER(factors)[i + j * nVar] > 0;
		if (k == 1) {
		    rhs_response = j;
		    break;
		}
	    }

    PROTECT(count = allocVector(INTSXP, nterms));
    if (intrcept)
	dnc = 1;
    else
	dnc = 0;
    for (j = 0; j < nterms; j++) {
	if (j == rhs_response) {
	    warning(_("the response appeared on the right-hand side and was dropped"));
	    INTEGER(count)[j] = 0;
	    continue;
	}
	dk = 1;
	for (i = 0; i < nVar; i++) {
	    if (INTEGER(factors)[i + j * nVar]) {
		if (INTEGER(nlevs)[i]) {
		    switch (INTEGER(factors)[i + j * nVar]) {
		    case 1:
			dk *= xtx_cm_ncol(VECTOR_ELT(contr1, i));
			break;
		    case 2:
			dk *= xtx_cm_ncol(VECTOR_ELT(contr2, i));
			break;
		    }
		}
		else dk *= INTEGER(columns)[i];
	    }
	}
	if (dk > INT_MAX) error(_("term %d would require %.0g columns"), j + 1, dk);
	INTEGER(count)[j] = (int) dk;
	dnc = dnc + dk;
    }
    if (dnc > INT_MAX) error(_("matrix would require %.0g columns"), dnc);
    nc = (int) dnc;

    PROTECT(assign = allocVector(INTSXP, nc));
    k = 0;
    if (intrcept) INTEGER(assign)[k++] = 0;
    for (j = 0; j < nterms; j++) {
	if (INTEGER(count)[j] <= 0)
	    warning(_("problem with term %d in model.matrix: no columns are assigned"),
		    j + 1);
	for (i = 0; i < INTEGER(count)[j]; i++)
	    INTEGER(assign)[k++] = j + 1;
    }

    PROTECT(xnames = allocVector(STRSXP, nc));

    k = 0;
    if (intrcept)
	SET_STRING_ELT(xnames, k++, mkChar("(Intercept)"));

    for (j = 0; j < nterms; j++) {
	if (j == rhs_response) continue;
	for (kk = 0; kk < INTEGER(count)[j]; kk++) {
	    first = 1;
	    indx = kk;
	    bufp = &buf[0];
	    buf[0] = '\0';
	    for (i = 0; i < nVar; i++) {
		ll = INTEGER(factors)[i + j * nVar];
		if (ll) {
		    var_i = VECTOR_ELT(variable, i);
		    if (!first) {
			if (strlen(buf) + 1 < BUFSIZE)
			    bufp = AppendString(bufp, ":");
			else
			    warning(_("term names will be truncated"));
		    }
		    first = 0;
		    if (isFactor(var_i) || isLogical(var_i)) {
			SEXP cmi = VECTOR_ELT(ll == 1 ? contr1 : contr2, i);
			x = xtx_is_cmap(cmi) ? getAttrib(cmi, install("colnames")) : ColumnNames(cmi);
			ll = xtx_cm_ncol(cmi);
			addp = translateChar(STRING_ELT(vnames, i));
			if (strlen(buf) + strlen(addp) < BUFSIZE)
			    bufp = AppendString(bufp, addp);
			else
			    warning(_("term names will be truncated"));
			if (x == R_NilValue) {
			    if (strlen(buf) + 10 < BUFSIZE)
				bufp = AppendInteger(bufp, indx % ll + 1);
			    else
				warning(_("term names will be truncated"));
			} else {
			    addp = translateChar(STRING_ELT(x, indx % ll));
			    if (strlen(buf) + strlen(addp) < BUFSIZE)
				bufp = AppendString(bufp, addp);
			    else
				warning(_("term names will be truncated"));
			}
		    } else if (isComplex(var_i)) {
			error(_("complex variables are not currently allowed in model matrices"));
		    } else if (isNumeric(var_i)) {
			x = ColumnNames(var_i);
			ll = ncols(var_i);
			addp = translateChar(STRING_ELT(vnames, i));
			if (strlen(buf) + strlen(addp) < BUFSIZE)
			    bufp = AppendString(bufp, addp);
			else
			    warning(_("term names will be truncated"));
			if (ll > 1) {
			    if (x == R_NilValue) {
				if (strlen(buf) + 10 < BUFSIZE)
				    bufp = AppendInteger(bufp, indx % ll + 1);
				else
				    warning(_("term names will be truncated"));
			    } else {
				addp = translateChar(STRING_ELT(x, indx % ll));
				if (strlen(buf) + strlen(addp) < BUFSIZE)
				    bufp = AppendString(bufp, addp);
				else
				    warning(_("term names will be truncated"));
			    }
			}
		    } else
			error(_("variables of type '%s' are not allowed in model matrices"),
			      type_name(var_i));
		    indx /= ll;
		}
	    }
	    SET_STRING_ELT(xnames, k++, mkChar(buf));
	}
    }

    /* R coerces the contrast matrices to double at fill time; doing it once
       here gives the same values. */
    for (i = 0; i < nVar; i++) {
	if (VECTOR_ELT(contr1, i) != R_NilValue && !xtx_is_cmap(VECTOR_ELT(contr1, i)))
	    SET_VECTOR_ELT(contr1, i, coerceVector(VECTOR_ELT(contr1, i), REALSXP));
	if (VECTOR_ELT(contr2, i) != R_NilValue && !xtx_is_cmap(VECTOR_ELT(contr2, i)))
	    SET_VECTOR_ELT(contr2, i, coerceVector(VECTOR_ELT(contr2, i), REALSXP));
    }

    SEXP out = PROTECT(mkNamed(VECSXP, setup_names));
    SET_VECTOR_ELT(out, XTX_SETUP_FACTORS, factors);
    SET_VECTOR_ELT(out, XTX_SETUP_CONTR1, contr1);
    SET_VECTOR_ELT(out, XTX_SETUP_CONTR2, contr2);
    SET_VECTOR_ELT(out, XTX_SETUP_NLEVS, nlevs);
    SET_VECTOR_ELT(out, XTX_SETUP_COLUMNS, columns);
    SET_VECTOR_ELT(out, XTX_SETUP_COUNT, count);
    SET_VECTOR_ELT(out, XTX_SETUP_RHS_RESPONSE, ScalarInteger(rhs_response));
    SET_VECTOR_ELT(out, XTX_SETUP_INTERCEPT, ScalarInteger(intrcept));
    SET_VECTOR_ELT(out, XTX_SETUP_XNAMES, xnames);
    SET_VECTOR_ELT(out, XTX_SETUP_ASSIGN, assign);
    SET_VECTOR_ELT(out, XTX_SETUP_NVAR, ScalarInteger(nVar));
    SET_VECTOR_ELT(out, XTX_SETUP_NTERMS, ScalarInteger(nterms));
    /* One lazy row index per variable and contrast coding, shared by plans. */
    SET_VECTOR_ELT(out, XTX_SETUP_CONTRAST_ROWS,
		   allocVector(VECSXP, 2 * (R_xlen_t) nVar));
    UNPROTECT(13);
    return out;
}

/* The variables as the fill and the kernels read them: numeric (non-factor
   integer or double) variables coerced to double, exactly as R does.  A
   variable that no term uses (the response) is not read: it is left as it
   is, without a coerced copy at every call. */
SEXP xtx_vars(SEXP setup, SEXP vars)
{
    int nVar = asInteger(VECTOR_ELT(setup, XTX_SETUP_NVAR));
    const int *nlevs = INTEGER(VECTOR_ELT(setup, XTX_SETUP_NLEVS));
    const int *count = INTEGER(VECTOR_ELT(setup, XTX_SETUP_COUNT));
    int rhs_response = asInteger(VECTOR_ELT(setup, XTX_SETUP_RHS_RESPONSE)),
	nterms = asInteger(VECTOR_ELT(setup, XTX_SETUP_NTERMS));
    const int *fac = nterms > 0 ? INTEGER(VECTOR_ELT(setup, XTX_SETUP_FACTORS)) : NULL;
    SEXP variable = PROTECT(allocVector(VECSXP, nVar));
    for (int i = 0; i < nVar; i++) {
	SEXP v = VECTOR_ELT(vars, i);
	int used = 0;
	for (int k = 0; k < nterms && !used; k++)
	    if (k != rhs_response && count[k] > 0 && fac[i + k * nVar]) used = 1;
	if (used && !nlevs[i] && !isLogical(v) && isNumeric(v) && TYPEOF(v) != REALSXP)
	    v = coerceVector(v, REALSXP);
	SET_VECTOR_ELT(variable, i, v);
    }
    UNPROTECT(1);
    return variable;
}

/* Unrolling the inner loops lets GCC at -O2 match the speed of R's own
   routine (as compiled by R's build); it does not change any operation. */
#if defined(__GNUC__) && !defined(__clang__)
# define XTX_UNROLL _Pragma("GCC unroll 4")
#else
# define XTX_UNROLL
#endif

/* ---- Fill kernels: R's firstfactor/addfactor/firstvar/addvar, with a
   leading dimension so that they can work on a block of rows.  Each cell
   gets the same operations as in R. */

static void firstfactor(double *x, R_xlen_t ldx, int nr, int ncx,
			const double *c, int nrc, int ncc, const int *v, int adj)
{
    for (int j = 0; j < ncc; j++) {
	double *xj = &x[j * ldx];
	const double *cj = &c[j * (R_xlen_t)nrc];
	XTX_UNROLL
	for (int i = 0; i < nr; i++)
	    if (v[i] == NA_INTEGER) xj[i] = NA_REAL;
	    else xj[i] = cj[v[i] - 1 + adj];
    }
}

static void addfactor(double *x, R_xlen_t ldx, int nr, int ncx,
		      const double *c, int nrc, int ncc, const int *v, int adj)
{
    for (int k = ncc - 1; k >= 0; k--) {
	for (int j = 0; j < ncx; j++) {
	    double *xj = &x[j * ldx];
	    double *yj = &x[(k * (R_xlen_t)ncx + j) * ldx];
	    const double *ck = &c[k * (R_xlen_t)nrc];
	    XTX_UNROLL
	    for (int i = 0; i < nr; i++)
		if (v[i] == NA_INTEGER) yj[i] = NA_REAL;
		else yj[i] = ck[v[i] - 1 + adj] * xj[i];
	}
    }
}

/* firstfactor() and addfactor() of an index map (columns j0 .. j0 + ncc - 1
   of its matrix): the entry of a level is 1 in its column and 0 elsewhere,
   with the same operations as on the matrix. */
static void firstfactor_map(double *x, R_xlen_t ldx, int nr, int ncx,
			    const int *map, int j0, int ncc, const int *v, int adj)
{
    for (int j = 0; j < ncc; j++) {
	double *xj = &x[j * ldx];
	for (int i = 0; i < nr; i++)
	    if (v[i] == NA_INTEGER) xj[i] = NA_REAL;
	    else xj[i] = map[v[i] - 1 + adj] == j0 + j ? 1.0 : 0.0;
    }
}

static void addfactor_map(double *x, R_xlen_t ldx, int nr, int ncx,
			  const int *map, int j0, int ncc, const int *v, int adj)
{
    for (int k = ncc - 1; k >= 0; k--) {
	for (int j = 0; j < ncx; j++) {
	    double *xj = &x[j * ldx];
	    double *yj = &x[(k * (R_xlen_t)ncx + j) * ldx];
	    for (int i = 0; i < nr; i++)
		if (v[i] == NA_INTEGER) yj[i] = NA_REAL;
		else yj[i] = (map[v[i] - 1 + adj] == j0 + k ? 1.0 : 0.0) * xj[i];
	}
    }
}

static void firstvar(double *x, R_xlen_t ldx, int nr, int ncx,
		     const double *c, R_xlen_t ldc, int ncc)
{
    for (int j = 0; j < ncc; j++) {
	double *xj = &x[j * ldx];
	const double *cj = &c[j * ldc];
	XTX_UNROLL
	for (int i = 0; i < nr; i++)
	    xj[i] = cj[i];
    }
}

static void addvar(double *x, R_xlen_t ldx, int nr, int ncx,
		   const double *c, R_xlen_t ldc, int ncc)
{
    for (int k = ncc - 1; k >= 0; k--) {
	for (int j = 0; j < ncx; j++) {
	    double *xj = &x[j * ldx];
	    double *yj = &x[(k * (R_xlen_t)ncx + j) * ldx];
	    const double *ck = &c[k * ldc];
	    XTX_UNROLL
	    for (int i = 0; i < nr; i++)
		yj[i] = ck[i] * xj[i];
	}
    }
}

/* One column of the dense matrix into dst (n values), with the operations
   of the dense fill in the same order (including their handling of missing
   codes). Within a term the first variable's column varies fastest; start
   holds the first column of each term. converted is scratch for integer
   numeric variables (n doubles, allocated on first use). */
typedef struct {
    SEXP setup, vars;
    int n, nv, nt;
    const int *fac, *assign, *nlevs, *width;
    int *start;
    double *converted;
} colfill;

static void colfill_init(colfill *F, SEXP setup, SEXP vars)
{
    F->setup = setup;
    F->vars = vars;
    F->n = nrows(VECTOR_ELT(vars, 0));
    F->nv = asInteger(VECTOR_ELT(setup, XTX_SETUP_NVAR));
    F->nt = asInteger(VECTOR_ELT(setup, XTX_SETUP_NTERMS));
    F->fac = F->nt ? INTEGER(VECTOR_ELT(setup, XTX_SETUP_FACTORS)) : NULL;
    F->assign = INTEGER(VECTOR_ELT(setup, XTX_SETUP_ASSIGN));
    F->nlevs = INTEGER(VECTOR_ELT(setup, XTX_SETUP_NLEVS));
    F->width = INTEGER(VECTOR_ELT(setup, XTX_SETUP_COLUMNS));
    const int *count = INTEGER(VECTOR_ELT(setup, XTX_SETUP_COUNT));
    F->start = (int *) R_alloc(F->nt + 1, sizeof(int));
    F->start[0] = asInteger(VECTOR_ELT(setup, XTX_SETUP_INTERCEPT));
    for (int t = 0; t < F->nt; t++) F->start[t + 1] = F->start[t] + count[t];
    F->converted = NULL;
}

static void colfill_column(colfill *F, int col, double *dst)
{
    int n = F->n, nv = F->nv;
    if (col < 0 || col >= F->start[F->nt]) error("column index out of bounds");
    int t = F->assign[col] - 1;
    if (t < 0) {
        for (int r = 0; r < n; r++) dst[r] = 1.0;
        return;
    }
    int rem = col - F->start[t], first = 1;
    for (int i = 0; i < nv; i++) {
        int f = F->fac[i + (R_xlen_t) t * nv];
        if (!f || !F->width[i]) continue;
        SEXP v = VECTOR_ELT(F->vars, i);
        if (F->nlevs[i]) {
            SEXP cm = VECTOR_ELT(VECTOR_ELT(F->setup, f == 1 ? XTX_SETUP_CONTR1 : XTX_SETUP_CONTR2), i);
            int nr = xtx_cm_nrow(cm), nc = xtx_cm_ncol(cm), adj = isLogical(v);
            const int *codes = adj ? LOGICAL(v) : INTEGER(v);
            if (xtx_is_cmap(cm)) {
                if (first) firstfactor_map(dst, n, n, 0, INTEGER_RO(cm), rem % nc, 1, codes, adj);
                else addfactor_map(dst, n, n, 1, INTEGER_RO(cm), rem % nc, 1, codes, adj);
            } else {
                const double *c = REAL_RO(cm) + (R_xlen_t) (rem % nc) * nr;
                if (first) firstfactor(dst, n, n, 0, c, nr, 1, codes, adj);
                else addfactor(dst, n, n, 1, c, nr, 1, codes, adj);
            }
            rem /= nc;
        } else {
            int nc = F->width[i];
            R_xlen_t offset = (R_xlen_t) (rem % nc) * n;
            const double *c;
            if (TYPEOF(v) == INTSXP) {
                if (!F->converted) F->converted = (double *) R_alloc(n, sizeof(double));
                const int *iv = INTEGER(v) + offset;
                for (int r = 0; r < n; r++)
                    F->converted[r] = iv[r] == NA_INTEGER ? NA_REAL : (double) iv[r];
                c = F->converted;
            } else {
                c = REAL(v) + offset;
            }
            if (first) firstvar(dst, n, n, 0, c, n, 1);
            else addvar(dst, n, n, 1, c, n, 1);
            rem /= nc;
        }
        first = 0;
    }
}

/* Fill only the requested columns. */
SEXP xtx_fill_columns(SEXP setup, SEXP vars, SEXP cols)
{
    colfill F;
    colfill_init(&F, setup, vars);
    int k = LENGTH(cols);
    SEXP out = PROTECT(allocMatrix(REALSXP, F.n, k));
    for (int j = 0; j < k; j++)
        colfill_column(&F, INTEGER(cols)[j] - 1, REAL(out) + (R_xlen_t) j * F.n);
    UNPROTECT(1);
    return out;
}

/* Compressed sparse column form of the matrix of a plain design:
   list(p, i, x), 0-based. Each column is filled as by xtx_fill_columns()
   (the values of the dense matrix, bit for bit), then its exact zeros (+0
   and -0) are dropped, as as(<matrix>, "CsparseMatrix") does; NA and NaN
   are kept. One pass over the columns, with one dense column at a time;
   the entries grow in buffers, copied once into the result. */
SEXP xtx_sparse_columns(SEXP setup, SEXP vars)
{
    colfill F;
    colfill_init(&F, setup, vars);
    int n = F.n, p = LENGTH(VECTOR_ELT(setup, XTX_SETUP_XNAMES));
    double *col = (double *) R_alloc(n > 0 ? n : 1, sizeof(double));
    SEXP colp = PROTECT(allocVector(INTSXP, (R_xlen_t) p + 1));
    int *cp = INTEGER(colp);
    size_t cap = (size_t) n > 1024 ? (size_t) n : 1024, nnz = 0;
    int *ii = (int *) malloc(cap * sizeof(int));
    double *xx = (double *) malloc(cap * sizeof(double));
    if (!ii || !xx) { free(ii); free(xx); error("cannot allocate the sparse matrix"); }
    cp[0] = 0;
    for (int j = 0; j < p; j++) {
        colfill_column(&F, j, col);
        if (nnz + (size_t) n > cap) {
            while (nnz + (size_t) n > cap) cap *= 2;
            int *ii2 = (int *) realloc(ii, cap * sizeof(int));
            if (ii2) ii = ii2;
            double *xx2 = ii2 ? (double *) realloc(xx, cap * sizeof(double)) : NULL;
            if (!ii2 || !xx2) { free(ii); free(xx); error("cannot allocate the sparse matrix"); }
            xx = xx2;
        }
        for (int r = 0; r < n; r++) {
            double v = col[r];
            if (v == 0.0) continue;
            ii[nnz] = r;
            xx[nnz] = v;
            nnz++;
        }
        if (nnz > INT_MAX) {
            free(ii); free(xx);
            error("the sparse matrix would have more than %d non-zero entries", INT_MAX);
        }
        cp[j + 1] = (int) nnz;
    }
    SEXP ri = PROTECT(allocVector(INTSXP, (R_xlen_t) nnz));
    SEXP rx = PROTECT(allocVector(REALSXP, (R_xlen_t) nnz));
    if (nnz) {
        memcpy(INTEGER(ri), ii, nnz * sizeof(int));
        memcpy(REAL(rx), xx, nnz * sizeof(double));
    }
    free(ii);
    free(xx);
    SEXP out = PROTECT(allocVector(VECSXP, 3));
    SET_VECTOR_ELT(out, 0, colp);
    SET_VECTOR_ELT(out, 1, ri);
    SET_VECTOR_ELT(out, 2, rx);
    UNPROTECT(4);
    return out;
}

/* Plain-C view of the variables, built on the main thread so the threaded
   fill never calls the R API (REAL()/INTEGER() can allocate for ALTREP). */
typedef struct {
    const int *code;      /* factor or logical codes, or NULL */
    const double *num;    /* numeric values, or NULL */
    int adj, ncol;
    const double *c[3];   /* contrast matrices for fik = 1, 2 */
    const int *m[3];      /* or their index maps */
    int nrc[3], ncc[3];
} fillvar;

static void fill_rows(double *rx, R_xlen_t n, int r0, int nr, int intrcept,
		      int nVar, int nterms, int rhs_response, const int *factors,
		      const int *nlevs, const int *columns, const int *count,
		      const fillvar *fv)
{
    int jstart, jnext;
    if ((jnext = jstart = intrcept) != 0)
	for (int i = 0; i < nr; i++)
	    rx[r0 + i] = 1.0;

    for (int k = 0; k < nterms; k++) {
	if (k == rhs_response) continue;
	/* A term with no columns (e.g. an interaction with a zero-column
	   matrix) writes nothing.  R's own routine still writes the other
	   variables' columns here, past the end of the matrix. */
	if (count[k] == 0) continue;
	for (int i = 0; i < nVar; i++) {
	    if (columns[i] == 0)
		continue;
	    int fik = factors[i + k * nVar];
	    if (!fik) continue;
	    const fillvar *v = &fv[i];
	    double *base = &rx[jstart * n + r0];
	    if (jnext == jstart) {
		if (nlevs[i] > 0) {
		    if (v->m[fik])
			firstfactor_map(base, n, nr, jnext - jstart, v->m[fik], 0, v->ncc[fik], v->code + r0, v->adj);
		    else
			firstfactor(base, n, nr, jnext - jstart, v->c[fik],
				    v->nrc[fik], v->ncc[fik], v->code + r0, v->adj);
		    jnext = jnext + v->ncc[fik];
		}
		else {
		    firstvar(base, n, nr, jnext - jstart, v->num + r0, n, v->ncol);
		    jnext = jnext + v->ncol;
		}
	    }
	    else {
		if (nlevs[i] > 0) {
		    if (v->m[fik])
			addfactor_map(base, n, nr, jnext - jstart, v->m[fik], 0, v->ncc[fik], v->code + r0, v->adj);
		    else
			addfactor(base, n, nr, jnext - jstart, v->c[fik],
				  v->nrc[fik], v->ncc[fik], v->code + r0, v->adj);
		    jnext = jnext + (jnext - jstart) * (v->ncc[fik] - 1);
		}
		else {
		    addvar(base, n, nr, jnext - jstart, v->num + r0, n, v->ncol);
		    jnext = jnext + (jnext - jstart) * (v->ncol - 1);
		}
	    }
	}
	jstart = jnext;
    }
}

#define FILL_CHUNK 4096

/* .Call(C_xtx_fill, setup, vars, nthreads)
 * `vars` is the list given to R's C routine (it carries the row names). */
SEXP xtx_fill(SEXP setup, SEXP vars, SEXP nthreads_)
{
    SEXP factors = VECTOR_ELT(setup, XTX_SETUP_FACTORS),
	contr1 = VECTOR_ELT(setup, XTX_SETUP_CONTR1),
	contr2 = VECTOR_ELT(setup, XTX_SETUP_CONTR2);
    const int *nlevs = INTEGER(VECTOR_ELT(setup, XTX_SETUP_NLEVS)),
	*columns = INTEGER(VECTOR_ELT(setup, XTX_SETUP_COLUMNS)),
	*count = INTEGER(VECTOR_ELT(setup, XTX_SETUP_COUNT));
    int rhs_response = asInteger(VECTOR_ELT(setup, XTX_SETUP_RHS_RESPONSE)),
	intrcept = asInteger(VECTOR_ELT(setup, XTX_SETUP_INTERCEPT)),
	nVar = asInteger(VECTOR_ELT(setup, XTX_SETUP_NVAR)),
	nterms = asInteger(VECTOR_ELT(setup, XTX_SETUP_NTERMS)),
	nthreads = asInteger(nthreads_);
    SEXP xnames = VECTOR_ELT(setup, XTX_SETUP_XNAMES),
	assign = VECTOR_ELT(setup, XTX_SETUP_ASSIGN);
    int nc = LENGTH(xnames);
    const int *fac = nterms > 0 ? INTEGER(factors) : NULL;

    int n = nrows(VECTOR_ELT(vars, 0));
    SEXP rnames = PROTECT(getAttrib(vars, R_RowNamesSymbol));
    SEXP variable = PROTECT(xtx_vars(setup, vars));

    /* Which variables does the fill read? */
    fillvar *fv = (fillvar *) R_alloc(nVar > 0 ? nVar : 1, sizeof(fillvar));
    for (int i = 0; i < nVar; i++) {
	fillvar *v = &fv[i];
	memset(v, 0, sizeof(fillvar));
	int used = 0;
	for (int k = 0; k < nterms; k++)
	    if (k != rhs_response && fac[i + k * nVar]) used = 1;
	if (!used || columns[i] == 0) continue;
	SEXP var_i = VECTOR_ELT(variable, i);
	v->ncol = ncols(var_i);
	if (nlevs[i] > 0) {
	    v->code = INTEGER(var_i);
	    v->adj = isLogical(var_i) ? 1 : 0;
	    for (int f = 1; f <= 2; f++) {
		SEXP cm = VECTOR_ELT(f == 1 ? contr1 : contr2, i);
		if (cm == R_NilValue) continue;
		if (xtx_is_cmap(cm)) v->m[f] = INTEGER(cm);
		else v->c[f] = REAL(cm);
		v->nrc[f] = xtx_cm_nrow(cm);
		v->ncc[f] = xtx_cm_ncol(cm);
	    }
	} else {
	    v->num = REAL(var_i);
	}
    }

    SEXP x = PROTECT(allocMatrix(REALSXP, n, nc));
    double *rx = REAL(x);
    /* One thread: a single chunk, as R does. Several threads: a few chunks
       per thread, each at least FILL_CHUNK rows. */
    nthreads = xtx_worker_count(nthreads, n);
    int chunk = n > 0 ? n : 1;
    if (nthreads > 1) {
	int target = (int) xtx_block_count(xtx_block_count(n, nthreads), 4);
	chunk = target > FILL_CHUNK ? target : FILL_CHUNK;
    }
    int nchunks = (int) xtx_block_count(n, chunk);
    nthreads = xtx_worker_count(nthreads, nchunks);

    if (nthreads == 1) {
	/* outside any parallel region, so the compiler sees R's plain loop */
	if (n > 0)
	    fill_rows(rx, n, 0, n, intrcept, nVar, nterms, rhs_response, fac,
		      nlevs, columns, count, fv);
    } else {
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static)
#endif
	for (int ch = 0; ch < nchunks; ch++) {
	    int r0 = (int) ((R_xlen_t) ch * chunk);
	    int nr = n - r0 < chunk ? n - r0 : chunk;
	    fill_rows(rx, n, r0, nr, intrcept, nVar, nterms, rhs_response, fac,
		      nlevs, columns, count, fv);
	}
    }

    SEXP tnames = PROTECT(allocVector(VECSXP, 2));
    SET_VECTOR_ELT(tnames, 0, rnames);
    SET_VECTOR_ELT(tnames, 1, xnames);
    setAttrib(x, R_DimNamesSymbol, tnames);
    setAttrib(x, install("assign"), assign);
    UNPROTECT(4);
    return x;
}
