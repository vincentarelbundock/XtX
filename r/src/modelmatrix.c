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
#ifdef _OPENMP
/* Rinternals.h defines match, which breaks LLVM's OpenMP pragmas. */
#include <omp.h>
#endif
#include <R.h>
#include <Rinternals.h>
#include "xtx.h"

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

static SEXP cmap_new(SEXP factor, int base)
{
    SEXP levels = PROTECT(getAttrib(factor, R_LevelsSymbol));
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
    UNPROTECT(3);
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
    SEXP out = fn == tr ? cmap_new(x, 0) : R_NilValue;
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
    [XTX_SETUP_LEN] = ""
};

/* .Call(C_xtx_setup, terms, vars, rho)
 * The body follows R's modelmatrix() up to (but excluding) the allocation
 * of the design matrix. */
SEXP xtx_setup(SEXP terms, SEXP vars, SEXP rho)
{
    SEXP factors, vnames, assign, xnames, count, contr1, contr2, nlevs,
	ordered, columns, variable, var_i, expr, x;
    int first, i, j, k, kk, ll, n, nc, nterms, nVar;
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
		    SET_VECTOR_ELT(contr2, i, cmap_new(VECTOR_ELT(variable, i), -1));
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
    UNPROTECT(13);
    return out;
}

/* An element of an R list by name (NULL: none). */
SEXP xtx_field(SEXP x, const char *name)
{
    SEXP names = getAttrib(x, R_NamesSymbol);
    for (int i = 0; i < length(names); i++)
	if (!strcmp(CHAR(STRING_ELT(names, i)), name)) return VECTOR_ELT(x, i);
    return R_NilValue;
}

static void bad_design(const char *why)
{
    error("internal error: a design that is not valid: %s", why);
}

static const int *setup_ints(SEXP setup, int slot, R_xlen_t len)
{
    SEXP v = VECTOR_ELT(setup, slot);
    if (TYPEOF(v) != INTSXP || XLENGTH(v) != len) bad_design("its set-up");
    return INTEGER_RO(v);
}

/* The one place where a design of R, a list with its set-up (xtx_setup()) and
   its variables, is read and checked: the fill and the kernels then read as
   many cells as the set-up says, without looking.  The codes of the factors
   are not checked: a code without a level gives NA (LEVEL() below, level_of()
   in core/rows.c). */
void xtx_read_design(xtx_design *D, SEXP x)
{
    SEXP setup = TYPEOF(x) == VECSXP ? xtx_field(x, "setup") : R_NilValue;
    if (TYPEOF(setup) != VECSXP || XLENGTH(setup) != XTX_SETUP_LEN) bad_design("no set-up");
    SEXP vars = D->vars = xtx_field(x, "vars");
    D->setup = setup;
    D->intercept = *setup_ints(setup, XTX_SETUP_INTERCEPT, 1);
    int nv = D->nvar = *setup_ints(setup, XTX_SETUP_NVAR, 1), nt = D->nterms = *setup_ints(setup, XTX_SETUP_NTERMS, 1);
    if (nv < 0 || nt < 0) bad_design("its set-up");
    D->factors = nt > 0 ? setup_ints(setup, XTX_SETUP_FACTORS, (R_xlen_t) nv * nt) : NULL;
    D->nlevs = setup_ints(setup, XTX_SETUP_NLEVS, nv);
    D->columns = setup_ints(setup, XTX_SETUP_COLUMNS, nv);
    D->count = setup_ints(setup, XTX_SETUP_COUNT, nt);
    D->p = LENGTH(VECTOR_ELT(setup, XTX_SETUP_XNAMES));
    D->assign = setup_ints(setup, XTX_SETUP_ASSIGN, D->p);
    for (int f = 1; f <= 2; f++) {
	D->contr[f] = VECTOR_ELT(setup, f == 1 ? XTX_SETUP_CONTR1 : XTX_SETUP_CONTR2);
	if (TYPEOF(D->contr[f]) != VECSXP || XLENGTH(D->contr[f]) != nv) bad_design("its contrasts");
    }
    if (TYPEOF(vars) != VECSXP || XLENGTH(vars) < 1 || XLENGTH(vars) < nv) bad_design("it lacks a variable of its terms");
    D->n = nrows(VECTOR_ELT(vars, 0));

    /* used[i]: how the terms with columns use variable i (1 and 2: with
       contrasts and with a column for each level, as in `factors`) */
    char *used = (char *) R_alloc((size_t) nv + 1, 1);
    memset(used, 0, (size_t) nv + 1);
    D->used = used;
    double p = D->intercept != 0;
    for (int k = 0; k < nt; k++) {
	if (D->count[k] <= 0) continue;
	const int *f = D->factors + (R_xlen_t) k * nv;
	double width = 1;
	for (int i = 0; i < nv; i++) {
	    if (!f[i]) continue;
	    if (f[i] < 0 || f[i] > 2) bad_design("its terms");
	    used[i] |= (char) f[i];
	    width *= D->nlevs[i] > 0 ? xtx_cm_ncol(VECTOR_ELT(D->contr[f[i]], i)) : D->columns[i];
	}
	if (width != D->count[k]) bad_design("the number of columns of a term");
	p += width;
    }
    if (p != D->p) bad_design("its number of columns");
    for (int i = 0; i < nv; i++) {
	if (!used[i]) continue;
	SEXP v = VECTOR_ELT(vars, i);
	int codes = D->nlevs[i] > 0;
	if (nrows(v) != D->n || (codes ? TYPEOF(v) != INTSXP && TYPEOF(v) != LGLSXP :
				 (TYPEOF(v) != REALSXP && TYPEOF(v) != INTSXP) || ncols(v) != D->columns[i]))
	    bad_design("a variable does not have the size of its design");
	for (int f = 1; f <= 2 && codes; f++) {
	    if (!(used[i] & f)) continue;
	    SEXP m = VECTOR_ELT(D->contr[f], i);
	    if (!xtx_is_cmap(m)) {
		if (!isReal(m) || !isMatrix(m)) bad_design("its contrasts");
		continue;
	    }
	    const int *map = INTEGER_RO(m);
	    int nc = xtx_cm_ncol(m), most = -1;
	    for (int l = 0; l < LENGTH(m); l++) if (map[l] > most) most = map[l];
	    if (most >= nc) bad_design("its contrasts");
	}
    }
}

/* The variables as the fill and the kernels read them: numeric (non-factor
   integer or double) variables coerced to double, exactly as R does.  A
   variable that no term uses (the response) is not read: it is left as it
   is, without a coerced copy at every call. */
SEXP xtx_design_vars(const xtx_design *D)
{
    SEXP variable = PROTECT(allocVector(VECSXP, D->nvar));
    for (int i = 0; i < D->nvar; i++) {
	SEXP v = VECTOR_ELT(D->vars, i);
	if (D->used[i] && !D->nlevs[i] && TYPEOF(v) != REALSXP) v = coerceVector(v, REALSXP);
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

/* The 0-based level of a code. NA and the codes outside the levels, which only
   a malformed factor has, wrap to values above any level: one comparison finds
   both, and the cell is NA, as in the row kernels (level_of() in core/rows.c). */
#define LEVEL(code, adj) ((unsigned) (code) - 1u + (unsigned) (adj))

static void firstfactor(double *x, R_xlen_t ldx, int nr, int ncx,
			const double *c, int nrc, int ncc, const int *v, int adj)
{
    for (int j = 0; j < ncc; j++) {
	double *xj = &x[j * ldx];
	const double *cj = &c[j * (R_xlen_t)nrc];
	XTX_UNROLL
	for (int i = 0; i < nr; i++)
	    xj[i] = LEVEL(v[i], adj) < (unsigned) nrc ? cj[LEVEL(v[i], adj)] : NA_REAL;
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
		yj[i] = LEVEL(v[i], adj) < (unsigned) nrc ? ck[LEVEL(v[i], adj)] * xj[i] : NA_REAL;
	}
    }
}

/* firstfactor() and addfactor() of an index map of nrc levels (columns
   j0 .. j0 + ncc - 1 of its matrix): the entry of a level is 1 in its column
   and 0 elsewhere, with the same operations as on the matrix.

   A column of the map is first written as a table over the levels (nrc
   doubles), and the cells read the table, as firstfactor() and addfactor()
   read a column of the matrix: comparing the map for each cell takes about
   twice as long. The cells compare the map when there is no table: in a
   block with fewer rows than the map has levels, where writing a table for
   each column would cost more than the cells, or without memory. */
static double *map_table(int nrc, int nr)
{
    return nrc <= nr ? (double *) malloc((size_t) nrc * sizeof(double)) : NULL;
}

static void map_column(double *tab, const int *map, int nrc, int col)
{
    for (int a = 0; a < nrc; a++)
	tab[a] = map[a] == col ? 1.0 : 0.0;
}

static void firstfactor_map(double *x, R_xlen_t ldx, int nr, int ncx,
			    const int *map, int nrc, int j0, int ncc, const int *v, int adj)
{
    double *tab = map_table(nrc, nr);
    for (int j = 0; j < ncc; j++) {
	double *xj = &x[j * ldx];
	if (tab) {
	    map_column(tab, map, nrc, j0 + j);
	    XTX_UNROLL
	    for (int i = 0; i < nr; i++)
		xj[i] = LEVEL(v[i], adj) < (unsigned) nrc ? tab[LEVEL(v[i], adj)] : NA_REAL;
	} else {
	    for (int i = 0; i < nr; i++)
		xj[i] = LEVEL(v[i], adj) < (unsigned) nrc ? (map[LEVEL(v[i], adj)] == j0 + j ? 1.0 : 0.0) : NA_REAL;
	}
    }
    free(tab);
}

static void addfactor_map(double *x, R_xlen_t ldx, int nr, int ncx,
			  const int *map, int nrc, int j0, int ncc, const int *v, int adj)
{
    double *tab = map_table(nrc, nr);
    for (int k = ncc - 1; k >= 0; k--) {
	if (tab) map_column(tab, map, nrc, j0 + k);
	for (int j = 0; j < ncx; j++) {
	    double *xj = &x[j * ldx];
	    double *yj = &x[(k * (R_xlen_t)ncx + j) * ldx];
	    if (tab) {
		XTX_UNROLL
		for (int i = 0; i < nr; i++)
		    yj[i] = LEVEL(v[i], adj) < (unsigned) nrc ? tab[LEVEL(v[i], adj)] * xj[i] : NA_REAL;
	    } else {
		for (int i = 0; i < nr; i++)
		    yj[i] = LEVEL(v[i], adj) < (unsigned) nrc ? (map[LEVEL(v[i], adj)] == j0 + k ? 1.0 : 0.0) * xj[i] : NA_REAL;
	    }
	}
    }
    free(tab);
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

/* One row range of a dense column into dst, with the operations
   of the dense fill in the same order (including their handling of missing
   codes). Within a term the first variable's column varies fastest; start
   holds the first column of each term. converted is scratch for integer
   numeric variables (allocated for the first, largest range). */
typedef struct {
    xtx_design D;
    int *start;
    double *converted;
} colfill;

static void colfill_init(colfill *F, SEXP x)
{
    const xtx_design *D = &F->D;
    xtx_read_design(&F->D, x);
    F->start = (int *) R_alloc((size_t) D->nterms + 1, sizeof(int));
    F->start[0] = D->intercept;
    for (int t = 0; t < D->nterms; t++) F->start[t + 1] = F->start[t] + D->count[t];
    F->converted = NULL;
}

static void colfill_column(colfill *F, int col, int r0, int rows, double *dst)
{
    const xtx_design *D = &F->D;
    int n = D->n, nv = D->nvar;
    if (col < 0 || col >= D->p) error("column index out of bounds");
    int t = D->assign[col] - 1;
    if (t < 0) {
        for (int r = 0; r < rows; r++) dst[r] = 1.0;
        return;
    }
    int rem = col - F->start[t], first = 1;
    for (int i = 0; i < nv; i++) {
        int f = D->factors[i + (R_xlen_t) t * nv];
        if (!f) continue;
        SEXP v = VECTOR_ELT(D->vars, i);
        if (D->nlevs[i]) {
            SEXP cm = VECTOR_ELT(D->contr[f], i);
            int nr = xtx_cm_nrow(cm), nc = xtx_cm_ncol(cm), adj = isLogical(v);
            const int *codes = (adj ? LOGICAL(v) : INTEGER(v)) + r0;
            if (xtx_is_cmap(cm)) {
                if (first) firstfactor_map(dst, n, rows, 0, INTEGER_RO(cm), nr, rem % nc, 1, codes, adj);
                else addfactor_map(dst, n, rows, 1, INTEGER_RO(cm), nr, rem % nc, 1, codes, adj);
            } else {
                const double *c = REAL_RO(cm) + (R_xlen_t) (rem % nc) * nr;
                if (first) firstfactor(dst, n, rows, 0, c, nr, 1, codes, adj);
                else addfactor(dst, n, rows, 1, c, nr, 1, codes, adj);
            }
            rem /= nc;
        } else {
            int nc = D->columns[i];
            R_xlen_t offset = (R_xlen_t) (rem % nc) * n + r0;
            const double *c;
            if (TYPEOF(v) == INTSXP) {
                if (!F->converted) F->converted = (double *) R_alloc(rows, sizeof(double));
                const int *iv = INTEGER(v) + offset;
                for (int r = 0; r < rows; r++)
                    F->converted[r] = iv[r] == NA_INTEGER ? NA_REAL : (double) iv[r];
                c = F->converted;
            } else {
                c = REAL(v) + offset;
            }
            if (first) firstvar(dst, n, rows, 0, c, n, 1);
            else addvar(dst, n, rows, 1, c, n, 1);
            rem /= nc;
        }
        first = 0;
    }
}

/* Check for interrupts after about 4M output cells per worker. Tests
   lower the chunk size to exercise batch boundaries on small matrices. */
#define FILL_CHUNK (XTX_RED_MIN_ROWS > 1 ? XTX_RED_MIN_ROWS / 2 : 1)
#define FILL_CELLS ((FILL_CHUNK < 4096 ? FILL_CHUNK : 4096) * 1024)

/* Fill only the requested columns. */
SEXP xtx_fill_columns(SEXP x, SEXP cols)
{
    colfill F;
    colfill_init(&F, x);
    int k = LENGTH(cols), n = F.D.n;
    SEXP out = PROTECT(allocMatrix(REALSXP, n, k));
    int cells = (int) FILL_CELLS;
    int batch = (int) xtx_block_count(cells, n > 0 ? n : 1);
    for (int j = 0; j < k; j++) {
        int col = INTEGER(cols)[j] - 1;
        double *dst = REAL(out) + (R_xlen_t) j * n;
        int r0 = 0;
        do {
            int rows = n - r0 < cells ? n - r0 : cells;
            colfill_column(&F, col, r0, rows, dst + r0);
            r0 += rows;
            if (r0 < n || (j + 1) % batch == 0) R_CheckUserInterrupt();
        } while (r0 < n);
    }
    UNPROTECT(1);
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
			firstfactor_map(base, n, nr, jnext - jstart, v->m[fik], v->nrc[fik], 0, v->ncc[fik], v->code + r0, v->adj);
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
			addfactor_map(base, n, nr, jnext - jstart, v->m[fik], v->nrc[fik], 0, v->ncc[fik], v->code + r0, v->adj);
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

/* .Call(C_xtx_fill, x, nthreads)
 * The variables of x, the list given to R's C routine, carry the row names. */
SEXP xtx_fill(SEXP design, SEXP nthreads_)
{
    xtx_design D;
    xtx_read_design(&D, design);
    const int *nlevs = D.nlevs, *columns = D.columns, *count = D.count, *fac = D.factors;
    int rhs_response = asInteger(VECTOR_ELT(D.setup, XTX_SETUP_RHS_RESPONSE)), intrcept = D.intercept,
	nVar = D.nvar, nterms = D.nterms, nthreads = asInteger(nthreads_), nc = D.p, n = D.n;
    SEXP rnames = PROTECT(getAttrib(D.vars, R_RowNamesSymbol));
    SEXP variable = PROTECT(xtx_design_vars(&D));

    fillvar *fv = (fillvar *) R_alloc(nVar > 0 ? nVar : 1, sizeof(fillvar));
    for (int i = 0; i < nVar; i++) {
	fillvar *v = &fv[i];
	memset(v, 0, sizeof(fillvar));
	if (!D.used[i]) continue;
	SEXP var_i = VECTOR_ELT(variable, i);
	v->ncol = ncols(var_i);
	if (nlevs[i] > 0) {
	    v->code = INTEGER(var_i);
	    v->adj = isLogical(var_i) ? 1 : 0;
	    for (int f = 1; f <= 2; f++) {
		if (!(D.used[i] & f)) continue;
		SEXP cm = VECTOR_ELT(D.contr[f], i);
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
    /* Each batch joins its workers before the main thread calls R.
       Even a very wide matrix must fit at least one row per worker. */
    nthreads = xtx_worker_count(nthreads, xtx_block_count(n, FILL_CHUNK));
    R_xlen_t batch = xtx_block_count(FILL_CELLS, nc > 0 ? nc : 1) * nthreads;
    for (R_xlen_t start = 0; start < n && nc > 0; start += batch) {
	int rows = (int) (n - start < batch ? n - start : batch);
	if (nthreads == 1) {
	    fill_rows(rx, n, (int) start, rows, intrcept, nVar, nterms, rhs_response,
		      fac, nlevs, columns, count, fv);
	} else {
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static)
#endif
	    for (int t = 0; t < nthreads; t++) {
		int lo = (int) xtx_chunk_start(rows, nthreads, t, 1);
		int hi = (int) xtx_chunk_start(rows, nthreads, t + 1, 1);
		if (hi > lo)
		    fill_rows(rx, n, (int) start + lo, hi - lo, intrcept, nVar, nterms,
			      rhs_response, fac, nlevs, columns, count, fv);
	    }
	}
	if (XLENGTH(x) >= FILL_CELLS) R_CheckUserInterrupt();
    }

    SEXP tnames = PROTECT(allocVector(VECSXP, 2));
    SET_VECTOR_ELT(tnames, 0, rnames);
    SET_VECTOR_ELT(tnames, 1, VECTOR_ELT(D.setup, XTX_SETUP_XNAMES));
    setAttrib(x, R_DimNamesSymbol, tnames);
    setAttrib(x, install("assign"), VECTOR_ELT(D.setup, XTX_SETUP_ASSIGN));
    UNPROTECT(4);
    return x;
}
