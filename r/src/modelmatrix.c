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
 *  same order as R.  xtx_fill() allocates the matrix, and xtx_core_fill()
 *  fills it with the floating point operations of R, cell by cell: only the
 *  order in which cells are visited changes (blocks of rows, optionally on
 *  several threads), so the result is bitwise identical.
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
#include "structured.h"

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

/* R skips a piece that would overflow the name and continues with the
   next piece. For an unnamed column it reserves ten bytes for the index. */
static char *append_name(char *p, const char *end, const char *str)
{
    size_t len = strlen(str);
    if (len >= (size_t) (end - p)) {
	warning(_("term names will be truncated"));
	return p;
    }
    memcpy(p, str, len);
    return p + len;
}

static char *append_index(char *p, const char *end, int i)
{
    if (end - p <= 10) {
	warning(_("term names will be truncated"));
	return p;
    }
    return p + snprintf(p, 11, "%d", i);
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

/* Only the variables in this term contribute to its column names. Their
   widths and suffixes are constant across the expansion of the term. */
typedef struct {
    int var, width, suffix;
    SEXP names;
} namepart;

/* Names of the elements of the list returned by xtx_setup() (slots in xtx.h). */
static const char *setup_names[XTX_SETUP_LEN + 1] = {
    [XTX_SETUP_SCHEMA] = "schema", [XTX_SETUP_CONTR1] = "contr1",
    [XTX_SETUP_CONTR2] = "contr2", [XTX_SETUP_NLEVS] = "nlevs",
    [XTX_SETUP_COLUMNS] = "columns", [XTX_SETUP_COUNT] = "count",
    [XTX_SETUP_RHS_RESPONSE] = "rhs_response", [XTX_SETUP_INTERCEPT] = "intercept",
    [XTX_SETUP_XNAMES] = "xnames", [XTX_SETUP_ASSIGN] = "assign",
    [XTX_SETUP_NVAR] = "nVar", [XTX_SETUP_NTERMS] = "nterms",
    [XTX_SETUP_LEN] = ""
};

/* A custom contrast can return a matrix held by the caller. Coercion
   alone can retain its storage, including mutable ALTREP backing. */
static void own_contrast(SEXP contrasts, int i)
{
    SEXP m = VECTOR_ELT(contrasts,i);
    if (isNull(m) || xtx_is_cmap(m)) return;
    SEXP values = PROTECT(coerceVector(m, REALSXP));
    R_xlen_t n = XLENGTH(values);
    SEXP copy = PROTECT(allocVector(REALSXP,n));
    if (n) memcpy(REAL(copy), REAL_RO(values), (size_t)n * sizeof(double));
    DUPLICATE_ATTRIB(copy, values);
    SET_VECTOR_ELT(contrasts,i,copy);
    UNPROTECT(2);
}

/* .Call(C_xtx_setup, terms, vars, rho)
 * The body follows R's modelmatrix() up to (but excluding) the allocation
 * of the design matrix. */
SEXP xtx_setup(SEXP terms, SEXP vars, SEXP rho)
{
    SEXP factors, vnames, assign, xnames, count, contr1, contr2, nlevs,
	ordered, columns, variable, var_i, expr;
    int i, j, k, n, nc, nterms, nVar;
    int intrcept, risponse, rhs_response;
    double dk, dnc;
    char buf[BUFSIZE];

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

    /* Count nonzero references while computing widths, then record them
       in term order as we build column names. Keep no incidence matrix. */
    const char *schema_names[] = {"offset", "slot", "selector", ""};
    SEXP schema = PROTECT(mkNamed(VECSXP, schema_names));
    int *offset = INTEGER(SET_VECTOR_ELT(schema, 0, allocVector(INTSXP, (R_xlen_t)nterms + 1)));
    offset[0] = 0;
    PROTECT(count = allocVector(INTSXP, nterms));
    if (intrcept)
	dnc = 1;
    else
	dnc = 0;
    for (j = 0; j < nterms; j++) {
	offset[j+1] = offset[j];
	if (j == rhs_response) {
	    warning(_("the response appeared on the right-hand side and was dropped"));
	    INTEGER(count)[j] = 0;
	    continue;
	}
	dk = 1;
	for (i = 0; i < nVar; i++) {
	    if (INTEGER(factors)[i + j * nVar]) {
                if (offset[j+1] == INT_MAX) error("Too many term components.");
                offset[j+1]++;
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
        if (dk == 0) offset[j+1] = offset[j];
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

    int *slot = INTEGER(SET_VECTOR_ELT(schema, 1, allocVector(INTSXP, offset[nterms])));
    int *selector = INTEGER(SET_VECTOR_ELT(schema, 2, allocVector(INTSXP, offset[nterms])));
    namepart *parts = (namepart *) R_alloc(nVar, sizeof(namepart));
    for (j = 0; j < nterms; j++) {
	int size = INTEGER(count)[j];
	if (!size) continue;
	const int *term = INTEGER(factors) + (R_xlen_t) j * nVar;
	int nparts = 0;
	for (i = 0; i < nVar; i++)
	    if (term[i]) {
                slot[offset[j] + nparts] = i;
                selector[offset[j] + nparts] = term[i];
                parts[nparts++].var = i;
            }

	for (int kk = 0; kk < size; kk++) {
	    int indx = kk;
	    char *p = buf;
	    for (int a = 0; a < nparts; a++) {
		namepart *part = &parts[a];
		i = part->var;
		if (a) p = append_name(p, buf + BUFSIZE, ":");
		/* Resolve each part on its first use so an invalid variable
		   still errors after any warnings from preceding parts. */
		if (kk == 0) {
		    var_i = VECTOR_ELT(variable, i);
		    if (isFactor(var_i) || isLogical(var_i)) {
			SEXP cm = VECTOR_ELT(term[i] == 1 ? contr1 : contr2, i);
			part->names = xtx_is_cmap(cm) ? getAttrib(cm, install("colnames")) : ColumnNames(cm);
			part->width = xtx_cm_ncol(cm);
			part->suffix = 1;
		    } else if (isComplex(var_i)) {
			error(_("complex variables are not currently allowed in model matrices"));
		    } else if (isNumeric(var_i)) {
			part->names = ColumnNames(var_i);
			part->width = INTEGER(columns)[i];
			part->suffix = part->width > 1;
		    } else
			error(_("variables of type '%s' are not allowed in model matrices"),
			      type_name(var_i));
		}
		p = append_name(p, buf + BUFSIZE, translateChar(STRING_ELT(vnames, i)));
		if (part->suffix) {
		    int col = indx % part->width;
		    if (part->names == R_NilValue)
			p = append_index(p, buf + BUFSIZE, col + 1);
		    else
			p = append_name(p, buf + BUFSIZE, translateChar(STRING_ELT(part->names, col)));
		}
		indx /= part->width;
	    }
	    *p = '\0';
	    SET_STRING_ELT(xnames, k++, mkChar(buf));
	}
    }

    for (i = 0; i < nVar; i++) {
        own_contrast(contr1, i);
        own_contrast(contr2, i);
    }

    SEXP out = PROTECT(mkNamed(VECSXP, setup_names));
    SET_VECTOR_ELT(out, XTX_SETUP_SCHEMA, schema);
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
    UNPROTECT(14);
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
   are not checked: a code without a level gives NA (xtx_core_fill(), level_of()
   in core/rows.c).

   cols: NULL, or the k columns (1-based) that xtx_fill() needs. Then only their
   terms are read and checked, so that one column of a wide design costs no
   more than it has terms and variables; at: the columns in a design of the
   intercept and these terms. */
static void read_design(xtx_design *D, SEXP x, const int *cols, int k, int *at)
{
    SEXP setup = TYPEOF(x) == VECSXP ? xtx_layout(xtx_field(x, "setup")) : R_NilValue;
    if (TYPEOF(setup) != VECSXP || XLENGTH(setup) != XTX_SETUP_LEN) bad_design("no set-up");
    SEXP frame = xtx_field(x, "vars");
    SEXP vars = D->vars = xtx_frame_vars(frame);
    D->slots = xtx_frame_slots(frame);
    D->setup = setup;
    D->intercept = *setup_ints(setup, XTX_SETUP_INTERCEPT, 1);
    int nv = D->nvar = *setup_ints(setup, XTX_SETUP_NVAR, 1), nt = D->nterms = *setup_ints(setup, XTX_SETUP_NTERMS, 1);
    if (nv < 0 || nt < 0) bad_design("its set-up");
    SEXP schema = VECTOR_ELT(setup, XTX_SETUP_SCHEMA);
    if (TYPEOF(schema) != VECSXP || XLENGTH(schema) != 3) bad_design("its schema");
    D->offset = setup_ints(schema, 0, (R_xlen_t) nt + 1);
    if (D->offset[0] != 0) bad_design("its term offsets");
    int nr = D->offset[nt];
    D->slot = setup_ints(schema, 1, nr);
    D->selector = setup_ints(schema, 2, nr);
    D->nlevs = setup_ints(setup, XTX_SETUP_NLEVS, nv);
    D->columns = setup_ints(setup, XTX_SETUP_COLUMNS, nv);
    D->count = setup_ints(setup, XTX_SETUP_COUNT, nt);
    D->p = LENGTH(VECTOR_ELT(setup, XTX_SETUP_XNAMES));
    const int *assign = setup_ints(setup, XTX_SETUP_ASSIGN, D->p);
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
    D->terms = NULL;
    double p = D->intercept != 0;
    for (int t = 0; t < nt; t++) if (D->count[t] > 0) p += D->count[t];
    if (p != D->p) bad_design("its number of columns");
    if (cols) {
	char *terms = (char *) R_alloc((size_t) nt + 1, 1);
	memset(terms, 0, (size_t) nt + 1);
	D->terms = terms;
	int *end = (int *) R_alloc((size_t) nt + 1, sizeof(int)), *shift = (int *) R_alloc((size_t) nt + 1, sizeof(int));
	end[0] = D->intercept != 0;   /* of the intercept, then of each term */
	for (int t = 0; t < nt; t++) end[t + 1] = end[t] + (D->count[t] > 0 ? D->count[t] : 0);
	for (int j = 0, t = 0; j < k; j++) {
	    int c = cols[j];
	    if (c < 1 || c > D->p) error("column index out of bounds");
	    if (c > end[t] || (t > 0 && c <= end[t - 1])) {
		int hi = nt;
		for (t = 0; t < hi; ) { int mid = t + (hi - t) / 2; if (c > end[mid]) t = mid + 1; else hi = mid; }
	    }
	    if (assign[c - 1] != t) bad_design("the terms of its columns");
	    if (t > 0) terms[t - 1] = 1;
	    at[j] = t;
	}
	shift[0] = 0;
	for (int t = 0; t < nt; t++) shift[t + 1] = shift[t] + (terms[t] || D->count[t] <= 0 ? 0 : D->count[t]);
	/* (at[j]: the term, then the column without those of the terms before it that are left out) */
	for (int j = 0; j < k; j++) at[j] = cols[j] - shift[at[j]];
    }
    int off = D->intercept != 0, wrong = off && assign[0] != 0;
    for (int t = 0; t < nt; t++) {
        int begin = D->offset[t], end = D->offset[t+1], count = D->count[t];
        if (end < begin || end > nr || end-begin > nv) bad_design("its term offsets");
        if (count <= 0 || (D->terms && !D->terms[t])) continue;
        double width = 1;
        for (int r = begin; r < end; r++) {
            int i = D->slot[r], selector = D->selector[r];
            if ((unsigned)i >= (unsigned)nv || (r > begin && i <= D->slot[r-1]) ||
                (selector != 1 && selector != 2)) bad_design("its term components");
            used[i] |= (char)selector;
            width *= D->nlevs[i] > 0 ? xtx_cm_ncol(VECTOR_ELT(D->contr[selector], i)) : D->columns[i];
        }
	if (width != count) bad_design("the number of columns of a term");
	if (cols) continue;
	const int *a = assign + off;
	int c = 0, same = t + 1;
	for (; c + 4 <= count; c += 4) wrong |= (a[c] ^ same) | (a[c + 1] ^ same) | (a[c + 2] ^ same) | (a[c + 3] ^ same);
	for (; c < count; c++) wrong |= a[c] ^ same;
	off += count;
    }
    if (wrong) bad_design("the terms of its columns");
    for (int i = 0; i < nv; i++) {
	if (!used[i]) continue;
	SEXP v = VECTOR_ELT(vars, i);
	int codes = D->nlevs[i] > 0;
	/* (a matrix without columns has rows, and no values) */
	if (codes ? (TYPEOF(v) != INTSXP && TYPEOF(v) != LGLSXP) || nrows(v) != D->n || XLENGTH(v) < D->n :
		    (TYPEOF(v) != REALSXP && TYPEOF(v) != INTSXP) || nrows(v) != D->n || ncols(v) != D->columns[i] ||
			XLENGTH(v) != (R_xlen_t) D->n * D->columns[i])
	    bad_design("a variable does not have the size of its design");
	for (int f = 1; f <= 2 && codes; f++) {
	    if (!(used[i] & f)) continue;
	    SEXP m = VECTOR_ELT(D->contr[f], i);
	    /* (xtx_core_term_factor_map() checks the entries of an index map) */
	    if (!xtx_is_cmap(m) && (!isReal(m) || !isMatrix(m))) bad_design("its contrasts");
	}
    }
}

void xtx_read_design(xtx_design *D, SEXP x) { read_design(D, x, NULL, 0, NULL); }

/* The variables as the kernels read them: numeric (non-factor
   integer or double) variables coerced to double, exactly as R does.  A
   variable that no term uses (the response) is not read: it is left as it
   is, without a coerced copy at every call. */
SEXP xtx_design_vars(const xtx_design *D)
{
    SEXP variable = PROTECT(allocVector(VECSXP, D->nvar));
    for (int i = 0; i < D->nvar; i++) {
	SEXP v = VECTOR_ELT(D->vars, i);
	if (D->used[i] && !D->nlevs[i] && TYPEOF(v) != REALSXP) {
	    SEXP slot = isNull(D->slots) ? R_NilValue : VECTOR_ELT(D->slots, i);
	    SEXP converted = isNull(slot) ? R_NilValue : VECTOR_ELT(slot, XTX_SLOT_NUMERIC);
	    if (isNull(converted)) {
		converted = coerceVector(v, REALSXP);
		if (!isNull(slot)) SET_VECTOR_ELT(slot, XTX_SLOT_NUMERIC, converted);
	    }
	    v = converted;
	}
	SET_VECTOR_ELT(variable, i, v);
    }
    UNPROTECT(1);
    return variable;
}

/* Only bindings need a numerical frame independent of the formula
   and training metadata. Its columns and cached conversions are shared. */
SEXP xtx_numeric_frame(SEXP x)
{
    SEXP frame = xtx_field(x, "vars");
    if (!xtx_owned_frame(frame)) error("A binding requires owned model-frame columns.");
    xtx_design D;
    xtx_read_design(&D, x);
    SEXP numeric = PROTECT(xtx_design_vars(&D));
    SEXP ptr = xtx_seal_vars(numeric, R_NilValue, frame);
    UNPROTECT(1);
    return ptr;
}

/* .Call(C_xtx_fill, x, cols, nthreads)
   The columns `cols` (1-based) of the dense matrix, or (NULL) all of them with
   the attributes of model.matrix(). The variables of x, the list given to R's
   C routine, carry the row names. */
SEXP xtx_fill(SEXP x, SEXP cols, SEXP nthreads)
{
    xtx_design D;
    sctx S;
    int all = isNull(cols), k = all ? 0 : LENGTH(cols), *at = all ? NULL : (int *) R_alloc((size_t) k + 1, sizeof(int));
    if (!all && TYPEOF(cols) != INTSXP) error("column index out of bounds");
    read_design(&D, x, all ? NULL : INTEGER_RO(cols), k, at);
    design_terms(&S, &D, D.vars);
    if (all) k = S.p;
    SEXP out = PROTECT(allocMatrix(REALSXP, S.n, k));
    xtx_core_fill(&S, XTX_ROWS_SEQUENTIAL, NA_REAL, at, k, asInteger(nthreads), REAL(out));
    if (all) {
	SEXP names = PROTECT(allocVector(VECSXP, 2));
	SET_VECTOR_ELT(names, 0, getAttrib(D.vars, R_RowNamesSymbol));
	SET_VECTOR_ELT(names, 1, VECTOR_ELT(D.setup, XTX_SETUP_XNAMES));
	setAttrib(out, R_DimNamesSymbol, names);
	setAttrib(out, install("assign"), VECTOR_ELT(D.setup, XTX_SETUP_ASSIGN));
	UNPROTECT(1);
    }
    UNPROTECT(1);
    return out;
}
