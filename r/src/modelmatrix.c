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
#include <stdint.h>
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
    [XTX_SETUP_INTERCEPT] = "intercept",
    [XTX_SETUP_XNAMES] = "xnames", [XTX_SETUP_ASSIGN] = "assign",
    [XTX_SETUP_NVAR] = "nVar", [XTX_SETUP_NTERMS] = "nterms",
    [XTX_SETUP_LEN] = ""
};

/* A caller can keep the result of contrasts(), including a custom
   index map. Detach its buffer before any other user code can touch it.
   Maps built by cmap_new() are already private. */
static SEXP own_contrast(SEXP m)
{
    if (isNull(m)) return m;
    PROTECT(m);
    int map = xtx_is_cmap(m);
    SEXP values = PROTECT(map ? m : coerceVector(m, REALSXP));
    R_xlen_t n = XLENGTH(values);
    SEXP copy = PROTECT(allocVector(map ? INTSXP : REALSXP, n));
    if (n && map) memcpy(INTEGER(copy), INTEGER_RO(values), (size_t) n * sizeof(int));
    if (n && !map) memcpy(REAL(copy), REAL_RO(values), (size_t) n * sizeof(double));
    DUPLICATE_ATTRIB(copy, values);
    UNPROTECT(3);
    return copy;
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
		    m = own_contrast(eval(expr, rho));
		}
		SET_VECTOR_ELT(contr1, i, m);
	    }
	    if (k & 2) {
		/* contrasts(x, FALSE) is .Diag(levels(x)) */
		if (implicit && isFactor(VECTOR_ELT(variable, i)))
		    SET_VECTOR_ELT(contr2, i, cmap_new(VECTOR_ELT(variable, i), -1));
		else {
		    LOGICAL(CADDR(expr))[0] = 0;
		    SET_VECTOR_ELT(contr2, i, own_contrast(eval(expr, rho)));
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

    SEXP out = PROTECT(mkNamed(VECSXP, setup_names));
    SET_VECTOR_ELT(out, XTX_SETUP_SCHEMA, schema);
    SET_VECTOR_ELT(out, XTX_SETUP_CONTR1, contr1);
    SET_VECTOR_ELT(out, XTX_SETUP_CONTR2, contr2);
    SET_VECTOR_ELT(out, XTX_SETUP_NLEVS, nlevs);
    SET_VECTOR_ELT(out, XTX_SETUP_COLUMNS, columns);
    SET_VECTOR_ELT(out, XTX_SETUP_COUNT, count);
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

/* One template per assignment (zero is the intercept). Its strides,
   widths, order and slot indices depend only on the sealed schema. No
   observation, R address or row count survives a call in this storage.
   Serialization retains the checked input, never native pointers. */
typedef struct {
    int levels, maps; /* maps is a bit mask of contrast selectors */
    int width[3];     /* numeric at 0, contrast widths at 1 and 2 */
} slot_shape;

typedef struct {
    size_t bytes;
    int p, nvar, nterms, nrefs, max_components;
    slot_shape *shape;
    char *used;
    sterm block[];
} xtx_schema;

/* The public tag identifies the serialized format only. An address is
   trusted only on a live handle marked here and carrying its own child.
   The child owns the allocation even if compilation raises an error. */
static char schema_marker;

static const xtx_schema *cached_schema(SEXP owner)
{
    if (TYPEOF(owner) != EXTPTRSXP || !R_ExternalPtrAddr(owner)) return NULL;
    if (R_ExternalPtrAddr(owner) != &schema_marker) bad_design("invalid schema handle");
    SEXP child = getAttrib(owner, install("xtx_compiled"));
    if (TYPEOF(child) != EXTPTRSXP || R_ExternalPtrTag(child) != owner)
        bad_design("invalid schema handle");
    return R_ExternalPtrAddr(child);
}

static void release_schema(SEXP child)
{
    free(R_ExternalPtrAddr(child));
    R_ClearExternalPtr(child);
}

/* Internal accounting: object.size() omits native allocations. */
SEXP xtx_layout_bytes(SEXP x)
{
    SEXP owner = TYPEOF(x) == VECSXP ? xtx_field(x, "setup") : R_NilValue;
    const xtx_schema *s = cached_schema(owner);
    return ScalarReal(s ? (double) s->bytes : 0);
}

static int contrast_width(SEXP m, int levels, int map)
{
    if (map ? !xtx_is_cmap(m) || !isNull(getAttrib(m, R_DimSymbol)) || XLENGTH(m) != levels :
              !isReal(m) || !isMatrix(m) || nrows(m) != levels)
        bad_design("its contrasts");
    int width = xtx_cm_ncol(m);
    if (width <= 0 || (!map && XLENGTH(m) != (R_xlen_t) levels * width))
        bad_design("its contrast dimensions");
    return width;
}

static const xtx_schema *compile_schema(SEXP owner, const xtx_design *D)
{
    const xtx_schema *cached = cached_schema(owner);
    if (cached) return cached;
    int sealed = TYPEOF(owner) == EXTPTRSXP;
    xtx_schema *s;
    SEXP setup = D->setup, schema = VECTOR_ELT(setup, XTX_SETUP_SCHEMA);
    int nv = D->nvar, nt = *setup_ints(setup, XTX_SETUP_NTERMS, 1);
    int intercept = *setup_ints(setup, XTX_SETUP_INTERCEPT, 1);
    if (nt < 0 || nt == INT_MAX || (intercept != 0 && intercept != 1)) bad_design("its set-up");
    if (TYPEOF(schema) != VECSXP || XLENGTH(schema) != 3) bad_design("its schema");
    const int *offset = setup_ints(schema, 0, nt + 1);
    if (offset[0] != 0 || offset[nt] < 0) bad_design("its term offsets");
    int nr = offset[nt], p = LENGTH(VECTOR_ELT(setup, XTX_SETUP_XNAMES));
    const int *slot = setup_ints(schema, 1, nr), *selector = setup_ints(schema, 2, nr);
    const int *count = setup_ints(setup, XTX_SETUP_COUNT, nt);
    const int *assign = setup_ints(setup, XTX_SETUP_ASSIGN, p);
    if ((size_t) nv > (SIZE_MAX - sizeof(*s)) / (sizeof(slot_shape) + 1)) bad_design("too many variables");
    size_t bytes = sizeof(*s) + (size_t) nv * (sizeof(slot_shape) + 1);
    if ((size_t) (nt + 1) > (SIZE_MAX - bytes) / sizeof(sterm)) bad_design("too many terms");
    bytes += (size_t) (nt + 1) * sizeof(sterm);
    if ((size_t) nr > (SIZE_MAX - bytes) / xtx_core_term_store(1)) bad_design("too many term components");
    for (int t = 0; t < nt; t++) {
        int a = offset[t], b = offset[t+1];
        if (b < a || b > nr || b - a > nv) bad_design("its term offsets");
        bytes += xtx_core_term_store(b - a);
    }

    SEXP child = R_NilValue;
    if (sealed) {
        child = PROTECT(R_MakeExternalPtr(NULL, owner, R_NilValue));
        R_RegisterCFinalizerEx(child, release_schema, TRUE);
        s = calloc(1, bytes);
        if (!s) error("Could not allocate the matrix schema.");
        R_SetExternalPtrAddr(child, s);
    } else {
        s = (xtx_schema *) R_alloc(bytes, 1);
        memset(s, 0, bytes);
    }
    s->p = p; s->nvar = nv; s->nterms = nt + 1; s->nrefs = nr;
    s->used = (char *) s + bytes - nv;
    s->shape = (slot_shape *) s->used - nv;
    char *store = (char *) (s->block + s->nterms);
    int *seen = (int *) R_alloc((size_t) nv + 1, sizeof(int));
    memset(seen, 0, (size_t) nv * sizeof(int));
    int off = 0;
    for (int t = 0; t <= nt; t++) {
        int begin = t ? offset[t-1] : 0, end = offset[t], nc = end - begin;
        int width = t ? count[t-1] : intercept;
        if (width < 0 || width > p - off) bad_design("its number of columns");
        if (!width) continue;
        for (int j = 0; j < width; j++)
            if (assign[off+j] != t) bad_design("the terms of its columns");
        if (nc > s->max_components) s->max_components = nc;
        sterm *T = &s->block[t];
        xtx_core_term_begin(T, off, width, nc, store);
        store += xtx_core_term_store(nc);
        double product = 1;
        for (int r = begin; r < end; r++) {
            int i = slot[r], f = selector[r];
            if ((unsigned)i >= (unsigned)nv || seen[i] == t || (f != 1 && f != 2))
                bad_design("its term components");
            seen[i] = t;
            s->used[i] |= (char)f;
            slot_shape *shape = &s->shape[i];
            int n = shape->levels = D->nlevs[i];
            if (n > 0) {
                SEXP m = VECTOR_ELT(D->contr[f], i);
                /* One encoding per (slot, selector). Validate its dimensions
                   and map once, even when interactions reuse it. The template
                   keeps only strides. xtx_bind_terms supplies live pointers. */
                int k = shape->width[f];
                int check_map = !k && xtx_is_cmap(m);
                if (!k) k = shape->width[f] = contrast_width(m, n, check_map);
                if (check_map) {
                    shape->maps |= f;
                    xtx_core_term_factor_map(T, i, f, NULL, 0, INTEGER_RO(m), n, k);
                    T->cmap[T->nf-1] = NULL;
                } else xtx_core_term_factor(T, i, f, NULL, 0, NULL, n, k);
                product *= k;
            } else {
                if (D->nlevs[i] || D->columns[i] <= 0) bad_design("its numeric columns");
                shape->width[0] = D->columns[i];
                xtx_core_term_numeric(T, i, NULL, D->columns[i]);
                product *= D->columns[i];
            }
        }
        if (product != width) bad_design("the number of columns of a term");
        xtx_core_term_end(T);
        off += width;
    }
    if (off != p) bad_design("its number of columns");
    s->bytes = bytes;
    if (sealed) {
        /* Publish only the completed template. A failed attempt can retry. */
        setAttrib(owner, install("xtx_compiled"), child);
        R_SetExternalPtrAddr(owner, &schema_marker);
        UNPROTECT(1);
    }
    return s;
}

/* A selection keeps its original column order, including repetitions,
   but never binds the buffers of terms that contribute no columns. */
static void select_terms(xtx_design *D, const int *cols, int k, int *at)
{
    const int *assign = setup_ints(D->setup, XTX_SETUP_ASSIGN, D->p);
    char *terms = R_alloc(D->nterms, 1), *used = R_alloc((size_t) D->nvar + 1, 1);
    memset(terms, 0, D->nterms);
    memset(used, 0, D->nvar);
    D->terms = terms; D->used = used;
    int *shift = (int *) R_alloc(D->nterms, sizeof(int));
    for (int j = 0; j < k; j++) {
        int c = cols[j];
        if (c < 1 || c > D->p) error("column index out of bounds");
        int t = assign[c - 1];
        if ((unsigned)t >= (unsigned)D->nterms) bad_design("the terms of its columns");
        const sterm *T = &D->block[t];
        if (c <= T->off || c > T->off + T->count) bad_design("the terms of its columns");
        terms[t] = 1;
        at[j] = t;
    }
    D->nrefs = 0;
    for (int t = 0, off = 0; t < D->nterms; t++) {
        if (!terms[t]) continue;
        const sterm *T = &D->block[t];
        shift[t] = T->off - off;
        off += T->count;
        D->nrefs += T->nf + T->nn;
        for (int f = 0; f < T->nf; f++) used[T->fvar[f]] |= (char) T->fsel[f];
        for (int j = 0; j < T->nn; j++) used[T->nvar[j]] = 1;
    }
    for (int j = 0; j < k; j++) at[j] = cols[j] - shift[at[j]];
}

static const xtx_schema *read_schema(xtx_design *D, SEXP owner)
{
    SEXP setup = D->setup = xtx_layout(owner);
    if (TYPEOF(setup) != VECSXP || XLENGTH(setup) != XTX_SETUP_LEN) bad_design("no set-up");
    int nv = D->nvar = *setup_ints(setup, XTX_SETUP_NVAR, 1);
    if (nv < 0) bad_design("its set-up");
    D->nlevs = setup_ints(setup, XTX_SETUP_NLEVS, nv);
    D->columns = setup_ints(setup, XTX_SETUP_COLUMNS, nv);
    D->contr[1] = VECTOR_ELT(setup, XTX_SETUP_CONTR1);
    D->contr[2] = VECTOR_ELT(setup, XTX_SETUP_CONTR2);
    for (int f = 1; f <= 2; f++)
        if (TYPEOF(D->contr[f]) != VECSXP || XLENGTH(D->contr[f]) != nv)
            bad_design("its contrasts");
    const xtx_schema *s = compile_schema(owner, D);
    if (nv != s->nvar) bad_design("its number of variables");
    if (XLENGTH(VECTOR_ELT(setup, XTX_SETUP_XNAMES)) != s->p) bad_design("its number of columns");
    D->p = s->p; D->nterms = s->nterms; D->block = s->block;
    D->max_components = s->max_components; D->nrefs = s->nrefs;
    D->used = s->used; D->terms = NULL;
    return s;
}

/* This is a limit on term arity only. Every reader still checks the
   active frame, including after replacement or a fresh row selection. */
SEXP xtx_kernel_ok(SEXP owner)
{
    if (isNull(owner)) return ScalarLogical(FALSE);
    const xtx_schema *s = cached_schema(owner);
    xtx_design D;
    if (!s) s = read_schema(&D, owner);
    return ScalarLogical(s->max_components < SMAXC);
}

/* Factor codes outside their levels still give NA in xtx_core_fill(). */
static void read_design(xtx_design *D, SEXP x, const int *cols, int k, int *at)
{
    SEXP owner = TYPEOF(x) == VECSXP ? xtx_field(x, "setup") : R_NilValue;
    const xtx_schema *s = read_schema(D, owner);
    int nv = D->nvar;
    if (cols) select_terms(D, cols, k, at);
    SEXP frame = xtx_field(x, "vars");
    SEXP vars = D->vars = xtx_frame_vars(frame);
    D->slots = xtx_frame_slots(frame);
    if (TYPEOF(vars) != VECSXP || XLENGTH(vars) < 1 || XLENGTH(vars) < nv) bad_design("it lacks a variable of its terms");
    D->n = nrows(VECTOR_ELT(vars, 0));
    D->integers = 0;
    for (int i = 0; i < nv; i++) {
        if (!D->used[i]) continue;
        SEXP v = VECTOR_ELT(vars, i);
        /* A live frame and edited metadata can agree with each other
           while both disagree with a stride in the compiled template. */
        const slot_shape *shape = &s->shape[i];
        int codes = shape->levels > 0;
        if (D->nlevs[i] != shape->levels || (!codes && D->columns[i] != shape->width[0]))
            bad_design("its compiled variable dimensions");
        if (codes) for (int f = 1; f <= 2; f++) {
            if (!(D->used[i] & f)) continue;
            SEXP m = VECTOR_ELT(D->contr[f], i);
            if (contrast_width(m, shape->levels, shape->maps & f) != shape->width[f])
                bad_design("its compiled contrast dimensions");
        }
        if (codes ? (TYPEOF(v) != INTSXP && TYPEOF(v) != LGLSXP) || nrows(v) != D->n || XLENGTH(v) < D->n :
                    (TYPEOF(v) != REALSXP && TYPEOF(v) != INTSXP) || nrows(v) != D->n || ncols(v) != D->columns[i] ||
                    XLENGTH(v) != (R_xlen_t) D->n * D->columns[i])
            bad_design("a variable does not have the size of its design");
        if (!codes && TYPEOF(v) == INTSXP) D->integers = 1;
    }
}

void xtx_read_design(xtx_design *D, SEXP x) { read_design(D, x, NULL, 0, NULL); }

/* Captured frames retain active buffers, never an unused response or the
   original model frame. A zero-column matrix preserves the row count. */
static SEXP numeric_vars(const xtx_design *D, int capture)
{
    if (!capture && !D->integers) return D->vars;
    SEXP variable = PROTECT(allocVector(VECSXP, D->nvar ? D->nvar : 1));
    if (!D->nvar || !D->used[0]) SET_VECTOR_ELT(variable, 0, allocMatrix(REALSXP, D->n, 0));
    for (int i = 0; i < D->nvar; i++) {
        if (!D->used[i]) continue;
        SEXP v = VECTOR_ELT(D->vars, i);
        if (!D->nlevs[i] && TYPEOF(v) != REALSXP) {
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

SEXP xtx_design_vars(const xtx_design *D) { return numeric_vars(D, 0); }

SEXP xtx_numeric_frame(SEXP x)
{
    SEXP frame = xtx_field(x, "vars");
    if (TYPEOF(frame) != EXTPTRSXP) frame = R_NilValue;
    xtx_design D;
    xtx_read_design(&D, x);
    int np = 0;
    if (!xtx_owned_frame(frame)) {
        /* Leave an unused matrix response out before copying. Preserve the
           slot positions of active inputs so unchanged private buffers can
           retain their ownership and range checks. */
        SEXP live = PROTECT(allocVector(VECSXP, D.nvar));
        for (int i = 0; i < D.nvar; i++)
            if (D.used[i]) SET_VECTOR_ELT(live, i, VECTOR_ELT(D.vars, i));
        SEXP detach = PROTECT(ScalarLogical(TRUE));
        SEXP storage = PROTECT(xtx_unwrap_vars(live, frame, detach));
        np = 3;
        D.vars = VECTOR_ELT(storage, 0);
    }
    SEXP numeric = PROTECT(numeric_vars(&D, 1));
    SEXP ptr = xtx_seal_vars(numeric, R_NilValue, frame);
    UNPROTECT(np + 1);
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
    xtx_bind_terms(&S, &D, D.vars);
    if (all) k = S.p;
    SEXP out = PROTECT(allocMatrix(REALSXP, S.n, k));
    xtx_core_fill(&S, XTX_ROWS_SEQUENTIAL, NA_REAL, at, k, asInteger(nthreads), REAL(out));
    if (all) {
	SEXP names = PROTECT(allocVector(VECSXP, 2));
	SET_VECTOR_ELT(names, 0, getAttrib(D.vars, R_RowNamesSymbol));
	SET_VECTOR_ELT(names, 1, VECTOR_ELT(D.setup, XTX_SETUP_XNAMES));
	setAttrib(out, R_DimNamesSymbol, names);
        if (asLogical(getAttrib(D.setup, install("xtx_blocks"))) != TRUE)
            setAttrib(out, install("assign"), VECTOR_ELT(D.setup, XTX_SETUP_ASSIGN));
	UNPROTECT(1);
    }
    UNPROTECT(1);
    return out;
}
