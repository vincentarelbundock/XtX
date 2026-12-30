/*
 *  xtx: R entry points of the SQL generator of the C core (core/sql.c).
 *
 *  The description of a design arrives as plain vectors (see xtx_sql_args() in R/remote_generate.R), the
 *  generator is built and used inside one call, and its memory is freed before any R object is made (so
 *  that an R error cannot leak it).  Statements are the generator's, character for character.
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <R.h>
#include <Rinternals.h>
#include "xtx.h"

/* An error of the core, of class "xtx_core_error": R code that catches the errors of a user's expression to take another
   path (xtx_with_remote()) raises this one again. */
NORET static void core_error(const char *fmt, ...)
{
    char msg[512];
    const char *names[] = {"message", "call", ""}, *classes[] = {"xtx_core_error", "error", "condition"};
    va_list ap;
    SEXP cond, cls;
    int i;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    cond = PROTECT(Rf_mkNamed(VECSXP, names));
    SET_VECTOR_ELT(cond, 0, ScalarString(Rf_mkCharCE(msg, CE_UTF8)));
    setAttrib(cond, R_ClassSymbol, cls = allocVector(STRSXP, 3));
    for (i = 0; i < 3; i++) SET_STRING_ELT(cls, i, mkChar(classes[i]));
    eval(PROTECT(lang2(install("stop"), cond)), R_BaseEnv);
    Rf_error("%s", msg);        /* (not reached) */
}

static const char *cstr(SEXP x, int i) { return CHAR(STRING_ELT(x, i)); }

static const char **cstrs(SEXP x, int *n)
{
    int i, m = x == R_NilValue ? 0 : LENGTH(x);
    const char **out = (const char **) R_alloc((size_t) (m > 0 ? m : 1), sizeof(char *));
    for (i = 0; i < m; i++) out[i] = cstr(x, i);
    *n = m;
    return out;
}

/* A statement in the SQL of another database (dialect: its name; cols, kinds: see xtx_sql_translate()). */
SEXP xtx_c_sql_translate(SEXP dialect, SEXP sql, SEXP cols, SEXP kinds)
{
    int i, n = LENGTH(cols), d = xtx_sql_dialect(cstr(dialect, 0));
    const char **b = (const char **) R_alloc((size_t) (n > 0 ? n : 1), sizeof(char *));
    char *s;
    if (d < 0) core_error("unknown SQL dialect '%s'", cstr(dialect, 0));
    for (i = 0; i < n; i++) b[i] = cstr(cols, i);
    s = xtx_sql_translate(d, cstr(sql, 0), n, b, cstr(kinds, 0));
    if (!s) core_error("out of memory");
    return Rf_ScalarString(Rf_mkCharCE(s, CE_UTF8));
}

SEXP xtx_c_sql_repeatable(SEXP sql)
{
    int ok = xtx_sql_repeatable(cstr(sql, 0));
    if (ok < 0) core_error("out of memory");
    return ScalarLogical(ok);
}

/* Does the source give other rows each time?  names, texts: the rows of the query "definitions" of xtx_c_sql_text(). */
SEXP xtx_c_sql_volatile(SEXP sql, SEXP names, SEXP texts)
{
    int n, out;
    const char **nm, **tx;
    nm = cstrs(names, &n);
    tx = cstrs(texts, &n);
    out = xtx_sql_volatile(cstr(sql, 0), n, nm, tx);
    if (out < 0) core_error("out of memory");
    return ScalarLogical(out);
}

/* Can the statement be put with others (fuse.c)? */
SEXP xtx_c_sql_fusible(SEXP sql, SEXP base_only)
{
    int ok = xtx_sql_fusible(cstr(sql, 0), asLogical(base_only));
    if (ok < 0) core_error("out of memory");
    return ScalarLogical(ok);
}

static void fusion_finalize(SEXP p)
{
    xtx_sql_fusion_free((xtx_sql_fusion *) R_ExternalPtrAddr(p));
    R_ClearExternalPtr(p);
}

/* The plan of several statements (levels: a list of the numbers of levels of the variables of the design of each):
   the statements to run (NA: not used), and for each of the statements NULL (it is run alone), or the number of the
   one that has its result, whether its rows are summed, and the names, columns, kinds and NULL columns of its own,
   then the values of GROUPING() of its grouping sets, and which columns each has. */
SEXP xtx_c_sql_fuse(SEXP sql, SEXP levels, SEXP dialect)
{
    int n = LENGTH(sql), i, j, k;
    const char **q = (const char **) R_alloc((size_t) (n > 0 ? n : 1), sizeof(char *));
    const int **lev = (const int **) R_alloc((size_t) (n > 0 ? n : 1), sizeof(int *));
    int *nlev = (int *) R_alloc((size_t) (n > 0 ? n : 1), sizeof(int));
    xtx_sql_fusion *f;
    SEXP p, out, s, r;
    for (i = 0; i < n; i++) {
	q[i] = cstr(sql, i);
	nlev[i] = LENGTH(VECTOR_ELT(levels, i));
	lev[i] = INTEGER(VECTOR_ELT(levels, i));
    }
    f = xtx_sql_fuse(n, q, nlev, lev, isNull(dialect) ? NULL : cstr(dialect, 0));
    if (!f) core_error("out of memory");
    p = PROTECT(R_MakeExternalPtr(f, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(p, fusion_finalize, TRUE);
    out = PROTECT(allocVector(VECSXP, 2));
    SET_VECTOR_ELT(out, 0, s = allocVector(STRSXP, xtx_sql_fusion_statements(f)));
    for (k = 0; k < LENGTH(s); k++) {
	const char *z = xtx_sql_fusion_sql(f, k);
	SET_STRING_ELT(s, k, z ? Rf_mkCharCE(z, CE_UTF8) : NA_STRING);
    }
    SET_VECTOR_ELT(out, 1, r = allocVector(VECSXP, n));
    for (i = 0; i < n; i++) {
	int m = xtx_sql_fusion_columns(f, i), col, kind, null;
	SEXP e, names, v, mask, in;
	if (xtx_sql_fusion_statement(f, i) < 0) continue;
	SET_VECTOR_ELT(r, i, e = allocVector(VECSXP, 6));
	SET_VECTOR_ELT(e, 0, ScalarInteger(xtx_sql_fusion_statement(f, i) + 1));
	SET_VECTOR_ELT(e, 1, ScalarLogical(xtx_sql_fusion_folds(f, i)));
	SET_VECTOR_ELT(e, 2, names = allocVector(STRSXP, m));
	SET_VECTOR_ELT(e, 3, v = allocMatrix(INTSXP, m, 3));
	SET_VECTOR_ELT(e, 4, mask = allocVector(INTSXP, xtx_sql_fusion_sets(f, i)));
	SET_VECTOR_ELT(e, 5, in = allocMatrix(LGLSXP, m, LENGTH(mask)));
	for (k = 0; k < LENGTH(mask); k++) {
	    INTEGER(mask)[k] = xtx_sql_fusion_mask(f, i, k);
	    for (j = 0; j < m; j++) LOGICAL(in)[j + k * m] = xtx_sql_fusion_in_set(f, i, k, j);
	}
	for (j = 0; j < m; j++) {
	    SET_STRING_ELT(names, j, Rf_mkCharCE(xtx_sql_fusion_column(f, i, j, &col, &kind, &null), CE_UTF8));
	    INTEGER(v)[j] = col + 1;
	    INTEGER(v)[j + m] = kind;
	    INTEGER(v)[j + 2 * m] = null + 1;
	}
    }
    fusion_finalize(p);
    UNPROTECT(2);
    return out;
}

SEXP xtx_c_sql_quote(SEXP x)
{
    int n = LENGTH(x), i;
    SEXP out = PROTECT(allocVector(STRSXP, n));
    for (i = 0; i < n; i++) {
	char *q = xtx_sql_quote(cstr(x, i));
	if (!q) core_error("out of memory");
	SET_STRING_ELT(out, i, Rf_mkCharCE(q, CE_UTF8));
    }
    UNPROTECT(1);
    return out;
}

SEXP xtx_c_sql_is_column(SEXP x)
{
    SEXP out = PROTECT(allocVector(LGLSXP, XLENGTH(x)));
    for (R_xlen_t i = 0; i < XLENGTH(x); i++) LOGICAL(out)[i] = xtx_sql_is_column(cstr(x, (int) i));
    UNPROTECT(1);
    return out;
}

SEXP xtx_c_sql_vnames(SEXP j, SEXP k, SEXP u)
{
    int n = LENGTH(j), i;
    SEXP out = PROTECT(allocVector(STRSXP, n));
    for (i = 0; i < n; i++) {
	char *s = xtx_sql_vname(INTEGER(j)[i], INTEGER(k)[i], INTEGER(u)[i]);
	if (!s) core_error("out of memory");
	SET_STRING_ELT(out, i, Rf_mkCharCE(s, CE_UTF8));
    }
    UNPROTECT(1);
    return out;
}

/* The description from the list of vectors made by xtx_sql_args(); NULL on failure. */
static xtx_sql *gen_from(SEXP a)
{
    SEXP kinds = VECTOR_ELT(a, 2), cols = VECTOR_ELT(a, 3), coltypes = VECTOR_ELT(a, 4), nlev = VECTOR_ELT(a, 5),
	 vsql = VECTOR_ELT(a, 6), pS = VECTOR_ELT(a, 7), pM = VECTOR_ELT(a, 8), pstr = VECTOR_ELT(a, 9),
	 pcols = VECTOR_ELT(a, 10);
    xtx_sql *g = xtx_sql_new(cstr(VECTOR_ELT(a, 0), 0), cstr(VECTOR_ELT(a, 1), 0));
    int i, u;
    if (!g) return NULL;
    for (i = 0; i < LENGTH(kinds); i++) {
	SEXP e = VECTOR_ELT(vsql, i);
	int ns = e == R_NilValue ? 0 : LENGTH(e);
	const char **sql = (const char **) R_alloc((size_t) (ns > 0 ? ns : 1), sizeof(char *));
	for (u = 0; u < ns; u++) sql[u] = cstr(e, u);
	if (!xtx_sql_add_var(g, INTEGER(kinds)[i], STRING_ELT(cols, i) == NA_STRING ? NULL : cstr(cols, i),
			     INTEGER(coltypes)[i], INTEGER(nlev)[i], ns, sql)) { xtx_sql_free(g); return NULL; }
    }
    for (i = 0; i < LENGTH(pS); i++) {
	SEXP S = VECTOR_ELT(pS, i), M = VECTOR_ELT(pM, i), st = VECTOR_ELT(pstr, i);
	int nM = LENGTH(M);
	const char **m = (const char **) R_alloc((size_t) (nM > 0 ? nM : 1), sizeof(char *));
	for (u = 0; u < nM; u++) m[u] = cstr(M, u);
	if (!xtx_sql_add_part(g, LENGTH(S), INTEGER(S), nM, m, LENGTH(st) ? REAL(st) : NULL, INTEGER(pcols)[i])) {
	    xtx_sql_free(g);
	    return NULL;
	}
    }
    return g;
}

/* base: the statement; extra: names, exprs and asis flags of the extra columns. */
SEXP xtx_c_sql_base(SEXP a, SEXP names, SEXP exprs, SEXP asis)
{
    int n = LENGTH(names), i;
    const char **nm = (const char **) R_alloc((size_t) (n > 0 ? n : 1), sizeof(char *));
    const char **ex = (const char **) R_alloc((size_t) (n > 0 ? n : 1), sizeof(char *));
    int *as = (int *) R_alloc((size_t) (n > 0 ? n : 1), sizeof(int));
    xtx_sql *g = gen_from(a);
    char *s = NULL;
    for (i = 0; i < n; i++) { nm[i] = cstr(names, i); ex[i] = cstr(exprs, i); as[i] = LOGICAL(asis)[i] == TRUE; }
    if (g) s = xtx_sql_base(g, n, nm, ex, as, 0);
    xtx_sql_free(g);
    if (!s) core_error("out of memory");
    return ScalarString(Rf_mkCharCE(s, CE_UTF8));
}

/* The plan of a scan as R objects, then the scan freed: list(sql, masks, items (stmt, col, owner),
   roles (role, a, b), sets). A plain scan has no design description. */
static SEXP scan_result(xtx_sqlscan *sc, SEXP a)
{
    const char *base;
    int nst, ni, k, i;
    SEXP out, sql, masks, items, roles, sets, nm;
    if (a != R_NilValue)
        xtx_sqlscan_configure(sc, cstr(VECTOR_ELT(a, 11), 0));
    nst = xtx_sqlscan_plan(sc);
    if (nst < 0) { xtx_sqlscan_free(sc); core_error("out of memory"); }
    ni = xtx_sqlscan_nitems(sc);
    /* copy into scratch before freeing */
    {
	const char **q = (const char **) R_alloc((size_t) (nst > 0 ? nst : 1), sizeof(char *));
	int **mk = (int **) R_alloc((size_t) (nst > 0 ? nst : 1), sizeof(int *));
	int *nmk = (int *) R_alloc((size_t) (nst > 0 ? nst : 1), sizeof(int));
	int *it = (int *) R_alloc((size_t) (3 * ni + 1), sizeof(int));
	int *ro = (int *) R_alloc((size_t) (3 * ni + 1), sizeof(int));
	int **us = (int **) R_alloc((size_t) (ni + 1), sizeof(int *));
	int *nus = (int *) R_alloc((size_t) (ni + 1), sizeof(int));
	for (k = 0; k < nst; k++) {
	    size_t len = strlen(xtx_sqlscan_sql(sc, k)) + 1;
	    char *c = (char *) R_alloc(len, 1);
	    memcpy(c, xtx_sqlscan_sql(sc, k), len);
	    q[k] = c;
	    nmk[k] = xtx_sqlscan_nmask(sc, k);
	    mk[k] = (int *) R_alloc((size_t) (nmk[k] + 1), sizeof(int));
	    for (i = 0; i < nmk[k]; i++) mk[k][i] = xtx_sqlscan_mask(sc, k)[i];
	}
	for (i = 0; i < ni; i++) {
	    const int *U;
	    int stmt, col, owner, role, ra, rb, m;
	    xtx_sqlscan_item(sc, i + 1, &stmt, &col, &owner);
	    xtx_sqlscan_role(sc, i + 1, &role, &ra, &rb);
	    it[i] = stmt; it[ni + i] = col; it[2 * ni + i] = owner;
	    ro[i] = role; ro[ni + i] = ra; ro[2 * ni + i] = rb;
	    m = xtx_sqlscan_set(sc, i + 1, &U);
	    us[i] = (int *) R_alloc((size_t) (m + 1), sizeof(int));
	    memcpy(us[i], U, (size_t) m * sizeof(int));
	    nus[i] = m;
	}
	{
	    size_t len = strlen(xtx_sqlscan_base(sc)) + 1;
	    char *c = (char *) R_alloc(len, 1);
	    memcpy(c, xtx_sqlscan_base(sc), len);
	    base = c;
	}
	xtx_sqlscan_free(sc);
	out = PROTECT(allocVector(VECSXP, 6));
	nm = PROTECT(allocVector(STRSXP, 6));
	{
	    const char *names[6] = {"base", "sql", "masks", "items", "roles", "sets"};
	    for (i = 0; i < 6; i++) SET_STRING_ELT(nm, i, mkChar(names[i]));
	}
	setAttrib(out, R_NamesSymbol, nm);
	SET_VECTOR_ELT(out, 0, ScalarString(Rf_mkCharCE(base, CE_UTF8)));
	sql = allocVector(STRSXP, nst);
	SET_VECTOR_ELT(out, 1, sql);
	for (k = 0; k < nst; k++) SET_STRING_ELT(sql, k, Rf_mkCharCE(q[k], CE_UTF8));
	masks = allocVector(VECSXP, nst);
	SET_VECTOR_ELT(out, 2, masks);
	for (k = 0; k < nst; k++) {
	    SEXP v = allocVector(INTSXP, nmk[k]);
	    SET_VECTOR_ELT(masks, k, v);
	    for (i = 0; i < nmk[k]; i++) INTEGER(v)[i] = mk[k][i];
	}
	items = allocMatrix(INTSXP, ni, 3);
	SET_VECTOR_ELT(out, 3, items);
	memcpy(INTEGER(items), it, (size_t) (3 * ni) * sizeof(int));
	roles = allocMatrix(INTSXP, ni, 3);
	SET_VECTOR_ELT(out, 4, roles);
	memcpy(INTEGER(roles), ro, (size_t) (3 * ni) * sizeof(int));
	sets = allocVector(VECSXP, ni);
	SET_VECTOR_ELT(out, 5, sets);
	for (i = 0; i < ni; i++) {
	    SEXP v = allocVector(INTSXP, nus[i]);
	    SET_VECTOR_ELT(sets, i, v);
	    if (nus[i]) memcpy(INTEGER(v), us[i], (size_t) nus[i] * sizeof(int));
	}
    }
    UNPROTECT(2);
    return out;
}

/* A plain scan: the items U (list of integer vectors) and the expressions summed. */
SEXP xtx_c_sql_scan(SEXP base, SEXP cells, SEXP by, SEXP U, SEXP expr)
{
    int nby = LENGTH(by), ni = LENGTH(U), i;
    const char **b = (const char **) R_alloc((size_t) (nby > 0 ? nby : 1), sizeof(char *));
    xtx_sqlscan *sc;
    for (i = 0; i < nby; i++) b[i] = cstr(by, i);
    sc = xtx_sqlscan_new(cstr(base, 0), LENGTH(cells), INTEGER(cells), nby, b);
    if (!sc) core_error("out of memory");
    for (i = 0; i < ni; i++)
	if (!xtx_sqlscan_add(sc, LENGTH(VECTOR_ELT(U, i)), INTEGER(VECTOR_ELT(U, i)), cstr(expr, i))) {
	    xtx_sqlscan_free(sc);
	    core_error("out of memory");
	}
    return scan_result(sc, R_NilValue);
}

/* A request of products: list(ys, w, wy, gram, sum_y, bad, transpose, response_gram, scales, diagonal, guard). */
SEXP xtx_c_sql_request(SEXP a, SEXP req)
{
    xtx_sql *g = gen_from(a);
    xtx_sqlscan *sc = NULL;
    if (!g) core_error("out of memory");
    SEXP ys = VECTOR_ELT(req, 0), w = VECTOR_ELT(req, 1), wy = VECTOR_ELT(req, 2);
    xtx_sql_moments_req q;
    int K = LENGTH(ys), k;
    const char **y = (const char **) R_alloc((size_t) (K > 0 ? K : 1), sizeof(char *));
    for (k = 0; k < K; k++) y[k] = cstr(ys, k);
    q.nys = K; q.ys = y;
    q.w = w == R_NilValue ? NULL : cstr(w, 0);
    q.wy = wy == R_NilValue ? NULL : cstr(wy, 0);
    q.gram = asLogical(VECTOR_ELT(req, 3)) == TRUE;
    q.sum_y = asLogical(VECTOR_ELT(req, 4)) == TRUE;
    q.transpose = asLogical(VECTOR_ELT(req, 6)) == TRUE;
    q.response_gram = asLogical(VECTOR_ELT(req, 7)) == TRUE;
    SEXP scales = VECTOR_ELT(req, 8);
    q.left = LENGTH(scales) == 2 ? cstr(scales, 0) : NULL;
    q.right = LENGTH(scales) == 2 ? cstr(scales, 1) : NULL;
    q.diagonal = asLogical(VECTOR_ELT(req, 9)) == TRUE;
    q.guard = asLogical(VECTOR_ELT(req, 10)) == TRUE;
    if (VECTOR_ELT(req, 5) != R_NilValue) {
	/* na.pass: the parts with a missing value (logical, one per part) */
	SEXP bad = VECTOR_ELT(req, 5);
	int np = LENGTH(bad), t;
	if (np != xtx_sql_nparts(g)) { xtx_sql_free(g); core_error("invalid number of missing-value flags"); }
	int *b = (int *) R_alloc((size_t) (np > 0 ? np : 1), sizeof(int));
	for (t = 0; t < np; t++) b[t] = LOGICAL(bad)[t] == TRUE;
	sc = xtx_sql_moments_scan_na(g, &q, b);
    } else {
	sc = xtx_sql_moments_scan(g, &q);
    }
    xtx_sql_free(g);
    if (!sc) core_error("out of memory");
    return scan_result(sc, a);
}

/* ---- h7xr: predictions ---- */

static const char *ustr(SEXP x, int i) { return translateCharUTF8(STRING_ELT(x, i)); }

/* The strings of a character vector (or NULL) as UTF-8 scratch. */
static const char **ustrs(SEXP x, int *n)
{
    const char **out;
    int i;
    *n = x == R_NilValue ? 0 : LENGTH(x);
    out = (const char **) R_alloc((size_t) (*n > 0 ? *n : 1), sizeof(char *));
    for (i = 0; i < *n; i++) out[i] = ustr(x, i);
    return out;
}

/* X B as SQL: list(preds, joins).  a: the description (xtx_sql_args()); levels (list of character or NULL per
   variable), is_enum, dict (list), then per part (NULL where it has no columns) L, C (matrix) and cols; B a numeric
   matrix; select a flag. */
SEXP xtx_c_sql_predict(SEXP a, SEXP levels, SEXP is_enum, SEXP dict, SEXP Ls, SEXP Cs, SEXP cols, SEXP B,
		       SEXP select)
{
    xtx_sql *g = gen_from(a);
    xtx_sqlpred *q = NULL;
    int nv = LENGTH(levels), np = LENGTH(Ls), K = ncols(B), p = nrows(B), j, rc = -1, ok = 1;
    const char **ex = NULL;
    const char *jn = NULL;
    SEXP out, preds;
    if (g) q = xtx_sqlpred_new(g, asLogical(select) == TRUE);
    if (q) {
	xtx_sqlpred_strict(q);
	for (j = 0; j < nv && ok; j++) {
	    int nl, nd;
	    const char **l = ustrs(VECTOR_ELT(levels, j), &nl);
	    const char **d = ustrs(VECTOR_ELT(dict, j), &nd);
	    if (!xtx_sqlpred_levels(q, j + 1, nl, l, LOGICAL(is_enum)[j] == TRUE,
				    VECTOR_ELT(dict, j) == R_NilValue ? 0 : nd,
				    VECTOR_ELT(dict, j) == R_NilValue ? NULL : d)) ok = 0;
	}
	for (j = 0; j < np && ok; j++) {
	    SEXP L = VECTOR_ELT(Ls, j);
	    if (L == R_NilValue) continue;
	    if (!xtx_sqlpred_part(q, j + 1, nrows(VECTOR_ELT(Cs, j)), INTEGER(L), REAL(VECTOR_ELT(Cs, j)),
				  INTEGER(VECTOR_ELT(cols, j)))) ok = 0;
	}
	if (ok) rc = xtx_sqlpred_build(q, K, p, REAL(B));
    }
    if (rc == 0) {
	size_t len;
	char *c;
	ex = (const char **) R_alloc((size_t) (K > 0 ? K : 1), sizeof(char *));
	for (j = 0; j < K; j++) {
	    len = strlen(xtx_sqlpred_expr(q, j)) + 1;
	    c = (char *) R_alloc(len, 1);
	    memcpy(c, xtx_sqlpred_expr(q, j), len);
	    ex[j] = c;
	}
	len = strlen(xtx_sqlpred_joins(q)) + 1;
	c = (char *) R_alloc(len, 1);
	memcpy(c, xtx_sqlpred_joins(q), len);
	jn = c;
    }
    xtx_sqlpred_free(q);
    xtx_sql_free(g);
    if (rc == -2) core_error("incomplete description of the design for the predictions");
    if (rc != 0) core_error("out of memory");
    out = PROTECT(allocVector(VECSXP, 2));
    preds = allocVector(STRSXP, K);
    SET_VECTOR_ELT(out, 0, preds);
    for (j = 0; j < K; j++) SET_STRING_ELT(preds, j, mkCharCE(ex[j], CE_UTF8));
    SET_VECTOR_ELT(out, 1, ScalarString(mkCharCE(jn, CE_UTF8)));
    {
	SEXP nm = PROTECT(allocVector(STRSXP, 2));
	SET_STRING_ELT(nm, 0, mkChar("preds"));
	SET_STRING_ELT(nm, 1, mkChar("joins"));
	setAttrib(out, R_NamesSymbol, nm);
	UNPROTECT(1);
    }
    UNPROTECT(1);
    return out;
}

/* A text of the core by name (xtx_sql_text() in core/sqltext.c): `op`, and the list of its arguments, each character,
   numeric, logical or NULL.  Its strings are UTF-8, whatever the encoding of the arguments. */
SEXP xtx_c_sql_text(SEXP op, SEXP args)
{
    int i, j, rc, n = LENGTH(args);
    xtx_sql_arg *a = (xtx_sql_arg *) R_alloc((size_t) (n > 0 ? n : 1), sizeof *a);
    char *s;
    for (i = 0; i < n; i++) {
	SEXP e = VECTOR_ELT(args, i);
	a[i].n = LENGTH(e);
	a[i].s = NULL;
	a[i].x = NULL;
	if (TYPEOF(e) == STRSXP) {
	    const char **q = (const char **) R_alloc((size_t) (a[i].n + 1), sizeof(char *));
	    for (j = 0; j < a[i].n; j++) q[j] = Rf_translateCharUTF8(STRING_ELT(e, j));
	    a[i].s = q;
	} else if (e != R_NilValue) {
	    double *x = (double *) R_alloc((size_t) (a[i].n + 1), sizeof(double));
	    SEXP v = PROTECT(coerceVector(e, REALSXP));
	    for (j = 0; j < a[i].n; j++) x[j] = REAL(v)[j];
	    UNPROTECT(1);
	    a[i].x = x;
	}
    }
    rc = xtx_sql_text(cstr(op, 0), n, a, &s);
    if (rc == -2) core_error("unknown statement '%s', or arguments that do not fit it", cstr(op, 0));
    if (rc) core_error("out of memory");
    return ScalarString(mkCharCE(s, CE_UTF8));
}

/* ---- y0cf ---- */

/* Column sums with totals and missing-value terms: req = list(group, w, totals, bad (term numbers),
   bad_ok (SQL), use (per part: logical, or NULL)). */
SEXP xtx_c_sql_colsums_ex(SEXP a, SEXP req)
{
    xtx_sql *g = gen_from(a);
    xtx_sqlscan *sc;
    xtx_sql_colsums_req q = {0};
    SEXP gr = VECTOR_ELT(req, 0), w = VECTOR_ELT(req, 1), tot = VECTOR_ELT(req, 2), bad = VECTOR_ELT(req, 3),
	 ok = VECTOR_ELT(req, 4), use = VECTOR_ELT(req, 5);
    int nt = LENGTH(tot), nb = LENGTH(bad), np = use == R_NilValue ? 0 : LENGTH(use), i;
    const char **t = (const char **) R_alloc((size_t) (nt > 0 ? nt : 1), sizeof(char *));
    const char **o = (const char **) R_alloc((size_t) (nb > 0 ? nb : 1), sizeof(char *));
    int *u = (int *) R_alloc((size_t) (np > 0 ? np : 1), sizeof(int));
    if (!g) core_error("out of memory");
    for (i = 0; i < nt; i++) t[i] = cstr(tot, i);
    for (i = 0; i < nb; i++) o[i] = cstr(ok, i);
    for (i = 0; i < np; i++) u[i] = LOGICAL(use)[i] == TRUE;
    q.group = gr == R_NilValue ? NULL : cstr(gr, 0);
    q.w = w == R_NilValue ? NULL : cstr(w, 0);
    q.ntotals = nt; q.totals = t; q.nbad = nb; q.bad = INTEGER(bad); q.bad_ok = o;
    q.use = np ? u : NULL;
    q.sumw = asLogical(VECTOR_ELT(req, 6)) == TRUE;
    q.scale = VECTOR_ELT(req, 7) == R_NilValue ? NULL : cstr(VECTOR_ELT(req, 7), 0);
    sc = xtx_sql_colsums_scan_ex(g, &q);
    xtx_sql_free(g);
    if (!sc) core_error("out of memory");
    return scan_result(sc, a);
}
