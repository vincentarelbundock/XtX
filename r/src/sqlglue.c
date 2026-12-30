/*
 *  xtx: R entry points of the SQL generator of the C core (core/sql.c).
 *
 *  The description of a design arrives as plain vectors (see xtx_sql_args() in R/remote_generate.R), the
 *  generator is built and used inside one call, and its memory is freed before any R object is made (so
 *  that an R error cannot leak it).  Statements are the generator's, character for character.
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

#include <stdlib.h>
#include <string.h>
#include <R.h>
#include <Rinternals.h>
#include "xtx.h"

static void kw_finalize(SEXP p)
{
    xtx_sql_kw *kw = (xtx_sql_kw *) R_ExternalPtrAddr(p);
    if (kw) xtx_sql_kw_free(kw);
    R_ClearExternalPtr(p);
}

/* A set of keywords (character vector) as an external pointer. */
SEXP xtx_c_sql_kw(SEXP words)
{
    int n = LENGTH(words), i;
    const char **w = (const char **) R_alloc((size_t) (n > 0 ? n : 1), sizeof(char *));
    xtx_sql_kw *kw;
    SEXP p;
    for (i = 0; i < n; i++) w[i] = CHAR(STRING_ELT(words, i));
    kw = xtx_sql_kw_new(n, w);
    if (!kw) Rf_error("out of memory");
    p = PROTECT(R_MakeExternalPtr(kw, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(p, kw_finalize, TRUE);
    UNPROTECT(1);
    return p;
}

static const xtx_sql_kw *get_kw(SEXP p)
{
    if (p == R_NilValue) return NULL;
    if (TYPEOF(p) != EXTPTRSXP) Rf_error("invalid set of keywords");
    return (const xtx_sql_kw *) R_ExternalPtrAddr(p);
}

static const char *cstr(SEXP x, int i) { return CHAR(STRING_ELT(x, i)); }

/* A statement in the SQL of another database (dialect: its name; cols, kinds: see xtx_sql_translate()). */
SEXP xtx_c_sql_translate(SEXP dialect, SEXP sql, SEXP cols, SEXP kinds)
{
    int i, n = LENGTH(cols), d = xtx_sql_dialect(cstr(dialect, 0));
    const char **b = (const char **) R_alloc((size_t) (n > 0 ? n : 1), sizeof(char *));
    char *s;
    if (d < 0) Rf_error("unknown SQL dialect '%s'", cstr(dialect, 0));
    for (i = 0; i < n; i++) b[i] = cstr(cols, i);
    s = xtx_sql_translate(d, cstr(sql, 0), n, b, cstr(kinds, 0));
    if (!s) Rf_error("out of memory");
    return Rf_ScalarString(Rf_mkCharCE(s, CE_UTF8));
}

SEXP xtx_c_sql_repeatable(SEXP sql)
{
    int ok = xtx_sql_repeatable(cstr(sql, 0));
    if (ok < 0) Rf_error("out of memory");
    return ScalarLogical(ok);
}

/* Can the statement be put with others (fuse.c)? */
SEXP xtx_c_sql_fusible(SEXP sql, SEXP base_only)
{
    int ok = xtx_sql_fusible(cstr(sql, 0), asLogical(base_only));
    if (ok < 0) Rf_error("out of memory");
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
    if (!f) Rf_error("out of memory");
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

SEXP xtx_c_sql_quote(SEXP kwp, SEXP x)
{
    const xtx_sql_kw *kw = get_kw(kwp);
    int n = LENGTH(x), i;
    SEXP out = PROTECT(allocVector(STRSXP, n));
    for (i = 0; i < n; i++) {
	char *q = xtx_sql_quote(kw, cstr(x, i));
	if (!q) Rf_error("out of memory");
	SET_STRING_ELT(out, i, mkChar(q));
    }
    UNPROTECT(1);
    return out;
}

SEXP xtx_c_sql_vnames(SEXP j, SEXP k, SEXP u)
{
    int n = LENGTH(j), i;
    SEXP out = PROTECT(allocVector(STRSXP, n));
    for (i = 0; i < n; i++) {
	char *s = xtx_sql_vname(INTEGER(j)[i], INTEGER(k)[i], INTEGER(u)[i]);
	if (!s) Rf_error("out of memory");
	SET_STRING_ELT(out, i, mkChar(s));
    }
    UNPROTECT(1);
    return out;
}

/* y, if any, are the responses; w: the column of the weights, or NULL; the first n1 columns M are one column of
   the design (xtx_sql_wprod()). */
SEXP xtx_c_sql_prod(SEXP M, SEXP y, SEXP w, SEXP n1)
{
    int nM = LENGTH(M), nY = LENGTH(y), i;
    const char **m = (const char **) R_alloc((size_t) (nM > 0 ? nM : 1), sizeof(char *));
    const char **yy = (const char **) R_alloc((size_t) (nY > 0 ? nY : 1), sizeof(char *));
    char *s;
    for (i = 0; i < nM; i++) m[i] = cstr(M, i);
    for (i = 0; i < nY; i++) yy[i] = cstr(y, i);
    s = xtx_sql_wprod(nM, m, asInteger(n1), nY, yy, isNull(w) ? NULL : cstr(w, 0));
    if (!s) Rf_error("out of memory");
    return ScalarString(mkChar(s));
}

/* The description from the list of vectors made by xtx_sql_args(); NULL on failure. */
static xtx_sql *gen_from(SEXP a, SEXP kwp)
{
    SEXP kinds = VECTOR_ELT(a, 3), cols = VECTOR_ELT(a, 4), coltypes = VECTOR_ELT(a, 5), nlev = VECTOR_ELT(a, 6),
	 vsql = VECTOR_ELT(a, 7), pS = VECTOR_ELT(a, 8), pM = VECTOR_ELT(a, 9), pstr = VECTOR_ELT(a, 10),
	 pcols = VECTOR_ELT(a, 11);
    xtx_sql *g = xtx_sql_new(get_kw(kwp), cstr(VECTOR_ELT(a, 0), 0), cstr(VECTOR_ELT(a, 1), 0),
			     asReal(VECTOR_ELT(a, 2)));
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
SEXP xtx_c_sql_base(SEXP a, SEXP kwp, SEXP names, SEXP exprs, SEXP asis)
{
    int n = LENGTH(names), i;
    const char **nm = (const char **) R_alloc((size_t) (n > 0 ? n : 1), sizeof(char *));
    const char **ex = (const char **) R_alloc((size_t) (n > 0 ? n : 1), sizeof(char *));
    int *as = (int *) R_alloc((size_t) (n > 0 ? n : 1), sizeof(int));
    xtx_sql *g = gen_from(a, kwp);
    char *s = NULL;
    for (i = 0; i < n; i++) { nm[i] = cstr(names, i); ex[i] = cstr(exprs, i); as[i] = LOGICAL(asis)[i] == TRUE; }
    if (g) s = xtx_sql_base(g, n, nm, ex, as);
    xtx_sql_free(g);
    if (!s) Rf_error("out of memory");
    return ScalarString(mkChar(s));
}

/* The plan of a scan as R objects, then the scan freed: list(sql, masks, items (stmt, col, owner),
   roles (role, a, b), sets). A plain scan has no design description. */
static SEXP scan_result(xtx_sqlscan *sc, SEXP a)
{
    const char *base;
    int nst, ni, k, i;
    SEXP out, sql, masks, items, roles, sets, nm;
    if (LENGTH(a) >= 14)
        xtx_sqlscan_configure(sc, cstr(VECTOR_ELT(a, 12), 0), asLogical(VECTOR_ELT(a, 13)) == TRUE);
    nst = xtx_sqlscan_plan(sc);
    if (nst < 0) { xtx_sqlscan_free(sc); Rf_error("out of memory"); }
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
	SET_VECTOR_ELT(out, 0, ScalarString(mkChar(base)));
	sql = allocVector(STRSXP, nst);
	SET_VECTOR_ELT(out, 1, sql);
	for (k = 0; k < nst; k++) SET_STRING_ELT(sql, k, mkChar(q[k]));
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

/* A plain scan: the items U (list of integer vectors), expressions and whether each is summed. */
SEXP xtx_c_sql_scan(SEXP base, SEXP cells, SEXP by, SEXP limit, SEXP n, SEXP U, SEXP expr, SEXP agg)
{
    int nby = LENGTH(by), ni = LENGTH(U), i;
    const char **b = (const char **) R_alloc((size_t) (nby > 0 ? nby : 1), sizeof(char *));
    double lim = ISNAN(asReal(limit)) ? -1.0 : asReal(limit);
    xtx_sqlscan *sc;
    for (i = 0; i < nby; i++) b[i] = cstr(by, i);
    sc = xtx_sqlscan_new(cstr(base, 0), LENGTH(cells), INTEGER(cells), nby, b, lim, asReal(n));
    if (!sc) Rf_error("out of memory");
    for (i = 0; i < ni; i++)
	if (!xtx_sqlscan_add(sc, LENGTH(VECTOR_ELT(U, i)), INTEGER(VECTOR_ELT(U, i)), cstr(expr, i), LOGICAL(agg)[i] == TRUE)) {
	    xtx_sqlscan_free(sc);
	    Rf_error("out of memory");
	}
    return scan_result(sc, R_NilValue);
}

/* A request of the generator.  op "moments": req = list(ys, w, wy, gram, sum_y, cap, bad, transpose, response_gram, scales, diagonal);
   "colsums": list(group, w, cap).
   cap NA: not compressed. */
SEXP xtx_c_sql_request(SEXP a, SEXP kwp, SEXP op, SEXP req)
{
    xtx_sql *g = gen_from(a, kwp);
    xtx_sqlscan *sc = NULL;
    if (!g) Rf_error("out of memory");
    if (strcmp(cstr(op, 0), "moments") == 0) {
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
	q.cap = ISNAN(asReal(VECTOR_ELT(req, 5))) ? -1.0 : asReal(VECTOR_ELT(req, 5));
	q.transpose = asLogical(VECTOR_ELT(req, 7)) == TRUE;
	q.response_gram = asLogical(VECTOR_ELT(req, 8)) == TRUE;
        SEXP scales = VECTOR_ELT(req, 9);
        q.left = LENGTH(scales) == 2 ? cstr(scales, 0) : NULL;
        q.right = LENGTH(scales) == 2 ? cstr(scales, 1) : NULL;
        q.diagonal = asLogical(VECTOR_ELT(req, 10)) == TRUE;
	if (VECTOR_ELT(req, 6) != R_NilValue) {
	    /* na.pass: the parts with a missing value (logical, one per part) */
	    SEXP bad = VECTOR_ELT(req, 6);
	    int np = LENGTH(bad), t;
	    if (np != xtx_sql_nparts(g)) { xtx_sql_free(g); Rf_error("invalid number of missing-value flags"); }
	    int *b = (int *) R_alloc((size_t) (np > 0 ? np : 1), sizeof(int));
	    for (t = 0; t < np; t++) b[t] = LOGICAL(bad)[t] == TRUE;
	    sc = xtx_sql_moments_scan_na(g, &q, b);
	} else {
	    sc = xtx_sql_moments_scan(g, &q);
	}
    } else {
	SEXP gr = VECTOR_ELT(req, 0), w = VECTOR_ELT(req, 1);
	double cap = ISNAN(asReal(VECTOR_ELT(req, 2))) ? -1.0 : asReal(VECTOR_ELT(req, 2));
	sc = xtx_sql_colsums_scan(g, gr == R_NilValue ? NULL : cstr(gr, 0), w == R_NilValue ? NULL : cstr(w, 0), cap);
    }
    xtx_sql_free(g);
    if (!sc) Rf_error("out of memory");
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
SEXP xtx_c_sql_predict(SEXP a, SEXP kwp, SEXP levels, SEXP is_enum, SEXP dict, SEXP Ls, SEXP Cs, SEXP cols, SEXP B,
		       SEXP select)
{
    xtx_sql *g = gen_from(a, kwp);
    xtx_sqlpred *q = NULL;
    int nv = LENGTH(levels), np = LENGTH(Ls), K = ncols(B), p = nrows(B), j, rc = -1, ok = 1;
    const char **ex = NULL;
    const char *jn = NULL;
    SEXP out, preds;
    if (g) q = xtx_sqlpred_new(g, asLogical(select) == TRUE);
    if (q) {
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
    if (rc == -2) Rf_error("incomplete description of the design for the predictions");
    if (rc != 0) Rf_error("out of memory");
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

/* wby8: the statements about missing values, DISTINCT/count queries and the compression estimate (one entry
   point: `op` names the builder, `a` is the list of its arguments; see xtx_sql_text() in R/remote_generate.R).
   Strings are character vectors, or NULL where the builder allows none. */
static const char **cstrs(SEXP x, int *n)
{
    int i, m = x == R_NilValue ? 0 : LENGTH(x);
    const char **out = (const char **) R_alloc((size_t) (m > 0 ? m : 1), sizeof(char *));
    for (i = 0; i < m; i++) out[i] = cstr(x, i);
    *n = m;
    return out;
}

static const char *cstr0(SEXP x) { return x == R_NilValue ? NULL : cstr(x, 0); }

SEXP xtx_c_sql_text(SEXP op, SEXP kwp, SEXP a)
{
    const char *o = cstr(op, 0);
    const xtx_sql_kw *kw = get_kw(kwp);
    int n1, n2;
    char *s = NULL;
    if (strcmp(o, "var_ok") == 0) {
	const char **sq = cstrs(VECTOR_ELT(a, 2), &n2);
	const char **in = cstrs(VECTOR_ELT(a, 3), &n1);
	s = xtx_sql_var_ok(kw, asInteger(VECTOR_ELT(a, 0)), cstr0(VECTOR_ELT(a, 1)), n2, sq,
			   n1, in, n1 ? LOGICAL(VECTOR_ELT(a, 4)) : NULL);
    } else if (strcmp(o, "within") == 0) {
        s = xtx_sql_within(xtx_sql_dialect(cstr(VECTOR_ELT(a, 0), 0)), asInteger(VECTOR_ELT(a, 1)),
                           asInteger(VECTOR_ELT(a, 2)), cstr(VECTOR_ELT(a, 3), 0),
                           LENGTH(a) > 4 ? asReal(VECTOR_ELT(a, 4)) : 0);
    } else if (strcmp(o, "all_ok") == 0 || strcmp(o, "filter_ok") == 0) {
	const char **c = cstrs(VECTOR_ELT(a, 0), &n1);
	s = o[0] == 'a' ? xtx_sql_all_ok(n1, c) : xtx_sql_filter_ok(n1, c);
    } else if (strcmp(o, "na_terms") == 0) {
	const char **c = cstrs(VECTOR_ELT(a, 1), &n1);
	s = xtx_sql_na_terms(cstr(VECTOR_ELT(a, 0), 0), n1, c);
    } else if (strcmp(o, "count") == 0) {
	s = xtx_sql_count(cstr(VECTOR_ELT(a, 0), 0), cstr0(VECTOR_ELT(a, 1)));
    } else if (strcmp(o, "count_missing") == 0) {
	s = xtx_sql_count_missing(cstr(VECTOR_ELT(a, 0), 0), cstr(VECTOR_ELT(a, 1), 0));
    } else if (strcmp(o, "condition") == 0) {
	s = xtx_sql_condition(cstr(VECTOR_ELT(a, 0), 0), cstr(VECTOR_ELT(a, 1), 0), asLogical(VECTOR_ELT(a, 2)) == TRUE,
			      cstr0(VECTOR_ELT(a, 3)), asLogical(VECTOR_ELT(a, 4)) == TRUE, asLogical(VECTOR_ELT(a, 5)) == TRUE);
    } else if (strcmp(o, "key_range") == 0) {
	s = xtx_sql_key_range(cstr(VECTOR_ELT(a, 0), 0), cstr(VECTOR_ELT(a, 1), 0));
    } else if (strcmp(o, "copy") == 0) {
	s = xtx_sql_copy(kw, cstr(VECTOR_ELT(a, 0), 0), cstr(VECTOR_ELT(a, 1), 0));
    } else if (strcmp(o, "distinct") == 0) {
	const char **c = cstrs(VECTOR_ELT(a, 2), &n1);
	SEXP binary = LENGTH(a) > 4 ? VECTOR_ELT(a, 4) : R_NilValue;
	if (binary != R_NilValue && LENGTH(binary) != n1) Rf_error("Expected one collation flag per column.");
	s = xtx_sql_distinct(kw, cstr(VECTOR_ELT(a, 0), 0), cstr(VECTOR_ELT(a, 1), 0), n1, c,
			     binary == R_NilValue ? NULL : LOGICAL(binary),
			     cstr0(VECTOR_ELT(a, 3)));
    } else if (strcmp(o, "tuple") == 0) {
	const char **f = cstrs(VECTOR_ELT(a, 0), &n1);
	s = xtx_sql_tuple(n1, f);
    } else if (strcmp(o, "levels") == 0) {
	const char **f = cstrs(VECTOR_ELT(a, 2), &n1);
	s = xtx_sql_levels(cstr(VECTOR_ELT(a, 0), 0), cstr(VECTOR_ELT(a, 1), 0), n1, f, asLogical(VECTOR_ELT(a, 3)) == TRUE);
    } else if (strcmp(o, "est_sample") == 0) {
	const char **d = cstrs(VECTOR_ELT(a, 3), &n1);
	s = xtx_sql_est_sample(kw, cstr(VECTOR_ELT(a, 0), 0), cstr0(VECTOR_ELT(a, 1)), asReal(VECTOR_ELT(a, 2)), n1, d,
			       cstr(VECTOR_ELT(a, 4), 0));
    } else if (strcmp(o, "est_patterns") == 0) {
	const char **k = cstrs(VECTOR_ELT(a, 2), &n1);
	const char **g = cstrs(VECTOR_ELT(a, 3), &n2);
	s = xtx_sql_est_patterns(kw, cstr(VECTOR_ELT(a, 0), 0), cstr(VECTOR_ELT(a, 1), 0), n1, k, n2, g);
    } else {
	Rf_error("unknown statement");
    }
    if (!s) Rf_error("out of memory");
    return ScalarString(mkChar(s));
}

/* ---- y0cf ---- */

/* Column sums with totals and missing-value terms: req = list(group, w, totals, bad (term numbers),
   bad_ok (SQL), use (per part: logical, or NULL), cap). */
SEXP xtx_c_sql_colsums_ex(SEXP a, SEXP kwp, SEXP req)
{
    xtx_sql *g = gen_from(a, kwp);
    xtx_sqlscan *sc;
    xtx_sql_colsums_req q;
    SEXP gr = VECTOR_ELT(req, 0), w = VECTOR_ELT(req, 1), tot = VECTOR_ELT(req, 2), bad = VECTOR_ELT(req, 3),
	 ok = VECTOR_ELT(req, 4), use = VECTOR_ELT(req, 5), cap = VECTOR_ELT(req, 6);
    int nt = LENGTH(tot), nb = LENGTH(bad), np = use == R_NilValue ? 0 : LENGTH(use), i;
    const char **t = (const char **) R_alloc((size_t) (nt > 0 ? nt : 1), sizeof(char *));
    const char **o = (const char **) R_alloc((size_t) (nb > 0 ? nb : 1), sizeof(char *));
    int *u = (int *) R_alloc((size_t) (np > 0 ? np : 1), sizeof(int));
    if (!g) Rf_error("out of memory");
    for (i = 0; i < nt; i++) t[i] = cstr(tot, i);
    for (i = 0; i < nb; i++) o[i] = cstr(ok, i);
    for (i = 0; i < np; i++) u[i] = LOGICAL(use)[i] == TRUE;
    q.group = gr == R_NilValue ? NULL : cstr(gr, 0);
    q.w = w == R_NilValue ? NULL : cstr(w, 0);
    q.ntotals = nt; q.totals = t; q.nbad = nb; q.bad = INTEGER(bad); q.bad_ok = o;
    q.use = np ? u : NULL;
    q.cap = ISNAN(asReal(cap)) ? -1.0 : asReal(cap);
    sc = xtx_sql_colsums_scan_ex(g, &q);
    xtx_sql_free(g);
    if (!sc) Rf_error("out of memory");
    return scan_result(sc, a);
}

/* Compressed patterns: z, w (NULL: none), keys (SQL), cap. */
SEXP xtx_c_sql_patterns(SEXP a, SEXP kwp, SEXP z, SEXP w, SEXP keys, SEXP cap)
{
    xtx_sql *g = gen_from(a, kwp);
    xtx_sqlscan *sc;
    int nk = LENGTH(keys), i;
    const char **k = (const char **) R_alloc((size_t) (nk > 0 ? nk : 1), sizeof(char *));
    if (!g) Rf_error("out of memory");
    for (i = 0; i < nk; i++) k[i] = cstr(keys, i);
    sc = xtx_sql_patterns_scan(g, cstr(z, 0), w == R_NilValue ? NULL : cstr(w, 0), nk, k,
			       ISNAN(asReal(cap)) ? -1.0 : asReal(cap));
    xtx_sql_free(g);
    if (!sc) Rf_error("out of memory");
    return scan_result(sc, a);
}

SEXP xtx_c_sql_patterns_pass(SEXP a, SEXP kwp, SEXP base, SEXP nkeys)
{
    xtx_sql *g = gen_from(a, kwp);
    char *s;
    if (!g) Rf_error("out of memory");
    s = xtx_sql_patterns_pass(g, cstr(base, 0), asInteger(nkeys));
    xtx_sql_free(g);
    if (!s) Rf_error("out of memory");
    return ScalarString(mkChar(s));
}
