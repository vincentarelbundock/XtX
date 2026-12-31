/*
 *  xtx: assembly of remote designs, from R: the products of a design whose
 *  rows stay in a database, from the sums its scans return by cell of the
 *  terms' factors (core/assemble.c).  R/remote_assemble.R builds the
 *  arguments.
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <R.h>
#include <Rinternals.h>
#include "xtx.h"

/* The terms of a design from its description: a list per term of
   list(off, count, kind, var, size, fnc, cm, C): the components in the order of the
   term (kind 0 a factor with `size` levels and the contrast matrix cm[[k]]
   of `fnc` columns, or no cm for a general term; kind 1 a numeric variable
   with `size` columns), `var` their 0-based variables, and C the contrast
   matrix of a general term (else NULL). */
static void build_rdesign(xtx_rdesign *D, SEXP desc, int p, int nvar, SEXP cap_)
{
    int nt = LENGTH(desc);
    D->p = p;
    D->nt = nt;
    D->nvar = nvar;
    D->cap = isNull(cap_) ? 0.0 : asReal(cap_);
    D->ndense = D->ndirect = 0;
    D->t = (sterm *) R_alloc(nt > 0 ? nt : 1, sizeof(sterm));
    const double **C = (const double **) R_alloc(nt > 0 ? nt : 1, sizeof(double *));
    D->C = (const double *const *) C;
    size_t total = 0;
    for (int t = 0; t < nt; t++) {
	SEXP el = VECTOR_ELT(desc, t);
	total += xtx_core_term_store(LENGTH(VECTOR_ELT(el, 2)));
    }
    char *store = (char *) R_alloc(total > 0 ? total : 1, 1);
    for (int t = 0; t < nt; t++) {
	SEXP el = VECTOR_ELT(desc, t);
	int off = asInteger(VECTOR_ELT(el, 0)), count = asInteger(VECTOR_ELT(el, 1));
	const int *kind = INTEGER(VECTOR_ELT(el, 2)), *var = INTEGER(VECTOR_ELT(el, 3)),
	    *size = INTEGER(VECTOR_ELT(el, 4)), *fnc = INTEGER(VECTOR_ELT(el, 5));
	SEXP cm = VECTOR_ELT(el, 6), Cm = VECTOR_ELT(el, 7);
	int nc = LENGTH(VECTOR_ELT(el, 2));
	if (nc >= SMAXC) error("internal error: term with too many variables");
	sterm *T = &D->t[t];
	if (nc == 0) {
	    xtx_core_term_intercept(T, off);
	    T->count = count;
	} else {
	    xtx_core_term_begin(T, off, count, nc, store);
	    store += xtx_core_term_store(nc);
	    for (int c = 0; c < nc; c++) {
		if (var[c] < 0 || var[c] >= nvar) error("internal error: a term has a variable the design does not have");
		if (kind[c] == 0) {
		    SEXP m = isNull(cm) ? R_NilValue : VECTOR_ELT(cm, c);
		    if (xtx_is_cmap(m)) {
			if (LENGTH(m) != size[c] || xtx_cm_ncol(m) != fnc[c])
			    error("internal error: a contrast map does not match its factor");
			xtx_core_term_factor_map(T, var[c], 1, NULL, 0, INTEGER_RO(m), size[c], fnc[c]);
		    } else
			xtx_core_term_factor(T, var[c], 1, NULL, 0, isNull(m) ? NULL : REAL_RO(m), size[c], fnc[c]);
		} else {
		    xtx_core_term_numeric(T, var[c], NULL, size[c]);
		}
	    }
	    xtx_core_term_end(T);
	}
	C[t] = isNull(Cm) ? NULL : REAL_RO(Cm);
    }
}

/* The cells of the items: list per item of list(t1, u1, t2, u2, k, vars, codes, grp, m),
   the terms (0-based) and numeric products, the response, the variables
   whose codes the cells carry and their codes (1-based), the group of each
   cell (0-based) or NULL, and the sums. */
static xtx_ritem *build_items(SEXP items, int nvar)
{
    int ni = LENGTH(items);
    xtx_ritem *it = (xtx_ritem *) R_alloc(ni > 0 ? ni : 1, sizeof(xtx_ritem));
    for (int j = 0; j < ni; j++) {
	SEXP el = VECTOR_ELT(items, j);
	xtx_ritem *x = &it[j];
	x->t1 = asInteger(VECTOR_ELT(el, 0));
	x->u1 = asInteger(VECTOR_ELT(el, 1));
	x->t2 = asInteger(VECTOR_ELT(el, 2));
	x->u2 = asInteger(VECTOR_ELT(el, 3));
	x->k = asInteger(VECTOR_ELT(el, 4));
	SEXP vars = VECTOR_ELT(el, 5), codes = VECTOR_ELT(el, 6), grp = VECTOR_ELT(el, 7), m = VECTOR_ELT(el, 8);
	if (!isReal(m)) error("internal error: the sums of the cells are not doubles");
	x->n = XLENGTH(m);
	x->m = REAL_RO(m);
	const int **code = (const int **) R_alloc(nvar > 0 ? nvar : 1, sizeof(int *));
	for (int v = 0; v < nvar; v++) code[v] = NULL;
	for (int c = 0; c < LENGTH(vars); c++) {
	    int v = INTEGER(vars)[c];
	    SEXP cc = VECTOR_ELT(codes, c);
	    if (v < 0 || v >= nvar || !isInteger(cc) || XLENGTH(cc) != x->n)
		error("internal error: the codes of the cells do not match their sums");
	    code[v] = INTEGER_RO(cc);
	}
	x->code = code;
	if (isNull(grp)) x->grp = NULL;
	else {
	    if (!isInteger(grp) || XLENGTH(grp) != x->n) error("internal error: the groups of the cells do not match their sums");
	    x->grp = INTEGER_RO(grp);
	}
    }
    return it;
}

static SEXP with_paths(SEXP out, const xtx_rdesign *D)
{
    SEXP paths = PROTECT(allocVector(INTSXP, 2));
    INTEGER(paths)[0] = (int) D->ndense;
    INTEGER(paths)[1] = (int) D->ndirect;
    setAttrib(out, install("paths"), paths);
    UNPROTECT(1);
    return out;
}

/* X'WX (p x p) from the sums of the pairs of terms. */
SEXP xtx_remote_gram(SEXP desc, SEXP items, SEXP p_, SEXP nvar_, SEXP cap_)
{
    int p = asInteger(p_), nvar = asInteger(nvar_);
    xtx_rdesign D;
    build_rdesign(&D, desc, p, nvar, cap_);
    xtx_ritem *it = build_items(items, nvar);
    SEXP out = PROTECT(allocMatrix(REALSXP, p, p));
    xtx_core_remote_gram(&D, LENGTH(items), it, REAL(out));
    with_paths(out, &D);
    UNPROTECT(1);
    return out;
}

/* X'WY (p x K). */
SEXP xtx_remote_xty(SEXP desc, SEXP items, SEXP p_, SEXP nvar_, SEXP K_, SEXP cap_)
{
    int p = asInteger(p_), nvar = asInteger(nvar_), K = asInteger(K_);
    xtx_rdesign D;
    build_rdesign(&D, desc, p, nvar, cap_);
    xtx_ritem *it = build_items(items, nvar);
    SEXP out = PROTECT(allocMatrix(REALSXP, p, K));
    xtx_core_remote_xty(&D, K, LENGTH(items), it, REAL(out));
    with_paths(out, &D);
    UNPROTECT(1);
    return out;
}

/* The sums of the columns within G groups (G x p). */
SEXP xtx_remote_gsum(SEXP desc, SEXP items, SEXP p_, SEXP nvar_, SEXP G_, SEXP cap_)
{
    int p = asInteger(p_), nvar = asInteger(nvar_), G = asInteger(G_);
    xtx_rdesign D;
    build_rdesign(&D, desc, p, nvar, cap_);
    xtx_ritem *it = build_items(items, nvar);
    SEXP out = PROTECT(allocMatrix(REALSXP, G, p));
    xtx_core_remote_gsum(&D, G, LENGTH(items), it, REAL(out));
    with_paths(out, &D);
    UNPROTECT(1);
    return out;
}

static int *zero_based(SEXP cols, int *n)
{
    *n = LENGTH(cols);
    int *z = (int *) R_alloc(*n > 0 ? *n : 1, sizeof(int));
    for (int i = 0; i < *n; i++) z[i] = INTEGER(cols)[i] - 1;
    return z;
}

/* The rules for missing values on copies of X'X, X'y and Y'Y (each may be NULL):
   `cols` the 1-based columns with a missing value, `ymiss` a logical per response. */
SEXP xtx_remote_na(SEXP xtx, SEXP xty, SEXP yty, SEXP cols, SEXP ymiss, SEXP naw, SEXP p_, SEXP K_)
{
    int p = asInteger(p_), K = asInteger(K_), nna;
    int *nacol = zero_based(cols, &nna);
    int *ym = (int *) R_alloc(K > 0 ? K : 1, sizeof(int));
    for (int k = 0; k < K; k++) ym[k] = LENGTH(ymiss) > k && LOGICAL(ymiss)[k] == 1;
    SEXP out = PROTECT(allocVector(VECSXP, 3));
    SEXP a[3] = {xtx, xty, yty};
    double *d[3];
    for (int i = 0; i < 3; i++) {
	if (isNull(a[i])) { d[i] = NULL; continue; }
	SEXP c = SET_VECTOR_ELT(out, i, duplicate(a[i]));
	d[i] = REAL(c);
    }
    xtx_core_remote_na(p, K, nacol, nna, ym, asLogical(naw) == 1, NA_REAL, d[0], d[1], d[2]);
    UNPROTECT(1);
    return out;
}

/* The same for the sums by group (G x p): `gna` a logical per group, or NULL for all. */
SEXP xtx_remote_na_gsum(SEXP sums, SEXP cols, SEXP gna, SEXP naw)
{
    int G = nrows(sums), p = ncols(sums), nna;
    int *nacol = zero_based(cols, &nna);
    int *g = NULL;
    if (!isNull(gna)) {
	g = (int *) R_alloc(G > 0 ? G : 1, sizeof(int));
	for (int i = 0; i < G; i++) g[i] = LOGICAL(gna)[i] == 1;
    }
    SEXP out = PROTECT(duplicate(sums));
    xtx_core_remote_na_gsum(G, p, nacol, nna, g, asLogical(naw) == 1, NA_REAL, REAL(out));
    UNPROTECT(1);
    return out;
}

/* ---- y0cf: the design of the cells of a grouped scan ---- */

/* The values of a column of cells as ints (a missing value INT_MIN) or doubles, converted if need be. */
static const int *as_ints(SEXP x)
{
    int n = LENGTH(x);
    if (TYPEOF(x) == INTSXP) return INTEGER(x);
    if (TYPEOF(x) != REALSXP) error("internal error: a column of codes of the cells is not numeric");
    int *z = (int *) R_alloc(n > 0 ? n : 1, sizeof(int));
    for (int i = 0; i < n; i++) z[i] = ISNAN(REAL(x)[i]) ? INT_MIN : (int) REAL(x)[i];
    return z;
}

static const double *as_doubles(SEXP x)
{
    int n = LENGTH(x);
    if (TYPEOF(x) == REALSXP) return REAL(x);
    if (TYPEOF(x) != INTSXP && TYPEOF(x) != LGLSXP) error("internal error: a numeric column of the cells is not numeric");
    double *z = (double *) R_alloc(n > 0 ? n : 1, sizeof(double));
    for (int i = 0; i < n; i++) z[i] = INTEGER(x)[i] == NA_INTEGER ? NA_REAL : (double) INTEGER(x)[i];
    return z;
}

SEXP xtx_repair_rows(SEXP width)
{
    return ScalarInteger(xtx_block_rows(asInteger(width), XTX_REPAIR_BLOCK));
}

SEXP xtx_group_values(SEXP groups, SEXP p, SEXP q)
{
    return ScalarReal(xtx_group_size(asInteger(groups), asInteger(p), asInteger(q)));
}

SEXP xtx_core_defaults(void)
{
    SEXP out = PROTECT(allocVector(REALSXP, 3));
    REAL(out)[0] = XTX_TABLE_CAP;
    REAL(out)[1] = XTX_COMPRESS_MAX;
    REAL(out)[2] = XTX_GROUP_MAX;
    UNPROTECT(1);
    return out;
}

/* The design of the cells of a scan: parts = list per part of list(col (1-based design columns),
   S (variables, from 1), strides, M (names of the numeric columns), C (L x ncol)); `res` the data frame of the
   cells (codes __xtx_c<j>, numeric columns by name). */
SEXP xtx_remote_cell_design(SEXP res, SEXP parts, SEXP p_)
{
    int G = LENGTH(res) ? LENGTH(VECTOR_ELT(res, 0)) : 0, p = asInteger(p_), np = LENGTH(parts);
    SEXP nms = PROTECT(getAttrib(res, R_NamesSymbol));
    xtx_cellpart *q = (xtx_cellpart *) R_alloc(np > 0 ? np : 1, sizeof(xtx_cellpart));
    for (int t = 0; t < np; t++) {
	SEXP el = VECTOR_ELT(parts, t), col = VECTOR_ELT(el, 0), S = VECTOR_ELT(el, 1), st = VECTOR_ELT(el, 2),
	     M = VECTOR_ELT(el, 3), C = VECTOR_ELT(el, 4);
	int nS = LENGTH(S), nM = LENGTH(M);
	int *cc = (int *) R_alloc(LENGTH(col) > 0 ? LENGTH(col) : 1, sizeof(int));
	const int **code = (const int **) R_alloc(nS > 0 ? nS : 1, sizeof(int *));
	const double **mv = (const double **) R_alloc(nM > 0 ? nM : 1, sizeof(double *));
	for (int j = 0; j < LENGTH(col); j++) cc[j] = INTEGER(col)[j] - 1;
	for (int s = 0; s < nS; s++) {
	    char nm[32];
	    snprintf(nm, sizeof nm, "__xtx_c%d", INTEGER(S)[s]);
	    code[s] = NULL;
	    for (int c = 0; c < LENGTH(res); c++)
		if (strcmp(CHAR(STRING_ELT(nms, c)), nm) == 0) { code[s] = as_ints(VECTOR_ELT(res, c)); break; }
	    if (!code[s]) error("internal error: the cells have no codes for variable %d", INTEGER(S)[s]);
	}
	for (int m = 0; m < nM; m++) {
	    mv[m] = NULL;
	    for (int c = 0; c < LENGTH(res); c++)
		if (strcmp(CHAR(STRING_ELT(nms, c)), CHAR(STRING_ELT(M, m))) == 0) {
		    mv[m] = as_doubles(VECTOR_ELT(res, c));
		    break;
		}
	    if (!mv[m]) error("internal error: the cells have no column %s", CHAR(STRING_ELT(M, m)));
	}
	q[t].ncol = LENGTH(col); q[t].col = cc; q[t].nS = nS; q[t].code = code; q[t].strides = REAL(st);
	q[t].nM = nM; q[t].M = mv; q[t].L = nrows(C); q[t].C = REAL(C); q[t].map = NULL;
    }
    SEXP out = PROTECT(allocMatrix(REALSXP, G, p));
    xtx_core_cell_design(G, p, np, q, NA_REAL, REAL(out));
    UNPROTECT(2);
    return out;
}

static void read_values(SEXP x, int k, xtx_value *v)
{
    const double *d = REAL_RO(x);
    for (int i = 0; i < k; i++, d += 6)
	v[i] = (xtx_value) {(int) d[0], (int) d[1], (xtx_len) d[2], (xtx_len) d[3], (int) d[4], (int) d[5]};
}

/* Operation kinds, value types, steps and the row programs of ordinary products. */
SEXP xtx_graph_names(void)
{
    SEXP out = PROTECT(allocVector(VECSXP, 4));
    for (int t = 0; t < 3; t++) {
	int k, n = 0;
	for (k = 0; k < 256; k++) n += xtx_plan_name(t, k) != NULL;
	SEXP x = allocVector(INTSXP, n), nm;
	SET_VECTOR_ELT(out, t, x);
	setAttrib(x, R_NamesSymbol, nm = allocVector(STRSXP, n));
	for (k = n = 0; k < 256; k++) if (xtx_plan_name(t, k)) {
	    INTEGER(x)[n] = k;
	    SET_STRING_ELT(nm, n++, mkChar(xtx_plan_name(t, k)));
	}
    }
    int count = 0, code[XTX_EXPR_MAX];
    while (xtx_primitive_name(count)) count++;
    SEXP programs = PROTECT(allocVector(VECSXP, count));
    SEXP names = PROTECT(allocVector(STRSXP, count));
    for (int i = 0; i < count; i++) {
        const char *name = xtx_primitive_name(i);
        int n = xtx_primitive_code(i, code);
        if (n <= 0 || n > XTX_EXPR_MAX) error("Invalid row program for %s", name);
        SET_STRING_ELT(names, i, mkChar(name));
        SEXP packet = SET_VECTOR_ELT(programs, i, allocVector(INTSXP, n));
        memcpy(INTEGER(packet), code, (size_t)n * sizeof(int));
    }
    setAttrib(programs, R_NamesSymbol, names);
    SET_VECTOR_ELT(out, 3, programs);
    UNPROTECT(3);
    return out;
}

/* Both blocks and closed functions (NULL state) supply six fields per
   value: type, rank, rows, columns, design, weights. */
SEXP xtx_graph_plan(SEXP graph, SEXP state, SEXP outside, SEXP value)
{
    if (!isInteger(graph) || !(isNull(state) || isInteger(state)) || !isReal(outside) ||
        !isReal(value) || LENGTH(outside) % 6) error("Invalid graph");
    int n = isNull(state) ? 0 : LENGTH(state), k = LENGTH(outside) / 6, size = 0, count = 0;
    if (XLENGTH(value) != 6 * (R_xlen_t)n) error("Invalid graph");
    xtx_value *v = (xtx_value *) R_alloc((size_t) n + k + 1, sizeof(xtx_value));
    read_values(outside, k, v);
    read_values(value, n, v + k);
    SEXP out = PROTECT(allocVector(VECSXP, 2)), stage = allocVector(INTSXP, n), steps;
    SET_VECTOR_ELT(out, 0, stage);
    int *plan = xtx_plan(n, LENGTH(graph), INTEGER_RO(graph), isNull(state) ? NULL : INTEGER_RO(state),
                         k, v, v + k, 1, INTEGER(stage), &size);
    if (!plan) error("Invalid graph");
    int *copy = (int *) R_alloc(size, sizeof(int)); /* (an error in allocVector() frees nothing) */
    memcpy(copy, plan, (size_t) size * sizeof(int));
    free(plan);
    for (int i = 1; i < size; i += copy[i] + 1) count++;
    SET_VECTOR_ELT(out, 1, steps = allocVector(VECSXP, count));
    for (int i = 1, j = 0; i < size; i += copy[i] + 1, j++) {
	SEXP one = allocVector(INTSXP, copy[i]);
	SET_VECTOR_ELT(steps, j, one);
	memcpy(INTEGER(one), copy + i + 1, (size_t) copy[i] * sizeof(int));
    }
    UNPROTECT(1);
    return out;
}

/* One vector of checked SQL expressions per design or input. Derive
   lengths here so the generator never reads past a host vector. */
static const char **row_sql_parts(SEXP parts, int *lengths)
{
    int n = LENGTH(parts), size = 0;
    for (int i = 0; i < n; i++) {
        SEXP x = VECTOR_ELT(parts,i);
        if (TYPEOF(x) != STRSXP || !XLENGTH(x) || XLENGTH(x) > INT_MAX - size)
            error("Invalid prepared SQL columns");
        size += lengths[i] = LENGTH(x);
    }
    const char **out = (const char **) R_alloc(size ? size : 1, sizeof(char *));
    int pos = 0;
    for (int i = 0; i < n; i++) {
        SEXP x = VECTOR_ELT(parts,i);
        for (int j = 0; j < lengths[i]; j++) {
            SEXP expr = STRING_ELT(x,j);
            if (expr == NA_STRING) error("Missing SQL column");
            out[pos++] = translateCharUTF8(expr);
        }
    }
    return out;
}

static SEXP row_sql_string(void *sql)
{
    return ScalarString(mkCharCE((const char *)sql, CE_UTF8));
}

SEXP xtx_c_rows_sql(SEXP source, SEXP designs, SEXP inputs, SEXP ops, SEXP results,
                    SEXP key, SEXP pairs)
{
    if (TYPEOF(source) != STRSXP || XLENGTH(source) != 1 || STRING_ELT(source,0) == NA_STRING ||
        TYPEOF(designs) != VECSXP || !XLENGTH(designs) || XLENGTH(designs) > XTX_EXPR_MAX ||
        TYPEOF(inputs) != VECSXP || XLENGTH(inputs) > XTX_EXPR_MAX ||
        !isInteger(ops) || isArray(ops) || !XLENGTH(ops) || XLENGTH(ops) > 3*XTX_EXPR_MAX || XLENGTH(ops)%3 ||
        !isInteger(results) || isArray(results) || !XLENGTH(results) || XLENGTH(results) > 6*XTX_EXPR_MAX ||
        XLENGTH(results)%6 ||
        (!isNull(key) && (TYPEOF(key) != STRSXP || XLENGTH(key) != 1 || STRING_ELT(key,0) == NA_STRING)) ||
        (!isNull(pairs) && (!isInteger(pairs) || isArray(pairs) ||
                            XLENGTH(pairs)%2 || XLENGTH(pairs)/2 > INT_MAX)))
        error("Invalid prepared SQL arguments");
    const char *group = isNull(key) ? NULL : translateCharUTF8(STRING_ELT(key,0));
    int widths[XTX_EXPR_MAX], lengths[XTX_EXPR_MAX];
    const char **cols = row_sql_parts(designs,widths);
    const char **values = row_sql_parts(inputs,lengths);
    char *sql = xtx_rows_sql(translateCharUTF8(STRING_ELT(source,0)), LENGTH(designs), widths, cols,
                             LENGTH(inputs), lengths, values, LENGTH(ops)/3, INTEGER_RO(ops),
                             LENGTH(results)/6, INTEGER_RO(results), group,
                             isNull(pairs) ? 0 : (int)(XLENGTH(pairs)/2),
                             isNull(pairs) ? NULL : INTEGER_RO(pairs));
    return sql ? R_ExecWithCleanup(row_sql_string,sql,free,sql) : R_NilValue;
}
