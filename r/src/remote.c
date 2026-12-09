/*
 *  xtx: assembly of remote designs, from R: the products of a design whose
 *  rows stay in a database, from the sums its scans return by cell of the
 *  terms' factors (core/assemble.c).  R/remote_assemble.R builds the
 *  arguments.
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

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
