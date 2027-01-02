/*
 *  XtX core: the SQL generator of remote designs (DuckDB): base and scan statements from a description of the terms
 *  (Kata m6nd; see xtx_core.h and notes/remote-shared-sql.md).
 *
 *  The statements are those the R engine sent before the generator moved here (r/inst/remote-golden freezes
 *  their text), so that a second host (Python) sends the same bytes.  Everything is C99 and plain arrays: no host
 *  types, no JSON.
 */

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "xtx_core.h"
#include "xtx_sbuf.h"

static char *dupstr(const char *s)
{
    size_t n = strlen(s);
    char *p = (char *) malloc(n + 1);
    if (p) memcpy(p, s, n + 1);
    return p;
}

static int cmp_bytes(const void *a, const void *b) { return strcmp(*(const char *const *) a, *(const char *const *) b); }
static int cmp_int(const void *a, const void *b) { int x = *(const int *) a, y = *(const int *) b; return (x > y) - (x < y); }

char *xtx_sql_quote(const char *name)
{
    sbuf b;
    sb_init(&b);
    quote_into(&b, name);
    return sb_take(&b);
}

int xtx_sql_is_column(const char *e)
{
    e += strspn(e, "(");
    if (strncmp(e, "CAST(s.\"", 8) != 0) return 0;
    for (e += 8; *e && (*e != '"' || e[1] == '"'); e++) if (*e == '"') e++;
    if (strncmp(e, "\" AS DOUBLE)", 12) != 0) return 0;
    e += 12;
    return e[strspn(e, ")")] == '\0';
}

/* ------------------------------------------------------------------------
   The description
   ------------------------------------------------------------------------ */
typedef struct { int kind, coltype, nlevels, nsql; char *col; char **sql; } sqlvar;
typedef struct { int nS, nM, ncols; int *S; char **M; double *strides; } sqlpart;

struct xtx_sql {
    char *select, *filter;
    int nvar, nvar_cap, npart, npart_cap;
    sqlvar *var;
    sqlpart *part;
};

xtx_sql *xtx_sql_new(const char *select, const char *filter)
{
    xtx_sql *g = (xtx_sql *) calloc(1, sizeof *g);
    if (!g) return NULL;
    g->select = dupstr(select);
    g->filter = dupstr(filter);
    if (!g->select || !g->filter) { xtx_sql_free(g); return NULL; }
    return g;
}

static void free_strs(char **s, int n)
{
    int i;
    if (!s) return;
    for (i = 0; i < n; i++) free(s[i]);
    free(s);
}

void xtx_sql_free(xtx_sql *g)
{
    int i;
    if (!g) return;
    for (i = 0; i < g->nvar; i++) { free(g->var[i].col); free_strs(g->var[i].sql, g->var[i].nsql); }
    for (i = 0; i < g->npart; i++) { free(g->part[i].S); free_strs(g->part[i].M, g->part[i].nM); free(g->part[i].strides); }
    free(g->var); free(g->part); free(g->select); free(g->filter);
    free(g);
}

/* A copy of n strings (NULL entries: none), or NULL when n is 0 or on failure (`ok` says which). */
static char **dup_strs(int n, const char *const *s, int *ok)
{
    char **out;
    int i;
    *ok = 1;
    if (n <= 0) return NULL;
    out = (char **) calloc((size_t) n, sizeof(char *));
    if (!out) { *ok = 0; return NULL; }
    for (i = 0; i < n; i++)
	if (!(out[i] = dupstr(s[i]))) { free_strs(out, n); *ok = 0; return NULL; }
    return out;
}

int xtx_sql_add_var(xtx_sql *g, int kind, const char *col, int coltype, int nlevels,
		    int nsql, const char *const *sql)
{
    sqlvar *v;
    int ok;
    if (g->nvar == g->nvar_cap) {
	int cap = g->nvar_cap ? 2 * g->nvar_cap : 8;
	sqlvar *q = (sqlvar *) realloc(g->var, (size_t) cap * sizeof *q);
	if (!q) return 0;
	g->var = q;
	g->nvar_cap = cap;
    }
    v = &g->var[g->nvar];
    memset(v, 0, sizeof *v);
    v->kind = kind; v->coltype = coltype; v->nlevels = nlevels;
    v->col = col ? dupstr(col) : NULL;
    v->sql = dup_strs(kind == XTX_SQL_NUMERIC ? nsql : 0, sql, &ok);
    v->nsql = kind == XTX_SQL_NUMERIC ? nsql : 0;
    if ((col && !v->col) || !ok) { free(v->col); free_strs(v->sql, v->nsql); return 0; }
    return ++g->nvar;
}

int xtx_sql_add_part(xtx_sql *g, int nS, const int *S, int nM, const char *const *M,
		     const double *strides, int ncols)
{
    sqlpart *t;
    int ok, i;
    if (g->npart == g->npart_cap) {
	int cap = g->npart_cap ? 2 * g->npart_cap : 8;
	sqlpart *q = (sqlpart *) realloc(g->part, (size_t) cap * sizeof *q);
	if (!q) return 0;
	g->part = q;
	g->npart_cap = cap;
    }
    t = &g->part[g->npart];
    memset(t, 0, sizeof *t);
    t->nS = nS; t->nM = nM; t->ncols = ncols;
    if (nS > 0) {
	t->S = (int *) malloc((size_t) nS * sizeof(int));
	if (!t->S) return 0;
	for (i = 0; i < nS; i++) t->S[i] = S[i];
	if (strides) {
	    t->strides = (double *) malloc((size_t) nS * sizeof(double));
	    if (!t->strides) { free(t->S); return 0; }
	    for (i = 0; i < nS; i++) t->strides[i] = strides[i];
	}
    }
    t->M = dup_strs(nM, M, &ok);
    if (!ok) { free(t->S); free(t->strides); return 0; }
    return ++g->npart;
}

int xtx_sql_nparts(const xtx_sql *g) { return g->npart; }

/* ------------------------------------------------------------------------
   Statements: names, keys, base, products
   ------------------------------------------------------------------------ */
static void vname_into(sbuf *b, int j, int k, int u)
{
    if (k == 1) sb_printf(b, "__xtx_v%d", j);
    else sb_printf(b, "__xtx_v%d_%d", j, u);
}

char *xtx_sql_vname(int j, int k, int u)
{
    sbuf b;
    sb_init(&b);
    vname_into(&b, j, k, u);
    return sb_take(&b);
}

/* Is the variable a factor of numbers? They are grouped as they are, faster
   than by their text and as exact. Only the result has the text. */
static int is_number(const sqlvar *v)
{
    return v->kind == XTX_SQL_FACTOR && (v->coltype == XTX_SQL_COL_INTEGER || v->coltype == XTX_SQL_COL_NUMBER);
}

/* The level of a number x as text: 2015 for 2015, 2015.0 and 2015.00. */
static void number_text(sbuf *b, int coltype, const char *x)
{
    if (coltype == XTX_SQL_COL_INTEGER) sb_printf(b, "CAST(%s AS VARCHAR)", x);
    else sb_printf(b, "regexp_replace(CAST(%s AS VARCHAR), '^-?(0)\\.0+$|\\.0+$', '\\1')", x);
}

static void key_into(sbuf *b, const sqlvar *v, int native)
{
    sbuf q;
    sb_init(&q);
    sb_puts(&q, "s.");
    quote_into(&q, v->col);
    if (q.bad) { b->bad = 1; sb_free(&q); return; }
    if (v->kind == XTX_SQL_LOGICAL) {
	if (v->coltype == XTX_SQL_COL_LOGICAL) sb_puts(b, q.p);
	else sb_printf(b, "CASE WHEN %s IS NULL THEN NULL WHEN %s THEN 2 ELSE 1 END", q.p, q.p);
    } else if (v->coltype == XTX_SQL_COL_BINARY) {
	sb_printf(b, "%s COLLATE \"binary\"", q.p);
    } else if (v->coltype == XTX_SQL_COL_TEXT || (native && is_number(v))) {
	sb_puts(b, q.p);
    } else if (is_number(v)) {
	number_text(b, v->coltype, q.p);
    } else {
	sb_printf(b, "CAST(%s AS VARCHAR)", q.p);
    }
    sb_free(&q);
}

static void base_into(sbuf *b, const xtx_sql *g, int nextra, const char *const *names,
		      const char *const *exprs, const int *asis, int native)
{
    int i, u, any = 0;
    sb_puts(b, "SELECT ");
#define SEP() do { if (any) sb_puts(b, ", "); any = 1; } while (0)
    for (i = 0; i < nextra; i++) {
	SEP();
	if (asis && asis[i]) sb_printf(b, "(%s) AS %s", exprs[i], names[i]);
	else sb_printf(b, "CAST((%s) AS DOUBLE) AS %s", exprs[i], names[i]);
    }
    for (i = 0; i < g->nvar; i++) {
	const sqlvar *v = &g->var[i];
	if (v->kind == XTX_SQL_FACTOR || v->kind == XTX_SQL_LOGICAL) {
	    SEP();
	    key_into(b, v, native);
	    sb_printf(b, " AS __xtx_%c%d", native && is_number(v) ? 'k' : 'c', i + 1);
	} else if (v->kind == XTX_SQL_NUMERIC) {
	    for (u = 0; u < v->nsql; u++) {
		SEP();
		sb_printf(b, "%s AS ", v->sql[u]);
		vname_into(b, i + 1, v->nsql, u + 1);
	    }
	}
    }
#undef SEP
    if (!any) sb_puts(b, "1 AS __xtx_one");
    sb_printf(b, " FROM (%s) AS s WHERE %s", g->select, g->filter);
}

char *xtx_sql_base(const xtx_sql *g, int nextra, const char *const *names,
		   const char *const *exprs, const int *asis, int native)
{
    sbuf b;
    sb_init(&b);
    base_into(&b, g, nextra, names, exprs, asis, native);
    return sb_take(&b);
}

/* The product of n factors and the weights w (NULL: none). Only a pair is
   sorted: the order of more changes the rounding. */
static char *product(int n, const char *const *f, const char *w)
{
    sbuf b;
    int i, swap = n == 2 && strcmp(f[0], f[1]) > 0;
    sb_init(&b);
    for (i = 0; i < n; i++) sb_printf(&b, "%s%s", i ? " * " : "", f[swap ? 1 - i : i]);
    if (w) sb_printf(&b, "%s%s", n ? " * " : "", w);
    if (!n && !w) sb_puts(&b, "CAST(1 AS DOUBLE)");
    return sb_take(&b);
}

/* 1 where expression e is NULL or NaN, else 0, as SQL. */
static char *missing(const char *e)
{
    sbuf b;
    sb_init(&b);
    sb_printf(&b, "CASE WHEN %s IS NULL OR isnan(%s) THEN 1 ELSE 0 END", e, e);
    return sb_take(&b);
}

/* ------------------------------------------------------------------------
   The scan
   ------------------------------------------------------------------------ */
typedef struct { char *sql; int nmask; int *mask; } sqlstmt;

struct xtx_sqlscan {
    char *base;
    int nvar, nby;
    int *cells, *number;   /* per variable: its levels; its type if it is a factor of numbers, else 0 */
    char **by;
    int ni, ni_cap;
    int *nU, **U;          /* per item: its factor set, sorted */
    char **e;              /* per item: the aggregate expression */
    int *role, *ra, *rb;   /* per item: role of a request */
    int planned, nst, bad, max_columns, prune_sets, has_sets;
    sqlstmt *st;
    int *istmt, *icol, *iowner;
};

xtx_sqlscan *xtx_sqlscan_new(const char *base, int nvar, const int *cells, int nby,
			     const char *const *by)
{
    xtx_sqlscan *sc = (xtx_sqlscan *) calloc(1, sizeof *sc);
    int ok, j;
    if (!sc) return NULL;
    sc->nvar = nvar; sc->nby = nby;
    sc->max_columns = INT_MAX;
    sc->has_sets = 1;
    sc->base = dupstr(base);
    sc->cells = (int *) malloc((size_t) (nvar > 0 ? nvar : 1) * sizeof(int));
    sc->number = (int *) calloc((size_t) (nvar > 0 ? nvar : 1), sizeof(int));
    sc->by = dup_strs(nby, by, &ok);
    if (!sc->base || !sc->cells || !sc->number || !ok) { xtx_sqlscan_free(sc); return NULL; }
    for (j = 0; j < nvar; j++) sc->cells[j] = cells[j];
    return sc;
}

/* Backends with a fixed SELECT-list budget. Unknown backends keep the
   ordinary cell budget. Count projected keys and masks as well as sums. */
int xtx_sql_column_limit(const char *dialect)
{
    if (!dialect) return INT_MAX;
    if (!strcmp(dialect, "sqlite")) return 2000;
    if (!strcmp(dialect, "postgres")) return 1664;
    if (!strcmp(dialect, "mysql") || !strcmp(dialect, "mariadb")) return 4096;
    return INT_MAX;
}

static void scan_clear_plan(xtx_sqlscan *sc)
{
    int k;
    for (k = 0; k < sc->nst; k++) { free(sc->st[k].sql); free(sc->st[k].mask); }
    free(sc->st); free(sc->istmt); free(sc->icol); free(sc->iowner);
    sc->st = NULL; sc->istmt = sc->icol = sc->iowner = NULL;
    sc->nst = sc->planned = 0;
}

void xtx_sqlscan_configure(xtx_sqlscan *sc, const char *dialect)
{
    if (sc->planned) scan_clear_plan(sc);
    sc->max_columns = xtx_sql_column_limit(dialect);
    sc->prune_sets = dialect && !strcmp(dialect, "duckdb");
    sc->has_sets = xtx_sql_has_sets(dialect);
}

void xtx_sqlscan_free(xtx_sqlscan *sc)
{
    int i;
    if (!sc) return;
    scan_clear_plan(sc);
    for (i = 0; i < sc->ni; i++) { free(sc->U[i]); free(sc->e[i]); }
    free(sc->U); free(sc->nU); free(sc->e); free(sc->role); free(sc->ra); free(sc->rb);
    free_strs(sc->by, sc->nby);
    free(sc->cells); free(sc->number); free(sc->base);
    free(sc);
}

int xtx_sqlscan_add(xtx_sqlscan *sc, int nU, const int *U, const char *expr)
{
    sbuf b;
    int i, m = 0;
    if (sc->ni == sc->ni_cap) {
	int cap = sc->ni_cap ? 2 * sc->ni_cap : 16;
	int *nu = (int *) realloc(sc->nU, (size_t) cap * sizeof(int));
	int **u = (int **) realloc(sc->U, (size_t) cap * sizeof(int *));
	char **e = (char **) realloc(sc->e, (size_t) cap * sizeof(char *));
	int *r = (int *) realloc(sc->role, (size_t) cap * sizeof(int));
	int *ra = (int *) realloc(sc->ra, (size_t) cap * sizeof(int));
	int *rb = (int *) realloc(sc->rb, (size_t) cap * sizeof(int));
	if (nu) sc->nU = nu;
	if (u) sc->U = u;
	if (e) sc->e = e;
	if (r) sc->role = r;
	if (ra) sc->ra = ra;
	if (rb) sc->rb = rb;
	if (!nu || !u || !e || !r || !ra || !rb) return 0;
	sc->ni_cap = cap;
    }
    sc->U[sc->ni] = (int *) malloc((size_t) (nU > 0 ? nU : 1) * sizeof(int));
    if (!sc->U[sc->ni]) return 0;
    /* the set: sorted, without repeats */
    if (nU > 0) {
	memcpy(sc->U[sc->ni], U, (size_t) nU * sizeof(int));
	qsort(sc->U[sc->ni], (size_t) nU, sizeof(int), cmp_int);
	for (i = 0; i < nU; i++)
	    if (i == 0 || sc->U[sc->ni][i] != sc->U[sc->ni][m - 1]) sc->U[sc->ni][m++] = sc->U[sc->ni][i];
    }
    sb_init(&b);
    /* (a sum of no rows is 0, not NULL: an empty table, or the total of GROUPING SETS over one; a NaN stays NaN) */
    sb_printf(&b, "COALESCE(SUM(%s), 0)", expr);
    sc->e[sc->ni] = sb_keep(&b);
    if (!sc->e[sc->ni]) { free(sc->U[sc->ni]); return 0; }
    sc->nU[sc->ni] = m;
    sc->role[sc->ni] = sc->ra[sc->ni] = sc->rb[sc->ni] = 0;
    scan_clear_plan(sc);
    return ++sc->ni;
}

static double cells_of(const xtx_sqlscan *sc, int n, const int *u)
{
    double c = 1;
    int i;
    for (i = 0; i < n; i++) c *= (double) sc->cells[u[i] - 1];
    return c;
}

static int within(int na, const int *a, int nb, const int *b)
{
    int i, j;
    for (i = 0; i < na; i++) {
	for (j = 0; j < nb && b[j] != a[i]; j++) ;
	if (j == nb) return 0;
    }
    return 1;
}

typedef struct { const char *s; int i; } strpos;
static int cmp_strpos(const void *a, const void *b)
{
    const strpos *x = (const strpos *) a, *y = (const strpos *) b;
    int c = strcmp(x->s, y->s);
    return c ? c : (x->i > y->i) - (x->i < y->i);
}

/* The first occurrence of each expression, in the original order. */
static int first_use(int count, const char *const *exprs, int *indices)
{
    strpos *order = malloc((size_t) count * sizeof *order);
    int i, first = 0;
    if (!order) return 0;
    for (i = 0; i < count; i++) { order[i].s = exprs[i]; order[i].i = i; }
    qsort(order, (size_t) count, sizeof *order, cmp_strpos);
    for (i = 0; i < count; i++) {
        if (!i || strcmp(order[i].s, order[i - 1].s) != 0) first = order[i].i;
        indices[order[i].i] = first;
    }
    free(order);
    return 1;
}

static int scan_exprs(const xtx_sqlscan *sc, int *indices)
{
    int i, n = 0;
    if (!first_use(sc->ni, (const char *const *) sc->e, indices)) return -1;
    for (i = 0; i < sc->ni; i++)
        indices[i] = indices[i] == i ? ++n : indices[indices[i]];
    return n;
}

/* DuckDB computes every aggregate in every grouping set. Split only wide,
   sparse plans: each item needs one (set, expression) pair, so ni bounds
   the number used. Limit the size of the UNION tree the binder sees. */
static int prune_grouping_sets(const xtx_sqlscan *sc, int ni, int nsets, int nge)
{
    double slots = (double) nsets * nge;
    return sc->prune_sets && !sc->nby && nsets > 1 && nsets <= 55 &&
        slots >= 512 && 4.0 * ni <= slots;
}

/* Variable j in the statement `b`: the column to group by, and its key in the result. */
static void key_column(sbuf *b, const xtx_sqlscan *sc, int j) { sb_printf(b, "__xtx_%c%d", sc->number[j - 1] ? 'k' : 'c', j); }
static void key_result(sbuf *b, const xtx_sqlscan *sc, int j)
{
    char x[32];
    snprintf(x, sizeof x, "__xtx_k%d", j);
    if (sc->number[j - 1]) { number_text(b, sc->number[j - 1], x); sb_puts(b, " AS "); }
    sb_printf(b, "__xtx_c%d", j);
}

/* The columns of a grouping set: those that split every sum, and n variables. */
static void set_columns(sbuf *b, const xtx_sqlscan *sc, int n, const int *set)
{
    int k;
    for (k = 0; k < sc->nby + n; k++) {
	if (k) sb_puts(b, ", ");
	if (k < sc->nby) sb_puts(b, sc->by[k]); else key_column(b, sc, set[k - sc->nby]);
    }
}

/* The values of n lists of integers, each once and sorted (malloc'ed; NULL when memory runs out). */
static int *union_of(int n, const int *const *x, const int *len, int *count)
{
    int i, k, m = 0, *out;
    for (i = 0; i < n; i++) m += len[i];
    out = (int *) malloc((size_t) (m > 0 ? m : 1) * sizeof(int));
    if (!out) return NULL;
    for (i = m = 0; i < n; i++) for (k = 0; k < len[i]; k++) out[m++] = x[i][k];
    qsort(out, (size_t) m, sizeof(int), cmp_int);
    for (i = k = 0; i < m; i++) if (!k || out[i] != out[k - 1]) out[k++] = out[i];
    *count = k;
    return out;
}

/* One statement: items i[0..ni) summed within the sets (each sorted). */
static int make_statement(xtx_sqlscan *sc, sqlstmt *out, int ni, const int *items,
			  int nsets, const int *const *sets, const int *nset, const int *idx, int *local)
{
    sbuf b, grp;
    int a, k, s, nge = 0, nkeys = 0, nkc;
    int *keys = NULL;
    char **ge = NULL;
    int rc = 0;
    memset(out, 0, sizeof *out);
    sb_init(&b); sb_init(&grp);
    ge = (char **) malloc((size_t) (ni > 0 ? ni : 1) * sizeof(char *));
    keys = union_of(nsets, sets, nset, &nkeys);
    if (!ge || !keys) goto done;
    /* The column in first-use order, and the smallest set with the item's factors. */
    for (a = 0; a < ni; a++) {
	int id = items[a], best = -1;
	double bs = 0;
	k = idx[id];
	if (!local[k]) { ge[nge++] = sc->e[id]; local[k] = nge; }
	sc->icol[id] = local[k];
	for (s = 0; s < nsets; s++) {
	    double c;
	    if (!within(sc->nU[id], sc->U[id], nset[s], sets[s])) continue;
	    c = cells_of(sc, nset[s], sets[s]);
	    if (best < 0 || c < bs) { best = s; bs = c; }
	}
	if (best < 0) goto done;
	sc->iowner[id] = best + 1;
    }
    for (a = 0; a < ni; a++) local[idx[items[a]]] = 0;
    nkc = sc->nby + nkeys;
    if (nsets > 1) {
	/* One bit per missing key, with the first key in the highest bit. */
	out->mask = (int *) calloc((size_t) nsets, sizeof(int));
	if (!out->mask) goto done;
	out->nmask = nsets;
	for (s = 0; s < nsets; s++)
	    for (k = 0; k < nkeys; k++)
		if (!within(1, keys + k, nset[s], sets[s])) out->mask[s] |= 1 << (nkeys - 1 - k);
    }
    if (prune_grouping_sets(sc, ni, nsets, nge)) {
	/* The first branch fixes the column order. BY NAME fills missing
	   columns with NULL in later branches. Materialize the base once. */
	sb_printf(&b, "WITH b AS MATERIALIZED (%s) ", sc->base);
	for (s = 0; s < nsets; s++) {
	    if (s) sb_puts(&b, " UNION ALL BY NAME ");
	    sb_puts(&b, "SELECT ");
	    for (k = 0; k < nkeys; k++) {
		int absent = out->mask[s] & (1 << (nkeys - 1 - k));
		if (absent && s) continue;
		if (absent) sb_printf(&b, "NULL AS __xtx_c%d", keys[k]); else key_result(&b, sc, keys[k]);
		sb_puts(&b, ", ");
	    }
	    sb_printf(&b, "%d AS __xtx_gs", out->mask[s]);
	    /* Reuse the cleared expression map to mark columns this set owns. */
	    for (a = 0; a < ni; a++)
		if (sc->iowner[items[a]] == s + 1) local[sc->icol[items[a]]] = s + 1;
	    for (k = 1; k <= nge; k++) {
		int used = local[k] == s + 1;
		if (!s || used) sb_printf(&b, ", %s AS __xtx_m%d", used ? ge[k - 1] : "NULL", k);
	    }
	    sb_puts(&b, " FROM b");
	    if (nset[s]) { sb_puts(&b, " GROUP BY "); set_columns(&b, sc, nset[s], sets[s]); }
	}
	memset(local + 1, 0, (size_t) nge * sizeof(int));
    } else {
	/* the select list: the split columns, the keys, GROUPING(), the sums */
	sbuf sel;
	int any = 0;
	sb_init(&sel);
	for (k = 0; k < sc->nby; k++) { if (any++) sb_puts(&sel, ", "); sb_puts(&sel, sc->by[k]); }
	for (k = 0; k < nkeys; k++) { if (any++) sb_puts(&sel, ", "); key_result(&sel, sc, keys[k]); }
	if (nsets > 1) {
	    if (any++) sb_puts(&sel, ", ");
	    sb_puts(&sel, "CAST(GROUPING(");
	    for (k = 0; k < nkeys; k++) { if (k) sb_puts(&sel, ", "); key_column(&sel, sc, keys[k]); }
	    sb_puts(&sel, ") AS INTEGER) AS __xtx_gs");
	    sb_puts(&grp, " GROUP BY GROUPING SETS (");
	    for (s = 0; s < nsets; s++) {
		sb_puts(&grp, s ? ", (" : "(");
		set_columns(&grp, sc, nset[s], sets[s]);
		sb_puts(&grp, ")");
	    }
	    sb_puts(&grp, ")");
	} else if (nkc > 0) {
	    sb_puts(&grp, " GROUP BY ");
	    set_columns(&grp, sc, nkeys, keys);
	}
	for (k = 0; k < nge; k++) {
	    if (any++) sb_puts(&sel, ", ");
	    sb_printf(&sel, "%s AS __xtx_m%d", ge[k], k + 1);
	}
	if (sel.bad) { sb_free(&sel); goto done; }
	sb_printf(&b, "WITH b AS (%s) SELECT %s FROM b%s", sc->base, sel.p, grp.p ? grp.p : "");
	sb_free(&sel);
    }
    if (b.bad || grp.bad) goto done;
    out->sql = sb_keep(&b);
    if (!out->sql) goto done;
    rc = 1;
done:
    sb_free(&b); sb_free(&grp);
    free(ge); free(keys);
    if (!rc) { free(out->sql); free(out->mask); memset(out, 0, sizeof *out); }
    return rc;
}

int xtx_sqlscan_plan(xtx_sqlscan *sc)
{
    int i, j, k, ok = 0;
    int nsets = 0, ntop = 0, nall = 0, nue = 0;
    int **sets = NULL, *nset = NULL, *all = NULL, *items = NULL, *set_id = NULL;
    int **tops = NULL, *ntops = NULL;
    double ctop = 0, one, few, cap = sc->nby ? 256.0 : XTX_TABLE_CAP;	/* cells; the most values of a statement */
    int *idx = NULL, *local = NULL;
    if (sc->planned) return sc->nst;
    scan_clear_plan(sc);
    if (sc->ni == 0) { sc->planned = 1; return 0; }
    sc->istmt = (int *) calloc((size_t) sc->ni, sizeof(int));
    sc->icol = (int *) calloc((size_t) sc->ni, sizeof(int));
    sc->iowner = (int *) calloc((size_t) sc->ni, sizeof(int));
    sets = (int **) malloc((size_t) sc->ni * sizeof(int *));
    nset = (int *) malloc((size_t) sc->ni * sizeof(int));
    set_id = (int *) malloc((size_t) sc->ni * sizeof(int));
    items = (int *) malloc((size_t) sc->ni * sizeof(int));
    tops = (int **) malloc((size_t) sc->ni * sizeof(int *));
    ntops = (int *) malloc((size_t) sc->ni * sizeof(int));
    sc->st = (sqlstmt *) calloc((size_t) sc->ni, sizeof(sqlstmt));
    all = union_of(sc->ni, (const int *const *) sc->U, sc->nU, &nall);
    if (!sc->istmt || !sc->icol || !sc->iowner || !sets || !nset || !set_id || !items || !tops || !ntops ||
	!sc->st || !all)
	goto done;
    /* the distinct sets of the items, in order of first use */
    for (i = 0; i < sc->ni; i++) {
	for (j = 0; j < nsets; j++)
	    if (nset[j] == sc->nU[i] && memcmp(sets[j], sc->U[i], (size_t) nset[j] * sizeof(int)) == 0) break;
	set_id[i] = j;
	if (j == nsets) { sets[nsets] = sc->U[i]; nset[nsets++] = sc->nU[i]; }
    }
    /* The maximal sets, in first-use order. */
    for (j = 0; j < nsets; j++) {
        for (k = 0; k < nsets; k++)
            if (nset[k] > nset[j] && within(nset[j], sets[j], nset[k], sets[k])) break;
        if (k < nsets) continue;
        tops[ntop] = sets[j];
        ntops[ntop++] = nset[j];
        ctop += cells_of(sc, nset[j], sets[j]);
    }
    idx = malloc((size_t) sc->ni * sizeof(int));
    if (!idx || (nue = scan_exprs(sc, idx)) < 0) goto done;
    local = calloc((size_t) nue + 1, sizeof(int));
    if (!local) goto done;
    /* One set of all the factors, when it has no more cells than those sets together, or few: the database computes each
       sum once. Without GROUPING SETS it also reads the rows once, not once for each set. */
    one = cells_of(sc, nall, all);
    few = (double) XTX_SCAN_VALUES * (sc->has_sets ? 1 : ntop);
    if (few > cap) few = cap;
    if (ntop > 1 && (one <= ctop || (one <= XTX_FEW_CELLS && one * nue <= few))) {
	tops[0] = all; ntops[0] = nall; ntop = 1; ctop = one;
    }
    /* Only multiple sets encode missing keys in an integer GROUPING mask. */
    if (ctop * nue <= cap && (ntop == 1 || nall <= 30)
        && nue <= sc->max_columns - sc->nby - nall - (ntop > 1)) {
	for (i = 0; i < sc->ni; i++) { items[i] = i; sc->istmt[i] = 0; }
	if (!make_statement(sc, &sc->st[0], sc->ni, items, ntop, (const int *const *) tops, ntops, idx, local)) goto done;
	sc->nst = 1;
    } else {
	/* Each distinct set by itself, in the same order as above. */
	for (i = 0; i < nsets; i++) {
	    int m = 0;
	    for (j = 0; j < sc->ni; j++) if (set_id[j] == i) items[m++] = j;
	    /* A single set (even the empty set of a dense Gram) can be
	       wider than the backend permits. Keep item order within it. */
	    for (int start = 0; start < m;) {
		const int *one = sets[i];
		int none = nset[i], room = sc->max_columns - sc->nby - none, end = start;
		/* If the keys alone exhaust the budget, let the backend
		   diagnose the unsplittable key projection. */
		if (room < 1) room = m;
		while (end < m) {
		    int key = idx[items[end]];
		    if (!local[key] && !room) break;
		    if (!local[key]) { local[key] = 1; room--; }
		    sc->istmt[items[end++]] = sc->nst;
		}
		for (j = start; j < end; j++) local[idx[items[j]]] = 0;
		if (!make_statement(sc, &sc->st[sc->nst], end - start, items + start, 1, &one, &none, idx, local)) goto done;
		sc->nst++;
		start = end;
	    }
	}
    }
    ok = 1;
done:
    free(idx); free(local); free(sets); free(nset); free(set_id); free(items); free(tops); free(ntops); free(all);
    if (!ok) { scan_clear_plan(sc); return -1; }
    sc->planned = 1;
    return sc->nst;
}

const char *xtx_sqlscan_sql(xtx_sqlscan *sc, int k) { return sc->st[k].sql; }
int xtx_sqlscan_nmask(xtx_sqlscan *sc, int k) { return sc->st[k].nmask; }
const int *xtx_sqlscan_mask(xtx_sqlscan *sc, int k) { return sc->st[k].mask; }

void xtx_sqlscan_item(xtx_sqlscan *sc, int id, int *stmt, int *col, int *owner)
{
    *stmt = sc->istmt[id - 1]; *col = sc->icol[id - 1]; *owner = sc->iowner[id - 1];
}

const char *xtx_sqlscan_base(const xtx_sqlscan *sc) { return sc->base; }
int xtx_sqlscan_nitems(const xtx_sqlscan *sc) { return sc->ni; }
int xtx_sqlscan_set(const xtx_sqlscan *sc, int id, const int **U) { *U = sc->U[id - 1]; return sc->nU[id - 1]; }

void xtx_sqlscan_role(const xtx_sqlscan *sc, int id, int *role, int *a, int *b)
{
    *role = sc->role[id - 1]; *a = sc->ra[id - 1]; *b = sc->rb[id - 1];
}

/* ------------------------------------------------------------------------
   Requests
   ------------------------------------------------------------------------ */
static xtx_sqlscan *scan_for(const xtx_sql *g, const char *base, int nby, const char *const *by)
{
    int *cells = (int *) malloc((size_t) (g->nvar > 0 ? g->nvar : 1) * sizeof(int));
    xtx_sqlscan *sc;
    int j;
    if (!cells) return NULL;
    for (j = 0; j < g->nvar; j++) cells[j] = g->var[j].nlevels > 1 ? g->var[j].nlevels : 1;
    sc = xtx_sqlscan_new(base, g->nvar, cells, nby, by);
    for (j = 0; sc && j < g->nvar; j++) if (is_number(&g->var[j])) sc->number[j] = g->var[j].coltype;
    free(cells);
    return sc;
}

/* An item of the scan with the role the client reads it by.  `expr` is the caller's (scratch). */
static int add_role(xtx_sqlscan *sc, int nU, const int *U, const char *expr, int role, int a, int b)
{
    int id = expr ? xtx_sqlscan_add(sc, nU, U, expr) : 0;
    if (id) { sc->role[id - 1] = role; sc->ra[id - 1] = a; sc->rb[id - 1] = b; }
    return id;
}
#define ADD(nU, U, expr, role, a, b) do { if (!add_role(sc, nU, U, expr, role, a, b)) goto fail; } while (0)

/* The product of n factors as one operand: a name, or (x * z). */
static char *operand(int n, const char *const *f)
{
    sbuf b;
    char *p = product(n, f, NULL);
    if (!p || n == 1) return p;
    sb_init(&b);
    sb_printf(&b, "(%s)", p);
    return sb_take(&b);
}

/* Is |x| (or |x * y|) from lo to hi? */
static void within_range(sbuf *b, const char *x, const char *y, double lo, double hi)
{
    if (y) sb_printf(b, "abs(%s * %s) BETWEEN ", x, y); else sb_printf(b, "abs(%s) BETWEEN ", x);
    double_into(b, lo);
    sb_puts(b, " AND ");
    double_into(b, hi);
}

/* The product of two columns, each a product of factors (none: 1), and the
   weights w (NULL: none). A plain product is a * b * w. A guarded one also
   holds where a * b overflows or underflows: if the result is a normal
   number, so is at least one of a * b, a * w and b * w, and that one comes
   first. (Where a is 0 or infinite, b * w may not come first: it may be
   infinite or 0.) */
static char *pair_product(int na, const char *const *a, int nb, const char *const *b, const char *w, int guard)
{
    sbuf s;
    const char *f[2], *x, *y;
    if (!na || !nb) return product(na + nb, na ? a : b, w);
    if (!(f[0] = operand(na, a)) || !(f[1] = operand(nb, b))) return NULL;
    if (!w || !guard) return product(2, f, w);
    int order = strcmp(f[0], f[1]);
    x = f[order > 0]; y = f[order <= 0];
    sb_init(&s);
    sb_puts(&s, "CASE WHEN ");
    if (order) {
	sb_printf(&s, "%s = 0 OR abs(%s) > ", x, x);
	double_into(&s, DBL_MAX);
	sb_puts(&s, " OR ");
    }
    within_range(&s, x, y, DBL_MIN, DBL_MAX);
    sb_printf(&s, " THEN %s * %s * %s", x, y, w);
    if (order) {
	sb_puts(&s, " WHEN ");
	within_range(&s, x, w, DBL_MIN, DBL_MAX);
	sb_printf(&s, " THEN %s * %s * %s", x, w, y);
    }
    sb_printf(&s, " ELSE %s * %s * %s END", y, w, x);
    return sb_take(&s);
}

/* The product of columns s and t of the design, with their row scales and
   the weights. A guarded one multiplies the factors of each column first,
   as in memory. A plain one deals them, sorted, to its two operands: then
   x1:x2 by x3:x4 and x1:x3 by x2:x4 are one sum. */
static char *gram_product(const sqlpart *s, const sqlpart *t, const char *left, const char *right, const char *w,
			  int guard)
{
    int n = s->nM + t->nM, na = 0, nb = 0, i;
    const char **f = (const char **) xtx_alloc((size_t) n + 2, sizeof(char *));
    const char **a = (const char **) xtx_alloc((size_t) n + 2, sizeof(char *));
    const char **b = (const char **) xtx_alloc((size_t) n + 2, sizeof(char *));
    for (i = 0; i < n; i++) f[i] = i < s->nM ? s->M[i] : t->M[i - s->nM];
    if (guard) {
	for (i = 0; i < n; i++) if (i < s->nM) a[na++] = f[i]; else b[nb++] = f[i];
	if (left) { a[na++] = left; b[nb++] = right; }
    } else {
	qsort(f, (size_t) n, sizeof(char *), cmp_bytes);
	if (left) { f[n++] = left; f[n++] = right; }
	for (i = 0; i < n; i++) if (i % 2) b[nb++] = f[i]; else a[na++] = f[i];
    }
    return pair_product(na, a, nb, b, w, guard);
}

/* Whether column u of variable j needs no test in range_count(). */
static int is_bounded(const xtx_sql *g, const char *name)
{
    int j, n;
    const sqlvar *v;
    if (sscanf(name, "__xtx_v%d%n", &j, &n) != 1 || name[n] || j < 1 || j > g->nvar) return 0;
    v = &g->var[j - 1];
    return v->kind == XTX_SQL_NUMERIC && v->nsql == 1 && v->coltype == XTX_SQL_COL_BOUNDED;
}

/* The test of range_count() for the n factors f. If each is 0, not finite or
   within [2^-e, 2^e], e = 1022 / m, then every product of at most m of them
   is 0, not finite or normal, in whatever order it is formed. */
static char *out_of_range(const xtx_sql *g, int n, const char **f, int m)
{
    sbuf b;
    int i, any = 0, e = 1022 / m;
    sb_init(&b);
    qsort(f, (size_t) n, sizeof(char *), cmp_bytes);
    for (i = 0; i < n; i++) {
	if ((i && !strcmp(f[i], f[i - 1])) || (e >= 128 && is_bounded(g, f[i]))) continue;
	sb_printf(&b, "%s%s <> 0 AND NOT (", any++ ? " OR " : "CASE WHEN ", f[i]);
	within_range(&b, f[i], NULL, ldexp(1, -e), ldexp(1, e));
	sb_printf(&b, ") AND abs(%s) <= ", f[i]);
	double_into(&b, DBL_MAX);
    }
    if (any) sb_puts(&b, " THEN 1 ELSE 0 END");
    return sb_take(&b);
}

static xtx_sqlscan *moments_scan(const xtx_sql *g, const xtx_sql_moments_req *q, const int *bad)
{
    xtx_sqlscan *sc = NULL;
    const char **names = NULL, **exprs = NULL;
    char **ye = NULL;
    int *first = NULL;
    int nx = 0, K = q->nys, hasw = q->w != NULL, hasy = q->wy != NULL;
    int k, l, s, t, *live = NULL, nlive = 0, i, j, top = 0;
    int scaled = q->left && q->right;
    /* One alias for equal scales so the two orders of a product share
       one aggregate, e.g. x:f and x paired with the intercept. */
    const char *right = scaled ? (strcmp(q->left, q->right) ? "__xtx_right" : "__xtx_left") : NULL;
    const char *left = scaled ? "__xtx_left" : NULL;
    const char *w = hasw ? "__xtx_w" : NULL, *wy = hasy ? "__xtx_wy" : w;
    void *mark = xtx_mark();
    live = (int *) malloc((size_t) (g->npart > 0 ? g->npart : 1) * sizeof(int));
    names = (const char **) malloc((size_t) (K + 4) * sizeof(char *));
    exprs = (const char **) malloc((size_t) (K + 4) * sizeof(char *));
    ye = (char **) calloc((size_t) (K > 0 ? K : 1), sizeof(char *));
    if (!live || !names || !exprs || !ye) goto fail;
    for (t = 0; t < g->npart; t++) if (g->part[t].ncols > 0 && !(bad && bad[t])) live[nlive++] = t;
    /* Keep every response role, but project repeated source columns only
       once. Arbitrary calls may yield a different value each time. */
    if (K > 1) {
	first = (int *) xtx_alloc((size_t) K, sizeof(int));
	if (!first_use(K, q->ys, first)) goto fail;
    }
    for (k = 0; k < K; k++) {
	char nm[32];
	if (first && first[k] != k && xtx_sql_repeatable(q->ys[k]) > 0) {
	    if (!(ye[k] = dupstr(ye[first[k]]))) goto fail;
	    continue;
	}
	snprintf(nm, sizeof nm, "__xtx_y%d", k + 1);
	if (!(ye[k] = dupstr(nm))) goto fail;
	names[nx] = ye[k]; exprs[nx++] = q->ys[k];
    }
    if (hasw) { names[nx] = "__xtx_w"; exprs[nx++] = q->w; }
    if (hasy) { names[nx] = "__xtx_wy"; exprs[nx++] = q->wy; }
    if (scaled) {
        names[nx] = "__xtx_left"; exprs[nx++] = q->left;
        if (strcmp(q->left, q->right)) { names[nx] = right; exprs[nx++] = q->right; }
    }
    {
	char *base = xtx_sql_base(g, nx, names, exprs, NULL, 1);
	if (!base) goto fail;
	sc = scan_for(g, base, 0, NULL);
	if (!sc) goto fail;
    }
    {
	char buf[256];
	ADD(0, NULL, "1", XTX_SQL_ROLE_N, 0, 0);
	ADD(0, NULL, scaled && !hasw ? "1" : product(0, NULL, w), XTX_SQL_ROLE_SW, 0, 0);
	if (scaled) {
	    snprintf(buf, sizeof buf, "CASE WHEN __xtx_left IS NULL OR isnan(__xtx_left)%s%s THEN 1 ELSE 0 END",
		     strcmp(q->left, q->right) ? " OR __xtx_right IS NULL OR isnan(__xtx_right)" : "",
		     hasw ? " OR __xtx_w IS NULL OR isnan(__xtx_w)" : "");
	    ADD(0, NULL, buf, XTX_SQL_ROLE_NAW, 0, 0);
	} else if (hasw) ADD(0, NULL, missing("__xtx_w"), XTX_SQL_ROLE_NAW, 0, 0);
	for (k = 0; k < K; k++) ADD(0, NULL, missing(ye[k]), XTX_SQL_ROLE_NAY, k + 1, 0);
	if (q->sum_y && K) ADD(0, NULL, product(1, (const char *const *) ye, wy), XTX_SQL_ROLE_SY, 0, 0);
	if (q->gram)
	    for (i = 0; i < nlive; i++)
		for (j = q->diagonal ? i : 0; j <= i; j++) {
		    const sqlpart *ps = &g->part[live[j]], *pt = &g->part[live[i]];
		    int nU = ps->nS + pt->nS;
		    void *item = xtx_mark();
		    int *U = (int *) xtx_alloc((size_t) nU + 1, sizeof(int));
		    for (s = 0; s < nU; s++) U[s] = s < ps->nS ? ps->S[s] : pt->S[s - ps->nS];
		    ADD(nU, U, gram_product(ps, pt, left, right, w, q->guard),
			q->diagonal ? XTX_SQL_ROLE_TERM : XTX_SQL_ROLE_GRAM, live[j] + 1, q->diagonal ? 0 : live[i] + 1);
		    xtx_release(item);
		}
	if (q->transpose)
	    for (i = 0; i < nlive; i++)
		for (k = 0; k < K; k++) {
		    const sqlpart *pt = &g->part[live[i]];
		    ADD(pt->nS, pt->S, pair_product(pt->nM, (const char *const *) pt->M, 1, (const char *const *) ye + k,
						    wy, q->guard), XTX_SQL_ROLE_XTY, live[i] + 1, k + 1);
		}
	if (q->response_gram)
	    for (k = 0; k < K; k++)
		for (l = 0; l <= k; l++)
		    ADD(0, NULL, pair_product(1, (const char *const *) ye + l, 1, (const char *const *) ye + k, w, q->guard),
			XTX_SQL_ROLE_YTY, k + 1, l + 1);
    }
    /* Plain products of three factors or more, or of two and the weights,
       need the test of their range. */
    for (i = 0; i < nlive; i++) if (g->part[live[i]].nM > top) top = g->part[live[i]].nM;
    if (!q->guard) {
	int pair = q->gram ? 2 * (top + scaled) : 0, most = pair, n = 0;
	if (K && q->transpose && most < top + 1) most = top + 1;
	if (K && q->response_gram && most < 2) most = 2;
	if (pair > 2 || (most > 1 && (hasw || hasy))) {
	    const char **f = (const char **) xtx_alloc((size_t) nlive * (size_t) top + (size_t) K + 2, sizeof(char *));
	    char *test;
	    for (i = 0; i < nlive; i++)
		for (s = 0; s < g->part[live[i]].nM; s++) f[n++] = g->part[live[i]].M[s];
	    for (k = 0; k < K; k++) f[n++] = ye[k];
	    if (scaled) { f[n++] = left; f[n++] = right; }
	    if (!(test = out_of_range(g, n, f, most))) goto fail;
	    if (*test) ADD(0, NULL, test, XTX_SQL_ROLE_RANGE, 0, 0);
	}
    }
    xtx_release(mark);
    free(live); free(names); free(exprs); free_strs(ye, K);
    return sc;
fail:
    xtx_release(mark);
    free(live); free(names); free(exprs); free_strs(ye, K);
    xtx_sqlscan_free(sc);
    return NULL;
}

xtx_sqlscan *xtx_sql_moments_scan(const xtx_sql *g, const xtx_sql_moments_req *q)
{
    return moments_scan(g, q, NULL);
}

/* wby8: with na.pass, the parts of terms that have a missing value in some row are left out of the Gram and X'y
   items (their columns are NA in every product). */
xtx_sqlscan *xtx_sql_moments_scan_na(const xtx_sql *g, const xtx_sql_moments_req *q, const int *bad)
{
    return moments_scan(g, q, bad);
}

/* ---- h7xr: predictions ---- */

/* Largest table of codes or values written inline in SQL (else joined). */
#define PRED_MAX_INLINE 65536
/* Most levels that a strict prediction compares with one by one; more are joined. */
#define PRED_MAX_COMPARED 8

typedef struct { int set, nlev, is_enum, ndict; const char *const *lev, *const *dict; } predvar;
typedef struct { xtx_rpart part; int Lt, mapped; const int *L; } predpart;

struct xtx_sqlpred {
    const xtx_sql *g;
    int select, strict;
    predvar *v;
    predpart *pt;
    int K;
    char **expr;
    char *joins;
};

xtx_sqlpred *xtx_sqlpred_new(const xtx_sql *g, int select)
{
    xtx_sqlpred *q = (xtx_sqlpred *) calloc(1, sizeof *q);
    if (!q) return NULL;
    q->g = g;
    q->select = select != 0;
    q->v = (predvar *) calloc((size_t) (g->nvar > 0 ? g->nvar : 1), sizeof(predvar));
    q->pt = (predpart *) calloc((size_t) (g->npart > 0 ? g->npart : 1), sizeof(predpart));
    if (!q->v || !q->pt) { xtx_sqlpred_free(q); return NULL; }
    return q;
}

void xtx_sqlpred_strict(xtx_sqlpred *q) { q->strict = 1; }

static void pred_clear(xtx_sqlpred *q)
{
    int k;
    if (q->expr) for (k = 0; k < q->K; k++) free(q->expr[k]);
    free(q->expr);
    free(q->joins);
    q->expr = NULL; q->joins = NULL; q->K = 0;
}

void xtx_sqlpred_free(xtx_sqlpred *q)
{
    if (!q) return;
    pred_clear(q);
    free(q->v); free(q->pt);
    free(q);
}

int xtx_sqlpred_levels(xtx_sqlpred *q, int j, int nlev, const char *const *levels,
		       int is_enum, int ndict, const char *const *dict)
{
    predvar *v;
    if (j < 1 || j > q->g->nvar) return 0;
    v = &q->v[j - 1];
    v->set = 1; v->nlev = nlev; v->lev = levels; v->is_enum = is_enum != 0; v->ndict = ndict; v->dict = dict;
    return 1;
}

int xtx_sqlpred_part(xtx_sqlpred *q, int t, xtx_rpart part)
{
    const sterm *T = part.term;
    if (t < 1 || t > q->g->npart || !T || T->L < 1 || part.u < 0 || part.u >= T->ns) return 0;
    const sqlpart *P = &q->g->part[t-1];
    if (P->nS != T->nf || P->ncols != T->count ||
        (!part.C && (size_t)T->kc * T->ns != (size_t)T->count)) return 0;
    int mapped = !part.C;
    for (int f = 0; f < T->nf; f++) {
        if (T->fvar[f] != P->S[f]-1 || T->nrc[f] < 1 || T->fnc[f] < 1 ||
            (!part.C && !T->cm[f] && !T->cmap[f])) return 0;
        if (!T->cmap[f]) mapped = 0;
    }
    q->pt[t-1] = (predpart){part, T->L, mapped, T->nrc};
    return 1;
}

/* What the build reads and caches: the key and code of each variable, as SQL. */
typedef struct {
    const xtx_sqlpred *q;
    const xtx_sql *g;
    char **key, **code;
    char *cstate;             /* 0: code not made, 1: made, 2: none */
    sbuf *pred;
    int *cnt;
    int bad, invalid;
} predctx;

/* The key of variable j in parentheses (as the base statement computes it). */
static const char *pred_key(predctx *c, int j)
{
    sbuf b;
    if (c->key[j - 1]) return c->key[j - 1];
    sb_init(&b);
    sb_puts(&b, "(");
    key_into(&b, &c->g->var[j - 1], 1);
    sb_puts(&b, ")");
    c->key[j - 1] = sb_keep(&b);
    if (!c->key[j - 1]) c->bad = 1;
    return c->key[j - 1];
}

/* Do the dictionary of the ENUM column and the levels of the variable agree, value for value? */
static int pred_same_levels(const predvar *pv)
{
    int i;
    if (!pv->is_enum || !pv->dict || pv->ndict != pv->nlev) return 0;
    for (i = 0; i < pv->nlev; i++)
	if (strcmp(pv->dict[i], pv->lev[i]) != 0) return 0;
    return 1;
}

/* The code of factor or logical variable j (1, 2, ... in the order of its levels) as SQL over its key, in
   constant time: the logical as 1 or 2, an ENUM by its position in the type.  NULL where no such expression
   exists (text): a join on the text then gives the values (a CASE over the levels, or a search of a list, costs
   more per row than the join beyond a few levels). */
static const char *pred_code(predctx *c, int j)
{
    const sqlvar *v = &c->g->var[j - 1];
    const predvar *pv = &c->q->v[j - 1];
    const char *ref;
    sbuf b;
    if (c->cstate[j - 1]) return c->cstate[j - 1] == 1 ? c->code[j - 1] : NULL;
    c->cstate[j - 1] = 2;
    ref = pred_key(c, j);
    if (!ref) return NULL;
    sb_init(&b);
    if (v->kind == XTX_SQL_LOGICAL) {
	if (v->coltype == XTX_SQL_COL_LOGICAL) sb_printf(&b, "(CAST(%s AS INTEGER) + 1)", ref);
	else sb_puts(&b, ref);
    } else if (pv->is_enum && pv->dict) {
	if (pred_same_levels(pv)) {
	    sb_printf(&b, "(enum_code(%s) + 1)", ref);
	} else if (pv->ndict > PRED_MAX_INLINE) {
	    return NULL; /* Only a reordered dictionary needs an inline list. */
	} else {
	    /* the position of each value of the type among the levels (NULL: none; the first, if repeated) */
	    strpos *sorted = (strpos *) malloc((size_t) (pv->nlev > 0 ? pv->nlev : 1) * sizeof *sorted);
	    int i;
	    if (!sorted) { c->bad = 1; sb_free(&b); return NULL; }
	    for (i = 0; i < pv->nlev; i++) { sorted[i].s = pv->lev[i]; sorted[i].i = i + 1; }
	    qsort(sorted, (size_t) pv->nlev, sizeof *sorted, cmp_strpos);
	    sb_puts(&b, "list_extract([");
	    for (i = 0; i < pv->ndict; i++) {
		int lo = 0, hi = pv->nlev, pos = 0;
		while (lo < hi) {
		    int mid = lo + (hi - lo) / 2;
		    if (strcmp(sorted[mid].s, pv->dict[i]) < 0) lo = mid + 1; else hi = mid;
		}
		if (lo < pv->nlev && strcmp(sorted[lo].s, pv->dict[i]) == 0) pos = sorted[lo].i;
		if (i) sb_puts(&b, ", ");
		if (pos) sb_printf(&b, "%d", pos); else sb_puts(&b, "NULL");
	    }
	    sb_printf(&b, "], enum_code(%s) + 1)", ref);
	    free(sorted);
	}
    } else {
	return NULL;
    }
    c->code[j - 1] = sb_keep(&b);
    if (!c->code[j - 1]) { c->bad = 1; return NULL; }
    c->cstate[j - 1] = 1;
    return c->code[j - 1];
}

/* The key of factor j and one of its levels as the joins and tests compare them: numbers as such, else as text. */
static void pred_compared(predctx *c, sbuf *b, int j)
{
    const char *key = pred_key(c, j);
    if (key && is_number(&c->g->var[j - 1])) sb_puts(b, key);
    else sb_printf(b, "CAST(%s AS VARCHAR)", key);
}

/* (R's label of the number 100000 is 1e+05) */
static void pred_level(predctx *c, sbuf *b, int j, const char *level)
{
    const char *d = level + (*level == '-');
    char *end;
    double x;
    if (!is_number(&c->g->var[j - 1])) { string_into(b, level); return; }
    if (*d && !d[strspn(d, "0123456789")]) { sb_puts(b, level); return; }
    x = strtod(level, &end);
    if (*d && !*end && fabs(x) < 1e15 && x == floor(x)) sb_printf(b, "%.0f", x);
    else sb_puts(b, "NULL");
}

/* Is the row at level l (1-based) of factor (or logical) j?  NULL where j is missing; every other key is a level.
   The code where it costs a constant, else the text against the level's, as the joins match it. */
static int pred_level_test(predctx *c, sbuf *b, int j, int l)
{
    const sqlvar *v = &c->g->var[j - 1];
    const predvar *pv = &c->q->v[j - 1];
    if (v->kind == XTX_SQL_LOGICAL || pred_same_levels(pv)) {
	const char *code = pred_code(c, j);
	if (code) { sb_printf(b, "%s = %d", code, l); return 1; }
    }
    if (!pv->set || l < 1 || l > pv->nlev) return 0;
    pred_compared(c, b, j);
    sb_puts(b, " = ");
    pred_level(c, b, j, pv->lev[l - 1]);
    return 1;
}

/* The numeric column of the base statement named `name`, in parentheses, as written in place. */
static int pred_numeric(const xtx_sql *g, const char *name, sbuf *b)
{
    int j, u = 1, n, n2;
    const sqlvar *v;
    if (sscanf(name, "__xtx_v%d%n", &j, &n) != 1 || j < 1 || j > g->nvar) return 0;
    v = &g->var[j - 1];
    if (v->kind != XTX_SQL_NUMERIC) return 0;
    if (name[n] == '\0') {
	if (v->nsql != 1) return 0;
    } else {
	if (sscanf(name + n, "_%d%n", &u, &n2) != 1 || name[n + n2] != '\0' || v->nsql < 2 || u < 1 || u > v->nsql) return 0;
    }
    sb_printf(b, "(%s)", v->sql[u - 1]);
    return 1;
}

/* The stride of factor s of a part (given, else the product of the levels before it: the first varies fastest). */
static size_t pred_stride(const sqlpart *P, const predpart *T, int s)
{
    size_t r = 1;
    int i;
    if (P->strides) return (size_t) P->strides[s];
    for (i = 0; i < s; i++) r *= (size_t) T->L[i];
    return r;
}

static void pred_piece(predctx *c, int j)
{
    if (c->cnt[j]++) sb_puts(&c->pred[j], " + ");
}

/* The joined tables: per set of factors, its key columns and values. */
typedef struct { int nS, Lt; const int *S, *L; int nvals, cap; double **vals; } predtab;

/* One join per ordered set of factor keys, shared by its terms. */
static int pred_table(predtab *tabs, int *n, int nf, const int *S, const int *L, int Lt)
{
    for (int i = 0; i < *n; i++)
        if (tabs[i].nS == nf && !memcmp(tabs[i].S, S, (size_t)nf*sizeof(int))) return i;
    tabs[*n] = (predtab){nf, Lt, S, L, 0, 0, NULL};
    return (*n)++;
}

static double *pred_append(predtab *tb)
{
    if (tb->nvals == tb->cap) {
        if (tb->cap > INT_MAX/2) return NULL;
        int cap = tb->cap ? 2 * tb->cap : 8;
        double **cols = realloc(tb->vals, (size_t)cap * sizeof(double *));
        if (!cols) return NULL;
        tb->vals = cols;
        tb->cap = cap;
    }
    double *col = malloc((size_t)tb->Lt * sizeof(double));
    if (col) tb->vals[tb->nvals++] = col;
    return col;
}

/* For a mixed or dense interaction selector the product separates by
   factor. Emit each dense component column once per part, joining on
   that factor alone. A single indicator needs only a key comparison. */
static int pred_interaction(predctx *c, predtab *tabs, int *ntabs, const sqlpart *P,
                            const sterm *T, int K, const int *positions, const int *local, const sbuf *N)
{
    for (int j = 0; j < K; j++) {
        if (!local[positions ? positions[j]-1 : j]) continue;
        pred_piece(c,j);
        if (N->n) sb_add(&c->pred[j], N->p, N->n);
        sb_puts(&c->pred[j], "(");
    }
    for (int f = 0; f < T->nf; f++) {
        int *slot = calloc((size_t)T->fnc[f], sizeof(int));
        if (!slot) return -1;
        if (T->cmap[f]) for (int a = 0; a < T->nrc[f]; a++) {
            int k = T->cmap[f][a];
            if (k >= 0) slot[k] = slot[k] ? INT_MIN : -a-1;
        }
        int ti = -1;
        for (int j = 0; j < K; j++) {
            int col = local[positions ? positions[j]-1 : j]-1;
            if (col < 0) continue;
            int k = col / T->fstride[f] % T->fnc[f];
            sbuf *o = &c->pred[j];
            if (f) sb_puts(o, " * ");
            if (slot[k] < 0 && slot[k] != INT_MIN) {
                sb_puts(o, "CAST(");
                if (!pred_level_test(c, o, P->S[f], -slot[k])) { free(slot); return -2; }
                sb_puts(o, " AS DOUBLE)");
            } else {
                int L = T->nrc[f];
                if (ti < 0) ti = pred_table(tabs,ntabs,1,P->S+f,T->nrc+f,L);
                if (slot[k] <= 0) {
                    double *v = pred_append(&tabs[ti]);
                    if (!v) { free(slot); return -1; }
                    for (int a = 0; a < L; a++)
                        v[a] = T->cm[f] ? T->cm[f][a+(size_t)L*k] : T->cmap[f][a] == k;
                    slot[k] = tabs[ti].nvals;
                }
                sb_printf(o, "xtx_p%d.v%d", ti+1, slot[k]);
            }
            if (f == T->nf-1) sb_puts(o, ")");
        }
        free(slot);
    }
    return 0;
}

/* A strict prediction: `known`, whether the key of each factor of the parts is one of its levels or missing, and `bad`,
   the error for the first that is not.  A factor of many levels adds a table to `tabs`, unless a term of it alone has one; `id`
   and `L` (one per variable) are what such a table refers to. */
static void pred_known(predctx *c, predtab *tabs, int *ntabs, int *id, int *L, sbuf *known, sbuf *bad)
{
    const xtx_sql *g = c->g;
    int j, t, i, n = 0;
    for (j = 1; j <= g->nvar; j++) {
	const predvar *pv = &c->q->v[j - 1];
	const char *code;
	sbuf one, m;
	int used = 0;
	for (t = 0; !used && t < g->npart; t++)
	    for (i = 0; g->part[t].ncols > 0 && i < g->part[t].nS; i++)
		if (g->part[t].S[i] == j) { used = 1; break; }
	if (!used || g->var[j - 1].kind != XTX_SQL_FACTOR || !pv->set || pred_same_levels(pv)) continue;
	sb_init(&one);
	sb_init(&m);
	code = pred_code(c, j);
	if (code) {
	    sb_printf(&one, "(%s IS NOT NULL", code);
	} else if (pv->nlev <= PRED_MAX_COMPARED) {
	    /* (a fifth faster than IN in DuckDB) */
	    for (i = 0; i < pv->nlev; i++) {
		sb_puts(&one, i ? " OR " : "(");
		pred_compared(c, &one, j);
		sb_puts(&one, " = ");
		pred_level(c, &one, j, pv->lev[i]);
	    }
	    if (!pv->nlev) sb_puts(&one, "(FALSE");
	} else {
	    for (t = 0; t < *ntabs && (tabs[t].nS != 1 || tabs[t].S[0] != j); t++) { }
	    if (t == *ntabs) {
		id[j - 1] = j;
		L[j - 1] = pv->nlev;
		tabs[t].nS = 1; tabs[t].S = &id[j - 1]; tabs[t].L = &L[j - 1]; tabs[t].Lt = pv->nlev;
		++*ntabs;
	    }
	    sb_printf(&one, "(xtx_p%d.k1 IS NOT NULL", t + 1);
	}
	sb_printf(&one, " OR %s IS NULL)", pred_key(c, j));
	sb_printf(&m, "new level of `%s`: ", g->var[j - 1].col);
	if (one.bad || m.bad) c->bad = 1;
	else {
	    if (n) sb_puts(known, " AND ");
	    sb_puts(known, one.p);
	    sb_printf(bad, " WHEN NOT %s THEN error(concat(", one.p);
	    string_into(bad, m.p);
	    sb_printf(bad, ", CAST(%s AS VARCHAR)))", pred_key(c, j));
	    n++;
	}
	sb_free(&one);
	sb_free(&m);
    }
    if (known->bad || bad->bad) c->bad = 1;
}

/* The mapped factors fix digits of a term column. Enumerate only the
   remaining digits, first factor fastest, so each output sees its
   coefficients in the original design order. A grid has no such digits.
   If an exceptional contrast could produce Inf * 0, retain all entries. */
static void pred_product(const predpart *T, int p, int K, const double *B, double *V, int *single)
{
    const sterm *term = T->part.term;
    int dense[SMAXC], n = 0, width = T->part.C ? term->count : 1;
    double bound = 1;
    if (!T->part.C) for (int f = 0; f < term->nf; f++) if (term->cm[f]) {
        dense[n++] = f;
        width *= term->fnc[f];
        double largest = 1;
        for (size_t i = 0; i < (size_t)term->fnc[f]*term->nrc[f]; i++) {
            double v = fabs(term->cm[f][i]);
            if (!isfinite(v)) { largest = INFINITY; break; }
            if (v > largest) largest = v;
        }
        bound *= largest;
    }
    if (!isfinite(bound)) {
        n = term->nf;
        for (int f = 0; f < n; f++) dense[f] = f;
        width = term->kc;
    }
    for (int a = 0; a < T->Lt; a++) {
        int base = num_offset(term, T->part.u);
        if (!T->part.C && isfinite(bound)) for (int f = 0; f < term->nf; f++) if (term->cmap[f]) {
            int k = term->cmap[f][a / term->lstride[f] % term->nrc[f]];
            if (k < 0) { base = -1; break; }
            base += term->fstride[f]*k;
        }
        if (base < 0) continue;
        if (T->mapped) {
            if (single) single[base] = single[base] == -1 ? a : -2;
            else for (int j = 0; j < K; j++) V[(size_t)j*T->Lt+a] = B[term->off+base+(size_t)p*j];
            continue;
        }
        for (int i = 0; i < width; i++) {
            int col = T->part.C ? i : base;
            for (int d = 0, rem = i; d < n; d++) {
                int f = dense[d];
                col += (rem % term->fnc[f])*term->fstride[f];
                rem /= term->fnc[f];
            }
            double x = xtx_part_value(T->part,a,col);
            if (x == 0) continue;
            for (int j = 0; j < K; j++) {
                double b = B[term->off+col+(size_t)p*j];
                if (b != 0) V[(size_t)j*T->Lt+a] += b*x;
            }
        }
    }
}

typedef struct { const double *values; xtx_rpart part; int index; } pred_column;

static pred_column prediction_column(const predpart *T, const double *V, const int *local,
                                     const int *positions, int j)
{
    int k = V ? j : local[positions ? positions[j]-1 : j]-1;
    return (pred_column){V ? V + (size_t)k*T->Lt : NULL,T->part,k};
}

static inline double pred_at(pred_column column, size_t level)
{
    return column.values ? column.values[level] : xtx_part_value(column.part,level,column.index);
}

int xtx_sqlpred_build(xtx_sqlpred *q, int K, int p, const double *B, const int *positions)
{
    const xtx_sql *g = q->g;
    predctx c;
    predtab *tabs = NULL;
    int ntabs = 0, t, j, i, rc = 0, nv = g->nvar;
    int *id = NULL, *local = NULL;
    sbuf joins, known, bad;
    pred_clear(q);
    if (p < 0 || K < 0 || (B && positions) || (!B && (!q->select || (!positions && K != p)))) return -2;
    if (positions) for (j = 0; j < K; j++)
        if (positions[j] < 1 || positions[j] > p) return -2;
    sb_init(&known);
    sb_init(&bad);
    memset(&c, 0, sizeof c);
    c.q = q; c.g = g;
    c.key = (char **) calloc((size_t) (nv + 1), sizeof(char *));
    c.code = (char **) calloc((size_t) (nv + 1), sizeof(char *));
    c.cstate = (char *) calloc((size_t) (nv + 1), 1);
    c.pred = (sbuf *) calloc((size_t) (K > 0 ? K : 1), sizeof(sbuf));
    c.cnt = (int *) calloc((size_t) (K > 0 ? K : 1), sizeof(int));
    tabs = (predtab *) calloc((size_t) (g->npart + nv + 1), sizeof *tabs);
    id = (int *) calloc((size_t) (2 * nv + 1), sizeof(int));
    sb_init(&joins);
    if (!c.key || !c.code || !c.cstate || !c.pred || !c.cnt || !tabs || !id) { rc = -1; goto done; }
    for (j = 0; j < K; j++) sb_init(&c.pred[j]);
    if (!B && !(local = calloc(p ? (size_t)p : 1,sizeof(int)))) { rc = -1; goto done; }

    for (t = 0; t < g->npart && !rc; t++) {
	const sqlpart *P = &g->part[t];
	const predpart *T = &q->pt[t];
	double *V = NULL;
	int *rest = NULL, *single = NULL, nrest = 0;
	size_t Lt;
	sbuf N;
	int swap = P->nM == 2 && strcmp(P->M[0], P->M[1]) > 0;
	sb_init(&N);
	if (P->ncols <= 0) continue;
	const sterm *term = T->part.term;
	if (!term || term->off < 0 || term->off > p - P->ncols) { rc = -2; break; }
	Lt = (size_t) T->Lt;
	/* A real prediction needs C_t B_t. A selector already names a
	   column of C_t. Resolve it by position, never by a p x K matrix. */
	rest = malloc(sizeof(int) * (size_t)(K > 0 ? K : 1));
	if (!rest) { rc = -1; goto term_done; }
	if (!B) for (i = 0; i < P->ncols; i++)
	    if (xtx_part_column(T->part,i)) local[term->off+i] = i+1;
	if (B) {
	    if (K && Lt > SIZE_MAX / (size_t)K / sizeof(double)) { rc = -1; goto term_done; }
	    V = calloc(Lt * (size_t)(K > 0 ? K : 1),sizeof(double));
	    if (!V) { rc = -1; goto term_done; }
	} else if (T->mapped) {
	    single = malloc(sizeof(int) * (size_t)P->ncols);
	    if (!single) { rc = -1; goto term_done; }
	    for (i = 0; i < P->ncols; i++) single[i] = -1;
	}
	if (B || single) pred_product(T, p, K, B, V, single);
	/* N_t: the product of the numeric columns, sorted by bytes, each followed by " * " */
	for (i = 0; i < P->nM; i++) {
	    if (!pred_numeric(g, P->M[swap ? 1 - i : i], &N)) { rc = -2; goto term_done; }
	    sb_puts(&N, " * ");
	}
	if (N.bad) { rc = -1; goto term_done; }
	if (!B && !T->mapped && !T->part.C && term->nf > 1) {
	    rc = pred_interaction(&c, tabs, &ntabs, P, term, K, positions, local, &N);
	    goto term_done;
	}
	/* Dummies and pairwise contrasts (including sum contrasts) need
	   one or two tests each. A table for all such columns would grow
	   quadratically. Keep zeros in products for NULLs. */
	for (j = 0; j < K; j++) {
	    pred_column v = prediction_column(T,V,local,positions,j);
	    sbuf *o = &c.pred[j];
	    size_t a, at[2];
	    int nz = 0;
	    if (v.index < 0) continue;
	    /* Invert indicators once for all columns. A column covering
	       multiple levels (-2) takes the general contrast path. */
	    if (single && single[v.index] != -2) {
		if (single[v.index] >= 0) at[nz++] = (size_t)single[v.index];
		a = Lt;
	    } else for (a = 0; a < Lt; a++) if (pred_at(v,a) != 0) {
		if (nz == 2) break;
		at[nz++] = a;
	    }
	    /* A selected contrast can itself be zero everywhere. Keep
	       its lookup and multiplier so NULL * 0 and Inf * 0 survive.
	       Only a padded product uses zero to omit a whole part. */
	    if (B && q->select && !nz) continue;
	    if (Lt == 1) {
		pred_piece(&c, j);
		if (q->select && N.n && pred_at(v,0) == 1) sb_add(o, N.p, N.n - 3);
		else { if (N.n) sb_add(o, N.p, N.n); double_into(o, pred_at(v,0)); }
		continue;
	    }
	    if (!nz || a < Lt || (nz == 2 && (Lt == 2 || !isfinite(pred_at(v,at[0])) || !isfinite(pred_at(v,at[1]))))) {
		rest[nrest++] = j;
		continue;
	    }
	    pred_piece(&c, j);
	    if (N.n) sb_add(o, N.p, N.n);
	    if (nz == 2) sb_puts(o, "(");
	    for (i = 0; i < nz; i++) {
		int s;
		a = at[i];
		if (i) sb_puts(o, " + ");
		if (pred_at(v,a) != 1) { double_into(o, pred_at(v,a)); sb_puts(o, " * "); }
		for (s = 0; s < P->nS; s++) {
		    int level = (int) ((a / pred_stride(P, T, s)) % (size_t) T->L[s]) + 1;
		    if (s) sb_puts(o, " * ");
		    sb_puts(o, "CAST(");
		    if (!pred_level_test(&c, o, P->S[s], level)) { rc = -2; goto term_done; }
		    sb_puts(o, " AS DOUBLE)");
		}
	    }
	    if (nz == 2) sb_puts(o, ")");
	}
	if (!nrest) goto term_done;
	{
	    int all = 1;
	    for (i = 0; i < P->nS; i++) if (!pred_code(&c, P->S[i])) all = 0;
	    if (c.bad) { rc = -1; goto term_done; }
	    if (all && T->Lt <= PRED_MAX_INLINE) {
		/* (0-based combined level, as the assembly's) */
		sbuf lev;
		sb_init(&lev);
		for (i = 0; i < P->nS; i++) {
		    if (i) sb_puts(&lev, " + ");
		    /* enum_code can be UINT8 even when the joint index is 256 or larger. */
		    sb_printf(&lev, "(CAST(%s AS INTEGER) - 1) * %.0f", pred_code(&c, P->S[i]), (double) pred_stride(P, T, i));
		}
		for (i = 0; i < nrest; i++) {
		    pred_column Vj = prediction_column(T,V,local,positions,rest[i]);
		    size_t a;
		    sbuf *o = &c.pred[rest[i]];
		    pred_piece(&c, rest[i]);
		    if (N.n) sb_add(o, N.p, N.n);
		    sb_puts(o, "list_extract([");
		    for (a = 0; a < Lt; a++) { if (a) sb_puts(o, ", "); double_into(o, pred_at(Vj,a)); }
		    sb_printf(o, "], %s + 1)", lev.p ? lev.p : "");
		}
		if (lev.bad) rc = -1;
		sb_free(&lev);
	    } else {
		/* a joined table per set of the factors (the same one for the terms that share them) */
		int ti = pred_table(tabs, &ntabs, P->nS, P->S, T->L, T->Lt);
		predtab *tb = &tabs[ti];
		for (i = 0; i < nrest; i++) {
		    sbuf *o = &c.pred[rest[i]];
		    double *col = pred_append(tb);
		    if (!col) { rc = -1; break; }
		    pred_column Vj = prediction_column(T,V,local,positions,rest[i]);
		    for (size_t a = 0; a < Lt; a++) col[a] = pred_at(Vj,a);
		    pred_piece(&c, rest[i]);
		    if (N.n) sb_add(o, N.p, N.n);
		    sb_printf(o, "xtx_p%d.v%d", (int) (tb - tabs) + 1, tb->nvals);
		}
	    }
	}
    term_done:
	if (!rc && local) for (i = 0; i < P->ncols; i++) local[term->off+i] = 0;
	free(V); free(rest); free(single);
	if (N.bad && !rc) rc = -1;
	sb_free(&N);
    }
    if (q->strict && !rc) pred_known(&c, tabs, &ntabs, id, id + nv, &known, &bad);
    if (c.bad && !rc) rc = -1;

    /* the joined tables: the key of each factor is its code where SQL computes it, else its text against the level
       (first factor varying fastest) */
    for (t = 0; t < ntabs && !rc; t++) {
	predtab *tb = &tabs[t];
	size_t r, Lt = (size_t) tb->Lt;
	sb_printf(&joins, "%sLEFT JOIN (VALUES ", t ? " " : "");
	for (r = 0; r < Lt; r++) {
	    size_t stride = 1;
	    if (r) sb_puts(&joins, ", ");
	    sb_puts(&joins, "(");
	    for (i = 0; i < tb->nS; i++) {
		int lv = (int) ((r / stride) % (size_t) tb->L[i]);
		const char *cj = pred_code(&c, tb->S[i]);
		if (i) sb_puts(&joins, ", ");
		if (cj) sb_printf(&joins, "%d", lv + 1);
		else if (q->v[tb->S[i] - 1].set && lv < q->v[tb->S[i] - 1].nlev) pred_level(&c, &joins, tb->S[i], q->v[tb->S[i] - 1].lev[lv]);
		else { rc = -2; break; }
		stride *= (size_t) tb->L[i];
	    }
	    if (rc) break;
	    for (j = 0; j < tb->nvals; j++) { sb_puts(&joins, ", "); double_into(&joins, tb->vals[j][r]); }
	    sb_puts(&joins, ")");
	}
	if (rc) break;
	sb_printf(&joins, ") AS xtx_p%d(", t + 1);
	for (i = 0; i < tb->nS; i++) sb_printf(&joins, "%sk%d", i ? ", " : "", i + 1);
	for (j = 0; j < tb->nvals; j++) sb_printf(&joins, ", v%d", j + 1);
	sb_puts(&joins, ") ON ");
	for (i = 0; i < tb->nS; i++) {
	    const char *cj = pred_code(&c, tb->S[i]);
	    if (i) sb_puts(&joins, " AND ");
	    if (cj) sb_printf(&joins, "%s = xtx_p%d.k%d", cj, t + 1, i + 1);
	    else { pred_compared(&c, &joins, tb->S[i]); sb_printf(&joins, " = xtx_p%d.k%d", t + 1, i + 1); }
	}
    }
    if ((c.bad || joins.bad) && !rc) rc = -1;

    if (!rc) {
	q->expr = (char **) calloc((size_t) (K > 0 ? K : 1), sizeof(char *));
	if (!q->expr) { rc = -1; goto done; }
	q->K = K;
	for (j = 0; j < K; j++) {
	    if (!c.cnt[j]) sb_puts(&c.pred[j], "CAST(0 AS DOUBLE)");
	    if (known.n) {
		/* (a row that the filter drops has no error, whatever its keys) */
		sbuf e;
		sb_init(&e);
		sb_printf(&e, "CASE WHEN %s THEN ", known.p);
		sb_add(&e, c.pred[j].p, c.pred[j].n);
		sb_printf(&e, " WHEN %s THEN CASE%s END END", g->filter, bad.p);
		sb_free(&c.pred[j]);
		c.pred[j] = e;
	    }
	    q->expr[j] = sb_keep(&c.pred[j]);
	    if (!q->expr[j]) { rc = -1; break; }
	}
	if (!rc) {
	    sbuf all;
	    sb_init(&all);
	    if (joins.n) { sb_puts(&all, " "); sb_add(&all, joins.p, joins.n); }
	    q->joins = sb_keep(&all);
	    if (!q->joins) rc = -1;
	}
	if (rc) pred_clear(q);
    }
done:
    if (c.pred) for (j = 0; j < K; j++) sb_free(&c.pred[j]);
    for (t = 0; t < ntabs; t++) {
	for (i = 0; i < tabs[t].nvals; i++) free(tabs[t].vals[i]);
	free(tabs[t].vals);
    }
    free(tabs);
    if (c.key) for (j = 0; j < nv; j++) free(c.key[j]);
    if (c.code) for (j = 0; j < nv; j++) free(c.code[j]);
    free(c.key); free(c.code); free(c.cstate); free(c.pred); free(c.cnt); free(id); free(local);
    sb_free(&joins);
    sb_free(&known);
    sb_free(&bad);
    return rc;
}

const char *xtx_sqlpred_expr(const xtx_sqlpred *q, int k) { return k >= 0 && k < q->K ? q->expr[k] : NULL; }
const char *xtx_sqlpred_joins(const xtx_sqlpred *q) { return q->joins ? q->joins : ""; }

/* ---- wby8: na.pass, DISTINCT/count queries ---- */

/* The text of a vector of strings joined by `sep`, each wrapped in parentheses if `paren`. */
/* "s.<quoted col>" for each of the columns, joined by ", ". */
static void scols_into(sbuf *b, int n, const char *const *cols)
{
    int i;
    for (i = 0; i < n; i++) {
	if (i) sb_puts(b, ", ");
	sb_puts(b, "s.");
	quote_into(b, cols[i]);
    }
}

char *xtx_sql_var_ok(int kind, const char *col, int nsql, const char *const *sql,
		     int nin, const char *const *inputs, const int *isdbl)
{
    sbuf b;
    char **cond = NULL;
    int n = 0, m, i, k, ok = 1;
    sb_init(&b);
    /* the conditions of the variable, each once, in order: its column, each of its numeric expressions, or each
       input column of a variable the host evaluates */
    m = kind == XTX_SQL_FACTOR || kind == XTX_SQL_LOGICAL ? 1 : kind == XTX_SQL_NUMERIC ? nsql : nin;
    cond = (char **) calloc((size_t) (m > 0 ? m : 1), sizeof(char *));
    if (!cond) return NULL;
    for (i = 0; i < m && ok; i++) {
	sbuf c;
	char *s;
	sb_init(&c);
	if (kind == XTX_SQL_NUMERIC) {
	    sb_printf(&c, "(%s) IS NOT NULL AND NOT isnan(%s)", sql[i], sql[i]);
	} else {
	    const char *name = kind == XTX_SQL_FACTOR || kind == XTX_SQL_LOGICAL ? col : inputs[i];
	    int dbl = kind != XTX_SQL_FACTOR && kind != XTX_SQL_LOGICAL && isdbl && isdbl[i];
	    sb_puts(&c, "s.");
	    quote_into(&c, name);
	    sb_puts(&c, " IS NOT NULL");
	    if (dbl) {
		sb_puts(&c, " AND NOT isnan(s.");
		quote_into(&c, name);
		sb_puts(&c, ")");
	    }
	}
	if (c.bad) { sb_free(&c); ok = 0; break; }
	s = sb_keep(&c);
	if (!s) { ok = 0; break; }
	for (k = 0; k < n && strcmp(cond[k], s) != 0; k++) ;
	if (k < n) free(s); else cond[n++] = s;
    }
    if (!ok) b.bad = 1;
    else if (!n) sb_puts(&b, "TRUE");
    else join_into(&b, n, (const char *const *) cond, " AND ", 1);
    for (i = 0; i < n; i++) free(cond[i]);
    free(cond);
    return sb_take(&b);
}

char *xtx_sql_all_ok(int n, const char *const *conds)
{
    sbuf b;
    sb_init(&b);
    if (n <= 0) sb_puts(&b, "TRUE"); else join_into(&b, n, conds, " AND ", 1);
    return sb_take(&b);
}

char *xtx_sql_filter_ok(int n, const char *const *conds)
{
    sbuf b;
    int i, m = 0;
    const char **u = (const char **) malloc((size_t) (n > 0 ? n : 1) * sizeof(char *));
    sb_init(&b);
    if (!u) return NULL;
    /* each condition once, those that are TRUE dropped, sorted: ~ x + z and ~ z + x have the same rows */
    for (i = 0; i < n; i++) u[i] = conds[i];
    qsort(u, (size_t) n, sizeof(char *), cmp_bytes);
    for (i = 0; i < n; i++) if (strcmp(u[i], "TRUE") && (!m || strcmp(u[m - 1], u[i]))) u[m++] = u[i];
    if (!m) sb_puts(&b, "TRUE"); else join_into(&b, m, u, " AND ", 1);
    free(u);
    return sb_take(&b);
}

/* 0 where `cond` is true (a variable's condition), 1 where it is false or NULL. */
static char *na_flag(const char *cond)
{
    sbuf b;
    sb_init(&b);
    sb_printf(&b, "CASE WHEN COALESCE(%s, FALSE) THEN 0 ELSE 1 END", cond);
    return sb_take(&b);
}

char *xtx_sql_na_terms(const char *select, int nt, const char *const *conds)
{
    sbuf b;
    int k;
    sb_init(&b);
    sb_puts(&b, "SELECT ");
    for (k = 0; k < nt; k++) {
	char *f = na_flag(conds[k]);
	if (!f) { sb_free(&b); return NULL; }
	if (k) sb_puts(&b, ", ");
	sb_printf(&b, "SUM(%s) AS __xtx_bad%d", f, k + 1);
    }
    sb_printf(&b, " FROM (%s) AS s", select);
    return sb_take(&b);
}

/* Values that the host computes from the rows: read in the order of a row number, and joined back to the source, whose
   other columns never leave the database. */
char *xtx_sql_eval_copy(const char *name, const char *select, const char *key)
{
    sbuf b;
    sb_init(&b);
    sb_puts(&b, "CREATE TEMPORARY TABLE ");
    quote_into(&b, name);
    sb_puts(&b, " AS SELECT s.*, row_number() OVER () AS ");
    quote_into(&b, key);
    sb_printf(&b, " FROM (%s) AS s", select);
    return sb_take(&b);
}

char *xtx_sql_eval_rows(const char *from, const char *key, const char *id, const char *filter,
			double lo, double hi, int ncols, const char *const *cols)
{
    sbuf b;
    sb_init(&b);
    sb_puts(&b, "SELECT ");
    scols_into(&b, 1, &key);
    sb_puts(&b, " AS ");
    quote_into(&b, id);
    if (ncols) sb_puts(&b, ", ");
    scols_into(&b, ncols, cols);
    sb_printf(&b, " FROM %s AS s WHERE ", from);
    if (filter) sb_printf(&b, "(%s) AND ", filter);
    scols_into(&b, 1, &key);
    sb_printf(&b, " BETWEEN %.0f AND %.0f ORDER BY ", lo, hi);
    scols_into(&b, 1, &key);
    return sb_take(&b);
}

char *xtx_sql_eval_join(const char *name, const char *from, const char *key, int own,
			const char *values, const char *id, int ncols, const char *const *cols)
{
    sbuf b;
    int i;
    sb_init(&b);
    sb_puts(&b, "CREATE TEMPORARY TABLE ");
    quote_into(&b, name);
    sb_puts(&b, " AS SELECT s.*");
    if (own) { sb_puts(&b, " EXCLUDE ("); quote_into(&b, key); sb_puts(&b, ")"); }
    for (i = 0; i < ncols; i++) { sb_puts(&b, ", v."); quote_into(&b, cols[i]); }
    sb_printf(&b, " FROM %s AS s LEFT JOIN ", from);
    quote_into(&b, values);
    sb_puts(&b, " AS v ON ");
    scols_into(&b, 1, &key);
    sb_puts(&b, " = v.");
    quote_into(&b, id);
    sb_puts(&b, " ORDER BY ");
    scols_into(&b, 1, &key);
    return sb_take(&b);
}

/* The rows of `select` that pass `filter`, with the columns `cols` (none: all), as a table: temporary (0), new (1), or in
   place of another one (2). */
char *xtx_sql_store(int kind, const char *name, const char *select, const char *filter, int ncols, const char *const *cols)
{
    static const char *const create[] = {"CREATE TEMPORARY TABLE ", "CREATE TABLE ", "CREATE OR REPLACE TABLE "};
    sbuf b;
    sb_init(&b);
    sb_puts(&b, create[kind]);
    quote_into(&b, name);
    sb_puts(&b, " AS SELECT ");
    if (ncols) scols_into(&b, ncols, cols); else sb_puts(&b, "*");
    sb_printf(&b, " FROM (%s) AS s WHERE %s", select, filter);
    return sb_take(&b);
}

char *xtx_sql_rename_table(const char *from, const char *to)
{
    sbuf b;
    sb_init(&b);
    sb_puts(&b, "ALTER TABLE ");
    quote_into(&b, from);
    sb_puts(&b, " RENAME TO ");
    quote_into(&b, to);
    return sb_take(&b);
}

char *xtx_sql_swap_table(const char *name, const char *old, const char *with)
{
    sbuf b;
    sb_init(&b);
    sb_puts(&b, "RENAME TABLE ");
    quote_into(&b, name);
    sb_puts(&b, " TO ");
    quote_into(&b, old);
    sb_puts(&b, ", ");
    quote_into(&b, with);
    sb_puts(&b, " TO ");
    quote_into(&b, name);
    return sb_take(&b);
}

char *xtx_sql_delete_table(const char *name)
{
    sbuf b;
    sb_init(&b);
    sb_puts(&b, "DROP TABLE ");
    quote_into(&b, name);
    return sb_take(&b);
}

char *xtx_sql_drop_table(const char *name)
{
    sbuf b;
    sb_init(&b);
    sb_puts(&b, "DROP TABLE IF EXISTS ");
    quote_into(&b, name);
    return sb_take(&b);
}

/* The rows of `select` where `cond` is true. */
char *xtx_sql_where(const char *select, const char *cond)
{
    sbuf b;
    sb_init(&b);
    sb_printf(&b, "SELECT s.* FROM (%s) AS s WHERE %s", select, cond);
    return sb_take(&b);
}

/* The tables and views that the text of a source may read, itself or through a view: name, text (that of a view, or
   empty), is it a temporary one, and the current schema.  A name that occurs in the text is enough here; read_names() looks closer. */
char *xtx_sql_definitions(const char *text)
{
    static const char *const in_text = "contains(lower(r.text), replace(lower(c.name), '\"', '\"\"'))";
    sbuf b;
    sb_init(&b);
    sb_puts(&b, "WITH RECURSIVE c AS MATERIALIZED (SELECT table_name AS name, '' AS text, temporary FROM duckdb_tables() "
                "UNION ALL SELECT view_name, coalesce(sql, ''), temporary FROM duckdb_views() WHERE NOT internal), "
                "r AS (SELECT ");
    string_into(&b, text);
    sb_printf(&b, " AS text UNION SELECT c.text FROM r JOIN c ON c.text <> '' AND %s) "
              "SELECT name, text, temporary, concat(current_database(), '.', current_schema()) AS place FROM c WHERE EXISTS (SELECT 1 FROM r WHERE %s)", in_text, in_text);
    return sb_take(&b);
}

static int same_name(const char *a, const char *b)
{
    while (*a && xtx_sql_lower((unsigned char) *a) == xtx_sql_lower((unsigned char) *b)) { a++; b++; }
    return !*a && !*b;
}

/* Is token t the name w, quoted or not, in any case? */
static int names_it(const char *sql, const xtx_sql_token *t, const char *w)
{
    int i = t->s, end = t->e, q = t->k == 'q';
    if (t->k != 'i' && !q) return 0;
    if (q) { i++; end--; }
    for (; i < end && *w; i++, w++) {
        if (xtx_sql_lower((unsigned char) sql[i]) != xtx_sql_lower((unsigned char) *w)) return 0;
        if (q && sql[i] == '"') i++;
    }
    return i == end && !*w;
}

/* Repeatability of SQL expressions and sources. */
typedef struct { const char *sql; xtx_sql_token *t; int n; } source;	/* a statement and its tokens */
static int is(const source *q, int i, const char *w) { return xtx_sql_is(q->sql, q->t, q->n, i, w); }
static int is_name(const source *q, int i) { return i >= 0 && i < q->n && (q->t[i].k == 'i' || q->t[i].k == 'q'); }

/* A function call or sampling clause that can give a different result on each read. */
static int redraw(const source *q, int i)
{
    static const char *const fn[] = {"random", "rand", "uuid", "uuidv4", "uuidv7", "gen_random_uuid", "nextval"};
    size_t j;
    int next = i + 1;
    while (next < q->n && q->t[next].k == 'c') next++;
    if (is(q, i, "tablesample") || (is(q, i, "using") && is(q, next, "sample"))) return 1;
    if (is(q, next, "("))
        for (j = 0; j < sizeof fn / sizeof fn[0]; j++) if (names_it(q->sql, &q->t[i], fn[j])) return 1;
    return 0;
}

/* Reject unfamiliar syntax and volatile expressions before sharing columns. */
static int plain(const source *q)
{
    int i;
    for (i = 0; i < q->n; i++) {
	const char *a = q->sql + q->t[i].s;
	if (q->t[i].k == 'c' || *a == '$' || *a == '{') return 0;
	if (i + 1 < q->n && q->t[i].e == q->t[i + 1].s && q->t[i].k == 'i' && q->t[i + 1].k == 's') return 0;
	if (redraw(q, i)) return 0;
    }
    return !strpbrk(q->sql, "\001\002\003");
}

/* Share only simple arithmetic on source columns and constants. In
   particular an arbitrary function in a user's SQL may be volatile. */
int xtx_sql_repeatable(const char *sql)
{
    source q = {sql, NULL, 0};
    int i, ok = xtx_sql_tokenize(sql, &q.t, &q.n);
    if (ok <= 0) { free(q.t); return ok == 0 ? -1 : 0; }
    ok = q.n > 0 && plain(&q);
    for (i = 0; ok && i < q.n; i++) {
	if (is(&q, i, "s") && is(&q, i + 1, ".") && is_name(&q, i + 2) && !is(&q, i + 3, "(")) {
	    i += 2;
	    if (is(&q, i + 1, "collate") && is(&q, i + 2, "\"binary\"")) i += 2;
	} else if (!strchr("ns()+-*/", q.t[i].k) && !is(&q, i, "cast") && !is(&q, i, "as") &&
	           !is(&q, i, "double")) ok = 0;
    }
    free(q.t);
    return ok;
}

static int redraws(const char *sql, int n, const char *const *names, const char *const *texts, char *seen)
{
    source q = {sql, NULL, 0};
    int i, j, ok = xtx_sql_tokenize(sql, &q.t, &q.n), out = ok ? 0 : -1;	/* (-1: no memory) */
    if (ok <= 0) q.n = 0;
    for (i = 0; !out && i < q.n; i++) {
	out = redraw(&q, i);
	for (j = 0; !out && j < n; j++) if (!seen[j] && names_it(sql, &q.t[i], names[j])) {
	    seen[j] = 1;
	    out = redraws(texts[j], n, names, texts, seen);
	}
    }
    free(q.t);
    return out;
}

/* A sample or a random function in the text of a source, or in that of a view it names. */
int xtx_sql_volatile(const char *sql, int n, const char *const *names, const char *const *texts)
{
    char *seen = (char *) calloc((size_t) n + 1, 1);
    int out = seen ? redraws(sql, n, names, texts, seen) : -1;
    free(seen);
    return out;
}


/* Can the name at token i be that of a table?  Not after the word of another clause than FROM.  (A table can also come
   after the condition of a join and a comma.) */
static int table_place(const char *sql, const xtx_sql_token *t, int n, int i)
{
    static const char *const other[] = {"select", "where", "on", "by", "having", "using", "qualify", "limit", NULL};
    int j, k;
    for (k = i - 1; k >= 0; k--) {
        if (t[k].k == ')' || t[k].k == ']') { k = t[k].m; continue; }
        if (xtx_sql_is(sql, t, n, k, "from") || xtx_sql_is(sql, t, n, k, "join") || xtx_sql_is(sql, t, n, k, "table")) return 1;
        for (j = 0; other[j]; j++)
            if (xtx_sql_is(sql, t, n, k, other[j])) return (j == 2 || j == 5) && t[i - 1].k == ',';
    }
    return 1;
}

/* The objects that the text of a source or of a view names, and those that the views among them name (texts: NULL, not
   these).  used: 1 for one
   that is named, 2 for one whose place a temporary one can take: DuckDB looks for "t" and "main"."t" there first, but
   not for "schema"."t" or a name of three parts.  Returns 0 when memory runs out. */
static int read_names(const char *sql, int n, const char *const *names, const char *const *texts, char *used)
{
    xtx_sql_token *t = NULL;
    int i = 0, j, nt = 0, ok = xtx_sql_tokenize(sql, &t, &nt);
    if (ok <= 0) { free(t); return ok < 0; }		/* (not SQL: DuckDB says so) */
    if (xtx_sql_is(sql, t, nt, 0, "create")) i = xtx_sql_find(sql, t, nt, 0, nt, "as");
    for (ok = 1; ok && i < nt; i++) {
        int hides = 1;
        if ((t[i].k != 'i' && t[i].k != 'q') || (i + 1 < nt && (t[i + 1].k == '.' || t[i + 1].k == '('))) continue;
        if (i > 1 && t[i - 1].k == '.')
            hides = !(i > 2 && t[i - 3].k == '.') && (names_it(sql, &t[i - 2], "main") || names_it(sql, &t[i - 2], "temp"))
                ? 2 : 0;
        if (hides) hides = table_place(sql, t, nt, hides == 2 ? i - 2 : i);
        for (j = 0; ok && j < n; j++) if (used[j] < 1 + hides && names_it(sql, &t[i], names[j])) {
            int seen = used[j];
            used[j] = (char) (1 + hides);
            if (!seen && texts && *texts[j]) ok = read_names(texts[j], n, names, texts, used);
        }
    }
    free(t);
    return ok;
}

/* The rows of a view or a query: they come from the tables that it names, and DuckDB looks these names up again in each
   statement.  A temporary table or view made after the design would take the place of one, without a word: so the rows
   come with a condition that stops unless the temporary ones with these names are those of then.  USE does the same to
   the names of a query, but not to those of a view.  The rows of a source without such a name come as they are.
   (names, texts, temporary, place: the rows of xtx_sql_definitions().) */
char *xtx_sql_source(const char *select, const char *text, int n, const char *const *names, const char *const *texts,
                     const double *temporary, const char *place)
{
    char *used = (char *) calloc((size_t) n + 1, 1);
    int i, j, k = 0, now = 0, query = 0, ok = used && read_names(text, n, names, NULL, used);
    sbuf b, all, made;
    for (i = 0; ok && i < n; i++) query |= used[i] == 2;
    if (ok) memset(used, 0, (size_t) n);
    if (!ok || !read_names(text, n, names, texts, used)) { free(used); return NULL; }
    sb_init(&all);
    sb_init(&b);
    sb_init(&made);
    for (i = 0; i < n; i++) if (used[i] == 2) {
        if (temporary[i] != 0) {
            sb_puts(&made, now++ ? ", lower(" : "lower(");
            string_into(&made, names[i]);
            sb_puts(&made, ")");
        }
        for (j = 0; j < i && !(used[j] == 2 && same_name(names[i], names[j])); j++) {}
        if (j < i) continue;				/* (the table and the temporary one that hides it) */
        sb_puts(&b, k ? ", lower(" : "lower(");
        string_into(&b, names[i]);
        sb_puts(&b, ")");
        if (k++) sb_puts(&all, ", ");
        sb_puts(&all, names[i]);
    }
    free(used);
    if (k) {
        char *in = sb_take(&b), *list = sb_take(&all), *then = now ? sb_take(&made) : NULL;
        if (!in || !list || (now && !then)) return NULL;
        sb_init(&all);
        sb_printf(&all, "The design reads a view or a query that names these tables: %s. A temporary table or view of "
                  "such a name was made or dropped after the design, or USE changed the schema: make the design again.", list);
        list = sb_take(&all);
        if (!list) return NULL;
        sb_init(&b);
        sb_printf(&b, "SELECT * FROM (%s) AS src WHERE (SELECT CASE WHEN COUNT(*) = %d", select, now);
        if (now) sb_printf(&b, " AND COUNT(CASE WHEN lower(name) IN (%s) THEN 1 END) = %d", then, now);
        if (query) {
            sb_puts(&b, " AND concat(current_database(), '.', current_schema()) = ");
            string_into(&b, place);
        }
        sb_puts(&b, " THEN TRUE ELSE error(");
        string_into(&b, list);
        sb_printf(&b, ") END FROM (SELECT table_name AS name FROM duckdb_tables() WHERE temporary UNION ALL SELECT "
                  "view_name FROM duckdb_views() WHERE temporary) AS made WHERE lower(name) IN (%s))", in);
    } else {
        sb_free(&all);
        sb_free(&made);
        sb_puts(&b, select);
    }
    return sb_take(&b);
}

/* The table or view of a DuckDB database that a name of n parts stands for now: its database, schema and name, and is
   it a table with row numbers?  DuckDB looks a name up again in each query, and a new temporary table would take the
   place of the one meant.  The order is DuckDB's: temporary ones ("d" and "main"."d"), then those of the current
   schema, then "main".  Not one row (several, none, or a later part of a longer search path): the name stays as it is. */
char *xtx_sql_catalog(int n, const char *const *parts)
{
    sbuf b;
    sb_init(&b);
    sb_puts(&b, "WITH t AS (SELECT database_name AS db, schema_name AS s, table_name AS name, TRUE AS stored "
                "FROM duckdb_tables() UNION ALL SELECT database_name, schema_name, view_name, FALSE FROM duckdb_views()), "
                "p AS (SELECT *, CASE ");
    if (n == 1) {
        sb_puts(&b, "WHEN db = 'temp' THEN 0 WHEN db = current_database() AND s = current_schema() THEN 1 "
                    "WHEN db = current_database() AND s = 'main' AND NOT contains(current_setting('search_path'), ',') THEN 2");
    } else if (n == 2) {
        sb_puts(&b, "WHEN db = 'temp' AND lower(");
        string_into(&b, parts[0]);
        sb_puts(&b, ") IN ('temp', 'main') THEN 0 WHEN db = current_database() AND lower(s) = lower(");
        string_into(&b, parts[0]);
        sb_puts(&b, ") OR lower(db) = lower(");
        string_into(&b, parts[0]);
        sb_puts(&b, ") AND s = CASE WHEN db = current_database() THEN current_schema() ELSE 'main' END THEN 1");
    } else {
        sb_puts(&b, "WHEN lower(db) = lower(");
        string_into(&b, parts[0]);
        sb_puts(&b, ") AND lower(s) = lower(");
        string_into(&b, parts[1]);
        sb_puts(&b, ") THEN 0");
    }
    sb_puts(&b, " END AS place FROM t WHERE lower(name) = lower(");
    string_into(&b, parts[n - 1]);
    sb_puts(&b, ")) SELECT db, s AS schema, name, stored AND EXISTS (SELECT 1 FROM duckdb_databases() AS d "
                "WHERE d.database_name = db AND d.type = 'duckdb') AS stored FROM p WHERE place = (SELECT min(place) FROM p)");
    return sb_take(&b);
}

/* A date constant, from the text YYYY-MM-DD (NULL: another text). */
char *xtx_sql_date(const char *iso)
{
    sbuf b;
    int i;
    for (i = 0; i < 10; i++) if (i == 4 || i == 7 ? iso[i] != '-' : iso[i] < '0' || iso[i] > '9') return NULL;
    if (iso[10]) return NULL;
    sb_init(&b);
    sb_printf(&b, "DATE '%s'", iso);
    return sb_take(&b);
}

char *xtx_sql_count(const char *select, const char *filter)
{
    sbuf b;
    sb_init(&b);
    sb_printf(&b, "SELECT COUNT(*) AS n FROM (%s) AS s", select);
    if (filter) sb_printf(&b, " WHERE %s", filter);
    return sb_take(&b);
}

char *xtx_sql_count_missing(const char *select, const char *expr)
{
    sbuf b;
    sb_init(&b);
    sb_printf(&b, "SELECT COUNT(*) AS n FROM (%s) AS s WHERE (%s) IS NULL OR isnan(%s)", select, expr, expr);
    return sb_take(&b);
}

char *xtx_sql_rows(const char *select, const char *filter, int n, const char *const *exprs,
		   const char *const *names, int limit)
{
    sbuf b;
    int i;
    sb_init(&b);
    sb_puts(&b, "SELECT ");
    if (!n) sb_puts(&b, "1 AS xtx_one");
    for (i = 0; i < n; i++) {
	if (i) sb_puts(&b, ", ");
	sb_puts(&b, exprs[i]);
	if (names) { sb_puts(&b, " AS "); quote_into(&b, names[i]); }
    }
    sb_printf(&b, " FROM (%s) AS s WHERE %s", select, filter);
    if (limit >= 0) sb_printf(&b, " LIMIT %d", limit);
    return sb_take(&b);
}

char *xtx_sql_shift(const char *e, double shift)
{
    sbuf b;
    sb_init(&b);
    sb_printf(&b, "(%s - ", e);
    double_into(&b, shift);
    sb_puts(&b, ")");
    return sb_take(&b);
}

char *xtx_sql_norms(const char *select, const char *filter, int n, const char *const *exprs)
{
    sbuf b;
    int i;
    sb_init(&b);
    sb_puts(&b, "SELECT ");
    for (i = 0; i < n; i++)
	sb_printf(&b, "%sCOALESCE(SUM(%s * %s), 0) AS s%d, COALESCE(MAX(ABS(%s)), 0) AS m%d", i ? ", " : "",
		  exprs[i], exprs[i], i + 1, exprs[i], i + 1);
    sb_printf(&b, " FROM (%s) AS s WHERE %s", select, filter);
    return sb_take(&b);
}

char *xtx_sql_key_range(const char *key, const char *from)
{
    sbuf b;
    sb_init(&b);
    sb_printf(&b, "SELECT MIN(%s) AS lo, MAX(%s) AS hi, COUNT(*) AS n FROM %s", key, key, from);
    return sb_take(&b);
}

char *xtx_sql_first_type(const char *select, const char *name)
{
    sbuf b;
    sb_init(&b);
    sb_puts(&b, "SELECT typeof(s.");
    quote_into(&b, name);
    sb_printf(&b, ") AS type FROM (%s) AS s WHERE s.", select);
    quote_into(&b, name);
    sb_puts(&b, " IS NOT NULL LIMIT 1");
    return sb_take(&b);
}

char *xtx_sql_copy(const char *name, const char *from, const char *select, int n, const char *const *times)
{
    sbuf b;
    sb_init(&b);
    sb_puts(&b, "CREATE TEMPORARY TABLE ");
    quote_into(&b, name);
    sb_puts(&b, " AS SELECT * FROM ");
    quote_into(&b, from);
    for (int i = 0; i < n; i++)   /* (the type alone: no row is read) */
	sb_printf(&b, "%s (SELECT typeof(any_value(k)) FROM (SELECT %s AS k FROM (%s) AS s LIMIT 0)) <> 'TIMESTAMP_NS'",
		  i ? " AND" : " WHERE", times[i], select);
    return sb_take(&b);
}

char *xtx_sql_distinct(const char *select, const char *filter,
		       int ncols, const char *const *cols, const int *binary, const char *alias)
{
    sbuf b;
    int i;
    sb_init(&b);
    sb_puts(&b, "SELECT DISTINCT ");
    for (i = 0; i < ncols; i++) {
	if (i) sb_puts(&b, ", ");
	scols_into(&b, 1, cols + i);
	if (binary && binary[i]) {
	    sb_puts(&b, " COLLATE \"binary\"");
	    if (!alias) { sb_puts(&b, " AS "); quote_into(&b, cols[i]); }
	}
    }
    if (alias) sb_printf(&b, " AS %s", alias);
    sb_printf(&b, " FROM (%s) AS s WHERE %s", select, filter);
    return sb_take(&b);
}

char *xtx_sql_types(const char *select, int n, const char *const *exprs)
{
    sbuf b;
    int i;
    sb_init(&b);
    sb_puts(&b, "DESCRIBE SELECT ");
    for (i = 0; i < n; i++) sb_printf(&b, "%s%s AS k%d", i ? ", " : "", exprs[i], i + 1);
    sb_printf(&b, " FROM (%s) AS s", select);
    return sb_take(&b);
}

/* The distinct values of a column of numbers, in order, as their levels are written. */
char *xtx_sql_numbers(const char *select, const char *filter, const char *col)
{
    sbuf b;
    sb_init(&b);
    sb_puts(&b, "SELECT ");
    number_text(&b, XTX_SQL_COL_NUMBER, "k");
    sb_puts(&b, " AS v FROM (SELECT DISTINCT s.");
    quote_into(&b, col);
    sb_printf(&b, " AS k FROM (%s) AS s WHERE %s) AS d ORDER BY k", select, filter);
    return sb_take(&b);
}

/* ---- y0cf: column sums with group totals and missing-value terms ---- */

xtx_sqlscan *xtx_sql_colsums_scan_ex(const xtx_sql *g, const xtx_sql_colsums_req *q)
{
    xtx_sqlscan *sc = NULL;
    const char **names = NULL, **exprs = NULL, *by = "__xtx_g";
    char **tn = NULL, **bn = NULL, **be = NULL;
    int *asis = NULL;
    int hasw = q->w != NULL, grouped = q->group != NULL;
    int nx = 0, nb = grouped ? q->nbad : 0, i, t;
    void *mark = xtx_mark();
    const char *scale = "__xtx_scale";
    int ncap = 3 + q->ntotals + nb;
    names = (const char **) calloc((size_t) ncap, sizeof(char *));
    exprs = (const char **) calloc((size_t) ncap, sizeof(char *));
    asis = (int *) calloc((size_t) ncap, sizeof(int));
    tn = (char **) calloc((size_t) (q->ntotals > 0 ? q->ntotals : 1), sizeof(char *));
    bn = (char **) calloc((size_t) (nb > 0 ? nb : 1), sizeof(char *));
    be = (char **) calloc((size_t) (nb > 0 ? nb : 1), sizeof(char *));
    if (!names || !exprs || !asis || !tn || !bn || !be) goto fail;
    if (grouped) { names[nx] = "__xtx_g"; exprs[nx] = q->group; asis[nx++] = 1; }
    if (hasw) { names[nx] = "__xtx_w"; exprs[nx] = q->w; asis[nx++] = 0; }
    if (q->scale) { names[nx] = scale; exprs[nx++] = q->scale; }
    for (i = 0; i < q->ntotals; i++) {
	char nm[48];
	snprintf(nm, sizeof nm, "__xtx_total%d", i + 1);
	if (!(tn[i] = dupstr(nm))) goto fail;
	names[nx] = tn[i]; exprs[nx++] = q->totals[i];
    }
    for (i = 0; i < nb; i++) {
	char nm[48];
	sbuf b;
	snprintf(nm, sizeof nm, "__xtx_bad%d", q->bad[i]);
	if (!(bn[i] = dupstr(nm))) goto fail;
	sb_init(&b);
	sb_printf(&b, "CASE WHEN COALESCE(%s, FALSE) THEN 0 ELSE 1 END", q->bad_ok[i]);
	if (!(be[i] = sb_keep(&b))) goto fail;
	names[nx] = bn[i]; exprs[nx++] = be[i];
    }
    {
	char *base = xtx_sql_base(g, nx, names, exprs, asis, 1);
	if (!base) goto fail;
	sc = scan_for(g, base, grouped, &by);
	if (!sc) goto fail;
    }
    for (i = 0; i < q->ntotals; i++) ADD(0, NULL, tn[i], XTX_SQL_ROLE_TOTAL, i + 1, 0);
    for (i = 0; i < q->ntotals; i++) {
	char buf[96];
	snprintf(buf, sizeof buf, "CASE WHEN %s IS NULL THEN 1 ELSE 0 END", tn[i]);
	ADD(0, NULL, buf, XTX_SQL_ROLE_TOTALNULL, i + 1, 0);
    }
    ADD(0, NULL, "1", XTX_SQL_ROLE_N, 0, 0);
    if (hasw && q->scale) {
        ADD(0, NULL, "CASE WHEN __xtx_w IS NULL OR isnan(__xtx_w) OR __xtx_scale IS NULL OR isnan(__xtx_scale) "
            "THEN 1 ELSE 0 END", XTX_SQL_ROLE_NAW, 0, 0);
    } else if (hasw || q->scale) ADD(0, NULL, missing(hasw ? "__xtx_w" : scale), XTX_SQL_ROLE_NAW, 0, 0);
    if (hasw && q->sumw) ADD(0, NULL, "__xtx_w", XTX_SQL_ROLE_SW, 0, 0);
    for (i = 0; i < nb; i++) ADD(0, NULL, bn[i], XTX_SQL_ROLE_BAD, q->bad[i], 0);
    for (t = 0; t < g->npart; t++) {
        const sqlpart *p = &g->part[t];
        if (p->ncols > 0 && (!q->use || q->use[t])) {
            const char *const *m = (const char *const *) p->M;
            const char *w = hasw ? "__xtx_w" : NULL;
            char *value = q->scale ? pair_product(p->nM, m, 1, &scale, w, 1) : product(p->nM, m, w);
            ADD(p->nS, p->S, value, XTX_SQL_ROLE_TERM, t + 1, 0);
        }
    }
    xtx_release(mark);
    free(names); free(exprs); free(asis);
    free_strs(tn, q->ntotals); free_strs(bn, nb); free_strs(be, nb);
    return sc;
fail:
    xtx_release(mark);
    free(names); free(exprs); free(asis);
    free_strs(tn, q->ntotals); free_strs(bn, nb); free_strs(be, nb);
    xtx_sqlscan_free(sc);
    return NULL;
}
