/*
 *  XtX core: the SQL generator of remote designs (DuckDB): base and scan statements from a description of the terms
 *  (Kata m6nd; see xtx_core.h and notes/remote-shared-sql.md).
 *
 *  The statements are those the R engine sent before the generator moved here (r/inst/remote-golden freezes
 *  their text), so that a second host (Python) sends the same bytes.  Everything is C99 and plain arrays: no host
 *  types, no JSON.
 */

#include <ctype.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "xtx_core.h"

/* ------------------------------------------------------------------------
   A growable string.  Memory failure is sticky (`bad`): the caller checks once at the end, so that the
   statement builders read as straight-line code.
   ------------------------------------------------------------------------ */
typedef struct { char *p; size_t n, cap; int bad; } sbuf;

static void sb_init(sbuf *b) { b->p = NULL; b->n = b->cap = 0; b->bad = 0; }
static void sb_free(sbuf *b) { free(b->p); sb_init(b); }

static void sb_add(sbuf *b, const char *s, size_t len)
{
    if (b->bad) return;
    if (b->n + len + 1 > b->cap) {
	size_t cap = b->cap ? b->cap : 256;
	char *q;
	while (cap < b->n + len + 1) cap *= 2;
	q = (char *) realloc(b->p, cap);
	if (!q) { b->bad = 1; return; }
	b->p = q;
	b->cap = cap;
    }
	memcpy(b->p + b->n, s, len);
	b->n += len;
	b->p[b->n] = '\0';
}

static void sb_puts(sbuf *b, const char *s) { sb_add(b, s, strlen(s)); }

static void sb_printf(sbuf *b, const char *fmt, ...)
{
    char tmp[128];
    va_list ap;
    int k;
    va_start(ap, fmt);
    k = vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    if (k < 0) { b->bad = 1; return; }
    if ((size_t) k < sizeof tmp) { sb_add(b, tmp, (size_t) k); return; }
    {
	char *big = (char *) malloc((size_t) k + 1);
	if (!big) { b->bad = 1; return; }
	va_start(ap, fmt);
	vsnprintf(big, (size_t) k + 1, fmt, ap);
	va_end(ap);
	sb_add(b, big, (size_t) k);
	free(big);
    }
}

/* The string, as scratch from xtx_alloc() (the buffer is freed); NULL on failure. */
static char *sb_take(sbuf *b)
{
    char *out = NULL;
    if (!b->bad) {
	out = (char *) xtx_alloc(b->n + 1, 1);
	memcpy(out, b->p ? b->p : "", b->n);
	out[b->n] = '\0';
    }
    sb_free(b);
    return out;
}

/* The string, as a malloc'ed copy that outlives the buffer; NULL on failure. */
static char *sb_keep(sbuf *b)
{
    char *out = NULL;
    if (!b->bad) {
	out = b->p ? b->p : (char *) calloc(1, 1);
	b->p = NULL;
    }
	sb_free(b);
    return out;
}

static char *dupstr(const char *s)
{
    size_t n = strlen(s);
    char *p = (char *) malloc(n + 1);
    if (p) memcpy(p, s, n + 1);
    return p;
}

static int cmp_bytes(const void *a, const void *b) { return strcmp(*(const char *const *) a, *(const char *const *) b); }
static int cmp_int(const void *a, const void *b) { int x = *(const int *) a, y = *(const int *) b; return (x > y) - (x < y); }

/* ------------------------------------------------------------------------
   Quoting identifiers
   ------------------------------------------------------------------------ */
struct xtx_sql_kw { int n; char **w; };

/* The keywords of DuckDB 1.x (duckdb_keywords(), every category), lower case, sorted by bytes: what DuckDB's R
   driver quotes beside names that are not plain words. */
static const char *const default_kw[] = {
	"abort", "absolute", "access", "action", "add", "admin", "after", "aggregate", "all", "also",
	"alter", "always", "analyse", "analyze", "and", "anti", "any", "approx", "array", "as", "asc",
	"asof", "assertion", "assignment", "asymmetric", "at", "attach", "attribute", "authorization",
	"backward", "before", "begin", "between", "bigint", "binary", "bit", "boolean", "both", "by",
	"cache", "call", "called", "cascade", "cascaded", "case", "cast", "catalog", "centuries",
	"century", "chain", "char", "character", "characteristics", "check", "checkpoint", "class",
	"close", "cluster", "coalesce", "collate", "collation", "column", "columns", "columns",
	"comment", "comments", "commit", "committed", "compression", "concurrently", "configuration",
	"conflict", "connect", "connection", "constraint", "constraints", "content", "continue",
	"conversion", "copy", "cost", "create", "cross", "csv", "cube", "current", "cursor", "cycle",
	"data", "database", "day", "days", "deallocate", "dec", "decade", "decades", "decimal",
	"declare", "default", "defaults", "deferrable", "deferred", "definer", "delete", "delimiter",
	"delimiters", "depends", "desc", "describe", "destroy", "detach", "dictionary", "disable",
	"discard", "disconnect", "distance", "distinct", "do", "document", "domain", "double", "drop",
	"each", "else", "enable", "encoding", "encrypted", "end", "enum", "error", "escape", "event",
	"exact", "except", "exclude", "excluding", "exclusive", "execute", "exists", "explain",
	"export", "export_state", "extension", "extensions", "external", "extract", "false", "family",
	"fetch", "filter", "first", "float", "following", "for", "force", "foreign", "forward",
	"freeze", "from", "full", "function", "functions", "generated", "generated", "glob", "global",
	"grant", "granted", "group", "grouping", "grouping_id", "groups", "handler", "having",
	"header", "hold", "hour", "hours", "identity", "if", "ignore", "ilike", "immediate",
	"immutable", "implicit", "import", "in", "include", "including", "increment", "index",
	"indexes", "inherit", "inherits", "initially", "inline", "inner", "inout", "input",
	"insensitive", "insert", "install", "instead", "int", "integer", "intersect", "interval",
	"into", "invoker", "is", "isnull", "isolation", "join", "json", "key", "label", "lambda",
	"language", "large", "last", "lateral", "leading", "leakproof", "left", "level", "like",
	"limit", "listen", "load", "local", "location", "lock", "locked", "logged", "macro", "map",
	"map", "mapping", "match", "matched", "materialized", "maxvalue", "merge", "method",
	"microsecond", "microseconds", "millennia", "millennium", "millisecond", "milliseconds",
	"minute", "minutes", "minvalue", "mode", "month", "months", "move", "name", "names",
	"national", "natural", "nchar", "nearest", "new", "next", "no", "none", "not", "nothing",
	"notify", "notnull", "nowait", "null", "nullif", "nulls", "numeric", "object", "of", "off",
	"offset", "oids", "old", "on", "only", "operator", "option", "options", "or", "order",
	"ordinality", "others", "out", "outer", "over", "overlaps", "overlay", "overriding", "owned",
	"owner", "parallel", "parser", "partial", "partition", "partitioned", "passing", "password",
	"percent", "persistent", "pivot", "pivot_longer", "pivot_wider", "placing", "plans", "policy",
	"position", "positional", "pragma", "preceding", "precision", "prepare", "prepared",
	"preserve", "primary", "prior", "privileges", "procedural", "procedure", "program",
	"publication", "qualify", "quarter", "quarters", "quote", "range", "read", "real", "reassign",
	"recheck", "recursive", "ref", "references", "referencing", "refresh", "register", "reindex",
	"relative", "release", "rename", "repeatable", "replace", "replica", "reset", "resource",
	"resources", "respect", "restart", "restrict", "returning", "returns", "revoke", "right",
	"role", "rollback", "rollup", "row", "rows", "rule", "sample", "savepoint", "schema",
	"schemas", "scope", "scroll", "search", "second", "seconds", "secret", "secure", "security",
	"select", "semi", "sequence", "sequences", "serializable", "server", "session", "set",
	"setof", "sets", "share", "show", "similar", "similarity", "simple", "skip", "smallint",
	"snapshot", "some", "sorted", "source", "sql", "stable", "standalone", "start", "statement",
	"statistics", "stdin", "stdout", "storage", "stored", "strict", "strip", "struct", "struct",
	"subscription", "substring", "summarize", "symmetric", "sysid", "system", "table", "tables",
	"tablesample", "tablespace", "target", "temp", "template", "temporary", "text", "then",
	"ties", "time", "timestamp", "to", "trailing", "transaction", "transform", "treat", "trigger",
	"trim", "true", "truncate", "trusted", "try_cast", "try_cast", "tuple", "tuple", "type",
	"types", "unbounded", "uncommitted", "unencrypted", "union", "unique", "unknown", "unlisten",
	"unlogged", "unpack", "unpivot", "until", "update", "use", "user", "using", "vacuum", "valid",
	"validate", "validator", "value", "values", "varchar", "variable", "variadic", "varying",
	"verbose", "version", "view", "views", "virtual", "volatile", "week", "weeks", "when",
	"where", "whitespace", "window", "with", "within", "without", "work", "wrapper", "write",
	"xml", "xmlattributes", "xmlconcat", "xmlelement", "xmlexists", "xmlforest", "xmlnamespaces",
	"xmlparse", "xmlpi", "xmlroot", "xmlserialize", "xmltable", "year", "years", "yes", "zone",
};
#define N_DEFAULT_KW ((int) (sizeof default_kw / sizeof default_kw[0]))

xtx_sql_kw *xtx_sql_kw_new(int n, const char *const *words)
{
    xtx_sql_kw *kw = (xtx_sql_kw *) calloc(1, sizeof *kw);
    int i, j;
    if (!kw) return NULL;
    kw->w = (char **) calloc(n > 0 ? (size_t) n : 1, sizeof(char *));
    if (!kw->w) { free(kw); return NULL; }
    for (i = 0; i < n; i++) {
	char *c = dupstr(words[i]);
	if (!c) { xtx_sql_kw_free(kw); return NULL; }
	for (j = 0; c[j]; j++) c[j] = (char) tolower((unsigned char) c[j]);
	kw->w[kw->n++] = c;
    }
    qsort(kw->w, (size_t) kw->n, sizeof(char *), cmp_bytes);
    return kw;
}

void xtx_sql_kw_free(xtx_sql_kw *kw)
{
    int i;
    if (!kw) return;
    for (i = 0; i < kw->n; i++) free(kw->w[i]);
    free(kw->w);
    free(kw);
}

static int is_keyword(const xtx_sql_kw *kw, const char *low)
{
    int lo = 0, hi = kw ? kw->n : N_DEFAULT_KW;
    while (lo < hi) {
	int mid = lo + (hi - lo) / 2;
	int c = strcmp(low, kw ? kw->w[mid] : default_kw[mid]);
	if (c == 0) return 1;
	if (c < 0) hi = mid; else lo = mid + 1;
    }
    return 0;
}

static void quote_into(sbuf *b, const xtx_sql_kw *kw, const char *name)
{
    size_t i, n = strlen(name);
    int plain = n > 0 && (isalpha((unsigned char) name[0]) || name[0] == '_') && (unsigned char) name[0] < 128;
    for (i = 0; plain && i < n; i++) {
	unsigned char c = (unsigned char) name[i];
	plain = c < 128 && (isalnum(c) || c == '_');
    }
    if (plain) {
	char *low = dupstr(name);
	if (!low) { b->bad = 1; return; }
	for (i = 0; i < n; i++) low[i] = (char) tolower((unsigned char) low[i]);
	plain = !is_keyword(kw, low);
	free(low);
    }
    if (plain) { sb_add(b, name, n); return; }
    sb_add(b, "\"", 1);
    for (i = 0; i < n; i++) {
	if (name[i] == '"') sb_add(b, "\"\"", 2);
	else sb_add(b, name + i, 1);
    }
    sb_add(b, "\"", 1);
}

char *xtx_sql_quote(const xtx_sql_kw *kw, const char *name)
{
    sbuf b;
    sb_init(&b);
    quote_into(&b, kw, name);
    return sb_take(&b);
}

/* ------------------------------------------------------------------------
   The description
   ------------------------------------------------------------------------ */
typedef struct { int kind, coltype, nlevels, nsql; char *col; char **sql; } sqlvar;
typedef struct { int nS, nM, ncols; int *S; char **M; double *strides; } sqlpart;

struct xtx_sql {
    const xtx_sql_kw *kw;
    char *select, *filter;
    double n;
    int nvar, nvar_cap, npart, npart_cap;
    sqlvar *var;
    sqlpart *part;
    /* the cells of a compressed scan (xtx_sql_cells()), made when asked */
    int cells_done, ncS, ncby;
    int *cS;
    char **cby;
};

xtx_sql *xtx_sql_new(const xtx_sql_kw *kw, const char *select, const char *filter, double n)
{
    xtx_sql *g = (xtx_sql *) calloc(1, sizeof *g);
    if (!g) return NULL;
    g->kw = kw;
    g->n = n;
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
    free(g->var); free(g->part); free(g->select); free(g->filter); free(g->cS); free_strs(g->cby, g->ncby);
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

int xtx_sql_nvars(const xtx_sql *g) { return g->nvar; }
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

static void key_into(sbuf *b, const xtx_sql *g, const sqlvar *v)
{
    sbuf q;
    sb_init(&q);
    sb_puts(&q, "s.");
    quote_into(&q, g->kw, v->col);
    if (q.bad) { b->bad = 1; sb_free(&q); return; }
    if (v->kind == XTX_SQL_LOGICAL) {
	if (v->coltype == XTX_SQL_COL_LOGICAL) sb_puts(b, q.p);
	else sb_printf(b, "CASE WHEN %s IS NULL THEN NULL WHEN %s THEN 2 ELSE 1 END", q.p, q.p);
    } else if (v->coltype == XTX_SQL_COL_BINARY) {
	sb_printf(b, "%s COLLATE \"binary\"", q.p);
    } else if (v->coltype == XTX_SQL_COL_TEXT) {
	sb_puts(b, q.p);
    } else {
	sb_printf(b, "CAST(%s AS VARCHAR)", q.p);
    }
    sb_free(&q);
}

char *xtx_sql_key(const xtx_sql *g, int j)
{
    sbuf b;
    sb_init(&b);
    if (j >= 1 && j <= g->nvar) key_into(&b, g, &g->var[j - 1]);
    else b.bad = 1;
    return sb_take(&b);
}

static void base_into(sbuf *b, const xtx_sql *g, int nextra, const char *const *names,
		      const char *const *exprs, const int *asis)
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
	    key_into(b, g, v);
	    sb_printf(b, " AS __xtx_c%d", i + 1);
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
		   const char *const *exprs, const int *asis)
{
    sbuf b;
    sb_init(&b);
    base_into(&b, g, nextra, names, exprs, asis);
    return sb_take(&b);
}

char *xtx_sql_prod(int nM, const char *const *M, int nY, const char *const *y, int w)
{
    sbuf b;
    int i, any = 0;
    int swap = nM == 2 && strcmp(M[0], M[1]) > 0;
    sb_init(&b);
    /* Only pairs commute without changing intermediate rounding. */
    for (i = 0; i < nM; i++) { if (any++) sb_puts(&b, " * "); sb_puts(&b, M[swap ? 1 - i : i]); }
    for (i = 0; i < nY; i++) { if (any++) sb_puts(&b, " * "); sb_puts(&b, y[i]); }
    if (w) { if (any++) sb_puts(&b, " * "); sb_puts(&b, "__xtx_w"); }
    if (!any) sb_puts(&b, "CAST(1 AS DOUBLE)");
    return sb_take(&b);
}

char *xtx_sql_missing(const char *e)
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
    int *cells;
    char **by;
    double limit, n;
    int ni, ni_cap;
    int *nU, **U;          /* per item: its factor set, sorted */
    char **e;              /* per item: the aggregate expression */
    int *role, *ra, *rb;   /* per item: role of a request */
    int planned, nst, bad, max_columns, prune_sets;
    sqlstmt *st;
    int *istmt, *icol, *iowner;
};

xtx_sqlscan *xtx_sqlscan_new(const char *base, int nvar, const int *cells, int nby,
			     const char *const *by, double limit, double n)
{
    xtx_sqlscan *sc = (xtx_sqlscan *) calloc(1, sizeof *sc);
    int ok, j;
    if (!sc) return NULL;
    sc->nvar = nvar; sc->nby = nby; sc->limit = limit; sc->n = n;
    sc->max_columns = INT_MAX;
    sc->base = dupstr(base);
    sc->cells = (int *) malloc((size_t) (nvar > 0 ? nvar : 1) * sizeof(int));
    sc->by = dup_strs(nby, by, &ok);
    if (!sc->base || !sc->cells || !ok) { xtx_sqlscan_free(sc); return NULL; }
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
    if (!strcmp(dialect, "mysql") || !strcmp(dialect, "mariadb") || !strcmp(dialect, "sqlserver")) return 4096;
    return INT_MAX;
}

void xtx_sqlscan_configure(xtx_sqlscan *sc, const char *dialect, int independent)
{
    sc->max_columns = xtx_sql_column_limit(dialect);
    sc->prune_sets = independent && dialect && !strcmp(dialect, "duckdb");
}

static void scan_clear_plan(xtx_sqlscan *sc)
{
    int k;
    for (k = 0; k < sc->nst; k++) { free(sc->st[k].sql); free(sc->st[k].mask); }
    free(sc->st); free(sc->istmt); free(sc->icol); free(sc->iowner);
    sc->st = NULL; sc->istmt = sc->icol = sc->iowner = NULL;
    sc->nst = sc->planned = 0;
}

void xtx_sqlscan_free(xtx_sqlscan *sc)
{
    int i;
    if (!sc) return;
    scan_clear_plan(sc);
    for (i = 0; i < sc->ni; i++) { free(sc->U[i]); free(sc->e[i]); }
    free(sc->U); free(sc->nU); free(sc->e); free(sc->role); free(sc->ra); free(sc->rb);
    free_strs(sc->by, sc->nby);
    free(sc->cells); free(sc->base);
    free(sc);
}

int xtx_sqlscan_add(xtx_sqlscan *sc, int nU, const int *U, const char *expr, int agg)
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
    if (agg) sb_printf(&b, "COALESCE(SUM(%s), 0)", expr); else sb_puts(&b, expr);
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

/* A trial must stay within the cap and save at least one row. */
double xtx_core_scan_limit(double n, double cap)
{
    return n > 1 ? fmin(cap, n - 1) : cap;
}

typedef struct { const char *s; int i; } strpos;
static int cmp_strpos(const void *a, const void *b)
{
    const strpos *x = (const strpos *) a, *y = (const strpos *) b;
    int c = strcmp(x->s, y->s);
    return c ? c : (x->i > y->i) - (x->i < y->i);
}

/* A first-use expression number for each item. */
static int scan_exprs(const xtx_sqlscan *sc, int *indices)
{
    strpos *order = malloc((size_t) sc->ni * sizeof *order);
    int i, first = 0, n = 0;
    if (!order) return -1;
    for (i = 0; i < sc->ni; i++) { order[i].s = sc->e[i]; order[i].i = i; }
    qsort(order, (size_t) sc->ni, sizeof *order, cmp_strpos);
    for (i = 0; i < sc->ni; i++) {
        if (!i || strcmp(order[i].s, order[i - 1].s) != 0) first = order[i].i;
        indices[order[i].i] = first;
    }
    free(order);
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
    return sc->prune_sets && !sc->nby && sc->limit < 0 && nsets > 1 && nsets <= 32 &&
        slots >= 512 && 4.0 * ni <= slots;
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
    {
	int tot = 0;
	for (s = 0; s < nsets; s++) tot += nset[s];
	keys = (int *) malloc((size_t) (tot > 0 ? tot : 1) * sizeof(int));
	if (keys) {
	    int m = 0;
	    for (s = 0; s < nsets; s++) for (k = 0; k < nset[s]; k++) keys[m++] = sets[s][k];
	    qsort(keys, (size_t) m, sizeof(int), cmp_int);
	    for (k = 0; k < m; k++) if (k == 0 || keys[k] != keys[nkeys - 1]) keys[nkeys++] = keys[k];
	}
    }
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
		if (!s || !absent) sb_printf(&b, "%s__xtx_c%d, ", absent ? "NULL AS " : "", keys[k]);
	    }
	    sb_printf(&b, "%d AS __xtx_gs", out->mask[s]);
	    /* Reuse the cleared expression map to mark columns this set owns. */
	    for (a = 0; a < ni; a++)
		if (sc->iowner[items[a]] == s + 1) local[sc->icol[items[a]]] = s + 1;
	    for (k = 1; k <= nge; k++) {
		int used = local[k] == s + 1;
		if (!s || used) sb_printf(&b, ", %s AS __xtx_m%d", used ? ge[k - 1] : "NULL", k);
	    }
	    sb_puts(&b, " FROM b GROUP BY ALL");
	}
	memset(local + 1, 0, (size_t) nge * sizeof(int));
    } else {
	/* the select list: the split columns, the keys, GROUPING(), the sums */
	sbuf sel;
	int any = 0;
	sb_init(&sel);
	for (k = 0; k < sc->nby; k++) { if (any++) sb_puts(&sel, ", "); sb_puts(&sel, sc->by[k]); }
	for (k = 0; k < nkeys; k++) { if (any++) sb_puts(&sel, ", "); sb_printf(&sel, "__xtx_c%d", keys[k]); }
	if (nsets > 1) {
	    if (any++) sb_puts(&sel, ", ");
	    sb_puts(&sel, "CAST(GROUPING(");
	    for (k = 0; k < nkeys; k++) { if (k) sb_puts(&sel, ", "); sb_printf(&sel, "__xtx_c%d", keys[k]); }
	    sb_puts(&sel, ") AS INTEGER) AS __xtx_gs");
	    sb_puts(&grp, " GROUP BY GROUPING SETS (");
	    for (s = 0; s < nsets; s++) {
		int first = 1;
		if (s) sb_puts(&grp, ", ");
		sb_puts(&grp, "(");
		for (k = 0; k < sc->nby; k++) { if (!first) sb_puts(&grp, ", "); first = 0; sb_puts(&grp, sc->by[k]); }
		for (k = 0; k < nset[s]; k++) { if (!first) sb_puts(&grp, ", "); first = 0; sb_printf(&grp, "__xtx_c%d", sets[s][k]); }
		sb_puts(&grp, ")");
	    }
	    sb_puts(&grp, ")");
	} else if (nkc > 0) {
	    sb_puts(&grp, " GROUP BY ALL");
	}
	for (k = 0; k < nge; k++) {
	    if (any++) sb_puts(&sel, ", ");
	    sb_printf(&sel, "%s AS __xtx_m%d", ge[k], k + 1);
	}
	if (sel.bad) { sb_free(&sel); goto done; }
	if (nkc > 0 && sc->limit >= 0) {
	    double lim = xtx_core_scan_limit(sc->n, sc->limit);
	    sb_printf(&b, "WITH b AS (%s), c AS MATERIALIZED (SELECT %s FROM b%s LIMIT %.0f) SELECT * FROM c WHERE (SELECT COUNT(*) FROM c) <= %.0f",
		      sc->base, sel.p, grp.p ? grp.p : "", lim + 1, lim);
	} else {
	    sb_printf(&b, "WITH b AS (%s) SELECT %s FROM b%s", sc->base, sel.p, grp.p ? grp.p : "");
	}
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
    int **sets = NULL, *nset = NULL, *top = NULL, *all = NULL, *items = NULL, *taken = NULL;
    int **tops = NULL, *ntops = NULL;
    double ctop = 0;
    int *idx = NULL, *local = NULL;
    if (sc->planned) return sc->nst;
    scan_clear_plan(sc);
    if (sc->ni == 0) { sc->planned = 1; return 0; }
    sc->istmt = (int *) calloc((size_t) sc->ni, sizeof(int));
    sc->icol = (int *) calloc((size_t) sc->ni, sizeof(int));
    sc->iowner = (int *) calloc((size_t) sc->ni, sizeof(int));
    sets = (int **) malloc((size_t) sc->ni * sizeof(int *));
    nset = (int *) malloc((size_t) sc->ni * sizeof(int));
    top = (int *) malloc((size_t) sc->ni * sizeof(int));
    items = (int *) malloc((size_t) sc->ni * sizeof(int));
    taken = (int *) calloc((size_t) sc->ni, sizeof(int));
    tops = (int **) malloc((size_t) sc->ni * sizeof(int *));
    ntops = (int *) malloc((size_t) sc->ni * sizeof(int));
    sc->st = (sqlstmt *) calloc((size_t) sc->ni, sizeof(sqlstmt));
    {
	int tot = 0;
	for (i = 0; i < sc->ni; i++) tot += sc->nU[i];
	all = (int *) malloc((size_t) (tot > 0 ? tot : 1) * sizeof(int));
	if (all) {
	    int m = 0;
	    for (i = 0; i < sc->ni; i++) for (k = 0; k < sc->nU[i]; k++) all[m++] = sc->U[i][k];
	    qsort(all, (size_t) m, sizeof(int), cmp_int);
	    for (k = 0; k < m; k++) if (k == 0 || all[k] != all[nall - 1]) all[nall++] = all[k];
	}
    }
    if (!sc->istmt || !sc->icol || !sc->iowner || !sets || !nset || !top || !items || !taken || !tops || !ntops ||
	!sc->st || !all)
	goto done;
    /* the distinct sets of the items, in order of first use */
    for (i = 0; i < sc->ni; i++) {
	for (j = 0; j < nsets; j++)
	    if (nset[j] == sc->nU[i] && memcmp(sets[j], sc->U[i], (size_t) nset[j] * sizeof(int)) == 0) break;
	if (j == nsets) { sets[nsets] = sc->U[i]; nset[nsets++] = sc->nU[i]; }
    }
    /* the largest: those not within a larger one */
    for (j = 0; j < nsets; j++) {
	int inside = 0;
	for (k = 0; k < nsets; k++)
	    if (nset[k] > nset[j] && within(nset[j], sets[j], nset[k], sets[k])) { inside = 1; break; }
	if (!inside) top[ntop++] = j;
    }
    for (j = 0; j < ntop; j++) { tops[j] = sets[top[j]]; ntops[j] = nset[top[j]]; ctop += cells_of(sc, ntops[j], tops[j]); }
    /* one set of all the factors, when that has no more cells than those sets together */
    if (ntop > 1 && cells_of(sc, nall, all) <= ctop) {
	tops[0] = all; ntops[0] = nall; ntop = 1; ctop = cells_of(sc, nall, all);
    }
    idx = malloc((size_t) sc->ni * sizeof(int));
    if (!idx || (nue = scan_exprs(sc, idx)) < 0) goto done;
    local = calloc((size_t) nue + 1, sizeof(int));
    if (!local) goto done;
    /* (a trial with a limit has one set; GROUPING() is read as an integer) */
    if (ctop * (double) nue <= (sc->nby ? 256.0 : XTX_TABLE_CAP) && nall <= 30 && (sc->limit < 0 || ntop == 1)
        && nue <= sc->max_columns - sc->nby - nall - (ntop > 1)) {
	for (i = 0; i < sc->ni; i++) { items[i] = i; sc->istmt[i] = 0; }
	if (!make_statement(sc, &sc->st[0], sc->ni, items, ntop, (const int *const *) tops, ntops, idx, local)) goto done;
	sc->nst = 1;
    } else {
	/* each distinct set by itself, one statement each */
	for (i = 0; i < sc->ni; i++) {
	    int m = 0;
	    if (taken[i]) continue;
	    for (j = i; j < sc->ni; j++)
		if (!taken[j] && sc->nU[j] == sc->nU[i] && memcmp(sc->U[j], sc->U[i], (size_t) sc->nU[i] * sizeof(int)) == 0) {
		    taken[j] = 1; items[m++] = j;
		}
	    /* A single set (even the empty set of a dense Gram) can be
	       wider than the backend permits. Keep item order within it. */
	    for (int start = 0; start < m;) {
		const int *one = sc->U[i];
		int none = sc->nU[i], room = sc->max_columns - sc->nby - none, end = start;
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
    free(idx); free(local); free(sets); free(nset); free(top); free(items); free(taken); free(tops); free(ntops); free(all);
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
/* The cells of a compressed scan: the factors of the parts that have columns, sorted, and their numeric columns
   in order of first use.  Returns 0, or -1 when memory runs out. */
int xtx_sql_cells(const xtx_sql *gc, int *nS, const int **S, int *nby, const char *const **by)
{
    xtx_sql *g = (xtx_sql *) gc;    /* (a cache) */
    if (!g->cells_done) {
	int t, k, j, tot = 0, nb = 0;
	for (t = 0; t < g->npart; t++) if (g->part[t].ncols > 0) tot += g->part[t].nS + g->part[t].nM;
	g->cS = (int *) malloc((size_t) (tot > 0 ? tot : 1) * sizeof(int));
	g->cby = (char **) calloc((size_t) (tot > 0 ? tot : 1), sizeof(char *));
	if (!g->cS || !g->cby) return -1;
	for (t = 0; t < g->npart; t++) {
	    const sqlpart *p = &g->part[t];
	    if (p->ncols <= 0) continue;
	    for (k = 0; k < p->nS; k++) g->cS[g->ncS++] = p->S[k];
	    for (k = 0; k < p->nM; k++) {
		for (j = 0; j < nb && strcmp(g->cby[j], p->M[k]) != 0; j++) ;
		if (j == nb) {
		    if (!(g->cby[nb] = dupstr(p->M[k]))) return -1;
		    g->ncby = ++nb;
		}
	    }
	}
	qsort(g->cS, (size_t) g->ncS, sizeof(int), cmp_int);
	for (k = 0, j = 0; k < g->ncS; k++) if (k == 0 || g->cS[k] != g->cS[j - 1]) g->cS[j++] = g->cS[k];
	g->ncS = j;
	g->ncby = nb;
	g->cells_done = 1;
    }
    *nS = g->ncS; *S = g->cS; *nby = g->ncby; *by = (const char *const *) g->cby;
    return 0;
}

static xtx_sqlscan *scan_for(const xtx_sql *g, const char *base, int nby, const char *const *by, double limit)
{
    int *cells = (int *) malloc((size_t) (g->nvar > 0 ? g->nvar : 1) * sizeof(int));
    xtx_sqlscan *sc;
    int j;
    if (!cells) return NULL;
    for (j = 0; j < g->nvar; j++) cells[j] = g->var[j].nlevels > 1 ? g->var[j].nlevels : 1;
    sc = xtx_sqlscan_new(base, g->nvar, cells, nby, by, limit, g->n);
    free(cells);
    return sc;
}

/* An item of the scan with the role the client reads it by.  `expr` is the caller's (scratch). */
static int add_role(xtx_sqlscan *sc, int nU, const int *U, const char *expr, int agg, int role, int a, int b)
{
    int id = expr ? xtx_sqlscan_add(sc, nU, U, expr, agg) : 0;
    if (id) { sc->role[id - 1] = role; sc->ra[id - 1] = a; sc->rb[id - 1] = b; }
    return id;
}
#define ADD(nU, U, expr, role, a, b) do { if (!add_role(sc, nU, U, expr, 1, role, a, b)) goto fail; } while (0)
/* (the largest absolute value of expr in the cell: the host checks that no row's product overflows, which the
   cell's sum can hide, e.g. opposite infinities that the rows give and the cell's sum does not) */
#define ADDMAX(nU, U, expr, role, a, b) do {						\
	sbuf mb_; char *me_;								\
	sb_init(&mb_); sb_printf(&mb_, "MAX(abs(%s))", expr);				\
	if (!(me_ = sb_take(&mb_)) || !add_role(sc, nU, U, me_, 0, role, a, b)) goto fail;	\
    } while (0)

/* Fixed binary shifts keep the product w a b in range. The caller has
   already handled normal a*b. Round once at the final subnormal boundary. */
static void weighted_pair_tail(sbuf *s, const char *a, const char *b, const char *w)
{
    if (!strcmp(a, b)) {
        /* Tiny square: |a| <= 2^-511, so w*a cannot overflow. If w*a
           underflows the final product is already below half a subnormal.
           Huge square: |a| >= 2^512, so w*a cannot underflow. */
        sb_printf(s, " WHEN abs(%s) < 1 THEN (%s * %s) * (%s * pow(2, 128)) * pow(2, -128)"
                     " ELSE (%s * %s) * %s END", a, w, a, a, w, a, a);
        return;
    }
    sb_printf(s, " WHEN %s = 0 OR %s = 0 OR NOT (isfinite(%s) AND isfinite(%s)) THEN %s * %s * %s",
              a, b, a, b, a, b, w);
    /* Tiny a*b: nonzero binary64 inputs have magnitude >= 2^-1074,
       so neither exceeds 2^52. Scale the result up by 2^128 until the
       last multiply. For large weights shift some of w into b to avoid
       overflowing w*a. Otherwise even the smallest w*a relevant to a
       nonzero result becomes normal (2^(-1075-52+128) > DBL_MIN). */
    sb_printf(s, " WHEN isfinite(%s * %s) THEN CASE WHEN abs(%s) > pow(2, 256)"
                 " THEN (%s * pow(2, -128) * %s) * (%s * pow(2, 256)) * pow(2, -128)"
                 " ELSE (%s * pow(2, 128) * %s) * %s * pow(2, -128) END",
              a, b, w, w, a, b, w, a, b);
    /* Overflow of a*b implies both magnitudes exceed one. Only tiny
       weights can underflow w*a. Shift 128 bits from b to w there. */
    sb_printf(s, " WHEN abs(%s) < pow(2, -128) THEN (%s * pow(2, 128) * %s) * (%s * pow(2, -128))"
                 " ELSE (%s * %s) * %s END", w, w, a, b, w, a, b);
}

/* As the core's moments (xtx_core_moments()), over at most two operands: the columns of the design, the first nM1
   columns M the numeric factors of one and the others those of another (a column of two factors or more is their
   product, as in memory, in parentheses), sorted, then each y.  With a b their product: a b w where it is normal,
   else (it overflows or underflows) see weighted_pair_tail(). */
char *xtx_sql_wprod(int nM, const char *const *M, int nM1, int nY, const char *const *y, const char *w)
{
    sbuf b;
    const char **f;
    char *p;
    int i, g, nf = 0;
    if (nM1 < 0 || nM1 > nM) nM1 = nM;
    /* A single term or two simple factors need no operand buffers. */
    if (!w && (!nM1 || nM1 == nM || nM <= 2)) return xtx_sql_prod(nM, M, nY, y, 0);
    f = (const char **) xtx_alloc((size_t) nY + 2, sizeof(char *));
    for (g = 0; g < 2; g++) {
	int a = g ? nM1 : 0, n = g ? nM - nM1 : nM1;
	char *q;
	if (n <= 0) continue;
	if (n == 1) { f[nf++] = M[a]; continue; }
	if (!(q = xtx_sql_prod(n, M + a, 0, NULL, 0))) return NULL;
	sb_init(&b);
	sb_printf(&b, "(%s)", q);
	if (!(f[nf++] = sb_take(&b))) return NULL;
    }
    /* Squaring x:z must evaluate (x*z)*(x*z), even without weights. */
    if (!w) return xtx_sql_prod(nf, f, nY, y, 0);
    if (nf == 2) qsort(f, 2, sizeof(char *), cmp_bytes);
    for (i = 0; i < nY; i++) f[nf++] = y[i];
    if (nf < 2) {
	const char **yw;
	if (!strcmp(w, "__xtx_w")) return xtx_sql_prod(nM, M, nY, y, 1);
	yw = (const char **) xtx_alloc((size_t) nY + 1, sizeof(char *));
	for (i = 0; i < nY; i++) yw[i] = y[i];
	yw[nY] = w;
	return xtx_sql_prod(nM, M, nY + 1, yw, 0);
    }
    sb_init(&b);
    for (i = 0; i < nf; i++) sb_printf(&b, "%s%s", i ? " * " : "", f[i]);
    if (!(p = sb_take(&b))) return NULL;
    /* (the usual case first: a normal product, times w) */
    sb_printf(&b, "CASE WHEN isfinite(%s) AND abs(%s) >= CAST('%.17g' AS DOUBLE) THEN %s * %s",
	      p, p, DBL_MIN, p, w);
    weighted_pair_tail(&b, f[0], f[1], w);
    return sb_take(&b);
}

/* A pair of bounded columns has a normal product or an exact zero.
   Keep the general scaling path for interactions and unknown ranges. */
static int bounded_column(const xtx_sql *g, const char *name)
{
    int j, n;
    const sqlvar *v;
    if (sscanf(name, "__xtx_v%d%n", &j, &n) != 1 || name[n] || j < 1 || j > g->nvar) return 0;
    v = &g->var[j - 1];
    return v->kind == XTX_SQL_NUMERIC && v->nsql == 1 && v->coltype == XTX_SQL_COL_BOUNDED;
}

/* Multiply each design column by its own row scale before multiplying the
   two columns. Squaring the scale first can lose a finite scaled product. */
static char *scaled_column(int n, const char *const *M, const char *scale)
{
    sbuf b;
    char *x = xtx_sql_prod(n, M, 0, NULL, 0);
    if (!x) return NULL;
    sb_init(&b);
    sb_printf(&b, "(%s * %s)", x, scale);
    return sb_take(&b);
}

static char *gram_product(const xtx_sql *g, int nM, const char *const *M, int nM1, int hasw, const char *right)
{
    if (right) {
        const char *cols[2];
        cols[0] = scaled_column(nM1, M, "__xtx_left");
        cols[1] = scaled_column(nM - nM1, M + nM1, right);
        if (!cols[0] || !cols[1]) return NULL;
        return xtx_sql_wprod(2, cols, 1, 0, NULL, hasw ? "__xtx_w" : NULL);
    }
    if (hasw && nM == 2 && nM1 == 1 && bounded_column(g, M[0]) && bounded_column(g, M[1]))
        return xtx_sql_prod(nM, M, 0, NULL, 1);
    return xtx_sql_wprod(nM, M, nM1, 0, NULL, hasw ? "__xtx_w" : NULL);
}

/* The sum of a product with response y: the weights, or with response weights `wy` those only. */
static char *yprod(int nM, const char *const *M, const char *y, int hasw, int haswy)
{
    return xtx_sql_wprod(nM, M, nM, 1, &y, haswy ? "__xtx_wy" : hasw ? "__xtx_w" : NULL);
}

/* A subnormal or zero intermediate may be amplified by a later design
   column. Signal an unsafe compression trial through its existing bound. */
static char *product_bound(const char *x, const char *w)
{
    sbuf b;
    sb_init(&b);
    sb_printf(&b, "CASE WHEN abs(%s * %s) < CAST('%.17g' AS DOUBLE) AND %s <> 0 AND %s <> 0 "
              "THEN CAST('Infinity' AS DOUBLE) ELSE %s * %s END", x, w, DBL_MIN, x, w, x, w);
    return sb_take(&b);
}

static xtx_sqlscan *moments_scan(const xtx_sql *g, const xtx_sql_moments_req *q, const int *bad)
{
    xtx_sqlscan *sc = NULL;
    const char **names = NULL, **exprs = NULL;
    const char *const *cby = NULL;
    char **ye = NULL;
    const int *S0 = NULL;
    int nS0 = 0, nby = 0, nx = 0, K = q->nys, hasw = q->w != NULL, hasy = q->wy != NULL;
    int compressed = q->cap >= 0 && !q->diagonal, k, l, s, t, *live = NULL, nlive = 0, i, j;
    int scaled = q->left && q->right;
    /* One alias for equal scales so the two orders of a product share
       one aggregate, e.g. x:f and x paired with the intercept. */
    const char *right = scaled ? (strcmp(q->left, q->right) ? "__xtx_right" : "__xtx_left") : NULL;
    const char *wf = hasw ? " * __xtx_w" : "";
    void *mark = xtx_mark();
    live = (int *) malloc((size_t) (g->npart > 0 ? g->npart : 1) * sizeof(int));
    names = (const char **) malloc((size_t) (K + 4) * sizeof(char *));
    exprs = (const char **) malloc((size_t) (K + 4) * sizeof(char *));
    ye = (char **) calloc((size_t) (K > 0 ? K : 1), sizeof(char *));
    if (!live || !names || !exprs || !ye) goto fail;
    for (t = 0; t < g->npart; t++) if (g->part[t].ncols > 0 && !(bad && bad[t])) live[nlive++] = t;
    if (compressed && xtx_sql_cells(g, &nS0, &S0, &nby, &cby) < 0) goto fail;
    for (k = 0; k < K; k++) {
	char nm[32];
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
	char *base = xtx_sql_base(g, nx, names, exprs, NULL);
	if (!base) goto fail;
	sc = scan_for(g, base, nby, cby, compressed ? q->cap : -1.0);
	if (!sc) goto fail;
    }
    /* (compressed, every sum is within the cells S0; else those of the whole table) */
    {
	char buf[256];
	ADD(nS0, S0, "1", XTX_SQL_ROLE_N, 0, 0);
        if (scaled && compressed) snprintf(buf, sizeof buf, "__xtx_left * %s%s", right, wf);
        else snprintf(buf, sizeof buf, "%s%s", scaled && !hasw ? "1" : "CAST(1 AS DOUBLE)", wf);
	ADD(nS0, S0, buf, XTX_SQL_ROLE_SW, 0, 0);
        if (scaled) {
            snprintf(buf, sizeof buf, "CASE WHEN __xtx_left IS NULL OR isnan(__xtx_left)%s%s THEN 1 ELSE 0 END",
                     strcmp(q->left, q->right) ? " OR __xtx_right IS NULL OR isnan(__xtx_right)" : "",
                     hasw ? " OR __xtx_w IS NULL OR isnan(__xtx_w)" : "");
            ADD(nS0, S0, buf, XTX_SQL_ROLE_NAW, 0, 0);
        } else if (hasw) ADD(nS0, S0, xtx_sql_missing("__xtx_w"), XTX_SQL_ROLE_NAW, 0, 0);
	for (k = 0; k < K; k++) ADD(nS0, S0, xtx_sql_missing(ye[k]), XTX_SQL_ROLE_NAY, k + 1, 0);
	if (q->sum_y && K) ADD(nS0, S0, yprod(0, NULL, ye[0], hasw, hasy), XTX_SQL_ROLE_SY, 0, 0);
	if (compressed) {
	    /* the cells' sums of the weighted responses */
	    for (k = 0; k < K; k++) ADD(nS0, S0, yprod(0, NULL, ye[k], hasw, hasy), XTX_SQL_ROLE_CY, k + 1, 0);
            if (scaled) {
                const char *bound = product_bound("__xtx_left", right);
                if (!bound) goto fail;
                if (hasw) bound = product_bound(bound, "__xtx_w");
                if (!bound) goto fail;
                ADDMAX(nS0, S0, bound, XTX_SQL_ROLE_MAXW, 0, 0);
            } else if (hasw) ADDMAX(nS0, S0, "__xtx_w", XTX_SQL_ROLE_MAXW, 0, 0);
            for (k = 0; k < K; k++) {
                const char *bound = (hasw || hasy) ? product_bound(ye[k], hasy ? "__xtx_wy" : "__xtx_w") : ye[k];
                if (!bound) goto fail;
                ADDMAX(nS0, S0, bound, XTX_SQL_ROLE_MAXCY, k + 1, 0);
            }
	} else {
	    if (q->gram)
		for (i = 0; i < nlive; i++)
		    for (j = q->diagonal ? i : 0; j <= i; j++) {
			const sqlpart *ps = &g->part[live[j]], *pt = &g->part[live[i]];
			int nU = ps->nS + pt->nS, nM = ps->nM + pt->nM;
			int *U = (int *) malloc((size_t) (nU > 0 ? nU : 1) * sizeof(int));
			const char **M = (const char **) malloc((size_t) (nM > 0 ? nM : 1) * sizeof(char *));
			int ok = U && M;
			if (ok) {
			    for (s = 0; s < ps->nS; s++) U[s] = ps->S[s];
			    for (s = 0; s < pt->nS; s++) U[ps->nS + s] = pt->S[s];
			    for (s = 0; s < ps->nM; s++) M[s] = ps->M[s];
			    for (s = 0; s < pt->nM; s++) M[ps->nM + s] = pt->M[s];
			    ok = add_role(sc, nU, U, gram_product(g, nM, M, ps->nM, hasw, right), 1,
                                          q->diagonal ? XTX_SQL_ROLE_TERM : XTX_SQL_ROLE_GRAM,
                                          live[j] + 1, q->diagonal ? 0 : live[i] + 1);
			}
			free(U); free(M);
			if (!ok) goto fail;
		    }
	    if (q->transpose) for (i = 0; i < nlive; i++)
		for (k = 0; k < K; k++) {
		    const sqlpart *pt = &g->part[live[i]];
		    ADD(pt->nS, pt->S, yprod(pt->nM, (const char *const *) pt->M, ye[k], hasw, hasy), XTX_SQL_ROLE_XTY, live[i] + 1, k + 1);
		}
	}
	if (q->response_gram) {
	    for (k = 0; k < K; k++)
		for (l = 0; l <= k; l++) {
		    const char *yy[2];
		    yy[0] = ye[l]; yy[1] = ye[k];
		    ADD(nS0, S0, xtx_sql_wprod(0, NULL, 0, 2, yy, hasw ? "__xtx_w" : NULL), XTX_SQL_ROLE_YTY, k + 1, l + 1);
		}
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

xtx_sqlscan *xtx_sql_colsums_scan(const xtx_sql *g, const char *group, const char *w, double cap)
{
    xtx_sql_colsums_req q = {0};
    q.group = group;
    q.w = w;
    q.cap = cap;
    return xtx_sql_colsums_scan_ex(g, &q);
}

/* ---- h7xr: predictions ---- */

/* Largest table of codes or values written inline in SQL (else joined). */
#define PRED_MAX_INLINE 65536

typedef struct { int set, nlev, is_enum, ndict; const char *const *lev, *const *dict; } predvar;
typedef struct { int set, Lt; const int *L; const double *C; const int *map; const int *cols; } predpart;

struct xtx_sqlpred {
    const xtx_sql *g;
    int select;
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

int xtx_sqlpred_part(xtx_sqlpred *q, int t, int Lt, const int *L, const double *C, const int *cols)
{
    predpart *p;
    if (t < 1 || t > q->g->npart) return 0;
    p = &q->pt[t - 1];
    p->set = 1; p->Lt = Lt; p->L = L; p->C = C; p->map = NULL; p->cols = cols;
    return 1;
}

int xtx_sqlpred_part_map(xtx_sqlpred *q, int t, int Lt, const int *L, const int *map, const int *cols)
{
    if (!xtx_sqlpred_part(q, t, Lt, L, NULL, cols)) return 0;
    q->pt[t - 1].map = map;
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
    key_into(&b, c->g, &c->g->var[j - 1]);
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
    } else if (pv->is_enum && pv->dict && pv->ndict <= PRED_MAX_INLINE) {
	if (pred_same_levels(pv)) {
	    sb_printf(&b, "(enum_code(%s) + 1)", ref);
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

/* A numeric constant, exactly (the string is parsed with correct rounding). */
static void pred_double(sbuf *b, double x)
{
    if (isnan(x)) sb_puts(b, "CAST('NaN' AS DOUBLE)");
    else if (x == INFINITY) sb_puts(b, "CAST('Infinity' AS DOUBLE)");
    else if (x == -INFINITY) sb_puts(b, "CAST('-Infinity' AS DOUBLE)");
    else sb_printf(b, "CAST('%.17g' AS DOUBLE)", x);
}

/* A text constant: single quotes, doubled inside. */
static void pred_string(sbuf *b, const char *s)
{
    sb_add(b, "'", 1);
    for (; *s; s++) {
	if (*s == '\'') sb_add(b, "''", 2);
	else sb_add(b, s, 1);
    }
    sb_add(b, "'", 1);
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
    sb_printf(b, "CAST(%s AS VARCHAR) = ", pred_key(c, j));
    pred_string(b, pv->lev[l - 1]);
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

int xtx_sqlpred_build(xtx_sqlpred *q, int K, int p, const double *B)
{
    const xtx_sql *g = q->g;
    predctx c;
    predtab *tabs = NULL;
    int ntabs = 0, t, j, i, rc = 0, nv = g->nvar;
    sbuf joins;
    pred_clear(q);
    memset(&c, 0, sizeof c);
    c.q = q; c.g = g;
    c.key = (char **) calloc((size_t) (nv + 1), sizeof(char *));
    c.code = (char **) calloc((size_t) (nv + 1), sizeof(char *));
    c.cstate = (char *) calloc((size_t) (nv + 1), 1);
    c.pred = (sbuf *) calloc((size_t) (K > 0 ? K : 1), sizeof(sbuf));
    c.cnt = (int *) calloc((size_t) (K > 0 ? K : 1), sizeof(int));
    tabs = (predtab *) calloc((size_t) (g->npart + 1), sizeof *tabs);
    sb_init(&joins);
    if (!c.key || !c.code || !c.cstate || !c.pred || !c.cnt || !tabs) { rc = -1; goto done; }
    for (j = 0; j < K; j++) sb_init(&c.pred[j]);

    for (t = 0; t < g->npart && !rc; t++) {
	const sqlpart *P = &g->part[t];
	const predpart *T = &q->pt[t];
	double *V = NULL;
	int *used = NULL, *nz = NULL, *rest = NULL, nused = 0, nrest = 0;
	size_t *nzrow = NULL;
	size_t Lt;
	sbuf N;
	const char **ms = NULL;
	sb_init(&N);
	if (P->ncols <= 0) continue;
	if (!T->set || T->Lt < 1) { rc = -2; break; }
	Lt = (size_t) T->Lt;
	/* V = C_t B_t: the values of the term at each combined level, per column of B (as the product C %*% B[cols, ]) */
	V = (double *) calloc(Lt * (size_t) (K > 0 ? K : 1), sizeof(double));
	used = (int *) malloc(sizeof(int) * (size_t) (K > 0 ? K : 1));
	nz = (int *) calloc((size_t) (K > 0 ? K : 1), sizeof(int));
	rest = (int *) malloc(sizeof(int) * (size_t) (K > 0 ? K : 1));
	ms = (const char **) malloc(sizeof(char *) * (size_t) (P->nM + 1));
	nzrow = (size_t *) malloc(sizeof(size_t) * Lt);
	if (!V || !used || !nz || !rest || !ms || !nzrow) { rc = -1; goto term_done; }
	if (T->map) {
	    /* an index map: one column per level at most, so each V[a] gets one term, as from the matrix */
	    size_t a;
	    for (i = 0; i < P->ncols; i++)
		if (T->cols[i] - 1 < 0 || T->cols[i] - 1 >= p) { rc = -2; goto term_done; }
	    for (a = 0; a < Lt; a++) {
		int c = T->map[a], row;
		if (c < 0) continue;
		if (c >= P->ncols) { rc = -2; goto term_done; }
		row = T->cols[c] - 1;
		for (j = 0; j < K; j++) {
		    double bc = B[(size_t) row + (size_t) p * (size_t) j];
		    if (bc == 0) continue;
		    V[(size_t) j * Lt + a] += bc * 1.0;
		}
	    }
	}
	for (i = 0; i < P->ncols && !T->map; i++) {
	    int row = T->cols[i] - 1;
	    const double *Ci = T->C + (size_t) i * Lt;
	    size_t a, m = 0;
	    if (row < 0 || row >= p) { rc = -2; goto term_done; }
	    /* (a zero of C or B adds nothing: the contrasts are mostly zeros, the selections of columns too) */
	    for (a = 0; a < Lt; a++) if (Ci[a] != 0) nzrow[m++] = a;
	    if (!m) continue;
	    for (j = 0; j < K; j++) {
		double bc = B[(size_t) row + (size_t) p * (size_t) j];
		double *Vj = V + (size_t) j * Lt;
		size_t k;
		if (bc == 0) continue;
		for (k = 0; k < m; k++) Vj[nzrow[k]] += bc * Ci[nzrow[k]];
	    }
	}
	/* N_t: the product of the numeric columns, sorted by bytes, each followed by " * " */
	for (i = 0; i < P->nM; i++) ms[i] = P->M[i];
	if (P->nM == 2) qsort(ms, 2, sizeof(char *), cmp_bytes);
	for (i = 0; i < P->nM; i++) {
	    if (!pred_numeric(g, ms[i], &N)) { rc = -2; goto term_done; }
	    sb_puts(&N, " * ");
	}
	if (N.bad) { rc = -1; goto term_done; }
	/* the columns of B this term enters: all of them for a product */
	for (j = 0; j < K; j++) {
	    size_t a;
	    for (a = 0; a < Lt; a++) if (V[(size_t) j * Lt + a] != 0) nz[j]++;
	    if (!q->select || nz[j] > 0) used[nused++] = j;
	}
	if (!nused) goto term_done;
	if (T->Lt == 1) {
	    for (i = 0; i < nused; i++) {
		sbuf *o;
		j = used[i];
		o = &c.pred[j];
		pred_piece(&c, j);
		if (q->select && N.n > 0 && V[j] == 1) sb_add(o, N.p, N.n - 3);
		else { if (N.n) sb_add(o, N.p, N.n); pred_double(o, V[j]); }
	    }
	    goto term_done;
	}
	/* Sparse columns (few levels have a value, the others zero: the dummies of selected columns, sum-to-zero
	   contrasts): a test of each such level, instead of a list or a joined table of all of them per column (20 MB
	   of SQL and 50x the time for the dummies of 1,000 levels).  Per row and column, a list or a join costs about
	   0.03 ns per level, a test about 0.06-0.08 ns per factor tested (DuckDB 1.x, 1e6 rows): tests while they are
	   at most half the levels. */
	for (i = 0; i < nused; i++) {
	    int hot;
	    j = used[i];
	    hot = nz[j] > 0 && (nz[j] == 1 || 2.0 * nz[j] * P->nS <= (double) T->Lt);
	    if (hot) {
		const double *Vj = V + (size_t) j * Lt;
		size_t a;
		int first = 1;
		pred_piece(&c, j);
		if (N.n) sb_add(&c.pred[j], N.p, N.n);
		if (nz[j] > 1) sb_puts(&c.pred[j], "(");
		for (a = 0; a < Lt; a++) {
		    int s;
		    if (Vj[a] == 0) continue;
		    if (!first) sb_puts(&c.pred[j], " + ");
		    first = 0;
		    if (Vj[a] != 1) { pred_double(&c.pred[j], Vj[a]); sb_puts(&c.pred[j], " * "); }
		    for (s = 0; s < P->nS; s++) {
			int level = (int) ((a / pred_stride(P, T, s)) % (size_t) T->L[s]) + 1;
			if (s) sb_puts(&c.pred[j], " * ");
			sb_puts(&c.pred[j], "CAST(");
			if (!pred_level_test(&c, &c.pred[j], P->S[s], level)) { rc = -2; goto term_done; }
			sb_puts(&c.pred[j], " AS DOUBLE)");
		    }
		}
		if (nz[j] > 1) sb_puts(&c.pred[j], ")");
	    } else {
		rest[nrest++] = j;
	    }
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
		    const double *Vj = V + (size_t) rest[i] * Lt;
		    size_t a;
		    sbuf *o = &c.pred[rest[i]];
		    pred_piece(&c, rest[i]);
		    if (N.n) sb_add(o, N.p, N.n);
		    sb_puts(o, "list_extract([");
		    for (a = 0; a < Lt; a++) { if (a) sb_puts(o, ", "); pred_double(o, Vj[a]); }
		    sb_printf(o, "], %s + 1)", lev.p ? lev.p : "");
		}
		if (lev.bad) rc = -1;
		sb_free(&lev);
	    } else {
		/* a joined table per set of the factors (the same one for the terms that share them) */
		int ti, same = 0;
		predtab *tb = NULL;
		for (ti = 0; ti < ntabs && !same; ti++) {
		    if (tabs[ti].nS != P->nS) continue;
		    same = 1;
		    for (i = 0; i < P->nS; i++) if (tabs[ti].S[i] != P->S[i]) same = 0;
		    if (same) tb = &tabs[ti];
		}
		if (!tb) {
		    tb = &tabs[ntabs++];
		    tb->nS = P->nS; tb->S = P->S; tb->L = T->L; tb->Lt = T->Lt;
		}
		for (i = 0; i < nrest; i++) {
		    double *col;
		    sbuf *o = &c.pred[rest[i]];
		    if (tb->nvals == tb->cap) {
			int cap = tb->cap ? 2 * tb->cap : 8;
			double **nv2 = (double **) realloc(tb->vals, (size_t) cap * sizeof(double *));
			if (!nv2) { rc = -1; break; }
			tb->vals = nv2; tb->cap = cap;
		    }
		    col = (double *) malloc(Lt * sizeof(double));
		    if (!col) { rc = -1; break; }
		    memcpy(col, V + (size_t) rest[i] * Lt, Lt * sizeof(double));
		    tb->vals[tb->nvals++] = col;
		    pred_piece(&c, rest[i]);
		    if (N.n) sb_add(o, N.p, N.n);
		    sb_printf(o, "xtx_p%d.v%d", (int) (tb - tabs) + 1, tb->nvals);
		}
	    }
	}
    term_done:
	free(V); free(used); free(nz); free(rest); free((void *) ms); free(nzrow);
	if (N.bad && !rc) rc = -1;
	sb_free(&N);
    }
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
		else if (q->v[tb->S[i] - 1].set && lv < q->v[tb->S[i] - 1].nlev) pred_string(&joins, q->v[tb->S[i] - 1].lev[lv]);
		else { rc = -2; break; }
		stride *= (size_t) tb->L[i];
	    }
	    if (rc) break;
	    for (j = 0; j < tb->nvals; j++) { sb_puts(&joins, ", "); pred_double(&joins, tb->vals[j][r]); }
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
	    else sb_printf(&joins, "CAST(%s AS VARCHAR) = xtx_p%d.k%d", pred_key(&c, tb->S[i]), t + 1, i + 1);
	}
    }
    if ((c.bad || joins.bad) && !rc) rc = -1;

    if (!rc) {
	q->expr = (char **) calloc((size_t) (K > 0 ? K : 1), sizeof(char *));
	if (!q->expr) { rc = -1; goto done; }
	q->K = K;
	for (j = 0; j < K; j++) {
	    if (c.cnt[j]) { q->expr[j] = sb_keep(&c.pred[j]); }
	    else q->expr[j] = dupstr("CAST(0 AS DOUBLE)");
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
    free(c.key); free(c.code); free(c.cstate); free(c.pred); free(c.cnt);
    sb_free(&joins);
    return rc;
}

const char *xtx_sqlpred_expr(const xtx_sqlpred *q, int k) { return k >= 0 && k < q->K ? q->expr[k] : NULL; }
const char *xtx_sqlpred_joins(const xtx_sqlpred *q) { return q->joins ? q->joins : ""; }

/* ---- wby8: na.pass, DISTINCT/count queries, the compression estimate ---- */

/* The text of a vector of strings joined by `sep`, each wrapped in parentheses if `paren`. */
static void join_into(sbuf *b, int n, const char *const *x, const char *sep, int paren)
{
    int i;
    for (i = 0; i < n; i++) {
	if (i) sb_puts(b, sep);
	if (paren) sb_printf(b, "(%s)", x[i]); else sb_puts(b, x[i]);
    }
}

/* "s.<quoted col>" for each of the columns, joined by ", ". */
static void scols_into(sbuf *b, const xtx_sql_kw *kw, int n, const char *const *cols)
{
    int i;
    for (i = 0; i < n; i++) {
	if (i) sb_puts(b, ", ");
	sb_puts(b, "s.");
	quote_into(b, kw, cols[i]);
    }
}

char *xtx_sql_var_ok(const xtx_sql_kw *kw, int kind, const char *col, int nsql, const char *const *sql,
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
	    quote_into(&c, kw, name);
	    sb_puts(&c, " IS NOT NULL");
	    if (dbl) {
		sb_puts(&c, " AND NOT isnan(s.");
		quote_into(&c, kw, name);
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

/* Input columns are g, x1 ... xp. Population covariance times group size
   avoids subtracting large second moments. Only use the small-group plan
   when cardinality is already known. State per group is quadratic in p.
   Keep nonfinite and extreme values out of DuckDB's covariance kernel;
   an incomplete group signals the caller to use the original join. */
char *xtx_sql_within(int dialect, int groups, int p, const char *rows, double n)
{
    sbuf b;
    int i, j, k = 0;
    sb_init(&b);
    /* For narrow matrices with many small groups a partition can avoid
       building and joining a large table of means. Require cached counts.
       SQLite covering indexes can still favor a join for singleton groups. */
    if (p >= 1 && p <= 2 && groups >= 50000 && n >= groups && n <= 2.0 * groups &&
        (dialect == xtx_sql_dialect("postgres") ||
         (dialect == xtx_sql_dialect("sqlite") && n >= 1.5 * groups))) {
        sb_puts(&b, "SELECT ");
        for (j = 1; j <= p; j++) {
            for (i = 1; i <= j; i++) {
                sb_printf(&b, "CASE WHEN COUNT(v%d) = COUNT(*)", i);
                if (i != j) sb_printf(&b, " AND COUNT(v%d) = COUNT(*)", j);
                sb_printf(&b, " THEN COALESCE(SUM(v%d * v%d), 0) END AS p%d, ", i, j, ++k);
            }
        }
        sb_puts(&b, "1 AS valid, COUNT(*) AS nrows FROM (SELECT ");
        for (i = 1; i <= p; i++) {
            if (i > 1) sb_puts(&b, ", ");
            sb_printf(&b, "x%d - CASE WHEN COUNT(x%d) OVER grp = COUNT(*) OVER grp "
                      "THEN SUM(x%d) OVER grp / COUNT(*) OVER grp END AS v%d", i, i, i, i);
        }
        sb_printf(&b, " FROM (%s) AS input_rows WINDOW grp AS (PARTITION BY g)) AS centered", rows);
        return sb_take(&b);
    }
    if (!xtx_sql_has_group_covariance(dialect) || groups <= 0 || groups > 2000 || p < 1 || p > 3)
        return sb_take(&b);
    sb_puts(&b, "SELECT ");
    for (i = 1; i <= p * (p + 1) / 2; i++) sb_printf(&b, "SUM(m%d) AS p%d, ", i, i);
    sb_puts(&b, "BOOL_AND(ok) AS valid, SUM(n) AS nrows FROM (SELECT COUNT(*) AS n, ");
    for (j = 1; j <= p; j++) {
        for (i = 1; i <= j; i++) {
            if (i == j) sb_printf(&b, "VAR_POP(v%d)", i);
            else sb_printf(&b, "COVAR_POP(v%d, v%d)", i, j);
            sb_printf(&b, " * COUNT(*) AS m%d, ", ++k);
        }
    }
    for (i = 1; i <= p; i++) {
        if (i > 1) sb_puts(&b, " AND ");
        sb_printf(&b, "COUNT(v%d) = COUNT(*)", i);
    }
    sb_puts(&b, " AS ok FROM (SELECT g");
    for (i = 1; i <= p; i++)
        sb_printf(&b, ", CASE WHEN ABS(x%d) <= 1e6 THEN x%d END AS v%d", i, i, i);
    sb_printf(&b, " FROM (%s) AS input_rows) AS bounded GROUP BY g) AS moments", rows);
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
    int i, k, m = 0;
    const char **u = (const char **) malloc((size_t) (n > 0 ? n : 1) * sizeof(char *));
    sb_init(&b);
    if (!u) return NULL;
    /* each condition once, in order, those that are TRUE dropped */
    for (i = 0; i < n; i++) {
	if (strcmp(conds[i], "TRUE") == 0) continue;
	for (k = 0; k < m && strcmp(u[k], conds[i]) != 0; k++) ;
	if (k == m) u[m++] = conds[i];
    }
    if (!m) sb_puts(&b, "TRUE"); else join_into(&b, m, u, " AND ", 1);
    free(u);
    return sb_take(&b);
}

char *xtx_sql_na_flag(const char *cond)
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
	char *f = xtx_sql_na_flag(conds[k]);
	if (!f) { sb_free(&b); return NULL; }
	if (k) sb_puts(&b, ", ");
	sb_printf(&b, "SUM(%s) AS __xtx_bad%d", f, k + 1);
    }
    sb_printf(&b, " FROM (%s) AS s", select);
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

char *xtx_sql_key_range(const char *key, const char *from)
{
    sbuf b;
    sb_init(&b);
    sb_printf(&b, "SELECT MIN(%s) AS lo, MAX(%s) AS hi, COUNT(*) AS n FROM %s", key, key, from);
    return sb_take(&b);
}

/* An operand of a condition, with NaN as NULL if `nan`. */
static void operand_into(sbuf *b, const char *e, int nan)
{
    if (nan) sb_printf(b, "NULLIF(%s, CAST('NaN' AS DOUBLE))", e);
    else sb_puts(b, e);
}

char *xtx_sql_condition(const char *op, const char *a, int nan_a, const char *b, int nan_b, int filter)
{
    static const char *const ops[][2] = {{"==", "="}, {"!=", "<>"}, {"<", "<"}, {"<=", "<="}, {">", ">"}, {">=", ">="}};
    int i = 0, less = op[0] == '<';
    sbuf s;
    if (strcmp(op, "is.na") && strcmp(op, "%in%")) {
	while (i < 6 && strcmp(op, ops[i][0])) i++;
	if (i == 6) return NULL;
    }
    sb_init(&s);
    sb_puts(&s, "(");
    if (op[0] == 'i') {
	operand_into(&s, a, nan_a);
	sb_puts(&s, " IS NULL");
    } else if (op[0] == '%') {	/* (NaN is not one of the constants) */
	sb_printf(&s, filter ? "%s IN (%s)" : "COALESCE(%s IN (%s), FALSE)", a, b);
    } else {
	operand_into(&s, a, nan_a && !filter);
	sb_printf(&s, " %s ", ops[i][1]);
	operand_into(&s, b, nan_b && !filter);
	/* In a filter NaN passes only on the greater side, or where both sides are NaN. */
	if (filter && nan_a && !less) {
	    sb_puts(&s, " AND ");
	    operand_into(&s, a, 1);
	    sb_puts(&s, " IS NOT NULL");
	}
	if (filter && nan_b && (less || !strcmp(op, "!="))) {
	    sb_puts(&s, " AND ");
	    operand_into(&s, b, 1);
	    sb_puts(&s, " IS NOT NULL");
	}
    }
    sb_puts(&s, ")");
    return sb_take(&s);
}

char *xtx_sql_copy(const xtx_sql_kw *kw, const char *name, const char *from)
{
    sbuf b;
    sb_init(&b);
    sb_puts(&b, "CREATE TEMPORARY TABLE ");
    quote_into(&b, kw, name);
    sb_puts(&b, " AS SELECT * FROM ");
    quote_into(&b, kw, from);
    return sb_take(&b);
}

char *xtx_sql_distinct(const xtx_sql_kw *kw, const char *select, const char *filter,
		       int ncols, const char *const *cols, const int *binary, const char *alias)
{
    sbuf b;
    int i;
    sb_init(&b);
    sb_puts(&b, "SELECT DISTINCT ");
    for (i = 0; i < ncols; i++) {
	if (i) sb_puts(&b, ", ");
	scols_into(&b, kw, 1, cols + i);
	if (binary && binary[i]) {
	    sb_puts(&b, " COLLATE \"binary\"");
	    if (!alias) { sb_puts(&b, " AS "); quote_into(&b, kw, cols[i]); }
	}
    }
    if (alias) sb_printf(&b, " AS %s", alias);
    sb_printf(&b, " FROM (%s) AS s WHERE %s", select, filter);
    return sb_take(&b);
}

static void tuple_into(sbuf *b, int nf, const char *const *fields)
{
    int j;
    sb_puts(b, "hex(create_sort_key(");
    for (j = 0; j < nf; j++) { if (j) sb_puts(b, ", "); sb_printf(b, "%s, 'ASC NULLS LAST'", fields[j]); }
    sb_puts(b, "))");
}

char *xtx_sql_tuple(int nf, const char *const *fields)
{
    sbuf b;
    sb_init(&b);
    tuple_into(&b, nf, fields);
    return sb_take(&b);
}

char *xtx_sql_levels(const char *select, const char *filter, int nf, const char *const *fields, int raw)
{
    sbuf b;
    int j, composite = raw && nf > 1;
    sb_init(&b);
    sb_puts(&b, raw ? "SELECT " : "SELECT DISTINCT ");
    for (j = 0; j < nf; j++) { if (j) sb_puts(&b, ", "); sb_printf(&b, "%s AS k%d", fields[j], j + 1); }
    if (composite) {
	/* a lossless scalar key for GROUPING SETS and joins on a tuple */
	sb_puts(&b, ", ");
	tuple_into(&b, nf, fields);
	sb_puts(&b, " AS tuple");
    }
    if (raw) sb_puts(&b, ", COUNT(*) AS n");
    /* (a trailing space without GROUP BY, as the statement was always written) */
    sb_printf(&b, " FROM ( %s ) AS s WHERE %s %s", select, filter, raw ? "GROUP BY ALL" : "");
    return sb_take(&b);
}

char *xtx_sql_est_sample(const xtx_sql_kw *kw, const char *select, const char *base_table, double n,
			 int ndbl, const char *const *dbl, const char *filter)
{
    sbuf b;
    int j;
    sb_init(&b);
    sb_puts(&b, "SELECT COUNT(*) AS n, ");
    for (j = 0; j < ndbl; j++) {
	if (j) sb_puts(&b, ", ");
	sb_puts(&b, "approx_count_distinct(s.");
	quote_into(&b, kw, dbl[j]);
	sb_printf(&b, ") AS d%d", j + 1);
    }
    if (base_table) sb_printf(&b, " FROM %s AS s ", base_table);
    else sb_printf(&b, " FROM (%s) AS s ", select);
    sb_puts(&b, n > 1e6 ? "TABLESAMPLE 0.1% (system)" : "TABLESAMPLE 10000 ROWS");
    sb_printf(&b, " WHERE %s", filter);
    return sb_take(&b);
}

char *xtx_sql_est_patterns(const xtx_sql_kw *kw, const char *select, const char *filter,
			   int nkeys, const char *const *keys, int ngroup, const char *const *group)
{
    sbuf b;
    int j;
    sb_init(&b);
    sb_puts(&b, "SELECT COUNT(*) AS n, approx_count_distinct(hash(");
    scols_into(&b, kw, nkeys, keys);
    for (j = 0; j < ngroup; j++) { if (nkeys + j) sb_puts(&b, ", "); sb_printf(&b, "(%s)", group[j]); }
    sb_printf(&b, ")) AS est FROM (%s) AS s WHERE %s", select, filter);
    return sb_take(&b);
}

/* ---- y0cf: column sums with group totals and missing-value terms; compressed patterns ---- */

/* The same add, for an aggregate expression (no SUM around it). */
#define ADDAGG(nU, U, expr, role, a, b) do { if (!add_role(sc, nU, U, expr, 0, role, a, b)) goto fail; } while (0)

xtx_sqlscan *xtx_sql_colsums_scan_ex(const xtx_sql *g, const xtx_sql_colsums_req *q)
{
    xtx_sqlscan *sc = NULL;
    const char **names = NULL, **exprs = NULL, **by = NULL;
    const char *const *cby = NULL;
    char **tn = NULL, **bn = NULL, **be = NULL;
    int *asis = NULL;
    int hasw = q->w != NULL, grouped = q->group != NULL, compressed = q->cap >= 0;
    int nS0 = 0, nc = 0, nby, nx = 0, nb = grouped ? q->nbad : 0, i, k;
    const int *S0 = NULL;
    void *mark = xtx_mark();
    int ncap = 2 + q->ntotals + nb;
    names = (const char **) calloc((size_t) ncap, sizeof(char *));
    exprs = (const char **) calloc((size_t) ncap, sizeof(char *));
    asis = (int *) calloc((size_t) ncap, sizeof(int));
    tn = (char **) calloc((size_t) (q->ntotals > 0 ? q->ntotals : 1), sizeof(char *));
    bn = (char **) calloc((size_t) (nb > 0 ? nb : 1), sizeof(char *));
    be = (char **) calloc((size_t) (nb > 0 ? nb : 1), sizeof(char *));
    if (!names || !exprs || !asis || !tn || !bn || !be) goto fail;
    if (compressed && xtx_sql_cells(g, &nS0, &S0, &nc, &cby) < 0) goto fail;
    if (grouped) { names[nx] = "__xtx_g"; exprs[nx] = q->group; asis[nx++] = 1; }
    if (hasw) { names[nx] = "__xtx_w"; exprs[nx] = q->w; asis[nx++] = 0; }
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
    nby = nc + (grouped ? 1 : 0);
    by = (const char **) malloc((size_t) (nby > 0 ? nby : 1) * sizeof(char *));
    if (!by) goto fail;
    if (grouped) by[0] = "__xtx_g";
    for (k = 0; k < nc; k++) by[(grouped ? 1 : 0) + k] = cby[k];
    {
	char *base = xtx_sql_base(g, nx, names, exprs, asis);
	if (!base) goto fail;
	sc = scan_for(g, base, nby, (const char *const *) by, compressed ? q->cap : -1.0);
	if (!sc) goto fail;
    }
    for (i = 0; i < q->ntotals; i++) ADD(nS0, S0, tn[i], XTX_SQL_ROLE_TOTAL, i + 1, 0);
    for (i = 0; i < q->ntotals; i++) {
	char buf[96];
	snprintf(buf, sizeof buf, "CASE WHEN %s IS NULL THEN 1 ELSE 0 END", tn[i]);
	ADD(nS0, S0, buf, XTX_SQL_ROLE_TOTALNULL, i + 1, 0);
    }
    ADD(nS0, S0, "1", XTX_SQL_ROLE_N, 0, 0);
    if (hasw) ADD(nS0, S0, xtx_sql_missing("__xtx_w"), XTX_SQL_ROLE_NAW, 0, 0);
    for (i = 0; i < nb; i++) ADD(nS0, S0, bn[i], XTX_SQL_ROLE_BAD, q->bad[i], 0);
    if (!compressed) {
	int t;
	for (t = 0; t < g->npart; t++) {
	    const sqlpart *p = &g->part[t];
	    if (p->ncols > 0 && (!q->use || q->use[t]))
		ADD(p->nS, p->S, xtx_sql_prod(p->nM, (const char *const *) p->M, 0, NULL, hasw), XTX_SQL_ROLE_TERM, t + 1, 0);
	}
    } else {
	/* (compressed: the cells' sums of the weights) */
	ADD(nS0, S0, xtx_sql_prod(0, NULL, 0, NULL, hasw), XTX_SQL_ROLE_TERM, 0, 0);
	if (hasw) ADDMAX(nS0, S0, "__xtx_w", XTX_SQL_ROLE_MAXW, 0, 0);
    }
    xtx_release(mark);
    free(names); free(exprs); free(asis); free(by);
    free_strs(tn, q->ntotals); free_strs(bn, nb); free_strs(be, nb);
    return sc;
fail:
    xtx_release(mark);
    free(names); free(exprs); free(asis); free(by);
    free_strs(tn, q->ntotals); free_strs(bn, nb); free_strs(be, nb);
    xtx_sqlscan_free(sc);
    return NULL;
}

xtx_sqlscan *xtx_sql_patterns_scan(const xtx_sql *g, const char *z, const char *w, int nkeys,
				   const char *const *keys, double cap)
{
    xtx_sqlscan *sc = NULL;
    const char **names = NULL, **exprs = NULL, **by = NULL;
    const char *const *cby = NULL;
    char **gn = NULL;
    int *asis = NULL;
    int hasw = w != NULL, compressed = cap >= 0, nS0 = 0, nc = 0, nx = 0, i, k;
    const int *S0 = NULL;
    void *mark = xtx_mark();
    int ncap = 2 + nkeys;
    names = (const char **) calloc((size_t) ncap, sizeof(char *));
    exprs = (const char **) calloc((size_t) ncap, sizeof(char *));
    asis = (int *) calloc((size_t) ncap, sizeof(int));
    gn = (char **) calloc((size_t) (nkeys > 0 ? nkeys : 1), sizeof(char *));
    if (!names || !exprs || !asis || !gn) goto fail;
    if (compressed && xtx_sql_cells(g, &nS0, &S0, &nc, &cby) < 0) goto fail;
    names[nx] = "__xtx_y1"; exprs[nx++] = z;
    if (hasw) { names[nx] = "__xtx_w"; exprs[nx++] = w; }
    for (i = 0; i < nkeys; i++) {
	char nm[48];
	snprintf(nm, sizeof nm, "__xtx_g%d", i + 1);
	if (!(gn[i] = dupstr(nm))) goto fail;
	names[nx] = gn[i]; exprs[nx] = keys[i]; asis[nx++] = 1;
    }
    by = (const char **) malloc((size_t) (nc + nkeys > 0 ? nc + nkeys : 1) * sizeof(char *));
    if (!by) goto fail;
    for (k = 0; k < nc; k++) by[k] = cby[k];
    for (i = 0; i < nkeys; i++) by[nc + i] = gn[i];
    {
	char *base = xtx_sql_base(g, nx, names, exprs, asis);
	if (!base) goto fail;
	sc = scan_for(g, base, nc + nkeys, (const char *const *) by, compressed ? cap : -1.0);
	if (!sc) goto fail;
    }
    ADD(nS0, S0, "1", XTX_SQL_ROLE_PAT_N, 0, 0);
    ADD(nS0, S0, hasw ? "CAST(1 AS DOUBLE) * __xtx_w" : "CAST(1 AS DOUBLE)", XTX_SQL_ROLE_PAT_SW, 0, 0);
    ADD(nS0, S0, hasw ? "__xtx_y1 * __xtx_w" : "__xtx_y1", XTX_SQL_ROLE_PAT_SY, 0, 0);
    if (!hasw) ADDAGG(nS0, S0, "var_pop(__xtx_y1) * COUNT(*)", XTX_SQL_ROLE_PAT_WITHIN, 0, 0);
    xtx_release(mark);
    free(names); free(exprs); free(asis); free(by); free_strs(gn, nkeys);
    return sc;
fail:
    xtx_release(mark);
    free(names); free(exprs); free(asis); free(by); free_strs(gn, nkeys);
    xtx_sqlscan_free(sc);
    return NULL;
}

char *xtx_sql_patterns_pass(const xtx_sql *g, const char *base, int nkeys)
{
    sbuf b;
    int nS = 0, nc = 0, i, n = 0;
    const int *S = NULL;
    const char *const *cby = NULL;
    char **kc = NULL;
    sb_init(&b);
    if (xtx_sql_cells(g, &nS, &S, &nc, &cby) < 0) return NULL;
    kc = (char **) calloc((size_t) (nS + nc + nkeys + 1), sizeof(char *));
    if (!kc) return NULL;
    for (i = 0; i < nS; i++) {
	char nm[48];
	snprintf(nm, sizeof nm, "__xtx_c%d", S[i]);
	if (!(kc[n++] = dupstr(nm))) goto fail;
    }
    for (i = 0; i < nc; i++) if (!(kc[n++] = dupstr(cby[i]))) goto fail;
    for (i = 0; i < nkeys; i++) {
	char nm[48];
	snprintf(nm, sizeof nm, "__xtx_g%d", i + 1);
	if (!(kc[n++] = dupstr(nm))) goto fail;
    }
    sb_printf(&b, "WITH b AS (%s), p AS (SELECT ", base);
    for (i = 0; i < n; i++) { quote_into(&b, g->kw, kc[i]); sb_puts(&b, ", "); }
    sb_puts(&b, "SUM(__xtx_w * __xtx_y1) / SUM(__xtx_w) AS __xtx_m FROM b");
    if (n) sb_puts(&b, " GROUP BY ALL");
    sb_puts(&b, ") SELECT ");
    for (i = 0; i < n; i++) { sb_puts(&b, "b."); quote_into(&b, g->kw, kc[i]); sb_puts(&b, ", "); }
    sb_puts(&b, "SUM(b.__xtx_w * pow(b.__xtx_y1 - p.__xtx_m, 2)) AS __xtx_within FROM b JOIN p ON ");
    if (!n) sb_puts(&b, "TRUE");
    for (i = 0; i < n; i++) {
	if (i) sb_puts(&b, " AND ");
	sb_puts(&b, "b."); quote_into(&b, g->kw, kc[i]);
	sb_puts(&b, " IS NOT DISTINCT FROM p."); quote_into(&b, g->kw, kc[i]);
    }
    sb_puts(&b, " WHERE b.__xtx_w <> 0");
    if (n) sb_puts(&b, " GROUP BY ALL");
    free_strs(kc, n);
    return sb_take(&b);
fail:
    free_strs(kc, n);
    sb_free(&b);
    return NULL;
}
