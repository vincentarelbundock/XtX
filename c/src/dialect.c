/*
 *  XtX core: the statements of remote designs in the SQL of other databases.
 *
 *  Every statement of the package is written in DuckDB's SQL (sql.c and the hosts).  xtx_sql_translate() rewrites one
 *  for another database just before a host sends it, so that the generators know a single dialect and every difference
 *  between databases is in this file.  It reads the SQL that the package writes (and simple expressions of users), not
 *  all of DuckDB's SQL: what it does not know it copies.
 *
 *  Values that a database does not have: SQLite, MySQL, MariaDB and SQL Server have no NaN (it is NULL there, as it
 *  is a missing value of a design), and the last three no infinity (an expression that gives one is an error, never
 *  a missing value: see INF_ERROR).
 */

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "xtx_core.h"

enum { DUCKDB, POSTGRES, SQLITE, MYSQL, MARIADB, SQLSERVER, SPARK, TRINO, BIGQUERY, NDIALECT };
static const char *const NAMES[NDIALECT] = {"duckdb", "postgres", "sqlite", "mysql", "mariadb", "sqlserver", "spark",
					    "trino", "bigquery"};

/* Overflow raises an error in MySQL and MariaDB; the column-free argument is folded only when it is read. */
#define INF_ERROR "EXP(1000)"

#define BIT(d) (1u << (d))
#define MYSQLS (BIT(MYSQL) | BIT(MARIADB))
#define NO_NAN (BIT(SQLITE) | MYSQLS | BIT(SQLSERVER))
#define NO_INF (MYSQLS | BIT(SQLSERVER))
#define BACKTICK (MYSQLS | BIT(SPARK) | BIT(BIGQUERY))
#define BOOL_TYPE (BIT(POSTGRES) | BIT(BIGQUERY))	/* has Booleans, without a cast to numbers */
#define NO_CASTBOOL (BOOL_TYPE | BIT(SQLSERVER))
#define NO_SETS (BIT(SQLITE) | MYSQLS)			/* no GROUPING SETS */
#define ONE_GROUPING (BIT(SPARK) | BIT(BIGQUERY) | BIT(SQLSERVER))	/* GROUPING() of one column */

typedef struct { char *p; size_t n, cap; int bad; } sbuf;
typedef xtx_sql_token token;
typedef struct { const char *sql, *kinds; token *t; int n, d, ncol, raw; const char *const *cols; sbuf b; } trans;

static void add(trans *x, const char *s, size_t len)
{
    sbuf *b = &x->b;
    if (b->bad) return;
    if (b->n + len + 1 > b->cap) {
	size_t cap = b->cap ? b->cap : 1024;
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

static void put(trans *x, const char *s) { add(x, s, strlen(s)); }
static int in(const trans *x, unsigned set) { return (BIT(x->d) & set) != 0; }

/* ------------------------------------------------------------------------
   Tokens
   ------------------------------------------------------------------------ */
static int name_start(int c) { return isalpha(c) || c == '_' || c >= 128; }
static int name_char(int c) { return name_start(c) || isdigit(c) || c == '$'; }

/* The tokens of a statement (malloc'ed): 1, 0 when memory runs out, -1 when its brackets or quotes do not match. */
int xtx_sql_tokenize(const char *z, xtx_sql_token **out, int *count)
{
    int i = 0, n = 0, len = (int) strlen(z), top = -1;
    token *tok = (token *) malloc(((size_t) len + 1) * sizeof(token));
    *out = tok;
    *count = 0;
    if (!tok) return 0;
    while (i < len) {
	unsigned char c = (unsigned char) z[i];
	token *t = &tok[n];
	int s = i;
	if (isspace(c)) { i++; continue; }
	t->m = -1;
	if (c == '\'' || c == '"') {
	    for (i++; i < len; i++)
		if (z[i] == (char) c) {
		    if (z[i + 1] != (char) c) break;
		    i++;
		}
	    if (i >= len) return -1;
	    i++;
	    t->k = c == '"' ? 'q' : 's';
	} else if (name_start(c)) {
	    while (i < len && name_char((unsigned char) z[i])) i++;
	    t->k = 'i';
	} else if (isdigit(c) || (c == '.' && isdigit((unsigned char) z[i + 1]))) {
	    while (i < len && (isalnum((unsigned char) z[i]) || z[i] == '.' ||
			       ((z[i] == '+' || z[i] == '-') && (z[i - 1] == 'e' || z[i - 1] == 'E')))) i++;
	    t->k = 'n';
	} else {
	    static const char *const two[] = {"<>", "<=", ">=", "!=", "::", "||", NULL};
	    int j;
	    i++;
	    for (j = 0; two[j]; j++) if (!strncmp(z + s, two[j], 2)) { i = s + 2; break; }
	    t->k = i == s + 1 ? (char) c : 'o';
	    if (c == '(' || c == '[') { t->m = top; top = n; }	/* (the stack of open brackets, in `m`) */
	    if (c == ')' || c == ']') {
		int open = top;
		if (open < 0 || tok[open].k != (c == ')' ? '(' : '[')) return -1;
		top = tok[open].m;
		tok[open].m = n;
		t->m = open;
	    }
	}
	t->s = s;
	t->e = i;
	n++;
    }
    *count = n;
    return top < 0 ? 1 : -1;
}

static int is(const trans *x, int i, const char *w)
{
    int k, len = (int) strlen(w);
    if (i < 0 || i >= x->n || x->t[i].e - x->t[i].s != len) return 0;
    for (k = 0; k < len; k++) if (tolower((unsigned char) x->sql[x->t[i].s + k]) != w[k]) return 0;
    return 1;
}

static int is_name(const trans *x, int i) { return i >= 0 && i < x->n && (x->t[i].k == 'i' || x->t[i].k == 'q'); }

/* The token after i, past a bracket that i opens. */
static int after(const trans *x, int i)
{
    return ((x->t[i].k == '(' || x->t[i].k == '[') ? x->t[i].m : i) + 1;
}

/* The first token w of lo..hi outside of brackets and CASE; hi if there is none. */
static int find(const trans *x, int lo, int hi, const char *w)
{
    int i, depth = 0;
    for (i = lo; i < hi; i = after(x, i)) {
	if (!depth && is(x, i, w)) return i;
	if (is(x, i, "case")) depth++;
	else if (is(x, i, "end")) depth--;
    }
    return hi;
}

/* lo..hi without the brackets around all of it. */
static void strip(const trans *x, int *lo, int *hi)
{
    while (*lo < *hi && x->t[*lo].k == '(' && x->t[*lo].m == *hi - 1) { ++*lo; --*hi; }
}

/* ------------------------------------------------------------------------
   Pieces: names, strings, types
   ------------------------------------------------------------------------ */
static void quoted(trans *x, const char *s, int len)	/* a raw name */
{
    char q = in(x, BACKTICK) ? '`' : '"';
    int i;
    add(x, &q, 1);
    for (i = 0; i < len; i++) {
	if (s[i] == q) add(x, x->d == BIGQUERY ? "\\" : &q, 1);
	add(x, s + i, 1);
    }
    add(x, &q, 1);
}

/* A name token as the database quotes it.  In the FROM clause, the parts of "schema.table" are names. */
static void put_name(trans *x, int i, int table)
{
    const char *s = x->sql + x->t[i].s;
    int len = x->t[i].e - x->t[i].s, k, n = 0;
    char *raw;
    if (x->t[i].k == 'i') { quoted(x, s, len); return; }
    raw = (char *) malloc((size_t) len + 1);
    if (!raw) { x->b.bad = 1; return; }
    for (k = 1; k < len - 1; k++) {
	raw[n++] = s[k];
	if (s[k] == '"') k++;
    }
    for (k = 0, s = raw; table && k < n; k++)
	if (raw[k] == '.') { quoted(x, s, (int) (raw + k - s)); put(x, "."); s = raw + k + 1; }
    quoted(x, s, (int) (raw + n - s));
    free(raw);
}

static void put_string(trans *x, int i)
{
    const char *s = x->sql + x->t[i].s;
    int len = x->t[i].e - x->t[i].s, k;
    if (!in(x, BACKTICK)) { add(x, s, (size_t) len); return; }
    put(x, "'");
    for (k = 1; k < len - 1; k++) {
	if (s[k] == '\\') put(x, "\\\\");
	else if (s[k] == '\'') { put(x, in(x, MYSQLS) ? "''" : "\\'"); k++; }
	else add(x, s + k, 1);
    }
    put(x, "'");
}

static const char *type_of(const trans *x, int i)
{
    static const char *const dbl[] = {"DOUBLE", "DOUBLE PRECISION", "REAL", "DOUBLE", "DOUBLE", "FLOAT", "DOUBLE",
				      "DOUBLE", "FLOAT64"};
    static const char *const big[] = {"BIGINT", "BIGINT", "INTEGER", "SIGNED", "SIGNED", "BIGINT", "BIGINT", "BIGINT",
				      "INT64"};
    if (is(x, i, "double")) return dbl[x->d];
    if (is(x, i, "varchar")) return "VARCHAR";	/* (see put_text()) */
    if (is(x, i, "bigint") || is(x, i, "integer")) return big[x->d];
    return NULL;
}

static void emit(trans *x, int lo, int hi);
static void wrap(trans *x, const char *before, int lo, int hi, const char *behind);
static void put_double(trans *x) { put(x, in(x, BIT(POSTGRES)) ? "DOUBLE PRECISION" : x->d == SQLITE ? "REAL" :
				       x->d == SQLSERVER ? "FLOAT" : x->d == BIGQUERY ? "FLOAT64" : "DOUBLE"); }

/* The kind of the column that name i is: 'b' Boolean, 't' text; 0 for another. */
static int column_kind(const trans *x, int i)
{
    int k, j, n = x->t[i].e - x->t[i].s, q = x->t[i].k == 'q';
    const char *s = x->sql + x->t[i].s;
    if (q) { s++; n -= 2; }
    for (k = 0; k < x->ncol; k++) {
	const char *b = x->cols[k];
	for (j = 0; j < n && *b && s[j] == *b; j++, b++) if (q && s[j] == '"') j++;
	if (j == n && !*b) return x->kinds[k];
    }
    return 0;
}

/* Is the expression lo..hi a truth value? */
static int is_bool(const trans *x, int lo, int hi)
{
    static const char *const words[] = {"and", "or", "not", "is", "in", "like", "between", "<", ">", "=", "<=", ">=",
					"<>", "!=", NULL};
    int j;
    strip(x, &lo, &hi);
    if (hi <= lo) return 0;
    for (j = 0; words[j]; j++) if (find(x, lo, hi, words[j]) < hi) return 1;
    if (hi == lo + 1 && (is(x, lo, "true") || is(x, lo, "false"))) return 1;
    if (hi - lo <= 3 && is_name(x, hi - 1) && (hi == lo + 1 || (hi == lo + 3 && x->t[lo + 1].k == '.')))
	return column_kind(x, hi - 1) == 'b';
    if (x->t[lo].k == 'i' && lo + 1 < hi && x->t[lo + 1].k == '(' && x->t[lo + 1].m == hi - 1) {
	if (is(x, lo, "isnan") || is(x, lo, "isinf") || is(x, lo, "isfinite")) return 1;
	if (is(x, lo, "coalesce")) return is_bool(x, lo + 2, find(x, lo + 2, hi - 1, ","));
    }
    return 0;
}

/* ------------------------------------------------------------------------
   Casts and functions
   ------------------------------------------------------------------------ */
/* The special value of a string token: 1 NaN, 2 infinity, 3 minus infinity; 4 a number, 0 none. */
static int special(const trans *x, int i)
{
    if (x->t[i].k != 's') return 0;
    if (is(x, i, "'nan'")) return 1;
    if (is(x, i, "'infinity'") || is(x, i, "'inf'")) return 2;
    if (is(x, i, "'-infinity'") || is(x, i, "'-inf'")) return 3;
    return strspn(x->sql + x->t[i].s + 1, "0123456789+-.eE") == (size_t) (x->t[i].e - x->t[i].s - 2) ? 4 : 0;
}

static void put_nan(trans *x)
{
    put(x, in(x, NO_NAN) ? "CAST(NULL AS " : "CAST('NaN' AS ");
    put_double(x);
    put(x, ")");
}

static void put_inf(trans *x, int minus)
{
    if (x->d == SQLITE) { put(x, minus ? "(-9e999)" : "9e999"); return; }
    if (x->d == SQLSERVER) { put(x, "EXP(CAST(1000 AS FLOAT))"); return; }
    if (in(x, NO_INF)) { put(x, INF_ERROR); return; }
    put(x, minus ? "CAST('-Infinity' AS " : "CAST('Infinity' AS ");
    put_double(x);
    put(x, ")");
}

/* The text of the expression lo..hi, compared byte by byte: the default of some databases ignores case. */
static void put_text(trans *x, int lo, int hi)
{
    wrap(x, "CAST(", lo, hi, x->d == POSTGRES || x->d == SQLITE ? " AS TEXT)" :
	 x->d == MYSQL ? " AS CHAR CHARACTER SET utf8mb4) COLLATE utf8mb4_0900_bin" :
	 x->d == MARIADB ? " AS CHAR CHARACTER SET utf8mb4) COLLATE utf8mb4_nopad_bin" :
	 x->d == SQLSERVER ? " AS NVARCHAR(4000)) COLLATE Latin1_General_100_BIN2" :
	 in(x, BIT(SPARK) | BIT(BIGQUERY)) ? " AS STRING)" : " AS VARCHAR)");
}

static void put_cast(trans *x, int lo, int hi, int type)
{
    const char *ty = type_of(x, type);
    int l = lo, h = hi, v;
    strip(x, &l, &h);
    if (is(x, type, "double")) {
	v = h == l + 1 ? special(x, l) : 0;
	if (v == 1) { put_nan(x); return; }
	if (v == 2 || v == 3) { put_inf(x, v == 3); return; }
	if (v == 4 && in(x, NO_INF)) {		/* a literal: no rounding by a decimal type */
	    const char *s = x->sql + x->t[l].s + 1;
	    int n = x->t[l].e - x->t[l].s - 2, k, e = 0;
	    for (k = 0; k < n; k++) e |= s[k] == 'e' || s[k] == 'E';
	    put(x, "(");
	    add(x, s, (size_t) n);
	    put(x, e ? ")" : "e0)");
	    return;
	}
    }
    if (!is(x, type, "varchar") && in(x, NO_CASTBOOL) && is_bool(x, l, h) && !(x->d == SQLSERVER && h - l <= 3)) {
	int dbl = is(x, type, "double");
	wrap(x, "(CASE WHEN ", l, h, dbl ? " THEN 1e0 WHEN NOT (" : " THEN 1 WHEN NOT (");
	wrap(x, "", l, h, dbl ? ") THEN 0e0 END)" : ") THEN 0 END)");
	return;
    }
    if (is(x, type, "varchar")) { put_text(x, lo, hi); return; }
    put(x, "CAST(");
    emit(x, lo, hi);
    put(x, " AS ");
    if (ty) put(x, ty); else add(x, x->sql + x->t[type].s, (size_t) (x->t[type].e - x->t[type].s));
    put(x, ")");
}

/* before, the arguments lo..hi, after (NULL: nothing more). */
static void wrap(trans *x, const char *before, int lo, int hi, const char *behind)
{
    put(x, before);
    emit(x, lo, hi);
    if (behind) put(x, behind);
}

/* e (op) e for the expression lo..hi: false, or NULL when it is NULL. */
static void self(trans *x, int lo, int hi, const char *op)
{
    wrap(x, "((", lo, hi, ") ");
    put(x, op);
    wrap(x, " (", lo, hi, "))");
}

static int is_nan_cast(const trans *x, int lo, int hi)
{
    strip(x, &lo, &hi);
    return hi - lo == 6 && is(x, lo, "cast") && special(x, lo + 2) == 1;
}

/* The function i with the arguments lo..hi: 1 if it is written here. */
static int put_function(trans *x, int i, int lo, int hi)
{
    int c = find(x, lo, hi, ","), d = x->d;
    if (is(x, i, "cast")) {
	int as = find(x, lo, hi, "as");
	if (as >= hi) return 0;
	put_cast(x, lo, as, as + 1);
	return 1;
    }
    if (is(x, i, "isnan")) {
	if (in(x, NO_NAN)) self(x, lo, hi, "<>");
	else if (d == TRINO) wrap(x, "is_nan(", lo, hi, ")");
	else if (d == BIGQUERY) wrap(x, "IS_NAN(", lo, hi, ")");
	else { wrap(x, "((", lo, hi, ") = "); put_nan(x); put(x, ")"); }	/* (NaN = NaN there, NULL if NULL) */
	return 1;
    }
    if (is(x, i, "isfinite")) {
	if (in(x, NO_INF)) self(x, lo, hi, "=");
	else if (d == SQLITE) wrap(x, "(abs(", lo, hi, ") < 9e999)");
	else if (d == TRINO) wrap(x, "is_finite(", lo, hi, ")");
	else if (d == BIGQUERY) { wrap(x, "(NOT (IS_INF(", lo, hi, ") OR "); wrap(x, "IS_NAN(", lo, hi, ")))"); }
	else { wrap(x, "(abs(", lo, hi, ") < "); put_inf(x, 0); put(x, ")"); }	/* (NaN is the largest) */
	return 1;
    }
    if (is(x, i, "isinf")) {
	if (in(x, NO_INF)) self(x, lo, hi, "<>");
	else if (d == TRINO) wrap(x, "is_infinite(", lo, hi, ")");
	else if (d == BIGQUERY) wrap(x, "IS_INF(", lo, hi, ")");
	else { wrap(x, "(abs(", lo, hi, ") = "); put_inf(x, 0); put(x, ")"); }
	return 1;
    }
    if (is(x, i, "log2") && in(x, BIT(POSTGRES) | BIT(BIGQUERY) | BIT(SQLSERVER))) {
	if (d == POSTGRES) wrap(x, "(ln(", lo, hi, ") / 0.6931471805599453094e0)");
	else wrap(x, "LOG(", lo, hi, ", 2)");
	return 1;
    }
    if (d == SQLITE && (is(x, i, "log2") || is(x, i, "ln"))) {	/* (some builds have only log(), of base 10 or e) */
	wrap(x, "(log(", lo, hi, is(x, i, "ln") ? ") / log(2.718281828459045235))" : ") / log(2.0))");
	return 1;
    }
    if (is(x, i, "ln") && d == SQLSERVER) { wrap(x, "LOG(", lo, hi, ")"); return 1; }
    if (is(x, i, "pow") && c < hi) {
	if (d == SQLSERVER) wrap(x, "POWER(CAST(", lo, c, " AS FLOAT), ");	/* (the type of the base) */
	else wrap(x, "POWER(", lo, c, ", ");
	emit(x, c + 1, hi);
	put(x, ")");
	return 1;
    }
    if (is(x, i, "round") && c == hi && d == SQLSERVER) { wrap(x, "ROUND(", lo, hi, ", 0)"); return 1; }
    if (is(x, i, "greatest") && d == SQLITE) { wrap(x, "max(", lo, hi, ")"); return 1; }
    if (is(x, i, "least") && d == SQLITE) { wrap(x, "min(", lo, hi, ")"); return 1; }
    if (is(x, i, "nullif") && c < hi && in(x, BIT(TRINO) | BIT(BIGQUERY)) && is_nan_cast(x, c + 1, hi)) {
	wrap(x, d == TRINO ? "(CASE WHEN is_nan(" : "(CASE WHEN IS_NAN(", lo, c, ") THEN NULL ELSE ");
	wrap(x, "", lo, c, " END)");			/* (NaN is not equal to NaN there) */
	return 1;
    }
    if (is(x, i, "nullif") && c < hi && in(x, NO_NAN) && is_nan_cast(x, c + 1, hi)) {
	wrap(x, "(", lo, c, ")");
	return 1;
    }
    if (is(x, i, "coalesce") && d == SQLSERVER && c < hi && is_bool(x, lo, c)) {	/* (no truth values) */
	int yes = is(x, c + 1, "true");
	wrap(x, yes ? "(CASE WHEN NOT (" : "(CASE WHEN (", lo, c,
	     yes ? ") THEN 0 ELSE 1 END = 1)" : ") THEN 1 ELSE 0 END = 1)");
	return 1;
    }
    if (is(x, i, "approx_count_distinct")) {
	int h = lo;					/* of hash(a, b, ...): of the text of the values */
	if (in(x, BIT(SPARK))) return 0;
	put(x, d == TRINO ? "approx_distinct(" : in(x, BIT(SQLSERVER) | BIT(BIGQUERY)) ? "APPROX_COUNT_DISTINCT(" :
	    "COUNT(DISTINCT ");
	if (is(x, h, "hash") && x->t[h + 1].k == '(') {
	    int a = h + 2, end = x->t[h + 1].m, b, first = 1;
	    for (; a < end; a = b + 1, first = 0) {
		b = find(x, a, end, ",");
		if (!first) put(x, in(x, MYSQLS | BIT(SQLSERVER)) ? ", '|', " : " || '|' || ");
		else if (in(x, MYSQLS | BIT(SQLSERVER))) put(x, "CONCAT(");
		put_text(x, a, b);
	    }
	    if (in(x, MYSQLS | BIT(SQLSERVER))) put(x, ", '')");
	} else emit(x, lo, hi);
	put(x, ")");
	return 1;
    }
    if (is(x, i, "grouping") && in(x, ONE_GROUPING) && c < hi) {
	int a, b, first = 1;				/* the bits of GROUPING(a, b, ...), a the highest */
	put(x, "(");
	for (a = lo; a < hi; a = b + 1, first = 0) {
	    b = find(x, a, hi, ",");
	    if (!first) put(x, " + ");
	    {
		int left = 0, j;
		char num[32];
		long long w = 1;
		for (j = b; j < hi; j = find(x, j + 1, hi, ",")) left++;
		while (left-- > 0) w *= 2;
		snprintf(num, sizeof num, "%lld * ", w);
		put(x, num);
	    }
	    wrap(x, "GROUPING(", a, b, ")");
	}
	put(x, ")");
	return 1;
    }
    if (is(x, i, "list_extract") && c < hi && x->t[lo].k == '[') {
	int a, b, end = x->t[lo].m, k = 1;
	char num[32];
	wrap(x, "(CASE ", c + 1, hi, NULL);
	for (a = lo + 1; a < end; a = b + 1) {
	    b = find(x, a, end, ",");
	    snprintf(num, sizeof num, " WHEN %d THEN ", k++);
	    wrap(x, num, a, b, NULL);
	}
	put(x, " END)");
	return 1;
    }
    return 0;
}

/* ------------------------------------------------------------------------
   Queries
   ------------------------------------------------------------------------ */
static int has_aggregate(const trans *x, int lo, int hi)
{
    static const char *const f[] = {"sum", "count", "min", "max", "avg", "grouping", "approx_count_distinct", NULL};
    int i, j;
    for (i = lo; i + 1 < hi; i++)
	if (x->t[i].k == 'i' && x->t[i + 1].k == '(')
	    for (j = 0; f[j]; j++) if (is(x, i, f[j])) return 1;
    return 0;
}

/* Is the name i one of the names of lo..hi (a, b, ...)? */
static int among(const trans *x, int i, int lo, int hi)
{
    for (; lo < hi; lo++)
	if (is_name(x, lo) && x->t[lo].e - x->t[lo].s == x->t[i].e - x->t[i].s &&
	    !strncmp(x->sql + x->t[lo].s, x->sql + x->t[i].s, (size_t) (x->t[i].e - x->t[i].s))) return 1;
    return 0;
}

/* The mask GROUPING(a, b, ...) of the grouping set lo..hi, for the arguments a..b. */
static long long mask_of(const trans *x, int a, int b, int lo, int hi)
{
    long long m = 0;
    for (; a < b; a++) if (is_name(x, a)) m = 2 * m + !among(x, a, lo, hi);
    return m;
}

/* One SELECT with the items lo..from of the clauses from..end; set (slo..shi) >= 0: one grouping set. */
static void put_items(trans *x, int lo, int hi, int slo, int shi)
{
    int a, b, first = 1;
    for (a = lo; a < hi; a = b + 1, first = 0) {
	int as;
	b = find(x, a, hi, ",");
	as = find(x, a, b, "as");
	if (!first) put(x, ", ");
	if (slo >= 0 && b == a + 1 && is_name(x, a) && !among(x, a, slo, shi)) {
	    put(x, "NULL AS ");
	    emit(x, a, b);
	} else if (slo >= 0 && has_aggregate(x, a, b) && is(x, a, "cast") && is(x, a + 2, "grouping")) {
	    char num[32];
	    snprintf(num, sizeof num, "%lld", mask_of(x, a + 4, x->t[a + 3].m, slo, shi));
	    put(x, num);
	    wrap(x, " ", as, b, NULL);
	} else if (x->d == SQLSERVER && is_bool(x, a, as)) {
	    wrap(x, "CASE WHEN ", a, as, " THEN 1 WHEN NOT (");
	    wrap(x, "", a, as, ") THEN 0 END ");
	    emit(x, as, b);
	} else emit(x, a, b);
	if (b == a + 3 && x->t[a + 1].k == '.' && in(x, MYSQLS | BIT(SQLSERVER)) && column_kind(x, a + 2) == 't') {
	    put(x, " AS ");				/* (the name that the cast hides) */
	    put_name(x, a + 2, 0);
	}
    }
}

static int min2(int a, int b) { return a < b ? a : b; }

static void put_select(trans *x, int lo, int hi)
{
    int from = find(x, lo, hi, "from"), group = find(x, lo, hi, "group"), order = find(x, lo, hi, "order");
    int limit = find(x, lo, hi, "limit"), end = min2(order, limit), items = lo + 1, s, first = 1;
    int distinct = is(x, items, "distinct"), sets = group < hi && is(x, group + 2, "grouping");
    int sets_lo = sets ? group + 5 : 0, sets_hi = sets ? x->t[group + 4].m : 0;
    if (distinct) items++;
    for (s = sets_lo;; s = after(x, s) + 1) {		/* (once, but for the grouping sets of a database without) */
	int split = sets && in(x, NO_SETS), slo = split ? s + 1 : -1, shi = split ? x->t[s].m : -1;
	put(x, first ? "SELECT " : " UNION ALL SELECT ");
	first = 0;
	if (distinct) put(x, "DISTINCT ");
	if (limit < hi && x->d == SQLSERVER) wrap(x, "TOP (", limit + 1, hi, ") ");
	put_items(x, items, min2(from, min2(group, end)), slo, shi);
	if (from < hi) { put(x, " "); emit(x, from, min2(group, end)); }
	if (split) {
	    if (shi > slo) wrap(x, " GROUP BY ", slo, shi, NULL);
	} else if (group < hi && is(x, group + 2, "all")) {
	    int a, b, k = 0;
	    for (a = items; a < from; a = b + 1) {
		b = find(x, a, from, ",");
		if (has_aggregate(x, a, b)) continue;
		wrap(x, k++ ? ", " : " GROUP BY ", a, find(x, a, b, "as"), NULL);
	    }
	} else if (group < hi) { put(x, " "); emit(x, group, end); }
	if (!split || after(x, s) >= sets_hi) break;
    }
    if (order < hi) { put(x, " "); emit(x, order, min2(limit, hi)); }
    if (limit < hi && x->d != SQLSERVER) { put(x, " "); emit(x, limit, hi); }
}

/* (VALUES (a, b), ...) AS t(k, v), from the bracket i: the token after it. */
static int put_values(trans *x, int i)
{
    int end = x->t[i].m, as = end + 1, r, a, b, k, first = 1;
    int cols = as + 2, cend;
    if (!is(x, as, "as") || !is_name(x, as + 1) || cols >= x->n || x->t[cols].k != '(') return i;
    cend = x->t[cols].m;
    if (x->d == SQLITE) {				/* (a UNION has at most 500 parts) */
	char num[32];
	put(x, "(SELECT ");
	for (a = cols + 1, k = 1; a < cend; a += 2, k++) {
	    snprintf(num, sizeof num, "%scolumn%d AS ", k > 1 ? ", " : "", k);
	    wrap(x, num, a, a + 1, NULL);
	}
	wrap(x, " FROM (", i + 1, end, ")) AS ");
	emit(x, as + 1, as + 2);
	return cend + 1;
    }
    if (x->d != MYSQL && x->d != MARIADB && x->d != BIGQUERY) return i;
    put(x, "(");
    for (r = i + 2; r < end; r = after(x, r) + 1) {
	if (!first) put(x, x->d == MYSQL ? ", " : " UNION ALL ");
	else if (x->d == MYSQL) put(x, "VALUES ");
	put(x, x->d == MYSQL ? "ROW(" : "SELECT ");
	for (a = r + 1, k = 0; a < x->t[r].m; a = b + 1, k++) {
	    b = find(x, a, x->t[r].m, ",");
	    if (k) put(x, ", ");
	    emit(x, a, b);
	    if (first && x->d != MYSQL) wrap(x, " AS ", cols + 1 + 2 * k, cols + 2 + 2 * k, NULL);
	}
	if (x->d == MYSQL) put(x, ")");
	first = 0;
    }
    put(x, ") AS ");
    emit(x, as + 1, x->d == MYSQL ? cend + 1 : as + 2);
    return cend + 1;
}

/* A blank before token i, as the source has one? */
static int spaced(const trans *x, int i) { return i > 0 && x->t[i].s > x->t[i - 1].e; }

/* The primary expression at i (a name, a constant, a call or a bracket): the token after it. */
static int primary(const trans *x, int i)
{
    if (is_name(x, i)) {
	while (i + 2 < x->n && x->t[i + 1].k == '.' && is_name(x, i + 2)) i += 2;
	return i + 1 < x->n && x->t[i + 1].k == '(' ? x->t[i + 1].m + 1 : i + 1;
    }
    return after(x, i);
}

static void emit(trans *x, int lo, int hi)
{
    int i = lo, table = 0;				/* table: the next name is that of a table */
    while (i < hi && !x->b.bad) {
	token *t = &x->t[i];
	int next = primary(x, i);
	if (i > lo && spaced(x, i)) put(x, " ");
	if (is(x, i, "select")) { put_select(x, i, hi); return; }
	if (next + 1 < hi && is(x, next, "::") && type_of(x, next + 1)) {
	    put_cast(x, i, next, next + 1);
	    i = next + 2;
	    continue;
	}
	if (in(x, MYSQLS | BIT(SQLSERVER)) && is(x, i, "s") && i + 2 < hi && x->t[i + 1].k == '.' &&
	    column_kind(x, i + 2) == 't' && !x->raw) {	/* (a text column of the source) */
	    x->raw = 1;
	    put_text(x, i, i + 3);
	    x->raw = 0;
	    i += 3;
	    continue;
	}
	if (t->k == 'i') {
	    table = is(x, i, "from") || is(x, i, "join");
	    if (i + 1 < hi && x->t[i + 1].k == '(' && put_function(x, i, i + 2, x->t[i + 1].m)) {
		i = x->t[i + 1].m + 1;
		continue;
	    }
	    if (is(x, i, "materialized") && is(x, i - 1, "as")) { i++; continue; }
	    if (is(x, i, "tablesample")) {		/* TABLESAMPLE n ROWS or p% (method) */
		i++;
		while (i < hi && !is(x, i, "where")) i = after(x, i);
		continue;
	    }
	    if (x->d == SQLSERVER && (is(x, i, "true") || is(x, i, "false"))) {
		put(x, is(x, i, "true") ? "(1 = 1)" : "(1 = 0)");
		i++;
		continue;
	    }
	    if (i > 0 && x->t[i - 1].k == '.') put_name(x, i, 0);
	    else add(x, x->sql + t->s, (size_t) (t->e - t->s));
	    i++;
	    continue;
	}
	if (t->k == 'q') { put_name(x, i, table); table = 0; i++; continue; }
	if (t->k == 's') { put_string(x, i); i++; continue; }
	if (t->k == '(' || t->k == '[') {
	    int j = is(x, i + 1, "values") ? put_values(x, i) : i;
	    table = 0;
	    if (j != i) { i = j; continue; }
	    add(x, x->sql + t->s, 1);
	    emit(x, i + 1, t->m);
	    add(x, x->sql + x->t[t->m].s, 1);
	    i = t->m + 1;
	    continue;
	}
	add(x, x->sql + t->s, (size_t) (t->e - t->s));
	i++;
    }
}

/* ------------------------------------------------------------------------
   Interface
   ------------------------------------------------------------------------ */
/* Plans are enabled per engine only after testing both its aggregate
   semantics and its execution cost. Unknown dialects keep the join. */
int xtx_sql_has_group_covariance(int dialect)
{
    return dialect == DUCKDB;
}

int xtx_sql_dialect(const char *name)
{
    int d;
    for (d = 0; d < NDIALECT; d++) if (!strcmp(name, NAMES[d])) return d;
    return -1;
}

char *xtx_sql_translate(int dialect, const char *sql, int ncol, const char *const *cols, const char *kinds)
{
    trans x;
    char *out = NULL;
    int ok;
    if (dialect < 0 || dialect >= NDIALECT) return NULL;
    memset(&x, 0, sizeof x);
    x.sql = sql;
    x.d = dialect;
    x.ncol = ncol;
    x.cols = cols;
    x.kinds = kinds;
    if (dialect == DUCKDB) add(&x, sql, strlen(sql));
    else {
	ok = xtx_sql_tokenize(sql, &x.t, &x.n);
	if (ok > 0) emit(&x, 0, x.n);
	else if (ok < 0) add(&x, sql, strlen(sql));	/* (the database reports the syntax error) */
	else x.b.bad = 1;
    }
    if (!x.b.bad) {
	out = (char *) xtx_alloc(x.b.n + 1, 1);
	memcpy(out, x.b.p ? x.b.p : "", x.b.n);
	out[x.b.n] = '\0';
    }
    free(x.b.p);
    free(x.t);
    return out;
}
