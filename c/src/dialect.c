/*
 *  XtX core: the statements of remote designs in the SQL of other databases.
 *
 *  Every statement of the package is written in DuckDB's SQL (sql.c and the hosts).  xtx_sql_translate() rewrites one
 *  for another database just before a host sends it, so that the generators know a single dialect and every difference
 *  between databases is in this file.  It reads the SQL that the package writes (and simple expressions of users), not
 *  all of DuckDB's SQL: what it does not know it copies.
 *
 *  Values that a database does not have: SQLite, MySQL and MariaDB have no NaN (it is NULL there, as it is a
 *  missing value of a design), and the last two no infinity (an expression that gives one is an error, never a
 *  missing value: see INF_ERROR).
 */

#include <limits.h>
#include "xtx_sbuf.h"

enum { DUCKDB, POSTGRES, SQLITE, MYSQL, MARIADB, SPARK, TRINO, BIGQUERY, NDIALECT };
static const char *const NAMES[NDIALECT] = {"duckdb", "postgres", "sqlite", "mysql", "mariadb", "spark", "trino",
					    "bigquery"};

/* Overflow raises an error in MySQL and MariaDB; the column-free argument is folded only when it is read. */
#define INF_ERROR "EXP(1000)"

#define BIT(d) (1u << (d))
#define MYSQLS (BIT(MYSQL) | BIT(MARIADB))
#define OWN_TEXT (MYSQLS | BIT(POSTGRES) | BIT(SQLITE))	/* a text column compares by a rule of its own */
#define NO_NAN (BIT(SQLITE) | MYSQLS)
#define BACKTICK (MYSQLS | BIT(SPARK) | BIT(BIGQUERY))
#define BOOL_TYPE (BIT(POSTGRES) | BIT(BIGQUERY))	/* has Booleans, without a cast to numbers */
#define NO_SETS (BIT(SQLITE) | MYSQLS)			/* no GROUPING SETS */
#define ONE_GROUPING (BIT(SPARK) | BIT(BIGQUERY))	/* GROUPING() of one column */

typedef xtx_sql_token token;
typedef struct {
    const char *sql, *kinds;
    token *t;
    int n, d, ncol, raw;				/* raw: a text column is in a cast already */
    const char *const *cols;
    int *flag, nflag;					/* the names that a query gives to truth values (see flags()) */
    int read;						/* SQLite: the token after the operand being checked (see checked()) */
    sbuf b;
} trans;

static void add(trans *x, const char *s, size_t len) { sb_add(&x->b, s, len); }
static void put(trans *x, const char *s) { sb_puts(&x->b, s); }
static int in(const trans *x, unsigned set) { return (BIT(x->d) & set) != 0; }

/* ------------------------------------------------------------------------
   Tokens
   ------------------------------------------------------------------------ */
/* ASCII only: the keywords of SQL do not depend on the locale of the session. */
int xtx_sql_lower(int c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; }
static int xtx_sql_alpha(int c) { c = xtx_sql_lower(c); return c >= 'a' && c <= 'z'; }
static int digit(int c) { return c >= '0' && c <= '9'; }
static int blank(int c) { return c == ' ' || (c >= '\t' && c <= '\r'); }
static int name_start(int c) { return xtx_sql_alpha(c) || c == '_' || c >= 128; }
static int name_char(int c) { return name_start(c) || digit(c) || c == '$'; }

/* The tokens of a statement (malloc'ed): 1, 0 when memory runs out, -1 when its brackets or quotes do not match. */
int xtx_sql_tokenize(const char *z, xtx_sql_token **out, int *count)
{
    int i = 0, n = 0, top = -1;
    size_t bytes = strlen(z);
    int len = bytes > INT_MAX || bytes >= SIZE_MAX / sizeof(token) ? -1 : (int) bytes;
    token *tok = len < 0 ? NULL : (token *) malloc((bytes + 1) * sizeof(token));
    *out = tok;
    *count = 0;
    if (!tok) return 0;
    while (i < len) {
	unsigned char c = (unsigned char) z[i];
	token *t = &tok[n];
	int s = i;
	if (blank(c)) { i++; continue; }
	t->m = -1;
	if (c == '-' && z[i + 1] == '-') {
	    /* Keep the newline with the comment so it cannot hide the next clause. */
	    i += 2;
	    while (i < len && z[i] != '\n' && z[i] != '\r') i++;
	    if (i < len) i++;
	    t->k = 'c';
	} else if (c == '/' && z[i + 1] == '*') {
	    i += 2;
	    while (i < len && !(z[i] == '*' && z[i + 1] == '/')) i++;
	    if (i == len) return -1;
	    i += 2;
	    t->k = 'c';
	} else if (c == '\'' || c == '"') {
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
	} else if (digit(c) || (c == '.' && digit(z[i + 1]))) {
	    while (i < len && (xtx_sql_alpha((unsigned char) z[i]) || digit(z[i]) || z[i] == '.' ||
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

int xtx_sql_is(const char *z, const xtx_sql_token *t, int n, int i, const char *w)
{
    int k, len = (int) strlen(w);
    if (i < 0 || i >= n || t[i].e - t[i].s != len) return 0;
    for (k = 0; k < len; k++) if (xtx_sql_lower((unsigned char) z[t[i].s + k]) != w[k]) return 0;
    return 1;
}

static int xtx_sql_after(const xtx_sql_token *t, int i) { return (t[i].k == '(' || t[i].k == '[' ? t[i].m : i) + 1; }

int xtx_sql_find(const char *z, const xtx_sql_token *t, int n, int lo, int hi, const char *w)
{
    int i, depth = 0;
    for (i = lo; i < hi; i = xtx_sql_after(t, i)) {
	if (!depth && xtx_sql_is(z, t, n, i, w)) return i;
	if (xtx_sql_is(z, t, n, i, "case")) depth++;
	else if (xtx_sql_is(z, t, n, i, "end")) depth--;
    }
    return hi;
}

static int is(const trans *x, int i, const char *w) { return xtx_sql_is(x->sql, x->t, x->n, i, w); }
static int is_name(const trans *x, int i) { return i >= 0 && i < x->n && (x->t[i].k == 'i' || x->t[i].k == 'q'); }
static int after(const trans *x, int i) { return xtx_sql_after(x->t, i); }
static int find(const trans *x, int lo, int hi, const char *w) { return xtx_sql_find(x->sql, x->t, x->n, lo, hi, w); }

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

/* A token is one identifier. Hosts quote qualified names component by component. */
static void put_name(trans *x, int i)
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
    quoted(x, raw, n);
    free(raw);
}

/* The name of token i as a part of a string. */
static void put_literal(trans *x, int i)
{
    int k, q = x->t[i].k == 'q';
    for (k = x->t[i].s + q; k < x->t[i].e - q; k++) {
	if (q && x->sql[k] == '"') k++;
	else if (x->sql[k] == '\'') put(x, "'");
	add(x, x->sql + k, 1);
    }
}

/* A blank before token i, as the source has one? */
static int spaced(const trans *x, int i) { return i > 0 && x->t[i].s > x->t[i - 1].e; }

/* A string.  With a backslash it is written in hexadecimal in MySQL and MariaDB and as E'...' in PostgreSQL, where a
   setting of the session decides what a backslash is in an ordinary string. */
static void put_string(trans *x, int i)
{
    const char *s = x->sql + x->t[i].s;
    int len = x->t[i].e - x->t[i].s, k, slash = memchr(s, '\\', (size_t) len) != NULL;
    if (slash && in(x, MYSQLS)) {
	char hex[3];
	put(x, "_utf8mb4 X'");
	for (k = 1; k < len - 1; k++) {
	    snprintf(hex, sizeof hex, "%02X", (unsigned) (unsigned char) s[k]);
	    add(x, hex, 2);
	    if (s[k] == '\'') k++;
	}
	put(x, "'");
	return;
    }
    if (slash && x->d == POSTGRES && (spaced(x, i) || !is(x, i - 1, "e"))) put(x, "E");
    else if (!in(x, BIT(SPARK) | BIT(BIGQUERY))) { add(x, s, (size_t) len); return; }
    put(x, "'");
    for (k = 1; k < len - 1; k++) {
	if (s[k] == '\\') put(x, "\\\\");
	else if (s[k] == '\'') { put(x, x->d == POSTGRES ? "''" : "\\'"); k++; }
	else add(x, s + k, 1);
    }
    put(x, "'");
}

static const char *type_of(const trans *x, int i)
{
    static const char *const dbl[] = {"DOUBLE", "DOUBLE PRECISION", "REAL", "DOUBLE", "DOUBLE", "DOUBLE", "DOUBLE",
				      "FLOAT64"};
    static const char *const big[] = {"BIGINT", "BIGINT", "INTEGER", "SIGNED", "SIGNED", "BIGINT", "BIGINT", "INT64"};
    if (is(x, i, "double")) return dbl[x->d];
    if (is(x, i, "varchar")) return "VARCHAR";	/* (see put_text()) */
    if (is(x, i, "bigint") || is(x, i, "integer")) return big[x->d];
    return NULL;
}

static void emit(trans *x, int lo, int hi);
static void wrap(trans *x, const char *before, int lo, int hi, const char *behind);
static void put_double(trans *x) { put(x, in(x, BIT(POSTGRES)) ? "DOUBLE PRECISION" : x->d == SQLITE ? "REAL" :
				       x->d == BIGQUERY ? "FLOAT64" : "DOUBLE"); }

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
    for (k = 0; k < x->nflag; k++)
	if (x->t[x->flag[k]].e - x->t[x->flag[k]].s == x->t[i].e - x->t[i].s &&
	    !strncmp(x->sql + x->t[x->flag[k]].s, x->sql + x->t[i].s, (size_t) (x->t[i].e - x->t[i].s))) return 'b';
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

/* The names of truth values, "x > 2 AS name": a query around that one can cast the name to a number.  From the last
   token, since a query is after those that read it (but for common table expressions, hence the repetition). */
static void flags(trans *x)
{
    int i, a, n;
    x->flag = (int *) malloc((size_t) (x->n + 1) * sizeof(int));
    if (!x->flag) { x->b.bad = 1; return; }
    do {
	n = x->nflag;
	for (i = x->n - 2; i > 0; i--) {
	    if (!is(x, i, "as") || !is_name(x, i + 1) || column_kind(x, i + 1)) continue;
	    for (a = i; a > 0; a--) {			/* a: the start of the item */
		const token *t = &x->t[a - 1];
		if (t->k == ',' || t->k == '(' || is(x, a - 1, "select") || is(x, a - 1, "from")) break;
		if (t->k == ')' || t->k == ']') a = t->m + 1;
	    }
	    if (a > 0 && (x->t[a - 1].k == ',' || is(x, a - 1, "select")) && is_bool(x, a, i)) x->flag[x->nflag++] = i + 1;
	}
    } while (x->nflag > n);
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
    if (in(x, MYSQLS)) { put(x, INF_ERROR); return; }
    put(x, minus ? "CAST('-Infinity' AS " : "CAST('Infinity' AS ");
    put_double(x);
    put(x, ")");
}

/* The text of the expression lo..hi, compared byte by byte: some databases ignore case, or blanks at the end. */
static void put_text(trans *x, int lo, int hi)
{
    int raw = x->raw;
    x->raw = 1;						/* (one cast, not a cast of a cast) */
    wrap(x, "CAST(", lo, hi, x->d == POSTGRES ? " AS TEXT) COLLATE \"C\"" : x->d == SQLITE ? " AS TEXT) COLLATE BINARY" :
	 x->d == MYSQL ? " AS CHAR CHARACTER SET utf8mb4) COLLATE utf8mb4_0900_bin" :
	 x->d == MARIADB ? " AS CHAR CHARACTER SET utf8mb4) COLLATE utf8mb4_nopad_bin" :
	 in(x, BIT(SPARK) | BIT(BIGQUERY)) ? " AS STRING)" : " AS VARCHAR)");
    x->raw = raw;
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
	if (v == 4 && in(x, MYSQLS)) {		/* a literal: no rounding by a decimal type */
	    const char *s = x->sql + x->t[l].s + 1;
	    int n = x->t[l].e - x->t[l].s - 2, k, e = 0;
	    for (k = 0; k < n; k++) e |= s[k] == 'e' || s[k] == 'E';
	    put(x, "(");
	    add(x, s, (size_t) n);
	    put(x, e ? ")" : "e0)");
	    return;
	}
    }
    if (!is(x, type, "varchar") && in(x, BOOL_TYPE) && is_bool(x, l, h)) {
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
	if (in(x, MYSQLS)) self(x, lo, hi, "=");
	else if (d == SQLITE) wrap(x, "(abs(", lo, hi, ") < 9e999)");
	else if (d == TRINO) wrap(x, "is_finite(", lo, hi, ")");
	else if (d == BIGQUERY) { wrap(x, "(NOT (IS_INF(", lo, hi, ") OR "); wrap(x, "IS_NAN(", lo, hi, ")))"); }
	else { wrap(x, "(abs(", lo, hi, ") < "); put_inf(x, 0); put(x, ")"); }	/* (NaN is the largest) */
	return 1;
    }
    if (is(x, i, "isinf")) {
	if (in(x, MYSQLS)) self(x, lo, hi, "<>");
	else if (d == TRINO) wrap(x, "is_infinite(", lo, hi, ")");
	else if (d == BIGQUERY) wrap(x, "IS_INF(", lo, hi, ")");
	else { wrap(x, "(abs(", lo, hi, ") = "); put_inf(x, 0); put(x, ")"); }
	return 1;
    }
    if (is(x, i, "log2") && in(x, BIT(POSTGRES) | BIT(BIGQUERY))) {
	if (d == POSTGRES) wrap(x, "(ln(", lo, hi, ") / 0.6931471805599453094e0)");
	else wrap(x, "LOG(", lo, hi, ", 2)");
	return 1;
    }
    if (d == SQLITE && (is(x, i, "log2") || is(x, i, "ln"))) {	/* (some builds have only log(), of base 10 or e) */
	wrap(x, "(log(", lo, hi, is(x, i, "ln") ? ") / log(2.718281828459045235))" : ") / log(2.0))");
	return 1;
    }
    if (is(x, i, "log") && c == hi && in(x, BIT(SQLITE) | MYSQLS | BIT(SPARK) | BIT(TRINO) | BIT(BIGQUERY))) {
	wrap(x, "LOG10(", lo, hi, ")");			/* (log() is the natural one there, or in some builds, or takes two arguments) */
	return 1;
    }
    if (d == POSTGRES && (is(x, i, "exp") || is(x, i, "sqrt"))) {	/* (errors where the result is 0, infinite or NaN) */
	int e = is(x, i, "exp");
	wrap(x, e ? "exp((" : "sqrt((", lo, hi, ") * CASE WHEN (");
	wrap(x, "", lo, hi, e ? ") BETWEEN -745 AND 709.782712893384 THEN 1 ELSE " : ") >= 0 THEN 1 ELSE ");
	if (e) put_inf(x, 0); else put_nan(x);
	put(x, " END)");
	return 1;
    }
    if (d == SQLITE && is(x, i, "sqrt")) {	/* (some builds stop where the result is NaN, which is NULL there) */
	wrap(x, "sqrt(CASE WHEN (", lo, hi, ") >= 0 THEN ");
	wrap(x, "", lo, hi, " END)");
	return 1;
    }
    /* A sum that is NaN is NULL in SQLite, but total() of no rows is 0.  The product makes MySQL and MariaDB look at
       the result of the sum: one that overflows is 0 there without it. */
    if (d == SQLITE && is(x, i, "coalesce") && is(x, lo, "sum") && x->t[lo + 1].k == '(' && x->t[lo + 1].m == c - 1 &&
	c + 2 == hi && is(x, c + 1, "0")) {
	wrap(x, "TOTAL(", lo + 2, c - 1, ")");
	return 1;
    }
    if (in(x, MYSQLS) && (is(x, i, "sum") || is(x, i, "avg"))) {
	wrap(x, is(x, i, "sum") ? "1e0 * SUM(" : "1e0 * AVG(", lo, hi, ")");
	return 1;
    }
    if (is(x, i, "pow") && c < hi) {
	wrap(x, "POWER(", lo, c, ", ");
	emit(x, c + 1, hi);
	put(x, ")");
	return 1;
    }
    if (d == SQLITE && (is(x, i, "greatest") || is(x, i, "least"))) {
	/* With one argument max/min would aggregate all the rows. */
	wrap(x, c == hi ? "(" : is(x, i, "greatest") ? "max(" : "min(", lo, hi, ")");
	return 1;
    }
    if (is(x, i, "nullif") && c < hi && in(x, BIT(TRINO) | BIT(BIGQUERY)) && is_nan_cast(x, c + 1, hi)) {
	wrap(x, d == TRINO ? "(CASE WHEN is_nan(" : "(CASE WHEN IS_NAN(", lo, c, ") THEN NULL ELSE ");
	wrap(x, "", lo, c, " END)");			/* (NaN is not equal to NaN there) */
	return 1;
    }
    if (is(x, i, "nullif") && c < hi && in(x, NO_NAN) && is_nan_cast(x, c + 1, hi)) {
	wrap(x, "(", lo, c, ")");
	return 1;
    }
    if (is(x, i, "error") && is(x, lo, "concat") && x->t[lo + 1].k == '(' && x->t[lo + 1].m == hi - 1) {
	/* error(concat(a, b)): PostgreSQL and SQLite have no such function, but show a text that is not a number, or not
	   a path.  MySQL and MariaDB cannot show it: the number tells this error from INF_ERROR. */
	static const char *const f[NDIALECT] = {NULL, "CAST((", "json_extract('{}', ", NULL, NULL, "raise_error(concat(",
	    "fail(concat(", "ERROR(CONCAT("};
	int m = find(x, lo + 2, hi - 1, ",");
	if (in(x, MYSQLS)) { put(x, "EXP(1001)"); return 1; }
	wrap(x, f[d], lo + 2, m, in(x, BIT(POSTGRES) | BIT(SQLITE)) ? " || " : ", ");
	emit(x, m + 1, hi - 1);
	put(x, d == POSTGRES ? ") AS DOUBLE PRECISION)" : d == SQLITE ? ")" : "))");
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
    static const char *const f[] = {"sum", "count", "min", "max", "avg", "grouping", NULL};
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

/* The key lo..hi in the grouping sets sets_lo..sets_hi that have it, NULL in the others, by the number xtx_set.i of the set
   of the row. */
static void put_key(trans *x, int lo, int hi, int sets_lo, int sets_hi)
{
    int s, i = 0, any = 0;
    put(x, "CASE WHEN xtx_set.i IN (");
    for (s = sets_lo; s < sets_hi; s = after(x, s) + 1, i++)
	if (among(x, lo, s + 1, x->t[s].m)) sb_printf(&x->b, any++ ? ", %d" : "%d", i);
    if (!any) put(x, "NULL");
    wrap(x, ") THEN ", lo, hi, " END");
}

/* The items lo..hi of the SELECT of all the grouping sets sets_lo..sets_hi, as put_items() writes those of one. */
static void put_all_items(trans *x, int lo, int hi, int sets_lo, int sets_hi)
{
    int a, b, s, i;
    for (a = lo; a < hi; a = b + 1) {
	b = find(x, a, hi, ",");
	if (a > lo) put(x, ", ");
	if (b == a + 1 && is_name(x, a)) {
	    put_key(x, a, b, sets_lo, sets_hi);
	    wrap(x, " AS ", a, b, NULL);
	} else if (has_aggregate(x, a, b) && is(x, a, "cast") && is(x, a + 2, "grouping")) {
	    put(x, "CASE xtx_set.i");
	    for (s = sets_lo, i = 0; s < sets_hi; s = after(x, s) + 1, i++)
		sb_printf(&x->b, " WHEN %d THEN %lld", i, (long long) mask_of(x, a + 4, x->t[a + 3].m, s + 1, x->t[s].m));
	    wrap(x, " END ", find(x, a, b, "as"), b, NULL);
	} else emit(x, a, b);
    }
}

/* Does the statement name a table that the R package made, as "xtx_lookup_0000000a..."? */
static int own_table(const trans *x)
{
    int i;
    for (i = 0; i < x->n; i++) {
	const char *s = x->sql + x->t[i].s;
	if (x->t[i].k != 'q' || strncmp(s, "\"xtx_", 5)) continue;
	s += 5;
	s += strspn(s, "abcdefghijklmnopqrstuvwxyz");
	if (*s == '_' && strspn(s + 1, "0123456789abcdef") >= 8) return 1;
    }
    return 0;
}

/* MySQL has no grouping sets, and refuses a statement that names a temporary table twice, also in a WITH, as a UNION of one
   SELECT per set does.  Then each row is there once for each set, which takes 1.5 times as long as the UNION. */
static void put_sets(trans *x, int items, int from, int group, int sets_lo, int sets_hi)
{
    int where = find(x, from, group, "where"), s, i;
    put(x, "SELECT ");
    put_all_items(x, items, from, sets_lo, sets_hi);
    wrap(x, " ", from, where, " CROSS JOIN (VALUES ");
    for (s = sets_lo, i = 0; s < sets_hi; s = after(x, s) + 1, i++) sb_printf(&x->b, i ? ", ROW(%d)" : "ROW(%d)", i);
    put(x, ") AS xtx_set(i) ");
    if (where < group) { emit(x, where, group); put(x, " "); }
    put(x, "GROUP BY xtx_set.i");
    for (i = sets_lo; i < sets_hi; i++) {		/* (each key once) */
	if (!is_name(x, i) || among(x, i, sets_lo, i)) continue;
	put(x, ", ");
	put_key(x, i, i + 1, sets_lo, sets_hi);
    }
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
	} else emit(x, a, b);
	if (b == a + 3 && is(x, a, "s") && x->t[a + 1].k == '.' && in(x, OWN_TEXT) && column_kind(x, a + 2) == 't') {
	    put(x, " AS ");				/* (the name that the cast hides) */
	    put_name(x, a + 2);
	}
    }
}

static int min2(int a, int b) { return a < b ? a : b; }

/* The columns s."x" that a SELECT lo..hi casts to a double, each once: their tokens in cols (as many as there are
   tokens). */
static int numeric_columns(const trans *x, int lo, int hi, int *cols)
{
    int i, k, n = 0;
    for (i = lo; i + 1 < hi; i++) {
	int a = i + 2, b;
	if (x->t[i].k == '(' && (is(x, i + 1, "select") || is(x, i + 1, "with"))) { i = x->t[i].m; continue; }
	if (!is(x, i, "cast") || x->t[i + 1].k != '(') continue;
	b = find(x, a, x->t[i + 1].m, "as");
	if (!is(x, b + 1, "double")) continue;
	strip(x, &a, &b);
	if (b != a + 3 || !is(x, a, "s") || x->t[a + 1].k != '.' || x->t[a + 2].k != 'q' ||
	    !strncmp(x->sql + x->t[a + 2].s, "\"__xtx_", 7)) continue;
	for (k = 0; k < n && !among(x, a + 2, cols[k], cols[k] + 1); k++) {}
	if (k == n) cols[n++] = a + 2;
    }
    return n;
}

/* SQLite: an error if the value of lo..hi, read as a number, is a text; the column to name is at token i.  Any cell can be
   text there ('NA', or '' from a CSV file), which a cast to a number and arithmetic read as 0.  A text that is a number
   becomes one in a comparison with a REAL, and another is larger than every number.  json_extract() stops, and quotes
   its path, when that does not start with a dollar. */
static void put_refusal(trans *x, int i, int lo, int hi)
{
    wrap(x, "CASE WHEN ", lo, hi, " > CAST(9e999 AS REAL) THEN json_extract('{}', 'Column `");
    put_literal(x, i);
    wrap(x, "` has the text \"' || substr(", lo, hi, ", 1, 30) || '\" where a number is read: store NULL for a missing "
	 "value') ELSE ");
}

/* The condition lo..hi in SQLite, true for a row where a text decides it: what is read as 0 must not leave out a row
   that put_from() refuses.  Term by term, since another one can leave it out. */
static void put_condition(trans *x, int lo, int hi)
{
    int a = lo, b = hi, k, n, *cols;
    strip(x, &a, &b);
    k = find(x, a, b, "and");
    if (k < b && find(x, a, b, "or") == b && find(x, a, b, "between") == b) {
	/* (one level for all the terms, one per column: before 3.46 the parser of SQLite has a stack of 100) */
	put(x, "(");
	for (;; a = k + 1, k = find(x, a, b, "and")) {
	    put_condition(x, a, k);
	    if (k >= b) break;
	    put(x, " AND ");
	}
	put(x, ")");
	return;
    }
    cols = (int *) malloc(((size_t) (b - a) + 1) * sizeof(int));
    if (!cols) { x->b.bad = 1; return; }
    n = numeric_columns(x, a, b, cols);
    wrap(x, "((", a, b, ")");
    for (k = 0; k < n; k++) wrap(x, " OR ", cols[k] - 2, cols[k] + 1, " > CAST(9e999 AS REAL)");
    put(x, ")");
    free(cols);
}

/* The clauses from..end of a SELECT with the items lo..from in SQLite.  WHERE refuses, once per row, the text of each
   column that the SELECT reads as a number. */
static void put_from(trans *x, int lo, int from, int end)
{
    int stop = find(x, from, end, "union"), where = find(x, from, stop, "where"), n, k;
    int *cols = (int *) malloc(((size_t) (stop - lo) + 1) * sizeof(int));
    if (!cols) { x->b.bad = 1; return; }
    n = numeric_columns(x, lo, stop, cols);
    emit(x, from, n ? where : end);
    if (n && where < stop) { put(x, " WHERE "); put_condition(x, where + 1, stop); }
    if (n) put(x, where < stop ? " AND (" : " WHERE (");	/* (brackets: the depth of an expression has a limit too) */
    for (k = 0; k < n; k++) {
	if (k) put(x, " AND ");
	put_refusal(x, cols[k], cols[k] - 2, cols[k] + 1);
	put(x, "1 END");
    }
    if (n) put(x, ")");
    if (n && stop < end) { put(x, " "); emit(x, stop, end); }
    free(cols);
}

/* The kind of the column of the source that the name i is, as SQLite reads it: 'n' a number, 't' text, 0 none. */
static int own_column(const trans *x, int i)
{
    int k, j, q = x->t[i].k == 'q', n = x->t[i].e - x->t[i].s - 2 * q;
    const char *s = x->sql + x->t[i].s + q;
    if (!is_name(x, i)) return 0;
    for (k = 0; k < x->ncol; k++) {
	const char *b = x->cols[k];
	for (j = 0; j < n && *b && xtx_sql_lower((unsigned char) s[j]) == xtx_sql_lower((unsigned char) *b); j++, b++)
	    if (q && s[j] == '"') j++;
	if (j == n && !*b) return x->kinds[k] == 't' ? 't' : 'n';
    }
    return 0;
}

static int one_of(const trans *x, int i, const char *const *words)
{
    for (; i >= 0 && *words; words++) if (is(x, i, *words)) return 1;
    return 0;
}

/* Functions of numbers, and those that give one of their arguments. */
static const char *const of_numbers[] = {"abs", "acos", "acosh", "asin", "asinh", "atan", "atan2", "atanh", "avg", "ceil",
    "ceiling", "cos", "cosh", "degrees", "exp", "floor", "ln", "log", "log10", "log2", "mod", "pow", "power", "radians",
    "round", "sign", "sin", "sinh", "sqrt", "sum", "tan", "tanh", "total", "trunc", NULL};
static const char *const of_values[] = {"coalesce", "ifnull", "iif", "nullif", "greatest", "least", "min", "max", NULL};

/* Is lo..hi the operand of arithmetic, of a function of numbers or of a cast to a number; with `compared`, also of a
   comparison with something else than a string? */
static int as_number(const trans *x, int lo, int hi, int end, int compared)
{
    int p = lo - 1, open;
    while (p > 0 && hi < end && x->t[p].k == '(' && x->t[p].m == hi && x->t[p - 1].k != 'i') { p--; hi++; }
    if (p >= 0 && strchr("+-*/%", x->t[p].k)) return 1;
    if (hi < end && strchr("+-*/%", x->t[hi].k)) return 1;
    if (hi + 1 < end && (is(x, hi, "::") || (is(x, hi, "as") && p > 0 && is(x, p - 1, "cast"))))
	return is(x, hi + 1, "double") || is(x, hi + 1, "real") || is(x, hi + 1, "integer") || is(x, hi + 1, "bigint") ||
	    is(x, hi + 1, "numeric") || is(x, hi + 1, "float");
    if (compared && p > 0 && (strchr("<>=", x->t[p].k) || (x->t[p].k == 'o' && !is(x, p, "||"))) && x->t[p - 1].k != 's') return 1;
    if (compared && hi + 1 < end && (strchr("<>=", x->t[hi].k) || (x->t[hi].k == 'o' && !is(x, hi, "||")) ||
	is(x, hi, "between")) && x->t[hi + 1].k != 's' && !is(x, hi + 1, "=")) return 1;
    for (open = p; open > 0 && x->t[open].k != '('; open--) {
	if (x->t[open].k == ')' || x->t[open].k == ']') open = x->t[open].m;
	else if (is(x, open, "select")) return 0;
    }
    return open > 0 && (p == open || x->t[p].k == ',') && one_of(x, open - 1, of_numbers);
}

/* The name of the column in s.y or s."y" at token i, or i. */
static int after_source(const trans *x, int i)
{
    int s = is(x, i, "s") || (x->t[i].k == 'q' && x->t[i].e - x->t[i].s == 3 && x->sql[x->t[i].s + 1] == 's');
    return s && i + 2 < x->n && x->t[i + 1].k == '.' && is_name(x, i + 2) ? i + 2 : i;
}

/* The first column that the text of a user names in lo..hi as the value of a CASE or of an argument; -1: none. */
static int own_name(const trans *x, int lo, int hi)
{
    int i, p;
    for (p = lo; p < hi; p = i + 1)
	if (own_column(x, i = after_source(x, p)) == 'n' &&
	    (is(x, p - 1, "then") || is(x, p - 1, "else") || x->t[p - 1].k == ',' || x->t[p - 1].k == '(') &&
	    (is(x, i + 1, "when") || is(x, i + 1, "else") || is(x, i + 1, "end") || x->t[i + 1].k == ',' || x->t[i + 1].k == ')'))
	    return i;
    return -1;
}

/* SQLite: put_from() sees the columns of the terms, which the package writes CAST(s."x" AS DOUBLE).  In the SQL of a
   user, as "y * 2", the check is at the operand: the token after it, or i if nothing is written.  A value that the
   user compares with a string, as in NULLIF(y, 'NA') * 2, is checked after that. */
static int checked(trans *x, int i, int hi)
{
    int next = i + 1, name = i, kind, before = x->read;
    if (i > 0 && x->t[i - 1].k == '.') return i;
    if (is(x, i, "case") || (i + 1 < hi && x->t[i + 1].k == '(' && one_of(x, i, of_values))) {
	next = is(x, i, "case") ? find(x, i + 1, hi, "end") + 1 : x->t[i + 1].m + 1;
	if (next > hi || next == before || (name = own_name(x, i + 1, next - 1)) < 0 || !as_number(x, i, next, x->n, 0)) return i;
    } else {
	name = after_source(x, i);
	next = name + 1;
	if (is(x, i, "s") && x->t[name].k == 'q' && is(x, next, "as") && is(x, next + 1, "double")) return i;	/* (put_from()) */
	kind = own_column(x, name);
	if (!kind || next == before || (next < x->n && (x->t[next].k == '(' || x->t[next].k == '.')) ||
	    !as_number(x, i, next, x->n, kind == 'n')) return i;
    }
    put(x, "(");
    x->read = next;
    put_refusal(x, name, i, next);
    x->read = next;
    emit(x, i, next);
    x->read = before;
    put(x, " END)");
    return next;
}

static void put_select(trans *x, int lo, int hi)
{
    int from = find(x, lo, hi, "from"), group = find(x, lo, hi, "group"), order = find(x, lo, hi, "order");
    int limit = find(x, lo, hi, "limit"), end = min2(order, limit), items = lo + 1, s, first = 1;
    int distinct = is(x, items, "distinct"), sets = group + 4 < hi && is(x, group + 2, "grouping") &&
	x->t[group + 4].k == '(' && x->t[group + 4].m > group + 5;
    int sets_lo = sets ? group + 5 : 0, sets_hi = sets ? x->t[group + 4].m : 0;
    enum { SQLITE_COMPOUND_LIMIT = 500 };
    int count = 0, nested = 0, all = 0;
    /* SQLite limits each compound SELECT to 500 terms by default. Keep
       the same masks and outer ORDER/LIMIT across nested compounds. */
    if (sets && x->d == SQLITE) {
	for (s = sets_lo; s < sets_hi && count <= SQLITE_COMPOUND_LIMIT; s = after(x, s) + 1) count++;
	nested = count > SQLITE_COMPOUND_LIMIT;
	count = 0;
    }
    if (distinct) items++;
    if (sets && x->d == MYSQL && !distinct && own_table(x)) {		/* (the total () has a row where the source has none) */
	for (s = sets_lo; s < sets_hi && x->t[s].k == '(' && x->t[s].m > s + 1; s = after(x, s) + 1) {}
	if ((all = s >= sets_hi)) put_sets(x, items, from, group, sets_lo, sets_hi);
    }
    for (s = sets_lo; !all; s = after(x, s) + 1) {		/* (once, but for the grouping sets of a database without) */
	int split = sets && in(x, NO_SETS), slo = split ? s + 1 : -1, shi = split ? x->t[s].m : -1;
	if (nested && count++ % SQLITE_COMPOUND_LIMIT == 0) {
	    put(x, first ? "SELECT * FROM (" : ") UNION ALL SELECT * FROM (");
	    first = 1;
	}
	put(x, first ? "SELECT " : " UNION ALL SELECT ");
	first = 0;
	if (distinct) put(x, "DISTINCT ");
	put_items(x, items, min2(from, min2(group, end)), slo, shi);
	if (from < hi) {
	    put(x, " ");
	    if (x->d == SQLITE) put_from(x, items, from, min2(group, end)); else emit(x, from, min2(group, end));
	}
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
    if (nested) put(x, ")");
    if (order < hi) { put(x, " "); emit(x, order, min2(limit, hi)); }
    if (limit < hi) { put(x, " "); emit(x, limit, hi); }
}

/* (VALUES (a, b), ...) AS t(k, v), from the bracket i: the token after it. */
static int put_values(trans *x, int i)
{
    int end = x->t[i].m, as = end + 1, r, a, b, k, first = 1;
    int cols = as + 2, cend;
    if (!is(x, as, "as") || !is_name(x, as + 1) || cols >= x->n || x->t[cols].k != '(') return i;
    cend = x->t[cols].m;
    if (x->d == SQLITE) {				/* (a UNION has at most 500 parts) */
	/* For a join, SQLite makes an index of the key only when it has a type and the query is not flattened. */
	const token *key = &x->t[i + 3 + is(x, i + 3, "-")];	/* (a constant of the first row) */
	const char *type = key->k == 's' ? "TEXT" : key->k == 'n' ? "NUMERIC" : NULL;
	char num[64];
	put(x, "(SELECT ");
	for (a = cols + 1, k = 1; a < cend; a += 2, k++) {
	    if (k == 1 && type) snprintf(num, sizeof num, "CAST(column1 AS %s) AS ", type);
	    else snprintf(num, sizeof num, "%scolumn%d AS ", k > 1 ? ", " : "", k);
	    wrap(x, num, a, a + 1, NULL);
	}
	wrap(x, " FROM (", i + 1, end, ") LIMIT -1) AS ");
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

/* The primary expression at i (a name, a constant, a call or a bracket): the token after it. */
static int primary(const trans *x, int i)
{
    static const char *const words[] = {"select", "where", "on", "by", "when", "then", "else", "and", "or", "not", "in",
					"between", "like", NULL};
    int j;
    for (j = 0; words[j]; j++) if (is(x, i, words[j])) return i + 1;
    if (is_name(x, i)) {
	while (i + 2 < x->n && x->t[i + 1].k == '.' && is_name(x, i + 2)) i += 2;
	return i + 1 < x->n && x->t[i + 1].k == '(' ? x->t[i + 1].m + 1 : i + 1;
    }
    return after(x, i);
}

/* The operand of a division at i: the token after its sign, its expression and its casts; hi + 1 if there is none. */
static int divisor(const trans *x, int i, int hi)
{
    while (i < hi && (x->t[i].k == '-' || x->t[i].k == '+' || x->t[i].k == 'c')) i++;
    if (i >= hi) return hi + 1;
    i = is(x, i, "case") ? find(x, i + 1, hi, "end") + 1 : primary(x, i);
    while (i + 1 < hi && (is(x, i, "over") || is(x, i, "filter"))) i = after(x, i + 1);
    while (i + 1 < hi && is(x, i, "::")) i += 2;
    return i;
}

/* Is lo..hi a constant other than 0? */
static int nonzero(const trans *x, int lo, int hi)
{
    const char *s;
    strip(x, &lo, &hi);
    if (hi - lo == 6 && is(x, lo, "cast")) { lo += 2; hi = lo + 1; }
    if (hi != lo + 1 || (x->t[lo].k != 'n' && special(x, lo) != 4)) return 0;
    for (s = x->sql + x->t[lo].s; s < x->sql + x->t[lo].e && xtx_sql_lower(*s) != 'e'; s++)
	if (*s >= '1' && *s <= '9') return 1;
    return 0;
}

/* a / b, at the operator i, whose divisor is lo..hi: a double, as in DuckDB (of two integers a whole number in some
   databases), and infinite or NaN when b is 0 (NULL, a missing value, or an error).  a is written already, so that b
   and a factor of a do it all: a * CASE WHEN b = 0 THEN <infinity> ELSE 1 END / CASE WHEN b = 0 THEN 1 ELSE b END.
   Without infinity the factor, twice, overflows, but for a = 0. */
static void put_division(trans *x, int lo, int hi)
{
    int k;
    if (x->d == TRINO || nonzero(x, lo, hi)) {
	if (in(x, BIT(POSTGRES) | BIT(SQLITE) | BIT(TRINO))) { put(x, "* CAST(1 AS "); put_double(x); put(x, ") "); }
	wrap(x, "/ ", lo, hi, NULL);
	return;
    }
    for (k = 0; k < 1 + (in(x, MYSQLS) != 0); k++) {
	wrap(x, "* CASE WHEN (", lo, hi, ") = 0 THEN ");
	if (in(x, MYSQLS)) put(x, "1e308"); else put_inf(x, 0);
	put(x, " ELSE 1e0 END ");
    }
    if (in(x, MYSQLS)) { wrap(x, "/ (", lo, hi, ")"); return; }
    wrap(x, "/ CASE WHEN (", lo, hi, ") = 0 THEN 1e0 ELSE ");
    wrap(x, "", lo, hi, " END");
}

/* Is token i a slash or a star that touches another one: // or the mark of a comment? */
static int joined(const trans *x, int i)
{
    return i > 0 && i < x->n && !spaced(x, i) && (x->t[i - 1].k == '/' || x->t[i - 1].k == '*') &&
	(x->t[i].k == '/' || x->t[i].k == '*');
}

static void emit(trans *x, int lo, int hi)
{
    int i = lo;
    while (i < hi && !x->b.bad) {
	token *t = &x->t[i];
	int next = primary(x, i);
	if (i > lo && spaced(x, i)) put(x, " ");
	if (is(x, i, "select")) { put_select(x, i, hi); return; }
	if (x->d == SQLITE && x->ncol && is_name(x, i)) {
	    int j = checked(x, i, hi);
	    if (j > i) { i = j; continue; }
	}
	if (next + 1 < hi && is(x, next, "::") && type_of(x, next + 1)) {
	    put_cast(x, i, next, next + 1);
	    i = next + 2;
	    continue;
	}
	if (in(x, OWN_TEXT) && is(x, i, "s") && i + 2 < hi && x->t[i + 1].k == '.' &&
	    column_kind(x, i + 2) == 't' && !x->raw) {	/* (a text column of the source) */
	    put(x, "(");
	    put_text(x, i, i + 3);
	    put(x, ")");
	    i += 3;
	    continue;
	}
	if (t->k == 'i') {
	    if (i + 1 < hi && x->t[i + 1].k == '(' && put_function(x, i, i + 2, x->t[i + 1].m)) {
		i = x->t[i + 1].m + 1;
		continue;
	    }
	    if (is(x, i, "materialized") && is(x, i - 1, "as") &&
		!(x->d == SQLITE && is(x, i - 2, "__xtx_values"))) { i++; continue; }
	    if (is(x, i, "view") && is(x, i - 1, "temporary") && in(x, MYSQLS)) { put(x, "TABLE"); i++; continue; }
	    if (i > 0 && x->t[i - 1].k == '.') put_name(x, i);
	    else add(x, x->sql + t->s, (size_t) (t->e - t->s));
	    i++;
	    continue;
	}
	if (t->k == 'q') { put_name(x, i); i++; continue; }
	if (t->k == 's') { put_string(x, i); i++; continue; }
	if (t->k == '(' || t->k == '[') {
	    int j = is(x, i + 1, "values") ? put_values(x, i) : i;
	    if (j != i) { i = j; continue; }
	    add(x, x->sql + t->s, 1);
	    emit(x, i + 1, t->m);
	    add(x, x->sql + x->t[t->m].s, 1);
	    i = t->m + 1;
	    continue;
	}
	if (t->k == '/' && !joined(x, i) && !joined(x, i + 1) && (next = divisor(x, i + 1, hi)) <= hi) {
	    put_division(x, i + 1, next);
	    i = next;
	    continue;
	}
	add(x, x->sql + t->s, (size_t) (t->e - t->s));
	i++;
    }
}

/* ------------------------------------------------------------------------
   Interface
   ------------------------------------------------------------------------ */
int xtx_sql_dialect(const char *name)
{
    int d;
    for (d = 0; d < NDIALECT; d++) if (!strcmp(name, NAMES[d])) return d;
    return -1;
}

int xtx_sql_has_sets(const char *name)
{
    int d = name ? xtx_sql_dialect(name) : DUCKDB;
    return d < 0 || !(BIT(d) & NO_SETS);
}

char *xtx_sql_translate(int dialect, const char *sql, int ncol, const char *const *cols, const char *kinds)
{
    trans x;
    char *out;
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
	if (ok > 0 && in(&x, BOOL_TYPE)) flags(&x);
	if (ok > 0) emit(&x, 0, x.n);
	else if (ok < 0) add(&x, sql, strlen(sql));	/* (the database reports the syntax error) */
	else x.b.bad = 1;
    }
    out = sb_take(&x.b);
    free(x.t);
    free(x.flag);
    return out;
}
