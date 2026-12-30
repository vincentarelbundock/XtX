/*
 *  XtX core: several statements of remote designs as fewer, without repeated sums.
 *
 *  The statements of the package that sum over rows have two forms, written by sql.c and by the hosts:
 *
 *    WITH b AS (SELECT <expr> AS <name>, ... FROM (<source>) AS s WHERE <filter>) SELECT <keys>, <sums> FROM b
 *    SELECT <keys>, <sums> FROM (<source>) AS s WHERE <filter>
 *
 *  each with a GROUP BY when it has keys, or GROUPING SETS of them.  xtx_sql_fuse() reads them back, puts those with
 *  the same rows together, and writes one statement for each set of keys (or for several, when their cells are
 *  few: the host sums the cells of a statement again to those of each request).  A sum that several statements have
 *  is computed once.  Two sources are
 *  the same rows when one adds columns or lookup tables to the other: SELECT s.*, <columns> FROM (<source>) AS s
 *  LEFT JOIN <lookup>, which has a row per row of its source.
 *
 *  Expressions are compared by the number of their text (intern()), with the names of the columns that a statement
 *  or its source adds replaced by their expressions, and without redundant brackets and casts.  What does not have
 *  one of the two forms is left alone: a statement is never changed on a guess.
 */

#include <ctype.h>
#include <limits.h>
#include "xtx_sbuf.h"

#define REF '\001'		/* in a normal form: REF id END, an expression (in brackets); ARG id END, the arguments of */
#define ARG '\003'		/* a function */
#define END '\002'

typedef struct { const char *sql; xtx_sql_token *t; int n; } source;	/* a statement and its tokens */
typedef struct { int lo, as; int name; } item;				/* <lo..as> AS <name> (tokens; name -1: none) */
typedef struct { char *name; int id, level; } binding;			/* a column, its expression, the level that adds it */

typedef struct {
    source q;
    int ok, root_lo, root_hi, where_lo, where_hi, grouped;
    int nbase, nitem, nstep;
    item *base, *items;
    int *steps;			/* the levels of the source, outermost first: the token of each SELECT */
    int rows, group;		/* its rowset, its statement */
    int *key;			/* of each item: 1 a key, 0 a sum */
    int *id;			/* the expression of each item */
    int *raw;			/* of each key: the column it is grouped by (a token, then its expression) */
    int *fn, *col, *null;	/* its function (XTX_FUSE_SUM, ...), its column and that of "is it NULL?", or -1 */
    int nkey;
    int nset, *set, *mask;	/* grouping sets: is item j in set s, set[s * nitem + j]; GROUPING() of each set */
    char *own;			/* its text, when it is not the caller's */
    double *cells;		/* of each item that is a key: its number of values, or -1 */
} request;

typedef struct {			/* requests on the same rows */
    char *root, *where;
    int nstep, ncol;
    char **step;			/* " <columns> FROM (" ... ") AS s <join>" of each level, innermost first */
    char **items, **join;
    binding *col;
} rowset;

typedef struct {			/* a statement */
    int rows, nkey, nagg, npool, members;
    int fixed;				/* has values that cannot be summed again: no other keys */
    int sets;				/* a request (from 1) whose grouping sets the statement has; 0: none */
    int *key, *raw;			/* the expressions of the keys, and those they are grouped by */
    double *cell;
    size_t items;                  /* upper bound on the number of sums before sharing */
    int *aggid;
    int *read;				/* of each level of the source: 1 if the statement needs it */
    int *pool;				/* the expressions of the rows, and their SQL */
    char **poolsql;
    char *sql;
} group;

struct xtx_sql_fusion {
    int n, nr, ng, nintern, bad;
    request *r;
    rowset *rs;
    group *g;
    char **intern;
    int nhash, *hash, *chain;
    char **names;			/* column names of the requests (accessor) */
    int nnames;
};
typedef struct xtx_sql_fusion fusion;

/* ------------------------------------------------------------------------
   Memory and text
   ------------------------------------------------------------------------ */
static void *grow(fusion *f, void *p, int n, size_t size)	/* room for one more after n (powers of two) */
{
    void *q;
    if (n > 0 && (n & (n - 1))) return p;
    q = realloc(p, (size_t) (n > 0 ? 2 * n : 1) * size);
    if (!q) f->bad = 1;
    return q ? q : p;
}

#define PUSH(f, a, n, v) do { (a) = grow(f, a, n, sizeof *(a)); if (!(f)->bad) (a)[(n)++] = (v); } while (0)

/* PUSH() of a column, whose name goes with it. */
static void push_binding(fusion *f, binding **a, int *n, binding b)
{
    PUSH(f, *a, *n, b);
    if (f->bad) free(b.name);
}

static void add(fusion *f, sbuf *b, const char *s, size_t len)
{
    if (!f->bad) sb_add(b, s, len);
    if (b->bad) f->bad = 1;
}

static void put(fusion *f, sbuf *b, const char *s) { add(f, b, s, strlen(s)); }

static void putnum(fusion *f, sbuf *b, const char *before, int k, const char *after)
{
    char num[64];
    snprintf(num, sizeof num, "%s%d%s", before, k, after);
    put(f, b, num);
}

static void putref(fusion *f, sbuf *b, char mark, int k)
{
    char m[2] = {0, 0}, e[2] = {END, 0};
    m[0] = mark;
    putnum(f, b, m, k, e);
}

static char *finish(fusion *f, sbuf *b)		/* the text, never NULL unless memory ran out */
{
    add(f, b, "", 0);
    if (f->bad) { free(b->p); b->p = NULL; }
    return b->p;
}

/* The number of a text: the same for the same text. */
static int intern(fusion *f, char *s)
{
    unsigned h = 5381;
    const char *c;
    int i;
    if (!s) return 0;
    for (c = s; *c; c++) h = h * 33u + (unsigned char) *c;
    if (f->nhash) for (i = f->hash[h % (unsigned) f->nhash]; i >= 0; i = f->chain[i])
	if (!strcmp(f->intern[i], s)) { free(s); return i; }
    if (f->nintern >= f->nhash) {
	int m = f->nhash ? 2 * f->nhash : 1024, *hh = (int *) malloc((size_t) m * sizeof(int));
	int *cc = (int *) realloc(f->chain, (size_t) m * sizeof(int));
	char **ss = (char **) realloc(f->intern, (size_t) m * sizeof(char *));
	if (cc) f->chain = cc;
	if (ss) f->intern = ss;
	if (!hh || !cc || !ss) { free(hh); free(s); f->bad = 1; return 0; }
	free(f->hash);
	f->hash = hh;
	f->nhash = m;
	for (i = 0; i < m; i++) hh[i] = -1;
	for (i = 0; i < f->nintern; i++) {
	    unsigned g = 5381;
	    for (c = f->intern[i]; *c; c++) g = g * 33u + (unsigned char) *c;
	    g %= (unsigned) m;
	    cc[i] = hh[g];
	    hh[g] = i;
	}
    }
    h %= (unsigned) f->nhash;
    f->intern[f->nintern] = s;
    f->chain[f->nintern] = f->hash[h];
    f->hash[h] = f->nintern;
    return f->nintern++;
}

/* ------------------------------------------------------------------------
   Reading a statement
   ------------------------------------------------------------------------ */
static int is(const source *q, int i, const char *w) { return xtx_sql_is(q->sql, q->t, q->n, i, w); }
static int is_name(const source *q, int i) { return i >= 0 && i < q->n && (q->t[i].k == 'i' || q->t[i].k == 'q'); }
static int opens(const source *q, int i) { return i < q->n && (q->t[i].k == '(' || q->t[i].k == '['); }
static int after(const source *q, int i) { return xtx_sql_after(q->t, i); }
static int find(const source *q, int lo, int hi, const char *w) { return xtx_sql_find(q->sql, q->t, q->n, lo, hi, w); }
static int has(const source *q, int lo, int hi, const char *w) { return find(q, lo, hi, w) < hi; }

static char *copy(fusion *f, const source *q, int lo, int hi)	/* the text of the tokens lo..hi */
{
    sbuf b = {0};
    if (hi > lo) add(f, &b, q->sql + q->t[lo].s, (size_t) (q->t[hi - 1].e - q->t[lo].s));
    return finish(f, &b);
}

static char *name_of(fusion *f, const source *q, int i)	/* a name, without its quotes */
{
    sbuf b = {0};
    int k;
    if (q->t[i].k == 'i') return copy(f, q, i, i + 1);
    for (k = q->t[i].s + 1; k < q->t[i].e - 1; k++) {
	add(f, &b, q->sql + k, 1);
	if (q->sql[k] == '"') k++;
    }
    return finish(f, &b);
}

/* The items lo..hi of a SELECT; 0 if one has no name and is not a name itself. */
static int read_items(fusion *f, const source *q, int lo, int hi, item **out, int *n)
{
    int a, b;
    for (a = lo; a < hi; a = b + 1) {
	item x;
	b = find(q, a, hi, ",");
	x.lo = a;
	x.as = find(q, a, b, "as");
	if (x.as == b) {			/* a column with its own name */
	    if (b != a + 1 || !is_name(q, a)) return 0;
	    x.name = a;
	} else {
	    if (x.as + 2 != b || !is_name(q, x.as + 1) || x.as == a) return 0;
	    x.name = x.as + 1;
	}
	PUSH(f, *out, *n, x);
	if (f->bad) return 0;
    }
    return *n > 0;
}

/* Do the items lo..hi of a level of the source add only columns that the package named, __xtx_...? */
static int own_names(fusion *f, const source *q, int lo, int hi)
{
    item *it = NULL;
    int n = 0, i, ok = read_items(f, q, lo, hi, &it, &n);
    for (i = 0; i < n && ok; i++) {
	char *s = name_of(f, q, it[i].name);
	ok = s && !strncmp(s, "__xtx_", 6);
	free(s);
    }
    free(it);
    return ok;
}

/* Is lo..hi nothing, or LEFT JOIN <table> AS l ON <condition> ... of the package's lookups: a table with one row per
   key (l, a table that it made; xtx_p<j>, the VALUES of a prediction)? */
static int lookups(const source *q, int lo, int hi)
{
    static const char *const no[] = {"where", "group", "order", "limit", "union", "having", NULL};
    int i, j;
    for (i = 0; no[i]; i++) if (has(q, lo, hi, no[i])) return 0;
    while (lo < hi) {
	int name;
	if (!is(q, lo, "left") || !is(q, lo + 1, "join")) return 0;
	j = lo + 2;
	if (!is_name(q, j) && !(opens(q, j) && is(q, j + 1, "values"))) return 0;
	j = after(q, j);
	name = j + 1;
	if (!is(q, j, "as") || !(is(q, name, "l") || (name < q->n && q->t[name].e - q->t[name].s > 5 &&
						      !strncmp(q->sql + q->t[name].s, "xtx_p", 5)))) return 0;
	lo = find(q, name, hi, "left");
	if (has(q, name, lo, "join")) return 0;
    }
    return 1;
}

/* FROM (<source>) AS s WHERE <filter>, from the token `from` to hi. */
static int read_from(fusion *f, request *r, int from, int hi)
{
    const source *q = &r->q;
    int open = from + 1, close, lo;
    if (!is(q, from, "from") || !opens(q, open)) return 0;
    close = q->t[open].m;
    if (!is(q, close + 1, "as") || !is(q, close + 2, "s") || !is(q, close + 3, "where")) return 0;
    r->where_lo = close + 4;
    r->where_hi = hi;
    if (r->where_lo >= hi || has(q, r->where_lo, hi, "order") || has(q, r->where_lo, hi, "limit") ||
	has(q, r->where_lo, hi, "union") || has(q, r->where_lo, hi, "having")) return 0;
    for (lo = open + 1;;) {			/* the levels that add columns */
	int items = lo + 5, fr, in, end;
	r->root_lo = lo;
	r->root_hi = close;
	if (!(is(q, lo, "select") && is(q, lo + 1, "s") && is(q, lo + 2, ".") && is(q, lo + 3, "*") && is(q, lo + 4, ",")))
	    break;
	fr = find(q, items, close, "from");
	in = fr + 1;
	if (fr >= close || !opens(q, in)) break;
	end = q->t[in].m;
	if (!is(q, end + 1, "as") || !is(q, end + 2, "s")) break;
	if (!own_names(f, q, items, fr) || !lookups(q, end + 3, close)) break;
	PUSH(f, r->steps, r->nstep, lo);
	if (f->bad) return 0;
	lo = in + 1;
	close = end;
    }
    return 1;
}

static int aggregate_name(const source *q, int i)
{
    return is(q, i, "sum") || is(q, i, "count") || is(q, i, "min") || is(q, i, "max") || is(q, i, "avg") ||
	is(q, i, "grouping") || is(q, i, "approx_count_distinct") || is(q, i, "any_value") || is(q, i, "first") ||
	is(q, i, "last") || is(q, i, "median") || is(q, i, "string_agg") || is(q, i, "list") || is(q, i, "over");
}

/* Does lo..hi call an aggregate (or have a subquery)? */
static int aggregates(const source *q, int lo, int hi)
{
    for (; lo < hi; lo++)
	if (is(q, lo, "select") || (q->t[lo].k == 'i' && lo + 1 < hi && q->t[lo + 1].k == '(' && aggregate_name(q, lo)))
	    return 1;
    return 0;
}

/* The function of the aggregate lo..hi, SUM(x), COUNT(x), MIN(x), MAX(x) or COALESCE(SUM(x), 0): 0 for another. */
static int aggregate(const source *q, int lo, int hi)
{
    int fn, c, a, b;
    while (lo < hi && q->t[lo].k == '(' && q->t[lo].m == hi - 1) { lo++; hi--; }
    c = find(q, lo, hi, "-");
    if (c > lo && c < hi) {			/* COUNT(*) - COUNT(x) */
	a = aggregate(q, lo, c);
	b = aggregate(q, c + 1, hi);
	return a == XTX_FUSE_SUM0 && b == a ? a : 0;
    }
    if (hi - lo < 4 || q->t[lo].k != 'i' || q->t[lo + 1].k != '(' || q->t[lo + 1].m != hi - 1) return 0;
    if (is(q, lo, "coalesce")) {
	c = find(q, lo + 2, hi - 1, ",");
	return c + 2 == hi - 1 && is(q, c + 1, "0") && aggregate(q, lo + 2, c) == XTX_FUSE_SUM ? XTX_FUSE_SUM0 : 0;
    }
    fn = is(q, lo, "sum") ? XTX_FUSE_SUM : is(q, lo, "count") ? XTX_FUSE_SUM0 :
	is(q, lo, "min") || is(q, lo, "max") ? XTX_FUSE_VALUE : 0;
    if (!fn || is(q, lo + 2, "distinct") || is(q, lo + 2, "all") || aggregates(q, lo + 2, hi - 1) ||
	has(q, lo + 2, hi - 1, "order") || has(q, lo + 2, hi - 1, ",")) return 0;
    return fn;
}

static int named(const source *q, int i, const char *w)	/* is token i the name w, quoted or not, in any case? */
{
    int k = q->t[i].s, e = q->t[i].e, quoted = q->t[i].k == 'q';
    if (!is_name(q, i)) return 0;
    if (quoted) { k++; e--; }
    for (; k < e && *w; k++, w++) {
	if (xtx_sql_lower((unsigned char) q->sql[k]) != xtx_sql_lower((unsigned char) *w)) return 0;
	if (quoted && q->sql[k] == '"') k++;
    }
    return k == e && !*w;
}

/* A function call or sampling clause that can give a different result on each read. */
static int redraw(const source *q, int i)
{
    static const char *const fn[] = {"random", "rand", "uuid", "uuidv4", "uuidv7", "gen_random_uuid", "nextval"};
    size_t j;
    int next = i + 1;
    while (next < q->n && q->t[next].k == 'c') next++;
    if (is(q, i, "tablesample") || (is(q, i, "using") && is(q, next, "sample"))) return 1;
    if (is(q, next, "("))
        for (j = 0; j < sizeof fn / sizeof fn[0]; j++) if (named(q, i, fn[j])) return 1;
    return 0;
}

/* Not: text that the normal form would change (comments, strings with a prefix), and functions with another value
   each time. */
static int plain(const source *q)
{
    int i;
    for (i = 0; i < q->n; i++) {
	const char *a = q->sql + q->t[i].s;
	if (q->t[i].k == 'c' || *a == '$' || *a == '{') return 0;
	if (i + 1 < q->n && q->t[i].e == q->t[i + 1].s && q->t[i].k == 'i' && q->t[i + 1].k == 's') return 0;
	if (redraw(q, i)) return 0;
    }
    return !strchr(q->sql, REF) && !strchr(q->sql, ARG) && !strchr(q->sql, END);
}

static int same_token(const source *q, int a, int b)
{
    int n = q->t[a].e - q->t[a].s;
    return n == q->t[b].e - q->t[b].s && !memcmp(q->sql + q->t[a].s, q->sql + q->t[b].s, (size_t) n);
}

/* The column of the rows `b` in the item j that the clause lo..hi groups by, CAST(k AS VARCHAR) AS c ... GROUP BY k:
   its token, or -1 (the item itself is the key). */
static int grouped_by(const request *r, int j, int lo, int hi)
{
    const source *q = &r->q;
    int i, k;
    for (i = r->items[j].lo; r->nbase && i < r->items[j].as; i++) if (is_name(q, i))
	for (k = lo; k < hi; k++) if (is_name(q, k) && same_token(q, i, k)) return i;
    return -1;
}

/* The key of r that the name i is: its item, or -1. */
static int key_named(fusion *f, const request *r, int i)
{
    char *a = is_name(&r->q, i) ? name_of(f, &r->q, i) : NULL;
    int j, out = -1;
    for (j = 0; a && j < r->nitem && out < 0; j++) if (r->key[j]) {
	char *b = name_of(f, &r->q, r->items[j].name);
	if ((b && !strcmp(a, b)) || (r->raw[j] >= 0 && same_token(&r->q, r->raw[j], i))) out = j;
	free(b);
    }
    free(a);
    return out;
}

/* The grouping sets lo..hi, (a, b), (a), ..., and the value of GROUPING(...) in each. */
static int read_sets(fusion *f, request *r, int lo, int hi)
{
    const source *q = &r->q;
    int a, b, i, j, k, n = 0, m = 0;
    for (a = lo; a < hi; a = after(q, a) + 1, n++) if (q->t[a].k != '(' || after(q, a) > hi) return 0;
    r->set = (int *) calloc((size_t) (n * r->nitem + 1), sizeof(int));
    r->mask = (int *) calloc((size_t) n + 1, sizeof(int));
    if (!r->set || !r->mask) { f->bad = 1; return 0; }
    r->nset = n;
    for (a = lo, k = 0; a < hi; a = after(q, a) + 1, k++) for (b = a + 1; b < q->t[a].m; b += 2) {
	j = key_named(f, r, b);
	if (j < 0 || (b + 1 < q->t[a].m && !is(q, b + 1, ","))) return 0;
	r->set[k * r->nitem + j] = 1;
    }
    for (i = 0; i < r->nitem; i++) if (r->fn[i] == XTX_FUSE_MASK) {
	int open = r->items[i].lo + 3;
	if (!opens(q, open) || !is(q, q->t[open].m + 1, "as")) return 0;
	for (b = open + 1; b < q->t[open].m; b += 2, m++) {
	    j = key_named(f, r, b);
	    if (j < 0 || m >= 30) return 0;
	    for (k = 0; k < n; k++) r->mask[k] = 2 * r->mask[k] + !r->set[k * r->nitem + j];
	}
    }
    return n > 0;
}

static int read_request(fusion *f, request *r, const char *sql)
{
    const source *q = &r->q;
    int lo = 0, end, group, from, i, masks = 0, sets = 0;
    r->q.sql = sql;
    i = xtx_sql_tokenize(sql, &r->q.t, &r->q.n);
    if (i == 0) f->bad = 1;
    if (i <= 0 || q->n < 8 || !plain(q)) return 0;
    end = q->n;
    if (is(q, 0, "with")) {
	int open = 3;					/* (not MATERIALIZED: see prune_grouping_sets()) */
	if (!is(q, 1, "b") || !is(q, 2, "as") || !opens(q, open) || !is(q, open + 1, "select")) return 0;
	from = find(q, open + 2, q->t[open].m, "from");
	if (!read_items(f, q, open + 2, from, &r->base, &r->nbase) || !read_from(f, r, from, q->t[open].m) ||
	    has(q, r->where_lo, r->where_hi, "group")) return 0;
	for (i = 0; i < r->nbase; i++) if (aggregates(q, r->base[i].lo, r->base[i].as)) return 0;
	lo = q->t[open].m + 1;
    }
    if (!is(q, lo, "select")) return 0;
    from = find(q, lo, end, "from");
    group = find(q, lo, end, "group");
    if (!read_items(f, q, lo + 1, from, &r->items, &r->nitem)) return 0;
    if (r->nbase) {
	if (!is(q, from + 1, "b") || from + 2 != group) return 0;
    } else if (!read_from(f, r, from, group)) return 0;
    r->key = (int *) calloc((size_t) r->nitem, sizeof(int));
    r->id = (int *) calloc((size_t) r->nitem, sizeof(int));
    r->fn = (int *) calloc((size_t) r->nitem, sizeof(int));
    r->col = (int *) calloc((size_t) r->nitem, sizeof(int));
    r->null = (int *) malloc((size_t) r->nitem * sizeof(int));
    r->raw = (int *) malloc((size_t) r->nitem * sizeof(int));
    r->cells = (double *) calloc((size_t) r->nitem, sizeof(double));
    if (!r->key || !r->id || !r->fn || !r->col || !r->null || !r->raw || !r->cells) { f->bad = 1; return 0; }
    for (i = 0; i < r->nitem; i++) {
	r->null[i] = -1;
	r->fn[i] = aggregate(q, r->items[i].lo, r->items[i].as);
	r->key[i] = !r->fn[i];
	if (is(q, r->items[i].lo, "cast") && is(q, r->items[i].lo + 2, "grouping")) {
	    r->fn[i] = XTX_FUSE_MASK;
	    r->key[i] = 0;
	    masks++;
	}
	r->raw[i] = r->key[i] ? grouped_by(r, i, group, end) : -1;
	if (r->key[i]) {
	    if (aggregates(q, r->items[i].lo, r->items[i].as)) return 0;
	    r->nkey++;
	}
    }
    if (r->nkey == r->nitem || (r->nkey > 0) != (group < end)) return 0;
    if (group < end) {				/* GROUP BY ALL, or all of the keys by name, column or number */
	int a, b, n = 0;
	if (!is(q, group + 1, "by")) return 0;
	if (is(q, group + 2, "grouping")) {
	    if (!is(q, group + 3, "sets") || !opens(q, group + 4) || q->t[group + 4].m + 1 != end) return 0;
	    if (masks != 1 || !read_sets(f, r, group + 5, end - 1)) return 0;
	    sets = 1;
	} else if (!(is(q, group + 2, "all") && group + 3 == end)) {
	    for (a = group + 2; a < end; a = b + 1, n++) {
		b = find(q, a, end, ",");
		if (b != a + 1 || (q->t[a].k != 'n' && !is_name(q, a))) return 0;
	    }
	    if (n != r->nkey) return 0;
	}
    }
    return !f->bad && masks == sets;
}

/* ------------------------------------------------------------------------
   Expressions
   ------------------------------------------------------------------------ */
typedef struct { const source *q; const binding *base, *col; int nbase, ncol; } scope;

static int bound(fusion *f, const source *q, int i, const binding *b, int n)
{
    char *s = name_of(f, q, i);
    int k, id = -1;
    for (k = n - 1; s && k >= 0 && id < 0; k--) if (!strcmp(b[k].name, s)) id = b[k].id;
    free(s);
    return id;
}

/* The id of the only reference of a normal form (REF id END), or -1. */
static int only(const char *s, char mark)
{
    const char *e;
    if (*s != mark) return -1;
    e = strchr(s, END);
    return e && !e[1] ? atoi(s + 1) : -1;
}

static int ends_with(const char *s, const char *w)
{
    size_t a = strlen(s), b = strlen(w), k;
    if (a < b) return 0;
    for (k = 0; k < b; k++) if (xtx_sql_lower((unsigned char) s[a - b + k]) != w[k]) return 0;
    return 1;
}

/* Is the expression surely a double: a cast, a product of two, or NULLIF() or ABS() of one? */
static int double_type(const fusion *f, int id, int *budget)
{
    const char *s = f->intern[id], *e = *s == REF ? strchr(s, END) : NULL;
    if (--*budget < 0) return 0;
    if (e && !strncmp(e + 1, " * \001", 4) && only(e + 4, REF) >= 0)
	return double_type(f, atoi(s + 1), budget) && double_type(f, atoi(e + 5), budget);
    if (!strncmp(s, "abs\003", 4)) return double_type(f, atoi(s + 4), budget);
    if (!strncmp(s, "nullif\003", 7)) {
	s = f->intern[atoi(s + 7)];
	if (*s != REF) return 0;
	s = f->intern[atoi(s + 1)];
    }
    return !strncmp(s, "cast\003", 5) && ends_with(f->intern[atoi(s + 5)], " as double");
}

static int is_double(const fusion *f, int id)
{
    int budget = 64; /* Shared subexpressions can otherwise expand exponentially. */
    return double_type(f, id, &budget);
}

/* A double and its square have the same NULL and NaN masks, including
   on overflow to infinity. Never generalise this to unequal operands. */
static int mask_base(const fusion *f, int id)
{
    const char *s = f->intern[id], *e = *s == REF ? strchr(s, END) : NULL;
    if (e && !strncmp(e + 1, " * \001", 4)) {
	int x = atoi(s + 1);
	if (only(e + 4, REF) == x && is_double(f, x)) return x;
    }
    return id;
}

static int normal(fusion *f, const scope *c, int lo, int hi);

/* The number of the call of the function i, whose bracket is i + 1. */
static int call(fusion *f, const scope *c, int i)
{
    const source *q = c->q;
    sbuf b = {0};
    int k, args = normal(f, c, i + 2, q->t[i + 1].m), n = q->t[i].e - q->t[i].s;
    if (f->bad) return 0;
    if (is(q, i, "isnan")) args = mask_base(f, args);
    if (is(q, i, "cast") && ends_with(f->intern[args], " as double")) {
	const char *s = f->intern[args], *e = strchr(s, END);
	if (*s == REF && e && strlen(e + 1) == 10) {
	    int in = atoi(s + 1);
	    if (is_double(f, in)) return in;
	}
    }
    for (k = 0; k < n; k++) {
	char low = (char) xtx_sql_lower((unsigned char) q->sql[q->t[i].s + k]);
	add(f, &b, &low, 1);
    }
    putref(f, &b, ARG, args);
    return intern(f, finish(f, &b));
}

/* The number of the expression lo..hi. */
static int normal(fusion *f, const scope *c, int lo, int hi)
{
    const source *q = c->q;
    sbuf b = {0};
    int i = lo, id, next;
    char *s;
    for (; i < hi && !f->bad; i = next) {
	if (i > lo && q->t[i].s > q->t[i - 1].e) put(f, &b, " ");
	next = i + 1;
	id = -1;
	if (opens(q, i)) {
	    next = q->t[i].m + 1;
	    id = normal(f, c, i + 1, q->t[i].m);
	    if (q->t[i].k == '[') { put(f, &b, "["); putref(f, &b, ARG, id); put(f, &b, "]"); continue; }
	} else if (is(q, i, "s") && i + 2 < hi && q->t[i + 1].k == '.' && is_name(q, i + 2)) {
	    next = i + 3;
	    id = bound(f, q, i + 2, c->col, c->ncol);
	    if (id < 0) id = intern(f, copy(f, q, i, i + 3));
	} else if (q->t[i].k == 'i' && i + 1 < hi && q->t[i + 1].k == '(') {
	    next = q->t[i + 1].m + 1;
	    id = call(f, c, i);
	} else if (is_name(q, i) && !(i > lo && q->t[i - 1].k == '.')) {
	    id = bound(f, q, i, c->base, c->nbase);
	}
	if (id >= 0 && i > lo && is(q, i - 1, "when") && next + 1 < hi &&
	    is(q, next, "is") && is(q, next + 1, "null") && !f->bad) id = mask_base(f, id);
	if (id >= 0) putref(f, &b, REF, id);
	else add(f, &b, q->sql + q->t[i].s, (size_t) (q->t[i].e - q->t[i].s));
    }
    s = finish(f, &b);
    if (!s) return 0;
    id = only(s, REF);
    if (id >= 0) { free(s); return id; }
    return intern(f, s);
}

/* Is the expression the constant 1? */
static int one(const fusion *f, int id)
{
    const char *s = f->intern[id];
    if (!strncmp(s, "cast\003", 5)) s = f->intern[atoi(s + 5)];
    return !strcmp(s, "1") || !strcmp(s, "1 AS DOUBLE") || !strcmp(s, "'1' AS DOUBLE");
}

/* The expression `id`, with the factors of a product of two in the order of their numbers. */
static int ordered(fusion *f, int id)
{
    const char *s = f->intern[id], *e = *s == REF ? strchr(s, END) : NULL;	/* REF x END " * " REF y END */
    sbuf b = {0};
    int x, y;
    if (!e || strncmp(e + 1, " * \001", 4) || only(e + 4, REF) < 0) return id;
    x = atoi(s + 1);
    y = atoi(e + 5);
    /* The intercept in a weighted product contributes just the weight. */
    if (one(f, x) && is_double(f, y)) return y;
    if (one(f, y) && is_double(f, x)) return x;
    if (x <= y) return id;
    putref(f, &b, REF, y);
    put(f, &b, " * ");
    putref(f, &b, REF, x);
    return intern(f, finish(f, &b));
}

/* The number of an aggregate: a count of rows is COUNT(*), and the factors of a product of two are in order. */
static int normal_aggregate(fusion *f, const scope *c, int lo, int hi)
{
    int id = normal(f, c, lo, hi), in = id, args, x;
    const char *s;
    sbuf b = {0};
    if (f->bad) return 0;
    if (!strncmp(f->intern[id], "coalesce\003", 9)) in = atoi(f->intern[atoi(f->intern[id] + 9)] + 1);
    s = f->intern[in];
    if (strncmp(s, "sum\003", 4)) return id;
    args = atoi(s + 4);
    if (in != id && one(f, args)) {	/* only COALESCE(SUM(1), 0) is zero on no rows */
	sbuf star = {0};
	put(f, &star, "*");
	x = intern(f, finish(f, &star));
	put(f, &b, "count");
	putref(f, &b, ARG, x);
	return intern(f, finish(f, &b));
    }
    x = ordered(f, args);
    if (x == args || f->bad) return id;
    args = x;
    put(f, &b, "sum");
    putref(f, &b, ARG, args);
    x = intern(f, finish(f, &b));
    if (in == id || f->bad) return x;
    memset(&b, 0, sizeof b);
    putref(f, &b, REF, x);
    put(f, &b, ", 0");
    args = intern(f, finish(f, &b));
    memset(&b, 0, sizeof b);
    put(f, &b, "coalesce");
    putref(f, &b, ARG, args);
    return intern(f, finish(f, &b));
}

/* ------------------------------------------------------------------------
   Rows
   ------------------------------------------------------------------------ */
/* The columns that level k (its SELECT at the token lo) of the source of r adds, and its join. */
static void read_level(fusion *f, const request *r, int k, char **items, char **join)
{
    const source *q = &r->q;
    int lo = r->steps[k], open = lo > 0 && opens(q, lo - 1) ? lo - 1 : 0, close = q->t[open].m;
    int from = find(q, lo + 5, close, "from"), end = q->t[from + 1].m;
    *items = copy(f, q, lo + 5, from);
    *join = copy(f, q, end + 3, close);
}

/* Do the columns of the level k of r, which the rowset does not have, have names that it has? */
static int bind_level(fusion *f, rowset *w, const request *r, int k, int dry)
{
    const source *q = &r->q;
    int lo = r->steps[k], close = q->t[lo - 1].m, from = find(q, lo + 5, close, "from"), n = 0, i, j, clash = 0;
    int joined = q->t[from + 1].m + 3 < close;
    item *it = NULL;
    if (!read_items(f, q, lo + 5, from, &it, &n)) { free(it); return 0; }
    for (i = 0; i < n && !f->bad; i++) {
	binding b;
	scope c;
	b.name = name_of(f, q, it[i].name);
	b.level = w->nstep;
	for (j = 0; j < w->ncol && b.name; j++) if (!strcmp(w->col[j].name, b.name)) clash = 1;
	if (dry || clash || !b.name) { free(b.name); continue; }
	memset(&c, 0, sizeof c);
	c.q = q;
	c.col = w->col;
	c.ncol = w->ncol;
	if (joined) {				/* a column of the lookup: itself */
	    sbuf t = {0};
	    int raw = q->t[it[i].name].k == 'i';
	    char *s = copy(f, q, it[i].name, it[i].name + 1);
	    (void) raw;
	    put(f, &t, "s.");
	    if (s) put(f, &t, s);
	    free(s);
	    b.id = intern(f, finish(f, &t));
	} else b.id = normal(f, &c, it[i].lo, it[i].as);
	push_binding(f, &w->col, &w->ncol, b);
    }
    free(it);
    return !clash;
}

static void clear_request(request *r)
{
    free(r->q.t); free(r->base); free(r->items); free(r->steps);
    free(r->key); free(r->id); free(r->fn); free(r->col); free(r->null); free(r->raw); free(r->cells);
    free(r->set); free(r->mask); free(r->own);
}

/* The statement of r with the names of its level k replaced by those of the level j of the rowset, if both add the
   same columns under other names (the same prediction, written twice); else NULL. */
static char *renamed(fusion *f, const rowset *w, int j, const request *r, const char *items, const char *join)
{
    source a, b;
    item *ia = NULL, *ib = NULL;
    sbuf out = {0};
    int na = 0, nb = 0, i, t, from = 0, ok;
    memset(&a, 0, sizeof a);
    memset(&b, 0, sizeof b);
    if (strcmp(w->join[j], join)) return NULL;
    a.sql = items;
    b.sql = w->items[j];
    ok = xtx_sql_tokenize(a.sql, &a.t, &a.n) > 0;
    ok = xtx_sql_tokenize(b.sql, &b.t, &b.n) > 0 && ok;
    if (!a.t || !b.t) f->bad = 1;
    ok = ok && !f->bad && read_items(f, &a, 0, a.n, &ia, &na) && read_items(f, &b, 0, b.n, &ib, &nb) && na == nb;
    for (i = 0; i < na && ok; i++) {
	char *x = copy(f, &a, ia[i].lo, ia[i].as), *y = copy(f, &b, ib[i].lo, ib[i].as);
	ok = ia[i].name != ia[i].lo && ib[i].name != ib[i].lo && x && y && !strcmp(x, y);
	free(x);
	free(y);
    }
    for (t = 0; t < r->q.n && ok; t++) if (is_name(&r->q, t)) {
	char *s = name_of(f, &r->q, t);
	for (i = 0; i < na && s; i++) {
	    char *x = name_of(f, &a, ia[i].name);
	    if (x && !strcmp(x, s)) {
		int nm = ib[i].name;
		add(f, &out, r->q.sql + from, (size_t) (r->q.t[t].s - from));
		add(f, &out, b.sql + b.t[nm].s, (size_t) (b.t[nm].e - b.t[nm].s));
		from = r->q.t[t].e;
	    }
	    free(x);
	    if (from == r->q.t[t].e) break;
	}
	free(s);
    }
    if (ok) put(f, &out, r->q.sql + from);
    free(a.t); free(b.t); free(ia); free(ib);
    return ok ? finish(f, &out) : (free(out.p), NULL);
}

/* Give r the names of the levels of the rowset that are the same as its own but for the names. */
static void share_names(fusion *f, const rowset *w, request *r)
{
    int k, j;
    for (k = r->nstep - 1; k >= 0 && !f->bad; k--) {
	char *items, *join, *sql = NULL;
	int have = 0;
	read_level(f, r, k, &items, &join);
	for (j = 0; j < w->nstep && items && join; j++) have |= !strcmp(w->items[j], items) && !strcmp(w->join[j], join);
	for (j = 0; j < w->nstep && !have && !sql && items && join; j++) sql = renamed(f, w, j, r, items, join);
	free(items);
	free(join);
	if (sql) {
	    clear_request(r);
	    memset(r, 0, sizeof *r);
	    r->group = -1;
	    r->own = sql;
	    r->ok = read_request(f, r, sql);
	    if (!r->ok) return;
	}
    }
}

/* The rowset of request r: one with the same root and filter to which its levels can be added, or a new one; -1 if
   its source is not of the form after all. */
static int rowset_of(fusion *f, request *r)
{
    char *root = copy(f, &r->q, r->root_lo, r->root_hi), *where = copy(f, &r->q, r->where_lo, r->where_hi);
    int i, k, j;
    for (i = 0; i <= f->nr && !f->bad; i++) {
	rowset *w;
	int ok = 1;
	if (i == f->nr) {
	    rowset z;
	    memset(&z, 0, sizeof z);
	    PUSH(f, f->rs, f->nr, z);
	    if (f->bad) break;
	    w = &f->rs[i];
	    w->root = root;
	    w->where = where;
	    root = where = NULL;
	} else {
	    w = &f->rs[i];
	    ok = !strcmp(w->root, root) && !strcmp(w->where, where);
	    if (ok) share_names(f, w, r);
	    if (!r->ok) { i = -1; break; }
	}
	for (int dry = 1; dry >= 0 && ok; dry--)
	    for (k = r->nstep - 1; k >= 0 && ok && !f->bad; k--) {
		char *items, *join;
		int have = 0;
		read_level(f, r, k, &items, &join);
		for (j = 0; j < w->nstep && !have && items && join; j++)
		    have = !strcmp(w->items[j], items) && !strcmp(w->join[j], join);
		if (!have) {
		    ok = bind_level(f, w, r, k, dry);
		    if (ok && !dry && items && join) {
			int m = w->nstep;
			PUSH(f, w->items, w->nstep, items);
			w->join = grow(f, w->join, m, sizeof *w->join);
			if (!f->bad) { w->join[m] = join; items = join = NULL; }
			else if (w->nstep > m) { w->nstep = m; }
		    }
		}
		free(items);
		free(join);
	    }
	if (ok) break;
	if (!root) { i = -1; break; }		/* (its own levels have a name twice) */
    }
    free(root);
    free(where);
    return i;
}

/* ------------------------------------------------------------------------
   Writing a statement
   ------------------------------------------------------------------------ */
/* The column of the rows that the expression `id` is (0-based), added with the SQL `sql` (taken) if it is new. */
static int pooled(fusion *f, group *g, int id, char *sql)
{
    int k, n = g->npool;
    for (k = 0; k < n; k++) if (g->pool[k] == id) { free(sql); return k; }
    PUSH(f, g->pool, g->npool, id);
    g->poolsql = grow(f, g->poolsql, n, sizeof *g->poolsql);
    if (f->bad) { g->npool = n; free(sql); return 0; }
    g->poolsql[n] = sql;
    return n;
}

static int find_pool(const group *g, int id)
{
    int k;
    for (k = 0; k < g->npool; k++) if (g->pool[k] == id) return k;
    return -1;
}

static void render(fusion *f, group *g, sbuf *b, int id);

/* The expression `id`, as an operand: a column of the rows, or its SQL in brackets. */
static void operand(fusion *f, group *g, sbuf *b, int id)
{
    const rowset *w = &f->rs[g->rows];
    int k = find_pool(g, id), j;
    const char *s = f->intern[id];
    if (k < 0) for (j = 0; j < w->ncol && k < 0; j++) if (w->col[j].id == id) {	/* a column of the source */
	sbuf t = {0};
	put(f, &t, "s.\"");
	put(f, &t, w->col[j].name);
	put(f, &t, "\"");
	k = pooled(f, g, id, finish(f, &t));
    }
    if (k < 0 && !strncmp(s, "s.", 2)) {
	sbuf t = {0};
	put(f, &t, s);
	k = pooled(f, g, id, finish(f, &t));
    }
    if (k >= 0) { putnum(f, b, "__xtx_r", k + 1, ""); return; }
    if (strchr(s, ARG) && xtx_sql_alpha((unsigned char) *s) && strchr(s, END) && !strchr(s, END)[1] && !strchr(s, ' ')) {
	render(f, g, b, id);			/* a call */
	return;
    }
    put(f, b, "(");
    render(f, g, b, id);
    put(f, b, ")");
}

static void render(fusion *f, group *g, sbuf *b, int id)
{
    const char *s;
    size_t i, start = 0;
    char *own;
    sbuf c = {0};
    put(f, &c, f->intern[id]);			/* (intern() may move the strings, not their text; a copy is simpler) */
    own = finish(f, &c);
    if (!own) return;
    s = own;
    for (i = 0; s[i] && !f->bad; i++) {
	if (s[i] == REF || s[i] == ARG) {
	    int k = atoi(s + i + 1), arg = s[i] == ARG, bracket = arg && i > 0 && s[i - 1] != '[';
	    add(f, b, s + start, i - start);
	    if (bracket) put(f, b, "(");
	    if (!arg) operand(f, g, b, k);
	    else if (find_pool(g, k) >= 0 || !strncmp(f->intern[k], "s.", 2)) operand(f, g, b, k);
	    else {
		const rowset *w = &f->rs[g->rows];
		int j, column = 0;
		for (j = 0; j < w->ncol; j++) column |= w->col[j].id == k;
		if (column) operand(f, g, b, k); else render(f, g, b, k);
	    }
	    if (bracket) put(f, b, ")");
	    while (s[i] != END) i++;
	    start = i + 1;
	}
    }
    add(f, b, s + start, i - start);
    free(own);
}

/* Does the text have the name of a column that level k of the source adds? */
static int reads(const rowset *w, int k, const char *s)
{
    int j;
    for (j = 0; j < w->ncol; j++) if (w->col[j].level == k && strstr(s, w->col[j].name)) return 1;
    return 0;
}

/* The levels of the source that the statement needs: those whose columns its rows, its filter or an outer one name. */
static void find_levels(fusion *f, group *g)
{
    const rowset *w = &f->rs[g->rows];
    int k, i;
    g->read = (int *) calloc((size_t) w->nstep + 1, sizeof(int));
    if (!g->read) { f->bad = 1; return; }
    for (k = w->nstep - 1; k >= 0; k--) {
	int yes = reads(w, k, w->where);
	for (i = 0; i < g->npool && !yes; i++) yes = reads(w, k, g->poolsql[i]);
	for (i = k + 1; i < w->nstep && !yes; i++)
	    yes = g->read[i] && (reads(w, k, w->items[i]) || reads(w, k, w->join[i]));
	g->read[k] = yes;
    }
}

static void write_group(fusion *f, group *g)
{
    const rowset *w = &f->rs[g->rows];
    sbuf keys = {0}, sums = {0}, out = {0};
    char *a, *b;
    int k, i;
    for (k = 0; k < g->nkey; k++) {		/* (their columns are in the pool: see xtx_sql_fuse()) */
	int p = find_pool(g, g->raw[k]);
	if (p < 0) { f->bad = 1; break; }
	if (g->key[k] == g->raw[k]) putnum(f, &keys, "__xtx_r", p + 1, ", ");
	else { render(f, g, &keys, g->key[k]); put(f, &keys, ", "); }
    }
    for (k = 0; k < g->nagg; k++) {
	if (k) put(f, &sums, ", ");
	render(f, g, &sums, g->aggid[k]);
	putnum(f, &sums, " AS __xtx_a", k + 1, "");
    }
    find_levels(f, g);
    if (f->bad) { free(keys.p); free(sums.p); return; }
    a = finish(f, &keys);
    b = finish(f, &sums);
    put(f, &out, "WITH b AS (SELECT ");
    if (!g->npool) put(f, &out, "1 AS __xtx_r1");
    for (k = 0; k < g->npool && !f->bad; k++) {
	if (k) put(f, &out, ", ");
	put(f, &out, g->poolsql[k]);
	putnum(f, &out, " AS __xtx_r", k + 1, "");
    }
    put(f, &out, " FROM (");
    for (i = w->nstep - 1; i >= 0; i--) if (g->read[i]) {
	put(f, &out, "SELECT s.*, ");
	put(f, &out, w->items[i]);
	put(f, &out, " FROM (");
    }
    put(f, &out, w->root);
    for (i = 0; i < w->nstep; i++) if (g->read[i]) {
	put(f, &out, ") AS s");
	if (*w->join[i]) { put(f, &out, " "); put(f, &out, w->join[i]); }
    }
    put(f, &out, ") AS s WHERE ");
    put(f, &out, w->where);
    put(f, &out, ") SELECT ");
    if (a) put(f, &out, a);
    if (b) put(f, &out, b);
    put(f, &out, " FROM b");
    if (g->sets) {
	const request *r = &f->r[g->sets - 1];
	for (i = 0; i < r->nset; i++) {
	    int first = 1;
	    put(f, &out, i ? ", (" : " GROUP BY GROUPING SETS ((");
	    for (k = 0; k < r->nitem; k++) if (r->set[i * r->nitem + k]) {
		putnum(f, &out, first ? "__xtx_r" : ", __xtx_r", find_pool(g, r->raw[k]) + 1, "");
		first = 0;
	    }
	    put(f, &out, ")");
	}
	put(f, &out, ")");
    } else for (k = 0; k < g->nkey; k++)
	putnum(f, &out, k ? ", __xtx_r" : " GROUP BY __xtx_r", find_pool(g, g->raw[k]) + 1, "");
    free(a);
    free(b);
    g->sql = finish(f, &out);
}

/* ------------------------------------------------------------------------
   The plan
   ------------------------------------------------------------------------ */
/* The number of values of a key named __xtx_c<j>, a factor of the design with lev[j - 1] levels (and missing);
   else -1. */
static double key_cells(fusion *f, const request *r, int i, int nlev, const int *lev)
{
    char *s = name_of(f, &r->q, r->items[i].name);
    double out = -1;
    if (s && !strncmp(s, "__xtx_c", 7) && isdigit((unsigned char) s[7])) {
	int j = atoi(s + 7);
	if (j >= 1 && j <= nlev && lev[j - 1] > 0) out = lev[j - 1] + 1.0;
    }
    free(s);
    return out;
}

/* The whole source group moves, including keys acquired by earlier merges.
   Count shared expressions only once. Unknown cardinality precludes a merge. */
static double joint_cells(const group *g, const group *other)
{
    double c = 1;
    int i, k;
    for (k = 0; k < g->nkey; k++) {
	if (g->cell[k] < 0) return -1;
	c *= g->cell[k];
	if (c > XTX_FEW_CELLS) return -1;
    }
    for (i = 0; i < other->nkey; i++) {
	if (other->cell[i] < 0) return -1;
	for (k = 0; k < g->nkey && g->key[k] != other->key[i]; k++) { }
	if (k < g->nkey) continue;
	c *= other->cell[i];
	if (c > XTX_FEW_CELLS) return -1;
    }
    return c;
}

static int has_keys(const group *g, const request *r)
{
    int i, k;
    for (k = 0; k < g->nkey; k++) {
	for (i = 0; i < r->nitem && !(r->key[i] && r->id[i] == g->key[k]); i++) { }
	if (i == r->nitem) return 0;
    }
    return 1;
}

static int same_keys(const group *g, const request *r)
{
    int i, k, n = 0;
    if (!has_keys(g, r)) return 0;
    for (i = 0; i < r->nitem; i++) if (r->key[i]) {
	for (k = 0; k < g->nkey && g->key[k] != r->id[i]; k++) { }
	if (k == g->nkey) return 0;
	n++;
    }
    return n > 0 || !g->nkey;
}

/* Do two requests have the same grouping sets of the same keys? */
static int same_sets(const request *a, const request *b)
{
    int i, j, k;
    if (a->nset != b->nset || a->nkey != b->nkey) return 0;
    for (i = 0; i < a->nitem; i++) {
	if (a->fn[i] == XTX_FUSE_MASK) {
	    for (j = 0; j < b->nitem && b->fn[j] != XTX_FUSE_MASK; j++) { }
	    if (a->id[i] != b->id[j]) return 0;
	}
	if (!a->key[i]) continue;
	for (j = 0; j < b->nitem && !(b->key[j] && b->id[j] == a->id[i]); j++) { }
	if (j == b->nitem) return 0;
	for (k = 0; k < a->nset; k++) if (a->set[k * a->nitem + i] != b->set[k * b->nitem + j]) return 0;
    }
    return 1;
}

/* Are the rows of the statement g those of the request r? */
static int same_rows(const fusion *f, const group *g, const request *r)
{
    if (g->sets || r->nset) return g->sets && r->nset && same_sets(&f->r[g->sets - 1], r);
    return same_keys(g, r);
}

static void join_group(fusion *f, group *g, request *r)
{
    int i, k;
    for (i = 0; i < r->nitem && !f->bad; i++) if (r->key[i]) {
	int m = g->nkey;
	for (k = 0; k < m && g->key[k] != r->id[i]; k++) { }
	if (k < m) continue;
	PUSH(f, g->key, g->nkey, r->id[i]);
	g->raw = grow(f, g->raw, m, sizeof *g->raw);
	g->cell = grow(f, g->cell, m, sizeof *g->cell);
	if (!f->bad) { g->raw[m] = r->raw[i]; g->cell[m] = r->cells[i]; }
    }
    for (i = 0; i < r->nitem; i++) if (r->fn[i] == XTX_FUSE_VALUE) g->fixed = 1;
    g->members++;
    g->items += r->nitem;
}

static int null_flag(int fn)
{
    return fn == XTX_FUSE_SUM || fn == XTX_FUSE_MIN || fn == XTX_FUSE_MAX;
}

/* A merge across keys must fit before moving either group, so sharing
   between members of the same group survives a refused merge. Most
   candidates fit even with a NULL flag for every item. */
static int fits_merge(fusion *f, int a, int b, double cells)
{
    int i, j, columns = 0;
    unsigned char *seen;
    if (2 * (f->g[a].items + f->g[b].items) * cells <= XTX_TABLE_CAP) return 1;
    seen = (unsigned char *) calloc((size_t) f->nintern, 1);
    if (!seen) { f->bad = 1; return 0; }
    for (i = 0; i < f->n; i++) {
	const request *r = &f->r[i];
	int fold;
	if (r->group != a && r->group != b) continue;
	fold = r->nset || !has_keys(&f->g[a], r) || !has_keys(&f->g[b], r);
	for (j = 0; j < r->nitem; j++) if (!r->key[j] && r->fn[j] != XTX_FUSE_MASK) {
	    unsigned char *flags = &seen[r->id[j]];
	    if (!(*flags & 1)) { *flags |= 1; columns++; }
	    if (fold && null_flag(r->fn[j]) && !(*flags & 2)) { *flags |= 2; columns++; }
	}
    }
    free(seen);
    return cells * columns <= XTX_TABLE_CAP;
}

/* The column of the statement that the aggregate `id` is (0-based, after the keys), added if it is new. */
static int output(fusion *f, group *g, int id)
{
    int k;
    for (k = 0; k < g->nagg; k++) if (g->aggid[k] == id) return k;
    PUSH(f, g->aggid, g->nagg, id);
    return k;
}

/* The expressions of the request over rows: its base columns, its keys and its sums. */
static void resolve(fusion *f, request *r, int nlev, const int *lev)
{
    const rowset *w = &f->rs[r->rows];
    scope c;
    binding *base = NULL;
    int i, n = 0;
    memset(&c, 0, sizeof c);
    c.q = &r->q;
    c.col = w->col;
    c.ncol = w->ncol;
    for (i = 0; i < r->nbase && !f->bad; i++) {
	binding b;
	b.name = name_of(f, &r->q, r->base[i].name);
	b.level = 0;
	b.id = normal(f, &c, r->base[i].lo, r->base[i].as);
	push_binding(f, &base, &n, b);
    }
    c.base = base;
    c.nbase = n;
    for (i = 0; i < r->nitem && !f->bad; i++) {
	r->id[i] = r->key[i] ? normal(f, &c, r->items[i].lo, r->items[i].as)
	    : normal_aggregate(f, &c, r->items[i].lo, r->items[i].as);
	if (r->fn[i] == XTX_FUSE_VALUE && !f->bad) {	/* the smallest and the largest number fold */
	    const char *s = f->intern[r->id[i]];
	    if (is_double(f, atoi(s + 4))) r->fn[i] = s[1] == 'i' ? XTX_FUSE_MIN : XTX_FUSE_MAX;
	}
	r->raw[i] = r->raw[i] < 0 ? r->id[i] : normal(f, &c, r->raw[i], r->raw[i] + 1);
	r->cells[i] = r->key[i] ? key_cells(f, r, i, nlev, lev) : 0;
    }
    for (i = 0; i < n; i++) free(base[i].name);
    free(base);
}

/* The rows' columns that r reads, with the SQL that it has for them. */
static void fill_pool(fusion *f, group *g, const request *r)
{
    const source *q = &r->q;
    const rowset *w = &f->rs[g->rows];
    scope c;
    int i, j;
    memset(&c, 0, sizeof c);
    c.q = q;
    c.col = w->col;
    c.ncol = w->ncol;
    for (i = 0; i < r->nbase && !f->bad; i++) {	/* (those that its items name) */
	char *nm = name_of(f, q, r->base[i].name);
	int used = 0;
	for (j = r->items[0].lo; j < r->items[r->nitem - 1].as && !used && nm; j++) if (is_name(q, j)) {
	    char *s = name_of(f, q, j);
	    used = s && !strcmp(s, nm);
	    free(s);
	}
	free(nm);
	if (used) pooled(f, g, normal(f, &c, r->base[i].lo, r->base[i].as), copy(f, q, r->base[i].lo, r->base[i].as));
    }
    for (i = 0; i < r->nitem && !f->bad; i++) {
	int lo = r->items[i].lo, hi = r->items[i].as, id = r->id[i];
	if (r->key[i]) {
	    if (find_pool(g, r->raw[i]) < 0) pooled(f, g, id, copy(f, q, lo, hi));
	} else if (!r->nbase && r->fn[i] != XTX_FUSE_MASK) {	/* (what it sums, whole: the names in it are of the source) */
	    for (; lo + 1 < hi && !f->bad; lo++) if (q->t[lo].k == 'i' && q->t[lo + 1].k == '(' && aggregate_name(q, lo)) {
		int end = q->t[lo + 1].m;
		id = normal(f, &c, lo + 2, end);
		if (is(q, lo, "sum")) id = ordered(f, id);
		if (!is(q, lo + 2, "*") && !one(f, id) && find_pool(g, id) < 0) pooled(f, g, id, copy(f, q, lo + 2, end));
		lo = end;
	    }
	}
    }
}

void xtx_sql_fusion_free(xtx_sql_fusion *f)
{
    int i, k;
    if (!f) return;
    for (i = 0; f->r && i < f->n; i++) clear_request(&f->r[i]);
    for (i = 0; i < f->nr; i++) {
	rowset *w = &f->rs[i];
	free(w->root); free(w->where);
	for (k = 0; k < w->nstep; k++) { free(w->items[k]); free(w->join[k]); }
	for (k = 0; k < w->ncol; k++) free(w->col[k].name);
	free(w->items); free(w->join); free(w->col);
    }
    for (i = 0; i < f->ng; i++) {
	group *g = &f->g[i];
	for (k = 0; k < g->npool; k++) free(g->poolsql[k]);
	free(g->key); free(g->raw); free(g->cell); free(g->aggid); free(g->pool); free(g->poolsql); free(g->sql); free(g->read);
    }
    for (i = 0; i < f->nintern; i++) free(f->intern[i]);
    for (i = 0; i < f->nnames; i++) free(f->names[i]);
    free(f->names); free(f->intern); free(f->hash); free(f->chain); free(f->r); free(f->rs); free(f->g); free(f);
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
	for (j = 0; !out && j < n; j++) if (!seen[j] && named(&q, i, names[j])) {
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

int xtx_sql_fusible(const char *sql, int base_only)
{
    fusion f;
    request r;
    int ok;
    /* In a generated scan only the base contains caller expressions.
       Check it for volatility without re-reading every aggregate. */
    if (base_only) {
	source q = {sql, NULL, 0};
	int rc = xtx_sql_tokenize(sql, &q.t, &q.n);
	ok = rc > 0 && q.n > 0 && plain(&q);
	free(q.t);
	return rc == 0 ? -1 : ok;
    }
    memset(&f, 0, sizeof f);
    memset(&r, 0, sizeof r);
    ok = read_request(&f, &r, sql);
    clear_request(&r);
    return f.bad ? -1 : ok;
}

xtx_sql_fusion *xtx_sql_fuse(int n, const char *const *sql, const int *nlev, const int *const *lev,
                             const char *dialect)
{
    fusion *f = (fusion *) calloc(1, sizeof(fusion));
    int i, j, k, pass, width = xtx_sql_column_limit(dialect);
    if (!f) return NULL;
    f->r = (request *) calloc((size_t) (n > 0 ? n : 1), sizeof(request));
    if (!f->r) { free(f); return NULL; }
    f->n = n;
    for (i = 0; i < n && !f->bad; i++) {
	request *r = &f->r[i];
	r->group = -1;
	r->ok = read_request(f, r, sql[i]);
	if (r->ok) r->rows = rowset_of(f, r);
	if (r->ok && r->rows < 0) r->ok = 0;
	if (r->ok && !f->bad) resolve(f, r, nlev[i], lev[i]);
    }
    /* the statements: the same keys (pass 0), then few cells together: a request takes the group with the most keys
       in common whose cells stay few */
    for (pass = 0; pass < 2 && !f->bad; pass++) for (i = 0; i < n && !f->bad; i++) {
	request *r = &f->r[i];
	if (pass == 0) {
	    if (!r->ok) continue;
	    for (k = 0; k < f->ng && !(f->g[k].rows == r->rows && same_rows(f, &f->g[k], r)); k++) { }
	    if (k == f->ng) {
		group g;
		memset(&g, 0, sizeof g);
		g.rows = r->rows;
		g.sets = r->nset ? i + 1 : 0;
		PUSH(f, f->g, f->ng, g);
		if (f->bad) break;
	    }
	    join_group(f, &f->g[k], r);
	    r->group = k;
	} else {
	    double best = 0;
	    int to = -1;
	    if (r->group < 0 || f->g[r->group].fixed) continue;
	    for (k = 0; k < f->ng; k++) if (k != r->group && f->g[k].members && !f->g[k].fixed &&
							f->g[k].rows == r->rows) {
		double u = joint_cells(&f->g[k], &f->g[r->group]);
		if (u >= 0 && (to < 0 || u < best) && fits_merge(f, k, r->group, u)) { best = u; to = k; }
	    }
	    if (to < 0) continue;
	    {					/* the whole group moves */
		int from = r->group;
		for (j = 0; j < n; j++) if (f->r[j].ok && f->r[j].group == from) {
		    join_group(f, &f->g[to], &f->r[j]);
		    f->r[j].group = to;
		}
		f->g[from].members = 0;
		f->g[to].sets = 0;
	    }
	}
    }
    for (i = 0; i < n && !f->bad; i++) {
	request *r = &f->r[i];
	group *g;
	if (r->group < 0) continue;
	g = &f->g[r->group];
	if (g->members < 2) { r->group = -1; continue; }	/* (alone: its own statement) */
	fill_pool(f, g, r);
	for (j = 0; j < r->nitem && !f->bad; j++) {
	    if (r->key[j]) {
		for (k = 0; k < g->nkey && g->key[k] != r->id[j]; k++) { }
		r->col[j] = k;
	    } else if (r->fn[j] == XTX_FUSE_MASK && !g->sets) {
		r->col[j] = -1;
	    } else {
		r->col[j] = output(f, g, r->id[j]);
		if (null_flag(r->fn[j]) && !same_rows(f, g, r)) {	/* (a frame may have one value for NULL and NaN) */
		    sbuf t = {0};
		    put(f, &t, "CASE WHEN ");
		    putref(f, &t, REF, r->id[j]);
		    put(f, &t, " IS NULL THEN 1 ELSE 0 END");
		    r->null[j] = output(f, g, intern(f, finish(f, &t)));
		}
	    }
	}
    }
    for (k = 0; k < f->ng && !f->bad; k++) if (f->g[k].members > 1) {
	group *g = &f->g[k];
	/* A fused projection can undo a width split by the scan planner.
	   Let the hosts execute the original statements in that case. */
	if (g->nagg <= width - g->nkey) write_group(f, g);
	if (!g->sql || g->npool > width) {
	    free(g->sql);
	    g->sql = NULL;
	    for (i = 0; i < n; i++) if (f->r[i].group == k) f->r[i].group = -1;
	}
    }
    /* the names of the columns, and the numbers of the statements without those that nobody uses */
    for (i = 0; i < n && !f->bad; i++) for (j = 0; f->r[i].group >= 0 && j < f->r[i].nitem && !f->bad; j++) {
	char *s = name_of(f, &f->r[i].q, f->r[i].items[j].name);
	PUSH(f, f->names, f->nnames, s);
	if (f->bad) free(s);
    }
    if (f->bad) { xtx_sql_fusion_free(f); return NULL; }
    return f;
}

int xtx_sql_fusion_statements(const xtx_sql_fusion *f) { return f->ng; }
const char *xtx_sql_fusion_sql(const xtx_sql_fusion *f, int k) { return f->g[k].sql; }	/* NULL: not used */
int xtx_sql_fusion_statement(const xtx_sql_fusion *f, int i) { return f->r[i].group; }
int xtx_sql_fusion_columns(const xtx_sql_fusion *f, int i) { return f->r[i].group < 0 ? 0 : f->r[i].nitem; }

/* Are the cells of the statement of request i more than its own? */
int xtx_sql_fusion_folds(const xtx_sql_fusion *f, int i)
{
    return f->r[i].group >= 0 && !same_rows(f, &f->g[f->r[i].group], &f->r[i]);
}

int xtx_sql_fusion_sets(const xtx_sql_fusion *f, int i) { return f->r[i].nset; }
int xtx_sql_fusion_mask(const xtx_sql_fusion *f, int i, int s) { return f->r[i].mask[s]; }
int xtx_sql_fusion_in_set(const xtx_sql_fusion *f, int i, int s, int j) { return f->r[i].set[s * f->r[i].nitem + j]; }

const char *xtx_sql_fusion_column(const xtx_sql_fusion *f, int i, int j, int *col, int *kind, int *null)
{
    const request *r = &f->r[i];
    int k, at = j;
    for (k = 0; k < i; k++) at += xtx_sql_fusion_columns(f, k);
    *kind = r->key[j] ? XTX_FUSE_KEY : r->fn[j];
    *col = r->key[j] ? r->col[j] : r->col[j] < 0 ? -1 : f->g[r->group].nkey + r->col[j];
    *null = r->null[j] < 0 ? -1 : f->g[r->group].nkey + r->null[j];
    return f->names[at];
}

/* Nodes arrive in construction order. Mark just the ancestors of requested
   outputs, then place each reduction in the earliest round where its inputs
   are available. Even stages are ordinary algebra between rounds, in input
   order. Odd stages are independent operations the hosts can fuse. */
int xtx_graph_schedule(int n, int m, const int *graph, int *stage)
{
    int i, j, pos = 0;
    if (n < 0 || n > INT_MAX / 2 || m < 0) return 0;
    for (i = 0; i < n; i++) {
        int count;
        if (m - pos < 2 || graph[pos] < 0 || graph[pos] > 3) return 0;
        count = graph[pos + 1];
        if (count < 0 || count > m - pos - 2) return 0;
        stage[i] = pos; /* temporary offset, complemented when live */
        if (graph[pos] & 2) stage[i] = -pos - 1;
        pos += 2;
        for (j = 0; j < count; j++, pos++)
            if (graph[pos] < 0 || graph[pos] >= i) return 0;
    }
    if (pos != m) return 0;
    for (i = n - 1; i >= 0; i--) {
        if (stage[i] >= 0) {
            stage[i] = -1;
            continue;
        }
        pos = stage[i] = -1 - stage[i];
        for (j = 0; j < graph[pos + 1]; j++) {
            int k = graph[pos + 2 + j];
            if (stage[k] >= 0) stage[k] = -1 - stage[k];
        }
    }
    for (i = 0; i < n; i++) {
        int ready = 0;
        pos = stage[i];
        if (pos < 0) continue;
        for (j = 0; j < graph[pos + 1]; j++) {
            int t = stage[graph[pos + 2 + j]];
            if (t > ready) ready = t;
        }
        stage[i] = ready + (ready & 1) + (graph[pos] & 1);
    }
    return 1;
}
