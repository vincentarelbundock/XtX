/*
 *  XtX core: the SQL of the columns and statistics of a remote design, for both hosts (see xtx_core.h): functions and
 *  conditions of SQL expressions, statistics of columns within groups, and one entry point by name, xtx_sql_text().
 *
 *  The hosts choose the rule where R and NumPy differ (a missing value in a comparison, a power); the text is here.
 *  The scans of a design are in sql.c, and dialect.c translates the statements for other databases.
 */

#include "xtx_sbuf.h"

#define NAN_SQL "CAST('NaN' AS DOUBLE)"

/* `sql` with $1, $2, ... replaced by the arguments. */
static void fill(sbuf *b, const char *sql, const char *const *a)
{
    const char *d;
    for (; (d = strchr(sql, '$')); sql = d + 2) {
        sb_add(b, sql, (size_t) (d - sql));
        sb_puts(b, a[d[1] - '1']);
    }
    sb_puts(b, sql);
}

/* Is `s` a number as double_into() writes it, or its negation?  Its value (NULL is not one).  In a locale
   with a decimal comma a fraction is not recognised, and gets the general text of an expression. */
static int literal(const char *s, double *x)
{
    char *end;
    int minus;
    s += strspn(s, "(");
    minus = *s == '-';
    s += minus;
    if (strncmp(s, "CAST('", 6) != 0) return 0;
    *x = strtod(s + 6, &end);
    if (minus) *x = -*x;
    if (end == s + 6 || strncmp(end, "' AS DOUBLE)", 12) != 0) return 0;
    end += 12;
    return end[strspn(end, ")")] == '\0';
}

/* ------------------------------------------------------------------------
   Functions
   ------------------------------------------------------------------------ */
#define LOG(f, x) "(CASE WHEN " x " = 0 THEN CAST('-Infinity' AS DOUBLE) WHEN " x " < 0 THEN " NAN_SQL " ELSE " f "(" x ") END)"
#define KEY_MISSING(k) "(" k ") IS NULL OR (typeof(" k ") IN ('FLOAT','DOUBLE') AND isnan(TRY_CAST((" k ") AS DOUBLE)))"

#define Z "(($1 - $2) / $3)"
#define PNORM(z, below, above) "CASE WHEN $3 > 0 AND isfinite(" Z ") THEN xtx_pnorm(" z ") WHEN $3 < 0 OR isnan($3) OR " \
    "isnan($1 - $2) THEN " Z " * " NAN_SQL " WHEN " Z " IS NULL THEN NULL WHEN $1 < $2 THEN " below " ELSE " above " END"

/* Where the rules of DuckDB for NULL, NaN and the infinities differ from those that the hosts promise. */
static const struct { const char *name; int n; const char *sql; } functions[] = {
    {"log", 1, LOG("ln", "$1")}, {"log2", 1, LOG("log2", "$1")}, {"log10", 1, LOG("log10", "$1")},
    /* a base in a column: R's logbase() */
    {"logb", 2, "(CASE WHEN $2 = 10 THEN " LOG("log10", "$1") " WHEN $2 = 2 THEN " LOG("log2", "$1") " ELSE "
                LOG("ln", "$1") " / " LOG("ln", "$2") " END)"},
    /* ln(u) v / (u - 1), u = 1 + v (Goldberg 1991, Theorem 4); v itself where u rounds to 1 */
    {"log1p", 1, "(CASE WHEN $1 = -1 THEN CAST('-Infinity' AS DOUBLE) WHEN $1 < -1 THEN " NAN_SQL
                 " WHEN 1 + $1 = 1 OR isinf($1) THEN $1 ELSE ln(1 + $1) * ($1 / ((1 + $1) - 1)) END)"},
    /* x^0 and 1^y are 1, for NULL and NaN too.  In pow, which is R's R_pow() (power is NumPy's), a negative base with an
       infinite power, or -Inf with one that is not an integer, gives NaN. */
    {"power", 2, "(CASE WHEN $2 = 0 OR $1 = 1 THEN CAST(1 AS DOUBLE) ELSE pow($1, $2) END)"},
    {"pow", 2, "(CASE WHEN $2 = 0 OR $1 = 1 THEN CAST(1 AS DOUBLE) WHEN $1 < 0 AND (isinf(CAST($2 AS DOUBLE)) OR "
               "(isinf(CAST($1 AS DOUBLE)) AND $2 <> floor($2))) THEN " NAN_SQL " ELSE pow($1, $2) END)"},
    {"plogis", 1, "(1 / (1 + exp(-($1))))"},
    /* never NULL */
    {"isnan", 1, "COALESCE(isnan(CAST($1 AS DOUBLE)), FALSE)"}, {"isinf", 1, "COALESCE(isinf(CAST($1 AS DOUBLE)), FALSE)"},
    {"isfinite", 1, "COALESCE(isfinite(CAST($1 AS DOUBLE)), FALSE)"},
    {"missing", 1, "COALESCE(isnan(CAST($1 AS DOUBLE)), TRUE)"},
    /* conditions of a WHERE on a column as it is stored, which skip rows by its range (the second drops NULL too) */
    {"not_null", 1, "$1 IS NOT NULL"}, {"not_nan", 1, "$1 <> 'NaN'::DOUBLE"},
    {"*", 2, "CAST(($1) AS DOUBLE) * CAST(($2) AS DOUBLE)"},
    {"double", 1, "CAST($1 AS DOUBLE)"}, {"text", 1, "CAST($1 AS VARCHAR)"},
    {"exp", 1, "exp($1)"}, {"sqrt", 1, "sqrt($1)"}, {"abs", 1, "abs($1)"}, {"cos", 1, "cos($1)"}, {"sin", 1, "sin($1)"},
    {"tan", 1, "tan($1)"}, {"floor", 1, "floor($1)"}, {"ceiling", 1, "ceil($1)"}, {"trunc", 1, "trunc($1)"},
    /* (DuckDB's sign(NaN) is 0, R's NaN) */
    {"sign", 1, "CASE WHEN isnan(CAST($1 AS DOUBLE)) THEN " NAN_SQL " ELSE sign($1) END"},
    {"&", 2, "($1 AND $2)"}, {"|", 2, "($1 OR $2)"}, {"!", 1, "(NOT $1)"},
    {"ifelse", 3, "(CASE WHEN $1 THEN $2 ELSE $3 END)"},
    {"ifelse_na", 3, "(CASE $1 WHEN TRUE THEN $2 WHEN FALSE THEN $3 END)"},  /* NULL where $1 is */
    /* a number that stands for a condition (never missing), and the larger of two of them */
    {"true", 1, "($1 <> 0)"}, {"larger", 2, "greatest($1, $2)"},
    /* the distributions of R at x = $1 with location $2 and scale $3, where one of these is a column, or not a finite number
       (a positive one for the scale): the macros take only z.  A scale of zero is a point mass, a negative one gives NaN. */
    {"pnorm", 3, PNORM(Z, "0.0", "1.0")}, {"pnorm_upper", 3, PNORM("-" Z, "1.0", "0.0")},
    {"dnorm", 3, "CASE WHEN $3 > 0 AND isfinite(" Z ") THEN xtx_dnorm(" Z ") / $3 WHEN $3 < 0 OR isnan($3) OR isnan($1) OR "
                 "isnan($2) THEN " Z " * " NAN_SQL " WHEN " Z " IS NULL THEN NULL WHEN isinf($3) THEN 0.0 "
                 "WHEN isnan($1 - $2) THEN " NAN_SQL " WHEN $3 = 0 AND $1 = $2 THEN CAST('Infinity' AS DOUBLE) ELSE 0.0 END"},
    /* (here $1 is the quantile of the standard distribution, infinite at 0 and 1 whatever the scale) */
    {"qnorm", 3, "CASE WHEN $3 > 0 AND isfinite($1) THEN $2 + $3 * $1 WHEN ($1 + $2 + $3) IS NULL THEN NULL "
                 "WHEN isnan($1) OR isnan($2) OR isnan($3) OR ($3 < 0 AND isfinite($1)) THEN " NAN_SQL
                 " WHEN isinf($1) THEN $1 ELSE $2 END"},
    {"pcauchy", 3, "CASE WHEN $3 > 0 THEN xtx_pcauchy(" Z ") ELSE " Z " * " NAN_SQL " END"},
    {"pcauchy_upper", 3, "CASE WHEN $3 > 0 THEN xtx_pcauchy(-" Z ") ELSE " Z " * " NAN_SQL " END"},
    /* statements about a source: a table (its name in SQL), or the SELECT that reads it */
    {"table", 1, "SELECT * FROM $1"}, {"schema", 1, "SELECT * FROM ($1) AS s LIMIT 0"},
    {"describe", 1, "DESCRIBE SELECT * FROM ($1) AS s"}, {"transaction", 0, "SELECT txid_current() AS id"},
    {"enum", 2, "SELECT enum_range($1) FROM ($2) AS s LIMIT 1"}, {"settings", 0, "SELECT name FROM duckdb_settings()"},
    {"binary_text", 1, "(CAST($1 AS VARCHAR) COLLATE \"binary\")"},
};

/* The largest (or smallest) of n values: NULL or NaN where one is (that of the last missing one, as pmax()). */
static void extreme_into(sbuf *b, const char *fn, int n, const char *const *a)
{
    double x;
    int i, c = n == 2 ? (literal(a[0], &x) && isfinite(x) ? 0 : literal(a[1], &x) && isfinite(x) ? 1 : -1) : -1;
    if (n == 1) { sb_printf(b, "(%s)", a[0]); return; }
    if (c >= 0) {               /* a number: it is named twice, the other operand too */
        const char *v = a[1 - c];
        sb_printf(b, "CASE WHEN NULLIF(%s, " NAN_SQL ") %s %s THEN %s ELSE %s END", v, fn[0] == 'g' ? "<=" : ">=",
                  a[c], a[c], v);
        return;
    }
    sb_puts(b, "CASE");
    for (i = n - 1; i >= 0; i--) sb_printf(b, " WHEN NULLIF(%s, " NAN_SQL ") IS NULL THEN %s", a[i], a[i]);
    sb_printf(b, " ELSE %s(", fn);
    join_into(b, n, a, ", ", 0);
    sb_puts(b, ") END");
}

/* A power whose base or exponent is a number needs fewer cases: its text, or NULL. */
static const char *simple_power(int r, const char *const *a)
{
    double x, y;
    int number = literal(a[1], &y);
    if ((number && y == 0) || (literal(a[0], &x) && x == 1)) return "CAST(1 AS DOUBLE)";
    if (!number) return NULL;
    if (y == 2 && xtx_sql_is_column(a[0])) return "($1 * $1)";  /* (any other expression may be volatile) */
    if (!r && y == 0.5) return "(CASE WHEN $1 < 0 THEN " NAN_SQL " ELSE sqrt($1) END)";  /* (as NumPy's **: not of -Inf) */
    return !r || (isfinite(y) && y == floor(y)) ? "pow($1, $2)" : NULL;
}

char *xtx_sql_fn(const char *name, int n, const char *const *a)
{
    const char *sql = NULL;
    size_t i;
    double x;
    sbuf b;
    sb_init(&b);
    if (n > 0 && (!strcmp(name, "greatest") || !strcmp(name, "least"))) {
        extreme_into(&b, name, n, a);
        return sb_take(&b);
    }
    if (n == 1 && !strcmp(name, "column")) {
        sb_puts(&b, "s.");
        quote_into(&b, a[0]);
        return sb_take(&b);
    }
    if (n == 2 && !strcmp(name, "logb") && literal(a[1], &x)) {	/* a number: its log is one too */
        fill(&b, x == 10 ? LOG("log10", "$1") : x == 2 ? LOG("log2", "$1") : "(" LOG("ln", "$1") " / ", a);
        if (x != 10 && x != 2) {
            double_into(&b, x > 0 ? log(x) : x == 0 ? -INFINITY : NAN);
            sb_puts(&b, ")");
        }
        return sb_take(&b);
    }
    if (n == 2 && !strncmp(name, "pow", 3)) sql = simple_power(!name[3], a);
    for (i = 0; !sql && i < sizeof functions / sizeof functions[0]; i++)
        if (functions[i].n == n && !strcmp(name, functions[i].name)) sql = functions[i].sql;
    if (!sql) return NULL;
    fill(&b, sql, a);
    return sb_take(&b);
}

/* The guards of log() and its kin name their operand up to five times, so nested ones would grow as a power of the depth.
   (A projection of the operand is faster from depth 2, but it would have to find the operand in the finished text.) */
char *xtx_sql_fn_once(const char *name, int n, const char *const *a)
{
    const char *bound[2] = {"xtx_arg", n == 2 ? a[1] : NULL};
    char *body;
    sbuf b;
    if (n < 1 || n > 2 || !strstr(a[0], "CASE WHEN")) return xtx_sql_fn(name, n, a);
    body = xtx_sql_fn(name, n, bound);
    if (!body) return NULL;
    sb_init(&b);
    sb_puts(&b, "list_transform([");
    sb_puts(&b, a[0]);
    sb_puts(&b, "], lambda xtx_arg: ");
    sb_puts(&b, body);
    sb_puts(&b, ")[1]");
    return sb_take(&b);
}

/* ------------------------------------------------------------------------
   Conditions
   ------------------------------------------------------------------------ */
/* An operand of a condition, with NaN as NULL if `nan`, and first as a double if `cast`. */
static void operand_into(sbuf *b, const char *e, int nan, int cast)
{
    if (nan) sb_puts(b, "NULLIF(");
    sb_printf(b, cast ? "CAST(%s AS DOUBLE)" : "%s", e);
    if (nan) sb_puts(b, ", " NAN_SQL ")");
}

char *xtx_sql_condition(const char *op, const char *a, int nan_a, const char *b, int nan_b, int missing)
{
    static const char *const ops[][2] = {{"==", "="}, {"!=", "<>"}, {"<", "<"}, {"<=", "<="}, {">", ">"}, {">=", ">="}};
    int i = 0, less = op[0] == '<', filter = missing == XTX_SQL_FILTER,
        never = missing == XTX_SQL_NEVER && op[0] != 'i' && op[0] != '%';
    sbuf s;
    if (strcmp(op, "is.na") && strcmp(op, "%in%")) {
        while (i < 6 && strcmp(op, ops[i][0])) i++;
        if (i == 6) return NULL;
    }
    sb_init(&s);
    sb_puts(&s, never ? "COALESCE(" : "(");
    if (op[0] == 'i') {
        operand_into(&s, a, nan_a, 0);
        sb_puts(&s, " IS NULL");
    } else if (op[0] == '%') {  /* (NaN is not one of the constants) */
        if (nan_b) sb_printf(&s, b[0] ? "%s IS NULL OR " : "%s IS NULL", a);
        else if (!b[0]) sb_puts(&s, "FALSE");
        if (b[0]) sb_printf(&s, filter ? "%s IN (%s)" : "COALESCE(%s IN (%s), FALSE)", a, b);
    } else {
        operand_into(&s, a, nan_a && !filter, never);
        sb_printf(&s, " %s ", ops[i][1]);
        operand_into(&s, b, nan_b && !filter, never);
        /* In a filter NaN passes only on the greater side, or where both sides are NaN. */
        if (filter && nan_a && !less) {
            sb_puts(&s, " AND ");
            operand_into(&s, a, 1, 0);
            sb_puts(&s, " IS NOT NULL");
        }
        if (filter && nan_b && (less || !strcmp(op, "!="))) {
            sb_puts(&s, " AND ");
            operand_into(&s, b, 1, 0);
            sb_puts(&s, " IS NOT NULL");
        }
        if (never) sb_puts(&s, op[0] == '!' ? ", TRUE" : ", FALSE");
    }
    sb_puts(&s, ")");
    return sb_take(&s);
}

/* ------------------------------------------------------------------------
   Statistics
   ------------------------------------------------------------------------ */
#define BAD_WEIGHT "COUNT(CASE WHEN wt IS NULL OR NOT isfinite(wt) OR wt < 0 OR wt <> floor(wt) THEN 1 END)"

/* "<expr> AS <stem><i>, " for each of n expressions, each as a double if `dbl`. */
static void named_into(sbuf *b, int n, const char *const *x, const char *stem, int dbl)
{
    int i;
    for (i = 0; i < n; i++) sb_printf(b, dbl ? "CAST((%s) AS DOUBLE) AS %s%d, " : "%s AS %s%d, ", x[i], stem, i + 1);
}

/* k1, k2, ... */
static void names_into(sbuf *b, int n, const char *stem)
{
    int i;
    for (i = 0; i < n; i++) sb_printf(b, "%s%s%d", i ? ", " : "", stem, i + 1);
}

/* Key i (0-based) as the statement reads it: its expression, or the column k<i + 1> of the rows below. */
static const char *key_text(const xtx_sql_reduce_req *q, int i, int named, char name[32])
{
    if (!named) return q->keys[i];
    snprintf(name, 32, "reduced.k%d", i + 1);
    return name;
}

/* Is key i missing?  NaN is, in DuckDB; the host checks the levels of the other databases. */
static void missing_into(sbuf *b, const xtx_sql_reduce_req *q, int i, int named)
{
    char name[32];
    const char *k = key_text(q, i, named, name);
    fill(b, q->dialect == 0 ? KEY_MISSING("$1") : "($1) IS NULL", &k);
}

/* The error of a missing key, which names the variable: the column of s."name", or else the SQL of the key.  The hosts find the
   name between the backticks, and raise their own error. */
static void key_error_into(sbuf *b, const char *key)
{
    static const char binary[] = " COLLATE \"binary\"";
    const char *p = key + strspn(key, "("), *end = NULL;
    sbuf m;
    sb_init(&m);
    sb_puts(&m, "the grouping variable `");
    if (!strncmp(p, "s.\"", 3)) {
        const char *name = p + 3, *rest;
        for (p = name; *p && (*p != '"' || p[1] == '"'); p++) if (*p == '"') p++;
        rest = *p ? p + 1 : p;
        if (!strncmp(rest, binary, sizeof binary - 1)) rest += sizeof binary - 1;
        if (*p && !rest[strspn(rest, ")")]) end = p;
        p = name;
    }
    if (!end) p = key;
    for (; *p && p != end; p++) {
        sb_add(&m, p, 1);
        if (end && *p == '"') p++;
    }
    sb_puts(&m, "` has missing values");
    sb_puts(b, "error(");
    if (m.bad) b->bad = 1;
    else string_into(b, m.p);
    sb_puts(b, ")");
    sb_free(&m);
}

/* The key, or that error (DuckDB). */
static void checked_key_into(sbuf *b, const char *key)
{
    fill(b, "CASE WHEN " KEY_MISSING("$1") " THEN ", &key);
    key_error_into(b, key);
    fill(b, " ELSE ($1) END", &key);
}

static int raises(const xtx_sql_reduce_req *q) { return q->strict && q->dialect == 0; }

/* The keys of the groups as k1, ...  A strict statement refuses a missing key here and in having_into(), and not in the
   key that groups the rows, where the check would cost a quarter of a sum: here, because the filter that a join derives
   from its other side passes through a plain column to the rows, and drops those with a missing key unseen. */
static void keys_into(sbuf *b, const xtx_sql_reduce_req *q, int named)
{
    int i;
    char name[32];
    for (i = 0; i < q->nkeys; i++) {
        if (raises(q)) {
            sb_puts(b, "CASE WHEN ");
            missing_into(b, q, i, named);
            sb_puts(b, " THEN ");
            key_error_into(b, q->keys[i]);
            sb_puts(b, " ELSE ");
        }
        sb_printf(b, q->text && q->text[i] ? "CAST(%s AS VARCHAR)" : "%s", key_text(q, i, named, name));
        sb_printf(b, "%s AS k%d, ", raises(q) ? " END" : "", i + 1);
    }
}

static void group_into(sbuf *b, const xtx_sql_reduce_req *q, int named)
{
    int i;
    char name[32];
    for (i = 0; i < q->nkeys; i++) sb_printf(b, "%s%s", i ? ", " : " GROUP BY ", key_text(q, i, named, name));
}

/* And here, because a key that the outer statement does not read is not computed.  The weights are in the rows below. */
static void having_into(sbuf *b, const xtx_sql_reduce_req *q, int named)
{
    int i, weighted = named && q->w;
    if (!raises(q) || (!q->nkeys && !weighted)) return;
    sb_puts(b, " HAVING CASE");
    for (i = 0; i < q->nkeys; i++) {
        sb_puts(b, " WHEN ");
        missing_into(b, q, i, named);
        sb_puts(b, " THEN ");
        key_error_into(b, q->keys[i]);
    }
    if (weighted) sb_puts(b, " WHEN " BAD_WEIGHT " > 0 THEN error('Invalid frequency weights')");
    sb_puts(b, " ELSE TRUE END");
}

/* Sums and means: one level. */
static char *reduce_sums(const xtx_sql_reduce_req *q)
{
    int i, mean = q->stat[0] == 'm', divide = mean && (!q->w || q->dialect == 0);
    sbuf b, x;
    sb_init(&b); sb_init(&x);
    sb_puts(&b, "SELECT ");
    keys_into(&b, q, 0);
    for (i = 0; i < q->nx && !x.bad; i++) {
        const char *xw[2] = {q->x[i], q->w};
        x.n = 0;
        fill(&x, q->w ? "CAST(($1) AS DOUBLE) * CAST(($2) AS DOUBLE)" : "$1", xw);
        if (x.bad) break;
        sb_printf(&b, "CASE WHEN COUNT((%s)) = COUNT(*) THEN ", x.p);
        sb_printf(&b, q->nkeys ? "SUM(CAST((%s) AS DOUBLE))" : "COALESCE(SUM(CAST((%s) AS DOUBLE)), 0)", x.p);
        if (divide && q->w) sb_printf(&b, " / SUM(CAST((%s) AS DOUBLE))", q->w);
        else if (divide) sb_puts(&b, " / COUNT(*)");
        sb_printf(&b, " END AS v%d, ", i + 1);
    }
    if (mean && !divide) sb_printf(&b, "SUM(CAST((%s) AS DOUBLE)) AS sw, ", q->w);
    sb_printf(&b, "COUNT(*) AS n FROM %s AS s WHERE %s", q->source, q->filter);
    group_into(&b, q, 0);
    having_into(&b, q, 0);
    b.bad |= x.bad;
    sb_free(&x);
    return sb_take(&b);
}

/* The variance of x<i> (or the sd), where every value is finite.  The deviations from the window mean m<i> avoid the
   cancellation of E[x^2] - E[x]^2, and their sum corrects the rounding of that mean. */
static void variance_into(sbuf *b, int i, int weighted, int sd)
{
    const char *n = weighted ? "SUM(wt)" : "COUNT(*)",
               *s = weighted ? "SUM(CASE WHEN wt > 0 THEN wt * (x%d - m%d) END)" : "SUM(x%d - m%d)",
               *ss = weighted ? "SUM(CASE WHEN wt > 0 THEN wt * (x%d - m%d) * (x%d - m%d) END)" :
                                "SUM((x%d - m%d) * (x%d - m%d))";
    sb_printf(b, " AND %s > 1 THEN %sGREATEST((", n, sd ? "SQRT(" : "");
    sb_printf(b, ss, i, i, i, i);
    sb_puts(b, " - ");
    sb_printf(b, s, i, i);
    sb_printf(b, " / NULLIF(%s, 0) * ", n);
    sb_printf(b, s, i, i);
    sb_printf(b, ") / NULLIF(%s - 1, 0), 0)%s", n, sd ? ")" : "");
}

char *xtx_sql_reduce(const xtx_sql_reduce_req *q)
{
    const char *st = q->stat;
    int nobs = !strcmp(st, "nobs"), varying = !strcmp(st, "varying"), both = !strcmp(st, "mean_sd"),
        sd = both || !strcmp(st, "sd"), var = sd || !strcmp(st, "var"), constant = varying && q->constant,
        grouped = q->nkeys > 0 && !constant, i, k = 0;
    sbuf b;
    if (!strcmp(st, "sum") || !strcmp(st, "mean")) return reduce_sums(q);
    if (!nobs && !varying && !var && strcmp(st, "min") && strcmp(st, "max")) return NULL;
    sb_init(&b);
    /* the statement from the outside in: the statistics; the means as window columns; the values, once */
    if (varying && grouped) {   /* any(): a group that varies decides, else one that is not known does */
        sb_puts(&b, "SELECT ");
        for (i = 1; i <= q->nx; i++)
            sb_printf(&b, "CASE WHEN MAX(v%d) = 1 THEN 1 WHEN COUNT(*) > 0 AND COUNT(v%d) = COUNT(*) THEN 0 END AS v%d, ",
                      i, i, i);
        sb_puts(&b, "SUM(bad_key) AS bad_key, SUM(n) AS n FROM (");
    }
    sb_puts(&b, "SELECT ");
    if (grouped) keys_into(&b, q, 1);
    for (i = 1; both && i <= q->nx; i++) sb_printf(&b, "CASE WHEN COUNT(x%d) = COUNT(*) THEN MAX(m%d) END AS v%d, ", i, i, ++k);
    for (i = 1; i <= q->nx; i++) {
        /* the values that count: all of them must, except for nobs */
        if (!nobs) sb_puts(&b, "CASE WHEN ");
        sb_printf(&b, !var ? "COUNT(CASE WHEN NOT isnan(x%d) THEN 1 END)" :
                  q->w ? "COUNT(CASE WHEN wt = 0 OR (x%d IS NOT NULL AND isfinite(x%d)) THEN 1 END)" :
                  "COUNT(CASE WHEN x%d IS NOT NULL AND isfinite(x%d) THEN 1 END)", i, i);
        if (!nobs) sb_puts(&b, " = COUNT(*) AND COUNT(*) > 0");
        if (var) variance_into(&b, i, q->w != NULL, sd);
        else if (constant) sb_puts(&b, " THEN 0");
        else if (varying) sb_printf(&b, " THEN CASE WHEN MIN(x%d) <> MAX(x%d) THEN 1 ELSE 0 END", i, i);
        else if (!nobs) sb_printf(&b, " THEN %s(x%d)", st[1] == 'i' ? "MIN" : "MAX", i);
        sb_printf(&b, "%s AS v%d, ", nobs ? "" : " END", ++k);
    }
    if (q->w && !q->strict) sb_puts(&b, BAD_WEIGHT " AS bad_weight, ");
    if (varying && q->nkeys) {
        sb_puts(&b, "COUNT(CASE WHEN ");
        for (i = 0; i < q->nkeys; i++) {
            if (i) sb_puts(&b, " OR ");
            missing_into(&b, q, i, 1);
        }
        sb_puts(&b, " THEN 1 END) AS bad_key, ");
    } else if (varying) sb_puts(&b, "0 AS bad_key, ");
    sb_puts(&b, "COUNT(*) AS n FROM (");
    if (var && q->nx) {
        const char *over = grouped ? "PARTITION BY " : "";
        sb_puts(&b, "SELECT *");
        for (i = 1; i <= q->nx; i++) {
            if (q->w) sb_printf(&b, ", SUM(CASE WHEN wt > 0 THEN wt * x%d END) OVER (%s", i, over);
            else sb_printf(&b, ", AVG(x%d) OVER (%s", i, over);
            if (grouped) names_into(&b, q->nkeys, "k");
            if (q->w) {
                sb_printf(&b, ") / NULLIF(SUM(wt) OVER (%s", over);
                if (grouped) names_into(&b, q->nkeys, "k");
                sb_puts(&b, "), 0");
            }
            sb_printf(&b, ") AS m%d", i);
        }
        sb_puts(&b, " FROM (");
    }
    sb_puts(&b, "SELECT ");
    named_into(&b, q->nkeys, q->keys, "k", 0);
    named_into(&b, q->nx, q->x, "x", 1);
    if (q->w) sb_printf(&b, "CAST((%s) AS DOUBLE) AS wt, ", q->w);
    sb_printf(&b, "1 AS one FROM %s AS s WHERE %s", q->source, q->filter);
    if (var && q->nx) sb_puts(&b, ") AS centered");
    sb_puts(&b, ") AS reduced");
    if (grouped) group_into(&b, q, 1);
    having_into(&b, q, 1);
    if (varying && grouped) sb_puts(&b, ") AS flags");
    return sb_take(&b);
}

char *xtx_sql_constants(int ns, const char *const *s, int nx, const double *x, const char *type)
{
    int i;
    sbuf b;
    sb_init(&b);
    for (i = 0; i < ns + nx; i++) {
        if (i) sb_puts(&b, ", ");
        if (i >= ns) { double_into(&b, x[i - ns]); continue; }
        if (type) sb_puts(&b, "CAST(");
        string_into(&b, s[i]);
        if (type) sb_printf(&b, " AS %s)", type);
    }
    return sb_take(&b);
}

char *xtx_sql_items(const char *select, int n, const char *const *exprs, const char *const *names)
{
    int i;
    sbuf b;
    sb_init(&b);
    if (select) sb_puts(&b, "SELECT s.*");
    for (i = 0; i < n; i++) {
        sb_printf(&b, "%s%s AS ", i || select ? ", " : "", exprs[i]);
        quote_into(&b, names[i]);
    }
    if (select) sb_printf(&b, " FROM (%s) AS s", select);
    return sb_take(&b);
}

/* ------------------------------------------------------------------------
   Tables with a row by group
   ------------------------------------------------------------------------ */
static void on_into(sbuf *b, int n, const char *const *keys, const int *text)
{
    int i;
    for (i = 0; i < n; i++) {
        sb_puts(b, i ? " AND " : " ON ");
        sb_printf(b, text && text[i] ? "CAST(%s AS VARCHAR) = l.k%d" : "%s = l.k%d", keys[i], i + 1);
    }
}

char *xtx_sql_join(const char *table, int n, const char *const *keys, const int *text, int count)
{
    sbuf b;
    sb_init(&b);
    /* the groups are counted before the join repeats their rows */
    sb_printf(&b, count ? " LEFT JOIN (SELECT *, COUNT(*) OVER () AS ng FROM %s AS t) AS l" : " LEFT JOIN %s AS l", table);
    on_into(&b, n, keys, text);
    return sb_take(&b);
}

char *xtx_sql_joined(int n, const char *const *names, const char *count, int found)
{
    int i;
    sbuf b;
    sb_init(&b);
    for (i = 0; i < n; i++) {
        sb_printf(&b, "%sl.v%d AS ", i ? ", " : "", i + 1);
        quote_into(&b, names[i]);
    }
    if (count) {        /* (a key that is NULL matches nothing) */
        sb_puts(&b, found ? ", l.k1 IS NOT NULL AS " : ", l.ng AS ");
        quote_into(&b, count);
    }
    return sb_take(&b);
}

char *xtx_sql_join_values(int n, const char *const *levels, int p, const double *x, const char *key, int text)
{
    int i, j;
    sbuf b;
    sb_init(&b);
    sb_puts(&b, " LEFT JOIN (VALUES ");
    for (i = 0; i < n; i++) {
        sb_printf(&b, "%s(%s", i ? ", " : "", levels[i]);
        for (j = 0; j < p; j++) {
            sb_puts(&b, ", ");
            double_into(&b, x[(size_t) i * p + j]);
        }
        sb_puts(&b, ")");
    }
    sb_puts(&b, ") AS l(k1, ");
    names_into(&b, p, "v");
    sb_puts(&b, ")");
    on_into(&b, 1, &key, &text);
    return sb_take(&b);
}

char *xtx_sql_parquet(int n, const char *const *files)
{
    int i;
    sbuf b;
    sb_init(&b);
    sb_puts(&b, "SELECT * FROM read_parquet([");
    for (i = 0; i < n; i++) {
        if (i) sb_puts(&b, ", ");
        string_into(&b, files[i]);
    }
    sb_puts(&b, "])");
    return sb_take(&b);
}

/* The rows of a within Gram: the key as g, and the columns as x1, ... */
static void within_rows(sbuf *b, const char *source, const char *filter, const char *key, int p, const char *const *x)
{
    int i;
    sb_printf(b, " FROM (SELECT %s AS g", key);
    for (i = 0; i < p; i++) sb_printf(b, ", CAST((%s) AS DOUBLE) AS x%d", x[i], i + 1);
    sb_printf(b, " FROM %s AS s WHERE %s) AS input_rows", source, filter);
}

/* Moments within each group avoid subtracting large second moments.  Only a small number of groups, known already: the
   state of a group is quadratic in p.  Values that are not finite or extreme are kept out of DuckDB's covariance kernel:
   a group that is not complete sends the caller to the ordinary join. */
char *xtx_sql_within(int dialect, int groups, const char *source, const char *filter, const char *key,
                     int p, const char *const *x, double n)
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
        sb_puts(&b, "1 AS valid, COUNT(*) AS n FROM (SELECT ");
        for (i = 1; i <= p; i++) {
            if (i > 1) sb_puts(&b, ", ");
            sb_printf(&b, "x%d - CASE WHEN COUNT(x%d) OVER grp = COUNT(*) OVER grp "
                      "THEN SUM(x%d) OVER grp / COUNT(*) OVER grp END AS v%d", i, i, i, i);
        }
        within_rows(&b, source, filter, key, p, x);
        sb_puts(&b, " WINDOW grp AS (PARTITION BY g)) AS centered");
        return sb_take(&b);
    }
    if (!xtx_sql_has_group_covariance(dialect) || groups <= 0 || groups > 2000 || p < 1 || p > 3)
        return sb_take(&b);
    sb_puts(&b, "SELECT ");
    for (i = 1; i <= p * (p + 1) / 2; i++) sb_printf(&b, "SUM(m%d) AS p%d, ", i, i);
    sb_puts(&b, "BOOL_AND(ok) AS valid, SUM(n) AS n FROM (SELECT COUNT(*) AS n, ");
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
    /* (a missing key: the ordinary join refuses it) */
    if (dialect == 0) sb_puts(&b, " AND NOT (" KEY_MISSING("g") ")");
    sb_puts(&b, " AS ok FROM (SELECT g");
    for (i = 1; i <= p; i++)
        sb_printf(&b, ", CASE WHEN ABS(x%d) <= 1e6 THEN x%d END AS v%d", i, i, i);
    within_rows(&b, source, filter, key, p, x);
    sb_puts(&b, ") AS bounded GROUP BY g) AS moments");
    return sb_take(&b);
}

/* ------------------------------------------------------------------------
   Tables that several statistics read
   ------------------------------------------------------------------------ */
/* The rank of the keys k<from + 1>, ..., k<to>: exact, where a text of several keys could be that of two groups. */
static void rank_into(sbuf *b, int from, int to, const char *name)
{
    int i;
    for (i = from; i < to; i++) sb_printf(b, "%sk%d", i > from ? ", " : "DENSE_RANK() OVER (ORDER BY ", i + 1);
    sb_printf(b, ") AS %s", name);
}

char *xtx_sql_cells(int dialect, const char *source, const char *filter, int na, const char *const *a,
                    int nb, const char *const *b, int edges)
{
    int i, n = na + nb, ranks = !edges && nb && (na > 1 || nb > 1);
    sbuf s;
    sb_init(&s);
    sb_puts(&s, edges ? "SELECT ncell, " : "SELECT COUNT(*) AS nc, MIN(ncell) AS lo, MAX(ncell) AS hi, "
                                           "COUNT(CASE WHEN ncell = 1 THEN 1 END) AS ns, ");
    if (edges) {
        rank_into(&s, 0, na, "i, ");
        rank_into(&s, na, n, "j, ");
    } else if (nb) {
        sb_puts(&s, na == 1 ? "COUNT(DISTINCT k1) AS ng, " : "MAX(ranka) AS ng, ");
        if (nb == 1) sb_printf(&s, "COUNT(DISTINCT k%d) AS nh, ", n);
        else sb_puts(&s, "MAX(rankb) AS nh, ");
    }
    for (i = 0; i < n; i++) {
        char name[32];
        const char *k = name;
        snprintf(name, sizeof name, "k%d", i + 1);
        sb_puts(&s, i ? " OR " : edges ? "CASE WHEN " : "MAX(CASE WHEN ");
        fill(&s, dialect == 0 ? KEY_MISSING("$1") : "$1 IS NULL", &k);
    }
    sb_printf(&s, " THEN 1 ELSE 0 END%s AS bad FROM (", edges ? "" : ")");
    if (ranks) {
        sb_puts(&s, "SELECT ");
        rank_into(&s, 0, na, "ranka, ");
        rank_into(&s, na, n, "rankb, ");
        sb_puts(&s, "t.* FROM (");
    }
    sb_puts(&s, "SELECT COUNT(*) AS ncell");
    for (i = 0; i < n; i++) sb_printf(&s, ", %s AS k%d", i < na ? a[i] : b[i - na], i + 1);
    sb_printf(&s, " FROM %s AS s WHERE %s", source, filter);
    for (i = 0; i < n; i++) sb_printf(&s, "%s%s", i ? ", " : " GROUP BY ", i < na ? a[i] : b[i - na]);
    sb_puts(&s, ranks ? ") AS t) AS cells" : ") AS cells");
    return sb_take(&s);
}

#define X1 "CAST($1 AS DOUBLE)"
#define X2 "CAST($2 AS DOUBLE)"
#define PRESENT "NULLIF(" X1 ", " NAN_SQL ")"
static const struct { const char *name, *sql; } aggregates[] = {
    /* ("null" and "missing" as in the products of a design with a response, whose check xtx_sql_fuse() shares) */
    {"sum", "COALESCE(SUM(" X1 "), 0)"}, {"sum_present", "COALESCE(SUM(" PRESENT "), 0)"},
    {"prod_present", "COALESCE(PRODUCT(" PRESENT "), 1)"},
    {"null", "COALESCE(SUM(CASE WHEN " X1 " IS NULL THEN 1 ELSE 0 END), 0)"}, {"present", "COUNT(" PRESENT ")"},
    {"missing", "COALESCE(SUM(CASE WHEN " X1 " IS NULL OR isnan(" X1 ") THEN 1 ELSE 0 END), 0)"},
    {"true", "COUNT(CASE WHEN " PRESENT " <> 0 THEN 1 END)"}, {"false", "COUNT(CASE WHEN " PRESENT " = 0 THEN 1 END)"},
    {"min", "MIN(" PRESENT ")"}, {"max", "MAX(" PRESENT ")"},
    {"min_finite", "MIN(CASE WHEN isfinite(" X1 ") THEN " X1 " END)"},
    {"max_finite", "MAX(CASE WHEN isfinite(" X1 ") THEN " X1 " END)"},
};

/* The value and missing-value checks of a column must see the same
   draw. Use column positions, since two inputs can have identical SQL. */
static char *column_aggregates(const char *select, const char *filter, int n, const char *const *what,
                               int k, const char *const *x, const int *col)
{
    int i, bind = 0;
    size_t j;
    sbuf b;
    sb_init(&b);
    for (i = 0; i < k && !bind; i++) bind = xtx_sql_volatile(x[i], 0, NULL, NULL);
    if (bind < 0) return NULL;
    if (bind) {
        sb_puts(&b, "WITH __xtx_values AS MATERIALIZED (SELECT ");
        for (i = 0; i < k; i++) sb_printf(&b, "%s%s AS v%d", i ? ", " : "", x[i], i + 1);
        sb_printf(&b, " FROM (%s) AS s WHERE %s) ", select, filter);
    }
    sb_puts(&b, "SELECT ");
    for (i = 0; i < n; i++) {
        const char *sql = NULL;
        for (j = 0; !sql && j < sizeof aggregates / sizeof aggregates[0]; j++)
            if (!strcmp(what[i], aggregates[j].name)) sql = aggregates[j].sql;
        if (!sql) {
            sb_free(&b);
            return NULL;
        }
        {
            int p = col ? col[i] : i + 1;
            char name[32];
            const char *arg = x[p - 1];
            if (bind) { snprintf(name, sizeof name, "v%d", p); arg = name; }
            fill(&b, sql, &arg);
        }
        sb_printf(&b, " AS a%d, ", i + 1);
    }
    if (bind) sb_puts(&b, "COUNT(*) AS n FROM __xtx_values");
    else sb_printf(&b, "COUNT(*) AS n FROM (%s) AS s WHERE %s", select, filter);
    return sb_take(&b);
}

char *xtx_sql_aggregates(const char *select, const char *filter, int n, const char *const *what, const char *const *x)
{
    return column_aggregates(select, filter, n, what, n, x, NULL);
}

char *xtx_sql_products(const char *select, const char *filter, int n, const char *const *x, const int *kind, int k,
                       int ng, const char *const *ids, const char *const *names, const char *const *groups)
{
    int i, j, q = 0, with = 0;
    sbuf b;
    sb_init(&b);
    /* DuckDB reads the same materialized groups for the join and the count, even when a view under them is volatile. */
    for (i = 0; i < ng; i++)
        if (names && *names[i]) sb_printf(&b, "%s%s AS MATERIALIZED (%s)", with++ ? ", " : "WITH ", names[i], groups[i]);
    sb_puts(&b, with ? " SELECT " : "SELECT ");
    for (j = k; j < n; j++)
        for (i = 0; i < (k ? k : j + 1); i++) {
            const char *pair[2] = {x[i], x[j]};
            fill(&b, kind[i] == 2 && kind[j] == 2 ? "COUNT(*)" : kind[i] == 2 ? "COALESCE(SUM(" X2 "), 0)" :
                 kind[j] == 2 ? "COALESCE(SUM(" X1 "), 0)" : "COALESCE(SUM(" X1 " * " X2 "), 0)", pair);
            sb_printf(&b, " AS p%d, ", ++q);
        }
    for (i = 0; i < n; i++) if (!kind[i]) sb_printf(&b, "COUNT(CAST(%s AS DOUBLE)) AS n%d, ", x[i], i + 1);
    for (i = 0; i < ng; i++) {
        if (names && *names[i]) sb_printf(&b, "CASE WHEN BOOL_OR(s.%s_ng) THEN (SELECT COUNT(*) FROM %s) ELSE 0 END", ids[i], names[i]);
        else sb_printf(&b, "COALESCE(MAX(s.%s_ng), 0)", ids[i]);
        sb_printf(&b, " AS g%d, ", i + 1);
    }
    sb_printf(&b, "COUNT(*) AS n FROM (%s) AS s WHERE %s", select, filter);
    return sb_take(&b);
}

char *xtx_sql_gram(const char *source, int p, const int *cols, int scale)
{
    int i, j, k = 0;
    char ok[96] = "", root[160] = "";
    sbuf b;
    sb_init(&b);
    if (scale) {        /* the division comes before the product, and no root of a negative value is taken */
        snprintf(ok, sizeof ok, "s.v%d > 0 AND isfinite(s.v%d)", scale, scale);
        snprintf(root, sizeof root, " / SQRT(CASE WHEN %s THEN s.v%d END)", ok, scale);
    }
    sb_puts(&b, "SELECT ");
    for (j = 0; j < p; j++)
        for (i = 0; i <= j; i++)
            sb_printf(&b, "COALESCE(SUM((s.v%d%s) * (s.v%d%s)), 0) AS p%d, ", cols[i], root, cols[j], root, ++k);
    for (i = 0; i < p; i++) sb_printf(&b, "COUNT(s.v%d) AS n%d, ", cols[i], i + 1);
    if (scale) sb_printf(&b, "COALESCE(SUM(s.v%d), 0) AS total, COUNT(s.v%d) AS present, "
                         "COUNT(CASE WHEN %s THEN 1 END) AS valid, ", scale, scale, ok);
    sb_printf(&b, "COALESCE(SUM(s.n), 0) AS nr, COUNT(*) AS n FROM (%s) AS s WHERE 1 = 1", source);
    return sb_take(&b);
}

/* ", <open>v<i><close>" AS v<i> for each of n columns v1, ..., NULL where a value is missing. */
static void each_into(sbuf *b, int n, const char *open, const char *close)
{
    int i;
    for (i = 1; i <= n; i++) sb_printf(b, ", CASE WHEN COUNT(v%d) = COUNT(*) THEN %sv%d%s END AS v%d", i, open, i, close, i);
}

char *xtx_sql_sparse(const char *source, const char *filter, const char *g, const char *h, const char *w,
                     int p, const char *const *x, int gram)
{
    int i;
    sbuf b;
    sb_init(&b);
    sb_puts(&b, "WITH raw AS (SELECT ");
    checked_key_into(&b, g);
    sb_puts(&b, " AS kg, ");
    checked_key_into(&b, h);
    sb_printf(&b, " AS kh, CAST((%s) AS DOUBLE) AS wt", w);
    for (i = 0; i < p; i++) sb_printf(&b, ", CAST((%s) AS DOUBLE) AS v%d", x[i], i + 1);
    /* The totals of a group are sums over its rows: a sum of the totals of its cells would add signed weights in another
       order. */
    sb_printf(&b, " FROM %s AS s WHERE %s), sums AS (SELECT kg, kh, GROUPING(kh) AS total, COUNT(*) AS nr, "
              "CASE WHEN COUNT(wt) = COUNT(*) THEN SUM(wt) END AS n", source, filter);
    each_into(&b, p, "SUM(", ")");
    sb_puts(&b, " FROM raw GROUP BY GROUPING SETS ((kg, kh), (kg))), "
            "cells AS (SELECT kg, kh, n, nr FROM sums WHERE total = 0), "
            "totals AS (SELECT *, COUNT(*) OVER () AS ng FROM sums WHERE total = 1), "
            "a AS (SELECT c.kg, c.kh, c.n, c.nr, t.ng, CASE WHEN t.n IS NULL OR NOT isfinite(t.n) OR t.n = 0 "
            "THEN error('Group weight totals must be finite and nonzero.') ELSE t.n END AS d");
    for (i = 1; i <= p; i++) sb_printf(&b, ", t.v%d", i);
    sb_puts(&b, " FROM cells c JOIN totals t ON c.kg = t.kg) ");
    if (gram) {         /* (the rows are counted once, in the smaller of the two parts) */
        sb_printf(&b, "SELECT 0 AS rhs, a.kh AS i, c.kh AS j, %s, SUM(a.n * (c.n / a.d)) AS z, SUM(c.n * (a.n / a.d)) AS zt",
                  p ? "NULL AS nr, NULL AS ng" : "SUM(a.nr) AS nr, MAX(a.ng) AS ng");
        for (i = 1; i <= p; i++) sb_printf(&b, ", NULL AS v%d", i);
        sb_puts(&b, " FROM a JOIN cells c ON a.kg = c.kg AND a.kh <= c.kh GROUP BY a.kh, c.kh");
    }
    if (p) {
        sb_printf(&b, "%sSELECT 1 AS rhs, kh AS i, kh AS j, SUM(nr) AS nr, MAX(ng) AS ng, NULL AS z, NULL AS zt",
                  gram ? " UNION ALL " : "");
        each_into(&b, p, "SUM(n * (", " / d))");
        sb_puts(&b, " FROM a GROUP BY kh");
    }
    return sb_take(&b);
}

char *xtx_sql_cell_sums(const char *source, const char *filter, int nkeys, const char *const *keys,
                        const char *const *x, int nsums, const int *len, const int *factors,
                        int ncounted, const int *counted, double limit)
{
    int i, j, k = 0;
    sbuf b;
    sb_init(&b);
    sb_puts(&b, "SELECT ");
    named_into(&b, nkeys, keys, "k", 0);
    sb_puts(&b, "COUNT(*) AS n");
    for (i = 0; i < nsums; i++) {
        sb_puts(&b, ", SUM(");
        for (j = 0; j < len[i]; j++, k++) sb_printf(&b, "%s%s", j ? " * " : "", x[factors[k] - 1]);
        sb_printf(&b, ") AS m%d", i + 1);
    }
    for (i = 0; i < ncounted; i++) sb_printf(&b, ", COUNT(%s) AS valid%d", x[counted[i] - 1], i + 1);
    sb_printf(&b, " FROM %s AS s WHERE %s GROUP BY ALL LIMIT %.0f", source, filter, limit);
    return sb_take(&b);
}

/* ------------------------------------------------------------------------
   The builders by name
   ------------------------------------------------------------------------ */
/* The arguments of each: s a string, S strings, n a number, N numbers; ? it may be absent (no entries, or left out at
   the end). */
static const struct { const char *op, *sig; } builders[] = {
    {"fn", "sS"}, {"fn_once", "sS"}, {"condition", "ssn?sn?n"}, {"reduce", "sssSS?ss?n?n?N"}, {"within", "snsssS?n"}, {"var_ok", "n?sSS?N"},
    {"all_ok", "S"}, {"filter_ok", "S"}, {"na_terms", "sS"}, {"count", "s?s"}, {"count_missing", "ss"},
    {"key_range", "ss"}, {"copy", "ss"}, {"distinct", "ssS?s?N"}, {"types", "sS"},
    {"numbers", "sss"}, {"first_type", "ss"}, {"rows", "ssS?S?n"}, {"shift", "sn"}, {"norms", "ssS"},
    {"definitions", "s"}, {"source", "ss?S?S?N?s"}, {"catalog", "S"}, {"date", "s"}, {"where", "ss"}, {"constants", "S?N?s"}, {"items", "?sSS"}, {"parquet", "S"},
    {"join", "sS?N?n"}, {"joined", "S?s?n"}, {"join_values", "SNs?n"},
    {"aggregates", "ssSS?N"}, {"products", "ssSN?n?S?S?S"}, {"cells", "sssS?S?n"}, {"gram", "sN?n"},
    {"sparse", "sssss?S?n"}, {"cell_sums", "ssSS?N?N?Nn"},
    {"eval_copy", "sss"}, {"eval_rows", "sss?snnS"}, {"eval_join", "sssnssS"}, {"drop_table", "s"}, {"store", "nsss?S"},
};
enum { MAX_ARGS = 10 };

static const char *str(const xtx_sql_arg *a) { return a->n ? a->s[0] : NULL; }
static int num(const xtx_sql_arg *a) { return a->n ? (int) a->x[0] : 0; }

/* Numbers as integers; NULL for none, or when memory runs out. */
static int *ints(const xtx_sql_arg *a)
{
    int i, *out = a->n ? (int *) xtx_alloc((size_t) a->n, sizeof(int)) : NULL;
    for (i = 0; out && i < a->n; i++) out[i] = (int) a->x[i];
    return out;
}

/* Are the numbers from 1 to n? */
static int in_range(const xtx_sql_arg *a, int n)
{
    int i;
    for (i = 0; i < a->n; i++) if (!(a->x[i] >= 1 && a->x[i] <= n)) return 0;
    return 1;
}

int xtx_sql_text(const char *op, int na, const xtx_sql_arg *args, char **out)
{
    const char *c = NULL;
    size_t k;
    int i = 0;
    xtx_sql_arg a[MAX_ARGS] = {{0, NULL, NULL}};
    *out = NULL;
    for (k = 0; !c && k < sizeof builders / sizeof builders[0]; k++) if (!strcmp(op, builders[k].op)) c = builders[k].sig;
    if (!c) return -2;
    for (; *c; c++, i++) {
        int absent = *c == '?', text;
        c += absent;
        text = *c == 's' || *c == 'S';
        if (i < na) a[i] = args[i];
        else if (!absent) return -2;
        if (a[i].n && (text ? !a[i].s : !a[i].x)) return -2;
        if ((*c == 's' || *c == 'n') && a[i].n != 1 && !(absent && !a[i].n)) return -2;
    }
    if (na > i) return -2;
    if (!strcmp(op, "fn")) *out = xtx_sql_fn(str(a), a[1].n, a[1].s);
    else if (!strcmp(op, "fn_once")) *out = xtx_sql_fn_once(str(a), a[1].n, a[1].s);
    else if (!strcmp(op, "condition")) {
        if (!a[3].n && strcmp(str(a), "is.na")) return -2;
        *out = xtx_sql_condition(str(a), str(a + 1), num(a + 2), str(a + 3), num(a + 4), num(a + 5));
    } else if (!strcmp(op, "reduce")) {
        xtx_sql_reduce_req q = {0};
        q.stat = str(a); q.source = str(a + 1); q.filter = str(a + 2);
        q.nkeys = a[3].n; q.keys = a[3].s; q.nx = a[4].n; q.x = a[4].s; q.w = str(a + 5);
        q.dialect = xtx_sql_dialect(str(a + 6)); q.strict = num(a + 7); q.constant = num(a + 8); q.text = ints(a + 9);
        if (q.dialect < 0 || (q.text && a[9].n != q.nkeys)) return -2;
        *out = xtx_sql_reduce(&q);
    }
    else if (!strcmp(op, "within"))
        *out = xtx_sql_within(xtx_sql_dialect(str(a)), num(a + 1), str(a + 2), str(a + 3), str(a + 4), a[5].n, a[5].s,
                              a[6].n ? a[6].x[0] : 0);
    else if (!strcmp(op, "var_ok")) {
        if (a[4].n != a[3].n) return -2;
        *out = xtx_sql_var_ok(num(a), str(a + 1), a[2].n, a[2].s, a[3].n, a[3].s, ints(a + 4));
    }
    else if (!strcmp(op, "all_ok")) *out = xtx_sql_all_ok(a[0].n, a[0].s);
    else if (!strcmp(op, "filter_ok")) *out = xtx_sql_filter_ok(a[0].n, a[0].s);
    else if (!strcmp(op, "na_terms")) *out = xtx_sql_na_terms(str(a), a[1].n, a[1].s);
    else if (!strcmp(op, "count")) *out = xtx_sql_count(str(a), str(a + 1));
    else if (!strcmp(op, "count_missing")) *out = xtx_sql_count_missing(str(a), str(a + 1));
    else if (!strcmp(op, "key_range")) *out = xtx_sql_key_range(str(a), str(a + 1));
    else if (!strcmp(op, "copy")) *out = xtx_sql_copy(str(a), str(a + 1));
    else if (!strcmp(op, "numbers")) *out = xtx_sql_numbers(str(a), str(a + 1), str(a + 2));
    else if (!strcmp(op, "rows")) {
        if (a[3].n && a[3].n != a[2].n) return -2;
        *out = xtx_sql_rows(str(a), str(a + 1), a[2].n, a[2].s, a[3].s, a[4].n ? num(a + 4) : -1);
    }
    else if (!strcmp(op, "shift")) *out = xtx_sql_shift(str(a), a[1].x[0]);
    else if (!strcmp(op, "norms")) *out = xtx_sql_norms(str(a), str(a + 1), a[2].n, a[2].s);
    else if (!strcmp(op, "first_type")) *out = xtx_sql_first_type(str(a), str(a + 1));
    else if (!strcmp(op, "definitions")) *out = xtx_sql_definitions(str(a));
    else if (!strcmp(op, "source")) {
        if (a[3].n != a[2].n || a[4].n != a[2].n || (a[2].n && !a[5].n)) return -2;
        *out = xtx_sql_source(str(a), str(a + 1), a[2].n, a[2].s, a[3].s, a[4].x, str(a + 5));
    }
    else if (!strcmp(op, "catalog")) {
        if (a[0].n < 1 || a[0].n > 3) return -2;
        *out = xtx_sql_catalog(a[0].n, a[0].s);
    }
    else if (!strcmp(op, "date")) *out = xtx_sql_date(str(a));
    else if (!strcmp(op, "where")) *out = xtx_sql_where(str(a), str(a + 1));
    else if (!strcmp(op, "cells")) {
        if (!a[3].n || xtx_sql_dialect(str(a)) < 0) return -2;
        *out = xtx_sql_cells(xtx_sql_dialect(str(a)), str(a + 1), str(a + 2), a[3].n, a[3].s, a[4].n, a[4].s, num(a + 5));
    }
    else if (!strcmp(op, "aggregates")) {
        if (na == 5) {
            if (a[2].n != a[4].n || !in_range(a + 4, a[3].n)) return -2;
            *out = column_aggregates(str(a), str(a + 1), a[2].n, a[2].s, a[3].n, a[3].s, ints(a + 4));
        } else {
            if (a[2].n != a[3].n) return -2;
            *out = xtx_sql_aggregates(str(a), str(a + 1), a[2].n, a[2].s, a[3].s);
        }
    }
    else if (!strcmp(op, "products")) {
        if (a[3].n != a[2].n || num(a + 4) < 0 || num(a + 4) > a[2].n || (a[6].n && a[6].n != a[5].n) || a[7].n != a[6].n)
            return -2;
        *out = xtx_sql_products(str(a), str(a + 1), a[2].n, a[2].s, ints(a + 3), num(a + 4), a[5].n, a[5].s,
                                a[6].n ? a[6].s : NULL, a[7].s);
    }
    else if (!strcmp(op, "gram")) *out = xtx_sql_gram(str(a), a[1].n, ints(a + 1), num(a + 2));
    else if (!strcmp(op, "sparse"))
        *out = xtx_sql_sparse(str(a), str(a + 1), str(a + 2), str(a + 3), str(a + 4), a[5].n, a[5].s, num(a + 6));
    else if (!strcmp(op, "cell_sums")) {
        double factors = 0;
        for (i = 0; i < a[4].n; i++) factors += a[4].x[i];
        if (factors != a[5].n || !in_range(a + 5, a[3].n) || !in_range(a + 6, a[3].n)) return -2;
        *out = xtx_sql_cell_sums(str(a), str(a + 1), a[2].n, a[2].s, a[3].s, a[4].n, ints(a + 4), ints(a + 5), a[6].n,
                                 ints(a + 6), a[7].x[0]);
    }
    else if (!strcmp(op, "eval_copy")) *out = xtx_sql_eval_copy(str(a), str(a + 1), str(a + 2));
    else if (!strcmp(op, "eval_rows"))
        *out = xtx_sql_eval_rows(str(a), str(a + 1), str(a + 2), str(a + 3), a[4].x[0], a[5].x[0], a[6].n, a[6].s);
    else if (!strcmp(op, "eval_join"))
        *out = xtx_sql_eval_join(str(a), str(a + 1), str(a + 2), num(a + 3), str(a + 4), str(a + 5), a[6].n, a[6].s);
    else if (!strcmp(op, "store")) {
        if (num(a) < 0 || num(a) > 2) return -2;
        *out = xtx_sql_store(num(a), str(a + 1), str(a + 2), str(a + 3), a[4].n, a[4].s);
    }
    else if (!strcmp(op, "drop_table")) *out = xtx_sql_drop_table(str(a));
    else if (!strcmp(op, "distinct")) {
        if (a[4].n && a[4].n != a[2].n) return -2;
        *out = xtx_sql_distinct(str(a), str(a + 1), a[2].n, a[2].s, ints(a + 4), str(a + 3));
    }
    else if (!strcmp(op, "constants")) *out = xtx_sql_constants(a[0].n, a[0].s, a[1].n, a[1].x, str(a + 2));
    else if (!strcmp(op, "items")) {
        if (a[1].n != a[2].n) return -2;
        *out = xtx_sql_items(str(a), a[1].n, a[1].s, a[2].s);
    }
    else if (!strcmp(op, "parquet")) *out = xtx_sql_parquet(a[0].n, a[0].s);
    else if (!strcmp(op, "join")) {
        if (a[2].n && a[2].n != a[1].n) return -2;
        *out = xtx_sql_join(str(a), a[1].n, a[1].s, ints(a + 2), num(a + 3));
    }
    else if (!strcmp(op, "joined")) *out = xtx_sql_joined(a[0].n, a[0].s, str(a + 1), num(a + 2));
    else if (!strcmp(op, "join_values")) {
        if (!a[0].n || a[1].n % a[0].n) return -2;
        *out = xtx_sql_join_values(a[0].n, a[0].s, a[1].n / a[0].n, a[1].x, str(a + 2), num(a + 3));
    }
    else *out = xtx_sql_types(str(a), a[1].n, a[1].s);
    return *out ? 0 : !strncmp(op, "fn", 2) || !strcmp(op, "condition") || !strcmp(op, "reduce") || !strcmp(op, "date") ? -2 : -1;
}
