/*
 *  XtX core: the SQL of the columns and statistics of a remote design, for both hosts (see xtx_core.h): functions and
 *  conditions of SQL expressions, statistics of columns within groups, and one entry point by name, xtx_sql_text().
 *
 *  The hosts choose the rule where R and NumPy differ (a missing value in a comparison, a power); the text is here.
 *  The scans of a design are in sql.c, and dialect.c translates the statements for other databases.
 */

#include <float.h>
#include "xtx_sbuf.h"

#define NAN_SQL "CAST('NaN' AS DOUBLE)"

/* A polynomial in `x`, a SQL expression: the coefficients of the highest degree first (Horner). */
typedef struct { const char *x; int n; const char *co[9]; } polynomial;

static void polynomial_into(sbuf *b, const polynomial *p)
{
    int i;
    for (i = 1; i < p->n; i++) sb_puts(b, "(");
    sb_puts(b, p->co[0]);
    for (i = 1; i < p->n; i++) sb_printf(b, " * %s + %s)", p->x, p->co[i]);
}

/* `sql` with $1, $2, ... replaced by the arguments. */
static void expand(sbuf *b, const char *sql, const char *const *a, const polynomial *p)
{
    const char *d;
    for (; (d = strchr(sql, '$')); sql = d + 2) {
        sb_add(b, sql, (size_t) (d - sql));
        int i = d[1] - '1';
        if (p) polynomial_into(b, p + i);
        else sb_puts(b, a[i]);
    }
    sb_puts(b, sql);
}

static void fill(sbuf *b, const char *sql, const char *const *a) { expand(b, sql, a, NULL); }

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

/* gammafn.c and lgammafn.c of R's nmath, for a double $1, with their cases written out, so that the edges do not depend on the C
   library under DuckDB: that is called only on finite arguments in its well-behaved range (and on 1 elsewhere, as DuckDB
   evaluates every branch).  LGAMMA(y) is that of a finite y >= 1; SINPI is exact for |x| < 2^52. */
#define INF_SQL "CAST('Infinity' AS DOUBLE)"
#define LGAMMA(y) "(CASE WHEN " y " > 1e17 THEN " y " * (ln(" y ") - 1) ELSE lgamma(CASE WHEN " y " > 1e17 THEN " \
    "CAST(1 AS DOUBLE) ELSE " y " END) END)"
#define REFLECTED "(CASE WHEN $1 < -10 THEN 1 - $1 ELSE CAST(1 AS DOUBLE) END)"
#define SINPI "sin(pi() * ($1 - 2 * floor($1 / 2)))"
#define POLE "($1 <= 0 AND $1 = floor($1))"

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
    /* the replacement of a table in one transaction, or in a part of that of the user */
    {"begin", 0, "BEGIN"}, {"commit", 0, "COMMIT"}, {"rollback", 0, "ROLLBACK"}, {"savepoint", 0, "SAVEPOINT xtx_replace"},
    {"rollback_to", 0, "ROLLBACK TO SAVEPOINT xtx_replace"}, {"release", 0, "RELEASE SAVEPOINT xtx_replace"},
    {"round_even", 1, "round_even($1, 0)"}, {"itself", 1, "$1"},
    {"zero", 1, "(CASE WHEN $1 IS NULL OR isnan($1) OR isinf($1) OR $1 = 0 THEN $1 ELSE CAST(0 AS DOUBLE) END)"},
    {"gamma", 1, "(CASE WHEN isnan($1) THEN " NAN_SQL " WHEN $1 = " INF_SQL " THEN " INF_SQL " WHEN $1 = 0 OR ($1 < 0 AND $1 = "
                 "floor($1)) THEN " NAN_SQL " WHEN $1 > 171.61447887182298 THEN " INF_SQL " WHEN $1 < -170.5674972726612 THEN "
                 "CAST(0 AS DOUBLE) WHEN abs($1) < 2.2474362225598545e-308 THEN (CASE WHEN $1 > 0 THEN " INF_SQL " ELSE -" INF_SQL
                 " END) WHEN $1 > 10 THEN exp(lgamma(CASE WHEN isnan($1) OR $1 <= 10 OR $1 > 171.61447887182298 THEN "
                 "CAST(11 AS DOUBLE) ELSE $1 END)) ELSE gamma(CASE WHEN isnan($1) OR isinf($1) OR " POLE " OR abs($1) < "
                 "2.2474362225598545e-308 OR $1 > 10 OR $1 < -170.5674972726612 THEN CAST(1 AS DOUBLE) ELSE $1 END) END)"},
    {"lgamma", 1, "(CASE WHEN isnan($1) THEN " NAN_SQL " WHEN isinf($1) OR " POLE " THEN " INF_SQL " WHEN abs($1) < 1e-306 THEN "
                  "-ln(abs($1)) WHEN abs($1) > 2.5327372760800758e+305 THEN " INF_SQL " WHEN $1 > 1e17 THEN $1 * (ln($1) - 1) "
                  "WHEN $1 < -10 THEN ln(pi() / abs(" SINPI ")) - " LGAMMA(REFLECTED) " ELSE lgamma(CASE WHEN isnan($1) OR "
                  "isinf($1) OR " POLE " OR abs($1) < 1e-306 OR $1 > 1e17 OR $1 < -10 THEN CAST(1 AS DOUBLE) ELSE $1 END) END)"},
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
   Macros of DuckDB, for functions of R that it has not, or not to the last digits
   ------------------------------------------------------------------------ */
/* pnorm.c (Cody 1969) and qnorm.c (Wichura 1988, AS 241) of R's nmath: the numerator and the denominator of each of their
   three ratios. */
#define QNORM_R "(0.180625 - (p - 0.5)*(p - 0.5))"
#define QNORM_T "sqrt(-ln(least(p, 1 - p)))"
static const polynomial pnorm_ratios[] = {
    {"x*x", 5,
        {"0.065682337918207448", "2.2352520354606837", "161.02823106855587", "1067.6894854603709",
         "18154.981253343562"}},
    {"x*x", 5,
        {"1", "47.202581904688245", "976.09855173777669", "10260.932208618979", "45507.789335026733"}},
    {"abs(x)", 9,
        {"1.0765576773720192e-08", "0.39894151208813466", "8.8831497943883768", "93.506656132177852",
         "597.27027639480025", "2494.5375852903726", "6848.1904505362827", "11602.65143764735",
         "9842.7148383839776"}},
    {"abs(x)", 9,
        {"1", "22.266688044328117", "235.38790178262499", "1519.3775994075547", "6485.5582982667611",
         "18615.571640885097", "34900.952721145979", "38912.00328609327", "19685.429676859992"}},
    {"(1.0/(x*x))", 6,
        {"0.023073441764940174", "0.215898534057957", "0.12740116116024736", "0.022235277870649807",
         "0.0014216191932278934", "2.9112874951168793e-05"}},
    {"(1.0/(x*x))", 6,
        {"1", "1.2842600961449111", "0.46823821248086511", "0.065988137868928556", "0.0037823963320275824",
         "7.2975155508396618e-05"}}
}, qnorm_ratios[] = {
    {QNORM_R, 8,
        {"2509.0809287301227", "33430.575583588128", "67265.770927008707", "45921.95393154987",
         "13731.693765509461", "1971.5909503065513", "133.14166789178438", "3.3871328727963665"}},
    {QNORM_R, 8,
        {"5226.4952788525461", "28729.085735721943", "39307.895800092709", "21213.794301586597",
         "5394.1960214247511", "687.18700749205789", "42.313330701600911", "1"}},
    {"(" QNORM_T " - 1.6)", 8,
        {"0.00077454501427834139", "0.022723844989269184", "0.24178072517745061", "1.2704582524523684",
         "3.6478483247632045", "5.769497221460691", "4.6303378461565456", "1.4234371107496835"}},
    {"(" QNORM_T " - 1.6)", 8,
        {"1.0507500716444169e-09", "0.00054759380849953455", "0.015198666563616457", "0.14810397642748008",
         "0.68976733498510001", "1.6763848301838038", "2.053191626637759", "1"}},
    {"(" QNORM_T " - 5)", 8,
        {"2.0103343992922881e-07", "2.7115555687434876e-05", "0.0012426609473880784", "0.026532189526576124",
         "0.29656057182850487", "1.7848265399172913", "5.4637849111641144", "6.6579046435011033"}},
    {"(" QNORM_T " - 5)", 8,
        {"2.0442631033899397e-15", "1.4215117583164459e-07", "1.8463183175100548e-05", "0.00078686913114561329",
         "0.014875361290850615", "0.13692988092273581", "0.59983220655588798", "1"}}
};

#define PNORM_X "(trunc(abs(x)*16)/16)"
#define PNORM_TAIL(ratio) "(CASE WHEN x > 0 THEN 1 - " PNORM_EXP(ratio) " ELSE " PNORM_EXP(ratio) " END)"
#define PNORM_EXP(ratio) "(exp(-" PNORM_X "*" PNORM_X "*0.5) * exp(-((abs(x) - " PNORM_X ")*(abs(x) + " PNORM_X "))*0.5) * " \
    ratio ")"
#define SQRT_1_2PI "0.398942280401432677939946059934"

/* dnorm.c: for |x| >= 5, exp() of a split square; 0 where it underflows, sqrt(-2 ln 2 (DBL_MIN_EXP + 1 - DBL_MANT_DIG)),
   and at the infinities. */
#define DNORM_X "(round(abs(x) * 65536) / 65536)"

/* R_pow_di(10, m) for |m| < 512 (pow() can differ in the last bit for m > 22): the product of the squares 10^(2^b) for the
   bits b of |m|, in the order of R_pow_di() (a factor 1 for the bits not set: exact), and its inverse for m < 0.  (No table
   of 401 values: a list literal in a macro is copied, and bound, at each call.) */
#define TEN(e) "CAST('1" e "' AS DOUBLE)"
#define TENS "[" TEN("") ", " TEN("0") ", " TEN("00") ", " TEN("000") ", " TEN("0000") ", " TEN("00000") ", " TEN("000000") \
    ", " TEN("0000000") ", " TEN("00000000") ", " TEN("000000000") ", " TEN("0000000000") ", " TEN("00000000000") ", " \
    TEN("000000000000") ", " TEN("0000000000000") ", " TEN("00000000000000") ", " TEN("000000000000000") "]"
#define SQUARE(m, b, ten) " * CASE WHEN (" m " >> " b ") & 1 = 1 THEN CAST('" ten "' AS DOUBLE) ELSE 1 END)"
#define POW10(m) "(((((" "(" TENS ")[(" m " & 15) + 1]" SQUARE(m, "4", "10000000000000000") \
    SQUARE(m, "5", "1.0000000000000001e+32") SQUARE(m, "6", "1.0000000000000002e+64") \
    SQUARE(m, "7", "1.0000000000000003e+128") SQUARE(m, "8", "1.0000000000000005e+256")
#define TEN_308 "CAST('1.0000000000000006e+308' AS DOUBLE)"

/* fround.c: x10 = (|x| pw) p1, then the nearer of floor(x10) and ceiling(x10) over pw and p1 (the odd one up on a tie), where
   pw p1 is 10^dig, p1 = 1 if dig <= 308.  No rounding if dig + log10(|x|) > 15.  (M_LOG10_2 as text: the cast is correctly
   rounded, where a decimal literal might not be.) */
#define X10 "((abs(x) * pw) * p1)"
#define DOWN "(floor(" X10 ") / pw / p1)"
#define UP "(ceil(" X10 ") / pw / p1)"
#define SIZE "(CASE WHEN isfinite(x) AND x <> 0 THEN abs(x) ELSE 1 END)"
#define ITSELF "CASE WHEN x IS NULL OR isnan(x) OR isinf(x) OR x = 0 THEN x "

/* fprec.c: l = log10(|x|), e10 = dig - 1 - floor(l), and w, the powers of 10 of e10 that the branches use.  A lambda binds
   each once (a macro copies its arguments, xtx_pow10() its own at 19 places). */
#define E10 "CAST(dig - 1 - floor(xtx_l) AS BIGINT)"
#define E2 "(dig + CASE WHEN " E10 " > 0 THEN 22 ELSE -22 END)"

/* Each gives NULL for NULL, and NaN for NaN, which DuckDB orders above every number (x > 0 holds for it).  $1, ...: the
   ratios of `p`. */
static const struct { const char *name, *args; const polynomial *p; const char *sql; } macros[] = {
    {"xtx_pnorm", "x", pnorm_ratios,
     "CASE WHEN abs(x) <= 0.67448975 THEN 0.5 + (x * $1) / $2 WHEN abs(x) <= 5.656854249492380195206754896838 THEN "
     PNORM_TAIL("($3 / $4)") " WHEN abs(x) < 50 THEN "
     PNORM_TAIL("((" SQRT_1_2PI " - ((1.0/(x*x)) * $5) / $6) / abs(x))")
     " ELSE (CASE WHEN x < 0 THEN 0.0 WHEN NOT isnan(x) THEN 1.0 ELSE x END) END"},
    /* -Inf at 0, Inf at 1, NaN outside [0, 1] */
    {"xtx_qnorm", "p", qnorm_ratios,
     "CASE WHEN p > 0 AND p < 1 THEN (CASE WHEN abs(p - 0.5) <= 0.425 THEN (p - 0.5) * $1 / $2 ELSE (CASE WHEN p < 0.5 THEN -1 "
     "ELSE 1 END) * (CASE WHEN " QNORM_T " <= 5 THEN $3 / $4 ELSE $5 / $6 END) END) WHEN p = 0 THEN CAST('-Infinity' AS "
     "DOUBLE) WHEN p = 1 THEN CAST('Infinity' AS DOUBLE) ELSE p * " NAN_SQL " END"},
    {"xtx_dnorm", "x", NULL,
     "CASE WHEN abs(x) < 5 THEN " SQRT_1_2PI " * exp(-0.5 * x * x) WHEN abs(x) <= 38.568041815493338 THEN " SQRT_1_2PI
     " * exp(-0.5 * " DNORM_X " * " DNORM_X ") * exp((-0.5 * (abs(x) - " DNORM_X ") - " DNORM_X ") * (abs(x) - " DNORM_X
     ")) WHEN NOT isnan(x) THEN 0.0 ELSE x END"},
    {"xtx_pcauchy", "x", NULL,
     "CASE WHEN abs(x) > 1 THEN (CASE WHEN x > 0 THEN 1 - atan(1 / x) / pi() ELSE -atan(1 / x) / pi() END) "
     "ELSE 0.5 + atan(x) / pi() END"},
    /* Kahan's trick for either sign, (w - 1) x / ln(w) with w = exp(x); x itself where w rounds to 1, -1 where w - 1 rounds to
       -1, exp(x) where it is large */
    {"xtx_expm1", "x", NULL,
     "CASE WHEN x > 40 THEN exp(x) WHEN exp(x) = 1 THEN x WHEN exp(x) - 1 = -1 THEN -1.0 "
     "ELSE (exp(x) - 1) * x / ln(exp(x)) END"},
    {"xtx_pow10", "m", NULL,
     "CASE WHEN m >= 0 THEN " POW10("CAST(m AS BIGINT)") " ELSE 1 / " POW10("CAST(-m AS BIGINT)") " END"},
    {"xtx_round_digits", "x, dig, pw, p1", NULL,
     ITSELF "WHEN CAST('0.301029995663981195213738894724493027' AS DOUBLE) * (0.5 + floor(log2(" SIZE "))) + dig > 15 THEN x "
     "ELSE sign(x) * (CASE WHEN (" UP " - abs(x)) < (abs(x) - " DOWN ") OR (fmod(floor(" X10 "), 2) = 1 AND (" UP
     " - abs(x)) = (abs(x) - " DOWN ")) THEN " UP " ELSE " DOWN " END) END"},
    {"xtx_signif", "x, dig, thr, lmax", NULL,
     ITSELF "ELSE sign(x) * list_transform([log10(" SIZE ")], lambda xtx_l: list_transform([[" E10 ", xtx_pow10(" E10
     " - 308), xtx_pow10(abs(" E10 ")), xtx_pow10(" E2 "), xtx_pow10(" E10 " - " E2 ")]], lambda xtx_w: "
     "CASE WHEN abs(xtx_l) < 306 THEN (CASE WHEN xtx_w[1] > 308 THEN (round_even((abs(x) * " TEN_308 ") * xtx_w[2], 0) / "
     TEN_308 ") / xtx_w[2] WHEN xtx_w[1] > 0 THEN round_even(abs(x) * xtx_w[3], 0) / xtx_w[3] "
     "ELSE round_even(abs(x) / xtx_w[3], 0) * xtx_w[3] END) ELSE floor((abs(x) * xtx_w[4]) * xtx_w[5] "
     "+ CASE WHEN lmax - xtx_l >= thr THEN CAST(0.5 AS DOUBLE) ELSE CAST(0 AS DOUBLE) END) / xtx_w[4] / xtx_w[5] END)[1])[1] END"},
};

char *xtx_sql_macro(const char *name)
{
    sbuf b;
    size_t i;
    for (i = 0; i < sizeof macros / sizeof macros[0] && strcmp(name, macros[i].name); i++) ;
    if (i == sizeof macros / sizeof macros[0]) return NULL;
    sb_init(&b);
    sb_printf(&b, "CREATE OR REPLACE TEMP MACRO %s(%s) AS (", name, macros[i].args);
    expand(&b, macros[i].sql, NULL, macros[i].p);
    sb_puts(&b, ")");
    return sb_take(&b);
}

/* R_pow_di(10, n): repeated squaring, whose last bits pow() does not have. */
static double ten_to(int n)
{
    double x = 10, z = 1;
    unsigned m = (unsigned) (n < 0 ? -n : n);
    for (; m; m >>= 1, x *= x) if (m & 1) z *= x;
    return n < 0 ? 1 / z : z;
}

/* A call of a macro on `x` with an integer and two numbers. */
static char *digits_into(const char *macro, const char *x, int digits, double a, double b)
{
    sbuf s;
    sb_init(&s);
    sb_printf(&s, "%s(%s, %d, ", macro, x, digits);
    double_into(&s, a);
    sb_puts(&s, ", ");
    double_into(&s, b);
    sb_puts(&s, ")");
    return sb_take(&s);
}

char *xtx_sql_round(const char *x, double digits)
{
    int d;
    if (digits > 323) return xtx_sql_fn("itself", 1, &x);
    if (digits < -308) return xtx_sql_fn("zero", 1, &x);
    if (digits == 0) return xtx_sql_fn("round_even", 1, &x);
    d = (int) floor(digits + 0.5);
    return digits_into("xtx_round_digits", x, d, ten_to(d > 308 ? 308 : d), d > 308 ? ten_to(d - 308) : 1);
}

char *xtx_sql_signif(const char *x, double digits)
{
    int d;
    if (digits > 22.5 || (d = digits < 1 ? 1 : (int) floor(digits + 0.5)) > 22) return xtx_sql_fn("itself", 1, &x);
    return digits_into("xtx_signif", x, d, ten_to(-d), log10(DBL_MAX));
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
        /* (not a CAST: MySQL has none to TIMESTAMP, and that of Trino rounds to 1 ms) */
        if (type) sb_printf(&b, "%s ", type);
        string_into(&b, s[i]);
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
    /* ("null" and "missing" as in the products of a design with a response) */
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
    if (scale) sb_printf(&b, "COUNT(CASE WHEN %s THEN 1 END) AS valid, ", ok);
    sb_printf(&b, "COALESCE(SUM(s.n), 0) AS nr, COUNT(*) AS n FROM (%s) AS s WHERE 1 = 1", source);
    return sb_take(&b);
}

char *xtx_sql_code_sums(const char *select, const char *filter, int ng, const char *const *codes, int nx, const char *const *x)
{
    int i;
    sbuf b;
    sb_init(&b);
    sb_puts(&b, "WITH b AS (SELECT ");
    for (i = 0; i < ng; i++) sb_printf(&b, "%s AS g%d, ", codes[i], i + 1);
    for (i = 0; i < nx; i++) sb_printf(&b, "%sCAST(%s AS DOUBLE) AS v%d", i ? ", " : "", x[i], i + 1);
    sb_printf(&b, " FROM (%s) AS s WHERE %s) SELECT ", select, filter);
    for (i = 1; i <= ng; i++) sb_printf(&b, "g%d, ", i);
    for (i = 1; i <= nx; i++) sb_printf(&b, "SUM(v%d) AS v%d, ", i, i);
    for (i = 1; i <= nx; i++) sb_printf(&b, "%sSUM(CASE WHEN v%d IS NULL THEN 1 ELSE 0 END) AS vn%d", i > 1 ? ", " : "", i, i);
    sb_puts(&b, " FROM b GROUP BY GROUPING SETS (");
    for (i = 1; i <= ng; i++) sb_printf(&b, "%s(g%d)", i > 1 ? ", " : "", i);
    sb_puts(&b, ")");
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
    {"fn", "sS"}, {"fn_once", "sS"}, {"condition", "ssn?sn?n"}, {"reduce", "sssSS?ss?n?n?N"}, {"var_ok", "n?sSS?N"},
    {"all_ok", "S"}, {"filter_ok", "S"}, {"na_terms", "sS"}, {"count", "s?s"}, {"count_missing", "ss"},
    {"key_range", "ss"}, {"copy", "ss?s?S"}, {"distinct", "ssS?s?N"}, {"types", "sS"},
    {"row_source", "sS"}, {"numbers", "sss"}, {"first_type", "ss"}, {"rows", "ssS?S?n"}, {"shift", "sn"}, {"norms", "ssS"},
    {"definitions", "s"}, {"source", "ss?S?S?N?s"}, {"catalog", "S"}, {"date", "s"}, {"where", "ss"}, {"constants", "S?N?s"}, {"items", "?sSS"}, {"parquet", "S"},
    {"join", "sS?N?n"}, {"joined", "S?s?n"}, {"join_values", "SNs?n"},
    {"aggregates", "ssSS?N"}, {"products", "ssSN?n?S?S?S"}, {"cells", "sssS?S?n"}, {"gram", "sN?n"},
    {"cell_sums", "ssSS?N?N?Nn"},
    {"eval_copy", "sss"}, {"eval_rows", "sss?snnS"}, {"eval_join", "sssnssS"}, {"drop_table", "s"}, {"store", "nsss?S"}, {"rename_table", "ss"}, {"swap_table", "sss"}, {"delete_table", "s"}, {"code_sums", "ssSS"}, {"macro", "s"}, {"round", "sN"}, {"signif", "sN"},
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
    else if (!strcmp(op, "copy")) {
        if (a[3].n && !str(a + 2)) return -2;
        *out = xtx_sql_copy(str(a), str(a + 1), str(a + 2), a[3].n, a[3].s);
    }
    else if (!strcmp(op, "numbers")) *out = xtx_sql_numbers(str(a), str(a + 1), str(a + 2));
    else if (!strcmp(op, "row_source")) {
        /* Equal counts alone do not establish alignment. */
        if (!a[1].n) return -2;
        const char *first = a[1].s[0];
        sbuf q = {0};
        sb_printf(&q,"SELECT s.* FROM (%s) AS s WHERE ",str(a));
        if (a[1].n > 1) {
            sb_puts(&q,"CASE WHEN ");
            for (int j = 1; j < a[1].n; j++)
                sb_printf(&q,"%s((%s) IS TRUE) <> ((%s) IS TRUE)",j > 1 ? " OR " : "",first,a[1].s[j]);
            sb_puts(&q," THEN error('Prepared designs must have the same rows') ELSE ");
        }
        sb_printf(&q,"(%s) IS TRUE",first);
        if (a[1].n > 1) sb_puts(&q," END");
        *out = sb_take(&q);
    }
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
    else if (!strcmp(op, "code_sums")) {
        if (!a[2].n || !a[3].n) return -2;
        *out = xtx_sql_code_sums(str(a), str(a + 1), a[2].n, a[2].s, a[3].n, a[3].s);
    }
    else if (!strcmp(op, "macro")) *out = xtx_sql_macro(str(a));
    else if (!strcmp(op, "round") || !strcmp(op, "signif")) {
        if (a[1].n != 1 || isnan(a[1].x[0])) return -2;
        *out = (op[0] == 'r' ? xtx_sql_round : xtx_sql_signif)(str(a), a[1].x[0]);
    }
    else if (!strcmp(op, "rename_table")) *out = xtx_sql_rename_table(str(a), str(a + 1));
    else if (!strcmp(op, "swap_table")) *out = xtx_sql_swap_table(str(a), str(a + 1), str(a + 2));
    else if (!strcmp(op, "delete_table")) *out = xtx_sql_delete_table(str(a));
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
    return *out ? 0 : !strncmp(op, "fn", 2) || !strcmp(op, "condition") || !strcmp(op, "reduce") || !strcmp(op, "date") ||
           !strcmp(op, "macro") ? -2 : -1;
}

/* One DuckDB statement for a dependency slice. Assign each expression
   a name at its dependency depth so that repeated operands never require
   recursively expanding SQL text. Only the innermost SELECT sees source
   identifiers. The other levels use generated names exclusively. */
static int row_operation(sbuf *sql, int op, int left, int right)
{
    char a[24], b[24];
    snprintf(a,sizeof a,"v%d",left);
    snprintf(b,sizeof b,"v%d",right);
    const char *args[] = {a,b};
    switch (op) {
    case XTX_EXPR_ADD: fill(sql,"($1 + $2)",args); break;
    case XTX_EXPR_SUB: fill(sql,"($1 - $2)",args); break;
    case XTX_EXPR_MUL: fill(sql,"($1 * $2)",args); break;
    case XTX_EXPR_DIV: fill(sql,"($1 / $2)",args); break;
    case XTX_EXPR_NEG: fill(sql,"(-$1)",args); break;
    case XTX_EXPR_LT: fill(sql,"CAST(($1 < $2) AS DOUBLE)",args); break;
    case XTX_EXPR_MAXIMUM: fill(sql,"greatest($1,$2)",args); break;
    case XTX_EXPR_EXPIT:
        fill(sql,"CASE WHEN $1 < 0 THEN exp($1)/(1+exp($1)) ELSE 1/(1+exp(-$1)) END",args);
        break;
    case XTX_EXPR_EXPM1:
        fill(sql,"CASE WHEN $1 > 40 THEN exp($1) WHEN exp($1) = 1 THEN $1 "
                 "WHEN exp($1) - 1 = -1 THEN -1.0 ELSE (exp($1)-1)*$1/ln(exp($1)) END",args);
        break;
    default: {
        const char *name = xtx_plan_name(0,op);
        if (op == XTX_EXPR_ABS) name = "abs";
        if (!name) return 0;
        for (size_t i = 0; i < sizeof functions / sizeof *functions; i++)
            if (functions[i].name && !strcmp(name,functions[i].name) && functions[i].n == xtx_row_arity(op)) {
                fill(sql,functions[i].sql,args);
                return 1;
            }
        return 0;
    }
    }
    return 1;
}

/* A compensated SUM cannot recover a product rounded before the SUM.
   Split a binary64 operand at 27 bits (Dekker). Name the high parts
   once per column, including the first product of a weighted triple.
   Avoid overflow of the splitter for very large finite operands. */
static void high_part(sbuf *q, const char *x)
{
    fill(q,", CASE WHEN abs($1) > 1e300 THEN $1 ELSE "
           "134217729e0*$1-(134217729e0*$1-$1) END AS h$1",&x);
}

static void product_error(sbuf *q, const char *x, const char *y)
{
    const char *args[] = {x,y};
    fill(q,"((((h$1*h$2-$1*$2)+h$1*($2-h$2))+($1-h$1)*h$2)+($1-h$1)*($2-h$2))",args);
}

char *xtx_rows_sql(const char *source, int nd, const int *widths, const char *const *design_columns,
                   int nc, const int *lengths, const char *const *inputs,
                   int nodes, const int *ops, int nr, const int *results, const char *key,
                   int npairs, const int *pairs)
{
    xtx_row_selection use;
    if (!xtx_row_dependencies(&use,nd,nc,nodes,ops,nr,results) ||
        !source || !widths || (nc && !lengths)) return NULL;
    if (npairs < 0 || npairs > XTX_EXPR_MAX || (npairs && (!key || !pairs))) return NULL;
    for (int j = 0; j < 2*npairs; j++) if (pairs[j] < 0 || pairs[j] >= nr) return NULL;
    for (int j = 0; j < nr; j++) {
        if (results[XTX_RESULT_WORDS*j+1] == XTX_ROW_OUTPUT || (npairs && results[XTX_RESULT_WORDS*j+2] >= 0)) return NULL;
    }
    size_t dx[XTX_EXPR_MAX+1] = {0}, cx[XTX_EXPR_MAX+1] = {0};
    for (int j = 0; j < nd; j++) {
        if (widths[j] < 0 || (use.design[j] && (!widths[j] || !design_columns))) return NULL;
        dx[j+1] = dx[j]+widths[j];
    }
    for (int j = 0; j < nc; j++) {
        if (lengths[j] < 0 || (use.input[j] && (!lengths[j] || !inputs))) return NULL;
        cx[j+1] = cx[j]+lengths[j];
    }
    int depth[XTX_EXPR_MAX] = {0}, last = 0;
    sbuf q = {0};
    sb_puts(&q,"WITH xtx_stage0 AS (SELECT 1 AS anchor");
    if (key) sb_printf(&q,", CASE WHEN (%s) IS NULL OR (typeof(%s) IN ('DOUBLE','FLOAT')"
                         " AND isnan(try_cast((%s) AS DOUBLE))) THEN error('Missing grouping key')"
                         " ELSE (%s) END AS group_key",key,key,key,key);
    for (int j = 0; j < nd; j++) if (use.design[j])
        for (int k = 0; k < widths[j]; k++)
            sb_printf(&q,", CAST((%s) AS DOUBLE) AS x%d_%d",design_columns[dx[j]+k],j,k);
    for (int j = 0; j < nodes; j++) if (use.live[j]) {
        int op = ops[3*j], a = ops[3*j+1], b = ops[3*j+2];
        if (op == XTX_EXPR_QUAD) goto fail;
        if (op == XTX_EXPR_ONE) sb_printf(&q,", 1.0::DOUBLE AS v%d",j);
        else if (op == XTX_EXPR_INPUT) {
            if (lengths[a] != 1) goto fail;
            sb_printf(&q,", CAST((%s) AS DOUBLE) AS v%d",inputs[cx[a]],j);
        } else if (op == XTX_EXPR_ETA) {
            if (lengths[b] != widths[a]) goto fail;
            depth[j] = 1;
        } else depth[j] = 1 + (b >= 0 && depth[b] > depth[a] ? depth[b] : depth[a]);
        if (depth[j] > last) last = depth[j];
    }
    sb_printf(&q," FROM (%s) AS s)",source);
    for (int t = 1; t <= last; t++) {
        sb_printf(&q,", xtx_stage%d AS (SELECT *",t);
        for (int j = 0; j < nodes; j++) if (use.live[j] && depth[j] == t) {
            int op = ops[3*j], a = ops[3*j+1], b = ops[3*j+2];
            sb_puts(&q,", ");
            if (op == XTX_EXPR_ETA) {
                for (int k = 0; k < widths[a]; k++)
                    sb_printf(&q,"%sx%d_%d * CAST((%s) AS DOUBLE)",k ? " + " : "",a,k,inputs[cx[b]+k]);
            } else if (!row_operation(&q,op,a,b)) goto fail;
            sb_printf(&q," AS v%d",j);
        }
        sb_printf(&q," FROM xtx_stage%d)",t-1);
    }
    /* DuckDB can reuse a preceding alias in the same projection.
       The split operands stay in the query and require no extra scan. */
    char x[40], y[40], z[40];
    sb_puts(&q,", xtx_parts AS (SELECT *");
    for (int j = 0; j < nd; j++) if (use.design[j])
        for (int k = 0; k < widths[j]; k++) {
            snprintf(x,sizeof x,"x%d_%d",j,k);
            high_part(&q,x);
        }
    int split[XTX_EXPR_MAX] = {0};
    for (int j = 0; j < nr; j++) {
        const int *r = results + XTX_RESULT_WORDS*j;
        if (r[1] < 0) continue;
        if (!split[r[3]]) {
            snprintf(x,sizeof x,"v%d",r[3]);
            high_part(&q,x);
            split[r[3]] = 1;
        }
        if (r[2] >= 0) for (int k = 0; k < widths[r[1]]; k++) {
            snprintf(x,sizeof x,"t%d_%d",j,k);
            sb_printf(&q,", v%d*x%d_%d AS %s",r[3],r[1],k,x);
            high_part(&q,x);
        }
    }
    sb_printf(&q," FROM xtx_stage%d)",last);
    /* A SQL aggregate would silently discard NULL rows. Check every live
       expression, including inputs hidden by a later comparison or mask. */
    sb_puts(&q,key ? ", xtx_grouped AS (SELECT group_key, " : " SELECT ");
    sb_puts(&q,"CASE WHEN count(*) = 0 THEN 0.0 WHEN bool_and(coalesce(TRUE");
    for (int j = 0; j < nodes; j++) if (use.live[j]) sb_printf(&q," AND isfinite(v%d)",j);
    for (int j = 0; j < nd; j++) if (use.design[j])
        for (int k = 0; k < widths[j]; k++) sb_printf(&q," AND isfinite(x%d_%d)",j,k);
    sb_puts(&q,", FALSE)) THEN ");
    /* Both stages are contractions. In the outer stage the design
       columns are the results of the grouped query, in result order. */
    size_t base[XTX_EXPR_MAX];
    int width[XTX_EXPR_MAX];
    for (int stage = 0; stage <= (npairs != 0); stage++) {
        size_t pos = 0;
        if (stage) {
            sb_puts(&q,", xtx_outer AS (SELECT *");
            for (int j = 0; j < nr; j++) for (int k = 0; k < width[j]; k++) {
                snprintf(x,sizeof x,"r%zu",base[j]+k);
                high_part(&q,x);
            }
            sb_puts(&q," FROM xtx_grouped) SELECT ");
        }
        for (int j = 0; j < (stage ? npairs : nr); j++) {
            int a = stage ? pairs[2*j] : results[XTX_RESULT_WORDS*j+1];
            int b = stage ? pairs[2*j+1] : results[XTX_RESULT_WORDS*j+2];
            int rows = stage ? width[a] : a < 0 ? 1 : widths[a];
            int cols = stage ? width[b] : b < 0 ? 1 : widths[b];
            if (!stage) { base[j] = pos; width[j] = rows; }
            for (int col = 0; col < cols; col++) for (int row = 0; row < rows; row++) {
                int swap = a == b && row > col;
                int l = swap ? col : row, r = swap ? row : col;
                if (pos) sb_puts(&q,", ");
                /* DuckDB versions differ on fsum(1e16,1,-1e16).
                   Sum integral parts separately from fractional residuals. */
                char term[96];
                if (stage) {
                    snprintf(x,sizeof x,"r%zu",base[a]+l);
                    snprintf(y,sizeof y,"r%zu",base[b]+r);
                } else {
                    snprintf(x,sizeof x,"v%d",results[XTX_RESULT_WORDS*j+3]);
                    if (a >= 0) snprintf(y,sizeof y,"x%d_%d",a,l);
                    if (b >= 0) snprintf(z,sizeof z,"x%d_%d",b,r);
                }
                if (!stage && b >= 0) snprintf(term,sizeof term,"t%d_%d*%s",j,l,z);
                else if (stage || a >= 0) snprintf(term,sizeof term,"%s*%s",x,y);
                else snprintf(term,sizeof term,"%s",x);
                sb_printf(&q,"coalesce(sum(trunc(%s)::BIGNUM)::DOUBLE + fsum((%s) - trunc(%s))",
                          term,term,term);
                if (stage || a >= 0) {
                    sb_puts(&q," + fsum(");
                    product_error(&q,x,y);
                    if (!stage && b >= 0) {
                        sb_printf(&q,"*%s + ",z);
                        snprintf(x,sizeof x,"t%d_%d",j,l);
                        product_error(&q,x,z);
                    }
                    sb_puts(&q,")");
                }
                sb_puts(&q,",0.0)");
                if (!stage && !pos) sb_puts(&q," ELSE error('Non-finite prepared row expression') END");
                sb_printf(&q," AS r%zu",pos++);
            }
        }
        if (stage) sb_puts(&q," FROM xtx_outer");
        else {
            sb_puts(&q," FROM xtx_parts");
            if (key) sb_puts(&q," GROUP BY group_key)");
            if (key && !npairs) sb_puts(&q," SELECT * FROM xtx_grouped ORDER BY group_key");
        }
    }
    return sb_keep(&q);
fail:
    sb_free(&q);
    return NULL;
}
