/* Grouped reductions over one or more local columns. Workspace is shared
   across columns, independent of the row count. */
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Memory.h>
#include <string.h>

enum reduction { MINIMUM, MAXIMUM, VARYING, OBSERVED, VARIANCE, STDEV };

static enum reduction reduction_code(SEXP stat)
{
    if (TYPEOF(stat) != STRSXP || XLENGTH(stat) != 1) error("Expected one statistic.");
    const char *s = CHAR(STRING_ELT(stat, 0));
    if (!strcmp(s, "min")) return MINIMUM;
    if (!strcmp(s, "max")) return MAXIMUM;
    if (!strcmp(s, "varying")) return VARYING;
    if (!strcmp(s, "nobs")) return OBSERVED;
    if (!strcmp(s, "var")) return VARIANCE;
    if (!strcmp(s, "sd")) return STDEV;
    error("Unknown group statistic.");
}

typedef struct {
    const double *real;
    const int *integer;
} column;

static column numeric_column(SEXP x)
{
    column a = {NULL, NULL};
    switch (TYPEOF(x)) {
    case REALSXP: a.real = REAL(x); break;
    case INTSXP: a.integer = INTEGER(x); break;
    case LGLSXP: a.integer = LOGICAL(x); break;
    default: error("Expected numeric or logical values.");
    }
    return a;
}

static inline double value(column a, R_xlen_t i)
{
    if (a.real) return a.real[i];
    return a.integer[i] == NA_INTEGER ? NA_REAL : (double) a.integer[i];
}

SEXP xtx_group_stat(SEXP x, SEXP codes, SEXP groups, SEXP stat, SEXP weights)
{
    enum reduction op = reduction_code(stat);
    int variance = op == VARIANCE || op == STDEV;
    int G = asInteger(groups);
    SEXP dim = getAttrib(x, R_DimSymbol);
    if (!isNull(dim) && XLENGTH(dim) != 2) error("Expected a matrix or vector.");
    R_xlen_t n = isNull(dim) ? XLENGTH(x) : INTEGER(dim)[0];
    int p = isNull(dim) ? 1 : INTEGER(dim)[1];
    if (G < 0 || (isNull(codes) ? G != 1 : TYPEOF(codes) != INTSXP || XLENGTH(codes) != n))
        error("Invalid group dimensions.");
    const int *id = isNull(codes) ? NULL : INTEGER(codes);
    column values = numeric_column(x), freq = {NULL, NULL};
    int weighted = !isNull(weights);
    if (weighted) {
        if (!variance || XLENGTH(weights) != n) error("Invalid frequency weight dimensions.");
        freq = numeric_column(weights);
    }
    SEXP ans = PROTECT(allocMatrix(REALSXP, G, p));
    if (!p || !G) {
        if (!G && n) error("Invalid group index.");
        UNPROTECT(1);
        return ans;
    }

    long double *count = variance ? R_allocLD(G) : NULL;
    long double *mean = variance ? R_allocLD(G) : NULL;
    long double *ss = variance ? R_allocLD(G) : NULL;
    unsigned char *seen = variance || op == OBSERVED ? NULL : (unsigned char *) R_alloc(G, 1);
    if (count) for (int g = 0; g < G; g++) count[g] = 0;
    for (R_xlen_t i = 0; i < n; i++) {
        if (id && (id[i] < 1 || id[i] > G)) error("Invalid group index.");
        if (count) count[id ? id[i] - 1 : 0] += weighted ? value(freq, i) : 1;
    }

    for (int j = 0; j < p; j++) {
        R_CheckUserInterrupt();
        double *out = REAL(ans) + (R_xlen_t) j * G;
        R_xlen_t off = n * j;
        if (op == OBSERVED) {
            for (int g = 0; g < G; g++) out[g] = 0;
            for (R_xlen_t i = 0; i < n; i++)
                if (!ISNAN(value(values, off + i))) out[id ? id[i] - 1 : 0]++;
        } else if (!variance) {
            memset(seen, 0, G);
            for (R_xlen_t i = 0; i < n; i++) {
                int g = id ? id[i] - 1 : 0;
                double v = value(values, off + i);
                if (ISNAN(v)) {
                    out[g] = NA_REAL;
                    seen[g] = 1;
                } else if (!seen[g]) {
                    out[g] = v;
                    seen[g] = 1;
                } else if (op == VARYING) {
                    if (v != out[g]) seen[g] = 2;
                } else if (op == MINIMUM ? v < out[g] : v > out[g]) out[g] = v;
            }
            for (int g = 0; g < G; g++) {
                if (!seen[g]) out[g] = NA_REAL;
                else if (op == VARYING && !ISNAN(out[g])) out[g] = seen[g] == 2;
            }
        } else {
            /* Store the first active value in out, retaining the group mean
               as an offset from it. Even a mean between adjacent large
               doubles can then be subtracted without rounding it first. */
            for (int g = 0; g < G; g++) {
                out[g] = NA_REAL;
                mean[g] = ss[g] = 0;
            }
            for (R_xlen_t i = 0; i < n; i++) {
                double w = weighted ? value(freq, i) : 1;
                if (!w) continue;
                int g = id ? id[i] - 1 : 0;
                double v = value(values, off + i);
                if (!R_FINITE(v)) mean[g] = NA_REAL;
                else {
                    if (ISNAN(out[g])) out[g] = v;
                    mean[g] += ((long double) v - out[g]) * w;
                }
            }
            for (int g = 0; g < G; g++) if (count[g] > 0) mean[g] /= count[g];
            for (R_xlen_t i = 0; i < n; i++) {
                double w = weighted ? value(freq, i) : 1;
                if (!w) continue;
                int g = id ? id[i] - 1 : 0;
                long double d = ((long double) value(values, off + i) - out[g]) - mean[g];
                ss[g] += w * d * d;
            }
            for (int g = 0; g < G; g++) {
                if (count[g] < 2 || isnan(ss[g])) out[g] = NA_REAL;
                else {
                    double v = (double) (ss[g] / (count[g] - 1));
                    out[g] = op == STDEV ? sqrt(v) : v;
                }
            }
        }
    }
    UNPROTECT(1);
    return ans;
}
