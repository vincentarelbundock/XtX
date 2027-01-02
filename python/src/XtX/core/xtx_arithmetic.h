/* Shared arithmetic for local reductions and their exact fallback. */
#ifndef XTX_ARITHMETIC_H
#define XTX_ARITHMETIC_H
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <limits.h>

/* Exact sum of at most PTRDIFF_MAX finite binary64 products, each
   with at most three factors. For each sign count units of 2^-3222.
   A product is below 2^3072. Reserve the bit width of the row count
   for the sum. */
#if FLT_RADIX != 2 || DBL_MANT_DIG != 53 || DBL_MAX_EXP != 1024 || DBL_MIN_EXP != -1021
#error XtX requires binary64 doubles
#endif
enum {
    XTX_EXACT_BASE = 3 * (DBL_MIN_EXP - DBL_MANT_DIG),
    XTX_EXACT_WORDS = (3 * DBL_MAX_EXP - XTX_EXACT_BASE + sizeof(ptrdiff_t) * CHAR_BIT + 31) / 32
};
typedef struct {
    uint32_t words[2][XTX_EXACT_WORDS];
    int invalid;
} xtx_exact;

void xtx_exact_add(xtx_exact *s, double w, double x, double y);
double xtx_exact_value(xtx_exact *s);  /* consumes s */
double xtx_exact_dot(const double *w, const double *x, const double *y, ptrdiff_t n);

static inline long double xtx_product(double x, double y)
{
    return (long double)x*y;
}

/* Preserve host evaluation of nonfinite operands in ordinary algebra.
   A range loss before the last multiplication can destroy a perfectly
   representable triple product on platforms with binary64 long double. */
static inline long double xtx_weighted_product(double w, double x, double y)
{
    if (!isfinite(w) || !isfinite(x) || !isfinite(y)) return (w*x)*y;
    long double wx = xtx_product(w,x);
#if LDBL_MAX_EXP < 2 * DBL_MAX_EXP || LDBL_MIN_EXP > 2 * (DBL_MIN_EXP - DBL_MANT_DIG)
    if (w && x && (!isfinite(wx) || fabsl(wx) < LDBL_MIN)) {
        return xtx_exact_dot(&w,&x,&y,1);
    }
#endif
    return wx*y;
}

/* Error-free transform of two finite doubles when their sum stays
   in range. Return the rounded sum and write its exact residual. */
static inline double xtx_two_sum(double a, double b, double *residual)
{
    double s = a+b, z = s-a;
    *residual = (a-(s-z))+(b-z);
    return s;
}

/* Keep the rounded product seen by TwoSum identical in the high
   sum and its residual. A compiler with no contraction control needs
   a materialized binary64 product here. */
static inline double xtx_rounded_product(double x, double y)
{
#if defined(XTX_NO_CONTRACTION) && FLT_EVAL_METHOD == 0
    return x*y;
#else
    volatile double v = x*y;
    return v;
#endif
}

/* A sum in two parts: the rounded sum, and what its additions lost. Every
   sum of the reducer has this form, from a single term through the lanes of
   a kernel, levels and workers. Overflow leaves a part that is not finite. */
typedef struct { double sum, error; } xtx_dot;

static inline void xtx_dot_merge(xtx_dot *s, xtx_dot v)
{
    double residual;
    s->sum = xtx_two_sum(s->sum,v.sum,&residual);
    s->error += v.error+residual;
}

static inline double xtx_dot_value(xtx_dot s) { return s.sum+s.error; }

static inline void xtx_dot_term(xtx_dot *s, double v)
{
    xtx_dot_merge(s,(xtx_dot){v,0});
}

static inline void xtx_dot_pair(xtx_dot *s, double x, double y)
{
    double p = xtx_rounded_product(x,y);
    xtx_dot_merge(s,(xtx_dot){p,fma(x,y,-p)});
}

/* An exchange of the two entries must leave the weighted cell unchanged,
   including repeated columns on opposite triangles. The weight can bring a
   product back that would underflow without it. */
static inline double xtx_weighted_term(double w, double x, double y)
{
    double xy = xtx_rounded_product(x,y);
    return fabs(xy) < DBL_MIN ? xtx_rounded_product(xtx_rounded_product(w,x),y) : xtx_rounded_product(xy,w);
}

/* Implicit ones are structural. Remove them before the inner loop,
   retaining the order of the supplied factors. */
static inline void xtx_dot_input(xtx_dot *s, const double *a, const double *b,
                                 const double *c, ptrdiff_t i)
{
    if (c) xtx_dot_term(s,xtx_weighted_term(a[i],b[i],c[i]));
    else if (b) xtx_dot_pair(s,a[i],b[i]);
    else xtx_dot_term(s,a ? a[i] : 1.);
}

static inline void xtx_dot_operands(const double **a, const double **b, const double **c)
{
    if (!*a) { *a = *b; *b = *c; *c = NULL; }
    if (!*b) { *b = *c; *c = NULL; }
    if (!*a) { *a = *b; *b = NULL; }
}

/* A row and a column of coefficients, in the row reader's order.
   Each position is a distinct coefficient, even for a repeated input
   column. Only actual nonfinite operands use ordinary arithmetic. */
static inline double xtx_project_exact(int m, const int *col, const double *value,
                                      ptrdiff_t stride, const double *real, const int *integer)
{
    xtx_exact dot = {0};
    for (int t = 0; t < m; t++)
        xtx_exact_add(&dot,1,value[stride*t],real ? real[col ? col[t] : t] : integer[col[t]]);
    if (!dot.invalid) return xtx_exact_value(&dot);
    double z = 0;
    for (int t = 0; t < m; t++) z += value[stride*t]*(real ? real[col ? col[t] : t] : integer[col[t]]);
    return z;
}

static inline double xtx_project_entries(int m, const int *col, const double *value,
                                         const double *real, const int *integer)
{
    xtx_dot sum = {0};
    for (int t = 0; t < m; t++)
        xtx_dot_pair(&sum,value[t],real ? real[col[t]] : integer[col[t]]);
    double z = xtx_dot_value(sum);
    return isfinite(z) ? z : xtx_project_exact(m,col,value,1,real,integer);
}

static inline double xtx_sum_abs(int n, const double *x)
{
    double s = 0;
    for (int i = 0; i < n; i++) s += fabs(x[i]);
    return s;
}

#endif
