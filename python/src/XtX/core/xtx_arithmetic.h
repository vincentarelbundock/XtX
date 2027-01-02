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

/* One representation from a single term through lanes and workers.
   The high addition is exact after retaining its TwoSum residual. Charge
   the two rounded low additions to risk, in units of roundoff. */
typedef struct {
    double sum, error, risk;
} xtx_dot;

static inline void xtx_dot_merge(xtx_dot *s, const xtx_dot *v)
{
    double residual;
    s->sum = xtx_two_sum(s->sum,v->sum,&residual);
    double t = s->error+v->error;
    s->error = t+residual;
    s->risk = (s->risk+v->risk)+(fabs(t)+fabs(s->error));
}

static inline void xtx_dot_term(xtx_dot *s, double v)
{
    /* A single binary64 value has no product error. There is just
       one rounded low addition to charge in the merge. */
    double residual;
    s->sum = xtx_two_sum(s->sum,v,&residual);
    s->error += residual;
    s->risk += fabs(s->error);
}

/* Two binary64 factors have at most 106 significant bits. Above this
   bound their lowest possible bit is a multiple of the subnormal unit.
   FMA then supplies the entire residual. Replay smaller products. */
static inline void xtx_dot_pair(xtx_dot *s, double x, double y)
{
    double p = xtx_rounded_product(x,y);
    int lost = (fabs(p) < 4.*DBL_MIN/DBL_EPSILON) & (x != 0) & (y != 0);
    xtx_dot leaf = {p,fma(x,y,-p),lost ? INFINITY : 0};
    xtx_dot_merge(s,&leaf);
}

static inline void xtx_dot_add(xtx_dot *s, double w, double x, double y)
{
    /* An exchange of the two entries must leave the weighted cell
       unchanged, including repeated columns on opposite triangles. */
    double xy = xtx_rounded_product(x,y), v = xtx_rounded_product(xy,w);
    /* Include lost nonzero products even if the weight would
       bring them back in range. Overflow and NaN force a replay. */
    int lost = ((fabs(xy) < DBL_MIN) | (fabs(v) < DBL_MIN)) &
               (w != 0) & (x != 0) & (y != 0);
    xtx_dot leaf = {v,0,lost ? INFINITY : fabs(v)};
    xtx_dot_merge(s,&leaf);
}

/* Implicit ones are structural. Remove them before the inner loop,
   retaining the order of the supplied factors. */
static inline void xtx_dot_input(xtx_dot *s, const double *a, const double *b,
                                 const double *c, ptrdiff_t i)
{
    if (c) xtx_dot_add(s,a[i],b[i],c[i]);
    else if (b) xtx_dot_pair(s,a[i],b[i]);
    else xtx_dot_term(s,a ? a[i] : 1.);
}

static inline void xtx_dot_operands(const double **a, const double **b, const double **c)
{
    if (!*a) { *a = *b; *b = *c; *c = NULL; }
    if (!*b) { *b = *c; *c = NULL; }
    if (!*a) { *a = *b; *b = NULL; }
}

/* Compare an absolute error bound with the reported value and the
   remaining room to overflow. Half of sqrt(eps) leaves slack for the
   distinction between the reported and true magnitudes, and rounding
   the bound itself. Subnormal candidates go to exact arithmetic. */
#define XTX_DOT_RELATIVE (0.5*sqrt(DBL_EPSILON))
/* The same target for a bound without the last rounding of the sum, with
   room for the rounding of the comparison itself. */
#define XTX_SURE_RELATIVE (XTX_DOT_RELATIVE-4*DBL_EPSILON)
/* Values and weights in these ranges cannot underflow or overflow in a product
   w x y, nor can its rounding error: 2*50+150 decimal digits, and 16 more, out
   of 307. Outside of them a bound also counts what underflow can lose. */
#define XTX_VALUE_LEAST 1e-50
#define XTX_VALUE_MOST 1e50
#define XTX_WEIGHT_LEAST 1e-150
#define XTX_WEIGHT_MOST 1e150
static inline int xtx_dot_accepted(double value, long double bound)
{
    double z = fabs(value);
    return bound <= z-DBL_MIN && bound < DBL_MAX-z && bound < XTX_DOT_RELATIVE*z;
}

/* A sum of m products, allowing a subnormal rounding at each step.
   For m > 0 the bound is at least DBL_MIN. The relative test then
   implies the lower normal-range test in xtx_dot_accepted. Keep these
   already-binary64 bounds in their working precision for SIMD lanes. */
static inline double xtx_projection_bound(int m, double magnitude)
{
    return (m+2.)*DBL_EPSILON*magnitude + m*DBL_MIN;
}

static inline int xtx_projection_accepted(double value, double bound)
{
    double z = fabs(value);
    return (bound < XTX_DOT_RELATIVE*z) & (bound < DBL_MAX-z);
}

/* The risk sum and the high sum follow the same merge tree.
   See notes/architecture/ARITHMETIC.md for the depth bound. */
static inline long double xtx_dot_error_scale(ptrdiff_t n)
{
#if FLT_EVAL_METHOD == 0
    long double u = DBL_EPSILON/2, r = n*u;
    return r < 0.25L ? 8*u : INFINITY;
#else
    /* TwoSum assumes a single rounding in the working precision. */
    (void)n;
    return INFINITY;
#endif
}

/* A NaN here is internal and requests exact evaluation of that cell. */
static inline double xtx_dot_value(const xtx_dot *s, long double scale)
{
    double z = s->sum+s->error;
    if (s->risk == 0 && isfinite(scale) && isfinite(z) && s->error == 0) return z;
    long double bound = scale*s->risk + DBL_EPSILON*fabs(z);
    return xtx_dot_accepted(z,bound) ? z : NAN;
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
    double z = xtx_dot_value(&sum,xtx_dot_error_scale(m));
    return isnan(z) ? xtx_project_exact(m,col,value,1,real,integer) : z;
}

static inline double xtx_sum_abs(int n, const double *x)
{
    double s = 0;
    for (int i = 0; i < n; i++) s += fabs(x[i]);
    return s;
}

#endif
