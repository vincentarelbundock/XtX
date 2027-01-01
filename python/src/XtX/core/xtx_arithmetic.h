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

/* One leaf, lane, tile, worker or factor margin. A merge carries both
   corrections without promoting either into a fresh high contribution. */
typedef struct {
    double sum, error, magnitude;
} xtx_dot;

static inline void xtx_dot_merge(xtx_dot *s, const xtx_dot *v)
{
    double residual;
    s->sum = xtx_two_sum(s->sum,v->sum,&residual);
    s->error = (s->error+v->error)+residual;
    s->magnitude += v->magnitude;
}

static inline void xtx_dot_add(xtx_dot *s, double w, double x, double y)
{
    double wx = xtx_rounded_product(w,x), v = xtx_rounded_product(wx,y);
    /* Include lost nonzero products even if the second factor would
       bring them back in range. Overflow and NaN propagate through
       the absolute scale. Do not short-circuit zero times infinity. */
    int lost = ((fabs(wx) < DBL_MIN) | (fabs(v) < DBL_MIN)) &
               (w != 0) & (x != 0) & (y != 0);
    xtx_dot leaf = {v,0,lost ? INFINITY : fabs(v)};
    xtx_dot_merge(s,&leaf);
}

/* The same tree on scalar machines and on SIMD machines. Lanes
   are independent until the fixed-order merge. Never vectorize a
   reduction by allowing the compiler to reassociate additions. */
static inline void xtx_dot_block(xtx_dot *dst, const double *w,
                                 const double *x, const double *y, ptrdiff_t n)
{
    enum { LANES = 4 };
    xtx_dot lane[LANES] = {0};
    ptrdiff_t i = 0;
    for (; n-i >= LANES; i += LANES) {
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd
#endif
        for (int k = 0; k < LANES; k++) {
            ptrdiff_t j = i+k;
            xtx_dot_add(lane+k,w ? w[j] : 1,x ? x[j] : 1,y ? y[j] : 1);
        }
    }
    for (int k = 0; i < n; k++, i++)
        xtx_dot_add(lane+k,w ? w[i] : 1,x ? x[i] : 1,y ? y[i] : 1);
    for (int k = 0; k < LANES; k++) xtx_dot_merge(dst,lane+k);
}

/* Compare an absolute error bound with the reported value and the
   remaining room to overflow. Half of sqrt(eps) leaves slack for the
   distinction between the reported and true magnitudes, and rounding
   the bound itself. Subnormal candidates go to exact arithmetic. */
static inline int xtx_dot_accepted(double value, long double bound)
{
    double z = fabs(value);
    return bound <= z-DBL_MIN && bound < DBL_MAX-z && bound < (0.5*sqrt(DBL_EPSILON))*z;
}

/* The correction and absolute scale pass through the same merge
   tree as the high sum. See notes/architecture/ARITHMETIC.md. */
static inline long double xtx_dot_error_scale(ptrdiff_t n)
{
#if FLT_EVAL_METHOD == 0
    long double u = DBL_EPSILON/2, r = n*u;
    return r < 0.25L ? 8*u + 64*r*r : INFINITY;
#else
    /* TwoSum assumes a single rounding in the working precision. */
    (void)n;
    return INFINITY;
#endif
}

/* A NaN here is internal and requests exact evaluation of that cell. */
static inline double xtx_dot_value(const xtx_dot *s, long double scale)
{
    if (s->magnitude == 0) return 0;
    double z = s->sum+s->error;
    long double bound = scale*s->magnitude + DBL_EPSILON*fabs(z);
    return xtx_dot_accepted(z,bound) ? z : NAN;
}

static inline double xtx_sum_abs(int n, const double *x)
{
    double s = 0;
    for (int i = 0; i < n; i++) s += fabs(x[i]);
    return s;
}

#endif
