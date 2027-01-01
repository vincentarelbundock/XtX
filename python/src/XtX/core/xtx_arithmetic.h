/* Shared arithmetic for local reductions. Preserve the accumulator's
   range through a reduction. Round at the output boundary. */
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

/* Mapped and general products share a compensated accumulator.
   Keep the addition residual even when the larger term exceeds the
   mantissa of long double. Products retain the extended exponent. */
static inline void xtx_add(long double *total, long double *error, long double v)
{
    long double x = *total, sum = x+v;
    *error += fabsl(x) >= fabsl(v) ? (x-sum)+v : (v-sum)+x;
    *total = sum;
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

/* Every row reduction carries a compensated sum and its absolute
   scale. Empty cells have zero scale, so structural zeros cost no
   replay. A lost intermediate on a narrow platform marks the cell. */
typedef struct {
    long double sum, error, magnitude;
} xtx_dot;

static inline void xtx_dot_add(xtx_dot *s, double w, double x, double y)
{
    long double wx = xtx_product(w,x), v = wx*y;
#if LDBL_MAX_EXP < 3 * DBL_MAX_EXP || LDBL_MIN_EXP > 3 * (DBL_MIN_EXP - DBL_MANT_DIG)
    if (w && x && y && (fabsl(wx) < LDBL_MIN || fabsl(v) < LDBL_MIN))
        s->magnitude = INFINITY;
#endif
    xtx_add(&s->sum,&s->error,v);
    s->magnitude += fabsl(v);
}

static inline void xtx_dot_merge(xtx_dot *s, const xtx_dot *v)
{
    xtx_add(&s->sum,&s->error,v->sum);
    xtx_add(&s->sum,&s->error,v->error);
    s->magnitude += v->magnitude;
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

/* With round-to-nearest and gradual underflow, Neumaier's residual is
   exact. Its accumulated rounding error is second order. Include both
   worker and margin merges and the rounding of the absolute scale.
   See notes/architecture/ARITHMETIC.md for the bound. */
static inline long double xtx_dot_error_scale(ptrdiff_t n)
{
    long double u = LDBL_EPSILON/2, r = n*u;
    return r < 0.25L ? 8*u + 64*r*r : INFINITY;
}

/* A NaN here is internal and requests exact evaluation of that cell. */
static inline double xtx_dot_value(const xtx_dot *s, long double scale)
{
    if (s->magnitude == 0) return 0;
    long double result = s->sum+s->error;
    if (!(fabsl(result) <= DBL_MAX)) return NAN;
    double z = (double)result;
    long double bound = scale*s->magnitude + DBL_EPSILON*fabs(z);
    return xtx_dot_accepted(z,bound) ? z : NAN;
}

/* The same TwoSum transform for scalar and SIMD lanes. */
#define XTX_TWO_SUM(type, total, error, value) do { \
    type xtx_old = (total), xtx_v = (value), xtx_next = xtx_old+xtx_v; \
    type xtx_z = xtx_next-xtx_old; \
    (error) += (xtx_old-(xtx_next-xtx_z))+(xtx_v-xtx_z); \
    (total) = xtx_next; \
} while (0)

static inline double xtx_sum_abs(int n, const double *x)
{
    double s = 0;
    for (int i = 0; i < n; i++) s += fabs(x[i]);
    return s;
}

#endif
