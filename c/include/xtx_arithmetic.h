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

/* Some platforms give long double no extra exponent range. Recover
   the exponents before the next factor can magnify a subnormal product
   or bring an overflowing intermediate back into range. */
static inline long double xtx_weighted_product(double w, double x, double y)
{
    /* Unchecked ordinary inputs follow host binary64 evaluation
       including zero times infinity. The reducer validates finite inputs. */
    if (!isfinite(w) || !isfinite(x) || !isfinite(y)) return (w*x)*y;
    long double wx = xtx_product(w,x);
#if LDBL_MAX_EXP < 3 * DBL_MAX_EXP || LDBL_MIN_EXP > 3 * (DBL_MIN_EXP - DBL_MANT_DIG)
    /* With a unit operand the original expression has only one
       rounding. Normalizing first can round a subnormal twice. */
    if (fabs(w) != 1 && fabs(x) != 1 && fabs(y) != 1 &&
        w && x && (!isfinite(wx) || fabsl(wx) < LDBL_MIN)) {
        int a, b, c;
        double u = frexp(w,&a), v = frexp(x,&b), t = frexp(y,&c);
        return ldexpl(xtx_product(u,v)*t,a+b+c);
    }
#endif
    return wx*y;
}

/* A term outside the output range can cancel down to a unit.
   Never combine multiplication residuals with addition corrections
   until the final merge. Request replay if a second stream is needed. */
typedef struct { long double sum, error; } xtx_residual;

static inline int xtx_dot_add(long double *sum, long double *error, xtx_residual *low,
                              double w, double x, double y)
{
    long double v = xtx_weighted_product(w,x,y);
#if LDBL_MAX_EXP > DBL_MAX_EXP
    if (fabsl(v) > DBL_MAX && isfinite(v)) {
        if (!low) return 0;
        long double wx = xtx_product(w,x);
        xtx_add(&low->sum,&low->error,fmal(wx,y,-v));
        xtx_add(&low->sum,&low->error,fmal(w,x,-wx)*y);
    }
#else
    (void)low;
#endif
    xtx_add(sum,error,v);
    return 1;
}

static inline double xtx_dot_value(long double sum, long double error, long double low, long double rem)
{
    xtx_add(&sum,&error,low);
    return (double)(sum+(error+rem));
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
