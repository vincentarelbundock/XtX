/* Last resort for cancellation and range loss in a sum of products.
   No wider floating type, FMA, compiler-specific integer or allocator
   is required. Only the final conversion rounds. */
#include "xtx_core.h"
#include "xtx_arithmetic.h"
#include <string.h>

/* Return an integer m and add e to shift, where |x| = m * 2^e.
   A subnormal has fewer than 53 bits at the minimum exponent. */
static uint64_t significand_of(double x, int *shift)
{
    if (fabs(x) == 1) return 1;
    int e;
    frexp(x,&e);
    if (e < DBL_MIN_EXP) e = DBL_MIN_EXP;
    e -= DBL_MANT_DIG;
    *shift += e;
    return (uint64_t)ldexp(fabs(x),-e);
}

/* Schoolbook multiplication in base 2^32. A limb product, an existing
   limb and a carry add to at most 2^64 - 1. Three 53-bit inputs fit. */
static void multiply(uint32_t *a, int length, uint64_t m)
{
    if (m == 1) return;
    uint32_t tmp[6] = {0};
    for (int j = 0; j < 2; j++) {
        uint32_t v = (uint32_t)(m >> (32*j));
        uint64_t carry = 0;
        for (int i = 0; i < length; i++) {
            uint64_t u = (uint64_t)a[i]*v + tmp[i+j] + carry;
            tmp[i+j] = (uint32_t)u;
            carry = u >> 32;
        }
        tmp[length+j] = (uint32_t)carry;
    }
    memcpy(a,tmp,sizeof tmp);
}

void xtx_exact_add(xtx_exact *s, double w, double x, double y)
{
    if (!isfinite(w) || !isfinite(x) || !isfinite(y)) {
        s->invalid = 1;
        return;
    }
    if (!w || !x || !y) return;
    int shift = -XTX_EXACT_BASE;
    uint64_t m = significand_of(x,&shift);
    uint32_t a[6] = {(uint32_t)m,(uint32_t)(m >> 32)};
    multiply(a,2,significand_of(y,&shift));
    multiply(a,4,significand_of(w,&shift));
    uint32_t *limb = s->words[(w < 0) ^ (x < 0) ^ (y < 0)] + shift/32;
    uint64_t carry = 0;
    for (int i = 0; i < 6 || carry; i++, limb++) {
        uint64_t u = (i < 6 ? (uint64_t)a[i] << (shift%32) : 0) + *limb + carry;
        *limb = (uint32_t)u;
        carry = u >> 32;
    }
}

static int bit(const uint32_t *a, int pos)
{
    return (int)((a[pos/32] >> (pos%32)) & 1);
}

double xtx_exact_value(xtx_exact *s)
{
    if (s->invalid) return NAN;
    int last = XTX_EXACT_WORDS-1;
    while (last >= 0 && s->words[0][last] == s->words[1][last]) last--;
    if (last < 0) return 0;
    int negative = s->words[0][last] < s->words[1][last];
    uint32_t *a = s->words[negative], *b = s->words[!negative];
    uint64_t borrow = 0;
    for (int i = 0; i <= last; i++) {
        uint64_t u = a[i], v = b[i]+borrow;
        a[i] = (uint32_t)(u-v);
        borrow = u < v;
    }
    while (!a[last]) last--;
    int top = 32*last+31;
    while (!bit(a,top)) top--;
    /* Retain 53 bits, stopping at the subnormal quantum. The guard
       and all lower bits decide ties to even, including at zero. */
    int cut = top-(DBL_MANT_DIG-1);
    int minimum = DBL_MIN_EXP-DBL_MANT_DIG-XTX_EXACT_BASE;
    if (cut < minimum) cut = minimum;
    uint64_t m = 0;
    for (int i = top; i >= cut; i--) m = (m << 1) | bit(a,i);
    if (top >= cut-1 && bit(a,cut-1)) {
        int stop = (cut-1)/32;
        uint32_t sticky = a[stop] & ((UINT32_C(1) << ((cut-1)%32))-1);
        for (int i = 0; !sticky && i < stop; i++) sticky |= a[i];
        if (sticky || (m & 1)) m++;
    }
    double v = ldexp((double)m,cut+XTX_EXACT_BASE);
    return negative ? -v : v;
}

double xtx_exact_dot(const double *w, const double *x, const double *y, ptrdiff_t n)
{
    xtx_exact sum = {0};
    for (ptrdiff_t i = 0; i < n; i++) xtx_exact_add(&sum,w ? w[i] : 1,x[i],y[i]);
    return xtx_exact_value(&sum);
}
