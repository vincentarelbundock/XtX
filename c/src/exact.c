/* Last resort for cancellation and range loss in a sum of products.
   No wider floating type, FMA, compiler-specific integer or allocator
   is required. Only the final conversion rounds. */
#include "xtx_core.h"
#include "xtx_arithmetic.h"
#include "xtx_blocks.h"
#include <string.h>

/* Return an integer m and add e to shift, where |x| = m * 2^e.
   A subnormal has fewer than 53 bits at the minimum exponent. */
static inline uint64_t significand_of(double x, int *shift)
{
    if (fabs(x) == 1) return 1;
    uint64_t bits;
    memcpy(&bits,&x,sizeof bits);
    int e = (int)(bits >> (DBL_MANT_DIG-1)) & (2*DBL_MAX_EXP-1);
    uint64_t m = bits & ((UINT64_C(1) << (DBL_MANT_DIG-1))-1);
    if (e) m |= UINT64_C(1) << (DBL_MANT_DIG-1);
    else e = 1;
    *shift += e-(DBL_MAX_EXP+DBL_MANT_DIG-2);
    return m;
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
    for (ptrdiff_t i = 0; i < n; i += 1 << 20)
        xtx_exact_block(&sum,NULL,w ? w+i : NULL,x+i,y+i,(int)(n-i < 1 << 20 ? n-i : 1 << 20));
    return xtx_exact_value(&sum);
}

void xtx_exact_merge(xtx_exact *s, const xtx_exact *v, int negative)
{
    s->invalid |= v->invalid;
    for (int k = 0; k < 2; k++) {
        uint32_t *to = s->words[k];
        const uint32_t *from = v->words[negative ? !k : k];
        uint64_t carry = 0;
        for (int i = 0; i < XTX_EXACT_WORDS; i++) {
            uint64_t u = (uint64_t)to[i]+from[i]+carry;
            to[i] = (uint32_t)u;
            carry = u >> 32;
        }
    }
}

/* Products of a block as sums of doubles, without error. Two factors give
   the rounded product and its residual, a third one twice as many parts. */
enum { EXACT_PARTS = 4, EXACT_LANES = 16 };

/* Every partial product lies between the product of the magnitudes below one
   and the product of those above. With three factors the last residual is
   2^-212 of its term, and has to stay above the subnormal unit 2^-1074. A
   product that underflowed to zero would look like a zero. So test the
   factors, not their products. */
static int exact_range(const double *const *f, int m)
{
    int low = 0, high = 0, e;
    for (int k = 0; k < 3; k++) if (f[k]) {
        xtx_extent v = xtx_block_extent(f[k],m);
        if (!v.finite) return 0;
        if (v.least < 1) { frexp(v.least,&e); low += e-1; }
        if (v.most > 1) { frexp(v.most,&e); high += e; }
    }
    return low > -800 && high < 900;
}

#if defined(__x86_64__) && defined(__GLIBC__) && defined(__GNUC__) && __GNUC__ >= 8
#define CLONES __attribute__((target_clones("fma","default")))
#else
#define CLONES
#endif
#if defined(_OPENMP) && _OPENMP >= 201307
#define SIMD _Pragma("omp simd")
#else
#define SIMD
#endif

CLONES
static void two_products(double *restrict p, double *restrict c, const double *x, const double *y, int m)
{
    SIMD
    for (int i = 0; i < m; i++) {
        double v = xtx_rounded_product(x[i],y[i]);
        c[i] = fma(x[i],y[i],-v);
        p[i] = v;
    }
}

/* Move the bits of v above a fixed position to an exact sum. What is left
   is exact too. Return the sum, and the largest magnitude left. */
CLONES
static double extract(double *restrict v, double sigma, int m, double *left)
{
    double sum[EXACT_LANES] = {0}, most[EXACT_LANES] = {0};
    int i = 0;
    for (; m-i >= EXACT_LANES; i += EXACT_LANES) {
        SIMD
        for (int k = 0; k < EXACT_LANES; k++) {
            double q = (sigma+v[i+k])-sigma, r = v[i+k]-q;
            sum[k] += q;
            v[i+k] = r;
            r = fabs(r);
            most[k] = r > most[k] ? r : most[k];
        }
    }
    for (; i < m; i++) {
        double q = (sigma+v[i])-sigma;
        sum[0] += q;
        v[i] -= q;
        if (fabs(v[i]) > most[0]) most[0] = fabs(v[i]);
    }
    double total = 0;
    *left = 0;
    for (int k = 0; k < EXACT_LANES; k++) {
        total += sum[k];
        if (most[k] > *left) *left = most[k];
    }
    return total;
}

static void add_block(xtx_exact *s, const double *w, const double *x, const double *y, int m)
{
    double part[EXACT_PARTS][XTX_BLOCK_ROWS];
    int parts = 0;
    xtx_dot_operands(&w,&x,&y);
    if (!w) {
        xtx_exact_add(s,1,m,1);
        return;
    }
    const double *f[] = {w,x,y};
    int ok = exact_range(f,m);
    if (ok && !x) {
        memcpy(part[0],w,(size_t)m*sizeof(double));
        parts = 1;
    } else if (ok && !y) {
        two_products(part[0],part[1],w,x,m);
        parts = 2;
    } else if (ok) {
        double high[XTX_BLOCK_ROWS], low[XTX_BLOCK_ROWS];
        two_products(high,low,x,y,m);
        two_products(part[0],part[1],high,w,m);
        two_products(part[2],part[3],low,w,m);
        parts = 4;
    }
    if (!ok) {
        for (int i = 0; i < m; i++) xtx_exact_add(s,w[i],x ? x[i] : 1,y ? y[i] : 1);
        return;
    }
    /* A sum of 2^10 values below 2^e that are multiples of 2^(e+11-52)
       is exact. Each pass strips at least 40 bits. */
    for (int k = 0; k < parts; k++) {
        double left = xtx_block_extent(part[k],m).most;
        while (left > 0) {
            int e;
            frexp(left,&e);
            double sum = extract(part[k],ldexp(1.5,e+11),m,&left);
            xtx_exact_add(s,1,sum,1);
        }
    }
}

void xtx_exact_block(xtx_exact *cells, const int *slot, const double *w, const double *x, const double *y, int m)
{
    if (slot) {
        for (int i = 0; i < m; i++)
            if (slot[i] >= 0) xtx_exact_add(cells+slot[i],w ? w[i] : 1,x ? x[i] : 1,y ? y[i] : 1);
        return;
    }
    for (int i = 0; i < m; i += XTX_BLOCK_ROWS)
        add_block(cells,w ? w+i : NULL,x ? x+i : NULL,y ? y+i : NULL,m-i < XTX_BLOCK_ROWS ? m-i : XTX_BLOCK_ROWS);
}
