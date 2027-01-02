/* Standalone compiler checks for the actual local accumulator and exact replay.
   Expected values below follow from integer cancellation or powers of two. */
#include "xtx_core.h"
#include "xtx_arithmetic.h"
#include <stdio.h>
#include <stdlib.h>

#ifdef REQUIRE_LD64
_Static_assert(sizeof(long double) == sizeof(double) && LDBL_MANT_DIG == DBL_MANT_DIG &&
               LDBL_MIN_EXP == DBL_MIN_EXP && LDBL_MAX_EXP == DBL_MAX_EXP,
               "Expected binary64 long double");
#endif

static int accepted, replayed;

static void check(const char *name, double value, double want)
{
    if (value != want || (value == 0 && !!signbit(value) != !!signbit(want))) {
        fprintf(stderr, "%s: got %a, expected %a\n", name, value, want);
        exit(1);
    }
}

/* Try each boundary between two workers, including two empty-side cases.
   Check exact arithmetic independently, even when the fast path accepts. */
static void dot(const char *name, int n, const double *x, const double *y,
                const double *w, double want)
{
    xtx_exact exact = {0};
    for (int i = 0; i < n; i++)
        xtx_exact_add(&exact, w ? w[i] : 1, x[i], y ? y[i] : 1);
    double retry = xtx_exact_value(&exact);
    check(name, retry, want);

    xtx_dot_operands(&w, &x, &y);
    for (int split = 0; split <= n; split++) {
        xtx_dot left = {0}, right = {0};
        for (int i = 0; i < n; i++)
            xtx_dot_input(i < split ? &left : &right, w, x, y, i);
        xtx_dot_merge(&left, &right);
        double z = xtx_dot_value(&left, xtx_dot_error_scale(n));
        if (isnan(z)) {
            replayed++;
            z = retry;
        } else accepted++;
        check(name, z, want);
    }
}

#define V(...) ((const double[]){__VA_ARGS__})

int main(void)
{
    /* Load at run time so the product residual cannot be constant folded. */
    volatile double d = 0x1p-27, m = DBL_MAX, tiny = 0x1p-1074;
    const double x[] = {1 - d, -1}, y[] = {1 + d, 1};
    xtx_dot pair = {0};
    xtx_dot_pair(&pair, x[0], y[0]);
    if (FLT_EVAL_METHOD == 0) check("FMA residual", pair.error, -0x1p-54);

    dot("unit", 3, V(1e16, 1, -1e16), NULL, NULL, 1);
    dot("large unit", 3, V(1e20, 1, -1e20), NULL, NULL, 1);
    dot("pair", 2, x, y, NULL, -0x1p-54);
    dot("weighted cancellation", 2, x, V(1, 1), y, -0x1p-54);
    dot("signed weights", 3, V(0.5, 0.25, 1), V(4, 8, 2), V(-2, 3, -1), 0);
    dot("finite sum", 3, V(m, m, -m), NULL, NULL, m);
    dot("true overflow", 2, V(m, m), NULL, NULL, INFINITY);
    dot("zero weight", 1, V(m), V(2), V(0), 0);
    dot("recover large", 1, V(m), V(2), V(0.25), m / 2);
    dot("recover small", 1, V(0x1p-700), V(0x1p-600), V(0x1p700), 0x1p-600);
    dot("subnormal", 3, V(1, tiny, -1), NULL, NULL, tiny);
    dot("tie to zero", 1, V(-tiny), V(0.5), NULL, -0.);
    dot("tie to even", 1, V(3 * tiny), V(0.5), NULL, 2 * tiny);

    /* Exercise the production retry call as well as the individual stages. */
    const int col[] = {0, 0, 0};
    check("projection", xtx_project_entries(3, col, V(m, m, -m), V(1), NULL), m);
    check("wide overflow", (double)xtx_weighted_product(m, 2, 0.25), m / 2);
    check("wide underflow", (double)xtx_weighted_product(0x1p-700, 0x1p-600, 0x1p700), 0x1p-600);
    if (!replayed || (FLT_EVAL_METHOD == 0 && !accepted)) return 1;
    printf("%d\t%d\t%d\t%d\n", LDBL_MANT_DIG, FLT_EVAL_METHOD, accepted, replayed);
    return 0;
}
