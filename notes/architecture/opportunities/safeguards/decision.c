/* Expose just the experimental screen and its reference to newton.py. */
#define main screen_main
#include "certify/screen.c"
#undef main

__attribute__((visibility("default")))
int decision(const double *x, const double *y, int n) {
    double z = screen(x,y,n);
    int pass = !isnan(z);
    if (!pass) z = checked(x,y,n);
    double ref = oracle(x,y,n);
    assert(z == ref || (isnormal(ref) && fabs(z-ref) <= 0x1p-26*fabs(ref)));
    return pass;
}
