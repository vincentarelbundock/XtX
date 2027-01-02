/* Compare the sufficient test with the existing search directly.
   cc -std=c11 -O2 -ffunction-sections -fdata-sections -Ic/include \
      notes/architecture/opportunities/qr-check.c -Wl,--gc-sections -lm -o /tmp/xtx-qr-check
   /tmp/xtx-qr-check */
#include <assert.h>
#include <stdlib.h>
#include "../../../c/src/chol.c"

void (*const xtx_check_interrupt)(void) = NULL;
static void *scratch[16];
static int count;
void *xtx_alloc(size_t n, size_t size)
{
    assert(count < 16);
    void *p = calloc(n, size);
    assert(p);
    scratch[count++] = p;
    return p;
}

static int check(int p, const double *R, double *G)
{
    int *order = xtx_alloc(p, sizeof(int));
    double *B = xtx_alloc(p*p, sizeof(double)), *W = xtx_alloc(p*p, sizeof(double));
    int accept = easy_columns(p, G, R);
    int hard = split(p, G, B, order, W);
    assert(!accept || hard == 0);
    while (count) free(scratch[--count]);
    return accept;
}

int main(void)
{
    /* Two nearly collinear columns, on both sides of the existing
       split test and with very different units. */
    for (int j = -400; j <= 400; j += 400) {
        double s = ldexp(1.,j);
        for (int k = 1; k <= 20; k++) {
            double d = k * 0.0001;
            double R[] = {s,0,1/s,d/s};
            double G[] = {s*s,1,1,(1+d*d)/(s*s)};
            int accept = check(2,R,G);
            if (k <= 10) assert(!accept);
            if (k >= 16) assert(accept);
        }
    }
    /* Balanced independent partitions. First factor fully encoded,
       second factor omits one level. Its residual Gram is I - 11'/b. */
    enum { a = 20, b = 256, p = a+b-1 };
    static double R[p*p], G[p*p];
    for (int j = 0; j < p; j++) {
        G[j*p+j] = 1;
        if (j < a) R[j*p+j] = 1;
        else {
            for (int i = 0; i < a; i++)
                G[i*p+j] = G[j*p+i] = R[j*p+i] = 1/sqrt(a*b);
            for (int i = a; i < j; i++) {
                double m = b-(i-a);
                R[j*p+i] = -1/sqrt(m*(m-1));
            }
            double m = b-(j-a);
            R[j*p+j] = sqrt((m-1)/m);
        }
    }
    assert(check(p,R,G));
    return 0;
}
