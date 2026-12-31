/* Call the real kernels without either host package. The plan survives all fills. */
#include "xtx_core.h"
#include <assert.h>
#include <stdlib.h>

#define API __attribute__((visibility("default")))
void (*const xtx_check_interrupt)(void) = NULL;
void (*const xtx_blas_threads)(int) = NULL;
void xtx_error(const char *msg, ...) { (void) msg; abort(); }

static void *arena[256];
static int used, watermark;
void *xtx_alloc(size_t n, size_t size)
{
    assert(used < 256);
    void *p = malloc(n ? n*size : 1);
    assert(p);
    return arena[used++] = p;
}
static void restore(int to)
{
    while (used > to) free(arena[--used]);
}

static xtx_crosstab *plan;
static const int *second;
static int levels, *pp, *jj;

API void prepare(const int *a, const int *b, int rows, int ga, int gb)
{
    restore(0);
    second = b;
    levels = gb;
    pp = xtx_alloc(ga + 1, sizeof(int));
    jj = xtx_alloc(ga * gb, sizeof(int));
    plan = xtx_crosstab_begin(a, rows, ga, 1, &second, &levels, 1);
    assert(xtx_crosstab_count(plan, 0, pp) == ga * gb);
    watermark = used;
}

API void compute(int cross, int n, int cells, const int *codes, const double *w, double *out)
{
    if (cross) xtx_crosstab_fill(plan, 0, w, pp, jj, out);
    else xtx_group_sum(codes, n, cells, 1, w, 0, 0, 1, out);
    restore(watermark);
}

API void check_index(int cells)
{
    for (int i = 0; i < cells; i++) assert(jj[i] == i % levels);
}
