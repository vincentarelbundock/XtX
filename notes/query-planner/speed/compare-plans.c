/* Replay exactly the same generated calls against the two linked planners. */
#include <assert.h>
#include <string.h>
#include <stdlib.h>
#include "xtx_core.h"

extern int *original(int, int, const int *, const int *, int, const xtx_value *, const xtx_value *, int, int *, int *);

static int *compare_plans(int n, int m, const int *graph, const int *state, int outsides,
                          const xtx_value *outside, const xtx_value *value, int recycle,
                          int *stage, int *size)
{
    int oldsize, *before = malloc((n + 1) * sizeof(int));
    assert(before);
    int *a = original(n, m, graph, state, outsides, outside, value, recycle, before, &oldsize);
    int *b = xtx_plan(n, m, graph, state, outsides, outside, value, recycle, stage, size);
    assert(!!a == !!b);
    if (a) {
        assert(oldsize == *size && !memcmp(a, b, oldsize * sizeof(int)));
        assert(!memcmp(before, stage, n * sizeof(int)));
    }
    free(a);
    free(before);
    return b;
}

#define xtx_plan compare_plans
#include "../../../tools/fuzz-plan.c"
