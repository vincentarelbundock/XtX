/* Planner scaling probes. No matrix allocation or numerical execution.
   cc -O3 -std=c99 -Ic/include tools/bench-plan.c c/src/plan.c -o /tmp/bench-plan */
#include "xtx_core.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { MAX = 4096 };
static int graph[40 * MAX], state[8 * MAX], stage[8 * MAX], n, m;
static xtx_value vars[MAX + 4];

static int add(int op, int a, int b, int requested)
{
    graph[m++] = op;
    graph[m++] = 0;
    graph[m++] = b == XTX_PLAN_NONE ? 1 : 2;
    graph[m++] = a;
    if (b != XTX_PLAN_NONE) graph[m++] = b;
    state[n] = requested;
    return n++;
}

static void run(int count, int mode)
{
    n = m = 0;
    vars[0] = (xtx_value){XTX_VALUE_NUMERIC, 2, 1000, 4, 0, 0};
    vars[1] = (xtx_value){XTX_VALUE_DOUBLE, 1, 1000, 1, 0, 0};
    vars[2] = (xtx_value){XTX_VALUE_DOUBLE, 1, 4, 1, 0, 0};
    int eta = mode ? add(XTX_OP_PRODUCT, -1, -3, 0) : -1;
    for (int j = 0; j < count; j++) {
        int d = -4-j;
        if (!mode) {
            vars[3+j] = vars[0];
            int r = add(XTX_EXPR_NEG, -2, XTX_PLAN_NONE, 0);
            add(XTX_OP_CROSS, d, r, 1);
            add(XTX_OP_COLSUM, d, XTX_PLAN_NONE, 1);
        } else {
            vars[3+j] = (xtx_value){XTX_VALUE_DOUBLE, 0, 1, 1, 0, 0};
            int w = add(XTX_EXPR_EXP, add(XTX_EXPR_MUL, eta, d, 0), XTX_PLAN_NONE, 0);
            add(XTX_OP_GRAM, -1, w, 1);
            int rhs = add(XTX_EXPR_MUL, w, -2, 0);
            add(XTX_OP_CROSS, -1, rhs, 1);
            if (mode == 2) add(XTX_OP_SUM, rhs, XTX_PLAN_NONE, 1);
        }
    }
    int reps = 0, len;
    clock_t start = clock();
    do {
        int *p = xtx_plan(n, m, graph, state, count+3, vars, NULL, 0, stage, &len);
        assert(p);
        free(p);
        reps++;
    } while (clock() - start < CLOCKS_PER_SEC/30);
    printf("%s,%d,%d,%d,%.5f\n", mode == 0 ? "panels" : mode == 1 ? "shared" : "shared_sums",
           count, n, len, (clock() - start) * 1000.0 / CLOCKS_PER_SEC / reps);
    fflush(stdout);
}

int main(void)
{
    puts("workload,groups,nodes,output_ints,plan_ms");
    for (int mode = 0; mode < 3; mode++)
        for (int ncase = 40; ncase <= (mode ? 640 : 2560); ncase *= 2) run(ncase, mode);
    return 0;
}
