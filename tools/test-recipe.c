/* Standalone checks for the common compiler. Build with c/src/plan.c
   and -Ic/include. The two hosts consume the same compact instruction lists. */
#include "xtx_core.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <limits.h>
#include <string.h>

static unsigned seed = 43;
static unsigned next(void)
{
    seed = seed * 1664525u + 1013904223u;
    return seed >> 8;
}

#define LEN(a) ((int)(sizeof(a) / sizeof((a)[0])))
#define ONE(kind,a) kind,0,1,a
#define TWO(kind,a,b) kind,0,2,a,b

/* Check every successful compilation, including mutated graphs. Recover
   the output order from the records independently of the compiler. */
static int check(int size, const int *graph, int columns, int literals, const double *values)
{
    xtx_row_program variants[8] = {0};
    char error[256] = {0};
    int outputs = xtx_prepare_plan(size,graph,columns,literals,values,variants,error);
    if (!outputs) {
        assert(error[0]);
        return 0;
    }
    assert(outputs >= 1 && outputs <= 3);
    int kinds[3], found = 0;
    for (int i = 0; i < size; ) {
        assert(size-i >= 3);
        int op = graph[i], n = graph[i+2];
        assert(n >= 0 && n <= size-i-3);
        if (op == XTX_OP_SUM || op == XTX_OP_CROSS || op == XTX_OP_GRAM) {
            assert(found < outputs);
            kinds[found++] = op == XTX_OP_SUM ? 0 : op == XTX_OP_CROSS ? 1 : 2;
        }
        i += 3+n;
    }
    assert(found == outputs);
    for (int mask = 1; mask < (1 << outputs); mask++) {
        const xtx_row_program *v = variants+mask;
        assert(v->nodes > 0 && v->nodes <= XTX_EXPR_MAX);
        int roots[] = {v->sum,v->g,v->h};
        int seen[XTX_EXPR_MAX] = {0}, eta = 0, count = 0;
        int active[3] = {0};
        for (int j = 0; j < outputs; j++) active[kinds[j]] = !!(mask & (1 << j));
        for (int j = 0; j < 3; j++) {
            int k = roots[j];
            if (!active[j]) assert(k == -1);
            else { assert(k >= 0 && k < v->nodes); seen[k] = 1; }
        }
        for (int j = v->nodes - 1; j >= 0; j--) {
            const int *op = v->ops + 3*j;
            assert(seen[j]);
            if (op[0] == XTX_EXPR_ETA) eta++;
            else if (op[0] == XTX_EXPR_INPUT) {
                assert(op[1] >= 0 && op[1] < v->inputs && op[1] < XTX_EXPR_MAX);
                assert(v->slots[op[1]] >= 0 && v->slots[op[1]] < columns + literals);
                count++;
            } else {
                int n = xtx_row_arity(op[0]);
                assert(n && op[1] >= 0 && op[1] < j);
                assert(n == 1 ? op[2] == -1 : op[2] >= 0 && op[2] < j);
                seen[op[1]] = 1;
                if (op[2] >= 0) seen[op[2]] = 1;
            }
        }
        assert(eta == v->uses_eta && count == v->inputs);
    }
    return outputs;
}

/* Both forms of capture share this instruction emitter. An n by 1
   column and a vector cannot be combined as a row operation in NumPy.
   And a captured integer product must stay in the host. */
static void builder_checks(void)
{
    xtx_row_builder b = {0};
    xtx_row_term x, y, z, a;
    assert(xtx_row_load(&b,XTX_EXPR_INPUT,-3,XTX_VALUE_INTEGER,1,&x));
    assert(xtx_row_load(&b,XTX_EXPR_INPUT,-3,XTX_VALUE_INTEGER,1,&y));
    assert(b.code.inputs == 1 && x.step == y.step);
    assert(!xtx_row_apply(&b,XTX_ROWS_R,XTX_EXPR_MUL,x,y,&z));
    assert(xtx_row_load(&b,XTX_EXPR_ETA,-1,XTX_VALUE_DOUBLE,2,&a));
    assert(xtx_row_load(&b,XTX_EXPR_ETA,-1,XTX_VALUE_DOUBLE,2,&z));
    assert(b.code.nodes == 2 && a.step == z.step);
    assert(!xtx_row_apply(&b,XTX_ROWS_NUMPY,XTX_EXPR_SUB,a,x,&z));
    assert(xtx_row_apply(&b,XTX_ROWS_R,XTX_EXPR_SUB,a,x,&z));
    assert(z.ndim == 2 && z.type == XTX_VALUE_DOUBLE);
    xtx_row_term repeat, reverse;
    assert(xtx_row_apply(&b,XTX_ROWS_R,XTX_EXPR_SUB,a,x,&repeat));
    assert(xtx_row_apply(&b,XTX_ROWS_R,XTX_EXPR_SUB,x,a,&reverse));
    assert(repeat.step == z.step && reverse.step != z.step);
    /* Sharing does not bypass the NumPy broadcast check. */
    assert(!xtx_row_apply(&b,XTX_ROWS_NUMPY,XTX_EXPR_SUB,a,x,&repeat));
    assert(xtx_row_apply(&b,XTX_ROWS_R,XTX_EXPR_LT,a,x,&z));
    assert(z.type == XTX_VALUE_LOGICAL);
    assert(xtx_row_load(&b,XTX_EXPR_INPUT,7,XTX_VALUE_DOUBLE,0,&a));
    assert(!xtx_row_apply(&b,XTX_ROWS_R,XTX_EXPR_ADD,a,a,&z));
    assert(xtx_row_apply(&b,XTX_ROWS_PREPARED,XTX_EXPR_ADD,a,a,&z));
    assert(z.ndim == 0);
}

/* Declare the sum first. The score loads the column before the shared
   exponential, so changing root traversal changes instruction numbering. */
static void parity_checks(void)
{
    const int graph[] = {
        TWO(XTX_OP_PRODUCT,-1,-2), ONE(XTX_EXPR_EXP,0), TWO(XTX_EXPR_SUB,-3,1),
        ONE(XTX_OP_SUM,1), TWO(XTX_OP_CROSS,-1,2), TWO(XTX_OP_GRAM,-1,1)
    };
    const xtx_value outside[] = {
        {XTX_VALUE_DESIGN,2,30,4,0,0}, {XTX_VALUE_DOUBLE,1,4,1,0,0},
        {XTX_VALUE_DOUBLE,1,30,1,0,0}
    };
    xtx_row_program variants[8] = {0};
    char error[256];
    assert(xtx_prepare_plan(LEN(graph),graph,1,0,NULL,variants,error) == 3);
    for (int mask = 1; mask < 8; mask++) {
        const xtx_row_program *v = variants+mask;
        int state[6] = {0}, stage[6], size;
        xtx_value value[6] = {0};
        for (int j = 0; j < 3; j++)
            if (mask & (1 << j)) state[3+j] = XTX_OP_REQUESTED;
        int *plan = xtx_plan(6,LEN(graph),graph,state,LEN(outside),outside,value,0,stage,&size);
        assert(plan && size > 1 && plan[0] == 0);
        int rows = 0;
        for (int i = 1; i < size; i += 1+plan[i]) {
            assert(plan[i] > 0 && plan[i] < size-i);
            if (plan[i+1] != XTX_STEP_ROWS) continue;
            rows++;
            const int *head = plan+i+2;
            assert(plan[i] == 1+11+v->inputs+3*v->nodes);
            assert(head[0] == (mask & 4 ? 5 : -1));
            assert(head[1] == (mask & 2 ? 4 : -1));
            assert(head[2] == (mask & 1 ? 3 : -1));
            assert(head[3] == -1 && head[4] == -2 && v->uses_eta);
            const int roots[] = {v->g,v->h,v->sum};
            assert(!memcmp(head+5,roots,sizeof roots));
            assert(head[10] == v->inputs && v->inputs == !!(mask & 2));
            if (v->inputs) assert(head[11] == -3 && v->slots[0] == 0);
            assert(!memcmp(head+11+v->inputs,v->ops,3*v->nodes*sizeof(int)));
        }
        assert(rows == 1);
        free(plan);
    }
}

static void repeated_checks(void)
{
    const int graph[] = {
        TWO(XTX_OP_PRODUCT,-1,-2),
        TWO(XTX_EXPR_ADD,0,-4), TWO(XTX_EXPR_ADD,0,-5), TWO(XTX_EXPR_ADD,0,-6),
        ONE(XTX_OP_SUM,1), TWO(XTX_OP_CROSS,-1,2), TWO(XTX_OP_GRAM,-1,3)
    };
    const double values[] = {0.,0.,-0.};
    xtx_row_program variants[8] = {0};
    char error[256];
    assert(xtx_prepare_plan(LEN(graph),graph,1,3,values,variants,error) == 3);
    const xtx_row_program *v = variants+7;
    assert(v->sum == v->g && v->sum != v->h && v->nodes == 5);
    /* The unused column still occupies slot zero. The second positive
       zero shares the first's slot, and negative zero keeps its own. */
    assert(variants[3].nodes == 3 && variants[3].slots[0] == 1);
    assert(variants[4].slots[0] == 3);
}

static void boundary_checks(void)
{
    /* One external column plus unary operations. At the limit there
       are exactly XTX_EXPR_MAX records including the final sum. */
    int graph[4*(XTX_EXPR_MAX+1)], size = 0;
    for (int i = 0; i < XTX_EXPR_MAX; i++) {
        const int neg[] = {ONE(XTX_EXPR_NEG,i ? i-1 : -3)};
        memcpy(graph+size,neg,sizeof neg);
        size += LEN(neg);
        if (i >= XTX_EXPR_MAX-2) {
            const int sum[] = {ONE(XTX_OP_SUM,i)};
            memcpy(graph+size,sum,sizeof sum);
            assert(check(size+LEN(sum),graph,1,0,NULL) == (i == XTX_EXPR_MAX-2));
        }
    }
}

int main(void)
{
    builder_checks();
    parity_checks();
    repeated_checks();
    boundary_checks();
    const int graph[] = {
        TWO(XTX_OP_PRODUCT,-1,-2), ONE(XTX_EXPR_LOG,-4), TWO(XTX_EXPR_SUB,-3,0),
        TWO(XTX_EXPR_MUL,-5,2), TWO(XTX_OP_GRAM,-1,1), ONE(XTX_OP_SUM,2),
        TWO(XTX_OP_CROSS,-1,3)
    };
    const double values[] = {1.25e-2}, invalid[] = {NAN};
    assert(check(LEN(graph),graph,2,1,values) == 3);
    assert(!check(LEN(graph),graph,2,1,invalid));
    assert(!check(LEN(graph)-1,graph,2,1,values));
    const int column[] = {ONE(XTX_OP_SUM,-3)};
    assert(check(LEN(column),column,1,0,NULL) == 1);
    assert(!check(LEN(column),column,0,1,values)); /* Scalar sum. */
    const int twice[] = {ONE(XTX_OP_SUM,-3),ONE(XTX_OP_SUM,-3)};
    assert(!check(LEN(twice),twice,1,0,NULL));
    const int bad[] = {INT_MIN,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,INT_MAX,
                       XTX_EXPR_NEG,XTX_EXPR_ADD,XTX_EXPR_MAXIMUM,XTX_OP_PRODUCT,
                       XTX_OP_CROSS,XTX_OP_SUM,XTX_OP_GRAM};
    for (int i = 0; i < 20000; i++) {
        int x[LEN(graph)];
        memcpy(x,graph,sizeof x);
        int edits = 1 + next()%6;
        for (int j = 0; j < edits; j++) {
            int k = next()%LEN(x);
            x[k] = bad[next()%LEN(bad)];
        }
        int size = i%4 ? LEN(x) : (int)(next()%LEN(x));
        check(size,x,2,1,values);
    }
    puts("Row planner checks passed.");
    return 0;
}
