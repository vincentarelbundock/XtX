/* Standalone checks of the shared block and prepared row compiler.
   Link c/src/plan.c with -Ic/include. */
#include "xtx_core.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LEN(a) ((int)(sizeof(a) / sizeof((a)[0])))
#define ONE(kind,a) kind,0,1,a
#define TWO(kind,a,b) kind,0,2,a,b

static const xtx_value outside[] = {
    {XTX_VALUE_DESIGN,2,30,4,0,0}, {XTX_VALUE_DOUBLE,1,4,1,0,0},
    {XTX_VALUE_DOUBLE,1,30,1,0,0}, {XTX_VALUE_DOUBLE,0,1,1,0,0},
    {XTX_VALUE_DESIGN,2,30,2,0,0}, {XTX_VALUE_DOUBLE,1,2,1,0,0},
    {XTX_VALUE_DOUBLE,0,1,1,0,0}
};

typedef struct {
    int nd, nc, nr, nodes;
    const int *designs, *columns, *results, *ops;
} rows;

/* Validate the actual packet sent to either executor, independently of
   the input graph. All instructions are live when all outputs are used. */
static rows decode(const int *p, int size)
{
    assert(p && size >= 6 && !p[0] && p[1] == size-2 && p[2] == XTX_STEP_ROWS);
    rows r = {.nd=p[3], .nc=p[4], .nr=p[5]};
    assert(r.nd > 0 && r.nd <= XTX_EXPR_MAX && r.nc >= 0 && r.nc <= XTX_EXPR_MAX);
    assert(r.nr > 0 && r.nr <= XTX_EXPR_MAX);
    int count = size-6-r.nd-r.nc-6*r.nr;
    assert(count > 0 && count % 3 == 0);
    r.nodes = count/3;
    r.designs = p+6;
    r.columns = r.designs+r.nd;
    r.results = r.columns+r.nc;
    r.ops = r.results+6*r.nr;
    for (int i = 0; i < r.nd+r.nc; i++) {
        int ref = p[6+i];
        assert(ref < 0 && ref >= -LEN(outside));
        assert(outside[-1-ref].type == (i < r.nd ? XTX_VALUE_DESIGN : XTX_VALUE_DOUBLE));
    }
    xtx_row_selection use;
    assert(xtx_row_dependencies(&use,r.nd,r.nc,r.nodes,r.ops,r.nr,r.results));
    for (int i = 0; i < r.nodes; i++) assert(use.live[i]);
    for (int i = 0; i < r.nr; i++) {
        const int *result = r.results+6*i;
        assert(result[0] >= 0 && (!i || result[0] > result[-6]));
        assert(result[4] >= 0 && result[4] <= 2 && (result[5] == 0 || result[5] == 1));
    }
    return r;
}

static int *prepare(int size, const int *graph, int recycle, int *length)
{
    return xtx_plan(0,size,graph,NULL,LEN(outside),outside,NULL,recycle,NULL,length);
}

static int check(int size, const int *graph, int recycle)
{
    int length;
    int *p = prepare(size,graph,recycle,&length);
    if (!p) return 0;
    rows r = decode(p,length);
    free(p);
    return r.nr;
}

/* Select any subset in the live block and in the already compiled
   program. Compare the dependencies and externally visible node IDs. */
static void parity_checks(void)
{
    const int graph[] = {
        TWO(XTX_OP_PRODUCT,-1,-2), ONE(XTX_EXPR_EXP,0), TWO(XTX_EXPR_SUB,-3,1),
        ONE(XTX_OP_SUM,1), TWO(XTX_OP_CROSS,-1,2), TWO(XTX_OP_GRAM,-1,1)
    };
    int size;
    int *plan = prepare(LEN(graph),graph,0,&size);
    rows r = decode(plan,size);
    assert(r.nr == 3 && r.nd == 1 && r.nc == 2 && r.nodes == 4);
    for (int mask = 1; mask < 8; mask++) {
        int state[6] = {0}, stage[6], selected[18], count = 0, length;
        xtx_value value[6] = {0};
        for (int j = 0; j < 3; j++) if (mask & (1 << j)) {
            state[3+j] = XTX_OP_REQUESTED;
            memcpy(selected+6*count++,r.results+6*j,6*sizeof(int));
        }
        xtx_row_selection use;
        assert(xtx_row_dependencies(&use,r.nd,r.nc,r.nodes,r.ops,count,selected));
        int live = 0;
        for (int i = 0; i < r.nodes; i++) live += use.live[i];
        int *q = xtx_plan(6,LEN(graph),graph,state,LEN(outside),outside,value,0,stage,&length);
        assert(q && length > 1);
        rows block = decode(q,length);
        assert(block.nr == count && block.nodes == live);
        assert(block.nd == 1 && block.designs[0] == -1 && block.nc == 1 + !!(mask & 2));
        for (int i = 0; i < count; i++)
            assert(!memcmp(block.results+6*i,selected+6*i,3*sizeof(int)));
        if (mask == 7) assert(size == length && !memcmp(plan,q,size*sizeof(int)));
        free(q);
    }
    free(plan);
}

static void repeated_checks(void)
{
    /* Hosts intern equal constants. Different slots (e.g. +0 and -0)
       and reversed operands must remain distinct. */
    const int graph[] = {
        TWO(XTX_OP_PRODUCT,-1,-2), TWO(XTX_OP_PRODUCT,-1,-2),
        TWO(XTX_EXPR_ADD,0,-4), TWO(XTX_EXPR_ADD,1,-4),
        TWO(XTX_EXPR_ADD,0,-7), TWO(XTX_EXPR_ADD,-4,0),
        ONE(XTX_OP_SUM,2), ONE(XTX_OP_SUM,3), ONE(XTX_OP_SUM,4), ONE(XTX_OP_SUM,5)
    };
    int size;
    int *p = prepare(LEN(graph),graph,0,&size);
    rows r = decode(p,size);
    assert(r.nr == 4 && r.nodes == 6 && r.nc == 3);
    assert(r.results[3] == r.results[9] && r.results[3] != r.results[15]);
    assert(r.results[3] != r.results[21]);
    free(p);
}

static void rectangular_checks(void)
{
    const int graph[] = {
        TWO(XTX_OP_PRODUCT,-1,-2), TWO(XTX_OP_PRODUCT,-5,-6),
        TWO(XTX_EXPR_SUB,0,1), ONE(XTX_OP_COLUMN,2), TWO(XTX_EXPR_MUL,3,-5),
        TWO(XTX_OP_CROSS,-1,4), TWO(XTX_OP_CROSS,-5,1), TWO(XTX_OP_CROSS,-1,0)
    };
    int size;
    int *p = prepare(LEN(graph),graph,0,&size);
    rows r = decode(p,size);
    assert(r.nd == 2 && r.nr == 3 && r.nc == 2);
    assert(r.designs[r.results[1]] == -1 && r.designs[r.results[2]] == -5);
    for (int i = 1; i < 3; i++) {
        xtx_row_selection use;
        assert(xtx_row_dependencies(&use,r.nd,r.nc,r.nodes,r.ops,1,r.results+6*i));
        assert(use.design[r.results[6*i+1]] && use.design[0]+use.design[1] == 1);
    }
    free(p);
    const int broadcast[] = {ONE(XTX_OP_COLUMN,-3), TWO(XTX_EXPR_ADD,0,-3), ONE(XTX_OP_SUM,1)};
    assert(!check(LEN(broadcast),broadcast,0));
    assert(check(LEN(broadcast),broadcast,1) == 1);
}

/* Each negation adds an instruction, as does the original input. */
static void boundary_checks(void)
{
    int graph[4*(XTX_EXPR_MAX+1)], size = 0;
    for (int i = 0; i < XTX_EXPR_MAX; i++) {
        const int neg[] = {ONE(XTX_EXPR_NEG,i ? i-1 : -3)};
        memcpy(graph+size,neg,sizeof neg);
        size += LEN(neg);
        if (i >= XTX_EXPR_MAX-2) {
            const int sum[] = {ONE(XTX_OP_SUM,i)};
            memcpy(graph+size,sum,sizeof sum);
            assert(check(size+LEN(sum),graph,0) == (i == XTX_EXPR_MAX-2));
        }
    }
}

static unsigned seed = 43;
static unsigned next(void)
{
    seed = seed * 1664525u + 1013904223u;
    return seed >> 8;
}

int main(void)
{
    parity_checks();
    repeated_checks();
    rectangular_checks();
    boundary_checks();
    const int graph[] = {
        TWO(XTX_OP_PRODUCT,-1,-2), ONE(XTX_EXPR_LOG,-3), TWO(XTX_EXPR_SUB,-3,0),
        TWO(XTX_EXPR_MUL,-4,2), TWO(XTX_OP_GRAM,-1,1), ONE(XTX_OP_SUM,2),
        TWO(XTX_OP_CROSS,-1,3)
    };
    assert(check(LEN(graph),graph,0) == 3);
    assert(!check(LEN(graph)-1,graph,0));
    const int column[] = {ONE(XTX_OP_SUM,-3)}, scalar[] = {ONE(XTX_OP_SUM,-4)};
    assert(check(LEN(column),column,0) == 1);
    assert(!check(LEN(scalar),scalar,0));
    const int bad[] = {INT_MIN,-8,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,INT_MAX,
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
        check(size,x,0);
    }
    puts("Row planner checks passed.");
    return 0;
}
