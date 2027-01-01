/* Closed row compiler checks. make fuzz-plan runs this under ASan and
   UBSan. Usage: xtx-fuzz-plan [number of random graphs [seed]]. */
#include "xtx_core.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LEN(a) ((int)(sizeof(a) / sizeof((a)[0])))

static const int outside[] = {
    XTX_VALUE_DESIGN, XTX_VALUE_VECTOR, XTX_VALUE_VECTOR, XTX_VALUE_SCALAR,
    XTX_VALUE_DESIGN, XTX_VALUE_VECTOR, XTX_VALUE_SCALAR
};

typedef struct {
    int nd, nc, nr, nodes;
    const int *designs, *columns, *results, *ops;
} rows;

/* Verify the executor packet, including the live set when all roots are requested. */
static rows decode(const int *p, int size, int count, const int *types)
{
    assert(size >= 3 && size <= XTX_PROGRAM_SIZE);
    rows r = {.nd=p[0], .nc=p[1], .nr=p[2]};
    assert(r.nd > 0 && r.nd <= XTX_EXPR_MAX && r.nc >= 0 && r.nc <= XTX_EXPR_MAX);
    assert(r.nr > 0 && r.nr <= XTX_EXPR_MAX);
    int words = size-3-r.nd-r.nc-XTX_RESULT_WORDS*r.nr;
    assert(words > 0 && words % 3 == 0);
    r.nodes = words/3;
    r.designs = p+3;
    r.columns = r.designs+r.nd;
    r.results = r.columns+r.nc;
    r.ops = r.results+XTX_RESULT_WORDS*r.nr;
    for (int i = 0; i < r.nd+r.nc; i++) {
        int ref = p[3+i];
        assert(ref < 0 && ref >= -count);
        assert((types[-1-ref] == XTX_VALUE_DESIGN) == (i < r.nd));
        for (int j = 0; j < i; j++) assert(p[3+j] != ref);
    }
    xtx_row_selection use;
    assert(xtx_row_dependencies(&use,r.nd,r.nc,r.nodes,r.ops,r.nr,r.results));
    for (int i = 0; i < r.nodes; i++) assert(use.live[i]);
    for (int i = 0; i < r.nr; i++) {
        const int *result = r.results+XTX_RESULT_WORDS*i;
        assert(result[0] >= 0 && (!i || result[0] > result[-XTX_RESULT_WORDS]));
    }
    return r;
}

static rows prepare(int size, const int *graph, int recycle, int *out)
{
    int length = xtx_plan(size,graph,LEN(outside),outside,recycle,out,NULL);
    return length ? decode(out,length,LEN(outside),outside) : (rows){0};
}

static int check(int size, const int *graph, int recycle)
{
    int out[XTX_PROGRAM_SIZE];
    return prepare(size,graph,recycle,out).nr;
}

static void selection_checks(void)
{
    const int graph[] = {
        XTX_OP_PRODUCT,-1,-2, XTX_EXPR_EXP,0, XTX_EXPR_SUB,-3,1,
        XTX_OP_COLUMN,1, XTX_EXPR_MUL,3,-1,
        XTX_OP_SUM,1, XTX_OP_CROSS,-1,2, XTX_OP_CROSS,-1,4
    };
    int out[XTX_PROGRAM_SIZE];
    rows r = prepare(LEN(graph),graph,0,out);
    assert(r.nr == 3 && r.nd == 1 && r.nc == 2 && r.nodes == 4);
    const int results[] = {5,-1,-1,1, 6,0,-1,3, 7,0,0,1};
    const int ops[] = {XTX_EXPR_ETA,0,0, XTX_EXPR_EXP,0,-1, XTX_EXPR_INPUT,1,-1, XTX_EXPR_SUB,2,1};
    assert(!memcmp(r.results,results,sizeof results) && !memcmp(r.ops,ops,sizeof ops));
    for (int mask = 1; mask < 8; mask++) {
        int selected[3*XTX_RESULT_WORDS], count = 0;
        for (int j = 0; j < 3; j++) if (mask & (1 << j))
            memcpy(selected+XTX_RESULT_WORDS*count++,r.results+XTX_RESULT_WORDS*j,XTX_RESULT_WORDS*sizeof(int));
        xtx_row_selection use;
        assert(xtx_row_dependencies(&use,r.nd,r.nc,r.nodes,r.ops,count,selected));
        assert(use.design[0] && use.live[0] && use.live[1]);
        assert(use.live[2] == !!(mask & 2) && use.live[3] == !!(mask & 2));
    }
}

static void primitives(void)
{
    const int types[] = {XTX_VALUE_DESIGN, XTX_VALUE_VECTOR, XTX_VALUE_DESIGN};
    const struct { const char *name; int left, right, op; } expected[] = {
        {"gram",0,0,XTX_EXPR_ONE}, {"cross",0,1,XTX_EXPR_ONE},
        {"project",XTX_ROW_OUTPUT,-1,XTX_EXPR_ETA}, {"quadratic",XTX_ROW_OUTPUT,-1,XTX_EXPR_QUAD},
        {"transpose",0,-1,XTX_EXPR_INPUT}, {"weighted",0,0,XTX_EXPR_INPUT}, {"mixed",0,1,XTX_EXPR_INPUT}
    };
    int out[XTX_PROGRAM_SIZE];
    for (int i = 0; i < LEN(expected); i++) {
        assert(xtx_primitive_name(i) && !strcmp(expected[i].name,xtx_primitive_name(i)));
        rows r = decode(out,xtx_primitive_code(i,out),LEN(types),types);
        assert(r.nr == 1 && r.nodes == 1 && r.ops[0] == expected[i].op);
        assert(r.results[1] == expected[i].left && r.results[2] == expected[i].right);
        assert(r.designs[0] == -1 && (r.nd == 1 || r.designs[1] == -3));
        assert(r.nc == (r.ops[0] != XTX_EXPR_ONE) && (!r.nc || r.columns[0] == -2));
    }
    assert(!xtx_primitive_code(-1,out) && !xtx_primitive_code(LEN(expected),out));
    assert(!xtx_primitive_code(0,NULL));
}

static void repeated_checks(void)
{
    /* Hosts intern equal constants. Different slots (e.g. +0 and -0)
       and reversed operands must remain distinct. */
    const int graph[] = {
        XTX_OP_PRODUCT,-1,-2, XTX_OP_PRODUCT,-1,-2,
        XTX_EXPR_ADD,0,-4, XTX_EXPR_ADD,1,-4,
        XTX_EXPR_ADD,0,-7, XTX_EXPR_ADD,-4,0,
        XTX_OP_SUM,2, XTX_OP_SUM,3, XTX_OP_SUM,4, XTX_OP_SUM,5
    };
    int out[XTX_PROGRAM_SIZE];
    int slots[XTX_GRAPH_MAX];
    int length = xtx_plan(LEN(graph),graph,LEN(outside),outside,0,out,slots);
    rows r = decode(out,length,LEN(outside),outside);
    assert(r.nr == 3 && r.nodes == 6 && r.nc == 3);
    assert(slots[5] == -1 && slots[6] == 0 && slots[7] == 0 && slots[8] == 1 && slots[9] == 2);
    assert(r.results[3] != r.results[7] && r.results[3] != r.results[11]);
}

static void rectangular_checks(void)
{
    const int graph[] = {
        XTX_OP_PRODUCT,-1,-2, XTX_OP_PRODUCT,-5,-6,
        XTX_EXPR_SUB,0,1, XTX_OP_COLUMN,2, XTX_EXPR_MUL,3,-5,
        XTX_OP_CROSS,-1,4, XTX_OP_CROSS,-5,1, XTX_OP_CROSS,-1,0
    };
    int out[XTX_PROGRAM_SIZE];
    rows r = prepare(LEN(graph),graph,0,out);
    assert(r.nd == 2 && r.nr == 3 && r.nc == 2);
    assert(r.designs[r.results[1]] == -1 && r.designs[r.results[2]] == -5);
    for (int i = 1; i < 3; i++) {
        xtx_row_selection use;
        assert(xtx_row_dependencies(&use,r.nd,r.nc,r.nodes,r.ops,1,r.results+XTX_RESULT_WORDS*i));
        assert(use.design[r.results[XTX_RESULT_WORDS*i+1]] && use.design[0]+use.design[1] == 1);
    }
    const int broadcast[] = {XTX_OP_COLUMN,-3, XTX_EXPR_ADD,0,-3, XTX_OP_SUM,1};
    assert(!check(LEN(broadcast),broadcast,0));
    assert(check(LEN(broadcast),broadcast,1) == 1);
}

/* Each negation adds an instruction, as does the original input. */
static void boundary_checks(void)
{
    int graph[4*(XTX_EXPR_MAX+1)], size = 0;
    for (int i = 0; i < XTX_EXPR_MAX; i++) {
        const int neg[] = {XTX_EXPR_NEG,i ? i-1 : -3};
        memcpy(graph+size,neg,sizeof neg);
        size += LEN(neg);
        if (i >= XTX_EXPR_MAX-2) {
            const int sum[] = {XTX_OP_SUM,i};
            memcpy(graph+size,sum,sizeof sum);
            assert(check(size+LEN(sum),graph,0) == (i == XTX_EXPR_MAX-2));
        }
    }
}

static void invalid_inputs(void)
{
    int out[XTX_PROGRAM_SIZE];
    const int sum[] = {XTX_OP_SUM,-3}, scalar[] = {XTX_OP_SUM,-4};
    const int weight[] = {XTX_EXPR_MUL,-3,-5, XTX_OP_CROSS,-1,0};
    const int forward[] = {XTX_OP_SUM,0}, missing[] = {XTX_OP_SUM,INT_MIN};
    const int bad[] = {XTX_VALUE_DESIGN,INT_MAX,XTX_VALUE_VECTOR};
    const int wrong[] = {XTX_VALUE_VECTOR,XTX_VALUE_DESIGN,XTX_VALUE_VECTOR};
    const int unused[] = {XTX_EXPR_NEG,-3};
    rows r = prepare(LEN(sum),sum,0,out);
    assert(r.nr == 1 && r.nd == 1 && r.designs[0] == -1 && r.columns[0] == -3);
    assert(!check(LEN(scalar),scalar,0) && !check(LEN(unused),unused,0));
    assert(!check(LEN(weight),weight,0) && check(LEN(weight),weight,1) == 1);
    assert(!check(LEN(forward),forward,0) && !check(LEN(missing),missing,0));
    assert(!check(1,sum,0) && !check(INT_MAX,sum,0) && !check(INT_MIN,sum,0));
    assert(!xtx_plan(2,NULL,3,outside,0,out,NULL) && !xtx_plan(2,sum,3,NULL,0,out,NULL));
    assert(!xtx_plan(2,sum,3,outside,0,NULL,NULL) && !xtx_plan(2,sum,0,outside,0,out,NULL));
    assert(!xtx_plan(2,sum,INT_MAX,outside,0,out,NULL));
    assert(!xtx_plan(2,sum,3,bad,0,out,NULL) && !xtx_plan(2,sum,3,wrong,0,out,NULL));
    int graph[2*(XTX_GRAPH_MAX+1)];
    for (int i = 0; i <= XTX_GRAPH_MAX; i++) {
        graph[2*i] = i < XTX_EXPR_MAX ? XTX_OP_SUM : XTX_EXPR_NEG;
        graph[2*i+1] = -3;
    }
    assert(check(2*XTX_GRAPH_MAX,graph,0) == 1);
    assert(!check(LEN(graph),graph,0));
    graph[2*XTX_EXPR_MAX] = XTX_OP_SUM;
    assert(!check(2*(XTX_EXPR_MAX+1),graph,0));
}

static unsigned seed;
static unsigned draw(unsigned n)
{
    seed = seed * 1664525u + 1013904223u;
    return (seed >> 8) % n;
}

/* Start from a valid graph so even a single changed word exercises
   validation deep inside the compiler. Keep the prefix unmodified often. */
static int mutate(void)
{
    int graph[128] = {XTX_OP_PRODUCT,-1,-2, XTX_OP_PRODUCT,-5,-6};
    int size = 6, n = 2, recycle = draw(2);
    int end = 2 + draw(25);
    for (; n < end; n++) {
        int op = XTX_EXPR_ADD + draw(XTX_EXPR_MAXIMUM-XTX_EXPR_ADD+1);
        if (op == XTX_EXPR_LT) op = XTX_EXPR_MUL;
        graph[size++] = op;
        graph[size++] = n-1;
        if (xtx_row_arity(op) == 2)
            graph[size++] = draw(2) ? (int)draw(n) : -3-(int)draw(2);
    }
    graph[size++] = XTX_OP_SUM;
    graph[size++] = n-1;
    graph[size++] = XTX_OP_CROSS;
    graph[size++] = -5;
    graph[size++] = draw(n);
    graph[size++] = XTX_OP_COLUMN;
    graph[size++] = n-1;
    graph[size++] = XTX_EXPR_MUL;
    graph[size++] = n+2;
    graph[size++] = draw(2) ? -1 : -5;
    graph[size++] = XTX_OP_CROSS;
    graph[size++] = -1;
    graph[size++] = n+3;
    assert(check(size,graph,recycle) == 3);

    const int changes[] = {INT_MIN,INT_MAX,-8,-7,-6,-5,-4,-3,-2,-1,0,1,2,3,
                           XTX_OP_SUM,XTX_OP_CROSS,XTX_OP_MAP,XTX_OP_PRODUCT,XTX_OP_COLUMN,
                           XTX_EXPR_LT,XTX_EXPR_ADD,XTX_EXPR_NEG,XTX_EXPR_MAXIMUM};
    int edits = 1 + draw(5);
    for (int i = 0; i < edits; i++) {
        int j = draw(size);
        graph[j] = draw(2) ? changes[draw(LEN(changes))] : (int)draw(n+6);
    }
    if (!draw(4)) size = draw(size);
    return check(size,graph,recycle) != 0;
}

int main(int argc, char **argv)
{
    long graphs = argc > 1 ? strtol(argv[1],NULL,10) : 20000;
    seed = argc > 2 ? (unsigned)strtoul(argv[2],NULL,10) : 43;
    fprintf(stderr,"Closed row compiler: %ld graphs, seed %u\n",graphs,seed);
    primitives();
    selection_checks();
    repeated_checks();
    rectangular_checks();
    boundary_checks();
    invalid_inputs();
    long accepted = 0;
    for (long i = 0; i < graphs; i++) accepted += mutate();
    printf("%ld valid graphs and %ld accepted mutations, %ld rejected mutations.\n",
           graphs,accepted,graphs-accepted);
    return 0;
}
