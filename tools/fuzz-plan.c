/* Random graphs for xtx_plan(). Build with make fuzz-plan.
   Simulate the host's single schedule including local evaluation when
   a row pass declines. Check dependencies, column types, live roots and
   requested outputs. Damage one graph in four after checking the plan.
   Usage: fuzz-plan [graphs [seed]] */
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "xtx_core.h"

enum { MOST = 14, OUTSIDE = 9, NONE = XTX_PLAN_NONE };
enum { D = -1, DENSE = -2, X_VECTOR = -3, BETA = -5, NUMBER = -6, WHOLE = -7, MATRIX = -8 };

static const xtx_value outside[OUTSIDE] = {
    {XTX_VALUE_DESIGN, 2, 100, 3, 0, 0}, {XTX_VALUE_DENSE, 2, 100, 3, 0, 0}, {XTX_VALUE_DOUBLE, 1, 100, 1, 0, 0},
    {XTX_VALUE_SCALED, 2, 100, 3, D, X_VECTOR}, {XTX_VALUE_DOUBLE, 1, 3, 1, 0, 0}, {XTX_VALUE_DOUBLE, 0, 1, 1, 0, 0},
    {XTX_VALUE_INTEGER, 1, 100, 1, 0, 0}, {XTX_VALUE_DOUBLE, 2, 100, 2, 0, 0}, {XTX_VALUE_LOGICAL, 1, 100, 1, 0, 0}};

static unsigned long long seed = 1, start;
static long graph_number, steps_seen[XTX_STEP_TOGETHER+1], declined;
static int n, m, graph[MOST * 8], at[MOST], state[MOST], stage[MOST];
static xtx_value value[MOST];

static int draw(int k)
{
    seed ^= seed << 13;
    seed ^= seed >> 7;
    seed ^= seed << 17;
    return (int) (seed % (unsigned) k);
}

#define PICK(...) ((const int[]) {__VA_ARGS__})[draw((int) (sizeof((const int[]) {__VA_ARGS__}) / sizeof(int)))]

static int kind(int i) { return graph[at[i]]; }
static int arity(int i) { return graph[at[i] + 2]; }
static int input(int i, int j) { return graph[at[i] + 3 + j]; }

static void fail(const char *what, int i, const int *plan, int size)
{
    printf("%s: %d (graph %ld of seed %llu)\n", what, i, graph_number, start);
    for (int k = 0; k < n; k++) {
        const char *name = xtx_plan_name(0, kind(k));
        printf("%3d %s, state %d, stage %d:", k, name ? name : "?", state[k], stage[k]);
        for (int j = 0; j < arity(k); j++) printf(" %d", input(k, j));
        puts("");
    }
    for (int k = 1; plan && k < size; k += plan[k] + 1) {
        printf("  %s", xtx_plan_name(2, plan[k + 1]));
        for (int j = 2; j <= plan[k]; j++) printf(" %d", plan[k + j]);
        puts("");
    }
    exit(1);
}

static void operation(int i, int k, int inputs, int a, int b)
{
    int *g = graph + (at[i] = m);
    g[0] = k;
    g[1] = 0;
    g[2] = inputs;
    g[3] = a;
    g[4] = b;
    m += 3 + inputs;
}

/* Anything: any kind, with any inputs. */
static void draw_any(int i)
{
    int k = draw(XTX_OP_ROW_COUNT + 1), inputs = draw(8) ? 1 + draw(2) : draw(4);
    at[i] = m;
    graph[m++] = k;
    graph[m++] = draw(5) == 0;
    graph[m++] = inputs;
    for (int j = 0; j < inputs; j++) graph[m++] = i && draw(3) ? draw(i) : -1 - draw(OUTSIDE);
    state[i] = draw(3) == 0;
}

/* Vectors and products of designs. `few`: of one design and few vectors, most of which are requested. */
static void draw_product(int i, int few, int *vectors, int *nv, int *scaled, int *ns)
{
    int d = few ? few > 1 ? DENSE : D : -1 - draw(2), swap = draw(2), many = few && *nv >= 0 && draw(2);
    int v = draw(3) && *nv ? vectors[draw(*nv)] : many ? PICK(X_VECTOR, WHOLE, WHOLE) : PICK(X_VECTOR, WHOLE, -9);
    int u = draw(2) && *nv ? vectors[draw(*nv)] : PICK(X_VECTOR, NUMBER, WHOLE), vector = 0;
    switch (i ? few ? PICK(1, 1, 1, 2, 3, 4, 4, 4, 6, 7, 8, 9, 10) : draw(11) : 0) {
        case 0: operation(i, XTX_OP_PRODUCT, 2, d, BETA); vector = 1; break;
        case 1: operation(i, few ? PICK(XTX_EXPR_MUL, XTX_EXPR_ADD) : XTX_EXPR_ADD + draw(5), 2, v, u); vector = 1; break;
        case 2: operation(i, PICK(XTX_OP_COLUMN, XTX_EXPR_NEG, XTX_EXPR_EXP, XTX_EXPR_LOG, XTX_EXPR_LOG1P,
                                  XTX_EXPR_EXPM1, XTX_EXPR_SQRT, XTX_EXPR_ABS, XTX_EXPR_PLOGIS, XTX_EXPR_EXPIT),
                          1, v, 0); vector = 1; break;
        case 3: operation(i, PICK(XTX_OP_GRAM, XTX_OP_GRAM_DIAGONAL), 1 + !!draw(4), d, v); break;
        case 4: operation(i, XTX_OP_CROSS, 2, d, v); break;
        case 5: operation(i, XTX_OP_QUADRATIC, 2, d, draw(3) ? MATRIX : v); break;
        case 6: operation(i, XTX_EXPR_MUL, 2, swap ? d : v, swap ? v : d); scaled[(*ns)++] = i; break;
        case 7:
            if (!*ns) operation(i, XTX_OP_GRAM, 1, d, 0);
            else operation(i, XTX_OP_CROSS, 2, swap ? d : scaled[draw(*ns)], swap ? scaled[draw(*ns)] : draw(2) ? d : v);
            break;
        case 8: operation(i, PICK(XTX_OP_SUM, XTX_OP_MEAN), 1, *ns ? scaled[draw(*ns)] : v, 0); break;
        case 9: operation(i, PICK(XTX_OP_GRAM, XTX_OP_GRAM_DIAGONAL), 2, d, NUMBER); break;
        case 10: operation(i, XTX_OP_SUM, 1, v, 0); break;
    }
    if (vector) vectors[(*nv)++] = i;
    state[i] = few ? kind(i) >= XTX_OP_CROSS && draw(5) : draw(3) == 0;
}

static int has(int i, int what) { return (state[i] & what) != 0; }

static const xtx_value *known(int i) { return i < 0 ? outside - 1 - i : has(i, XTX_OP_DONE) ? value + i : NULL; }

/* A declined pass needs the original operations, including inputs
   that the planner would otherwise have kept inside a row program. */
static void fallback(int i)
{
    if (i < 0 || has(i, XTX_OP_DONE)) return;
    for (int j = 0; j < arity(i); j++) fallback(input(i,j));
    state[i] |= XTX_OP_DONE;
}

static void follow_rows(const int *a, int len, const int *p, int size)
{
    if (len < 3) fail("missing row header",len,p,size);
    int nd = a[0], nc = a[1], nr = a[2];
    if (nd < 1 || nd > XTX_EXPR_MAX || nc < 0 || nc > XTX_EXPR_MAX || nr < 1 || nr > n)
        fail("invalid row header",len,p,size);
    int count = len-3-nd-nc-6*nr;
    if (count <= 0 || count % 3) fail("invalid instruction length",count,p,size);
    const int *designs = a+3, *columns = designs+nd, *results = columns+nc, *ops = results+6*nr;
    for (int j = 0; j < nd+nc; j++) {
        int ref = a[3+j];
        if (ref < -OUTSIDE || ref >= n || !known(ref)) fail("row operand unavailable",ref,p,size);
        int t = known(ref)->type;
        if ((j < nd) != (t == XTX_VALUE_DENSE || t == XTX_VALUE_DESIGN))
            fail("row operand in wrong table",ref,p,size);
    }
    xtx_row_selection use;
    if (!xtx_row_dependencies(&use,nd,nc,count/3,ops,nr,results))
        fail("invalid result or instruction reference",nr,p,size);
    int type[XTX_EXPR_MAX];
    for (int i = 0; i < count/3; i++) {
        int op = ops[3*i], x = ops[3*i+1], y = ops[3*i+2];
        if (!use.live[i]) fail("instruction unused",i,p,size);
        if (op == XTX_EXPR_INPUT) type[i] = known(columns[x])->type;
        else if (op == XTX_EXPR_ETA || op == XTX_EXPR_QUAD) type[i] = XTX_VALUE_DOUBLE;
        else {
            if (type[x] != XTX_VALUE_DOUBLE && (y < 0 || type[y] != XTX_VALUE_DOUBLE))
                fail("integer arithmetic compiled as double",i,p,size);
            type[i] = op == XTX_EXPR_LT ? XTX_VALUE_LOGICAL : XTX_VALUE_DOUBLE;
        }
    }
    int refuse = !draw(4);
    declined += refuse;
    for (int j = 0; j < nr; j++) {
        int i = results[6*j];
        if (i < 0 || i >= n || has(i,XTX_OP_DONE)) fail("invalid or repeated result",i,p,size);
        if (refuse) fallback(i);
        else state[i] |= XTX_OP_DONE;
    }
}

static void follow(const int *p, int size)
{
    if (!p || size < 1 || p[0]) fail("no plan",0,NULL,0);
    for (int k = 1; k < size; k += p[k]+1) {
        if (p[k] < 1 || p[k] >= size-k) fail("invalid step length",k,NULL,0);
        int step = p[k+1], len = p[k]-1;
        const int *a = p+k+2;
        if (step < XTX_STEP_CONSTANT || step > XTX_STEP_TOGETHER)
            fail("unknown step",step,NULL,0);
        steps_seen[step]++;
        if (step == XTX_STEP_ROWS) {
            follow_rows(a,len,p,size);
            continue;
        }
        for (int j = 0; j < len; j++)
            if (a[j] < 0 || a[j] >= n) fail("invalid node",a[j],p,size);
        if (step == XTX_STEP_SCORES) {
            if (len % 2) fail("unpaired score",len,p,size);
            for (int j = 1; j < len; j += 2)
                if (!known(a[j])) fail("scores missing",a[j],p,size);
            /* A local result is evaluated by TOGETHER. */
            continue;
        }
        if (step == XTX_STEP_CONSTANT || step == XTX_STEP_COUNTS) continue;
        if (step == XTX_STEP_CALL && len != 1) fail("invalid call",len,p,size);
        for (int j = 0; j < len; j++) {
            int i = a[j];
            if (has(i,XTX_OP_DONE)) fail("computed twice",i,p,size);
            for (int t = 0; t < arity(i); t++)
                if (!known(input(i,t))) fail("input missing",input(i,t),p,size);
        }
        for (int j = 0; j < len; j++) state[a[j]] |= XTX_OP_DONE;
    }
    for (int i = 0; i < n; i++)
        if (has(i,XTX_OP_REQUESTED) && !has(i,XTX_OP_DONE)) fail("requested, not computed",i,p,size);
}

int main(int argc, char **argv)
{
    long graphs = argc > 1 ? atol(argv[1]) : 3000000;
    if (argc > 2) seed = strtoull(argv[2], NULL, 10);
    if (!seed) seed = 1;
    start = seed;
    for (graph_number = 0; graph_number < graphs; graph_number++) {
        int any = draw(2), few = draw(3) ? 0 : 1 + draw(2), recycle = draw(2), size = 0;
        int vectors[MOST], scaled[MOST], nv = 0, ns = 0;
        memset(value,0,sizeof value);
        n = 1 + draw(MOST);
        m = 0;
        for (int i = 0; i < n; i++) {
            if (any) draw_any(i);
            else draw_product(i,few,vectors,&nv,scaled,&ns);
            if (!few && !draw(12)) {
                state[i] |= XTX_OP_REQUESTED | XTX_OP_DONE;
                value[i] = outside[-1-PICK(D,X_VECTOR,NUMBER,WHOLE,MATRIX)];
            }
        }
        int *p = xtx_plan(n,m,graph,state,OUTSIDE,outside,value,recycle,stage,&size);
        follow(p,size);
        free(p);
        if (!draw(4)) {
            graph[draw(m)] = draw(2) ? draw(60)-10 : (int)seed;
            free(xtx_plan(n,m,graph,state,OUTSIDE,outside,value,recycle,stage,&size));
        }
    }
    printf("%ld graphs, %ld declined row passes\n",graphs,declined);
    for (int k = XTX_STEP_CONSTANT; k <= XTX_STEP_TOGETHER; k++)
        printf("%s %ld  ",xtx_plan_name(2,k),steps_seen[k]);
    puts("");
    return 0;
}
