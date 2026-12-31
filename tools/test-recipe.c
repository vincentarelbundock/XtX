/* Standalone checks for the private compiler. Build with c/src/recipe.c
   and -Ic/include. The two hosts consume the same compact instruction lists. */
#include "xtx_core.h"
#include <assert.h>
#include <stdio.h>
#include <math.h>

static unsigned seed = 43;
static unsigned next(void)
{
    seed = seed * 1664525u + 1013904223u;
    return seed >> 8;
}

static int check(const xtx_recipe_source *src)
{
    xtx_recipe r;
    char error[256];
    if (!xtx_recipe_compile(&r,src,error)) {
        assert(error[0]);
        return 0;
    }
    assert(r.outputs >= 1 && r.outputs <= 3);
    for (int mask = 1; mask < (1 << r.outputs); mask++) {
        const xtx_row_program *v = &r.variants[mask];
        assert(v->nodes > 0 && v->nodes <= XTX_EXPR_MAX);
        int roots[] = {v->sum,v->g,v->h};
        int seen[XTX_EXPR_MAX] = {0}, eta = 0, count = 0;
        for (int j = 0; j < r.outputs; j++) {
            int k = roots[r.kinds[j]];
            assert((k >= 0) == !!(mask & (1 << j)));
            if (k >= 0) { assert(k < v->nodes); seen[k] = 1; }
        }
        for (int j = v->nodes - 1; j >= 0; j--) {
            const int *op = v->ops + 3*j;
            assert(seen[j]);
            if (op[0] == XTX_EXPR_ETA) eta++;
            else if (op[0] == XTX_EXPR_INPUT) {
                assert(op[1] >= 0 && op[1] < v->inputs && op[1] < XTX_EXPR_MAX);
                assert(v->slots[op[1]] >= 0 && v->slots[op[1]] < src->inputs + r.constants);
                count++;
            } else {
                assert(op[1] >= 0 && op[1] < j && op[2] >= -1 && op[2] < j);
                seen[op[1]] = 1;
                if (op[2] >= 0) seen[op[2]] = 1;
            }
        }
        assert(!!eta == v->uses_eta && count == v->inputs);
    }
    return 1;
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

static void repeated_checks(void)
{
    const xtx_recipe_source source = {
        .nodes = 7, .outputs = 3,
        .op = {"project","constant","add","constant","add","constant","add"},
        .a = {-1,0.,0,0.,0,-0.,0}, .b = {-1,-1,1,-1,3,-1,5},
        .names = {"f","g","H"}, .kinds = {"sum","transpose","contract"},
        .roots = {2,4,6}
    };
    xtx_recipe r;
    char error[256];
    assert(xtx_recipe_compile(&r,&source,error));
    assert(r.constants == 2 && !signbit(r.values[0]) && signbit(r.values[1]));
    const xtx_row_program *v = r.variants+7;
    assert(v->sum == v->g && v->sum != v->h && v->nodes == 5);
    assert(r.variants[3].nodes == 3 && r.variants[4].slots[0] == 1);
}

int main(void)
{
    builder_checks();
    repeated_checks();
    const xtx_recipe_source source = {
        .nodes = 7, .inputs = 2, .outputs = 3,
        .op = {"project","column","log","column","sub","constant","mul"},
        .a = {-1,1,1,0,3,1.25e-2,5}, .b = {-1,-1,-1,-1,0,-1,4},
        .names = {"H","value","s"}, .kinds = {"contract","sum","transpose"},
        .roots = {2,4,6}
    };
    assert(check(&source));
    xtx_recipe_source x = source;
    x.roots[1] = 5;
    assert(!check(&x)); /* A scalar cannot be summed over the design. */
    x = source;
    x.kinds[0] = "sum";
    assert(!check(&x));
    x = source;
    x.a[6] = NAN;
    assert(!check(&x));
    x = source;
    for (int j = x.nodes; j < XTX_EXPR_MAX; j++) {
        x.op[j] = "neg";
        x.a[j] = j-1;
        x.b[j] = -1;
        x.nodes++;
        x.roots[2] = j;
    }
    assert(check(&x));
    x.nodes++;
    assert(!check(&x));
    const char *ops[] = {"project","constant","column","neg","add","maximum","invalid",NULL};
    double bad[] = {-2,-1,0,1,2,0.5,1e100,-INFINITY,NAN};
    for (int i = 0; i < 20000; i++) {
        x = source;
        int edits = 1 + next()%6;
        for (int j = 0; j < edits; j++) {
            int k = next()%7;
            switch (next()%6) {
            case 0: x.op[k] = ops[next()%8]; break;
            case 1: x.a[k] = bad[next()%9]; break;
            case 2: x.b[k] = bad[next()%9]; break;
            case 3: x.roots[k%3] = bad[next()%9]; break;
            case 4: x.inputs = (int)(next()%132)-1; break;
            case 5: x.outputs = (int)(next()%6)-1; break;
            }
        }
        check(&x);
    }
    puts("Recipe compiler checks passed.");
    return 0;
}
