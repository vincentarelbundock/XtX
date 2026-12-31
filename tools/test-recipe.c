/* Standalone checks for the private compiler. Build with c/src/recipe.c
   and -Ic/include. The two hosts consume the same compact instruction lists. */
#include "xtx_core.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static unsigned seed = 43;
static unsigned next(void)
{
    seed = seed * 1664525u + 1013904223u;
    return seed >> 8;
}

static int check(const char *text)
{
    xtx_recipe r;
    const char *names[] = {"y", "a"};
    char error[256];
    if (!xtx_recipe_compile(&r,text,"b",2,names,error)) {
        assert(error[0]);
        return 0;
    }
    assert(r.outputs >= 1 && r.outputs <= 3);
    for (int mask = 1; mask < (1 << r.outputs); mask++) {
        const xtx_recipe_variant *v = &r.variants[mask];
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
                assert(v->slots[op[1]] >= 0 && v->slots[op[1]] < 2 + r.constants);
                count++;
            } else {
                assert(op[1] >= 0 && op[1] < j && op[2] >= -1 && op[2] < j);
                seen[op[1]] = 1;
                if (op[2] >= 0) seen[op[2]] = 1;
            }
        }
        assert(eta == v->uses_eta && count == v->inputs);
    }
    return 1;
}

int main(void)
{
    const char spec[] = "z = project(X,b)\nt = log(a)\noutput H = contract(X,t,X)\n"
                        "output f = sum(softplus(-z) + y*z)\noutput s = transpose(X,1.25e-2 * z)";
    char buf[1024];
    assert(check(spec));
    assert(!check("z = project(X,b)\noutput f = sum(z)\noutput h = sum(a)"));
    assert(!check("z = project(X,b)\noutput f = sum(1e-999)"));
    strcpy(buf,"z = project(X,b)\noutput f = sum(");
    for (int i = 1; i < XTX_EXPR_MAX; i++) strcat(buf,"-");
    strcat(buf,"z)");
    assert(check(buf));
    buf[strlen(buf)-2] = '-';
    buf[strlen(buf)-1] = 'z';
    strcat(buf,")");
    assert(!check(buf));
    for (int i = 0; i < 20000; i++) {
        strcpy(buf,spec);
        int edits = 1 + next()%10;
        for (int j = 0; j < edits; j++) buf[next()%(sizeof spec - 1)] = (char) next();
        check(buf);
    }
    puts("Recipe compiler checks passed.");
    return 0;
}
