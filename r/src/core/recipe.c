/* The hosts lower their own ordinary functions to the same small set of
   operations. Validate data flow and shape here, before binding any data.
   Nothing in a compiled variant points to the source or a host buffer. */
#include "xtx_core.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    int nodes, ops[XTX_EXPR_MAX][3], roots[3];
    xtx_recipe *out;
} program;

static int opcode(const char *name)
{
    static const struct { const char *name; int code; } ops[] = {
        {"project",XTX_EXPR_ETA}, {"column",XTX_EXPR_INPUT},
        {"add",XTX_EXPR_ADD}, {"sub",XTX_EXPR_SUB}, {"mul",XTX_EXPR_MUL},
        {"div",XTX_EXPR_DIV}, {"neg",XTX_EXPR_NEG}, {"exp",XTX_EXPR_EXP},
        {"log",XTX_EXPR_LOG}, {"log1p",XTX_EXPR_LOG1P}, {"expm1",XTX_EXPR_EXPM1},
        {"sqrt",XTX_EXPR_SQRT}, {"abs",XTX_EXPR_ABS}, {"expit",XTX_EXPR_EXPIT},
        {"maximum",XTX_EXPR_MAXIMUM}
    };
    for (size_t i = 0; i < sizeof ops / sizeof *ops; i++)
        if (!strcmp(name,ops[i].name)) return ops[i].code;
    return 0;
}

static int index_in(double x, int size)
{
    return x >= 0 && x < size && (int)x == x;
}

/* Each instruction refers only to earlier results. Trace backwards from
   the requested outputs, then compact in order, packing only active inputs. */
static void variant(const program *s, int mask)
{
    xtx_recipe *r = s->out;
    xtx_recipe_variant *v = &r->variants[mask];
    int keep[XTX_EXPR_MAX] = {0}, map[XTX_EXPR_MAX];
    for (int i = 0; i < r->outputs; i++)
        if (mask & (1 << i)) keep[s->roots[i]] = 1;
    for (int i = s->nodes - 1; i >= 0; i--) {
        const int *op = s->ops[i];
        if (!keep[i] || op[0] < XTX_EXPR_ADD) continue;
        keep[op[1]] = 1;
        if (op[2] >= 0) keep[op[2]] = 1;
    }
    for (int i = 0; i < s->nodes; i++) {
        if (!keep[i]) continue;
        const int *op = s->ops[i];
        int *dest = v->ops + 3 * v->nodes;
        dest[0] = op[0];
        dest[1] = op[0] < XTX_EXPR_ADD ? op[1] : map[op[1]];
        dest[2] = op[2] < 0 ? -1 : map[op[2]];
        if (op[0] == XTX_EXPR_ETA) v->uses_eta = 1;
        if (op[0] == XTX_EXPR_INPUT) {
            v->slots[v->inputs] = op[1];
            dest[1] = v->inputs++;
        }
        map[i] = v->nodes++;
    }
    v->sum = v->g = v->h = -1;
    int *roots[] = {&v->sum, &v->g, &v->h};
    for (int i = 0; i < r->outputs; i++)
        if (mask & (1 << i)) *roots[r->kinds[i]] = map[s->roots[i]];
}


int xtx_recipe_compile(xtx_recipe *out, const xtx_recipe_source *src, char *error)
{
    if (!error) return 0;
    if (!out || !src || src->nodes < 1 || src->nodes > XTX_EXPR_MAX ||
        src->inputs < 0 || src->inputs > XTX_EXPR_MAX ||
        src->outputs < 1 || src->outputs > 3) {
        strcpy(error,"Expected 1 to 128 row instructions, up to 128 inputs and 1 to 3 outputs");
        return 0;
    }
    memset(out,0,sizeof *out);
    program p = {0};
    p.out = out;
    p.nodes = src->nodes;
    int row[XTX_EXPR_MAX] = {0}, projected = 0;
    for (int j = 0; j < p.nodes; j++) {
        const char *name = src->op[j];
        double a = src->a[j], b = src->b[j];
        int *dest = p.ops[j];
        snprintf(error,256,"Invalid row instruction or operands at step %d",j+1);
        if (!name) return 0;
        dest[1] = dest[2] = -1;
        if (!strcmp(name,"constant")) {
            if (!isfinite(a) || b != -1) return 0;
            if (out->constants + src->inputs >= XTX_EXPR_MAX) {
                strcpy(error,"More than 128 input columns and constants");
                return 0;
            }
            dest[0] = XTX_EXPR_INPUT;
            dest[1] = src->inputs + out->constants;
            out->values[out->constants++] = a;
            continue;
        }
        int op = dest[0] = opcode(name);
        if (op == XTX_EXPR_ETA) {
            if (a != -1 || b != -1) return 0;
            projected = row[j] = 1;
        } else if (op == XTX_EXPR_INPUT) {
            if (!index_in(a,src->inputs) || b != -1) return 0;
            dest[1] = (int)a;
            row[j] = 1;
        } else {
            if (!op || !index_in(a,j)) return 0;
            dest[1] = (int)a;
            row[j] = row[(int)a];
            if (op <= XTX_EXPR_DIV || op == XTX_EXPR_MAXIMUM) {
                if (!index_in(b,j)) return 0;
                dest[2] = (int)b;
                row[j] |= row[(int)b];
            } else if (b != -1) return 0;
        }
    }
    if (!projected) {
        strcpy(error,"Expected a projection of the design onto its coefficient vector");
        return 0;
    }
    out->outputs = src->outputs;
    for (int i = 0; i < out->outputs; i++) {
        const char *label = src->names[i], *kind = src->kinds[i];
        snprintf(error,256,"Invalid name, reduction or operand for output %d",i+1);
        if (!label || !*label || strlen(label) >= XTX_RECIPE_NAME ||
            !kind || !index_in(src->roots[i],p.nodes)) return 0;
        int k = !strcmp(kind,"sum") ? 0 : !strcmp(kind,"transpose") ? 1 :
                !strcmp(kind,"contract") ? 2 : -1;
        if (k < 0) return 0;
        p.roots[i] = (int)src->roots[i];
        if (k != 2 && !row[p.roots[i]]) {
            strcpy(error,"A sum or transpose product must reduce a row vector");
            return 0;
        }
        for (int j = 0; j < i; j++) {
            if (!strcmp(label,out->names[j]) || k == out->kinds[j]) {
                strcpy(error,"Duplicate output name or reduction kind");
                return 0;
            }
        }
        strcpy(out->names[i],label);
        out->kinds[i] = k;
    }
    for (int mask = 1; mask < (1 << out->outputs); mask++) variant(&p,mask);
    error[0] = 0;
    return 1;
}
