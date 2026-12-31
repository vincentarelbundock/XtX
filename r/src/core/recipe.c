/* Typed instruction builder shared by the block planner and prepared
   functions. The caller resolves names and design identity. Only the
   builder assigns instruction numbers and packs external input slots. */
#include "xtx_core.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static int emit(xtx_row_builder *builder, int op, int a, int b,
                int type, int ndim, xtx_row_term *out)
{
    xtx_row_program *p = &builder->code;
    /* Row instructions are pure. Share exact ordered operations once
       types and shapes have been checked, without algebraic rewrites.
       Compare external slots before assigning compact input numbers. */
    for (int j = 0; j < p->nodes; j++) {
        const int *old = p->ops + 3*j;
        if (old[0] != op || old[2] != b) continue;
        if ((op == XTX_EXPR_INPUT ? p->slots[old[1]] : old[1]) != a) continue;
        if (builder->terms[j].type == type && builder->terms[j].ndim == ndim) {
            *out = builder->terms[j];
            return 1;
        }
    }
    if (p->nodes == XTX_EXPR_MAX) return 0;
    if (op == XTX_EXPR_ETA) p->uses_eta = 1;
    if (op == XTX_EXPR_INPUT) {
        p->slots[p->inputs] = a;
        a = p->inputs++;
    }
    int j = p->nodes++;
    p->ops[3*j] = op;
    p->ops[3*j+1] = a;
    p->ops[3*j+2] = b;
    *out = builder->terms[j] = (xtx_row_term){j,type,ndim};
    return 1;
}

int xtx_row_load(xtx_row_builder *builder, int op, int slot, int type, int ndim, xtx_row_term *out)
{
    if (op != XTX_EXPR_ETA && op != XTX_EXPR_INPUT) return 0;
    return emit(builder,op,op == XTX_EXPR_ETA ? -1 : slot,-1,type,ndim,out);
}

int xtx_row_apply(xtx_row_builder *builder, int mode, int op,
                  xtx_row_term a, xtx_row_term b, xtx_row_term *out)
{
    int n = xtx_row_arity(op);
    if (!n || a.step < 0 || a.step >= builder->code.nodes ||
        (n == 2 && (b.step < 0 || b.step >= builder->code.nodes))) return 0;
    /* Prepared inputs are doubles. Blocks must leave scalar-only
       arithmetic, integer overflow and NumPy outer broadcasts to the host. */
    if (mode == XTX_ROWS_PREPARED) {
        /* A comparison supplies a numeric mask. Logical-only arithmetic
           has different semantics in NumPy and R. */
        if (a.type == XTX_VALUE_LOGICAL && (n == 1 || b.type == XTX_VALUE_LOGICAL)) return 0;
    } else {
        if (n == 1 && (!a.ndim || a.type != XTX_VALUE_DOUBLE)) return 0;
        if (n == 2 && ((!a.ndim && !b.ndim) ||
            (mode == XTX_ROWS_NUMPY && a.ndim && b.ndim && a.ndim != b.ndim) ||
            (a.type != XTX_VALUE_DOUBLE && b.type != XTX_VALUE_DOUBLE))) return 0;
    }
    int ndim = n == 2 && b.ndim > a.ndim ? b.ndim : a.ndim;
    int type = op == XTX_EXPR_LT ? XTX_VALUE_LOGICAL : XTX_VALUE_DOUBLE;
    return emit(builder,op,a.step,n == 2 ? b.step : -1,type,ndim,out);
}

static int opcode(const char *name)
{
    static const struct { const char *name; int code; } ops[] = {
        {"project",XTX_EXPR_ETA}, {"column",XTX_EXPR_INPUT},
        {"add",XTX_EXPR_ADD}, {"sub",XTX_EXPR_SUB}, {"mul",XTX_EXPR_MUL},
        {"div",XTX_EXPR_DIV}, {"neg",XTX_EXPR_NEG}, {"exp",XTX_EXPR_EXP},
        {"log",XTX_EXPR_LOG}, {"log1p",XTX_EXPR_LOG1P}, {"expm1",XTX_EXPR_EXPM1},
        {"sqrt",XTX_EXPR_SQRT}, {"abs",XTX_EXPR_ABS}, {"expit",XTX_EXPR_EXPIT},
        {"maximum",XTX_EXPR_MAXIMUM}, {"lt",XTX_EXPR_LT}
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
static void variant(const xtx_row_program *s, const int *roots, xtx_recipe *r, int mask)
{
    xtx_row_program *v = &r->variants[mask];
    int keep[XTX_EXPR_MAX] = {0}, map[XTX_EXPR_MAX];
    for (int i = 0; i < r->outputs; i++)
        if (mask & (1 << i)) keep[roots[i]] = 1;
    for (int i = s->nodes - 1; i >= 0; i--) {
        const int *op = s->ops + 3*i;
        if (!keep[i] || op[0] < XTX_EXPR_ADD) continue;
        keep[op[1]] = 1;
        if (op[2] >= 0) keep[op[2]] = 1;
    }
    for (int i = 0; i < s->nodes; i++) {
        if (!keep[i]) continue;
        const int *op = s->ops + 3*i;
        int *dest = v->ops + 3 * v->nodes;
        dest[0] = op[0];
        dest[1] = op[0] < XTX_EXPR_ADD ? op[1] : map[op[1]];
        dest[2] = op[2] < 0 ? -1 : map[op[2]];
        if (op[0] == XTX_EXPR_ETA) v->uses_eta = 1;
        if (op[0] == XTX_EXPR_INPUT) {
            v->slots[v->inputs] = s->slots[op[1]];
            dest[1] = v->inputs++;
        }
        map[i] = v->nodes++;
    }
    v->sum = v->g = v->h = -1;
    int *selected[] = {&v->sum, &v->g, &v->h};
    for (int i = 0; i < r->outputs; i++)
        if (mask & (1 << i)) *selected[r->kinds[i]] = map[roots[i]];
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
    xtx_row_builder builder = {0};
    xtx_row_term terms[XTX_EXPR_MAX];
    for (int j = 0; j < src->nodes; j++) {
        const char *name = src->op[j];
        double a = src->a[j], b = src->b[j];
        snprintf(error,256,"Invalid row instruction or operands at step %d",j+1);
        if (!name) return 0;
        int op = opcode(name);
        if (!strcmp(name,"constant")) {
            if (!isfinite(a) || b != -1) return 0;
            /* Identical finite literals may share a slot. Preserve -0. */
            int k = 0;
            while (k < out->constants && memcmp(&a,out->values+k,sizeof a)) k++;
            int slot = src->inputs + k;
            if (slot >= XTX_EXPR_MAX) {
                strcpy(error,"More than 128 input columns and constants");
                return 0;
            }
            if (k == out->constants) out->values[out->constants++] = a;
            if (!xtx_row_load(&builder,XTX_EXPR_INPUT,slot,XTX_VALUE_DOUBLE,0,&terms[j])) return 0;
        } else if (op == XTX_EXPR_ETA || op == XTX_EXPR_INPUT) {
            if (b != -1 || (op == XTX_EXPR_ETA ? a != -1 : !index_in(a,src->inputs))) return 0;
            if (!xtx_row_load(&builder,op,(int)a,XTX_VALUE_DOUBLE,1,&terms[j])) return 0;
        } else {
            int binary = xtx_row_arity(op) == 2;
            if (!op || !index_in(a,j) || (binary ? !index_in(b,j) : b != -1)) return 0;
            xtx_row_term rhs = binary ? terms[(int)b] : (xtx_row_term){-1,0,0};
            if (!xtx_row_apply(&builder,XTX_ROWS_PREPARED,op,terms[(int)a],rhs,&terms[j])) return 0;
        }
    }
    if (!builder.code.uses_eta) {
        strcpy(error,"Expected a projection of the design onto its coefficient vector");
        return 0;
    }
    int roots[3];
    out->outputs = src->outputs;
    for (int i = 0; i < out->outputs; i++) {
        const char *label = src->names[i], *kind = src->kinds[i];
        snprintf(error,256,"Invalid name, reduction or operand for output %d",i+1);
        if (!label || !*label || strlen(label) >= XTX_RECIPE_NAME ||
            !kind || !index_in(src->roots[i],src->nodes)) return 0;
        int k = !strcmp(kind,"sum") ? 0 : !strcmp(kind,"transpose") ? 1 :
                !strcmp(kind,"contract") ? 2 : -1;
        if (k < 0) return 0;
        xtx_row_term root = terms[(int)src->roots[i]];
        if (root.type == XTX_VALUE_LOGICAL) {
            strcpy(error,"Use a comparison as a numeric mask before reduction");
            return 0;
        }
        roots[i] = root.step;
        if (k != 2 && !root.ndim) {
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
    for (int mask = 1; mask < (1 << out->outputs); mask++) variant(&builder.code,roots,out,mask);
    error[0] = 0;
    return 1;
}
