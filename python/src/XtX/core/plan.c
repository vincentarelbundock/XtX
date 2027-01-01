/* Compile ordinary primitives and closed estimator functions.
   Inputs have symbolic sizes until a caller binds concrete data. */
#include <string.h>
#include "xtx_core.h"

const char *xtx_plan_name(int table, int k)
{
    static const char *const kinds[] = {
        [XTX_EXPR_ONE] = "unit", [XTX_EXPR_ETA] = "projection", [XTX_EXPR_INPUT] = "input", [XTX_EXPR_QUAD] = "quadratic_form",
        [XTX_EXPR_ADD] = "add", [XTX_EXPR_SUB] = "subtract", [XTX_EXPR_MUL] = "multiply",
        [XTX_EXPR_DIV] = "divide", [XTX_EXPR_NEG] = "negative", [XTX_EXPR_EXP] = "exp",
        [XTX_EXPR_LOG] = "log", [XTX_EXPR_LOG1P] = "log1p", [XTX_EXPR_EXPM1] = "expm1", [XTX_EXPR_SQRT] = "sqrt",
        [XTX_EXPR_ABS] = "absolute", [XTX_EXPR_LT] = "less",
        [XTX_EXPR_EXPIT] = "stable_expit", [XTX_EXPR_MAXIMUM] = "maximum",
        [XTX_OP_COLUMN] = "column", [XTX_OP_PRODUCT] = "product", [XTX_OP_CROSS] = "cross",
        [XTX_OP_QUADRATIC] = "quadratic", [XTX_OP_SUM] = "sum", [XTX_OP_MAP] = "map"
    };
    static const char *const types[] = {
        [XTX_VALUE_DESIGN] = "design", [XTX_VALUE_VECTOR] = "vector", [XTX_VALUE_SCALAR] = "scalar"
    };
#define NAME(t) (k >= 0 && k < (int)(sizeof t / sizeof *t) ? t[k] : NULL)
    return table == 0 ? NAME(kinds) : table == 1 ? NAME(types) : NULL;
#undef NAME
}

typedef struct { int slot, rank, logical; } term;
typedef struct {
    const int *types;
    int recycle, nd, nc, nr, nodes;
    const int *expr[XTX_GRAPH_MAX];
    term memo[XTX_GRAPH_MAX];
    int designs[XTX_EXPR_MAX], columns[XTX_EXPR_MAX];
    int results[XTX_EXPR_MAX][XTX_RESULT_WORDS], ops[XTX_EXPR_MAX][3];
} program;

static int arity(int op)
{
    switch (op) {
    case XTX_OP_COLUMN: case XTX_OP_SUM: case XTX_OP_MAP: return 1;
    case XTX_OP_PRODUCT: case XTX_OP_QUADRATIC: case XTX_OP_CROSS: return 2;
    default: return xtx_row_arity(op);
    }
}

static int slot(int *refs, int *count, int ref)
{
    for (int j = 0; j < *count; j++) if (refs[j] == ref) return j;
    if (*count == XTX_EXPR_MAX) return -1;
    refs[*count] = ref;
    return (*count)++;
}

static int design(const program *p, int ref)
{
    return ref < 0 && p->types[-1-ref] == XTX_VALUE_DESIGN;
}

/* The explicit column operation changes rank without changing the
   instruction. Intern arithmetic in operand order. */
static int emit(program *p, int op, int a, int b, int rank, term *out)
{
    int j;
    for (j = 0; j < p->nodes; j++) {
        const int *old = p->ops[j];
        if (old[0] == op && old[1] == a && old[2] == b) break;
    }
    if (j == XTX_EXPR_MAX) return 0;
    if (j == p->nodes) {
        p->ops[j][0] = op;
        p->ops[j][1] = a;
        p->ops[j][2] = b;
        p->nodes++;
    }
    *out = (term){j,rank,op == XTX_EXPR_LT};
    return 1;
}

static int compile(program *p, int ref, int depth, term *out)
{
    if (ref < 0) {
        if (design(p,ref)) return 0;
        int k = slot(p->columns,&p->nc,ref);
        return k >= 0 && emit(p,XTX_EXPR_INPUT,k,-1,p->types[-1-ref] == XTX_VALUE_VECTOR,out);
    }
    if (p->memo[ref].slot >= 0) {
        *out = p->memo[ref];
        return 1;
    }
    if (depth++ > XTX_EXPR_MAX) return 0;
    const int *e = p->expr[ref];
    int op = e[0];
    if (op == XTX_OP_COLUMN) {
        if (!compile(p,e[1],depth,out) || out->rank != 1) return 0;
        out->rank = 2;
    } else if (op == XTX_OP_PRODUCT || op == XTX_OP_QUADRATIC) {
        if (!design(p,e[1]) || e[2] >= 0 || p->types[-1-e[2]] != XTX_VALUE_VECTOR) return 0;
        int x = slot(p->designs,&p->nd,e[1]), c = slot(p->columns,&p->nc,e[2]);
        if (x < 0 || c < 0 || !emit(p,op == XTX_OP_PRODUCT ? XTX_EXPR_ETA : XTX_EXPR_QUAD,x,c,1,out)) return 0;
    } else {
        int n = xtx_row_arity(op);
        term a, b = {-1,0,0};
        if (!n || !compile(p,e[1],depth,&a) || (n == 2 && !compile(p,e[2],depth,&b))) return 0;
        if (a.logical && (n == 1 || b.logical)) return 0;
        /* A vector and a column can broadcast to an n by n matrix. */
        if (!p->recycle && a.rank && b.rank && a.rank != b.rank) return 0;
        if (!emit(p,op,a.slot,b.slot,a.rank > b.rank ? a.rank : b.rank,out)) return 0;
    }
    p->memo[ref] = *out;
    return 1;
}

/* A right operand can be a vector, a design, or a scaled design. */
static int reduction(program *p, int i)
{
    if (p->nr == XTX_EXPR_MAX) return 0;
    const int *e = p->expr[i];
    int left = -1, right = -1, root = e[1];
    term t;
    if (e[0] == XTX_OP_MAP) left = XTX_ROW_OUTPUT;
    if (e[0] == XTX_OP_CROSS) {
        if (!design(p,e[1])) return 0;
        left = slot(p->designs,&p->nd,e[1]);
        if (left < 0) return 0;
        int y = root = e[2];
        if (y >= 0 && p->expr[y][0] == XTX_EXPR_MUL) {
            const int *m = p->expr[y];
            int a = design(p,m[1]), b = design(p,m[2]);
            if (a && b) return 0;
            if (a || b) {
                y = m[a ? 1 : 2];
                root = m[a ? 2 : 1];
            }
        }
        if (design(p,y)) {
            right = slot(p->designs,&p->nd,y);
            if (right < 0) return 0;
        }
    }
    if (design(p,root)) {
        if (right < 0 || !emit(p,XTX_EXPR_ONE,-1,-1,1,&t)) return 0;
    } else {
        if (!compile(p,root,0,&t) || t.logical) return 0;
        if (left < 0 && !t.rank) return 0;
        if (left >= 0 && right < 0 && t.rank != 1) return 0;
        if (right >= 0 && !p->recycle && t.rank != 2) return 0;
    }
    int result[] = {i,left,right,t.slot};
    memcpy(p->results[p->nr++],result,sizeof result);
    return 1;
}

/* Share only validated, ordered reductions. Distinct source nodes can
   lower to the same axes and instruction (e.g. w * X and X * w). */
static void share_results(program *p, int *slots)
{
    if (slots) for (int i = 0; i < XTX_GRAPH_MAX; i++) slots[i] = -1;
    int kept = 0;
    for (int i = 0; i < p->nr; i++) {
        const int *r = p->results[i];
        int k = 0;
        for (; k < kept; k++) {
            const int *s = p->results[k];
            if (r[1] == s[1] && r[2] == s[2] && r[3] == s[3]) break;
        }
        if (slots) slots[r[0]] = k;
        if (k == kept) {
            if (i != k) memcpy(p->results[k],r,sizeof p->results[k]);
            kept++;
        }
    }
    p->nr = kept;
}

int xtx_plan(int size, const int *graph, int count, const int *types, int recycle, int *out,
             int *slot_by_node)
{
    if (!graph || !out || !types || count < 1 || count > 2*XTX_EXPR_MAX ||
        types[0] != XTX_VALUE_DESIGN || size < 2 || size > 3*XTX_GRAPH_MAX) return 0;
    for (int i = 0; i < count; i++)
        if (types[i] != XTX_VALUE_DESIGN && types[i] != XTX_VALUE_VECTOR && types[i] != XTX_VALUE_SCALAR) return 0;

    program p = {.types=types, .recycle=recycle};
    int pos = 0;
    for (int i = 0; pos < size; i++) {
        int op = graph[pos], n = arity(op);
        if (i == XTX_GRAPH_MAX || !n || size-pos <= n) return 0;
        p.expr[i] = graph+pos;
        p.memo[i].slot = -1;
        for (int j = 1; j <= n; j++)
            if (graph[pos+j] >= i || graph[pos+j] < -count) return 0;
        if ((op == XTX_OP_SUM || op == XTX_OP_CROSS || op == XTX_OP_MAP) && !reduction(&p,i)) return 0;
        pos += 1+n;
    }
    if (!p.nr) return 0;
    share_results(&p,slot_by_node);
    if (!p.nd) p.designs[p.nd++] = -1; /* raw sums still need a row count */
    out[0] = p.nd;
    out[1] = p.nc;
    out[2] = p.nr;
    memcpy(out+3,p.designs,p.nd*sizeof(int));
    memcpy(out+3+p.nd,p.columns,p.nc*sizeof(int));
    pos = 3+p.nd+p.nc;
    memcpy(out+pos,p.results,p.nr*sizeof p.results[0]);
    pos += XTX_RESULT_WORDS*p.nr;
    memcpy(out+pos,p.ops,p.nodes*sizeof p.ops[0]);
    return pos+3*p.nodes;
}

/* Ordinary calls are closed expressions with symbolic extents. Compile
   their graphs once instead of encoding the executor layout in two hosts.
   Outside slots are X, the numerical argument, and optionally Y. */
static const struct {
    const char *name;
    int inputs, length, graph[6];
} primitives[] = {
    {"gram",      1, 3, {XTX_OP_CROSS,-1,-1}},
    {"cross",     3, 3, {XTX_OP_CROSS,-1,-3}},
    {"project",   2, 5, {XTX_OP_PRODUCT,-1,-2, XTX_OP_MAP,0}},
    {"quadratic", 2, 5, {XTX_OP_QUADRATIC,-1,-2, XTX_OP_MAP,0}},
    {"transpose", 2, 3, {XTX_OP_CROSS,-1,-2}},
    {"weighted",  2, 6, {XTX_EXPR_MUL,-1,-2, XTX_OP_CROSS,-1,0}},
    {"mixed",     3, 6, {XTX_EXPR_MUL,-3,-2, XTX_OP_CROSS,-1,0}}
};

const char *xtx_primitive_name(int i)
{
    return i >= 0 && (size_t)i < sizeof primitives / sizeof *primitives ? primitives[i].name : NULL;
}

int xtx_primitive_code(int i, int *out)
{
    if (!xtx_primitive_name(i) || !out) return 0;
    const int args[] = {XTX_VALUE_DESIGN, XTX_VALUE_VECTOR, XTX_VALUE_DESIGN};
    return xtx_plan(primitives[i].length,primitives[i].graph,primitives[i].inputs,args,1,out,NULL);
}
