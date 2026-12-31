/* A block or a prepared function. The host describes its operations with
   numbers. The plan says what to run, in what order and in which pass over the rows, so that R and Python make
   the same choices. Nothing here reads data. */
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "xtx_core.h"

#define NONE XTX_PLAN_NONE

const char *xtx_plan_name(int table, int k)
{
    static const char *const kinds[] = {
        [XTX_OP_HOST] = "host", [XTX_EXPR_ADD] = "add", [XTX_EXPR_SUB] = "subtract", [XTX_EXPR_MUL] = "multiply",
        [XTX_EXPR_DIV] = "divide", [XTX_EXPR_POW] = "power", [XTX_EXPR_NEG] = "negative", [XTX_EXPR_EXP] = "exp",
        [XTX_EXPR_LOG] = "log", [XTX_EXPR_LOG1P] = "log1p", [XTX_EXPR_EXPM1] = "expm1", [XTX_EXPR_SQRT] = "sqrt",
        [XTX_EXPR_ABS] = "absolute", [XTX_EXPR_PLOGIS] = "expit", [XTX_EXPR_SIGN] = "sign", [XTX_EXPR_LT] = "less",
        [XTX_EXPR_EXPIT] = "stable_expit", [XTX_EXPR_MAXIMUM] = "maximum",
        [XTX_OP_SAME] = "same", [XTX_OP_COLUMN] = "column", [XTX_OP_TRANSPOSE] = "transpose",
        [XTX_OP_INVERSE] = "inverse", [XTX_OP_PRODUCT] = "product", [XTX_OP_CROSS] = "cross", [XTX_OP_GRAM] = "gram",
        [XTX_OP_GRAM_DIAGONAL] = "gram_diagonal", [XTX_OP_QUADRATIC] = "quadratic", [XTX_OP_SUM] = "sum",
        [XTX_OP_MEAN] = "mean", [XTX_OP_LOOKUP] = "lookup", [XTX_OP_SWEEP] = "sweep", [XTX_OP_VARYING] = "varying",
        [XTX_OP_GROUP_COUNT] = "group_count", [XTX_OP_ROW_COUNT] = "row_count"};
    static const char *const types[] = {
        [XTX_VALUE_OTHER] = "other", [XTX_VALUE_DOUBLE] = "double", [XTX_VALUE_INTEGER] = "integer",
        [XTX_VALUE_LOGICAL] = "logical", [XTX_VALUE_DENSE] = "dense", [XTX_VALUE_DESIGN] = "design",
        [XTX_VALUE_COMBINED] = "combined", [XTX_VALUE_SCALED] = "scaled"};
    static const char *const steps[] = {
        [XTX_STEP_AGAIN] = "again", [XTX_STEP_CONSTANT] = "constant", [XTX_STEP_COUNTS] = "counts",
        [XTX_STEP_ROWS] = "rows", [XTX_STEP_GRAM] = "gram", [XTX_STEP_PREDICT] = "predict", [XTX_STEP_CALL] = "call",
        [XTX_STEP_SCORES] = "scores", [XTX_STEP_TOGETHER] = "together", [XTX_STEP_COPY] = "copy",
        [XTX_STEP_DROP] = "drop", [XTX_STEP_COLLECT] = "collect"};
#define NAME(t) (k >= 0 && k < (int) (sizeof t / sizeof *t) ? t[k] : NULL)
    return table == 0 ? NAME(kinds) : table == 1 ? NAME(types) : table == 2 ? NAME(steps) : NULL;
#undef NAME
}

typedef struct { int *x, n, cap, bad; } ints;

typedef struct {
    int n, recycle, max;         /* max: the last stage */
    const int *graph, *state;
    const xtx_value *outside, *value;
    int *stage, *at;
    int *copy;                   /* the operation that has the same matrix, or -1 */
    int *use;                    /* how many operations to run read each one */
    int *hold;                   /* and the next plan */
    int *over;                   /* it needs nothing more: it has its value, or another step gives it */
    int *partner;                /* X b and diag(X V X') of one design */
    int *late, *work, *mark, *memo;
    int marks;
    ints out;
} plan;

/* ---- Reading the graph ---- */

static int kind(const plan *P, int i) { return P->graph[P->at[i]]; }
static int arity(const plan *P, int i) { return P->graph[P->at[i] + 2]; }
static int input(const plan *P, int i, int j) { return P->graph[P->at[i] + 3 + j]; }

/* Check the same record boundaries and dependency order for both
   front ends before following any reference. */
static int read_graph(plan *P, int size, int outside, int limit)
{
    const int *graph = P->graph;
    int pos = 0;
    for (int i = 0; pos < size; i++) {
        if (i >= limit || size - pos < 3 || graph[pos+1] < 0 || graph[pos+1] > 1 ||
            graph[pos+2] < 0 || graph[pos+2] > size - pos - 3) return 0;
        P->at[i] = pos;
        for (int j = 0; j < graph[pos+2]; j++)
            if (graph[pos+3+j] >= i || graph[pos+3+j] < -outside) return 0;
        pos += 3 + graph[pos+2];
        P->n = i+1;
    }
    return 1;
}

/* Does it sum over the rows? The host says so of an operation that only it knows. */
static int reduces(const plan *P, int i)
{
    switch (kind(P, i)) {
    case XTX_OP_CROSS: case XTX_OP_GRAM: case XTX_OP_GRAM_DIAGONAL: case XTX_OP_SUM: case XTX_OP_MEAN: return 1;
    case XTX_OP_PRODUCT:
        if (arity(P, i) && input(P, i, 0) >= 0 && kind(P, input(P, i, 0)) == XTX_OP_TRANSPOSE) return 1;
    }
    return P->graph[P->at[i] + 1];
}

static int has(const plan *P, int i, int flag) { return P->state[i] & flag; }
static int pending(const plan *P, int i) { return P->stage[i] >= 0 && !P->over[i]; }

/* What the host said of a value: NULL for an operation that has not run. */
static const xtx_value *known(const plan *P, int i)
{
    if (i == NONE) return NULL;
    if (i < 0) return &P->outside[-1 - i];
    return has(P, i, XTX_OP_DONE) ? &P->value[i] : NULL;
}

static int type_of(const plan *P, int i)
{
    const xtx_value *v = known(P, i);
    return v ? v->type : XTX_VALUE_OTHER;
}

static int is_design(int type) { return type == XTX_VALUE_DENSE || type == XTX_VALUE_DESIGN; }
static int is_local(int type) { return is_design(type) || type == XTX_VALUE_COMBINED; }
static int is_number(int type) { return type == XTX_VALUE_DOUBLE || type == XTX_VALUE_INTEGER; }

/* Can the operands of i stand for its value? Not when it has a value from an earlier request: the caller owns that
   one and may have changed it. */
static int readable(const plan *P, int i)
{
    return i >= 0 && (!has(P, i, XTX_OP_DONE) || has(P, i, XTX_OP_FRESH));
}

/* Follow the operations that return their input. */
static int same(const plan *P, int i)
{
    while (readable(P, i) && kind(P, i) == XTX_OP_SAME && arity(P, i) == 1) i = input(P, i, 0);
    return i;
}

/* A design x = diag(w) d: d, its weights or NONE, and the operation that scales it or NONE. */
static int split(const plan *P, int x, int *w, int *by)
{
    x = same(P, x);
    *w = *by = NONE;
    if (x < 0) {
        const xtx_value *v = known(P, x);
        if (!v || v->type != XTX_VALUE_SCALED) return x;
        *w = v->scale;
        return v->design;
    }
    if (!readable(P, x) || kind(P, x) != XTX_EXPR_MUL || arity(P, x) != 2) return x;
    int a = same(P, input(P, x, 0)), b = same(P, input(P, x, 1));
    int left = a < 0 && is_local(type_of(P, a)), right = b < 0 && is_local(type_of(P, b));
    if (left == right) return x; /* exactly one operand must be an outside design */
    *w = left ? b : a;
    *by = x;
    return left ? a : b;
}

/* The operands of a product X'Y, in the forms cross(X, Y), t(X) %*% Y and cross(X) (then y = x). */
static int crossed(const plan *P, int i, int *x, int *y, int *w)
{
    int k = kind(P, i), n = arity(P, i);
    *w = NONE;
    if (k == XTX_OP_GRAM && (n == 1 || n == 2)) {
        *x = *y = same(P, input(P, i, 0));
        if (n == 2) *w = same(P, input(P, i, 1));
        return 1;
    }
    if (n != 2 || (k != XTX_OP_CROSS && k != XTX_OP_PRODUCT)) return 0;
    *x = input(P, i, 0);
    *y = same(P, input(P, i, 1));
    if (k == XTX_OP_PRODUCT) {
        if (*x < 0 || !readable(P, *x) || kind(P, *x) != XTX_OP_TRANSPOSE || arity(P, *x) != 1) return 0;
        *x = input(P, *x, 0);
    }
    *x = same(P, *x);
    return 1;
}

/* X' diag(w) X of a design in memory, however it is written. by: the operation that scales X, or NONE. */
static int gram(const plan *P, int i, int *d, int *w, int *by)
{
    int x, y, wx, wy, by2;
    if (kind(P, i) == XTX_OP_GRAM_DIAGONAL && (arity(P, i) == 1 || arity(P, i) == 2)) {
        *d = same(P, input(P, i, 0));
        *w = arity(P, i) == 2 ? same(P, input(P, i, 1)) : NONE;
        *by = NONE;
        return is_local(type_of(P, *d));
    }
    if (!crossed(P, i, &x, &y, w)) return 0;
    if (*w != NONE) {
        *d = x;
        *by = NONE;
        return is_local(type_of(P, x));
    }
    *d = split(P, x, &wx, by);
    if (!is_local(type_of(P, *d)) || split(P, y, &wy, &by2) != *d || (wx != NONE && wy != NONE)) return 0;
    *w = wx == NONE ? wy : wx;
    if (*by == NONE) *by = by2;
    return 1;
}

/* X' diag(w) Y with Y not a design: the operand of the product, and w from a scaled X. */
static int response(const plan *P, int i, int *d, int *w, int *y)
{
    int x, by;
    if (kind(P, i) == XTX_OP_GRAM || !crossed(P, i, &x, y, w)) return 0;
    *d = split(P, x, w, &by);
    if (!is_local(type_of(P, *d))) return 0;
    int scale;
    return !is_local(type_of(P, split(P, *y, &scale, &by)));
}

/* ---- Writing the plan ---- */

static void put(ints *a, int x)
{
    if (a->bad) return;
    if (a->n == a->cap) {
        if (a->cap > INT_MAX / 2 || (size_t) a->cap > SIZE_MAX / sizeof(int) / 2) { a->bad = 1; return; }
        int cap = a->cap ? 2 * a->cap : 256;
        int *y = realloc(a->x, (size_t) cap * sizeof(int));
        if (!y) { a->bad = 1; return; }
        a->x = y;
        a->cap = cap;
    }
    a->x[a->n++] = x;
}

/* A step is its length, its kind and its numbers. */
static int begin(plan *P, int step) { int at = P->out.n; put(&P->out, 0); put(&P->out, step); return at; }
static void end(plan *P, int at)
{
    if (P->out.bad) return;
    if (P->out.n - at == 2) P->out.n = at; /* (nothing to do) */
    else P->out.x[at] = P->out.n - at - 1;
}
static void step(plan *P, int which, int a, int b)
{
    int at = begin(P, which);
    put(&P->out, a);
    if (b != NONE) put(&P->out, b);
    end(P, at);
}

/* Operation i has run: values that nothing else reads can go. */
static void finish(plan *P, int i)
{
    P->over[i] = 1;
    int at = begin(P, XTX_STEP_DROP);
    for (int j = 0; j < (P->copy[i] >= 0 ? 1 : arity(P, i)); j++) {
        int k = P->copy[i] >= 0 ? P->copy[i] : input(P, i, j);
        if (k >= 0 && !--P->use[k] && !has(P, k, XTX_OP_REQUESTED)) put(&P->out, k);
    }
    end(P, at);
}

/* Count the readers of each operation, among those that must still run. */
static void count_uses(plan *P)
{
    memcpy(P->use, P->hold, (size_t) P->n * sizeof(int));
    for (int i = P->n - 1; i >= 0; i--) {
        if (!pending(P, i)) continue;
        if (!P->use[i] && !has(P, i, XTX_OP_REQUESTED)) { P->over[i] = 1; continue; }
        if (P->copy[i] >= 0) { P->use[P->copy[i]]++; continue; }
        for (int j = 0; j < arity(P, i); j++) if (input(P, i, j) >= 0) P->use[input(P, i, j)]++;
    }
}

static void hold(plan *P, int i) { P->hold[i]++; P->use[i]++; }

/* Drop the values that only the passes planned above read. */
static void sweep(plan *P)
{
    int at = begin(P, XTX_STEP_DROP);
    for (int i = 0; i < P->n; i++)
        if (has(P, i, XTX_OP_DONE) && has(P, i, XTX_OP_FRESH) && !has(P, i, XTX_OP_REQUESTED) && !P->use[i]) put(&P->out, i);
    end(P, at);
}

/* ---- One pass over the rows: X' diag(h) X, X' g and a sum of row expressions ---- */

typedef struct { int step, type, ndim; } xtx_row_term;
typedef struct {
    xtx_row_program code;
    xtx_row_term terms[XTX_EXPR_MAX];
} xtx_row_builder;
enum { XTX_ROWS_PREPARED, XTX_ROWS_R, XTX_ROWS_NUMPY };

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

static int xtx_row_load(xtx_row_builder *builder, int op, int slot, int type, int ndim, xtx_row_term *out)
{
    if (op != XTX_EXPR_ETA && op != XTX_EXPR_INPUT) return 0;
    return emit(builder,op,op == XTX_EXPR_ETA ? -1 : slot,-1,type,ndim,out);
}

static int xtx_row_apply(xtx_row_builder *builder, int mode, int op,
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

typedef xtx_row_term term;
typedef struct {
    plan *P;
    xtx_len n, k;
    int design, coef, mark, by, ndim, logical;
    const int *slots;  /* fixed input layout, or NULL for an open block */
    xtx_row_builder builder;
} program;

/* A vector of n numbers, or a matrix with one column. */
static int is_column(const xtx_value *v, xtx_len n)
{
    return v && v->rows == n && (v->ndim == 1 || (v->ndim == 2 && v->cols == 1));
}

/* The instructions of a row expression. Zero when a program cannot give what the host gives. */
static int compile(program *A, int i, int depth, term *out)
{
    plan *P = A->P;
    const xtx_value *v = known(P, i);
    if (v) {
        if (A->n < 0 && v->ndim) A->n = v->rows;
        if ((!is_number(v->type) && v->type != XTX_VALUE_LOGICAL) || (v->ndim && !is_column(v, A->n))) return 0;
        if (A->slots && i >= -2) return 0;
        int slot = A->slots ? A->slots[-3-i] : i;
        return xtx_row_load(&A->builder, XTX_EXPR_INPUT, slot, v->type, v->ndim, out);
    }
    if (P->mark[i] == A->mark) {
        int s = P->memo[i] / 3;
        *out = A->builder.terms[s];
        out->ndim = P->memo[i] % 3;
        return 1;
    }
    int op = kind(P, i), n = arity(P, i);
    if (depth++ > XTX_EXPR_MAX || !pending(P, i) || P->copy[i] >= 0 || P->stage[i] != 0) return 0;
    if (op == XTX_OP_SAME && n == 1) {
        if (!compile(A, input(P, i, 0), depth, out)) return 0;
    } else if (op == XTX_OP_COLUMN && n == 1) {
        if (!compile(A, input(P, i, 0), depth, out) || out->ndim != 1) return 0;
        out->ndim = 2;
    } else if (op == XTX_OP_PRODUCT && n == 2) {
        int d = same(P, input(P, i, 0));
        /* In a scalar-only request the projection identifies the design. */
        if (A->design == NONE) {
            const xtx_value *X = known(P,d);
            if (!X || !is_design(X->type) || (A->n >= 0 && A->n != X->rows)) return 0;
            A->design = d;
            A->n = X->rows;
            A->k = X->cols;
        }
        if (d != A->design) return 0;
        int c = same(P, input(P, i, 1));
        const xtx_value *u = known(P, c);
        if (!is_column(u, A->k) || !is_number(u->type) || (A->coef != NONE && A->coef != c)) return 0;
        A->coef = c;
        if (!xtx_row_load(&A->builder, XTX_EXPR_ETA, -1, XTX_VALUE_DOUBLE, u->ndim, out)) return 0;
    } else if (n && n == xtx_row_arity(op)) {
        term a, b = {-1,0,0};
        int mode = A->slots ? XTX_ROWS_PREPARED : P->recycle ? XTX_ROWS_R : XTX_ROWS_NUMPY;
        if (!compile(A, input(P, i, 0), depth, &a) ||
            (n == 2 && !compile(A, input(P, i, 1), depth, &b)) ||
            !xtx_row_apply(&A->builder, mode, op, a, b, out)) return 0;
    } else return 0;
    P->memo[i] = 3 * out->step + out->ndim;
    P->mark[i] = A->mark;
    return 1;
}

/* The first sum that needs what the program computes, or -1. */
static int related(plan *P, int mark)
{
    int *reach = P->work;
    for (int i = 0; i < P->n; i++) {
        int found = P->mark[i] == mark;
        if (pending(P, i)) for (int j = 0; j < arity(P, i) && !found; j++)
            found = input(P, i, j) >= 0 && reach[input(P, i, j)];
        reach[i] = found;
        if (found && pending(P, i) && P->copy[i] < 0 && P->stage[i] == 1 && !has(P, i, XTX_OP_DECLINED) &&
            kind(P, i) == XTX_OP_SUM && arity(P, i) == 1) return i;
    }
    return -1;
}

/* Both kinds of request supply reduction node IDs, -1 for absent
   results. Walk in a fixed order regardless of the caller's labels.
   An open block may also have a sum that shares the selected products. */
static int compile_rows(program *A, int gram_id, int cross_id, int *sum_id)
{
    plan *P = A->P;
    int d = A->design, w, y = NONE, dg, wg = NONE;
    A->by = NONE;
    if (cross_id >= 0 && (!response(P,cross_id,&d,&w,&y) || w != NONE)) return 0;
    if (gram_id >= 0) {
        if (!gram(P,gram_id,&dg,&wg,&A->by) || wg == NONE || (d != NONE && d != dg)) return 0;
        d = dg;
    }
    A->design = d;
    if (d != NONE) {
        const xtx_value *X = known(P,d);
        if (!X || !is_design(X->type)) return 0;
        A->n = X->rows;
        A->k = X->cols;
    }
    term h = {-1,0,0}, g = {-1,0,0}, s = {-1,0,0};
    if (gram_id >= 0 && (!compile(A,wg,0,&h) || (!A->slots && !h.ndim) ||
                         (A->by != NONE && !is_number(h.type)))) return 0;
    if (cross_id >= 0 && (!compile(A,y,0,&g) || !g.ndim || !is_number(g.type))) return 0;
    xtx_row_program *code = &A->builder.code;
    if (!A->slots && *sum_id < 0) {
        /* Leave a single product of raw inputs to ordinary algebra. */
        if ((gram_id < 0 || cross_id < 0) && code->nodes == code->inputs) return 0;
        *sum_id = related(P,A->mark);
    }
    if (*sum_id >= 0 && (!compile(A,input(P,*sum_id,0),0,&s) || !s.ndim || s.type == XTX_VALUE_INTEGER))
        return 0;
    code->g = g.step;
    code->h = h.step;
    code->sum = s.step;
    A->ndim = g.ndim;
    A->logical = s.type == XTX_VALUE_LOGICAL;
    return A->design != NONE;
}

/* One wire format for a row step, regardless of where its graph originated. */
static void write_rows(program *A, int a, int b, int sum)
{
    plan *P = A->P;
    const xtx_row_program *code = &A->builder.code;
    int at = begin(P, XTX_STEP_ROWS);
    int head[] = {a, b, sum, A->design, A->coef, code->g, code->h, code->sum,
                  A->ndim, A->logical, code->inputs};
    for (size_t j = 0; j < sizeof head / sizeof *head; j++) put(&P->out, head[j]);
    for (int j = 0; j < code->inputs; j++) put(&P->out, code->slots[j]);
    for (int j = 0; j < 3 * code->nodes; j++) put(&P->out, code->ops[j]);
    end(P, at);
}

/* Prepared functions have a closed input layout and explicit outputs.
   A block discovers these while scheduling. Both use compile() above,
   including memoization, shape checks and operand numbering. */
int *xtx_plan_function(int size, const int *graph, int columns, int literals,
                       const double *values, int *size_out, char *error)
{
    enum { LIMIT = XTX_EXPR_MAX + 3 };
    if (!error) return NULL;
    strcpy(error,"Invalid row graph or input count");
    if (!graph || !size_out || size <= 0 || columns < 0 || columns > XTX_EXPR_MAX ||
        literals < 0 || literals > XTX_EXPR_MAX - columns || (literals && !values)) return NULL;
    int at[LIMIT], copy[LIMIT], mark[LIMIT] = {0}, memo[LIMIT], zero[LIMIT] = {0};
    int slots[XTX_EXPR_MAX];
    /* Dimensions are symbolic until binding. Only rank matters here. */
    xtx_value outside[XTX_EXPR_MAX+2] = {{XTX_VALUE_DESIGN,2,0,0,0,0},
                                        {XTX_VALUE_DOUBLE,1,0,1,0,0}};
    plan P = {.graph=graph, .at=at, .outside=outside, .state=zero, .stage=zero,
              .over=zero, .copy=copy, .mark=mark, .memo=memo};
    if (!read_graph(&P,size,2+columns+literals,LIMIT)) return NULL;
    for (int i = 0; i < columns + literals; i++) {
        int slot = i;
        if (i >= columns) {
            const double *x = values + (i-columns);
            if (!isfinite(*x)) return NULL;
            /* Share equal literals while keeping negative zero distinct. */
            slot = columns;
            while (slot < i && memcmp(x,values+(slot-columns),sizeof *x)) slot++;
        }
        slots[i] = -3-slot;
        outside[i+2] = (xtx_value){XTX_VALUE_DOUBLE,i < columns,0,1,0,0};
    }

    int outputs[3] = {-1,-1,-1};
    program A = {.P=&P, .design=-1, .coef=-2, .slots=slots, .mark=1};
    /* Check every assignment, even when it feeds no selected output. */
    strcpy(error,"Invalid row expression or operands");
    for (int i = 0; i < P.n; i++) {
        copy[i] = -1;
        int k = kind(&P,i), n = arity(&P,i);
        term result;
        if (k != XTX_OP_SUM && k != XTX_OP_CROSS && k != XTX_OP_GRAM) {
            if (!compile(&A,i,0,&result)) return NULL;
            continue;
        }
        if (k == XTX_OP_SUM ? n != 1 : n != 2 || input(&P,i,0) != -1) return NULL;
        if (!compile(&A,input(&P,i,n-1),0,&result)) return NULL;
        if (result.type == XTX_VALUE_LOGICAL) {
            strcpy(error,"Use a comparison as a numeric mask before reduction");
            return NULL;
        }
        if (k != XTX_OP_GRAM && !result.ndim) {
            strcpy(error,"A sum or transpose product must reduce a row vector");
            return NULL;
        }
        int j = k == XTX_OP_GRAM ? 0 : k == XTX_OP_CROSS ? 1 : 2;
        if (outputs[j] >= 0) {
            strcpy(error,"Duplicate reduction kind");
            return NULL;
        }
        outputs[j] = i;
    }
    if (outputs[0] < 0 && outputs[1] < 0 && outputs[2] < 0) return NULL;
    program request = {.P=&P, .design=-1, .coef=-2, .slots=slots, .mark=2};
    if (!compile_rows(&request,outputs[0],outputs[1],&outputs[2])) return NULL;
    put(&P.out,0);
    write_rows(&request,outputs[0],outputs[1],outputs[2]);
    if (P.out.bad) {
        free(P.out.x);
        strcpy(error,"Cannot allocate row plan");
        return NULL;
    }
    *size_out = P.out.n;
    return P.out.x;
}

/* A block must also account for readers outside this pass. */
static int row_program(plan *P, int a, int b, int sum)
{
    program A = {.P=P, .n=-1, .design=NONE, .coef=NONE, .mark=++P->marks};
    if (!compile_rows(&A,a,b,&sum)) return 0;
    int by = A.by;
    int n = P->n;
    /* What a program computes is not kept: nothing else may need it. (compile() did not meet diag(w) X, so that one is
       marked only here.) */
    if (by != NONE && pending(P, by)) P->mark[by] = A.mark;
    for (int i = 0; i < n; i++) if (P->mark[i] == A.mark) {
        int uses = P->use[i];
        if (has(P, i, XTX_OP_REQUESTED)) return 0;
        for (int k = i + 1; k < n && uses; k++)
            if ((P->mark[k] == A.mark || k == a || k == b || k == sum) && P->copy[k] < 0)
                for (int j = 0; j < arity(P, k); j++) uses -= input(P, k, j) == i;
        if (uses) return 0;
    }
    write_rows(&A,a,b,sum);
    if (a >= 0) P->over[a] = 1;
    if (sum >= 0) P->over[sum] = 1;
    if (b >= 0) P->over[b] = 1;
    count_uses(P);
    return 1;
}

static int product_to_plan(const plan *P, int i)
{
    return pending(P, i) && P->stage[i] == 1 && P->copy[i] < 0 && !has(P, i, XTX_OP_DECLINED);
}

static void plan_row_programs(plan *P)
{
    /* Prefer sharing products. Remaining single reductions may still
       avoid materializing the predictor and intermediate columns. */
    for (int a = 0; a < P->n; a++) {
        int d, w, by;
        if (!product_to_plan(P, a) || kind(P, a) == XTX_OP_GRAM_DIAGONAL || !gram(P, a, &d, &w, &by) ||
            w == NONE || !is_design(type_of(P, d))) continue;
        for (int b = 0; b < P->n; b++)
            if (product_to_plan(P,b) && b != a && row_program(P,a,b,-1)) break;
        if (pending(P,a)) row_program(P,a,-1,-1);
    }
    for (int b = 0; b < P->n; b++) if (product_to_plan(P,b)) row_program(P,-1,b,-1);
    for (int s = 0; s < P->n; s++)
        if (product_to_plan(P,s) && kind(P,s) == XTX_OP_SUM && arity(P,s) == 1)
            row_program(P,-1,-1,s);
}

/* ---- X' diag(w) X with X' diag(w) Y, from shared moments ---- */

/* The right hand side Y of X' diag(w) Y: `y` alone when the product has the weights already, or the other factor
   of diag(w) Y. NONE when the weights differ, or when w * Y is not a product of doubles: it can overflow (int8).
   A product that is computed is split only when Y is at hand: to compute Y again could go on forever. */
static int unweighted(const plan *P, int y, int w, int have)
{
    if (have != NONE || w == NONE) return have == w ? y : NONE;
    if (!readable(P, y) || kind(P, y) != XTX_EXPR_MUL || arity(P, y) != 2) return NONE;
    for (int j = 0; j < 2; j++) {
        int a = same(P, input(P, y, j)), b = same(P, input(P, y, 1 - j)), column = 0;
        if (a >= 0 && readable(P, a) && kind(P, a) == XTX_OP_COLUMN) {
            column = 1;
            a = same(P, input(P, a, 0));
        }
        const xtx_value *v = known(P, b), *u = known(P, w);
        if (a != w) continue;
        if (known(P, y) && !(v && u)) return NONE;
        /* (NumPy multiplies the columns of a matrix by a vector) */
        if (v && u) {
            if (v->type != XTX_VALUE_DOUBLE && u->type != XTX_VALUE_DOUBLE) return NONE;
            /* (nor does R multiply a column by a matrix) */
            if (P->recycle ? v->ndim == 2 && u->ndim == 2 && v->cols != u->cols
                           : column ? v->ndim != 2 || u->ndim != 1 : v->ndim != u->ndim) return NONE;
        }
        return b;
    }
    return NONE;
}

/* Y' diag(w) Y */
static int response_gram(const plan *P, int i, int y, int w)
{
    int a, b, v;
    if (!crossed(P, i, &a, &b, &v)) return 0;
    if (a != y) return 0;
    if (b == y) {
        const xtx_value *u = known(P, y);
        return v == NONE && w == NONE && u && (P->recycle || u->type == XTX_VALUE_DOUBLE);
    }
    return v == NONE && w != NONE && unweighted(P, b, w, NONE) == y;
}

/* Returns 1 when a pair needs values of this stage that are not there yet. */
static int plan_pairs(plan *P)
{
    int wait = 0, n = P->n;
    for (int weighted = 1; weighted >= 0; weighted--) for (int a = 0; a < n; a++) {
        int d, w, by;
        if (!product_to_plan(P, a) || kind(P, a) == XTX_OP_GRAM_DIAGONAL || !gram(P, a, &d, &w, &by) ||
            (w != NONE) != weighted || type_of(P, d) != XTX_VALUE_DESIGN) continue;
        const xtx_value *X = known(P, d), *v = known(P, w);
        if (X->cols < 1 || X->cols >= INT_MAX) continue;
        if (v && (!is_column(v, X->rows) || (!is_number(v->type) && v->type != XTX_VALUE_LOGICAL))) continue;
        int *found = P->work, k = 0, later = 0;
        xtx_len width = 0;
        for (int b = 0; b < n; b++) {
            int d2, have, y;
            if (!product_to_plan(P, b) || !response(P, b, &d2, &have, &y) || d2 != d) continue;
            y = unweighted(P, y, w, have);
            if (y == NONE) continue;
            const xtx_value *u = known(P, y);
            if (!u || (w != NONE && !v)) {
                /* The algebra of this stage gives them: keep them for the next plan. */
                if ((u || (y >= 0 && pending(P, y))) && (w == NONE || v || (w >= 0 && pending(P, w)))) {
                    later = 1;
                    found[k++] = b;
                }
                continue;
            }
            if (!is_number(u->type) || (u->ndim != 1 && u->ndim != 2) || u->rows != X->rows || u->cols < 1) continue;
            if (u->cols > INT_MAX - X->cols - width) continue;
            /* Several operands require a contiguous copy in the host. */
            if (width && (double) X->rows * (width + u->cols) * sizeof(double) > XTX_RED_MAX_BYTES) continue;
            width += u->cols;
            found[k++] = b;
        }
        if (later) {
            wait = 1;
            /* Nor need this plan compute the products of the weights, which only these read. */
            P->over[a] = 1;
            if (w >= 0) hold(P, w);
            for (int j = 0; j < k; j++) {
                int d2, have, y;
                response(P, found[j], &d2, &have, &y);
                y = unweighted(P, y, w, have);
                if (y >= 0) hold(P, y); /* (also one that is there: dropped, it would be the next to wait for) */
                P->over[found[j]] = 1;
            }
            count_uses(P);
            continue;
        }
        if (!k) continue;
        /* Only an explicit response Gram needs an augmented square and
           a copy of X'X. Otherwise assemble X'X and X'Y directly. */
        int augment = X->cols <= X->rows / X->cols && width <= X->cols;
        int at = begin(P, XTX_STEP_GRAM);
        put(&P->out, a); put(&P->out, d); put(&P->out, w);
        for (int j = 0; j < k; j++) {
            int d2, have, y;
            response(P, found[j], &d2, &have, &y);
            y = unweighted(P, y, w, have);
            put(&P->out, found[j]); put(&P->out, y); put(&P->out, 0);
            P->over[found[j]] = 1;
            if (augment && y >= 0) for (int i = 0; i < n; i++) if (product_to_plan(P, i) && response_gram(P, i, y, w)) {
                put(&P->out, i); put(&P->out, y); put(&P->out, 1);
                P->over[i] = 1;
            }
        }
        P->over[a] = 1;
        end(P, at);
        count_uses(P);
    }
    return wait;
}

/* ---- Copies, constants and counts ---- */

/* The same Gram matrix twice, or its diagonal: it is computed once. */
static void plan_copies(plan *P)
{
    for (int i = 0; i < P->n; i++) {
        int d, w, by, d2, w2;
        P->copy[i] = -1;
        if (!pending(P, i) || !(P->stage[i] & 1) || has(P, i, XTX_OP_DECLINED) || !gram(P, i, &d, &w, &by)) continue;
        /* Pick the first equivalent full Gram, including i itself. A scalar may
           scale X but cannot be explicit weights. Until w is known to be a
           vector, prefer a Gram that validates it, even for a diagonal. */
        const xtx_value *v = known(P, w);
        int check = w != NONE && !(is_column(v, known(P, d)->rows) && (is_number(v->type) || v->type == XTX_VALUE_LOGICAL));
        int best = -1;
        for (int j = 0; j < P->n; j++) {
            if (kind(P, j) == XTX_OP_GRAM_DIAGONAL) continue;
            if (pending(P, j) ? P->stage[j] != P->stage[i] : !has(P, j, XTX_OP_FRESH)) continue;
            if (!gram(P, j, &d2, &w2, &by) || d2 != d || w2 != w) continue;
            if (!check || kind(P, j) == XTX_OP_GRAM) { best = j; break; }
            if (best < 0 && kind(P, i) != XTX_OP_GRAM_DIAGONAL) best = j;
        }
        if (best != i) P->copy[i] = best;
    }
}

/* The grouping whose groups have one value of operation i each, or NONE. A lookup of the rows of a table by group is
   constant, even where a value is missing, and so is arithmetic on it with numbers. */
static void plan_constants(plan *P)
{
    int *group = P->work, at = begin(P, XTX_STEP_CONSTANT);
    for (int i = 0; i < P->n; i++) {
        int k = kind(P, i), n = arity(P, i);
        group[i] = NONE;
        if (k == XTX_OP_LOOKUP && n == 2) group[i] = input(P, i, 0);
        else if ((k == XTX_OP_SWEEP || k == XTX_OP_SAME) && n && input(P, i, 0) >= 0) group[i] = group[input(P, i, 0)];
        else if (k == XTX_OP_VARYING && n >= 2 && pending(P, i)) {
            if (input(P, i, 0) >= 0 && group[input(P, i, 0)] == input(P, i, 1)) put(&P->out, i);
        } else if (xtx_row_arity(k)) {
            for (int j = 0; j < n; j++) {
                int x = input(P, i, j);
                const xtx_value *v = known(P, x);
                if (x < 0 && !v->ndim && is_number(v->type)) continue;
                if (x < 0 || group[x] == NONE || (group[i] != NONE && group[i] != group[x])) { group[i] = NONE; break; }
                group[i] = group[x];
            }
        }
    }
    end(P, at);
}

/* A count of groups or rows comes with the sums of the same query, so a count that no query needs runs last, with the
   arithmetic on it: c(g$G, h$G) then sends nothing. */
static void plan_counts(plan *P)
{
    int *late = P->late;
    for (int i = 0; i < P->n; i++) late[i] = pending(P, i) && P->copy[i] < 0;
    for (int i = P->n - 1; i >= 0; i--) {
        int count = kind(P, i) == XTX_OP_GROUP_COUNT || kind(P, i) == XTX_OP_ROW_COUNT;
        if (late[i] && reduces(P, i) && !count) late[i] = 0;
        if (pending(P, i) && !late[i]) for (int j = 0; j < arity(P, i); j++) if (input(P, i, j) >= 0) late[input(P, i, j)] = 0;
    }
    int at = begin(P, XTX_STEP_COUNTS);
    for (int i = 0; i < P->n; i++) {
        int count = kind(P, i) == XTX_OP_GROUP_COUNT || kind(P, i) == XTX_OP_ROW_COUNT;
        if (late[i] && !count) {
            late[i] = 0;
            for (int j = 0; j < arity(P, i); j++) if (input(P, i, j) >= 0 && late[input(P, i, j)]) late[i] = 1;
        } else if (late[i]) put(&P->out, i);
    }
    end(P, at);
}

/* ---- The order ---- */

static void plan_predictions(plan *P)
{
    for (int i = 0; i < P->n; i++) P->partner[i] = -1;
    for (int q = 0; q < P->n; q++) {
        int w, by;
        if (!pending(P, q) || kind(P, q) != XTX_OP_QUADRATIC || arity(P, q) != 2 || has(P, q, XTX_OP_DECLINED)) continue;
        int x = same(P, input(P, q, 0));
        if (!is_local(type_of(P, split(P, x, &w, &by)))) continue;
        for (int i = 0; i < P->n; i++) {
            if (!pending(P, i) || kind(P, i) != XTX_OP_PRODUCT || arity(P, i) != 2 || P->partner[i] >= 0 ||
                P->stage[i] != P->stage[q] || has(P, i, XTX_OP_DECLINED) || same(P, input(P, i, 0)) != x) continue;
            const xtx_value *b = known(P, same(P, input(P, i, 1)));
            if (b && (!is_number(b->type) || !b->ndim || (b->ndim == 2 && b->cols != 1))) continue;
            P->partner[i] = q;
            P->partner[q] = i;
            break;
        }
    }
}

static void run(plan *P, int i)
{
    step(P, XTX_STEP_CALL, i, NONE);
    finish(P, i);
}

/* Run the prerequisites of the second prediction only if none needs the first. */
static int prepare_pair(plan *P, int first, int second, int s)
{
    int *need = P->work;
    memset(need, 0, (size_t) (second + 1) * sizeof(int));
    need[second] = 1;
    for (int i = second; i >= 0; i--) if (need[i] && pending(P, i) && P->stage[i] == s) {
        if (i == first) return 0;
        for (int j = 0; j < arity(P, i); j++) if (input(P, i, j) >= 0) need[input(P, i, j)] = 1;
    }
    for (int i = 0; i < second; i++) if (need[i] && pending(P, i) && P->stage[i] == s) run(P, i);
    return 1;
}

static void plan_algebra(plan *P, int s)
{
    for (int i = 0; i < P->n; i++) {
        if (!pending(P, i) || P->stage[i] != s || P->late[i]) continue;
        int j = P->partner[i];
        if (j >= 0 && pending(P, j) && !P->late[j] && prepare_pair(P, i, j, s)) {
            int quadratic = kind(P, i) == XTX_OP_QUADRATIC;
            step(P, XTX_STEP_PREDICT, quadratic ? j : i, quadratic ? i : j);
            finish(P, i);
            finish(P, j);
        } else run(P, i);
    }
}

static void plan_reductions(plan *P, int s)
{
    int n = P->n, at = begin(P, XTX_STEP_SCORES), x, y, w;
    /* The caller gets these rows anyway: their Gram matrix needs no query. */
    for (int i = 0; i < n; i++)
        if (pending(P, i) && P->stage[i] == s && P->copy[i] < 0 && crossed(P, i, &x, &y, &w) && x == y && w == NONE &&
            x >= 0 && has(P, x, XTX_OP_REQUESTED)) { put(&P->out, i); put(&P->out, x); }
    end(P, at);
    at = begin(P, XTX_STEP_TOGETHER);
    for (int i = 0; i < n; i++)
        if (pending(P, i) && P->stage[i] == s && P->copy[i] < 0 && !P->late[i] && kind(P, i) != XTX_OP_ROW_COUNT) put(&P->out, i);
    end(P, at);
    /* The sums above can have supplied the number of rows. */
    for (int i = 0; i < n; i++)
        if (pending(P, i) && P->stage[i] == s && !P->late[i] && kind(P, i) == XTX_OP_ROW_COUNT) step(P, XTX_STEP_CALL, i, NONE);
    for (int i = 0; i < n; i++)
        if (pending(P, i) && P->stage[i] == s && P->copy[i] >= 0) step(P, XTX_STEP_COPY, i, P->copy[i]);
    for (int i = 0; i < n; i++) if (pending(P, i) && P->stage[i] == s && !P->late[i]) finish(P, i);
}

/* Is there a product of a design in memory at this stage, whose operands could decide how it runs? */
static int asks_again(const plan *P, int s)
{
    int d, w, y;
    for (int i = 0; i < P->n; i++)
        if (pending(P, i) && P->stage[i] == s && P->copy[i] < 0 && response(P, i, &d, &w, &y) && is_design(type_of(P, d))) return 1;
    return 0;
}

static void plan_requested(plan *P, int late)
{
    int at = begin(P, XTX_STEP_COLLECT);
    for (int i = 0; i < P->n; i++) if (has(P, i, XTX_OP_REQUESTED) && !P->late[i] == !late) put(&P->out, i);
    end(P, at);
}

/* `plain`: each operation by itself, without passes, copies or another plan. */
static void plan_steps(plan *P, int plain)
{
    if (plain) for (int i = 0; i < P->n; i++) P->copy[i] = P->partner[i] = -1;
    else plan_copies(P);
    count_uses(P);
    plan_constants(P);
    plan_counts(P);
    int again = 0;
    if (!plain) {
        plan_row_programs(P);
        again = plan_pairs(P);
        sweep(P);
        /* Partners share a stage, so running earlier stages cannot change a later pairing. */
        plan_predictions(P);
    }
    for (int s = 0; s <= P->max; s += 2) {
        if (s && !plain && asks_again(P, s + 1)) { again = 1; break; }
        plan_algebra(P, s);
        if (again) break;
        plan_reductions(P, s + 1);
    }
    if (again) {
        step(P, XTX_STEP_AGAIN, 0, NONE);
        return;
    }
    int any = 0;
    for (int i = 0; i < P->n; i++) any |= P->late[i];
    plan_requested(P, 0);
    if (!any) return;
    for (int i = 0; i < P->n; i++) if (P->late[i] && pending(P, i)) run(P, i);
    plan_requested(P, 1);
}

/* The stage of each operation: -1 when nothing needs it, even for algebra, odd for sums over rows, which run at the
   same time as the others of their stage. */
static void schedule(plan *P)
{
    int *stage = P->stage;
    for (int i = 0; i < P->n; i++) stage[i] = has(P, i, XTX_OP_REQUESTED) ? 0 : -1;
    for (int i = P->n - 1; i >= 0; i--) if (stage[i] >= 0 && !has(P, i, XTX_OP_DONE))
        for (int j = 0; j < arity(P, i); j++) if (input(P, i, j) >= 0) stage[input(P, i, j)] = 0;
    P->max = 0;
    for (int i = 0; i < P->n; i++) {
        if (stage[i] < 0 || has(P, i, XTX_OP_DONE)) continue;
        int ready = 0;
        for (int j = 0; j < arity(P, i); j++) if (input(P, i, j) >= 0 && stage[input(P, i, j)] > ready) ready = stage[input(P, i, j)];
        stage[i] = ready + (ready & 1) + reduces(P, i);
        if (stage[i] > P->max) P->max = stage[i];
    }
}

/* Must an operation run again whose value was dropped? */
static int repeats(const plan *P)
{
    for (int i = 0; i < P->n; i++) if (P->stage[i] >= 0 && !has(P, i, XTX_OP_DONE) && has(P, i, XTX_OP_DROPPED)) return 1;
    return 0;
}

/* Does the plan ask for another one without computing anything? */
static int stalls(const plan *P)
{
    int again = 0;
    for (int i = 1; i < P->out.n; i += P->out.x[i] + 1) switch (P->out.x[i + 1]) {
        case XTX_STEP_AGAIN: again = 1; break;
        case XTX_STEP_CONSTANT: case XTX_STEP_COUNTS: case XTX_STEP_DROP: case XTX_STEP_COLLECT: break;
        default: return 0;
    }
    return again;
}

int *xtx_plan(int n, int m, const int *graph, const int *state, int outsides, const xtx_value *outside,
              const xtx_value *value, int recycle, int *stage, int *size)
{
    enum { PARTS = 10 };
    if (n < 0 || m < 0 || outsides < 0 || n > INT_MAX / 2 / PARTS) return NULL;
    int *mem = malloc(((size_t) n * PARTS + 1) * sizeof(int)), *out = NULL;
    if (!mem) return NULL;
    plan P = {.recycle = recycle, .graph = graph, .state = state, .outside = outside, .value = value,
              .stage = stage, .at = mem, .copy = mem + n, .use = mem + 2 * (size_t) n, .over = mem + 3 * (size_t) n,
              .partner = mem + 4 * (size_t) n, .late = mem + 5 * (size_t) n, .work = mem + 6 * (size_t) n,
              .mark = mem + 7 * (size_t) n, .memo = mem + 8 * (size_t) n, .hold = mem + 9 * (size_t) n};
    if (!read_graph(&P,m,outsides,n) || P.n != n) goto done;
    for (int i = 0; i < n; i++) if (state[i] < 0 || state[i] > 31) goto done;
    for (int i = 0; i < outsides; i++) if (outside[i].type == XTX_VALUE_SCALED &&
        (outside[i].design >= 0 || outside[i].design < -outsides || outside[i].scale >= 0 || outside[i].scale < -outsides ||
         outside[-1 - outside[i].design].type == XTX_VALUE_SCALED)) goto done;
    schedule(&P);
    for (int plain = repeats(&P); ; plain = 1) {
        for (int i = 0; i < n; i++) {
            P.mark[i] = P.hold[i] = 0;
            P.over[i] = state[i] & XTX_OP_DONE ? 1 : 0;
        }
        P.out.n = 0;
        put(&P.out, 0); /* (never empty) */
        plan_steps(&P, plain);
        if (plain || P.out.bad || !stalls(&P)) break;
    }
    if (P.out.bad) free(P.out.x);
    else {
        out = P.out.x;
        *size = P.out.n;
    }
done:
    free(mem);
    return out;
}
