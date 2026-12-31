/* The plan of a design_fuse() block. A host records the operations of a block and describes them here with
   numbers. The plan says what to run, in what order and in which pass over the rows, so that R and Python make
   the same choices. Nothing here reads data. */
#include <limits.h>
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
        [XTX_OP_SAME] = "same", [XTX_OP_COLUMN] = "column", [XTX_OP_TRANSPOSE] = "transpose",
        [XTX_OP_INVERSE] = "inverse", [XTX_OP_PRODUCT] = "product", [XTX_OP_CROSS] = "cross", [XTX_OP_GRAM] = "gram",
        [XTX_OP_GRAM_DIAGONAL] = "gram_diagonal", [XTX_OP_QUADRATIC] = "quadratic", [XTX_OP_SUM] = "sum",
        [XTX_OP_MEAN] = "mean", [XTX_OP_LOOKUP] = "lookup", [XTX_OP_SWEEP] = "sweep", [XTX_OP_VARYING] = "varying",
        [XTX_OP_GROUP_COUNT] = "group_count", [XTX_OP_ROW_COUNT] = "row_count", [XTX_OP_COLSUM] = "colsum",
        [XTX_OP_SELECTION] = "selection", [XTX_OP_DIAGONAL] = "diagonal", [XTX_OP_SOLVE] = "solve",
        [XTX_OP_RIGHT_TRANSPOSE] = "right_transpose", [XTX_OP_VECTOR] = "vector",
        [XTX_OP_ROW_SCALE] = "row_scale"};
    static const char *const types[] = {
        [XTX_VALUE_OTHER] = "other", [XTX_VALUE_DOUBLE] = "double", [XTX_VALUE_INTEGER] = "integer",
        [XTX_VALUE_LOGICAL] = "logical", [XTX_VALUE_DENSE] = "dense", [XTX_VALUE_DESIGN] = "design",
        [XTX_VALUE_COMBINED] = "combined", [XTX_VALUE_SCALED] = "scaled", [XTX_VALUE_NUMERIC] = "numeric"};
    static const char *const steps[] = {
        [XTX_STEP_AGAIN] = "again", [XTX_STEP_CONSTANT] = "constant", [XTX_STEP_COUNTS] = "counts",
        [XTX_STEP_ROWS] = "rows", [XTX_STEP_GRAM] = "gram", [XTX_STEP_PREDICT] = "predict", [XTX_STEP_CALL] = "call",
        [XTX_STEP_SCORES] = "scores", [XTX_STEP_TOGETHER] = "together", [XTX_STEP_COPY] = "copy",
        [XTX_STEP_DROP] = "drop", [XTX_STEP_PANEL] = "panel", [XTX_STEP_SELECTION] = "selection", [XTX_STEP_DIAGONAL] = "diagonal", [XTX_STEP_COLLECT] = "collect",
        [XTX_STEP_SOLVE] = "solve", [XTX_STEP_CONTRACTION] = "contraction",
        [XTX_STEP_STREAM] = "stream"};
#define NAME(t) (k >= 0 && k < (int) (sizeof t / sizeof *t) ? t[k] : NULL)
    return table == 0 ? NAME(kinds) : table == 1 ? NAME(types) : table == 2 ? NAME(steps) : NULL;
#undef NAME
}

/* A projected rectangle visits nr + nc selected values and nr * nc
   products per row. Once this reaches the triangular dot count, retain
   the symmetric Gram and let the host index it. Count distinct indices,
   before expanding a rectangle or materializing any design columns. */
const char *xtx_selection_strategy(xtx_len n, int p, int nr, int nc, int axes, int dense, int structured)
{
    if (n < 0 || p < 0 || nr < 0 || nc < 0 || nr > p || nc > p) return "full";
    if (!nr || !nc) return "empty";
    long long cells = (long long) nr * nc;
    if (cells + nr + nc >= (long long) p * (p + 1LL) / 2) return "full";
    /* Only pack selected dense columns within the existing workspace.
       Structured projections share moment tables within the same bound
       for their two coordinate vectors. Larger selections stream rows. */
    if (dense && (axes ? nc : (long long) nr + nc) <= xtx_block_rows(n, XTX_DENSE_BLOCK))
        return "product";
    if (structured && axes && nc == 1) return "product";
    if (structured && cells <= XTX_DENSE_BLOCK / 2) return "pairs";
    return "rows";
}

typedef struct { int *x, n, cap, bad; } ints;

typedef struct {
    int n, recycle, max;         /* max: the last stage */
    const int *graph, *state;
    const xtx_value *outside, *value;
    int *stage, *at, *op;        /* at: graph offset, or -1-source for a repeated projected diagonal */
    int *copy;                   /* the operation that has the same matrix, or -1 */
    int *use;                    /* how many operations to run read each one */
    int *hold;                   /* and the next plan */
    int *over;                   /* it needs nothing more: it has its value, or another step gives it */
    int *partner;                /* X b and diag(X V X') of one design */
    int *late, *work, *mark, *memo;
    int *first, outsides;        /* per operand, including negative outside IDs */
    int marks, last_sum;
    ints out;
} plan;

/* ---- Reading the graph ---- */

/* Internal form of diag(M times transpose(D)) when transpose is a
   separate graph node. Its two live inputs are M and D. */
enum { CONTRACT_TRANSPOSE = -1 };

static int kind(const plan *P, int i) { return P->op[i]; }
static int arity(const plan *P, int i)
{
    if (P->at[i] < 0) return 1;
    /* A diagonal lowered from cross(X, X) needs X only once. */
    if ((kind(P, i) == XTX_OP_GRAM_DIAGONAL || kind(P, i) == XTX_OP_SELECTION) &&
        P->graph[P->at[i]] == XTX_OP_CROSS) return 1;
    return P->graph[P->at[i] + 2];
}
static int input(const plan *P, int i, int j)
{
    int at = P->at[i];
    if (at < 0) return -1 - at;
    int k = P->graph[at + 3 + j];
    return j == 1 && kind(P, i) == CONTRACT_TRANSPOSE ? P->graph[P->at[k] + 3] : k;
}

/* Does it sum over the rows? The host says so of an operation that only it knows. */
static int reduces(const plan *P, int i)
{
    switch (kind(P, i)) {
    case CONTRACT_TRANSPOSE: case XTX_OP_DIAGONAL: return 0;
    case XTX_OP_SELECTION: return P->graph[P->at[i]] != XTX_OP_SELECTION;
    case XTX_OP_CROSS: case XTX_OP_GRAM: case XTX_OP_GRAM_DIAGONAL: case XTX_OP_COLSUM: case XTX_OP_SUM: case XTX_OP_MEAN: return 1;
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

static int is_design(int type) { return type == XTX_VALUE_DENSE || type == XTX_VALUE_DESIGN || type == XTX_VALUE_NUMERIC; }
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
        if (!readable(P, *x) || kind(P, *x) != XTX_OP_TRANSPOSE || arity(P, *x) != 1) return 0;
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

/* One transient list per operand. Insert in reverse graph order so the
   first matching consumer still wins. Partner storage is free until the
   prediction pass, which uses work instead for its links. */
static void clear_lists(plan *P)
{
    for (int i = -P->outsides; i < P->n; i++) P->first[i] = -1;
}

static void link_node(plan *P, int *next, int key, int i)
{
    next[i] = P->first[key];
    P->first[key] = i;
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
static void count_uses(plan *P, int held)
{
    if (held) memcpy(P->use, P->hold, (size_t) P->n * sizeof(int));
    else memset(P->use, 0, (size_t) P->n * sizeof(int));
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

typedef struct { int step, type, ndim; } term;
typedef struct {
    plan *P;
    xtx_len n, k;
    int design, coef, eta, nodes, inputs, mark, lo, hi, members;
    int type[XTX_EXPR_MAX], ndim[XTX_EXPR_MAX], code[3 * XTX_EXPR_MAX], from[XTX_EXPR_MAX];
} program;

static int emit(program *A, int op, int a, int b, int type, int ndim, term *out)
{
    int s = A->nodes;
    if (s == XTX_EXPR_MAX) return 0;
    A->code[3 * s] = op;
    A->code[3 * s + 1] = a;
    A->code[3 * s + 2] = b;
    A->type[s] = type;
    A->ndim[s] = ndim;
    A->nodes++;
    *out = (term) {s, type, ndim};
    return 1;
}

/* A vector of n numbers, or a matrix with one column. */
static int is_column(const xtx_value *v, xtx_len n)
{
    return v && v->rows == n && (v->ndim == 1 || (v->ndim == 2 && v->cols == 1));
}

static void mark_node(program *A, int i)
{
    /* Until plan_pairs, the hold buffer is free for the list of
       compiled operations, including views sharing a register. */
    A->P->hold[A->members++] = i;
    A->P->mark[i] = A->mark;
    if (i < A->lo) A->lo = i;
    if (i > A->hi) A->hi = i;
}

/* The instructions of a row expression. Zero when a program cannot give what the host gives. */
static int compile(program *A, int i, int depth, term *out)
{
    plan *P = A->P;
    const xtx_value *v = known(P, i);
    if (v) {
        if ((!is_number(v->type) && v->type != XTX_VALUE_LOGICAL) || (v->ndim && !is_column(v, A->n))) return 0;
        for (int j = 0; j < A->nodes; j++)
            if (A->code[3 * j] == XTX_EXPR_INPUT && A->from[A->code[3 * j + 1]] == i) {
                *out = (term) {j, A->type[j], A->ndim[j]};
                return 1;
            }
        if (A->inputs == XTX_EXPR_MAX) return 0;
        A->from[A->inputs] = i;
        return emit(A, XTX_EXPR_INPUT, A->inputs++, -1, v->type, v->ndim, out);
    }
    if (P->mark[i] == A->mark) {
        int s = P->memo[i] / 3;
        *out = (term) {s, A->type[s], P->memo[i] % 3};
        return 1;
    }
    int op = kind(P, i), n = arity(P, i);
    term a, b;
    if (depth++ > XTX_EXPR_MAX || !pending(P, i) || P->copy[i] >= 0 || P->stage[i] != 0) return 0;
    if (n == 1 && (op == XTX_OP_SAME || op == XTX_OP_COLUMN || op == XTX_OP_VECTOR)) {
        if (!compile(A, input(P, i, 0), depth, out)) return 0;
        if (op != XTX_OP_SAME) {
            if (out->ndim != (op == XTX_OP_COLUMN ? 1 : 2)) return 0;
            out->ndim = op == XTX_OP_COLUMN ? 2 : 1;
        }
    } else if (op == XTX_OP_PRODUCT && n == 2 && same(P, input(P, i, 0)) == A->design) {
        int c = same(P, input(P, i, 1));
        const xtx_value *u = known(P, c);
        if (!is_column(u, A->k) || !is_number(u->type) || (A->coef != NONE && A->coef != c)) return 0;
        /* R always returns a matrix, even with a vector of coefficients.
           Views can change the rank of a use without changing the register. */
        int rank = P->recycle ? 2 : u->ndim;
        A->coef = c;
        if (A->eta >= 0) *out = (term) {A->eta, XTX_VALUE_DOUBLE, rank};
        else if (!emit(A, XTX_EXPR_ETA, -1, -1, XTX_VALUE_DOUBLE, rank, out)) return 0;
        A->eta = out->step;
    } else if (op >= XTX_EXPR_NEG && op <= XTX_EXPR_SIGN) {
        if (n != 1 || !compile(A, input(P, i, 0), depth, &a) || !a.ndim || a.type != XTX_VALUE_DOUBLE ||
            !emit(A, op, a.step, -1, a.type, a.ndim, out)) return 0;
    } else if ((op >= XTX_EXPR_ADD && op <= XTX_EXPR_POW) || op == XTX_EXPR_LT) {
        if (n != 2 || !compile(A, input(P, i, 0), depth, &a) || !compile(A, input(P, i, 1), depth, &b)) return 0;
        /* A vector with a column is an n x n matrix in NumPy. The arithmetic of integers can overflow. */
        if ((!a.ndim && !b.ndim) || (!P->recycle && a.ndim && b.ndim && a.ndim != b.ndim) ||
            (a.type != XTX_VALUE_DOUBLE && b.type != XTX_VALUE_DOUBLE)) return 0;
        if (!emit(A, op, a.step, b.step, op == XTX_EXPR_LT ? XTX_VALUE_LOGICAL : XTX_VALUE_DOUBLE,
                  a.ndim > b.ndim ? a.ndim : b.ndim, out)) return 0;
    } else return 0;
    P->memo[i] = 3 * out->step + out->ndim;
    mark_node(A, i);
    return 1;
}

static int product_to_plan(const plan *P, int i)
{
    return pending(P, i) && P->stage[i] == 1 && P->copy[i] < 0 && !has(P, i, XTX_OP_DECLINED);
}

/* The next related sum. Continue from the previous hit to share
   the reachability pass across all sums in a panel. */
static int related(const program *A, int start)
{
    plan *P = A->P;
    int *reach = P->work;
    for (int i = start; i <= P->last_sum; i++) {
        int found = P->mark[i] == A->mark;
        if (pending(P, i)) for (int j = 0; j < arity(P, i) && !found; j++)
            found = input(P, i, j) >= A->lo && reach[input(P, i, j)];
        reach[i] = found;
        if (found && product_to_plan(P, i) && kind(P, i) == XTX_OP_SUM && arity(P, i) == 1) return i;
    }
    return -1;
}

/* An instruction uses only external operands or private registers of
   this program. A negative mark admits only external operands. */
static int consumes_only(const plan *P, int i, int mark)
{
    for (int j = 0; j < arity(P, i); j++) {
        int u = input(P, i, j);
        if (u >= 0 && (mark < 0 || P->mark[u] != mark)) return 0;
    }
    return 1;
}

/* Count edges leaving the proposed program, visiting its instructions
   and results only. An escaping temporary needs the host. A panel may
   also publish a prediction for readers outside the program. */
static int private_inputs(const program *A, const int *outputs, int count, int panel)
{
    plan *P = A->P;
    int *left = P->work;
    for (int j = 0; j < A->members; j++) {
        int i = P->hold[j];
        left[i] = P->use[i];
    }
    for (int j = 0; j < A->members + count; j++) {
        int i = j < A->members ? P->hold[j] : outputs[j - A->members];
        if (i < 0 || (j >= A->members && P->mark[i] == A->mark)) continue;
        for (int k = 0; k < arity(P, i); k++) {
            int u = input(P, i, k);
            if (u >= 0 && P->mark[u] == A->mark) left[u]--;
        }
    }
    if (panel) {
        for (int j = 0; j < A->members; j++)
            if (has(P, P->hold[j], XTX_OP_REQUESTED)) left[P->hold[j]] = 1;
        for (int j = 0; j < count; j++) left[outputs[j]] = 0;
    }
    for (int j = 0; j < A->members; j++) if (left[P->hold[j]]) return 0;
    return 1;
}

/* Ordinary array multiplication needs a rank proof. Only the row
   compiler below can establish it for an unevaluated weight expression. */
static int row_gram(const plan *P, int i, int *d, int *w, int *by)
{
    if (kind(P, i) == XTX_OP_CROSS && arity(P, i) == 2) {
        int y = input(P, i, 1);
        if (y >= 0 && pending(P, y) && kind(P, y) == XTX_OP_ROW_SCALE && arity(P, y) == 2) {
            *d = input(P, i, 0);
            *w = input(P, y, 1);
            *by = y;
            return *d < 0 && input(P, y, 0) == *d && type_of(P, *d) == XTX_VALUE_DENSE;
        }
    }
    return gram(P, i, d, w, by);
}

/* X' diag(w) X (operation a, or -1), X' y (b) and a sum that shares their expressions. */
static int row_program(plan *P, int a, int b)
{
    int d, w, y, by = NONE, dg, wg = NONE;
    program A = {.P = P, .coef = NONE, .eta = -1, .mark = ++P->marks, .lo = P->n, .hi = -1};
    if (!response(P, b, &d, &w, &y) || w != NONE || !is_design(type_of(P, d))) return 0;
    if (a >= 0 && (!row_gram(P, a, &dg, &wg, &by) || dg != d || wg == NONE)) return 0;
    const xtx_value *X = known(P, d);
    A.n = X->rows;
    A.k = X->cols;
    A.design = d;
    term h = {-1, 0, 0}, g, s = {-1, 0, 0};
    /* a logical vector scales no rows, but a host may take it as weights */
    if (a >= 0 && (!compile(&A, wg, 0, &h) || !h.ndim || (by != NONE && !is_number(h.type)))) return 0;
    /* R recycles a vector down columns. NumPy broadcasts a column
       across columns. A vector in NumPy would instead scale columns. */
    if (by >= 0 && kind(P, by) == XTX_OP_ROW_SCALE &&
        (h.type != XTX_VALUE_DOUBLE || h.ndim != (P->recycle ? 1 : 2))) return 0;
    if (!compile(&A, y, 0, &g) || !g.ndim || !is_number(g.type)) return 0;
    /* A response alone with no operations needs no row program. */
    if (a < 0 && A.nodes == A.inputs) return 0;
    int sum = related(&A, A.lo);
    if (sum >= 0 && (!compile(&A, input(P, sum, 0), 0, &s) || !s.ndim || s.type == XTX_VALUE_INTEGER)) return 0;
    /* A full weighted pass can also publish requested double registers.
       The scaled design itself has no register. Preserve the usual path
       for escaping aliases, external readers and unweighted products. */
    int targets[XTX_EXPR_MAX], roots[XTX_EXPR_MAX], ranks[XTX_EXPR_MAX], stores = 0;
    if (by != NONE && pending(P, by)) mark_node(&A, by);
    int outputs[] = {a, b, sum};
    if (!private_inputs(&A, outputs, 3, 0)) return 0;
    for (int i = A.lo; i <= A.hi; i++) if (P->mark[i] == A.mark) {
        if (has(P, i, XTX_OP_REQUESTED)) {
            if (a < 0 || i == by || has(P, i, XTX_OP_DECLINED) ||
                kind(P, i) == XTX_OP_SAME || kind(P, i) == XTX_OP_COLUMN || stores == XTX_EXPR_MAX) return 0;
            int root = P->memo[i] / 3;
            if (A.type[root] != XTX_VALUE_DOUBLE || !A.ndim[root]) return 0;
            for (int j = 0; j < stores; j++) if (roots[j] == root) return 0;
            targets[stores] = i;
            roots[stores] = root;
            ranks[stores++] = P->memo[i] % 3;
        }
    }
    int at = begin(P, XTX_STEP_ROWS);
    int head[] = {a, b, sum, d, A.coef, g.step, h.step, s.step, g.ndim, s.type == XTX_VALUE_LOGICAL, A.inputs};
    for (size_t j = 0; j < sizeof head / sizeof *head; j++) put(&P->out, head[j]);
    put(&P->out, stores);
    for (int j = 0; j < stores; j++) { put(&P->out, targets[j]); P->over[targets[j]] = 1; }
    for (int j = 0; j < stores; j++) put(&P->out, roots[j]);
    for (int j = 0; j < stores; j++) put(&P->out, ranks[j]);
    for (int j = 0; j < A.inputs; j++) put(&P->out, A.from[j]);
    for (int j = 0; j < 3 * A.nodes; j++) put(&P->out, A.code[j]);
    end(P, at);
    if (a >= 0) P->over[a] = 1;
    if (sum >= 0) P->over[sum] = 1;
    P->over[b] = 1;
    /* All readers of a marked register belong to this program. Recount
       only when it also consumes graph inputs outside the program. */
    int closed = consumes_only(P, b, A.mark) && (a < 0 || consumes_only(P, a, A.mark)) &&
                 (sum < 0 || consumes_only(P, sum, A.mark));
    for (int i = A.lo; i <= A.hi; i++) if (P->mark[i] == A.mark) {
        if (!consumes_only(P, i, A.mark)) closed = 0;
        P->over[i] = 1;
        P->use[i] = 0;
    }
    if (!closed) count_uses(P, 0);
    return 1;
}

/* A numeric panel is immutable until all its consumers finish. Use the
   existing expression compiler for both returned and private projections.
   Only a whole compatible group commits marks to the execution plan. */
static void plan_panel(plan *P, int d)
{
    const xtx_value *X = known(P, d);
    program A = {.P = P, .n = X->rows, .k = X->cols, .design = d,
                 .coef = NONE, .eta = -1, .mark = ++P->marks, .lo = P->n, .hi = -1};
    int ids[XTX_EXPR_MAX], ops[XTX_EXPR_MAX], roots[XTX_EXPR_MAX], dims[XTX_EXPR_MAX];
    /* Independent dense matrix-vector products already read the original
       columns directly. A panel needs preparation or row work to share. */
    int share = X->type != XTX_VALUE_DENSE;
    int count = 0, design_reads = 0;
    for (int i = P->first[d]; i >= 0; i = P->partner[i]) {
        if (!pending(P, i)) continue;
        int op = kind(P, i), n = arity(P, i), x, w, by, y = NONE;
        if (P->stage[i] == 0) {
            if (op == XTX_OP_QUADRATIC) return; /* preserve prediction pairing */
            if (op != XTX_OP_PRODUCT || n != 2 || !has(P, i, XTX_OP_REQUESTED)) continue;
            y = i;
        } else if (op == XTX_OP_COLSUM && n == 1) {
            /* A unit response needs no input. */
        } else if (gram(P, i, &x, &w, &by) && x == d) {
            if (op != XTX_OP_GRAM_DIAGONAL) return; /* preserve the Gram pair */
            y = w;
        } else if (response(P, i, &x, &w, &y) && x == d && w == NONE) {
            op = XTX_OP_CROSS;
        } else continue;
        if (count == XTX_EXPR_MAX) return;
        term r = {-1, XTX_VALUE_DOUBLE, 1};
        if (y != NONE && (!compile(&A, y, 0, &r) || !r.ndim || !is_number(r.type))) return;
        if (op == XTX_OP_GRAM_DIAGONAL && !P->recycle && r.ndim != 1) return;
        ids[count] = i;
        ops[count] = op;
        roots[count] = r.step;
        dims[count++] = r.ndim;
        design_reads += op != XTX_OP_PRODUCT;
        if (op != XTX_OP_PRODUCT && (op != XTX_OP_CROSS || A.code[3*r.step] != XTX_EXPR_INPUT)) share = 1;
    }
    if (!share || design_reads + (A.eta >= 0) < 2) return;
    /* With only external operands there are no temporary rows to
       preserve, related sums to collect, or internal edges to recount. */
    int external = A.eta < 0;
    for (int k = 0; external && k < count; k++) external = consumes_only(P, ids[k], -1);
    if (!external) {
        /* Include related sums, without pulling independent arithmetic into
           a design pass. A requested temporary must have a store below. */
        for (int i = related(&A, A.lo); i >= 0; i = related(&A, i + 1)) {
            term r;
            if (count == XTX_EXPR_MAX || !compile(&A, input(P, i, 0), 0, &r) || !r.ndim || r.type != XTX_VALUE_DOUBLE) return;
            ids[count] = i;
            ops[count] = XTX_OP_SUM;
            roots[count] = r.step;
            dims[count++] = 0;
        }
        for (int j = 0; j < A.members; j++) {
            int i = P->hold[j];
            if (!has(P, i, XTX_OP_REQUESTED) || kind(P, i) == XTX_OP_PRODUCT) continue;
            /* drop(X %*% b) reads the same prediction register in R. */
            if (!P->recycle || kind(P, i) != XTX_OP_VECTOR || has(P, i, XTX_OP_DECLINED) ||
                count == XTX_EXPR_MAX || P->memo[i] / 3 != A.eta ||
                input(P, i, 0) < 0 || kind(P, input(P, i, 0)) != XTX_OP_PRODUCT) return;
            ids[count] = i;
            ops[count] = XTX_OP_PRODUCT;
            roots[count] = A.eta;
            dims[count++] = 1;
        }
        if (count < 2) return;
        /* Keep the single-response row program when all it adds is a sum. */
        if (design_reads == 1 && count == 2 && ops[0] == XTX_OP_CROSS && ops[1] == XTX_OP_SUM) return;
        if (!private_inputs(&A, ids, count, 1)) return;
    }
    int at = begin(P, XTX_STEP_PANEL);
    put(&P->out, d); put(&P->out, A.coef); put(&P->out, A.inputs); put(&P->out, count);
    for (int i = 0; i < count; i++) { put(&P->out, ids[i]); P->over[ids[i]] = 1; }
    for (int i = 0; i < count; i++) put(&P->out, ops[i]);
    for (int i = 0; i < count; i++) put(&P->out, roots[i]);
    for (int i = 0; i < count; i++) put(&P->out, dims[i]);
    for (int i = 0; i < A.inputs; i++) put(&P->out, A.from[i]);
    for (int i = 0; i < 3*A.nodes; i++) put(&P->out, A.code[i]);
    end(P, at);
    if (!external) {
        int closed = 1;
        for (int j = 0; j < count; j++) if (!consumes_only(P, ids[j], A.mark)) closed = 0;
        for (int j = 0; j < A.members; j++) {
            int i = P->hold[j];
            if (!consumes_only(P, i, A.mark)) closed = 0;
            P->over[i] = 1;
        }
        if (!closed) count_uses(P, 0);
    }
}

/* Response candidates by design. A committed step can remove nodes
   but cannot change what any remaining product reads. */
static void index_responses(plan *P)
{
    clear_lists(P);
    for (int i = P->n - 1; i >= 0; i--) {
        int d, w, y;
        if (product_to_plan(P, i) && response(P, i, &d, &w, &y)) link_node(P, P->partner, d, i);
    }
}

static void plan_row_programs(plan *P)
{
    int indexed = 0;
    /* A Gram matrix with a right hand side first, then a right hand side, with a sum or alone. */
    for (int a = 0; a < P->n; a++) {
        int d, w, by;
        if (!product_to_plan(P, a) || kind(P, a) == XTX_OP_GRAM_DIAGONAL || !row_gram(P, a, &d, &w, &by) ||
            w == NONE || !is_design(type_of(P, d))) continue;
        if (!indexed) { index_responses(P); indexed = 1; }
        for (int b = P->first[d]; b >= 0; b = P->partner[b])
            if (product_to_plan(P, b) && b != a && row_program(P, a, b)) break;
    }
    /* Every panel sees only the consumers of its design. */
    indexed = 0;
    for (int i = 0; i < P->n; i++) {
        if (!product_to_plan(P, i)) continue;
        int d, w, y;
        if (kind(P, i) == XTX_OP_COLSUM && arity(P, i) == 1) d = input(P, i, 0);
        else if (kind(P, i) == XTX_OP_GRAM_DIAGONAL && arity(P, i)) d = input(P, i, 0);
        else if (!response(P, i, &d, &w, &y) || w != NONE) continue;
        if (type_of(P, d) != XTX_VALUE_NUMERIC && type_of(P, d) != XTX_VALUE_DENSE) continue;
        if (!indexed) {
            clear_lists(P);
            for (int j = P->n - 1; j >= 0; j--) {
                if (!pending(P, j) || P->copy[j] >= 0 || has(P, j, XTX_OP_DECLINED) || !arity(P, j)) continue;
                int key, weight, by;
                if (P->stage[j] == 0) key = same(P, input(P, j, 0));
                else if (P->stage[j] != 1) continue;
                else if (kind(P, j) == XTX_OP_COLSUM) key = input(P, j, 0);
                else if (!gram(P, j, &key, &weight, &by) && !response(P, j, &key, &weight, &by)) continue;
                link_node(P, P->partner, key, j);
            }
            indexed = 1;
        }
        if (P->first[d] < 0) continue;
        plan_panel(P, d);
        P->first[d] = -1;
    }
    for (int b = 0; b < P->n; b++) if (product_to_plan(P, b)) row_program(P, -1, b);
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
        if (readable(P, a) && kind(P, a) == XTX_OP_COLUMN) {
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

/* Recover the operand of a requested Y' diag(w) Y. Only deferred
   responses marked for this pass have a packed range to reuse. */
static int response_gram(const plan *P, int i, int mark, int w)
{
    int a, b, v;
    if (!crossed(P, i, &a, &b, &v) || v != NONE || a < 0 || P->mark[a] != mark) return NONE;
    if (b == a) {
        const xtx_value *u = known(P, a);
        return w == NONE && u && (P->recycle || u->type == XTX_VALUE_DOUBLE) ? a : NONE;
    }
    return w != NONE && unweighted(P, b, w, NONE) == a ? a : NONE;
}

/* Returns 1 when a pair needs values of this stage that are not there yet. */
static int plan_pairs(plan *P)
{
    int wait = 0, n = P->n, indexed = 0;
    for (int weighted = 1; weighted >= 0; weighted--) for (int a = 0; a < n; a++) {
        int d, w, by;
        if (!product_to_plan(P, a) || kind(P, a) == XTX_OP_GRAM_DIAGONAL || !gram(P, a, &d, &w, &by) ||
            (w != NONE) != weighted || (type_of(P, d) != XTX_VALUE_DESIGN && type_of(P, d) != XTX_VALUE_NUMERIC)) continue;
        const xtx_value *X = known(P, d), *v = known(P, w);
        if (X->cols < 1 || X->cols >= INT_MAX) continue;
        if (v && (!is_column(v, X->rows) || (!is_number(v->type) && v->type != XTX_VALUE_LOGICAL))) continue;
        int *found = P->work, k = 0, later = 0;
        xtx_len width = 0;
        if (!indexed) { index_responses(P); indexed = 1; }
        for (int b = P->first[d]; b >= 0; b = P->partner[b]) {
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
        if (!k) continue;
        /* A pending response and its consumers wait together. Otherwise
           evaluating Y'WY alone can materialize W Y, drop W and force
           the next plan to recompute it instead of sharing the pass. */
        int at = 0, mark = ++P->marks, deferred = 0;
        if (later) {
            wait = 1;
            if (w >= 0) hold(P, w);
        } else {
            at = begin(P, XTX_STEP_GRAM);
            put(&P->out, a); put(&P->out, d); put(&P->out, w);
        }
        for (int j = 0; j < k; j++) {
            int d2, have, y;
            response(P, found[j], &d2, &have, &y);
            y = unweighted(P, y, w, have);
            if (!later) {
                put(&P->out, found[j]); put(&P->out, y); put(&P->out, 0);
            }
            P->over[found[j]] = 1;
            if (y >= 0) {
                if (later) hold(P, y);
                P->mark[y] = mark;
                deferred = 1;
            }
        }
        /* Each requested square has its own destination. Find all the
           readers of the marked operands in a single graph scan. */
        if (deferred) for (int i = 0; i < n; i++) {
            if (!product_to_plan(P, i)) continue;
            int y = response_gram(P, i, mark, w);
            if (y == NONE) continue;
            if (!later) {
                /* Leave a square beyond the worker scratch budget to the
                   host before allocating its output. */
                double q = known(P, y)->cols;
                if (q * q * sizeof(double) > XTX_RED_MAX_BYTES) continue;
                put(&P->out, i); put(&P->out, y); put(&P->out, 1);
            }
            P->over[i] = 1;
        }
        P->over[a] = 1;
        if (!later) end(P, at);
        int external = !deferred && consumes_only(P, a, -1);
        for (int j = 0; external && j < k; j++) external = consumes_only(P, found[j], -1);
        if (!external) count_uses(P, 1);
    }
    return wait;
}

/* ---- Copies, constants and counts ---- */

/* The same Gram matrix twice, or its diagonal: it is computed once. */
static int signature(const plan *P, int d, int w)
{
    /* Only a bucket hint. Equality checks below include both operands. */
    return ((unsigned) d + (unsigned) w) % (unsigned) P->n;
}

static void plan_copies(plan *P)
{
    int indexed = 0;
    for (int i = 0; i < P->n; i++) {
        int d, w, by, d2, w2;
        P->copy[i] = -1;
        if (!pending(P, i) || !(P->stage[i] & 1) || has(P, i, XTX_OP_DECLINED)) continue;
        if (kind(P, i) == XTX_OP_SELECTION && P->graph[P->at[i]] != XTX_OP_SELECTION) {
            /* A separately written full Gram can supply these indices. */
            d = input(P, i, 0);
            w = NONE;
        } else if (!gram(P, i, &d, &w, &by)) continue;
        /* Pick the first equivalent full Gram, including i itself. A scalar may
           scale X but cannot be explicit weights. Until w is known to be a
           vector, prefer a Gram that validates it, even for a diagonal. */
        const xtx_value *v = known(P, w);
        int check = w != NONE && !(is_column(v, known(P, d)->rows) && (is_number(v->type) || v->type == XTX_VALUE_LOGICAL));
        if (!indexed) {
            for (int j = 0; j < P->n; j++) P->first[j] = -1;
            for (int j = P->n - 1; j >= 0; j--)
                if ((pending(P, j) || has(P, j, XTX_OP_FRESH)) && gram(P, j, &d2, &w2, &by))
                    link_node(P, P->partner, signature(P, d2, w2), j);
            indexed = 1;
        }
        int best = -1;
        for (int j = P->first[signature(P, d, w)]; j >= 0; j = P->partner[j]) {
            /* An earlier equivalent diagonal can supply another vector.
               Prefer a full Gram when one is already needed. */
            int diagonal = kind(P, j) == XTX_OP_GRAM_DIAGONAL;
            if (diagonal && (j >= i || check || kind(P, i) != XTX_OP_GRAM_DIAGONAL || P->copy[j] >= 0)) continue;
            if (pending(P, j) ? P->stage[j] != P->stage[i] : !has(P, j, XTX_OP_FRESH)) continue;
            if (!gram(P, j, &d2, &w2, &by) || d2 != d || w2 != w) continue;
            if (diagonal) { best = j; continue; }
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
        } else if (k >= XTX_EXPR_ADD && k <= XTX_EXPR_LT) {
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

/* A private D V projected directly onto D has the same two inputs
   as a quadratic. The host still needs its original product order. */
static int projected_prediction(const plan *P, int i)
{
    return kind(P, i) == XTX_OP_DIAGONAL && P->at[i] >= 0 && P->graph[P->at[i]] == XTX_OP_PRODUCT;
}

static void plan_predictions(plan *P)
{
    for (int i = 0; i < P->n; i++) P->partner[i] = -1;
    int indexed = 0;
    for (int q = 0; q < P->n; q++) {
        int w, by;
        if (!pending(P, q) || arity(P, q) != 2 || has(P, q, XTX_OP_DECLINED)) continue;
        if (kind(P, q) != XTX_OP_QUADRATIC && !projected_prediction(P, q)) continue;
        int x = same(P, input(P, q, 0));
        /* Dense plain readers must retain the host's product and metadata. */
        if (projected_prediction(P, q) && type_of(P, x) == XTX_VALUE_DENSE) continue;
        if (!is_local(type_of(P, split(P, x, &w, &by)))) continue;
        if (!indexed) {
            clear_lists(P);
            for (int i = P->n - 1; i >= 0; i--) {
                if (!pending(P, i) || kind(P, i) != XTX_OP_PRODUCT || arity(P, i) != 2 || has(P, i, XTX_OP_DECLINED)) continue;
                const xtx_value *b = known(P, same(P, input(P, i, 1)));
                if (b && (!is_number(b->type) || !b->ndim || (b->ndim == 2 && b->cols != 1))) continue;
                link_node(P, P->work, same(P, input(P, i, 0)), i);
            }
            indexed = 1;
        }
        int *link = &P->first[x];
        while (*link >= 0 && P->stage[*link] != P->stage[q]) link = &P->work[*link];
        int i = *link;
        if (i < 0) continue;
        *link = P->work[i];
        P->partner[i] = q;
        P->partner[q] = i;
    }
}

static void run(plan *P, int i)
{
    if (P->at[i] < 0) step(P, XTX_STEP_COPY, i, input(P, i, 0));
    else if (kind(P, i) == CONTRACT_TRANSPOSE ||
             (kind(P, i) == XTX_OP_DIAGONAL && P->graph[P->at[i]] != XTX_OP_DIAGONAL)) {
        int at = begin(P, projected_prediction(P, i) ? XTX_STEP_STREAM : XTX_STEP_CONTRACTION);
        put(&P->out, i);
        put(&P->out, input(P, i, 0));
        put(&P->out, input(P, i, 1));
        end(P, at);
    } else step(P, XTX_STEP_CALL, i, NONE);
    finish(P, i);
}

/* Run the prerequisites of the second prediction only if none needs the first. */
static int prepare_pair(plan *P, int first, int second, int s)
{
    if (consumes_only(P, second, -1)) return 1;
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

/* Adjacent independent solves can share one factorization. Never move a
   call past another operation or across a dependency. Hosts check actual
   array types and replay the original calls in order if batching fails. */
static int plan_solves(plan *P, int i, int s)
{
    if (arity(P, i) != 2 || input(P, i, 0) < 0) return 0;
    int matrix = input(P, i, 0), j = i + 1;
    while (j < P->n && pending(P, j) && P->stage[j] == s && !P->late[j] &&
           kind(P, j) == XTX_OP_SOLVE && arity(P, j) == 2 &&
           input(P, j, 0) == matrix && input(P, j, 1) < i) j++;
    if (j == i + 1) return 0;
    int at = begin(P, XTX_STEP_SOLVE);
    for (int k = i; k < j; k++) put(&P->out, k);
    end(P, at);
    for (int k = i; k < j; k++) finish(P, k);
    return 1;
}

/* Algebra and reductions alternate. At most n of each. Their lists
   reuse the expression compiler's scratch and the temporary holds. */
static int *stage_head(const plan *P, int s)
{
    return (s & 1 ? P->memo : P->mark) + s / 2;
}

static void plan_algebra(plan *P, int s)
{
    for (int i = *stage_head(P, s); i >= 0; i = P->hold[i]) {
        if (P->over[i] || P->late[i]) continue;
        if (kind(P, i) == XTX_OP_SOLVE && plan_solves(P, i, s)) continue;
        int j = P->partner[i];
        if (j >= 0 && pending(P, j) && !P->late[j] && prepare_pair(P, i, j, s)) {
            int fit = kind(P, i) == XTX_OP_PRODUCT ? i : j;
            int q = fit == i ? j : i;
            int at = begin(P, XTX_STEP_PREDICT);
            put(&P->out, fit);
            put(&P->out, q);
            if (projected_prediction(P, q)) put(&P->out, input(P, q, 1));
            end(P, at);
            finish(P, i);
            finish(P, j);
        } else run(P, i);
    }
}

static void plan_reductions(plan *P, int s)
{
    int at = begin(P, XTX_STEP_SCORES), x, y, w;
    /* The caller gets these rows anyway: their Gram matrix needs no query. */
    for (int i = *stage_head(P, s); i >= 0; i = P->hold[i])
        if (!P->over[i] && P->copy[i] < 0 && crossed(P, i, &x, &y, &w) && x == y && w == NONE &&
            x >= 0 && has(P, x, XTX_OP_REQUESTED)) { put(&P->out, i); put(&P->out, x); }
    end(P, at);
    int indexed = 0;
    /* Group projected readers of the same unweighted design. Original selectors live
       in the hosts, which restore the indexing and naming conventions. */
    for (int i = *stage_head(P, s); i >= 0; i = P->hold[i]) {
        if (P->over[i] || P->copy[i] >= 0 || kind(P, i) != XTX_OP_SELECTION ||
            P->graph[P->at[i]] == XTX_OP_SELECTION) continue;
        at = begin(P, XTX_STEP_SELECTION);
        int design = input(P, i, 0), diagonal = -1;
        put(&P->out, design);
        if (!indexed) {
            clear_lists(P);
            for (int j = P->n - 1; j >= 0; j--)
                if ((kind(P, j) == XTX_OP_SELECTION || kind(P, j) == XTX_OP_GRAM_DIAGONAL) && arity(P, j))
                    link_node(P, P->work, input(P, j, 0), j);
            indexed = 1;
        }
        for (int j = P->first[design]; j >= 0; j = P->work[j]) {
            if (!pending(P, j) || P->stage[j] != s || P->copy[j] >= 0) continue;
            /* Only factor designs share cell moments. Leave numeric dots,
               weighted diagonals and declined panels on their own paths. */
            if (kind(P, j) == XTX_OP_GRAM_DIAGONAL && !P->late[j] && !has(P, j, XTX_OP_DECLINED) &&
                arity(P, j) == 1 && type_of(P, design) == XTX_VALUE_DESIGN)
                diagonal = j;
            if (kind(P, j) != XTX_OP_SELECTION || P->graph[P->at[j]] == XTX_OP_SELECTION) continue;
            put(&P->out, j);
            P->over[j] = 1; /* Only an external, unweighted design is read. */
        }
        if (diagonal >= 0) {
            put(&P->out, diagonal);
            P->over[diagonal] = 1;
        }
        end(P, at);
    }
    /* A projected Gram that was not consumed in a panel still has a
       direct kernel. The host's original diag call needs the absent Gram. */
    for (int i = *stage_head(P, s); i >= 0; i = P->hold[i]) {
        if (P->over[i] || P->copy[i] >= 0 || P->late[i] ||
            kind(P, i) != XTX_OP_GRAM_DIAGONAL || P->graph[P->at[i]] == XTX_OP_GRAM_DIAGONAL) continue;
        at = begin(P, XTX_STEP_DIAGONAL);
        put(&P->out, i);
        put(&P->out, input(P, i, 0));
        put(&P->out, arity(P, i) == 2 ? input(P, i, 1) : NONE);
        end(P, at);
        finish(P, i);
    }
    at = begin(P, XTX_STEP_TOGETHER);
    for (int i = *stage_head(P, s); i >= 0; i = P->hold[i])
        if (!P->over[i] && P->copy[i] < 0 && !P->late[i] && kind(P, i) != XTX_OP_ROW_COUNT) put(&P->out, i);
    end(P, at);
    /* The sums above can have supplied the number of rows. */
    for (int i = *stage_head(P, s); i >= 0; i = P->hold[i])
        if (!P->over[i] && !P->late[i] && kind(P, i) == XTX_OP_ROW_COUNT) step(P, XTX_STEP_CALL, i, NONE);
    for (int i = *stage_head(P, s); i >= 0; i = P->hold[i])
        if (!P->over[i] && P->copy[i] >= 0) step(P, XTX_STEP_COPY, i, P->copy[i]);
    for (int i = *stage_head(P, s); i >= 0; i = P->hold[i]) if (!P->over[i] && !P->late[i]) finish(P, i);
}

/* Is there a product of a design in memory at this stage, whose operands could decide how it runs? */
static int asks_again(const plan *P, int s)
{
    int d, w, y;
    for (int i = *stage_head(P, s); i >= 0; i = P->hold[i])
        if (!P->over[i] && P->copy[i] < 0 && response(P, i, &d, &w, &y) && is_design(type_of(P, d))) return 1;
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
    count_uses(P, 0);
    plan_constants(P);
    plan_counts(P);
    int again = 0;
    if (!plain) {
        plan_row_programs(P);
        memset(P->hold, 0, (size_t) P->n * sizeof(int));
        again = plan_pairs(P);
        sweep(P);
        /* Partners share a stage, so running earlier stages cannot change a later pairing. */
        plan_predictions(P);
    }
    for (int i = 0; i < P->n && i <= P->max / 2; i++) P->mark[i] = P->memo[i] = -1;
    for (int i = P->n - 1; i >= 0; i--) if (pending(P, i)) {
        int *head = stage_head(P, P->stage[i]);
        P->hold[i] = *head;
        *head = i;
    }
    for (int s = 0; s <= P->max && P->n; s += 2) {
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

/* Requirements form a union over live readers. A scalar reduction of a
   diagonal needs the diagonal, whereas a sum of the whole matrix or a
   matrix action still needs every entry under host rounding rules. */
enum { DIAGONAL = 1, SELECTION = 2, FULL = 4, RETRY = 8 };

static int requirement(const plan *P, int i, int demand)
{
    if (arity(P, i) == 1) {
        switch (kind(P, i)) {
        case XTX_OP_DIAGONAL: return DIAGONAL | (has(P, i, XTX_OP_DECLINED) ? RETRY : 0);
        case XTX_OP_SELECTION: if (!has(P, i, XTX_OP_DECLINED)) return SELECTION; break;
        /* A transpose preserves the diagonal. The only producers
           accepting selections below are symmetric Grams. */
        case XTX_OP_TRANSPOSE: return demand;
        }
    }
    return FULL;
}

/* Can this producer satisfy every demand without materializing its result? */
static int projectable(const plan *P, int i, int demand)
{
    int n = arity(P, i), op = kind(P, i);
    if (op == XTX_OP_RIGHT_TRANSPOSE || op == XTX_OP_PRODUCT) {
        if (demand != DIAGONAL || n != 2) return 0;
        int d = input(P, i, 1);
        if (op == XTX_OP_PRODUCT) {
            if (d < 0 || has(P, d, XTX_OP_DONE) || kind(P, d) != XTX_OP_TRANSPOSE || arity(P, d) != 1) return 0;
            d = input(P, d, 0);
        }
        /* A deferred design may come from arbitrary host arithmetic.
           Check the concrete type in the executor before using it. */
        const xtx_value *v = known(P, d);
        return !v || is_local(v->type) || v->type == XTX_VALUE_SCALED;
    }
    demand &= ~RETRY;
    if (op == XTX_OP_GRAM) {
        if (n != 1 && !(n == 2 && demand == DIAGONAL)) return 0;
    } else if (op != XTX_OP_CROSS || n != 2 || input(P, i, 0) != input(P, i, 1)) return 0;
    int d = input(P, i, 0);
    return d < 0 && is_design(type_of(P, d));
}

/* Count readers after projection: a removed covariance no longer reads
   the left product, but each surviving diagonal does. Only a private,
   uncomputed product can be replaced by blocks from its two inputs. */
static void stream_products(plan *P)
{
    memset(P->use, 0, (size_t) P->n * sizeof(int));
    for (int i = 0; i < P->n; i++) if (P->stage[i] >= 0 && !has(P, i, XTX_OP_DONE)) {
        for (int j = 0; j < arity(P, i); j++) {
            int k = input(P, i, j);
            if (k >= 0) P->use[k]++;
        }
    }
    for (int i = 0; i < P->n; i++) {
        if (P->stage[i] < 0 || P->at[i] < 0) continue;
        if (kind(P, i) == CONTRACT_TRANSPOSE) {
            int t = P->graph[P->at[i] + 4];
            if (!P->use[t] && !has(P, t, XTX_OP_REQUESTED)) P->stage[t] = -1;
        } else if (kind(P, i) != XTX_OP_DIAGONAL || P->graph[P->at[i]] != XTX_OP_RIGHT_TRANSPOSE) continue;
        if (has(P, i, XTX_OP_KEEP_PRODUCT)) continue;
        int m = input(P, i, 0), d = input(P, i, 1);
        if (m < 0 || P->use[m] != 1 || has(P, m, XTX_OP_REQUESTED | XTX_OP_DONE) ||
            kind(P, m) != XTX_OP_PRODUCT || arity(P, m) != 2 || input(P, m, 0) != d) continue;
        const xtx_value *v = known(P, input(P, m, 1));
        const xtx_value *design = known(P, d);
        /* A deferred operand (e.g. solve) is still evaluated as written.
           The executor checks its type and shape once it is available. */
        if (v && (!is_number(v->type) || v->ndim != 2 || v->rows != v->cols ||
                  (design && v->cols != design->cols))) continue;
        P->op[i] = XTX_OP_DIAGONAL;
        P->at[i] = P->at[m];
        P->stage[m] = -1;
    }
}

/* The stage of each operation: -1 when nothing needs it, even for algebra, odd for sums over rows, which run at the
   same time as the others of their stage. */
static int schedule(plan *P)
{
    int *stage = P->stage, *demand = P->work, *source = P->memo;
    int projects = 0;
    for (int i = 0; i < P->n; i++) demand[i] = has(P, i, XTX_OP_REQUESTED) ? FULL : 0;
    for (int i = P->n - 1; i >= 0; i--) {
        stage[i] = demand[i] ? 0 : -1;
        if (!demand[i] || has(P, i, XTX_OP_DONE)) continue;
        int need = requirement(P, i, demand[i]);
        projects |= need != FULL;
        for (int j = 0; j < arity(P, i); j++) {
            int k = input(P, i, j);
            if (k >= 0) demand[k] |= need;
        }
    }
    /* Resolve transparent paths once in topological order. A declined
       contraction needs the original product. A declined Gram panel still
       has a direct diagonal kernel, so keep that projection. */
    if (projects) {
        int contractions = 0, *diagonal = P->use; /* scratch until stream_products */
        for (int i = 0; i < P->n; i++) {
            source[i] = -1;
            if (!demand[i] || has(P, i, XTX_OP_DONE)) continue;
            if (!(demand[i] & FULL)) {
                if (kind(P, i) == XTX_OP_TRANSPOSE && arity(P, i) == 1) {
                    int k = input(P, i, 0);
                    if (k >= 0) source[i] = source[k];
                } else if (projectable(P, i, demand[i])) {
                    source[i] = i;
                    diagonal[i] = -1;
                }
                if (source[i] >= 0) stage[i] = -1;
            }
            if (arity(P, i) != 1 ||
                (kind(P, i) != XTX_OP_DIAGONAL && kind(P, i) != XTX_OP_SELECTION)) continue;
            int k = input(P, i, 0);
            if (k < 0 || source[k] < 0) continue;
            int g = source[k];
            if (kind(P, g) == XTX_OP_RIGHT_TRANSPOSE || kind(P, g) == XTX_OP_PRODUCT) {
                /* diag(Z) and diag(t(Z)) read the same original Z. Make each
                   repeat read the first vector, before counting readers of
                   the left product. This edge also survives a plain retry. */
                if (diagonal[g] >= 0) {
                    P->at[i] = -1 - diagonal[g];
                    continue;
                }
                if (kind(P, g) == XTX_OP_PRODUCT) P->op[i] = CONTRACT_TRANSPOSE;
                diagonal[g] = i;
                contractions = 1;
            } else if (kind(P, i) == XTX_OP_DIAGONAL)
                P->op[i] = XTX_OP_GRAM_DIAGONAL;
            P->at[i] = P->at[g];
        }
        if (contractions) stream_products(P);
    }
    int repeat = 0;
    P->max = 0;
    for (int i = 0; i < P->n; i++) {
        if (stage[i] < 0 || has(P, i, XTX_OP_DONE)) continue;
        repeat |= has(P, i, XTX_OP_DROPPED);
        int ready = 0;
        for (int j = 0; j < arity(P, i); j++) if (input(P, i, j) >= 0 && stage[input(P, i, j)] > ready) ready = stage[input(P, i, j)];
        stage[i] = ready + (ready & 1) + reduces(P, i);
        if (stage[i] > P->max) P->max = stage[i];
    }
    return repeat != 0; /* A dropped value is needed again. */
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
    enum { PARTS = 12 };
    if (n < 0 || m < 0 || outsides < 0 || n > INT_MAX / 2 / PARTS) return NULL;
    if ((size_t) outsides >= SIZE_MAX / sizeof(int) - (size_t) n * PARTS) return NULL;
    int *mem = malloc(((size_t) n * PARTS + outsides + 1) * sizeof(int)), *out = NULL, pos = 0;
    if (!mem) return NULL;
    plan P = {.n = n, .recycle = recycle, .graph = graph, .state = state, .outside = outside, .value = value,
              .stage = stage, .at = mem, .copy = mem + n, .use = mem + 2 * (size_t) n, .over = mem + 3 * (size_t) n,
              .partner = mem + 4 * (size_t) n, .late = mem + 5 * (size_t) n, .work = mem + 6 * (size_t) n,
              .mark = mem + 7 * (size_t) n, .memo = mem + 8 * (size_t) n, .hold = mem + 9 * (size_t) n,
              .op = mem + 10 * (size_t) n, .first = mem + 11 * (size_t) n + outsides, .outsides = outsides};
    P.last_sum = -1;
    for (int i = 0; i < n; i++) {
        if (m - pos < 3 || graph[pos + 1] < 0 || graph[pos + 1] > 1 || graph[pos + 2] < 0 || graph[pos + 2] > m - pos - 3 ||
            state[i] < 0 || state[i] > 63 ||
            ((state[i] & XTX_OP_KEEP_PRODUCT) && graph[pos] != XTX_OP_DIAGONAL)) goto done;
        P.at[i] = pos;
        P.op[i] = graph[pos];
        if (P.op[i] == CONTRACT_TRANSPOSE) goto done;
        if (P.op[i] == XTX_OP_SUM) P.last_sum = i;
        for (int j = 0; j < graph[pos + 2]; j++)
            if (graph[pos + 3 + j] >= i || graph[pos + 3 + j] < -outsides) goto done;
        pos += 3 + graph[pos + 2];
    }
    for (int i = 0; i < outsides; i++) if (outside[i].type == XTX_VALUE_SCALED &&
        (outside[i].design >= 0 || outside[i].design < -outsides || outside[i].scale >= 0 || outside[i].scale < -outsides ||
         outside[-1 - outside[i].design].type == XTX_VALUE_SCALED)) goto done;
    if (pos != m) goto done;
    for (int plain = schedule(&P); ; plain = 1) {
        for (int i = 0; i < n; i++) {
            P.mark[i] = 0;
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
