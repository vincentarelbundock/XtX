/* PROTOTYPE of c/src/plan.c. */
#include <stdlib.h>
#include <string.h>
#include "plan.h"

typedef struct {
    int n, nx, *at, *uses, *memo, *inside, *reach;
    const int *graph, *stage;
    const xtx_value *outside, *done;
    int *taken; /* the plan that computes an operation, -1 for none */
} graph;
/* A value inside of a program: its instruction, and what it is. */
typedef struct { int step, type, ndim; } term;
typedef struct { graph *G; xtx_tile_plan *p; xtx_len n, k; int mark, ndim[XTX_EXPR_MAX], type[XTX_EXPR_MAX]; } program;

static int kind(const graph *G, int i) { return G->graph[G->at[i]]; }
static int flags(const graph *G, int i) { return G->graph[G->at[i] + 1]; }
static int arity(const graph *G, int i) { return G->graph[G->at[i] + 2]; }
static int input(const graph *G, int i, int j) { return G->graph[G->at[i] + 3 + j]; }
/* The value behind a number, NULL for an operation that is not done. */
static const xtx_value *value(const graph *G, int i)
{
    if (i < 0) return &G->outside[-1 - i];
    return flags(G, i) & XTX_OP_DONE ? &G->done[i] : NULL;
}
static int is_design(const graph *G, int i)
{
    const xtx_value *v = value(G, i);
    return v && v->type == XTX_VALUE_DESIGN;
}
/* Follow operations that return their input. */
static int same(const graph *G, int i)
{
    while (i >= 0 && !value(G, i) && kind(G, i) == XTX_OP_SAME && arity(G, i) == 1) i = input(G, i, 0);
    return i;
}

static int emit(program *P, int op, int a, int b, int type, int ndim, term *out)
{
    int s = P->p->nodes;
    if (s == XTX_EXPR_MAX) return 0;
    P->p->program[3 * s] = op;
    P->p->program[3 * s + 1] = a;
    P->p->program[3 * s + 2] = b;
    P->type[s] = type;
    P->ndim[s] = ndim;
    P->p->nodes++;
    *out = (term) {s, type, ndim};
    return 1;
}

/* The instructions of a row expression. Zero when a program cannot give what the host gives. */
static int compile(program *P, int i, int depth, term *out)
{
    graph *G = P->G;
    const xtx_value *v = value(G, i);
    if (v) {
        int col = v->ndim == 2 && v->cols == 1;
        if (v->type < XTX_VALUE_DOUBLE || (v->ndim && v->rows != P->n) || (v->ndim == 2 && !col)) return 0;
        for (int j = 0; j < P->p->nodes; j++) /* (the same operand, once) */
            if (P->p->program[3 * j] == XTX_EXPR_INPUT && P->p->input[P->p->program[3 * j + 1]] == i) {
                *out = (term) {j, P->type[j], P->ndim[j]};
                return 1;
            }
        if (P->p->inputs == XTX_EXPR_MAX) return 0;
        P->p->input[P->p->inputs] = i;
        return emit(P, XTX_EXPR_INPUT, P->p->inputs++, -1, v->type, v->ndim, out);
    }
    if (G->inside[i] == P->mark) {
        int s = G->memo[i];
        *out = (term) {s, P->type[s], P->ndim[s]};
        return 1;
    }
    int op = kind(G, i), n = arity(G, i);
    term a, b;
    if (depth++ > XTX_EXPR_MAX || G->taken[i] >= 0 || G->stage[i] != 0) return 0;
    if (op == XTX_OP_SAME && n == 1) {
        if (!compile(P, input(G, i, 0), depth, out)) return 0;
    } else if (op == XTX_OP_PRODUCT && n == 2 && input(G, i, 0) == P->p->design) {
        int c = same(G, input(G, i, 1));
        const xtx_value *u = value(G, c);
        if (!u || (u->type != XTX_VALUE_DOUBLE && u->type != XTX_VALUE_INTEGER) || !u->ndim || u->rows != P->k || (u->ndim == 2 && u->cols != 1) ||
            (P->p->coef != 2 * G->n && P->p->coef != c)) return 0;
        P->p->coef = c;
        if (!emit(P, XTX_EXPR_ETA, -1, -1, XTX_VALUE_DOUBLE, u->ndim, out)) return 0;
    } else if (op >= XTX_EXPR_NEG && op <= XTX_EXPR_SIGN) {
        if (n != 1 || !compile(P, input(G, i, 0), depth, &a) || !a.ndim || a.type != XTX_VALUE_DOUBLE ||
            !emit(P, op, a.step, -1, a.type, a.ndim, out)) return 0;
    } else if ((op >= XTX_EXPR_ADD && op <= XTX_EXPR_POW) || op == XTX_EXPR_LT) {
        if (n != 2 || !compile(P, input(G, i, 0), depth, &a) || !compile(P, input(G, i, 1), depth, &b)) return 0;
        /* A vector with a column is a matrix in NumPy, and the arithmetic of integers can overflow. */
        if ((!a.ndim && !b.ndim) || (a.ndim && b.ndim && a.ndim != b.ndim) ||
            (a.type != XTX_VALUE_DOUBLE && b.type != XTX_VALUE_DOUBLE)) return 0;
        if (!emit(P, op, a.step, b.step, op == XTX_EXPR_LT ? XTX_VALUE_LOGICAL : XTX_VALUE_DOUBLE,
                  a.ndim ? a.ndim : b.ndim, out)) return 0;
    } else return 0;
    G->memo[i] = out->step;
    G->inside[i] = P->mark;
    return 1;
}

/* The first sum that needs what the program computes, or -1. */
static int related(graph *G, const int *sums, int ns, int mark)
{
    for (int i = 0, k = 0; k < ns; i++) {
        int found = G->inside[i] == mark;
        for (int j = 0; j < arity(G, i) && !found && !value(G, i); j++) found = input(G, i, j) >= 0 && G->reach[input(G, i, j)];
        G->reach[i] = found;
        if (i != sums[k]) continue;
        if (found && G->taken[i] < 0) return i;
        k++;
    }
    return -1;
}

static int numeric(term t) { return t.ndim && (t.type == XTX_VALUE_DOUBLE || t.type == XTX_VALUE_INTEGER); }

/* X' diag(w) X, in the forms crossprod(X, weights = w), X' (w * X) and X' X: the operation that scales, or -1. */
static int gram(const graph *G, int i, int *design, int *weight, int *scale)
{
    int op = kind(G, i);
    *scale = *weight = G->n; /* (none) */
    if (arity(G, i) < 1 || !is_design(G, *design = input(G, i, 0))) return 0;
    if (op == XTX_OP_GRAM) {
        if (arity(G, i) > 1) *weight = input(G, i, 1);
        return 1;
    }
    if (op != XTX_OP_CROSS || arity(G, i) != 2) return 0;
    int y = input(G, i, 1);
    if (y == *design) return 1;
    if (y < 0 || value(G, y) || kind(G, y) != XTX_EXPR_MUL || arity(G, y) != 2) return 0;
    for (int j = 0; j < 2; j++)
        if (input(G, y, j) == *design) {
            *weight = input(G, y, 1 - j);
            *scale = y;
            return 1;
        }
    return 0;
}

static int try_plan(graph *G, int a, int b, const int *sums, int ns, int mark, int number, xtx_tile_plan *p)
{
    int none = G->n, design = 0, weight = none, scale = none, sum;
    if (a >= 0) {
        gram(G, a, &design, &weight, &scale);
        if (weight == none || design != input(G, b, 0)) return 0;
        if (scale != none && G->taken[scale] >= 0) return 0;
    }
    const xtx_value *X = value(G, input(G, b, 0));
    program P = {.G = G, .p = p, .n = X->rows, .k = X->cols, .mark = mark};
    term w = {-1, 0, 0}, y, s = {-1, 0, 0};
    p->gram = a; p->cross = b; p->design = input(G, b, 0); p->coef = 2 * none; p->nodes = p->inputs = 0;
    if (scale != none) G->inside[scale] = mark;
    if (a >= 0 && (!compile(&P, weight, 0, &w) || !numeric(w))) return 0;
    if (!compile(&P, input(G, b, 1), 0, &y) || !numeric(y)) return 0;
    if (a < 0 && P.p->nodes == P.p->inputs) return 0; /* (nothing to compute with X' y alone) */
    sum = related(G, sums, ns, mark);
    if (sum >= 0 && (!compile(&P, input(G, sum, 0), 0, &s) || !s.ndim || s.type != XTX_VALUE_DOUBLE)) return 0;
    /* What a program computes is not kept: nothing else may need it. */
    for (int i = 0; i < none; i++) if (G->inside[i] == mark) {
        int uses = G->uses[i];
        if (flags(G, i) & XTX_OP_REQUESTED) return 0;
        for (int k = 0; k < none; k++) if (G->inside[k] == mark || k == a || k == b || k == sum)
            for (int j = 0; j < arity(G, k); j++) uses -= input(G, k, j) == i;
        if (uses) return 0;
    }
    p->sum = sum; p->g = y.step; p->h = w.step; p->total = s.step; p->column = y.ndim == 2;
    if (p->coef == 2 * none) p->coef = none;
    for (int i = 0; i < none; i++) if (G->inside[i] == mark) G->taken[i] = number;
    if (a >= 0) G->taken[a] = number;
    if (sum >= 0) G->taken[sum] = number;
    G->taken[b] = number;
    return 1;
}

int xtx_plan(int n, int m, const int *rec, int nx, const xtx_value *outside, const xtx_value *done, int *stage,
             int *by, xtx_tile_plan *plan)
{
    if (n < 0 || m < 0 || nx < 0) return -1;
    size_t len = (size_t) n + 1;
    int *work = malloc((7 * len + (size_t) m) * sizeof(int)), count = 0, mark = 1, pos = 0, ok = 0;
    graph G = {n, nx, work, work + len, work + 2 * len, work + 3 * len, work + 6 * len, rec, stage, outside, done, by};
    int *list = work + 4 * len, *sums = work + 5 * len, *old = work + 7 * len, nc = 0, ns = 0, k = 0;
    if (!work) goto end;
    for (int i = 0; i < n; i++) by[i] = -1;
    for (int i = 0; i < n; i++) { /* (check, and write the graph of xtx_graph_schedule()) */
        if (m - pos < 3 || rec[pos + 2] < 0 || rec[pos + 2] > m - pos - 3) goto end;
        G.at[i] = pos;
        G.uses[i] = G.inside[i] = 0;
        int is_done = rec[pos + 1] & XTX_OP_DONE, at = k + 1;
        old[k++] = (rec[pos + 1] & XTX_OP_REDUCES && !is_done) | (rec[pos + 1] & XTX_OP_REQUESTED);
        old[k++] = 0;
        for (int j = 0; j < rec[pos + 2]; j++) {
            int d = rec[pos + 3 + j];
            if (d >= i || d < -nx) goto end;
            if (d >= 0 && !is_done) { old[k++] = d; old[at]++; }
        }
        pos += 3 + rec[pos + 2];
    }
    if (pos != m || !xtx_graph_schedule(n, k, old, stage)) goto end;
    for (int i = 0; i < n; i++) if (stage[i] >= 0 && !(flags(&G, i) & XTX_OP_DONE)) {
        for (int j = 0; j < arity(&G, i); j++) if (input(&G, i, j) >= 0) G.uses[input(&G, i, j)]++;
        if (stage[i] != 1) continue;
        if (kind(&G, i) == XTX_OP_SUM && arity(&G, i) == 1) sums[ns++] = i;
        if ((kind(&G, i) == XTX_OP_CROSS || kind(&G, i) == XTX_OP_GRAM) && arity(&G, i) && is_design(&G, input(&G, i, 0))) list[nc++] = i;
    }
    ok = 1;
    /* A Gram matrix with a right hand side first, then a right hand side, with a sum or alone. */
    for (int pass = 0; pass < 2; pass++) for (int i = 0; i < nc; i++) {
        int x, w, s, a = list[i];
        if (by[a] >= 0 || (pass == 0 && !gram(&G, a, &x, &w, &s))) continue;
        for (int j = 0; j < (pass ? 1 : nc); j++) {
            int b = pass ? a : list[j], x2, w2, s2;
            if (b == a && !pass) continue;
            if (by[b] >= 0 || kind(&G, b) != XTX_OP_CROSS || arity(&G, b) != 2 || gram(&G, b, &x2, &w2, &s2)) continue;
            if (try_plan(&G, pass ? -1 : a, b, sums, ns, mark++, count, &plan[count])) { count++; break; }
        }
    }
end:
    free(work);
    return ok ? count : -1;
}
