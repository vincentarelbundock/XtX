/* Random graphs for xtx_plan(), the planner of design_fuse() (c/src/plan.c): make fuzz-plan.

   Each graph is planned as a host does it (r/R/graph.R, python/src/XtX/_graph.py): the steps are followed without data,
   some are refused, and the graph is planned again until nothing is missing. Checked: the inputs of each step are there,
   no operation is computed twice, what was requested is computed, a program over rows reads its own instructions, integers
   are not multiplied in double, and a block of n operations has at most 3n + 1 plans. One graph in four is then damaged,
   which must not crash.

   The graphs are of three sorts: any operations at all; those that the planner has passes for; and few vectors, integers
   among them, with many products of one design. The value of an operation has the same type each time it is computed:
   otherwise a planner that goes around in circles gets out by luck. The sanitizers of the make target do not see a read
   of memory that was never set: valgrind does (build without them, 60000 graphs in a minute).

   Usage: fuzz-plan [graphs [seed]] */
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "xtx_core.h"

enum { MOST = 14, OUTSIDE = 10, NONE = XTX_PLAN_NONE };
enum { D = -1, DENSE = -2, X_VECTOR = -3, BETA = -5, NUMBER = -6, WHOLE = -7, MATRIX = -8 };

static const xtx_value outside[OUTSIDE] = {
    {XTX_VALUE_DESIGN, 2, 100, 3, 0, 0}, {XTX_VALUE_DENSE, 2, 100, 3, 0, 0}, {XTX_VALUE_DOUBLE, 1, 100, 1, 0, 0},
    {XTX_VALUE_SCALED, 2, 100, 3, D, X_VECTOR}, {XTX_VALUE_DOUBLE, 1, 3, 1, 0, 0}, {XTX_VALUE_DOUBLE, 0, 1, 1, 0, 0},
    {XTX_VALUE_INTEGER, 1, 100, 1, 0, 0}, {XTX_VALUE_DOUBLE, 2, 100, 2, 0, 0}, {XTX_VALUE_LOGICAL, 1, 100, 1, 0, 0},
    {XTX_VALUE_DOUBLE, 2, 3, 3, 0, 0}};

static unsigned long long seed = 1, start;
static long graph_number, steps_seen[XTX_STEP_STREAM+1], repeated;
static int n, m, plans, graph[MOST * 8], at[MOST], state[MOST], stage[MOST];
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
    printf("%s: %d (graph %ld of seed %llu, plan %d)\n", what, i, graph_number, start, plans);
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
    int k = draw(XTX_OP_ROW_SCALE + 1), inputs = draw(8) ? 1 + draw(2) : draw(4);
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
    switch (i ? few ? PICK(1, 1, 1, 2, 3, 4, 4, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15) : draw(16) : 0) {
        case 0: operation(i, XTX_OP_PRODUCT, 2, d, draw(4) ? BETA : -10); vector = 1; break;
        case 1: operation(i, few ? PICK(XTX_EXPR_MUL, XTX_EXPR_ADD) : XTX_EXPR_ADD + draw(5), 2, v, u); vector = 1; break;
        case 2: operation(i, XTX_EXPR_NEG + draw(9), 1, v, 0); vector = 1; break;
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
        case 11: operation(i, XTX_OP_COLSUM, 1, d, 0); break;
        case 12: operation(i, PICK(XTX_OP_DIAGONAL, XTX_OP_SELECTION), 1, i - 1, 0); break;
        case 14: operation(i, XTX_OP_RIGHT_TRANSPOSE, 2, i - 1, d); break;
        case 15: operation(i, XTX_OP_TRANSPOSE, 1, i - 1, 0); break;
        case 13: operation(i, XTX_OP_SOLVE, 2, 0, v); break;
    }
    if (vector) vectors[(*nv)++] = i;
    state[i] = few ? kind(i) >= XTX_OP_CROSS && draw(5) : draw(3) == 0;
}

static int has(int i, int what) { return (state[i] & what) != 0; }

static const xtx_value *known(int i) { return i < 0 ? outside - 1 - i : has(i, XTX_OP_DONE) ? value + i : NULL; }

static int whole(int i) { return known(i) && known(i)->type != XTX_VALUE_DOUBLE; }

/* Follow a plan. Returns whether the rest needs another one. */
static int follow(const int *p, int size, xtx_value *first, int *computed, int integers)
{
#define NEED(x, why) do { int need = (x); if (need != NONE && !known(need)) fail(why, need, p, size); } while (0)
#define INPUTS(o) for (int in = 0; in < arity(o); in++) NEED(input(o, in), "an input is missing")
    for (int k = 1; k < size; k += p[k] + 1) {
        const int step = p[k + 1], *a = p + k + 2, len = p[k] - 1;
        int set[MOST * 2], sets = 0, own = 0; /* what the step computes, and how much of it to plan apart if refused */
        steps_seen[step]++;
        switch (step) {
            case XTX_STEP_AGAIN: return 1;
            case XTX_STEP_SELECTION:
                NEED(a[0], "missing selection design");
                for (int j = 1; j < len; j++) {
                    int op = kind(a[j]);
                    if (op != XTX_OP_SELECTION && (j == 1 || j != len - 1 ||
                        (op != XTX_OP_DIAGONAL && op != XTX_OP_GRAM_DIAGONAL)))
                        fail("invalid selection reader", a[j], p, size);
                    set[sets++] = a[j];
                }
                own = sets - (kind(a[len - 1]) != XTX_OP_SELECTION);
                break;
            case XTX_STEP_STREAM:
            case XTX_STEP_CONTRACTION:
                NEED(a[1], "missing left matrix"); NEED(a[2], "missing right design");
                set[sets++] = a[0];
                own = 1;
                break;
            case XTX_STEP_DIAGONAL:
                NEED(a[1], "missing diagonal design"); NEED(a[2], "missing diagonal weights");
                set[sets++] = a[0];
                break;
            case XTX_STEP_PANEL: {
                NEED(a[0], "missing panel design"); NEED(a[1], "missing coefficients");
                int n = a[3], k = a[2], offset = 4 + 4*n;
                if (n < 2 || n > MOST || offset + k > len) fail("bad panel", -1, p, size);
                for (int j = 0; j < k; j++) NEED(a[offset+j], "missing panel input");
                int nodes = (len - offset - k) / 3;
                for (int j = 0; j < n; j++) {
                    int root = a[4+2*n+j], op = a[4+n+j];
                    if (root >= nodes || root < -1 || (root == -1 && op != XTX_OP_COLSUM && op != XTX_OP_GRAM_DIAGONAL))
                        fail("bad panel root", a[4+j], p, size);
                    set[sets++] = a[4+j];
                }
                own = sets;
                break;
            }
            case XTX_STEP_ROWS: {
                int off = 12 + 3*a[11], nodes = (len - off - a[10]) / 3;
                if (a[5] < 0 || a[5] >= nodes || a[6] >= nodes || a[7] >= nodes) fail("no such instruction", a[1], p, size);
                NEED(a[3], "the design is missing");
                NEED(a[4], "the coefficients are missing");
                for (int j = 0; j < a[10]; j++) NEED(a[off + j], "an input of the program is missing");
                for (int j = 0; j < a[11]; j++) {
                    int root = a[12 + a[11] + j];
                    if (root < 0 || root >= nodes) fail("bad register", a[1], p, size);
                    set[sets++] = a[12+j];
                }
                for (int j = 0; j < 3; j++) if (a[j] >= 0) set[sets++] = a[j];
                own = sets;
                break;
            }
            case XTX_STEP_GRAM:
                NEED(a[1], "the design is missing");
                NEED(a[2], "the weights are missing");
                set[sets++] = a[0];
                own = 1;
                for (int j = 3; j < len; j += 3) {
                    int y = a[j + 1], right = kind(a[j]) == XTX_OP_CROSS ? input(a[j], 1) : -1;
                    NEED(y, "a response is missing");
                    set[sets++] = a[j];
                    if (right >= 0 && right != y && !known(right) && kind(right) == XTX_EXPR_MUL && a[2] != NONE &&
                        whole(y) && whole(a[2])) fail("a product of integers in double", a[j], p, size);
                }
                break;
            case XTX_STEP_PREDICT:
                INPUTS(a[0]);
                if (len == 3) {
                    NEED(a[2], "the projected prediction matrix is missing");
                    own = 1; /* the diagonal can still stream on retry */
                } else {
                    INPUTS(a[1]);
                    own = 2;
                }
                set[sets++] = a[0];
                set[sets++] = a[1];
                break;
            case XTX_STEP_SOLVE:
                for (int j = 0; j < len; j++) {
                    if (len < 2 || kind(a[j]) != XTX_OP_SOLVE || arity(a[j]) != 2 ||
                        input(a[j], 0) != input(a[0], 0)) fail("invalid solve group", a[j], p, size);
                    INPUTS(a[j]);
                    set[sets++] = a[j];
                }
                break;
            case XTX_STEP_CALL: INPUTS(a[0]); set[sets++] = a[0]; break;
            case XTX_STEP_SCORES: for (int j = 1; j < len; j += 2) NEED(a[j], "the scores are missing"); break;
            case XTX_STEP_TOGETHER: for (int j = 0; j < len; j++) { INPUTS(a[j]); set[sets++] = a[j]; } break;
            case XTX_STEP_COPY:
                NEED(a[1], "the original is missing");
                if ((kind(a[0]) == XTX_OP_GRAM || kind(a[0]) == XTX_OP_GRAM_DIAGONAL) && arity(a[0]) == 2 &&
                    input(a[0], 1) == NUMBER && kind(a[1]) != XTX_OP_GRAM) fail("weights that nothing checks", a[0], p, size);
                set[sets++] = a[0];
                own = 1;
                break;
            case XTX_STEP_DROP:
                for (int j = 0; j < len; j++) {
                    if (!has(a[j], XTX_OP_DONE) || has(a[j], XTX_OP_REQUESTED)) fail("nothing to drop", a[j], p, size);
                    state[a[j]] = (state[a[j]] & ~(XTX_OP_DONE | XTX_OP_FRESH)) | XTX_OP_DROPPED;
                }
                break;
            case XTX_STEP_COLLECT: for (int j = 0; j < len; j++) NEED(a[j], "a result is missing"); break;
        }
        if (own && !draw(4)) {
            for (int j = 0; j < own; j++) state[set[j]] |= step == XTX_STEP_STREAM ? XTX_OP_KEEP_PRODUCT : XTX_OP_DECLINED;
            return 1;
        }
        for (int j = 0; j < sets; j++) {
            int i = set[j];
            if (has(i, XTX_OP_DONE)) fail("computed while it is there", i, p, size);
            if (computed[i]++) repeated++;
            if (computed[i] > 2) fail("computed three times", i, p, size);
            state[i] |= XTX_OP_DONE | XTX_OP_FRESH;
            if (!first[i].rows) {
                first[i] = integers && kind(i) <= XTX_OP_SAME ? outside[-1 - WHOLE] : outside[draw(OUTSIDE)];
                if (first[i].type == XTX_VALUE_SCALED) first[i].type = XTX_VALUE_COMBINED;
            }
            value[i] = first[i];
        }
    }
    return 0;
}

/* Identical dimensions do not imply identical broadcasting. A plain
   matrix consumes a vector of weights in R, a column in NumPy. */
static void check_weight_views(void)
{
    for (int recycle = 0; recycle <= 1; recycle++) for (int view = 0; view <= 1; view++) {
        n = 6;
        m = 0;
        operation(0, XTX_OP_PRODUCT, 2, DENSE, BETA);
        operation(1, recycle ? XTX_OP_VECTOR : XTX_OP_COLUMN, 1, 0, 0);
        operation(2, XTX_EXPR_PLOGIS, 1, 0, 0);
        operation(3, XTX_OP_ROW_SCALE, 2, DENSE, view ? 1 : 0);
        operation(4, XTX_OP_CROSS, 2, DENSE, 3);
        operation(5, XTX_OP_CROSS, 2, DENSE, 2);
        memset(state, 0, sizeof state);
        state[2] = state[4] = state[5] = XTX_OP_REQUESTED;
        int size = 0, found = 0;
        int *p = xtx_plan(n, m, graph, state, OUTSIDE, outside, value, recycle, stage, &size);
        if (!p) fail("no weight plan", 0, NULL, 0);
        for (int k = 1; k < size; k += p[k] + 1) {
            if (p[k+1] != XTX_STEP_ROWS || p[k+2] != 4) continue;
            const int *a = p + k + 2;
            if (a[11] != 1 || a[12] != 2 || a[14] != 1 + recycle)
                fail("wrong projection rank", 2, p, size);
            found++;
        }
        if (found != view) fail("wrong row scaling", 3, p, size);
        free(p);
    }
}

/* A scalar is broadcast only for the row expression using it.
   A separate sum of that same scalar must not be a panel reduction. */
static void check_scalar_sum(void)
{
    n = 5;
    m = 0;
    operation(0, XTX_OP_SAME, 1, NUMBER, 0);
    operation(1, XTX_EXPR_MUL, 2, X_VECTOR, 0);
    operation(2, XTX_OP_CROSS, 2, DENSE, 1);
    operation(3, XTX_OP_COLSUM, 1, DENSE, 0);
    operation(4, XTX_OP_SUM, 1, 0, 0);
    memset(state, 0, sizeof state);
    state[2] = state[3] = state[4] = XTX_OP_REQUESTED;
    int size = 0;
    int *p = xtx_plan(n, m, graph, state, OUTSIDE, outside, value, 0, stage, &size);
    if (!p) fail("no scalar plan", 0, NULL, 0);
    for (int k = 1; k < size; k += p[k] + 1) if (p[k+1] == XTX_STEP_PANEL) {
        const int *a = p + k + 2;
        for (int j = 0; j < a[3]; j++) if (a[4+j] == 4) fail("scalar in panel", 4, p, size);
    }
    free(p);
}

int main(int argc, char **argv)
{
    long graphs = argc > 1 ? atol(argv[1]) : 3000000;
    if (argc > 2) seed = strtoull(argv[2], NULL, 10);
    if (!seed) seed = 1;
    start = seed;
    check_weight_views();
    check_scalar_sum();
    int most = 0;
    for (graph_number = 0; graph_number < graphs; graph_number++) {
        int any = draw(2), few = draw(3) ? 0 : 1 + draw(2), integers = draw(2), recycle = draw(2), again = 1, size = 0;
        int vectors[MOST], scaled[MOST], nv = 0, ns = 0, computed[MOST] = {0};
        xtx_value first[MOST];
        memset(first, 0, sizeof first);
        memset(value, 0, sizeof value);
        n = 1 + draw(MOST);
        m = 0;
        for (int i = 0; i < n; i++) {
            if (any) draw_any(i);
            else draw_product(i, few, vectors, &nv, scaled, &ns);
            if (!few && !draw(12)) { /* (from an earlier request) */
                state[i] |= XTX_OP_REQUESTED | XTX_OP_DONE;
                first[i] = value[i] = outside[-1 - PICK(D, X_VECTOR, NUMBER, WHOLE, MATRIX)];
            }
        }
        /* Exercise both reader orders and refusal of a shared traversal. */
        if (n >= 3 && !draw(32)) {
            m = at[n-3];
            int first_diag = draw(2);
            operation(n-3, XTX_OP_GRAM, 1, D, 0);
            operation(n-2, first_diag ? XTX_OP_DIAGONAL : XTX_OP_SELECTION, 1, n-3, 0);
            operation(n-1, first_diag ? XTX_OP_SELECTION : XTX_OP_DIAGONAL, 1, n-3, 0);
            state[n-3] = 0;
            state[n-2] = state[n-1] = XTX_OP_REQUESTED;
            memset(value + n-3, 0, 3 * sizeof(*value));
            memset(first + n-3, 0, 3 * sizeof(*first));
        }
        for (plans = 0; again;) {
            int *p = xtx_plan(n, m, graph, state, OUTSIDE, outside, value, recycle, stage, &size);
            if (!p) fail("no plan", 0, NULL, 0);
            if (++plans > 3 * n + 1) fail("too many plans", plans, p, size);
            again = follow(p, size, first, computed, integers);
            free(p);
        }
        if (plans > most) most = plans;
        for (int i = 0; i < n; i++)
            if (has(i, XTX_OP_REQUESTED) && !has(i, XTX_OP_DONE)) fail("requested, not computed", i, NULL, 0);
        if (!draw(4)) {
            graph[draw(m)] = draw(2) ? draw(60) - 10 : (int) seed;
            free(xtx_plan(n, m, graph, state, OUTSIDE, outside, value, recycle, stage, &size));
        }
    }
    printf("%ld graphs, at most %d plans, %ld operations computed again\n", graphs, most, repeated);
    for (int k = XTX_STEP_AGAIN; k <= XTX_STEP_STREAM; k++) printf("%s %ld  ", xtx_plan_name(2, k), steps_seen[k]);
    puts("");
    return 0;
}
