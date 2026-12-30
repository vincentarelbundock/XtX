/* PROTOTYPE of c/src/plan.c: the plan of a block, from numbers only. */
#ifndef XTX_PLAN_H
#define XTX_PLAN_H
#include "xtx_core.h"

/* The kinds of operations. 1 to 17 are the arithmetic of the row programs (XTX_EXPR_*), except XTX_EXPR_ETA and
   XTX_EXPR_INPUT, which a host never records. */
enum {
    XTX_OP_HOST = 0,            /* any other operation: only the host knows what it does */
    XTX_OP_SAME = 32,           /* its input, unchanged */
    XTX_OP_PRODUCT,             /* X B, X a design */
    XTX_OP_CROSS,               /* X' Y, X a design; Y can be a design or an expression */
    XTX_OP_GRAM,                /* X' diag(w) X */
    XTX_OP_SUM                  /* the sum of all elements */
};
enum { XTX_OP_REDUCES = 1, XTX_OP_REQUESTED = 2, XTX_OP_DONE = 4 };

/* A value that a host has, by its number: an operand from outside of the block (inputs -1, -2, ...). */
enum { XTX_VALUE_OTHER, XTX_VALUE_DESIGN, XTX_VALUE_DOUBLE, XTX_VALUE_INTEGER, XTX_VALUE_LOGICAL };
typedef struct { int type, ndim; xtx_len rows, cols; } xtx_value;

/* One pass over the rows of a design: X' diag(h) X (operation gram or -1), X' g (cross) and the sum (sum or -1).
   input[] are the operands of the program, as in the graph: negative from outside, else an operation that is done. */
typedef struct {
    int gram, cross, sum, design, coef, column;
    int nodes, inputs, g, h, total;
    int program[3 * XTX_EXPR_MAX], input[XTX_EXPR_MAX];
} xtx_tile_plan;

/* graph: for each of the n operations its kind, its flags, the number of its inputs and the inputs. `done` has the
   values of the operations with XTX_OP_DONE. Fills the stages (as xtx_graph_schedule()), at most n plans, and
   by[i], the plan that computes operation i (-1: the host does, or nobody needs it).
   Returns the number of plans, or -1 for a malformed graph or when memory runs out. */
int xtx_plan(int n, int m, const int *graph, int nx, const xtx_value *outside, const xtx_value *done, int *stage,
             int *by, xtx_tile_plan *plan);
#endif
