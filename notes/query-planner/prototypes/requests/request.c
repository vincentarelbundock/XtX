/* Logical Gram coverage only. No arithmetic is reassociated or executed.
   Input is one stage of compatible, already validated, zero-based selectors.
   One operand ID always denotes the same columns, row order and scale.
   Each distinct weighting and arithmetic contract has its own key. */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>

typedef struct { int left, right, weight; } key;
typedef struct { int lo, hi; } span;  /* half open */
typedef enum { BOX, DIAGONAL, CELL } shape;
typedef struct {
    key product;
    shape kind;
    span a, b;
} region;

static int same(key x, key y)
{
    return x.left == y.left && x.right == y.right && x.weight == y.weight;
}

static int self(key x) { return x.left == x.right; }
static int contains(span a, span b) { return a.lo <= b.lo && b.hi <= a.hi; }
static int overlap(span a, span b) { return a.lo < b.hi && b.lo < a.hi; }
static int valid(span a, int p) { return 0 <= a.lo && a.lo <= a.hi && a.hi <= p; }

/* Only self-products proven symmetric can reverse axes. A separate product
   Y'WX is not automatically the transpose of the computed X'WY. */
static int covers(region x, region y)
{
    if (!same(x.product, y.product)) return 0;
    if (x.kind == DIAGONAL)
        return y.kind == DIAGONAL ||
               (y.kind == CELL && y.a.lo == y.b.lo);
    if (x.kind == CELL && y.kind != CELL) return 0;
    return (contains(x.a, y.a) && contains(x.b, y.b)) ||
        (self(x.product) && contains(x.a, y.b) && contains(x.b, y.a));
}

/* Preserve every consumer's original region and destination separately.
   'out' has space for n regions. Negative result means decline the batch.
   Only compact boxes and diagonals participate in containment scans.
   When integrated, reuse the core pair sorter for cells in each product. */
static int by_cell(const void *a, const void *b)
{
    const region *x = a, *y = b;
    int u[] = {x->product.left, x->product.right, x->product.weight, x->a.lo, x->b.lo};
    int v[] = {y->product.left, y->product.right, y->product.weight, y->a.lo, y->b.lo};
    for (int j = 0; j < 5; ++j) if (u[j] != v[j]) return u[j] < v[j] ? -1 : 1;
    return 0;
}

static int normalize(const region *in, int n, const int *width, int operands, region *out)
{
    int blocks = 0, first_cell = n;
    for (int i = 0; i < n; ++i) {
        region x = in[i];
        int l = x.product.left, r = x.product.right;
        if (l < 0 || l >= operands || r < 0 || r >= operands) return -1;
        int p = width[l], q = width[r];
        if (x.kind == DIAGONAL) {
            if (!self(x.product)) return -1;
            x.a = x.b = (span){0,p};
        } else if (x.kind != BOX && x.kind != CELL) return -1;
        if (!valid(x.a, p) || !valid(x.b, q)) return -1;
        if (x.a.lo == x.a.hi || x.b.lo == x.b.hi) continue;
        if (x.kind == CELL && (x.a.hi - x.a.lo != 1 || x.b.hi - x.b.lo != 1)) return -1;
        if (self(x.product) && (x.a.lo > x.b.lo ||
            (x.a.lo == x.b.lo && x.a.hi < x.b.hi))) {
            span tmp = x.a; x.a = x.b; x.b = tmp;
        }
        if (x.kind == CELL) {
            out[--first_cell] = x;
            continue;
        }
        int j = 0;
        while (j < blocks && !covers(out[j], x)) ++j;
        if (j < blocks) continue;
        for (j = 0; j < blocks;)
            if (covers(x, out[j])) out[j] = out[--blocks];
            else ++j;
        out[blocks++] = x;
    }
    if (first_cell == n) return blocks;
    qsort(out + first_cell, (size_t)(n - first_cell), sizeof(*out), by_cell);
    int used = blocks;
    for (int i = first_cell; i < n; ++i) {
        if (used > blocks && covers(out[used-1], out[i])) continue;
        int j = 0;
        while (j < blocks && !covers(out[j], out[i])) ++j;
        if (j == blocks) out[used++] = out[i];
    }
    return used;
}

/* A term pair only needs a moment if some output touches the pair.
   This predicate is also valid for split numeric blocks. */
static int touches(region x, key k, span a, span b)
{
    if (!same(x.product, k)) return 0;
    if (x.kind == DIAGONAL) return overlap(a, b);
    return (overlap(x.a, a) && overlap(x.b, b)) ||
        (self(k) && overlap(x.b, a) && overlap(x.a, b));
}

/* Candidate families. The real execution path must check eligibility and
   allocate workspace before publishing anything. */
typedef enum { DENSE, STRUCTURED, SPARSE } representation;
typedef enum { FALLBACK, DENSE_DIAG, SQUARED_CONTRASTS, ROW_DIAG,
               DENSE_BLOCK, NUMERIC_DOT, MOMENTS, ROWS } family;
static family route(region x, representation rep, int eligible, int tables_fit)
{
    if (!eligible) return FALLBACK;
    if (x.kind == DIAGONAL) {
        if (rep == DENSE) return DENSE_DIAG;
        if (rep == STRUCTURED && tables_fit) return SQUARED_CONTRASTS;
        return ROW_DIAG;
    }
    if (rep == DENSE) return x.kind == CELL ? NUMERIC_DOT : DENSE_BLOCK;
    if (rep == STRUCTURED && tables_fit) return MOMENTS;
    return ROWS;
}
