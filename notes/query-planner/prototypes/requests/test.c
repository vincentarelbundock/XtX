#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include "request.c"

static region full(key k, const int *width)
{
    return (region){k, BOX, {0,width[k.left]}, {0,width[k.right]}};
}
static region diagonal(key k) { return (region){k, DIAGONAL, {0,0}, {0,0}}; }
static region cell(key k, int i, int j) { return (region){k,CELL,{i,i+1},{j,j+1}}; }

static const key x = {0,0,0};
static void examples(void)
{
    int w[] = {32,1,31};
    key y = {1,1,0}, xy = {0,1,0}, xz = {0,2,0}, yx = {1,0,0}, weighted = {0,0,1};
    region a[] = {diagonal(x), full(xy,w), full(xz,w), cell(x,2,3), full(y,w),
                  full(x,w), full(xy,w)};
    region out[10];
    int n = normalize(a,7,w,3,out);
    assert(n == 4);
    size_t entries = 0;
    for (int i = 0; i < n; ++i) {
        assert(out[i].kind == BOX);
        entries += (size_t)out[i].a.hi * out[i].b.hi;
    }
    assert(entries == 2049);
    printf("mixed response request: %zu output entries, %d blocks, 4096 augmented entries\n",entries,n);
    region b[] = {full(xy,w), full(yx,w), diagonal(weighted), full(x,w)};
    assert(normalize(b,4,w,3,out) == 4);
    region col = {x,BOX,{0,32},{2,3}};
    region c[] = {cell(x,3,2),cell(x,8,4),col,cell(x,4,8),diagonal(x),cell(x,4,4)};
    assert(normalize(c,6,w,3,out) == 3);
    assert(out[2].kind == CELL && out[2].a.lo == 4 && out[2].b.lo == 8);
    region bad[] = {cell(x,32,1), diagonal(xy),cell(x,-1,2)};
    for (int i = 0; i < 3; ++i) assert(normalize(bad+i,1,w,3,out) == -1);
    int empty[] = {0};
    region d = diagonal(x);
    assert(normalize(&d,1,empty,1,out) == 0);
    int wide[] = {INT_MAX};
    region huge[] = {d, {x,BOX,{0,INT_MAX},{3,5}}, cell(x,4,INT_MAX-1)};
    assert(normalize(huge,3,wide,1,out) == 2);
    assert(out[0].kind == DIAGONAL && out[1].kind == BOX);
    assert(route(d,DENSE,1,0) == DENSE_DIAG);
    assert(route(d,STRUCTURED,1,1) == SQUARED_CONTRASTS);
    assert(route(d,STRUCTURED,1,0) == ROW_DIAG);
    assert(route(d,SPARSE,1,1) == ROW_DIAG);
    assert(route(c[0],DENSE,1,0) == NUMERIC_DOT);
    assert(route(col,DENSE,1,0) == DENSE_BLOCK);
    assert(route(col,STRUCTURED,1,1) == MOMENTS);
    assert(route(col,STRUCTURED,1,0) == ROWS);
    assert(route(col,SPARSE,1,1) == ROWS);
    assert(route(col,STRUCTURED,0,1) == FALLBACK);

    /* Intercept, then eight treatment-coded 32-level main effects. */
    int width[] = {249};
    region terms[] = {d,cell(x,1,33),cell(x,34,2),cell(x,33,1)};
    n = normalize(terms,4,width,1,out);
    assert(n == 3);
    int visited = 0;
    for (int i = 0; i <= 8; ++i) for (int j = i; j <= 8; ++j) {
        span p = {i ? 31*i-30 : 0,31*i+1}, q = {j ? 31*j-30 : 0,31*j+1};
        int hit = 0;
        for (int k = 0; k < n; ++k) hit |= touches(out[k],x,p,q);
        visited += hit;
    }
    assert(visited == 10);
    printf("diagonal + two cells: %d of 45 term pairs touched\n",visited);
}

/* Exhaustive cell oracle on tiny widths. This deliberately enumerates cells
   only in tests. It also checks the term-pair predicate on two-column spans. */
static uint32_t seed = 703;
static int draw(int n)
{
    seed = 1664525u * seed + 1013904223u;
    return (int)((seed >> 8) % (uint32_t)n);
}
static span interval(int p)
{
    int a = draw(p+1), b = draw(p+1);
    return a < b ? (span){a,b} : (span){b,a};
}
static void trial(void)
{
    int w[] = {1+draw(9),1+draw(9)};
    int n = draw(33);
    region in[32], out[32];
    int expected[2][2][2][9][9] = {0};
    for (int t = 0; t < n; ++t) {
        int l = draw(2), r = draw(2), m = draw(2);
        key k = {l,r,m};
        region v = {k,BOX,interval(w[l]),interval(w[r])};
        switch (draw(5)) {
            case 0: v = full(k,w); break;
            case 1: if (l == r) v = diagonal(k); break;
            case 2: case 3: v = cell(k,draw(w[l]),draw(w[r])); break;
        }
        in[t] = v;
        for (int i = 0; i < w[l]; ++i) for (int j = 0; j < w[r]; ++j) {
            int hit = v.kind == DIAGONAL ? i == j :
                v.a.lo <= i && i < v.a.hi && v.b.lo <= j && j < v.b.hi;
            if (hit) {
                expected[l][r][m][i][j] = 1;
                if (l == r) expected[l][r][m][j][i] = 1;
            }
        }
    }
    int count = normalize(in,n,w,2,out);
    assert(count >= 0 && count <= n);
    for (int a = 0; a < count; ++a) for (int b = 0; b < count; ++b)
        if (a != b) assert(!covers(out[a],out[b]));
    for (int l = 0; l < 2; ++l) for (int r = 0; r < 2; ++r)
    for (int m = 0; m < 2; ++m) for (int size = 1; size <= 2; ++size)
    for (int i = 0; i+size <= w[l]; ++i) for (int j = 0; j+size <= w[r]; ++j) {
        int want = 0, got = 0;
        for (int h = i; h < i+size; ++h) for (int k = j; k < j+size; ++k)
            want |= expected[l][r][m][h][k];
        for (int h = 0; h < count; ++h)
            got |= touches(out[h],(key){l,r,m},(span){i,i+size},(span){j,j+size});
        assert(got == want);
    }
}
int main(void)
{
    examples();
    for (int r = 0; r < 10000; ++r) trial();
    puts("10000 random request sets matched exhaustive coverage");
}
