/* Kernels for sums of products over a block of rows. See xtx_blocks.h. */
#include "xtx_blocks.h"
#include <math.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __SSE2__
#include <emmintrin.h>
#endif

/* FMA gives the exact residual of a product, and the vectors of AVX. The
   baseline version has the same arithmetic. */
#if defined(__x86_64__) && defined(__GLIBC__) && defined(__GNUC__) && __GNUC__ >= 8
#define CLONES __attribute__((target_clones("fma","default")))
#define INTEGER_CLONES __attribute__((target_clones("avx2","default")))
#else
#define CLONES
#define INTEGER_CLONES
#endif
#if defined(__GNUC__)
#define INLINE __attribute__((always_inline)) static inline
#else
#define INLINE static inline
#endif
#if defined(_OPENMP) && _OPENMP >= 201307
#define SIMD _Pragma("omp simd")
#define PRAGMA(x) _Pragma(#x)
#define SIMD_SUM(v) PRAGMA(omp simd reduction(+:v))
#else
#define SIMD
#define SIMD_SUM(v)
#endif

/* ------------------------------------------------------------------------
   Magnitudes
   ------------------------------------------------------------------------ */

/* Fixed lanes, in vectors of four. Without vector types a lane is one
   double, and the same operators apply. */
enum { LANES = 16 };
#if defined(__GNUC__)
enum { WIDTH = 4 };
typedef double vec __attribute__((vector_size(8*WIDTH)));
typedef int64_t bits __attribute__((vector_size(8*WIDTH)));
/* From local copies, which the compiler turns into one instruction. */
#define FUSED(out,a,b,c) do { vec a_ = (a), b_ = (b), c_ = (c); \
    for (int i_ = 0; i_ < WIDTH; i_++) c_[i_] = fma(a_[i_],b_[i_],c_[i_]); \
    (out) = c_; } while (0)
#define LARGER(out,a,b) do { vec a_ = (a), b_ = (b); \
    for (int i_ = 0; i_ < WIDTH; i_++) b_[i_] = a_[i_] > b_[i_] ? a_[i_] : b_[i_]; \
    (out) = b_; } while (0)
/* -|a|, or minus infinity for zero. These two work on the bits: gcc -O3
   takes some loops over a vector apart. */
#define SMALL_SIZE(out,a) do { vec a_ = (a); \
    (out) = (vec)((bits)a_ | INT64_MIN | ((bits)(a_ == 0) & (int64_t)0x7FF0000000000000)); } while (0)
#define SIZE(out,a) do { vec a_ = (a); (out) = (vec)((bits)a_ & INT64_MAX); } while (0)
#define SPLAT(out,v) do { for (int i_ = 0; i_ < WIDTH; i_++) (out)[i_] = (v); } while (0)
/* Four columns of four rows, and back. */
#define SWAP_SIDES(a,b,c,d) do { \
    vec p_ = PICK(a,b,0,4,2,6), q_ = PICK(a,b,1,5,3,7), r_ = PICK(c,d,0,4,2,6), s_ = PICK(c,d,1,5,3,7); \
    a = PICK(p_,r_,0,1,4,5); b = PICK(q_,s_,0,1,4,5); c = PICK(p_,r_,2,3,6,7); d = PICK(q_,s_,2,3,6,7); } while (0)
#if defined(__clang__)
#define PICK(a,b,i,j,k,l) __builtin_shufflevector(a,b,i,j,k,l)
#else
#define PICK(a,b,i,j,k,l) __builtin_shuffle(a,b,(bits){i,j,k,l})
#endif
#define UNROLL _Pragma("GCC unroll 4")
#else
enum { WIDTH = 1 };
typedef double vec;
typedef int64_t bits;
#define FUSED(out,a,b,c) ((out) = fma(a,b,c))
#define LARGER(out,a,b) ((out) = (a) > (b) ? (a) : (b))
#define SMALL_SIZE(out,a) ((out) = (a) == 0 ? -INFINITY : -fabs(a))
#define SIZE(out,a) ((out) = fabs(a))
#define SPLAT(out,v) ((out) = (v))
#define UNROLL
#endif

/* A value times zero is zero, or NaN if it is not finite. */
CLONES
int xtx_block_finite(const double *x, int m)
{
    enum { PARTS = LANES/WIDTH };
    vec odd[PARTS], zero;
    SPLAT(zero,0);
    for (int k = 0; k < PARTS; k++) odd[k] = zero;
    int i = 0;
    for (; m-i >= LANES; i += LANES) {
        UNROLL
        for (int k = 0; k < PARTS; k++) {
            vec a;
            memcpy(&a,x+i+k*WIDTH,sizeof a);
            odd[k] += a*zero;
        }
    }
    double left[LANES], bad = 0;
    memcpy(left,odd,sizeof odd);
    for (int k = 0; k < LANES; k++) bad += left[k];
    for (; i < m; i++) bad += x[i]*0.0;
    return bad == 0;
}

/* A difference a-a is zero, or NaN if a is not finite. */
CLONES
xtx_extent xtx_block_extent(const double *x, xtx_len m)
{
    enum { PAIR = 8/WIDTH };
    vec high[PAIR], low[PAIR], tiny[PAIR];   /* tiny: minus the smallest */
    vec zero, none;
    SPLAT(zero,0);
    SPLAT(none,-INFINITY);
    double rest[8] = {0}, bad = 0;
    for (int k = 0; k < PAIR; k++) { high[k] = low[k] = zero; tiny[k] = none; }
    vec odd = zero;
    for (xtx_len i = 0; i < m; ) {
        const double *from = x+i;
        if (m-i < 8) {
            memcpy(rest,from,(size_t)(m-i)*sizeof(double));
            from = rest;
            i = m;
        } else i += 8;
        UNROLL
        for (int k = 0; k < PAIR; k++) {
            vec a, size;
            memcpy(&a,from+k*WIDTH,sizeof a);
            odd += a-a;
            LARGER(high[k],a,high[k]);
            LARGER(low[k],-a,low[k]);
            SMALL_SIZE(size,a);
            LARGER(tiny[k],size,tiny[k]);
        }
    }
    double top[8], down[8], least[8], lost[WIDTH];
    memcpy(top,high,sizeof top);
    memcpy(down,low,sizeof down);
    memcpy(least,tiny,sizeof least);
    memcpy(lost,&odd,sizeof lost);
    for (int k = 0; k < WIDTH; k++) bad += lost[k];
    xtx_extent e = {INFINITY,0,0,0,bad == 0};
    for (int k = 0; k < 8; k++) {
        if (-least[k] < e.least) e.least = -least[k];
        if (top[k] > e.most) e.most = top[k];
        if (down[k] > e.most) e.most = down[k];
        e.positive |= top[k] > 0;
        e.negative |= down[k] > 0;
    }
    return e;
}

/* `out` can be the first factor. */
CLONES
void xtx_block_multiply(double *out, const double *x, const double *y, int m)
{
    SIMD
    for (int i = 0; i < m; i++) out[i] = x[i]*y[i];
}

CLONES
double xtx_block_most(const double *x, int m)
{
    enum { PARTS = LANES/WIDTH };
    vec high[PARTS];
    for (int k = 0; k < PARTS; k++) SPLAT(high[k],0);
    int i = 0;
    for (; m-i >= LANES; i += LANES) {
        UNROLL
        for (int k = 0; k < PARTS; k++) {
            vec a;
            memcpy(&a,x+i+k*WIDTH,sizeof a);
            SIZE(a,a);
            LARGER(high[k],a,high[k]);
        }
    }
    double top[LANES], most = 0;
    memcpy(top,high,sizeof high);
    for (int k = 0; k < LANES; k++) if (top[k] > most) most = top[k];
    for (; i < m; i++) if (fabs(x[i]) > most) most = fabs(x[i]);
    return most;
}

CLONES
int xtx_on_grid(const double *x, int m, int grid, int top)
{
    if (grid+52 > DBL_MAX_EXP-3 || grid < DBL_MIN_EXP || top >= DBL_MAX_EXP) return 0;
    double sigma = ldexp(1.5,grid+52), limit = ldexp(1,top), off = 0;
    for (int at = 0; at < m; at += LANES) {
        int end = m-at < LANES ? m : at+LANES;
        SIMD_SUM(off)
        for (int i = at; i < end; i++) {
            double q = (sigma+x[i])-sigma;
            off += (q == x[i]) & (fabs(x[i]) < limit) ? 0. : 1.;
        }
    }
    return off == 0;
}

CLONES
void xtx_block_norms(double *norms, const double *x, int ld, int p, const double *w, int m)
{
    enum { PARTS = LANES/WIDTH };
    for (int j = 0; j < p; j++) {
        const double *col = x+(xtx_len)j*ld;
        vec sum[PARTS];
        for (int k = 0; k < PARTS; k++) SPLAT(sum[k],0);
        int i = 0;
        for (; m-i >= LANES; i += LANES) {
            UNROLL
            for (int k = 0; k < PARTS; k++) {
                vec a, h;
                memcpy(&a,col+i+k*WIDTH,sizeof a);
                a *= a;
                if (w) {
                    memcpy(&h,w+i+k*WIDTH,sizeof h);
                    SIZE(h,h);
                    a *= h;
                }
                sum[k] += a;
            }
        }
        double part[LANES], s = 0;
        memcpy(part,sum,sizeof sum);
        for (int k = 0; k < LANES; k++) s += part[k];
        for (; i < m; i++) s += (w ? fabs(w[i]) : 1)*(col[i]*col[i]);
        norms[j] += s;
    }
}

/* ------------------------------------------------------------------------
   Compensated dot products
   ------------------------------------------------------------------------ */

void xtx_wide_merge(xtx_wide *s, const xtx_wide *v)
{
    double residual;
    if (v->base > s->base) s->base = v->base;
    s->sum = xtx_two_sum(s->sum,v->sum,&residual);
    s->error += v->error+residual;
    s->bound += v->bound + (v->error != 0 || residual != 0 ?
                            DBL_EPSILON*(fabs(s->error)+fabs(v->error)+fabs(residual)) : 0);
}

/* A rounded product and what rounding lost, to second order with three
   factors: x*y = a + b exactly and a*w = p + c exactly, so w*x*y is
   p + c + b*w. */
INLINE double product_term(const double *w, const double *x, const double *y, int i, double *low)
{
    if (!y) {
        double p = xtx_rounded_product(w[i],x[i]);
        *low = fma(w[i],x[i],-p);
        return p;
    }
    double a = xtx_rounded_product(x[i],y[i]), b = fma(x[i],y[i],-a);
    double p = xtx_rounded_product(a,w[i]);
    *low = fma(b,w[i],fma(a,w[i],-p));
    return p;
}

/* A sum that starts from a large constant B = 1.5*2^k keeps its binade while
   the terms are small. Then t = fma(x,y,s) and q = t-s are multiples of one
   unit, and q is exact. So is x*y = q + r, up to the rounding of r =
   fma(x,y,-q), which is below half a unit. The sums of r add up beside. A
   change in the exponent of any partial sum shows that B was too small.
   This takes four operations, and covers the rounding of the product.

   The loop keeps its four vectors in registers. */
enum { VECTORS = LANES/WIDTH };

/* Returns zero if a partial sum left the binade of `base`. With `careful`
   the small parts keep their own rounding errors, in the same way: each is
   at most 2^-53 of 2^k, so that 128 of them in a lane never leave the binade
   of a constant 2^44 times smaller. */
INLINE int wide_block(const double *w, const double *x, const double *y, int m, double base,
                      double *high, double *low, int *lost, int careful)
{
    vec h[VECTORS], l[VECTORS], c[VECTORS];
    bits moved, rounded, start;   /* for all vectors, to spare registers */
    const double second = careful ? base/0x1p44 : 0;
    SPLAT(h[0],base);
    memcpy(&start,h,sizeof start);
    SPLAT(l[0],second);
    for (int k = 0; k < VECTORS; k++) {
        h[k] = h[0];
        l[k] = l[0];
    }
    memset(c,0,sizeof c);
    memset(&moved,0,sizeof moved);
    memset(&rounded,0,sizeof rounded);
    double rest[3][LANES];
    for (int i = 0; i < m; i += LANES) {
        if (m-i < LANES) {
            const double **f[3] = {&x,&y,&w};
            memset(rest,0,sizeof rest);
            for (int k = 0; k < 3; k++) if (*f[k]) {
                memcpy(rest[k],*f[k]+i,(size_t)(m-i)*sizeof(double));
                *f[k] = rest[k]-i;
            }
        }
        /* Columns take turns by block. Each would start a new stream. */
        UNROLL
        for (int k = 0; k < VECTORS; k++) {
            vec a, t, q, r;
            bits b;
            memcpy(&a,x+i+k*WIDTH,sizeof a);
            if (w) {
                /* x*y = p + e exactly, so the term is p*w + e*w */
                vec v, u, p, e;
                memcpy(&v,y+i+k*WIDTH,sizeof v);
                memcpy(&u,w+i+k*WIDTH,sizeof u);
                p = a*v;
                FUSED(e,a,v,-p);
                FUSED(t,p,u,h[k]);
                q = t-h[k];
                FUSED(r,p,u,-q);
                FUSED(r,e,u,r);
            } else if (y) {
                vec v;
                memcpy(&v,y+i+k*WIDTH,sizeof v);
                FUSED(t,a,v,h[k]);
                q = t-h[k];
                FUSED(r,a,v,-q);
            } else {
                t = h[k]+a;
                q = t-h[k];
                r = a-q;
            }
            if (careful) {
                vec s = l[k]+r;
                c[k] += r-(s-l[k]);
                l[k] = s;
            } else l[k] += r;
            h[k] = t;
            memcpy(&b,&t,sizeof b);
            moved |= b^start;
            memcpy(&b,&r,sizeof b);
            rounded |= b;
        }
    }
    double top[LANES], tail[LANES], size = 0;
    int64_t left[WIDTH], some[WIDTH], any = 0, parts = 0;
    memcpy(top,h,sizeof top);
    memcpy(tail,l,sizeof tail);
    memcpy(left,&moved,sizeof left);
    memcpy(some,&rounded,sizeof some);
    *high = *low = 0;
    for (int k = 0; k < LANES; k++) {
        double v = top[k]-base;
        *high += v;
        *low += tail[k];
        size += fabs(v);
    }
    for (int k = 0; k < WIDTH; k++) {
        any |= left[k];
        parts |= some[k];
    }
    if (careful) {
        double more[LANES], sum = 0, rest = 0;
        memcpy(more,c,sizeof more);
        for (int k = 0; k < LANES; k++) {
            double residual;
            sum = xtx_two_sum(sum,tail[k]-second,&residual);
            rest += residual+more[k];
        }
        *low = sum+rest;
    }
    *lost = (parts & INT64_MAX) != 0;
    /* All but the 52 bits of the fraction agree. The sum of the lanes is
       exact too, if it has no more bits than one of them. */
    return !(any & ~(((int64_t)1 << 52)-1)) && size < base;
}

/* The constant for m terms of at most the size seen in some rows, or zero if
   those are zeros. NaN if it is out of range. Terms of both signs add up to
   some sqrt(m) times their size. */
static double wide_base(const double *const *f, int m, int seen, int mixed)
{
    int exponent = 2, e;
    frexp(m,&e);
    exponent += mixed ? e/2 : e;
    for (int k = 0; k < 3; k++) if (f[k]) {
        double most = xtx_block_most(f[k],seen);
        if (most == 0) return 0;
        if (!isfinite(most)) return NAN;
        frexp(most,&e);
        exponent += e;
    }
    if (exponent > DBL_MAX_EXP-2) return NAN;
    /* Keep the lost parts far from underflow. */
    return ldexp(1.5,exponent < DBL_MIN_EXP+4*DBL_MANT_DIG ? DBL_MIN_EXP+4*DBL_MANT_DIG : exponent);
}

INLINE void wide_dot(xtx_wide *s, const double *w, const double *x, const double *y, int m, int careful)
{
    const double *f[3] = {x,y,w};
    double high, low;
    int lost;
    /* The constant of the last block is usually large enough, and one from a
       few rows too: it has room for m equal signs. The sum is close to zero
       if it has to be careful. */
    if (!(s->base > 0)) s->base = wide_base(f,m,careful || m < 4*LANES ? m : 4*LANES,careful);
    if (!(s->base > 0) || !wide_block(w,x,y,m,s->base,&high,&low,&lost,careful)) {
        double base = wide_base(f,m,m,0);
        if (!(s->base >= base)) s->base = base;
        if (base == 0) {
            for (int i = 0; i < m; i++) for (int k = 0; k < 3; k++)
                if (f[k] && !isfinite(f[k][i])) s->bound = INFINITY;
            return;
        }
        if (!(base > 0) || !wide_block(w,x,y,m,s->base,&high,&low,&lost,careful)) {
            s->bound = INFINITY;
            return;
        }
    }
    xtx_wide v = {high,low,0,0};
    if (lost) {
        /* A lane adds L parts below half a unit, each time rounding a sum
           below L/2 units. Then the lanes add up. Twice that is ample. */
        double depth = m/LANES+1;
        /* A careful sum only rounds each part once, or twice with two
           products, and the last total: each time 2^-53 of half a unit per
           row. */
        v.bound = DBL_EPSILON*DBL_EPSILON*s->base*(careful ? 0.5*m+16 : depth*(4*depth+140));
    }
    xtx_wide_merge(s,&v);
}

CLONES
static void wide_rows(xtx_wide *s, const double *w, const double *x, const double *y, int m)
{
    if (w) wide_dot(s,w,x,y,m,0);
    else if (y) wide_dot(s,NULL,x,y,m,0);
    else wide_dot(s,NULL,x,NULL,m,0);
}

CLONES
static void careful_rows(xtx_wide *s, const double *w, const double *x, const double *y, int m)
{
    if (w) wide_dot(s,w,x,y,m,1);
    else if (y) wide_dot(s,NULL,x,y,m,1);
    else wide_dot(s,NULL,x,NULL,m,1);
}

/* A plain sum of products, and the sum of their sizes. */
CLONES
static void light_rows(xtx_wide *s, const double *x, const double *y, int m)
{
    vec h[VECTORS], l[VECTORS];
    double high[LANES], size[LANES], sum = 0, total = 0;
    int whole = m-m%LANES;
    memset(h,0,sizeof h);
    memset(l,0,sizeof l);
    for (int i = 0; i < whole; i += LANES) {
        UNROLL
        for (int k = 0; k < VECTORS; k++) {
            vec a, b, z;
            memcpy(&a,x+i+k*WIDTH,sizeof a);
            memcpy(&b,y+i+k*WIDTH,sizeof b);
            a *= b;
            SIZE(z,a);
            h[k] += a;
            l[k] += z;
        }
    }
    memcpy(high,h,sizeof high);
    memcpy(size,l,sizeof size);
    for (int i = whole; i < m; i++) {
        double z = x[i]*y[i];
        high[i-whole] += z;
        size[i-whole] += fabs(z);
    }
    for (int k = 0; k < LANES; k++) {
        sum += high[k];
        total += size[k];
    }
    /* Each term rounds as a product, in its lane, and with the lanes: half
       an epsilon each time. Twice that covers the rounding of `total`. */
    xtx_wide v = {sum,0,total < DBL_MAX ? (m/LANES+LANES+2)*DBL_EPSILON*total : INFINITY,1};
    if (!(total < DBL_MAX)) v.sum = 0;
    xtx_wide_merge(s,&v);
}

void xtx_wide_dot(xtx_wide *s, const double *w, const double *x, const double *y, int m, enum xtx_effort effort)
{
    xtx_dot_operands(&x,&y,&w);
    if (!x) {
        xtx_wide ones = {m,0,0,0};
        xtx_wide_merge(s,&ones);
        return;
    }
    for (int i = 0; i < m; i += XTX_BLOCK_ROWS) {
        int rows = m-i < XTX_BLOCK_ROWS ? m-i : XTX_BLOCK_ROWS;
        if (effort == XTX_LIGHT && y && !w) light_rows(s,x+i,y+i,rows);
        else (effort == XTX_CAREFUL ? careful_rows : wide_rows)(s,w ? w+i : NULL,x+i,y ? y+i : NULL,rows);
    }
}

/* ------------------------------------------------------------------------
   Numeric by numeric: BLAS on a tile, compensation between tiles
   ------------------------------------------------------------------------ */

CLONES
static void add_cells(double *restrict sum, double *restrict error, const double *restrict v, int n)
{
    SIMD
    for (int k = 0; k < n; k++) {
        double t = sum[k]+v[k], z = t-sum[k];
        error[k] += (sum[k]-(t-z))+(v[k]-z);
        sum[k] = t;
    }
}

CLONES
void xtx_join_cells(double *restrict sum, double *restrict error, const double *restrict more,
                    const double *restrict low, xtx_len n)
{
    SIMD
    for (xtx_len k = 0; k < n; k++) {
        double t = sum[k]+more[k], z = t-sum[k];
        error[k] += ((sum[k]-(t-z))+(more[k]-z))+low[k];
        sum[k] = t;
    }
}

CLONES
void xtx_block_scale(double *restrict out, const double *restrict x, const double *restrict w, int m)
{
    int i = 0;
    for (; m-i >= LANES; i += LANES) {
        SIMD
        for (int k = i; k < i+LANES; k++) out[k] = x[k]*w[k];
    }
    for (; i < m; i++) out[i] = x[i]*w[i];
}

/* A strip of columns amortizes each BLAS call while bounding the redundant
   work below the diagonal. */

typedef struct {
    const double *x, *y, *w;
    int p, q, ldx, ldy, m, same, first;
    double *sum, *error;
} tile_job;

/* Some columns of the product of a tile. */
static void tile_strip(const tile_job *t, int j, double *work)
{
    int p = t->p, m = t->m, step = xtx_strip(p), width = t->q-j < step ? t->q-j : step;
    int rows = t->same ? j+width : p;
    double *tile = t->w ? work+(xtx_len)width*XTX_BLOCK_ROWS : work;
    const double *right = t->y+(xtx_len)j*t->ldy;
    if (t->w) for (int k = 0; k < width; k++)
        xtx_block_scale(work+(xtx_len)k*m,right+(xtx_len)k*t->ldy,t->w,m);
    xtx_dgemm("T","N",rows,width,m,1,t->x,t->ldx,t->w ? work : right,t->w ? m : t->ldy,0,
              t->first ? t->sum+(xtx_len)j*p : tile,p);
    if (!t->first) for (int k = 0; k < width; k++) {
        xtx_len at = (xtx_len)(j+k)*p;
        add_cells(t->sum+at,t->error+at,tile+(xtx_len)k*p,t->same ? j+k+1 : p);
    }
}

/* Several threads share the strips of one tile, from the longest one. */
void xtx_tile_product(const double *x, int p, int ldx, const double *y, int q, int ldy, const double *w,
                      int m, int first, int threads, double *work, double *sum, double *error)
{
    int same = !y, step = xtx_strip(p);
    tile_job job = {x,same ? x : y,w,p,q,ldx,same ? ldx : ldy,m,same,first,sum,error};
    if (threads > 1) {
        xtx_len stride = xtx_tile_work(p,q,same,w != NULL,threads);
        int s, strips = 1+(q-1)/step, blas = xtx_blas_begin();
#ifdef _OPENMP
#pragma omp parallel for num_threads(threads) schedule(dynamic,1)
#endif
        for (s = strips-1; s >= 0; s--) {
#ifdef _OPENMP
            int t = omp_get_thread_num();
#else
            int t = 0;
#endif
            tile_strip(&job,s*step,work+t*stride);
        }
        xtx_blas_end(blas);
    } else if (same && !w) {
        double *tile = first ? sum : work;
        xtx_dsyrk("U","T",p,m,1,x,ldx,0,tile,p);
        if (!first) for (int j = 0; j < p; j++) {
            xtx_len at = (xtx_len)j*p;
            add_cells(sum+at,error+at,tile+at,j+1);
        }
    } else for (int j = 0; j < q; j += step) tile_strip(&job,j,work);
}

/* ------------------------------------------------------------------------
   Level by numeric: whole rows
   ------------------------------------------------------------------------ */

CLONES
void xtx_tile_rows(const double *x, int ld, int m, int p, int stride, double *rows)
{
    int first = 0;
#if defined(__GNUC__)
    /* Squares of four by four. Missing columns are zero. */
    for (; m-first >= 8; first += 8) for (int j = 0; j < stride; j += 4) for (int half = 0; half < 8; half += 4) {
        const double *from = x+(xtx_len)j*ld+first+half;
        double *out = rows+(xtx_len)(first+half)*stride+j;
        vec a = {0}, b = {0}, c = {0}, d = {0};
        memcpy(&a,from,sizeof a);
        if (p-j > 1) memcpy(&b,from+ld,sizeof b);
        if (p-j > 2) memcpy(&c,from+2*(xtx_len)ld,sizeof c);
        if (p-j > 3) memcpy(&d,from+3*(xtx_len)ld,sizeof d);
        SWAP_SIDES(a,b,c,d);
        memcpy(out,&a,sizeof a);
        memcpy(out+stride,&b,sizeof b);
        memcpy(out+2*(xtx_len)stride,&c,sizeof c);
        memcpy(out+3*(xtx_len)stride,&d,sizeof d);
    }
#endif
    for (int i = first; i < m; i++) for (int j = 0; j < stride; j++)
        rows[(xtx_len)i*stride+j] = j < p ? x[(xtx_len)j*ld+i] : 0;
}

/* Rows are often sorted, and the next one then needs the sum that is just
   being written. Four rows of one cell first add up in registers. */
INLINE int one_cell(const int *index)
{
    return !((index[0]^index[1]) | (index[0]^index[2]) | (index[0]^index[3]));
}

/* s = a+b exactly with e, which gets the rounding. Reads a and b first. */
#define ADD_EXACTLY(s,e,a,b) do { vec a_ = (a), b_ = (b), t_ = a_+b_, z_ = t_-a_; \
    (e) += (a_-(t_-z_))+(b_-z_); (s) = t_; } while (0)

/* Four columns of the table at a time, straight from the columns. A
   compensated addition keeps the residual of the sum, and of the product. */
INLINE void scatter_columns(double *table, const int *index, const double *a, const double *x, int ld, int p,
                            int stride, int m, int residual, double *norms, int light)
{
    for (int j = 0; j < p; j += XTX_BLOCK_LANES) {
        int lanes = p-j < XTX_BLOCK_LANES ? p-j : XTX_BLOCK_LANES, i = 0;
#if defined(__GNUC__)
        vec square[XTX_BLOCK_LANES] = {{0}};
        for (; m-i >= XTX_BLOCK_LANES; i += XTX_BLOCK_LANES) {
            vec row[XTX_BLOCK_LANES] = {{0}};
            UNROLL
            for (int k = 0; k < XTX_BLOCK_LANES; k++) if (k < lanes) {
                const double *from = x+(xtx_len)(j+k)*ld+i;
                memcpy(row+k,from,sizeof *row);
                if (norms) square[k] += row[k]*row[k];
            }
            SWAP_SIDES(row[0],row[1],row[2],row[3]);
            vec low[XTX_BLOCK_LANES] = {{0}}, s, e;
            UNROLL
            for (int k = 0; k < XTX_BLOCK_LANES; k++) if (a) {
                vec scale, v;
                SPLAT(scale,a[i+k]);
                v = scale*row[k];
                if (light && residual) {
                    /* A nonzero exact product can round to zero. Set
                       the low bit of its magnitude so it cannot look blank. */
                    bits active = (bits)(scale != 0) & (bits)(row[k] != 0);
                    low[k] = (vec)(((bits)v & INT64_MAX) | (active & 1));
                } else if (residual) FUSED(low[k],scale,row[k],-v);
                row[k] = v;
            }
            if (light && !residual)
                for (int k = 0; k < XTX_BLOCK_LANES; k++) SIZE(low[k],row[k]);
            if (one_cell(index+i)) {
                double *sum = table+(xtx_len)index[i]*2*stride+j;
                memcpy(&s,sum,sizeof s);
                memcpy(&e,sum+stride,sizeof e);
                if (light) {
                    s += (row[0]+row[1])+(row[2]+row[3]);
                    e += (low[0]+low[1])+(low[2]+low[3]);
                } else {
                    vec lost = low[0]+low[1]+low[2]+low[3];
                    ADD_EXACTLY(row[0],lost,row[0],row[1]);
                    ADD_EXACTLY(row[2],lost,row[2],row[3]);
                    ADD_EXACTLY(row[0],lost,row[0],row[2]);
                    ADD_EXACTLY(s,lost,s,row[0]);
                    e += lost;
                }
                memcpy(sum,&s,sizeof s);
                memcpy(sum+stride,&e,sizeof e);
                continue;
            }
            UNROLL
            for (int k = 0; k < XTX_BLOCK_LANES; k++) {
                double *sum = table+(xtx_len)index[i+k]*2*stride+j;
                memcpy(&s,sum,sizeof s);
                memcpy(&e,sum+stride,sizeof e);
                if (light) s += row[k];
                else ADD_EXACTLY(s,e,s,row[k]);
                if (light || residual) e += low[k];
                memcpy(sum,&s,sizeof s);
                memcpy(sum+stride,&e,sizeof e);
            }
        }
        if (norms) for (int k = 0; k < lanes; k++) for (int l = 0; l < XTX_BLOCK_LANES; l++) norms[j+k] += square[k][l];
#endif
        for (; i < m; i++) for (int k = j; k < j+lanes; k++) {
            double *sum = table+(xtx_len)index[i]*2*stride+k, u = x[(xtx_len)k*ld+i];
            double v = a ? xtx_rounded_product(a[i],u) : u, t = *sum+v, z = t-*sum;
            if (light) {
                double size = fabs(v);
                if (residual && size == 0 && a[i] != 0 && u != 0) size = DBL_MIN;
                sum[stride] += size;
            } else {
                sum[stride] += (*sum-(t-z))+(v-z);
                if (residual) sum[stride] += fma(a[i],u,-v);
            }
            *sum = t;
            if (norms) norms[k] += u*u;
        }
    }
}

INLINE void scatter_mass(double *mass, const int *index, const double *h, int m)
{
    if (!mass) return;
    int i = 0;
    for (; m-i >= 4; i += 4) {
        if (one_cell(index+i)) mass[index[i]] += h ? (h[i]+h[i+1])+(h[i+2]+h[i+3]) : 4;
        else for (int k = i; k < i+4; k++) mass[index[k]] += h ? h[k] : 1;
    }
    for (; i < m; i++) mass[index[i]] += h ? h[i] : 1;
}

CLONES
void xtx_scatter_columns(double *table, double *mass, const int *index, const double *a, const double *h,
                         const double *x, int ld, int p, int stride, int m, int residual, double *norms)
{
    if (!a) scatter_columns(table,index,NULL,x,ld,p,stride,m,0,norms,0);
    else if (residual) scatter_columns(table,index,a,x,ld,p,stride,m,1,norms,0);
    else scatter_columns(table,index,a,x,ld,p,stride,m,0,norms,0);
    scatter_mass(mass,index,h,m);
}

CLONES
void xtx_scatter_strip(double *table, double *count, const int *index, const double *w,
                       const double *x, int ld, int width, int m, int rounded)
{
    if (w && !rounded) scatter_columns(table,index,w,x,ld,width,XTX_BLOCK_LANES,m,1,NULL,1);
    else scatter_columns(table,index,w,x,ld,width,XTX_BLOCK_LANES,m,0,NULL,1);
    scatter_mass(count,index,NULL,m);
}

CLONES
void xtx_nonzero_rows(uint64_t *restrict mask, const double *restrict x, int bit, int m)
{
    const uint64_t one = (uint64_t)1 << bit;
    SIMD
    for (int i = 0; i < m; i++) mask[i] |= x[i] != 0 ? one : 0;
}

CLONES
xtx_len xtx_table_totals(double *out, xtx_len step, const double *table, int p, int stride, const double *size,
                     const double *bound, xtx_len rows)
{
    /* Slack for the rounding of this comparison. */
    const double relative = XTX_SURE_RELATIVE;
    double left = 0;
    for (xtx_len r = 0; r < rows; r++) {
        const double *sum = table+2*stride*r, *error = sum+stride;
        double *to = out+r*step, scale = size[r];
        SIMD_SUM(left)
        for (int j = 0; j < p; j++) {
            double z = sum[j]+error[j], most = relative*fabs(z);
            int sure = ((bound[j]*scale <= most) & (most < relative*DBL_MAX)) | xtx_blank_cell(sum[j],error[j]);
            to[j] = sure ? z : NAN;
            left += sure ? 0 : 1;
        }
    }
    return (xtx_len)left;
}

/* ------------------------------------------------------------------------
   Level by level: one split product per row
   ------------------------------------------------------------------------ */

CLONES
static void fill_terms(double *restrict value, double *restrict low, const double *w, const double *x,
                       const double *y, int m)
{
    if (y) {
        SIMD
        for (int i = 0; i < m; i++) value[i] = product_term(w,x,y,i,low+i);
    } else {
        SIMD
        for (int i = 0; i < m; i++) value[i] = product_term(w,x,NULL,i,low+i);
    }
}

/* Two factors or more. A single one is read in place, and is exact. */
void xtx_block_terms(xtx_terms *t, const double *w, const double *x, const double *y, int m)
{
    fill_terms(t->value,t->low,w,x,y,m);
    t->extent = xtx_block_extent(t->value,m);
}

/* Adding zero leaves no low part of minus zero, the mark of an empty cell. */
CLONES
static double split_terms(xtx_split *restrict out, const double *restrict value, const double *restrict low,
                          double sigma, int m)
{
    double tail = 0;
    if (low) {
        SIMD_SUM(tail)
        for (int i = 0; i < m; i++) {
            double q = (sigma+value[i])-sigma, r = ((value[i]-q)+low[i])+0.0;
            out[i].high = q;
            out[i].low = r;
            tail += fabs(r);
        }
    } else {
        SIMD_SUM(tail)
        for (int i = 0; i < m; i++) {
            double q = (sigma+value[i])-sigma, r = (value[i]-q)+0.0;
            out[i].high = q;
            out[i].low = r;
            tail += fabs(r);
        }
    }
    return tail;
}

void xtx_block_split(xtx_terms *t, int exponent, int m)
{
    t->tail = split_terms(t->split,t->value,t->low,ldexp(1.5,exponent),m);
    t->exponent = exponent;
}

static inline void add_split(xtx_split *cell, const xtx_split *v)
{
#ifdef __SSE2__
    _mm_storeu_pd(&cell->high,_mm_add_pd(_mm_loadu_pd(&cell->high),_mm_loadu_pd(&v->high)));
#else
    cell->high += v->high;
    cell->low += v->low;
#endif
}

void xtx_scatter_split(xtx_split *cells, const int *index, const xtx_split *v, int m)
{
    int i = 0;
    for (; m-i >= XTX_BLOCK_LANES; i += XTX_BLOCK_LANES) {
        if (one_cell(index+i)) {
            xtx_split a = v[i], b = v[i+2];
            add_split(&a,v+i+1);
            add_split(&b,v+i+3);
            add_split(&a,&b);
            add_split(cells+index[i],&a);
        } else for (int k = i; k < i+XTX_BLOCK_LANES; k++) add_split(cells+index[k],v+k);
    }
    for (; i < m; i++) add_split(cells+index[i],v+i);
}

void xtx_scatter_count(xtx_split *cells, const int *index, int m)
{
    int i = 0;
    for (; m-i >= XTX_BLOCK_LANES; i += XTX_BLOCK_LANES) {
        if (one_cell(index+i)) cells[index[i]].high += XTX_BLOCK_LANES;
        else for (int k = i; k < i+XTX_BLOCK_LANES; k++) cells[index[k]].high += 1;
    }
    for (; i < m; i++) cells[index[i]].high += 1;
}

INLINE void scatter_dots(xtx_dot *cells, const int *index, const double *w, const double *x, const double *y, int m)
{
    for (int i = 0; i < m; i++) if (index[i] >= 0) xtx_dot_input(cells+index[i],w,x,y,i);
}

CLONES
void xtx_scatter_dots(xtx_dot *cells, const int *index, const double *w, const double *x, const double *y, int m)
{
    xtx_dot_operands(&w,&x,&y);
    if (y) scatter_dots(cells,index,w,x,y,m);
    else if (x) scatter_dots(cells,index,w,x,NULL,m);
    else scatter_dots(cells,index,w,NULL,NULL,m);
}

void xtx_empty_split(xtx_split *cells, xtx_len count)
{
    for (xtx_len k = 0; k < count; k++) cells[k] = (xtx_split){0,-0.0};
}

double xtx_regrid_split(xtx_split *cells, xtx_len count, int exponent)
{
    double sigma = ldexp(1.5,exponent), moved = 0;
    for (xtx_len k = 0; k < count; k++) {
        double high = (sigma+cells[k].high)-sigma, rest = cells[k].high-high;
        cells[k].high = high;
        cells[k].low += rest != 0 ? rest : -0.0;
        moved += fabs(rest);
    }
    return moved;
}

void xtx_join_split(xtx_split *totals, const xtx_split *cells, xtx_len count)
{
    for (xtx_len k = 0; k < count; k++) add_split(totals+k,cells+k);
}

/* ------------------------------------------------------------------------
   Levels
   ------------------------------------------------------------------------ */

INTEGER_CLONES
int xtx_block_levels(int *restrict level, const int *restrict codes, int origin, int domain, int m)
{
    int bad = 0;
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd reduction(|:bad)
#endif
    for (int i = 0; i < m; i++) {
        unsigned k = (unsigned)codes[i]-(unsigned)origin;
        int out = k >= (unsigned)domain;
        bad |= out;
        level[i] = out ? 0 : (int)k;
    }
    return !bad;
}

INTEGER_CLONES
void xtx_add_index(int *restrict index, const int *restrict level, int step, int m)
{
    SIMD
    for (int i = 0; i < m; i++) index[i] += step*level[i];
}

/* ------------------------------------------------------------------------
   Projections
   ------------------------------------------------------------------------ */

/* Starts at a constant, or adds to the values if this is NULL. */
CLONES
void xtx_block_project(double *restrict z, const double *start, const double *const *x, const double *b, int p, int m)
{
    int j = 0;
    if (start) {
        double a = *start;
        if (p >= 4) {
            const double *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3];
            double b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3];
            SIMD
            for (int i = 0; i < m; i++) z[i] = (((a+x0[i]*b0)+x1[i]*b1)+x2[i]*b2)+x3[i]*b3;
            j = 4;
        } else if (p) {
            const double *x0 = x[0];
            double b0 = b[0];
            SIMD
            for (int i = 0; i < m; i++) z[i] = a+x0[i]*b0;
            j = 1;
        } else {
            SIMD
            for (int i = 0; i < m; i++) z[i] = a;
        }
    }
    for (; p-j >= 4; j += 4) {
        const double *x0 = x[j], *x1 = x[j+1], *x2 = x[j+2], *x3 = x[j+3];
        double b0 = b[j], b1 = b[j+1], b2 = b[j+2], b3 = b[j+3];
        SIMD
        for (int i = 0; i < m; i++) z[i] = (((z[i]+x0[i]*b0)+x1[i]*b1)+x2[i]*b2)+x3[i]*b3;
    }
    for (; j < p; j++) {
        const double *x0 = x[j];
        double b0 = b[j];
        SIMD
        for (int i = 0; i < m; i++) z[i] += x0[i]*b0;
    }
}

void xtx_block_take(double *restrict z, const double *coef, const int *index, int m)
{
    for (int i = 0; i < m; i++) z[i] = coef[index[i]];
}

/* Is each sum far above the bound of its error? */
CLONES
int xtx_block_accept(const double *z, double bound, int m)
{
    double bad = 0;
    SIMD_SUM(bad)
    for (int i = 0; i < m; i++) bad += xtx_projection_accepted(z[i],bound) ? 0. : 1.;
    return bad == 0;
}

void xtx_block_lookup(double *restrict z, const double *coef, const int *index, const double *u, int m)
{
    if (u) for (int i = 0; i < m; i++) z[i] += u[i]*coef[index[i]];
    else for (int i = 0; i < m; i++) z[i] += coef[index[i]];
}

CLONES
void xtx_block_contract(double *restrict z, const double *x, int ldx, const double *y, int ldy,
                        const double *b, int p, int m)
{
    for (int j = 0; j < p; j++) {
        const double *u = x+(xtx_len)j*ldx, *v = y+(xtx_len)j*ldy;
        double c = b[j];
        SIMD
        for (int i = 0; i < m; i++) z[i] += u[i]*(v[i]+c);
    }
}

CLONES
void xtx_rows_lookup(double *restrict z, const double *rows, int stride, const double *table, int width,
                     const int *index, const double *u, int m)
{
    for (int i = 0; i < m; i++) {
        const double *x = rows+(xtx_len)i*stride, *t = table+(xtx_len)index[i]*width;
        double lane[XTX_BLOCK_LANES] = {0}, sum = 0;
        for (int j = 0; j < width; j += XTX_BLOCK_LANES) {
            SIMD
            for (int k = 0; k < XTX_BLOCK_LANES; k++) lane[k] += x[j+k]*t[j+k];
        }
        for (int k = 0; k < XTX_BLOCK_LANES; k++) sum += lane[k];
        z[i] += u ? u[i]*sum : sum;
    }
}
