/* The state of gram_operator(): v -> (X'WX + diag(ridge)) v without X'WX.

   A design with an intercept, factors with treatment contrasts and numeric
   variables has few distinct combinations of levels. A cell is an observed
   combination: within it, a row is a numeric basis of q columns (the first
   is 1) times a sparse map from basis coordinates to coefficients, so that
   the q x q weighted moments of the cells are enough for every product.
   Additive factors can instead use the moments of each pair of
   levels, in a sparse triangle. Other designs read their rows, in the host.

   The state is two arrays that belong to the host, which can keep, copy or
   save them and needs to know nothing else about them:

   - the plan (ints), from the design alone: the groups of rows and the
     positions of the coefficients;
   - the numbers (doubles), for given weights and ridge: the moments, and the
     factors of the approximate inverse. */
#include "xtx_core.h"
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* A pivot that is this small next to the diagonal has no accurate digits. */
#define SMALL sqrt(DBL_EPSILON)

static void interrupt(xtx_len i)
{
    if (!(i & 65535) && xtx_check_interrupt) xtx_check_interrupt();
}

/* ------------------------------------------------------------------------
   The plan as an array, and as pointers into it.
   ------------------------------------------------------------------------ */

enum { ROWS = XTX_GOP_ROWS, CELLS = XTX_GOP_CELLS, PAIRS = XTX_GOP_PAIRS };
/* The first entries. */
enum { KIND = XTX_GOP_KIND, COUNT = XTX_GOP_COUNT, NCOL = XTX_GOP_NCOL, NROW, NBASIS, NENTRY, NBLOCK, NPART, NPAIR, NMOMENT, NNZ, HEAD };

/* A complete factorial: its coefficients, other than those of the basis,
   are one deviation from them per cell (but one), for l basis columns. */
typedef struct {
    int l, m;            /* basis columns, cells */
    int groups;          /* of the marginal table of an additive factor; 0: the cells themselves */
    int count;           /* entries per row of `sign`; 0: no change of basis */
    const int *local;    /* l: the basis columns */
    const int *dest;     /* l x m: the coefficients */
    const int *cell;     /* m: the cells or groups */
    const int *by;       /* the group of each cell, with `groups` */
    const int *sign;     /* count x l m: see cell_transform() */
} gpart;

/* Sums of products of basis columns over one grouping of the rows. Product j
   is that of columns c % q and c / q, with c = coordinates[j] - 1. The group
   of row i is 1 (ids NULL), ids[i], or, with a and b,
   ids[a[i] - 1 + na (b[i] - 1)]. */
typedef struct {
    int m, terms, na;
    const int *coordinates, *ids, *a, *b;
} pair_block;
enum { ONE, FACTOR, BYROW, TABLE };  /* how a block finds the group of a row */

typedef struct {
    int kind, m, n, p, q, k, nblock, npart, npair, nmoment, nnz;
    const int *block;    /* 3 x nblock: a column, and the first and the number of
			    the columns of indicators that partition it */
    const int *root;     /* q: the coefficients of the basis itself */
    const int *tag;      /* k: the one-based basis column of each entry of a cell */
    const int *index;    /* k x m: its one-based coefficient (0: a reference level) */
    int nmap;            /* full grid if smaller than n, else one ID per row */
    const int *map;      /* one-based observed cell, zero for an absent combination */
    gpart *part;
    const int *pair;     /* npair blocks: m, how, factors i and j, terms, then
			    the coordinates and the ids */
    const int *diag;     /* p: the moment on the diagonal; the strict upper */
    const int *start, *row, *at;  /* triangle by column: p + 1, nnz, nnz */
} gplan;

/* Reads a plan. check: also look at every entry that the loops index by, but
   for the ids of rows, which the loops over rows check. The numbers are built
   from a plan that was checked, so that a product does not check it again. */
typedef struct { const int *v; xtx_len at, len; int check; } reader;
static void invalid_plan(void) { xtx_error("invalid plan of a Gram operator"); }
/* The next n entries, within lo .. hi. */
static const int *take(reader *r, double n, int lo, int hi)
{
    if (!(n >= 0) || n > (double) (r->len - r->at)) invalid_plan();
    const int *x = r->v + r->at;
    int bad = 0;
    if (r->check) for (xtx_len i = 0; i < (xtx_len) n; i++) bad |= x[i] < lo || x[i] > hi;
    if (bad) invalid_plan();
    r->at += (xtx_len) n;
    return x;
}
static const int *take_any(reader *r, double n) { return take(r, n, INT_MIN, INT_MAX); }

static void plan_read(const int *v, xtx_len len, int check, gplan *P)
{
    reader r = {v, 0, len, 1};
    const int *h = take(&r, HEAD, 0, INT_MAX);
    r.check = check;
    memset(P, 0, sizeof(*P));
    P->kind = h[KIND]; P->m = h[COUNT]; P->n = h[NROW]; P->p = h[NCOL]; P->q = h[NBASIS]; P->k = h[NENTRY];
    P->nblock = h[NBLOCK]; P->npart = h[NPART]; P->npair = h[NPAIR]; P->nmoment = h[NMOMENT]; P->nnz = h[NNZ];
    int p = P->p, last = p - 1;
    P->block = take(&r, 3. * P->nblock, 0, p);
    for (int b = 0; check && b < P->nblock; b++) {
	const int *c = P->block + 3 * (xtx_len) b;
	if (c[0] > last || c[1] > p - c[2]) invalid_plan();
    }
    if (P->kind != ROWS) {
	if (P->kind > PAIRS || P->q < 1 || P->q > 46340) invalid_plan();
	/* (counts that no entry below would bound) */
	if (P->k < 1 || P->m > P->n || 4. * P->npart > (double) len || 5. * P->npair > (double) len) invalid_plan();
	P->root = take(&r, P->q, 0, last);
    }
    if (P->kind == CELLS) {
	P->tag = take(&r, P->k, 1, P->q);
	P->index = take(&r, (double) P->k * P->m, 0, p);
	P->nmap = *take_any(&r,1);
        if (P->m < 1 || P->nmap < P->m || P->nmap > P->n) invalid_plan();
        P->map = take_any(&r,P->nmap);
	P->part = (gpart *) xtx_alloc(at_least_one(P->npart), sizeof(gpart));
	for (int j = 0; j < P->npart; j++) {
	    gpart *g = P->part + j;
	    const int *s = take(&r, 4, 0, INT_MAX);
	    g->l = s[0]; g->m = s[1]; g->groups = s[2]; g->count = s[3];
	    double size = (double) g->l * g->m;
	    if (size > p || g->groups < 0 || g->groups > P->m) invalid_plan();
	    g->local = take(&r, g->l, 0, P->q - 1);
	    g->dest = take(&r, size, 0, last);
	    g->cell = take(&r, g->m, 0, (g->groups ? g->groups : P->m) - 1);
	    if (g->groups) g->by = take(&r, P->m, 0, g->groups - 1);
	    if (g->count) g->sign = take(&r, g->count * size, -(int) size, (int) size);
	}
    } else if (P->kind == PAIRS) {
	P->diag = take(&r, p, 0, P->nmoment - 1);
	P->start = take(&r, (double) p + 1, 0, P->nnz);
	P->row = take(&r, P->nnz, 0, last);
	P->at = take(&r, P->nnz, 0, P->nmoment - 1);
	if (P->start[0] || P->start[p] != P->nnz) invalid_plan();
	for (int j = 0; check && j < p; j++) if (P->start[j] > P->start[j + 1]) invalid_plan();
	P->pair = r.v + r.at;
	r.at = r.len;
    }
    if (r.at != r.len) invalid_plan();
}

/* An array of ints that grows (scratch). */
typedef struct { int *v; xtx_len n, cap; } ints;
static int *add(ints *b, xtx_len n)
{
    if (b->n + n > b->cap) {
	xtx_len cap = 2 * b->cap > b->n + n ? 2 * b->cap : b->n + n;
	int *v = (int *) xtx_alloc((size_t) cap, sizeof(int));
	if (b->n) memcpy(v, b->v, sizeof(int) * (size_t) b->n);
	b->v = v;
	b->cap = cap;
    }
    b->n += n;
    return b->v + b->n - n;
}
static void append(ints *b, const int *x, xtx_len n)
{
    if (n > 0) memcpy(add(b, n), x, sizeof(int) * (size_t) n);
}

/* ------------------------------------------------------------------------
   What the terms of a design say.
   ------------------------------------------------------------------------ */

typedef struct {
    int nf, nt, npure, q, k;
    const sterm **fterm; /* nf: a term with the factor, and */
    int *fcomp, *fvar;   /* its index there; its variable */
    const sterm **t;     /* nt: the terms but the intercept */
    int **owner;         /* nt: factor ids in each term, in component order */
    int *start;          /* nt: first matching numeric basis column */
    int crossed;         /* any term combining multiple factors */
    const sterm **pure;  /* npure: the terms without a factor */
    int *root;           /* q */
} terms;

static int same_numeric(const sterm *a, const sterm *b)
{
    if (a->nn != b->nn) return 0;
    for (int c = 0; c < a->nn; c++) if (a->nvar[c] != b->nvar[c]) return 0;
    return 1;
}

/* Has each row a common coefficient vector for its basis, and each factor a
   reference level? 0 when a condition of gram_operator() does not hold. */
static int read_terms(const sctx *S, terms *D)
{
    int one = -1, slots = 0;
    memset(D, 0, sizeof(*D));
    D->t = (const sterm **) xtx_alloc(at_least_one(S->nt), sizeof(sterm *));
    for (int j = 0; j < S->nt; j++) {
	const sterm *T = S->t + j;
	if (T->L < 0 || T->nf > INT_MAX - slots) return 0;
	slots += T->nf;
	if (T->nf || T->nn) D->t[D->nt++] = T;
	else if (one >= 0) return 0;
	else one = T->off;
    }
    int nt = D->nt;
    if (one < 0 || !nt || !slots || S->n > INT_MAX) return 0;
    D->fterm = (const sterm **) xtx_alloc(slots, sizeof(sterm *));
    D->fcomp = (int *) xtx_alloc(slots, sizeof(int));
    D->fvar = (int *) xtx_alloc(slots, sizeof(int));
    int *owner = (int *) xtx_alloc(slots, sizeof(int));
    D->owner = (int **) xtx_alloc(nt, sizeof(int *));
    for (int j = 0; j < nt; j++) {
	D->owner[j] = owner;
	for (int c = 0; c < D->t[j]->nf; c++) {
	    const sterm *T = D->t[j];
	    if (!T->cmap[c] || T->adj[c]) return 0;
	    int f = 0;
	    while (f < D->nf && D->fvar[f] != T->fvar[c]) f++;
	    *owner++ = f;
	    if (f < D->nf) {
		const sterm *U = D->fterm[f];
		int d = D->fcomp[f];
		if (!xtx_same_partition(xtx_membership(U,d,S->n),xtx_membership(T,c,S->n)) ||
                    (U->cmap[d] != T->cmap[c] &&
		    memcmp(U->cmap[d], T->cmap[c], sizeof(int) * (size_t) T->nrc[c]))) return 0;
		continue;
	    }
	    int without = 0;
	    for (int a = 0; a < T->nrc[c]; a++) without += T->cmap[c][a] < 0;
	    if (without != 1) return 0;
	    D->fvar[D->nf] = T->fvar[c];
	    D->fterm[D->nf] = T;
	    D->fcomp[D->nf++] = c;
	}
    }
    int nf = D->nf;
    D->start = (int *) xtx_alloc(nt, sizeof(int));
    D->pure = (const sterm **) xtx_alloc(nt, sizeof(sterm *));
    int *alone = (int *) xtx_alloc(nf, sizeof(int));
    memset(alone, 0, sizeof(int) * (size_t) nf);
    for (int j = 0; j < nt; j++) {
	const sterm *T = D->t[j];
	D->crossed |= T->nf > 1;
	if (T->nf == 1 && !T->nn) alone[D->owner[j][0]]++;
	if (T->nf) continue;
	for (int i = 0; i < D->npure; i++) if (same_numeric(D->pure[i], T)) return 0;
	D->pure[D->npure++] = T;
    }
    for (int f = 0; f < nf; f++) if (alone[f] != 1) return 0;
    int *first = (int *) xtx_alloc((size_t) D->npure + 1, sizeof(int));
    double q = 1, k = 1;
    first[0] = 0;
    for (int i = 0; i < D->npure; i++) {
	first[i + 1] = (int) q;
	q += D->pure[i]->ns;
	if (q > 46340) return 0;
    }
    for (int j = 0; j < nt; j++) {
	const sterm *T = D->t[j];
	int i = 0;
	if (T->nn) {
	    while (i < D->npure && !same_numeric(D->pure[i], T)) i++;
	    if (i++ == D->npure) return 0;
	}
	D->start[j] = first[i];
	k += T->ns;
	if (k > INT_MAX) return 0;
    }
    D->q = (int) q;
    D->k = (int) k;
    D->root = (int *) xtx_alloc(D->q, sizeof(int));
    D->root[0] = one;
    for (int i = 0, a = 1; i < D->npure; i++)
	for (int u = 0; u < D->pure[i]->ns; u++) D->root[a++] = D->pure[i]->off + num_offset(D->pure[i], u);
    return 1;
}

static int levels_of(const terms *D, int f) { return D->fterm[f]->nrc[D->fcomp[f]]; }

/* The codes of a factor, from 1. */
static const int *codes_of(const terms *D, int f) { return D->fterm[f]->code[D->fcomp[f]]; }

/* Row addresses belong to the current binding, never to a saved plan. */
static const xtx_partition *cell_axes(const terms *D, int n)
{
    xtx_partition *axes = xtx_alloc(D->nf,sizeof(*axes));
    for (int f = 0; f < D->nf; f++)
        axes[f] = xtx_membership(D->fterm[f],D->fcomp[f],n);
    return axes;
}

/* The basis columns 1 .. q - 1: numeric variables, and their products. */
static const double **basis_of(const terms *D, int n)
{
    const double **x = (const double **) xtx_alloc(D->q, sizeof(double *));
    x[0] = NULL;
    for (int i = 0, a = 1; i < D->npure; i++) {
	const sterm *T = D->pure[i];
	for (int u = 0; u < T->ns; u++) {
	    const double *one = T->num[0] + (xtx_len) n * (u % T->nnc[0]);
	    if (T->nn > 1) {
		double *z = (double *) xtx_alloc(at_least_one(n), sizeof(double));
		memcpy(z, one, sizeof(double) * (size_t) n);
		for (int c = 1, rest = u / T->nnc[0]; c < T->nn; rest /= T->nnc[c++]) {
		    const double *v = T->num[c] + (xtx_len) n * (rest % T->nnc[c]);
		    for (int r = 0; r < n; r++) z[r] *= v[r];
		}
		one = z;
	    }
	    x[a++] = one;
	}
    }
    return x;
}

/* The one-based coefficients of a term, one per basis column, for a level of
   each factor (from 0); 0 at the reference level of one of them. */
static void coefficients(const terms *D, int j, const int *level, int *out)
{
    const sterm *T = D->t[j];
    int col = T->off + 1, none = 0;
    for (int c = 0; c < T->nf; c++) {
	int f = D->owner[j][c];
	int a = T->cmap[c][level[f]];
	if (a < 0) none = 1;
	else col += a * T->fstride[c];
    }
    for (int u = 0; u < T->ns; u++) out[u] = none ? 0 : col + num_offset(T, u);
}

/* ------------------------------------------------------------------------
   Cells.
   ------------------------------------------------------------------------ */

/* One complete factorial, over the factors of `part`: writes it to `b` and
   marks its coefficients in `seen`, or returns 0. In a factorial the
   coefficients become deviations from the basis; the inverse change of
   basis is inclusion-exclusion over the subsets of factors. */
static int add_part(const terms *D, int one, int m, const int *tag, const int *index, const int *term,
		    const int *code, char *seen, int p, ints *b)
{
    int nf = D->nf, k = D->k, q = D->q, groups = 0;
    int marginal = one >= 0 && nf > 1, crossed = !marginal && nf > 1;
    double all = 1;
    for (int f = 0; f < nf; f++) if (one < 0 || f == one) all *= levels_of(D, f);
    int *by = NULL, *first = NULL;
    if (marginal) {
	int nl = levels_of(D, one), *slot = (int *) xtx_alloc(nl, sizeof(int));
	memset(slot, 0, sizeof(int) * (size_t) nl);
	by = (int *) xtx_alloc(m, sizeof(int));
	first = (int *) xtx_alloc(nl, sizeof(int));
	for (int a = 0; a < m; a++) {
	    int l = code[one + (xtx_len) nf * a];
	    if (!slot[l]) { first[groups] = a; slot[l] = ++groups; }
	    by[a] = slot[l] - 1;
	}
    }
    int size = marginal ? groups : m;
    if (size != all || nf > 30) return 0;
    /* its entries of a cell, by basis column */
    int count = (int) ((1u << (marginal ? 1 : nf)) - 1), l = 0, nr = 0;
    int *rows = (int *) xtx_alloc(k, sizeof(int)), *times = (int *) xtx_alloc(q, sizeof(int)),
	*local = (int *) xtx_alloc(q, sizeof(int)), *where = (int *) xtx_alloc(q, sizeof(int));
    memset(times, 0, sizeof(int) * (size_t) q);
    for (int i = 1; i < k; i++) {
	int j = term[i];
	if (!D->t[j]->nf || (one >= 0 && D->owner[j][0] != one)) continue;
	rows[nr++] = i;
	times[tag[i] - 1]++;
    }
    for (int h = 0; h < q; h++) {
	if (!times[h]) continue;
	if (times[h] != count) return 0;
	where[h] = l;
	local[l++] = h;
    }
    /* every cell but one has deviations: that with all the factors */
    int *cell = (int *) xtx_alloc(size, sizeof(int)), nc = 0;
    for (int c = 0; c < size; c++) {
	const int *ix = index + (xtx_len) k * (first ? first[c] : c);
	int any = 0;
	for (int r = 0; r < nr; r++) any |= ix[rows[r]] != 0;
	if (any) cell[nc++] = c;
    }
    if (nc != size - 1 || (double) l * nc > p) return 0;
    xtx_len len = (xtx_len) l * nc;
    int *dest = (int *) xtx_alloc(at_least_one(len), sizeof(int));
    memset(dest, 0, sizeof(int) * (size_t) len);
    /* the coefficient with the most factors, and their number */
    int *most = (int *) xtx_alloc(at_least_one(len), sizeof(int));
    memset(most, 0, sizeof(int) * (size_t) len);
    for (int c = 0; c < nc; c++) {
	const int *ix = index + (xtx_len) k * (first ? first[cell[c]] : cell[c]);
	for (int r = 0; r < nr; r++) {
	    int d = D->t[term[rows[r]]]->nf;
	    xtx_len i = where[tag[rows[r]] - 1] + (xtx_len) l * c;
	    if (ix[rows[r]] && d > most[i]) { dest[i] = ix[rows[r]]; most[i] = d; }
	}
    }
    int *position = crossed ? (int *) xtx_alloc(p, sizeof(int)) : NULL;
    for (xtx_len i = 0; i < len; i++) {
	if (!dest[i] || seen[dest[i] - 1]) return 0;
	seen[--dest[i]] = 1;
	if (crossed) position[dest[i]] = (int) i + 1;
    }
    int head[4] = {l, nc, groups, crossed ? count : 0};
    append(b, head, 4);
    append(b, local, l);
    append(b, dest, len);
    append(b, cell, nc);
    if (marginal) append(b, by, m);
    if (!crossed) return 1;
    int *sign = add(b, count * len), *filled = (int *) xtx_alloc(l, sizeof(int));
    for (int c = 0; c < nc; c++) {
	const int *ix = index + (xtx_len) k * cell[c];
	memset(filled, 0, sizeof(int) * (size_t) l);
	for (int r = 0; r < nr; r++) {
	    int h = where[tag[rows[r]] - 1], a = ix[rows[r]], odd = 0;
	    if (a) {
		if (!seen[a - 1]) return 0;
		odd = (D->t[term[rows[r]]]->nf ^ most[h + (xtx_len) l * c]) & 1;
		a = position[a - 1];
	    }
	    sign[filled[h]++ + count * (h + (xtx_len) l * c)] = odd ? -a : a;
	}
    }
    return 1;
}

static void add_cells(const terms *D, int p, int m, const int *map, int nmap, const int *first,
		      const int *const *codes, ints *b, int *head)
{
    int nf = D->nf, k = D->k;
    int *tag = (int *) xtx_alloc(k, sizeof(int)), *term = (int *) xtx_alloc(k, sizeof(int)),
	*index = (int *) xtx_alloc((size_t) k * m, sizeof(int)), *code = (int *) xtx_alloc((size_t) nf * m, sizeof(int));
    tag[0] = 1;
    term[0] = -1;
    for (int j = 0, i = 1; j < D->nt; j++)
	for (int u = 0; u < D->t[j]->ns; u++, i++) { tag[i] = D->start[j] + u + 1; term[i] = j; }
    for (int a = 0; a < m; a++) {
	int *ix = index + (xtx_len) k * a, *level = code + (xtx_len) nf * a;
	for (int f = 0; f < nf; f++) level[f] = codes[f][first[a] - 1] - 1;
	*ix++ = D->root[0] + 1;
	for (int j = 0; j < D->nt; ix += D->t[j++]->ns) coefficients(D, j, level, ix);
    }
    append(b, tag, k);
    append(b, index, (xtx_len) k * m);
    append(b, &nmap, 1);
    append(b, map, nmap);
    /* the factorials, if they and the basis have every coefficient once */
    int crossed = D->crossed, parts = 0;
    char *seen = (char *) xtx_alloc(p, 1);
    memset(seen, 0, p);
    xtx_len before = b->n;
    for (int h = 0; h < D->q; h++) seen[D->root[h]] = 1;
    for (int f = 0; f < (crossed ? 1 : nf); f++)
	if (!add_part(D, crossed ? -1 : f, m, tag, index, term, code, seen, p, b)) { parts = -1; break; }
	else parts++;
    for (int j = 0; j < p && parts >= 0; j++) if (!seen[j]) parts = -1;
    if (parts < 0) b->n = before;
    head[NPART] = parts < 0 ? 0 : parts;
}

/* ------------------------------------------------------------------------
   Pairs of levels.
   ------------------------------------------------------------------------ */

/* Per factor, the coefficients of each level (rows x levels) and their
   one-based basis columns. */
typedef struct { int rows, *id, *tag; } levels_id;

typedef struct {
    int q, pass;
    double left;         /* remaining coefficient visits allowed for pairs */
    xtx_len moments;     /* before this block */
    xtx_len *count;      /* p + 1: entries of each column of the triangle */
    int *diag, *row, *at;
    int nc, *coordinates;
} pattern;

/* The products of the coefficients of m groups: rows a of `x` (at level la[g],
   or g) with rows b of `y`. Those of a symmetric block once (lower). */
static int add_products(pattern *H, int m, const levels_id *x, const int *la, const levels_id *y, const int *lb,
			int lower)
{
    for (int a = 0; a < x->rows; a++)
	for (int b = 0; b < (lower ? a + 1 : y->rows); b++) {
	    int lo = x->tag[a], hi = y->tag[b], c = 0;
	    if (lo > hi) { int s = lo; lo = hi; hi = s; }
	    int key = lo + (hi - 1) * H->q;
	    while (c < H->nc && H->coordinates[c] != key) c++;
	    double found = 0;
	    for (int g = 0; g < m; g++) {
		int i = x->id[a + (xtx_len) x->rows * (la ? la[g] : g)], j = y->id[b + (xtx_len) y->rows * (lb ? lb[g] : g)];
		if (!i || !j) continue;
		found += i == j ? 1 : 2;
		if (i > j) { int s = i; i = j; j = s; }
		if (!H->pass) { if (i != j) H->count[j - 1]++; continue; }
		int at = (int) (H->moments + (xtx_len) c * m + g);
		if (i == j) { H->diag[i - 1] = at; continue; }
		xtx_len e = H->count[j - 1]++;
		H->row[e] = i - 1;
		H->at[e] = at;
	    }
	    if (found && c == H->nc) H->coordinates[H->nc++] = key;
	    if (!H->pass && (H->left -= found) <= 0) return 0;
	}
    return 1;
}

static int add_pairs(const terms *D, int p, int n, const int *const *codes,
		     double work, double bytes, ints *b, int *head)
{
    int nf = D->nf, q = D->q, widest = q;
    double blocks = 1 + (double) nf * (nf + 1.0) / 2;
    if (blocks > INT_MAX) return 0;
    /* Only additive designs reach this path. Each pair visits two
       coefficients. Bound these visits by the factor entries of the rows. */
    levels_id *x = (levels_id *) xtx_alloc(nf, sizeof(levels_id));
    for (int f = 0; f < nf; f++) x[f].rows = 0;
    for (int j = 0; j < D->nt; j++) if (D->t[j]->nf) x[D->owner[j][0]].rows += D->t[j]->ns;
    double edges = 0, ids = 0;
    for (int f = 0; f < nf; f++) {
	for (int g = 0; g < f; g++) {
	    double slots = fmin(n, (double) levels_of(D, f) * levels_of(D, g));
	    ids += slots;
	    edges += (double) x[f].rows * x[g].rows * slots;
	}
	if (2 * edges >= (double) n * (D->k - q) || ids * sizeof(int) > bytes) return 0;
    }
    int *level = (int *) xtx_alloc(nf, sizeof(int));
    for (int f = 0; f < nf; f++) {
	int nl = levels_of(D, f), rows = x[f].rows;
	if (rows > widest) widest = rows;
	x[f].id = (int *) xtx_alloc((size_t) rows * nl, sizeof(int));
	x[f].tag = (int *) xtx_alloc(rows, sizeof(int));
	for (int l = 0; l < nl; l++)
	    for (int j = 0, r = 0; j < D->nt; j++) {
		if (!D->t[j]->nf || D->owner[j][0] != f) continue;
		level[f] = l;
		coefficients(D, j, level, x[f].id + r + (xtx_len) rows * l);
		for (int u = 0; u < D->t[j]->ns; u++) x[f].tag[r++] = D->start[j] + u + 1;
	    }
    }
    levels_id base = {q, (int *) xtx_alloc(q, sizeof(int)), (int *) xtx_alloc(q, sizeof(int))};
    for (int h = 0; h < q; h++) { base.id[h] = D->root[h] + 1; base.tag[h] = h + 1; }
    int most = 0;
    for (int f = 0; f < nf; f++) if (levels_of(D, f) > most) most = levels_of(D, f);
    int *zero = (int *) xtx_alloc(most, sizeof(int));  /* (the basis, at every level) */
    memset(zero, 0, sizeof(int) * (size_t) most);
    /* the observed pairs of levels of each two factors */
    typedef struct { int m, how, i, j; const int *la, *lb, *ids; xtx_len nids; } group;
    group *G = (group *) xtx_alloc((size_t) blocks, sizeof(group));
    int nb = 0;
    G[nb++] = (group) {1, ONE, 0, 0, NULL, NULL, NULL, 0};
    for (int i = 0; i < nf; i++) {
	G[nb++] = (group) {levels_of(D, i), FACTOR, i, 0, NULL, NULL, NULL, 0};
	for (int j = 0; j < i; j++) {
	    const int *two[2] = {codes[i], codes[j]};
	    int nl[2] = {levels_of(D, i), levels_of(D, j)}, *map, *first = NULL;
	    double table = (double) nl[0] * nl[1];
	    map = table < n ? NULL : xtx_alloc(n, sizeof(int));
	    xtx_len m = xtx_code_groups(2, two, nl, n, n - 1, &map, &first);
	    if (m == -2) xtx_error("invalid factor code");
	    if (m < 1) { m = n; for (int r = 0; r < n; r++) map[r] = r + 1; }
	    int *la = (int *) xtx_alloc((size_t) m, sizeof(int)), *lb = (int *) xtx_alloc((size_t) m, sizeof(int));
	    for (xtx_len g = 0; g < m; g++) {
		xtx_len r = first ? first[g] - 1 : g;
		la[g] = two[0][r] - 1;
		lb[g] = two[1][r] - 1;
	    }
	    G[nb++] = (group) {(int) m, table < n ? TABLE : BYROW, i, j, la, lb, map, table < n ? (xtx_len) table : n};
	}
    }
    pattern H = {q, 0, work, 0, NULL, NULL, NULL, NULL, 0, NULL};
    H.count = (xtx_len *) xtx_alloc((size_t) p + 1, sizeof(xtx_len));
    memset(H.count, 0, sizeof(xtx_len) * ((size_t) p + 1));
    int **coordinates = (int **) xtx_alloc(nb, sizeof(int *)), *nc = (int *) xtx_alloc(nb, sizeof(int));
    xtx_len nnz = 0;
    /* first count the entries of the triangle, then place them */
    for (H.pass = 0; H.pass < 2; H.pass++) {
	H.moments = 0;
	for (int g = 0; g < nb; g++) {
	    const group *u = G + g;
	    if (!H.pass) coordinates[g] = (int *) xtx_alloc((size_t) widest * (widest + (size_t) q), sizeof(int));
	    H.coordinates = coordinates[g];
	    H.nc = H.pass ? nc[g] : 0;
	    int ok = u->how == ONE ? add_products(&H, 1, &base, NULL, &base, NULL, 1)
		: u->how == FACTOR ? add_products(&H, u->m, x + u->i, NULL, x + u->i, NULL, 1) &&
		                     add_products(&H, u->m, x + u->i, NULL, &base, zero, 0)
		: add_products(&H, u->m, x + u->i, u->la, x + u->j, u->lb, 0);
	    if (!ok) return 0;
	    nc[g] = H.nc;
	    H.moments += (xtx_len) u->m * H.nc;
	}
	if (H.pass) break;
	for (int j = 0; j <= p; j++) { xtx_len c = H.count[j]; H.count[j] = nnz; nnz += c; }
	if (nnz > INT_MAX || H.moments > INT_MAX) return 0;
	/* Compare the serialized triangle and values with the cell map,
	   indices and moments. Common solver arrays cancel out. */
	double ints_used = 2. * p + 1 + 2. * nnz;
	for (int g = 0; g < nb; g++)
	    if (nc[g]) ints_used += 5. + nc[g] + G[g].nids;
	if (ints_used * sizeof(int) + nnz * sizeof(double) > bytes) return 0;
	int *v = add(b, 2 * (xtx_len) p + 1 + 2 * nnz);
	H.diag = v;
	for (int j = 0; j < p; j++) v[j] = -1;
	for (int j = 0; j <= p; j++) v[p + j] = (int) H.count[j];
	H.row = v + 2 * (xtx_len) p + 1;
	H.at = H.row + nnz;
    }
    for (int j = 0; j < p; j++) if (H.diag[j] < 0) return 0;
    head[NMOMENT] = (int) H.moments;
    head[NNZ] = (int) nnz;
    for (int g = 0; g < nb; g++) {
	if (!nc[g]) continue;
	head[NPAIR]++;
	int h[5] = {G[g].m, G[g].how, G[g].i, G[g].j, nc[g]};
	append(b, h, 5);
	append(b, coordinates[g], nc[g]);
	append(b, G[g].ids, G[g].nids);
    }
    return 1;
}

/* The blocks of a plan, with the codes of the design it was made from. */
static const pair_block *read_pairs(const gplan *P, xtx_len len, const terms *D)
{
    reader r = {P->pair, 0, len, 1};
    pair_block *B = (pair_block *) xtx_alloc(at_least_one(P->npair), sizeof(pair_block));
    memset(B, 0, sizeof(pair_block) * (size_t) P->npair);
    const int **codes = (const int **) xtx_alloc(D->nf, sizeof(int *));
    /* Validate once per factor before using its codes both as slots and
       as subscripts into every table involving that factor. */
    for (int f = 0; f < D->nf; f++) {
	codes[f] = codes_of(D, f);
	int levels = levels_of(D, f), bad = 0;
	for (int i = 0; i < P->n; i++) bad |= codes[f][i] < 1 || codes[f][i] > levels;
	if (bad) xtx_error("invalid Gram code");
    }
    double total = 0;
    for (int g = 0; g < P->npair; g++) {
	const int *h = take(&r, 5, 0, INT_MAX);
	pair_block *b = B + g;
	if (h[1] > TABLE || h[2] >= D->nf || h[3] >= D->nf) invalid_plan();
	b->m = h[0];
	b->terms = h[4];
	total += (double) b->m * b->terms;
	b->coordinates = take(&r, b->terms, 1, P->q * P->q);
	if (h[1] == FACTOR) {
	    if (b->m != levels_of(D, h[2])) invalid_plan();
	    b->ids = codes[h[2]];
	}
	if (h[1] == BYROW) b->ids = take(&r, P->n, 1, b->m);
	if (h[1] == TABLE) {
	    b->a = codes[h[2]];
	    b->b = codes[h[3]];
	    b->na = levels_of(D, h[2]);
	    b->ids = take_any(&r, (double) b->na * levels_of(D, h[3]));
	}
    }
    if (r.at != r.len || total != P->nmoment) invalid_plan();
    return B;
}

static void pair_moments(int n, int q, const double *const *basis, const double *w,
                         int nblocks, const pair_block *blocks, double *out)
{
    /* Keep each row panel hot across all groupings. Their independent
       partial-sum intervals are whole multiples of BLOCK. */
    xtx_sums *sums = xtx_alloc(at_least_one(nblocks), sizeof(xtx_sums));
    int *slot = xtx_alloc(BLOCK, sizeof(int));
    double *one = xtx_alloc(BLOCK, sizeof(double));
    double work = 0;
    for (int r = 0; r < BLOCK; r++) one[r] = 1;
    double *start = out;
    for (int k = 0; k < nblocks; k++) {
        const pair_block *b = blocks + k;
        int m = b->m, t = b->terms;
        if (m < 1 || t < 1) xtx_error("invalid Gram block dimensions");
        xtx_len size = (xtx_len) m * t;
        xtx_zero(out, size);
        xtx_sums_init(sums + k, n, 2. * t, 1, &out, &size);
        out += size;
    }
    for (int i = 0, nr; i < n; i += nr) {
        out = start;
        nr = n - i < BLOCK ? n - i : BLOCK;
        const double *wi = w ? w + i : one;
        for (int k = 0; k < nblocks; k++) {
            const pair_block *b = blocks + k;
            int m = b->m;
            const int *ids;
            if (b->a) {
                for (int r = 0; r < nr; r++) {
                    int a = b->a[i + r], l = b->b[i + r];
                    slot[r] = b->ids[a - 1 + (xtx_len) b->na * (l - 1)];
                    if (slot[r] < 1 || slot[r] > m) xtx_error("invalid Gram slot");
                }
                ids = slot;
            } else ids = b->ids ? b->ids + i : NULL;
            for (int j = 0; j < b->terms; j++) {
                int c = b->coordinates[j] - 1;
                const double *u = c % q ? basis[c % q] + i : one;
                const double *v = c / q ? basis[c / q] + i : one;
                double *z = out + (xtx_len) m * j;
                /* Coordinate zero just sums the weights. Without ids
                   the grouping is global, so accumulate in a scalar. */
                if (!c && ids) {
                    for (int r = 0; r < nr; r++) z[ids[r] - 1] += wi[r];
                } else if (ids) {
                    for (int r = 0; r < nr; r++) z[ids[r] - 1] += wi[r] * v[r] * u[r];
                } else {
                    double sum = z[0];
                    for (int r = 0; r < nr; r++) sum += wi[r] * v[r] * u[r];
                    z[0] = sum;
                }
                xtx_contraction_work(&work, nr);
            }
            xtx_sums_add(sums + k, nr);
            out += (xtx_len) m * b->terms;
        }
    }
    for (int k = 0; k < nblocks; k++) xtx_sums_end(sums + k);
}

/* ------------------------------------------------------------------------
   The plan of a design.
   ------------------------------------------------------------------------ */

/* A factor, or a factor times a numeric variable, partitions the intercept or
   that variable: the columns of its levels, and the column that they sum to
   but for the reference level. */
static int add_blocks(const sctx *S, ints *b)
{
    int nb = 0;
    for (int j = 0; j < S->nt; j++) {
	const sterm *T = S->t + j;
	if (T->nf != 1 || T->nn > 1 || !T->cmap[0] || (T->nn && T->nnc[0] != 1) || !T->count) continue;
	int base = -1;
	for (int i = 0; i < S->nt; i++) {
	    const sterm *U = S->t + i;
	    if (U->nf || U->nn != T->nn || (T->nn && U->nvar[0] != T->nvar[0]) || U->count != 1) continue;
	    if (base >= 0) { base = -1; break; }
	    base = U->off;
	}
	if (base < 0) continue;
	int v[3] = {base, T->off, T->count};
	append(b, v, 3);
	nb++;
    }
    return nb;
}

xtx_len xtx_core_gop_plan(const sctx *S, int p, int moments, int **plan)
{
    ints b = {NULL, 0, 0};
    terms D;
    int head[HEAD] = {0};
    head[NCOL] = p;
    add(&b, HEAD);
    if (S) head[NBLOCK] = add_blocks(S, &b);
    if (S && S->n > 1 && moments && read_terms(S, &D) && (moments > 1 || D.nf == 1)) {
	int n = (int) S->n, nf = D.nf;
	const int **codes = (const int **) xtx_alloc(nf, sizeof(int *));
	int *levels = (int *) xtx_alloc(nf, sizeof(int));
	for (int f = 0; f < nf; f++) { codes[f] = codes_of(&D, f); levels[f] = levels_of(&D, f); }
	/* Compare repeated products. The map is prepared once. Each cell
	   gathers and scatters k entries and visits q squared moments. */
	double k = D.k, q = D.q, rows = 2. * n * k, cell = 2 * k + q * q;
	int limit = (int) (rows / cell);
        int grid = xtx_grid_size(nf,cell_axes(&D,n),limit);
        int nmap = grid ? grid : n;
        int *map = limit && !grid ? xtx_alloc(n,sizeof(int)) : NULL, *first = NULL;
        xtx_len m = limit ? xtx_code_groups(nf,codes,levels,n,limit,&map,&first) : -1;
	if (m == -2) xtx_error("invalid factor code");
	xtx_len before = b.n;
	append(&b, D.root, D.q);
	head[NROW] = n;
	head[NBASIS] = D.q;
	head[NENTRY] = D.k;
	/* Pair summaries require additional row scans. Keep cheap cell
	   products when even one more pass costs as much as the product. */
	double work = m > 0 ? m * cell - n : rows;
	double bytes = m > 0 ? (nmap + k + k * m) * sizeof(int) + m * q * q * sizeof(double) : INFINITY;
	xtx_len start = b.n;
	if (nf > 1 && !D.crossed && work > 0 && add_pairs(&D, p, n, codes, work, bytes, &b, head))
	    head[KIND] = PAIRS;
	else if (m > 0) {
	    b.n = start;
	    head[KIND] = CELLS;
	    head[COUNT] = (int) m;
	    add_cells(&D, p, (int) m, map, nmap, first, codes, &b, head);
	}
	if (head[KIND] == ROWS) {
	    b.n = before;
	    head[NROW] = head[NBASIS] = head[NENTRY] = 0;
	}
    }
    memcpy(b.v, head, sizeof(int) * HEAD);
    *plan = b.v;
    return b.n;
}

/* ------------------------------------------------------------------------
   The numbers.
   ------------------------------------------------------------------------ */

/* Their first two entries: the solver asked for (it gives the length), and
   the one that works; then ridge, diag(X'WX), the diagonal that the solver
   divides by, and a pivot per block (p, p, p, nblock). */
typedef struct {
    double *solver, *ridge, *d, *D, *pivot;
    double *values;      /* CELLS: the moments (q q m); PAIRS: the triangle (nnz) */
    double *common, *part;  /* the factor of the basis; then per part, those of
			       its cells (l l m), what they share with the basis
			       (l m x q) and the factor of what is left (q q) */
    xtx_len size;
} numbers;

static xtx_len part_size(const gplan *P, const gpart *g)
{
    xtx_len lm = (xtx_len) g->l * g->m;
    return lm * g->l + lm * P->q + (xtx_len) P->q * P->q;
}

/* Check a supplied length before forming pointers. During sizing and
   construction the length follows from the plan (len = -1). */
static numbers layout_numbers(const gplan *P, int solver, double *v, xtx_len len)
{
    numbers N = {0};
    xtx_len p = P->p, q2 = (xtx_len) P->q * P->q;
    xtx_len ridge = 2, d = ridge + p, D = d + p, pivot = D + p, values = pivot + P->nblock;
    xtx_len common = values + (P->kind == CELLS ? q2 * P->m : P->kind == PAIRS ? P->nnz : 0);
    int factors = solver == XTX_GOP_FACTORS && P->kind == CELLS && P->npart;
    N.size = common;
    if (factors) {
	N.size += q2;
	for (int j = 0; j < P->npart; j++) N.size += part_size(P, P->part + j);
    }
    if (!v) return N;
    if (len >= 0 && (N.size != len || (!factors && v[1] == XTX_GOP_FACTORS)))
	xtx_error("invalid numbers of a Gram operator");
    N.solver = v;
    N.ridge = v + ridge;
    N.d = v + d;
    N.D = v + D;
    N.pivot = v + pivot;
    N.values = v + values;
    N.common = v + common;
    if (factors) N.part = N.common + q2;
    return N;
}

xtx_len xtx_core_gop_size(const int *plan, xtx_len len, int solver)
{
    gplan P;
    plan_read(plan, len, 0, &P);
    return layout_numbers(&P, solver, NULL, -1).size;
}

/* mom: the q x q moments of each cell; diag (p): diag(X'WX); prod (p x
   nrhs): X' rhs, not weighted. */
static void cell_moments(const gplan *c, const terms *D, const double *const *basis, const double *w,
                         int nrhs, const double *rhs, double *mom, double *diag, double *prod)
{
    int n = c->n, q = c->q, k = c->k, m = c->m, p = c->p;
    const int *b = c->tag, *ix = c->index;
    const xtx_partition *grid = c->nmap < n ? cell_axes(D,n) : NULL;
    if (grid && xtx_grid_size(D->nf,grid,c->nmap) != c->nmap) invalid_plan();
    double *score = NULL;
    /* Wide response batches on additive designs may have many more cell
       coordinates than coefficients. Bound scratch by the larger of the
       moment table and the output, otherwise scatter directly. */
    if (nrhs && (nrhs <= q || (xtx_len) m * q <= p))
        score = (double *) xtx_alloc((size_t) m * q * nrhs, sizeof(double));
    xtx_zero(mom, (xtx_len) m * q * q);
    xtx_zero(diag, p);
    if (nrhs) xtx_zero(prod, (xtx_len) p * nrhs);
    if (score) xtx_zero(score, (xtx_len) m * q * nrhs);
    double *v = (double *) xtx_alloc(q, sizeof(double));
    v[0] = 1;
    double *part[2] = {mom, score ? score : prod};
    xtx_len size[2] = {(xtx_len) m * q * q, score ? (xtx_len) m * q * nrhs : (xtx_len) p * nrhs};
    xtx_sums sums;
    xtx_sums_init(&sums, n, q * (q + 1.0) / 2 + (double) q * nrhs, nrhs ? 2 : 1, part, size);
    for (int from = 0, to; from < n; from = to) {
        to = from + (int) xtx_sums_room(&sums, n - from);
        for (int i = from; i < to; i++) {
            interrupt(i);
            int at = grid ? xtx_grid_index(D->nf,grid,i) : i;
            if (at < 0) xtx_error("invalid factor code");
            int id = c->map[at];
            if (id < 1 || id > m) xtx_error("invalid cell id");
            xtx_len a = (xtx_len)(id-1)*q;
            double wi = w ? w[i] : 1;
            for (int j = 1; j < q; j++) v[j] = basis[j][i];
            for (int j = 0; j < q; j++) {
                double *u = mom + (a + j) * q, t = wi * v[j];
                for (int h = 0; h <= j; h++) u[h] += t * v[h];
            }
            for (int h = 0; h < nrhs; h++) {
                double y = rhs[i + (xtx_len) n * h];
                if (score) {
                    double *dest = score + a * nrhs + (xtx_len) h * q;
                    for (int j = 0; j < q; j++) dest[j] += y * v[j];
                } else {
                    const int *cols = ix + (xtx_len)(id-1)*k;
                    double *dest = prod + (xtx_len) h * p;
                    for (int j = 0; j < k; j++)
                        if (cols[j]) dest[cols[j] - 1] += y * v[b[j] - 1];
                }
            }
        }
        xtx_sums_add(&sums, to - from);
    }
    xtx_sums_end(&sums);
    for (xtx_len a = 0; a < m; a++) {
        double *u = mom + a * q * q;
        for (int j = 0; j < q; j++)
            for (int h = 0; h < j; h++) u[j + h * q] = u[h + j * q];
        for (int j = 0; j < k; j++) {
            int col = ix[a * k + j], h = b[j] - 1;
            if (!col) continue;
            diag[col - 1] += u[h * (q + 1)];
            if (score) for (int l = 0; l < nrhs; l++)
                prod[col - 1 + (xtx_len) p * l] += score[(a * nrhs + l) * q + h];
        }
    }
}

/* z += T' blockdiag(M) T x, in coefficient order. */
static void cell_mult(const gplan *c, const double *mom, int nrhs, const double *x, double *z)
{
    int q = c->q, k = c->k, p = c->p;
    const int *b = c->tag, *ix = c->index;
    double *a = (double *) xtx_alloc(q, sizeof(double)), *y = (double *) xtx_alloc(q, sizeof(double));
    for (int i = 0; i < c->m; i++, ix += k, mom += (xtx_len) q * q) {
        interrupt(i);
        for (int l = 0; l < nrhs; l++) {
            const double *from = x + (xtx_len) l * p;
            double *to = z + (xtx_len) l * p;
            xtx_zero(a, q);
            xtx_zero(y, q);
            for (int j = 0; j < k; j++)
                if (ix[j]) a[b[j] - 1] += from[ix[j] - 1];
            for (int j = 0; j < q; j++)
                for (int h = 0; h < q; h++) y[h] += mom[h + (xtx_len) q * j] * a[j];
            for (int j = 0; j < k; j++)
                if (ix[j]) to[ix[j] - 1] += y[b[j] - 1];
        }
    }
}

/* Lower Cholesky factors of m blocks of size q, in place: 0 when a pivot is
   small next to its entry of `scale` (NULL: of the block's diagonal). The
   blocks hold a few basis columns each: no blocking, no BLAS call. */
static int cell_factor(int m, int q, double *a, const double *total)
{
    double *scale = (double *) xtx_alloc(q, sizeof(double));
    for (int i = 0; i < m; i++, a += (xtx_len) q * q) {
        interrupt(i);
        for (int j = 0; j < q; j++) scale[j] = total ? total[j] : a[j * (xtx_len) (q + 1)];
        for (int j = 0; j < q; j++) {
            double *col = a + (xtx_len) j * q, d = col[j];
            for (int h = 0; h < j; h++) d -= a[j + (xtx_len) h * q] * a[j + (xtx_len) h * q];
            /* (false for NaN) */
            if (!(d > 0) || !isfinite(d) || d <= SMALL * scale[j]) return 0;
            d = sqrt(d);
            col[j] = d;
            for (int h = 0; h < j; h++) {
                const double *prev = a + (xtx_len) h * q;
                double u = prev[j];
                for (int r = j + 1; r < q; r++) col[r] -= prev[r] * u;
            }
            for (int r = j + 1; r < q; r++) col[r] /= d;
        }
    }
    return 1;
}

/* Solve with these factors: x (m q x nrhs) in place. */
static void cell_solve(int m, int q, const double *a, int nrhs, double *x)
{
    xtx_len ld = (xtx_len) m * q;
    for (int i = 0; i < m; i++, a += (xtx_len) q * q) {
        interrupt(i);
        for (int l = 0; l < nrhs; l++) {
            double *z = x + (xtx_len) i * q + ld * l;
            for (int j = 0; j < q; j++) {
                z[j] /= a[j + (xtx_len) j * q];
                for (int r = j + 1; r < q; r++) z[r] -= a[r + (xtx_len) j * q] * z[j];
            }
            for (int j = q - 1; j >= 0; j--) {
                for (int r = j + 1; r < q; r++) z[j] -= a[r + (xtx_len) j * q] * z[r];
                z[j] /= a[j + (xtx_len) j * q];
            }
        }
    }
}

/* z = M x or M' x (p x nrhs), row i of M having +-1 in the one-based signed
   columns map[i k + ...] (0: none). */
static void cell_transform(int p, int k, const int *map, int nrhs, const double *x,
                           int transpose, double *z)
{
    xtx_zero(z, (xtx_len) p * nrhs);
    for (int h = 0; h < nrhs; h++, x += p, z += p)
        for (int i = 0; i < p; i++)
            for (int j = 0; j < k; j++) {
                int c = map[(xtx_len) i * k + j];
                if (!c) continue;
                int l = abs(c) - 1;
                if (transpose) z[l] += c > 0 ? x[i] : -x[i];
                else z[i] += c > 0 ? x[l] : -x[l];
            }
}

/* In deviations from the basis, the Gram matrix of a factorial is block
   diagonal but for the basis. Factor the blocks, and eliminate them from
   the basis. 0 when a block or the basis has no accurate factor. */
static int factor_cells(const gplan *P, numbers *N)
{
    int q = P->q, m = P->m;
    xtx_len q2 = (xtx_len) q * q;
    if (!P->npart) return 0;
    double *A = (double *) xtx_alloc(q2, sizeof(double)), *scale = (double *) xtx_alloc(q, sizeof(double));
    xtx_zero(A, q2);
    for (int a = 0; a < m; a++) for (xtx_len h = 0; h < q2; h++) A[h] += N->values[h + q2 * a];
    for (int j = 0; j < q; j++) scale[j] = A[j * (xtx_len) (q + 1)] += N->ridge[P->root[j]];
    memcpy(N->common, A, sizeof(double) * (size_t) q2);
    if (!cell_factor(1, q, N->common, scale)) return 0;
    double *v = N->part;
    for (int j = 0; j < P->npart; v += part_size(P, P->part + j++)) {
	const gpart *g = P->part + j;
	int l = g->l, nc = g->m;
	xtx_len lm = (xtx_len) l * nc;
	/* (a penalty couples the coefficients that the change of basis mixes) */
	if (g->count) for (xtx_len i = 0; i < lm; i++) if (N->ridge[g->dest[i]] != 0) return 0;
	const double *mom = N->values;
	if (g->groups) {
	    double *sums = (double *) xtx_alloc((size_t) q2 * g->groups, sizeof(double));
	    xtx_zero(sums, q2 * g->groups);
	    for (int a = 0; a < m; a++) for (xtx_len h = 0; h < q2; h++) sums[h + q2 * g->by[a]] += mom[h + q2 * a];
	    mom = sums;
	}
	double *L = v, *B = L + lm * l, *R = B + lm * q;
	for (int c = 0; c < nc; c++) {
	    const double *u = mom + q2 * g->cell[c];
	    for (int i = 0; i < l; i++) {
		for (int h = 0; h < l; h++) L[h + l * (i + (xtx_len) l * c)] = u[g->local[h] + (xtx_len) q * g->local[i]];
		L[i + l * (i + (xtx_len) l * c)] += N->ridge[g->dest[i + (xtx_len) l * c]];
		for (int h = 0; h < q; h++) B[i + (xtx_len) l * c + lm * h] = u[g->local[i] + (xtx_len) q * h];
	    }
	}
	double *C = (double *) xtx_alloc(at_least_one(lm * q), sizeof(double));
	memcpy(C, B, sizeof(double) * (size_t) (lm * q));
	if (!cell_factor(nc, l, L, NULL)) return 0;
	cell_solve(nc, l, L, q, B);
	for (int a = 0; a < q; a++)
	    for (int b = 0; b < q; b++) {
		double s = 0;
		for (xtx_len i = 0; i < lm; i++) s += C[i + lm * a] * B[i + lm * b];
		R[a + (xtx_len) q * b] = A[a + (xtx_len) q * b] - s;
	    }
	if (!cell_factor(1, q, R, scale)) return 0;
	if (g->count) {
	    memcpy(C, B, sizeof(double) * (size_t) (lm * q));
	    cell_transform((int) lm, g->count, g->sign, q, C, 0, B);
	}
    }
    return 1;
}

/* Solve with the basis and each factorial. This is the inverse for one
   factorial; additive factors ignore the terms between them, and count the
   inverse of the basis once. */
static void solve_cells(const gplan *P, const numbers *N, const double *r, double *z)
{
    int q = P->q, parts = P->npart;
    double *base = (double *) xtx_alloc(q, sizeof(double)), *a = (double *) xtx_alloc(q, sizeof(double)),
	*t = (double *) xtx_alloc(P->p, sizeof(double)), *u = (double *) xtx_alloc(P->p, sizeof(double));
    for (int h = 0; h < q; h++) a[h] = base[h] = r[P->root[h]];
    cell_solve(1, q, N->common, 1, a);
    for (int h = 0; h < q; h++) z[P->root[h]] = (1 - parts) * a[h];
    const double *v = N->part;
    for (int j = 0; j < parts; v += part_size(P, P->part + j++)) {
	const gpart *g = P->part + j;
	int lm = g->l * g->m;
	const double *L = v, *B = L + (xtx_len) lm * g->l, *R = B + (xtx_len) lm * q;
	for (int i = 0; i < lm; i++) t[i] = r[g->dest[i]];
	for (int h = 0; h < q; h++) {
	    const double *b = B + (xtx_len) lm * h;
	    double s = 0;
	    for (int i = 0; i < lm; i++) s += b[i] * t[i];
	    a[h] = base[h] - s;
	}
	cell_solve(1, q, R, 1, a);
	if (g->count) {
	    cell_transform(lm, g->count, g->sign, 1, t, 1, u);
	    cell_solve(g->m, g->l, L, 1, u);
	    cell_transform(lm, g->count, g->sign, 1, u, 0, t);
	} else cell_solve(g->m, g->l, L, 1, t);
	for (int h = 0; h < q; h++) {
	    const double *b = B + (xtx_len) lm * h;
	    z[P->root[h]] += a[h];
	    for (int i = 0; i < lm; i++) t[i] -= b[i] * a[h];
	}
	for (int i = 0; i < lm; i++) z[g->dest[i]] = t[i];
    }
}

/* Divide by the diagonal, after eliminating from each block the column that
   its indicators partition: what is left of the block is a diagonal minus a
   matrix of rank one. The correlations between blocks are ignored. */
static void solve_blocks(const gplan *P, const numbers *N, const double *r, double *z)
{
    for (int j = 0; j < P->p; j++) z[j] = r[j] / N->D[j];
    for (int b = 0; b < P->nblock; b++) {
	const int *g = P->block + 3 * (xtx_len) b;
	if (!(N->pivot[b] > 0)) continue;
	const double *c = N->d + g[1], *D = N->D + g[1];
	double *t = z + g[1], top = r[g[0]] / N->D[g[0]], s = 0;
	for (int j = 0; j < g[2]; j++) { t[j] -= c[j] / D[j] * top; s += c[j] * t[j]; }
	s /= N->pivot[b];
	double left = 0;
	for (int j = 0; j < g[2]; j++) { t[j] += c[j] / D[j] * s; left += c[j] * t[j]; }
	z[g[0]] -= left / N->D[g[0]];
    }
}

int xtx_core_gop_build(const int *plan, xtx_len len, const sctx *S, int solver, const double *w,
			const double *ridge, int nrhs, const double *rhs, double *diag, double *prod, double *v)
{
    gplan P;
    terms D;
    plan_read(plan, len, 1, &P);
    numbers N = layout_numbers(&P, solver, v, -1);
    int p = P.p;
    if (P.kind != ROWS) {
	if (!S || S->n != P.n || S->p != p || !read_terms(S, &D) || D.q != P.q ||
	    memcmp(D.root, P.root, sizeof(int) * (size_t) P.q)) xtx_error("the plan is that of another design");
	const double **basis = basis_of(&D, P.n);
	if (P.kind == CELLS) cell_moments(&P, &D, basis, w, nrhs, rhs, N.values, diag, prod);
	else {
	    double *m = (double *) xtx_alloc(at_least_one(P.nmoment), sizeof(double));
	    pair_moments(P.n, P.q, basis, w, P.npair, read_pairs(&P, plan + len - P.pair, &D), m);
	    for (int j = 0; j < p; j++) diag[j] = m[P.diag[j]];
	    for (int i = 0; i < P.nnz; i++) N.values[i] = m[P.at[i]];
	}
	for (const double *a = N.values; a < N.common; a++) if (!isfinite(*a)) return 0;
	for (int j = 0; j < p; j++) if (!isfinite(diag[j])) return 0;
    }
    N.solver[0] = solver;
    N.solver[1] = solver ? XTX_GOP_DIAGONAL : XTX_GOP_NONE;
    for (int j = 0; j < p; j++) {
	N.ridge[j] = ridge[j];
	N.d[j] = diag[j];
	N.D[j] = diag[j] + ridge[j];
	if (N.D[j] <= 0) N.D[j] = 1;
    }
    for (int b = 0; b < P.nblock; b++) {
	const int *g = P.block + 3 * (xtx_len) b;
	double s = N.D[g[0]];
	for (int j = g[1]; j < g[1] + g[2]; j++) s -= N.d[j] * (N.d[j] / N.D[j]);
	N.pivot[b] = solver == XTX_GOP_FACTORS && s > SMALL * N.D[g[0]] ? s : 0;
    }
    if (solver == XTX_GOP_FACTORS && P.kind == CELLS && factor_cells(&P, &N)) N.solver[1] = XTX_GOP_FACTORS;
    return 1;
}

/* The numbers of a plan that go with it. */
static numbers read_numbers(const gplan *P, const double *v, xtx_len len)
{
    int solver = len > 1 && v[0] >= XTX_GOP_NONE && v[0] <= XTX_GOP_FACTORS ? (int) v[0] : -1;
    if (solver < 0) xtx_error("invalid numbers of a Gram operator");
    return layout_numbers(P, solver, (double *) v, len);
}

void xtx_core_gop_mult(const int *plan, xtx_len len, const double *v, xtx_len nv, int nrhs, const double *x, double *z)
{
    gplan P;
    plan_read(plan, len, 0, &P);
    numbers N = read_numbers(&P, v, nv);
    int p = P.p;
    if (P.kind == ROWS) xtx_error("a Gram operator without moments");
    for (int h = 0; h < nrhs; h++)
	for (int j = 0; j < p; j++) z[(xtx_len) h * p + j] = N.ridge[j] * x[(xtx_len) h * p + j];
    if (P.kind == CELLS) { cell_mult(&P, N.values, nrhs, x, z); return; }
    for (int h = 0; h < nrhs; h++, x += p, z += p)
	for (int j = 0; j < p; j++) {
	    double s = N.d[j] * x[j], xj = x[j];
	    interrupt(j);
	    for (int i = P.start[j]; i < P.start[j + 1]; i++) {
		s += N.values[i] * x[P.row[i]];
		z[P.row[i]] += N.values[i] * xj;
	    }
	    z[j] += s;
	}
}

int xtx_core_gop_solve(const int *plan, xtx_len len, const double *v, xtx_len nv, int nrhs, const double *r, double *z)
{
    gplan P;
    plan_read(plan, len, 0, &P);
    numbers N = read_numbers(&P, v, nv);
    if (N.solver[1] == XTX_GOP_NONE) return 0;
    for (int h = 0; h < nrhs; h++, r += P.p, z += P.p)
	if (N.solver[1] == XTX_GOP_FACTORS) solve_cells(&P, &N, r, z);
	else solve_blocks(&P, &N, r, z);
    return 1;
}
