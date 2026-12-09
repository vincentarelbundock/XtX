/*
 *  xtx: groups of identical rows.
 *
 *  Two rows of a design (or Jacobian) give the same row-wise results when
 *  every input the row's entries depend on has the same bits: the codes of
 *  the factors and the values of the numeric variables used by the terms,
 *  the per-row scales, and an optional group code.  xtx_row_groups() hashes
 *  those bits, confirms every match by comparing the bits exactly, and
 *  returns, for each row, the 1-based id of its pattern (in order of first
 *  appearance) and the 1-based index of each pattern's first row.
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

#include <string.h>
#include <stdint.h>
#include <limits.h>
#include <R.h>
#include <Rinternals.h>
#include "xtx.h"

typedef struct {
    int nint, ndbl;
    const int **ic;       /* integer key columns */
    const double **dc;    /* double key columns */
} keycols;

static void add_int(keycols *K, const int *x) { K->ic[K->nint++] = x; }
static void add_dbl(keycols *K, const double *x) { K->dc[K->ndbl++] = x; }

/* Key columns of one design: variables used by a term with columns. */
static void design_keys(keycols *K, SEXP setup, SEXP variable, R_xlen_t n)
{
    SEXP factors = VECTOR_ELT(setup, XTX_SETUP_FACTORS);
    const int *nlevs = INTEGER(VECTOR_ELT(setup, XTX_SETUP_NLEVS)),
	*columns = INTEGER(VECTOR_ELT(setup, XTX_SETUP_COLUMNS)),
	*count = INTEGER(VECTOR_ELT(setup, XTX_SETUP_COUNT));
    int rhs_response = asInteger(VECTOR_ELT(setup, XTX_SETUP_RHS_RESPONSE)),
	nVar = asInteger(VECTOR_ELT(setup, XTX_SETUP_NVAR)),
	nterms = asInteger(VECTOR_ELT(setup, XTX_SETUP_NTERMS));
    const int *fac = nterms > 0 ? INTEGER(factors) : NULL;
    for (int i = 0; i < nVar; i++) {
	int used = 0;
	for (int k = 0; k < nterms; k++)
	    if (k != rhs_response && count[k] > 0 && fac[i + k * nVar]) used = 1;
	if (!used || columns[i] == 0) continue;
	SEXP v = VECTOR_ELT(variable, i);
	if (nlevs[i] > 0) {
	    add_int(K, INTEGER(v));
	} else {
	    const double *x = REAL_RO(v);
	    int nc = ncols(v);
	    for (int j = 0; j < nc; j++) add_dbl(K, x + (R_xlen_t)j * n);
	}
    }
}

static int design_nkeys(SEXP setup, SEXP variable)
{
    const int *columns = INTEGER(VECTOR_ELT(setup, XTX_SETUP_COLUMNS));
    int nVar = asInteger(VECTOR_ELT(setup, XTX_SETUP_NVAR)), total = 0;
    for (int i = 0; i < nVar; i++)
	total += columns[i] > 0 ? ncols(VECTOR_ELT(variable, i)) : 0;
    return total;
}

static R_INLINE uint64_t mix(uint64_t h, uint64_t x)
{
    /* splitmix64 finaliser on the combination */
    h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27; h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
}

static R_INLINE uint64_t dbl_bits(double x)
{
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

/* Count occupied hash buckets as a lower bound on distinct values. A
   collision can only lower the count. The bitset is small enough to avoid
   the random reads of representative rows in the exact hash table.
   Give up early on columns with many repeats and use the exact search. */
static int distinct_buckets_exceed(const double *x, R_xlen_t n, double limit)
{
    if (n < 4096 || n > (1L << 26) || limit > 0.75 * n) return 0;
    uint64_t size = 64;
    while (size < 2 * (uint64_t) n) size *= 2;
    uint64_t *seen = (uint64_t *) R_alloc((size_t) (size / 64), sizeof(uint64_t));
    memset(seen, 0, (size_t) (size / 8));
    R_xlen_t occupied = 0;
    for (R_xlen_t i = 0; i < n; i++) {
        uint64_t bucket = mix(0x1234567ULL, dbl_bits(x[i])) & (size - 1);
        uint64_t bit = UINT64_C(1) << (bucket & 63);
        uint64_t *word = &seen[bucket >> 6];
        occupied += (*word & bit) == 0;
        *word |= bit;
        if (occupied > limit) return 1;
        if ((i == 1023 && occupied < 768) || occupied + (n - i - 1) <= limit)
            break;
    }
    return 0;
}

static R_INLINE uint64_t row_hash(const keycols *K, R_xlen_t i)
{
    uint64_t h = 0x1234567ULL;
    for (int j = 0; j < K->nint; j++) h = mix(h, (uint64_t)(uint32_t) K->ic[j][i]);
    for (int j = 0; j < K->ndbl; j++) h = mix(h, dbl_bits(K->dc[j][i]));
    return h;
}

static R_INLINE int same_row(const keycols *K, R_xlen_t a, R_xlen_t b)
{
    for (int j = 0; j < K->nint; j++)
	if (K->ic[j][a] != K->ic[j][b]) return 0;
    for (int j = 0; j < K->ndbl; j++)
	if (dbl_bits(K->dc[j][a]) != dbl_bits(K->dc[j][b])) return 0;
    return 1;
}

/* The patterns of the rows of K: each row's 1-based id in mp (in order of
   first appearance), and their number U; or -1 as soon as more than
   `limit` distinct rows are seen (then mp is partly written). With
   `bound`, only whether the limit is exceeded: 0 as soon as it cannot be
   (U and the rows left, each a new pattern at most, within the limit),
   with mp partly written. */
static R_xlen_t hash_rows(const keycols *K, R_xlen_t n, double limit, int bound, int *mp)
{
    /* Each slot holds a representative row + 1. Its group id is already
       stored in map. Grow only when a new group would exceed half load. */
    R_xlen_t size = 128, mask = size - 1;
    PROTECT_INDEX table_index;
    SEXP table;
    PROTECT_WITH_INDEX(table = allocVector(INTSXP, size), &table_index);
    int *slot = INTEGER(table);
    memset(slot, 0, sizeof(int) * size);
    int U = 0;

    for (R_xlen_t i = 0; i < n; i++) {
	if (bound && (double) U + (double) (n - i) <= limit) break;
	uint64_t h = row_hash(K, i);
	R_xlen_t s = (R_xlen_t)(h & mask);
	while (slot[s] && !same_row(K, slot[s] - 1, i))
	    s = (s + 1) & mask;
	if (slot[s]) {
	    mp[i] = mp[slot[s] - 1];
	    continue;
	}
	if (++U > limit) {
	    UNPROTECT(1);
	    return -1;
	}
	if (U > size / 2) {
	    R_xlen_t old_size = size;
	    size *= 2;
	    for (int step = 1; step < 3 && size < 2 * n; step++) size *= 2;
	    mask = size - 1;
	    SEXP larger = PROTECT(allocVector(INTSXP, size));
	    int *next = INTEGER(larger);
	    memset(next, 0, sizeof(int) * size);
	    for (R_xlen_t j = 0; j < old_size; j++) {
		int row = slot[j];
		if (!row) continue;
		R_xlen_t k = (R_xlen_t)(row_hash(K, row - 1) & mask);
		while (next[k]) k = (k + 1) & mask;
		next[k] = row;
	    }
	    REPROTECT(table = larger, table_index);
	    UNPROTECT(1);
	    slot = next;
	    s = (R_xlen_t)(h & mask);
	    while (slot[s]) s = (s + 1) & mask;
	}
	slot[s] = (int) i + 1;
	mp[i] = U;
    }
    UNPROTECT(1);
    return bound ? 0 : U;
}

/* .Call(C_xtx_row_groups, setup1, vars1, s1, setup2, vars2, s2, group, max_ratio)
   Returns NULL as soon as more than max_ratio * n distinct rows are seen.
   Two rows that differ in one key column differ, so the rows have at least
   as many patterns as any key column has distinct values: when the limit
   is below n (otherwise it cannot be exceeded), the distinct values of
   one key column are counted first, by the same search on that column
   alone, which stops as soon as they exceed the limit, or as soon as they
   no longer can (the rows left, all new values at most, would not take
   them beyond it). When they exceed it, the rows exceed it too, and the
   answer (NULL) is the same as that of the search on every column, at
   the cost of one column instead of all of them. The
   column is the first numeric one (doubles), or none: a factor's codes
   take at most as many values as it has levels, and a numeric variable
   is the column whose values can be distinct in every row. When the
   limit is not exceeded, the search on every column follows, as without
   this bound (the pass over part of one column is then the cost of the
   bound: with the limit at half the rows n / 2, at most n / 2 + d rows,
   d the column's distinct values). */
SEXP xtx_row_groups(SEXP setup1, SEXP vars1, SEXP s1, SEXP setup2, SEXP vars2,
		   SEXP s2, SEXP group, SEXP max_ratio_)
{
    SEXP var1 = PROTECT(xtx_vars(setup1, vars1));
    SEXP var2 = PROTECT(isNull(setup2) ? R_NilValue : xtx_vars(setup2, vars2));
    R_xlen_t n = nrows(VECTOR_ELT(vars1, 0));
    if (n > INT_MAX) error("too many rows");
    double max_ratio = asReal(max_ratio_);

    int cap = design_nkeys(setup1, var1) + 4 +
	(isNull(setup2) ? 0 : design_nkeys(setup2, var2));
    keycols K;
    K.nint = K.ndbl = 0;
    K.ic = (const int **) R_alloc(cap, sizeof(int *));
    K.dc = (const double **) R_alloc(cap, sizeof(double *));
    design_keys(&K, setup1, var1, n);
    if (!isNull(setup2)) design_keys(&K, setup2, var2, n);
    if (!isNull(s1) && XLENGTH(s1) > 1) add_dbl(&K, REAL_RO(s1));
    if (!isNull(s2) && XLENGTH(s2) > 1) add_dbl(&K, REAL_RO(s2));
    if (!isNull(group)) add_int(&K, INTEGER(group));

    double limit = max_ratio * (double) n;
    if (limit < (double) n && K.ndbl > 0 && distinct_buckets_exceed(K.dc[0], n, limit)) {
	UNPROTECT(2);
	return R_NilValue;
    }
    SEXP map = PROTECT(allocVector(INTSXP, n));
    int *mp = INTEGER(map);

    if (limit < (double) n && K.ndbl > 0) {
	keycols K1;
	K1.nint = 0; K1.ndbl = 1;
	K1.ic = NULL;
	K1.dc = K.dc;
	if (hash_rows(&K1, n, limit, 1, mp) < 0) {
	    UNPROTECT(3);
	    return R_NilValue;
	}
    }
    R_xlen_t U = hash_rows(&K, n, limit, 0, mp);
    if (U < 0) {
	UNPROTECT(3);
	return R_NilValue;
    }

    SEXP fst = PROTECT(allocVector(INTSXP, U));
    int *first = INTEGER(fst);
    /* New ids occur in increasing order. Stop once the last one is found. */
    R_xlen_t seen = 0;
    for (R_xlen_t i = 0; seen < U; i++) {
	if (mp[i] > seen) first[seen++] = (int) i + 1;
    }
    SEXP out = PROTECT(allocVector(VECSXP, 2));
    SET_VECTOR_ELT(out, 0, map);
    SET_VECTOR_ELT(out, 1, fst);
    UNPROTECT(5);
    return out;
}

/* .Call(C_xtx_distinct_rows, x, limit)
   The number of distinct rows (by their bits) of a numeric vector or
   matrix x, by the search of xtx_row_groups() on its columns alone, or -1
   as soon as more than `limit` are seen. An integer x counts as the
   doubles the kernels read (xtx_vars()). */
SEXP xtx_distinct_rows(SEXP x, SEXP limit_)
{
    double limit = asReal(limit_);
    SEXP v = PROTECT(TYPEOF(x) == REALSXP ? x : coerceVector(x, REALSXP));
    R_xlen_t n = isMatrix(v) ? nrows(v) : XLENGTH(v);
    if (n > INT_MAX) error("too many rows");
    int nc = isMatrix(v) ? ncols(v) : 1;
    if (n == 0 || nc == 0) {
	UNPROTECT(1);
	return ScalarReal(n > 0 ? 1 : 0);
    }
    keycols K;
    K.nint = 0; K.ndbl = 0;
    K.ic = NULL;
    K.dc = (const double **) R_alloc(nc, sizeof(double *));
    const double *p = REAL_RO(v);
    for (int j = 0; j < nc; j++) add_dbl(&K, p + (R_xlen_t) j * n);
    int *mp = (int *) R_alloc(n, sizeof(int));
    R_xlen_t U = hash_rows(&K, n, limit, 0, mp);
    UNPROTECT(1);
    return ScalarReal((double) U);
}
