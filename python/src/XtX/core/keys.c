/*
 *  XtX core: the keys of groupings (see xtx_core.h).
 *
 *  xtx_key_groups() numbers the groups of the rows from the values of one or
 *  more key variables, and xtx_key_match() finds the rows of new data among
 *  the groups of old data. The way to code a variable, the order of the
 *  groups, what a missing or repeated value is and which numbers are equal
 *  are decided here, for R and Python alike.
 *
 *  Copyright (C) 2026 Vincent Arel-Bundock.  GPL (>= 2).
 */

#include "xtx_core.h"
#include <string.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

#define BATCH 1024
#define SIGN ((uint64_t) 1 << 63)

/* ------------------------------------------------------------------------
   The values of a key as unsigned 64-bit numbers
   ------------------------------------------------------------------------ */

/* An integer v is v + 2^63: in the order of the values. */
static inline uint64_t from_int(int64_t v) { return (uint64_t) v ^ SIGN; }
static inline int64_t to_int(uint64_t u) { return (int64_t) (u ^ SIGN); }

/* So is a double by its bits, 0 and -0 the same. */
static inline uint64_t from_double(double a)
{
    uint64_t u;
    if (a == 0.0) a = 0.0;
    memcpy(&u, &a, sizeof u);
    return u & SIGN ? ~u : u | SIGN;
}
static inline double to_double(uint64_t u)
{
    double a;
    u = u & SIGN ? u ^ SIGN : ~u;
    memcpy(&a, &u, sizeof a);
    return a;
}

/* Rows from .. from + m - 1 of a key: equal numbers for equal values, in their
   order (texts are interned by the host: their addresses). 0 when a value is
   missing. */
static int load(const xtx_key *k, xtx_len from, int m, uint64_t *u)
{
    int missing = 0;
    if (k->kind == XTX_KEY_INT || k->kind == XTX_KEY_CODES) {
	const int *x = (const int *) k->x + from;
	if (k->na) for (int i = 0; i < m; i++) missing |= x[i] == INT_MIN;
	for (int i = 0; i < m; i++) u[i] = from_int(x[i]);
    } else if (k->kind == XTX_KEY_INT64) {
	const int64_t *x = (const int64_t *) k->x + from;
	if (k->na) for (int i = 0; i < m; i++) missing |= x[i] == INT64_MIN;
	for (int i = 0; i < m; i++) u[i] = from_int(x[i]);
    } else if (k->kind == XTX_KEY_UINT64) {
	memcpy(u, (const uint64_t *) k->x + from, sizeof(uint64_t) * (size_t) m);
    } else if (k->kind == XTX_KEY_DOUBLE) {
	const double *x = (const double *) k->x + from;
	for (int i = 0; i < m; i++) {
	    missing |= isnan(x[i]) != 0;
	    u[i] = from_double(x[i]);
	}
    } else {
	const void *const *x = (const void *const *) k->x + from;
	for (int i = 0; i < m; i++) {
	    missing |= x[i] == k->missing;
	    u[i] = (uint64_t) (uintptr_t) x[i];
	}
    }
    return !missing;
}

/* ------------------------------------------------------------------------
   Sorting the levels
   ------------------------------------------------------------------------ */

/* The keys k[0..m) in increasing order, o moved with them; k2 and o2 are
   work arrays of the same length. */
static void sort_keys(uint64_t *k, int *o, int m, uint64_t *k2, int *o2)
{
    if (m <= 1) return;
    /* by byte, from the last: a byte that is the same everywhere is skipped */
    enum { BYTES = 8 };
    int count[BYTES][256];
    memset(count, 0, sizeof count);
    for (int i = 0; i < m; i++)
	for (int b = 0; b < BYTES; b++) count[b][(k[i] >> (8 * b)) & 255]++;
    uint64_t *from = k, *to = k2;
    int *ofrom = o, *oto = o2;
    for (int b = 0; b < BYTES; b++) {
	int *c = count[b], shift = 8 * b;
	if (c[(from[0] >> shift) & 255] == m) continue;
	for (int v = 0, s = 0; v < 256; v++) { int nv = c[v]; c[v] = s; s += nv; }
	for (int i = 0; i < m; i++) {
	    int at = c[(from[i] >> shift) & 255]++;
	    to[at] = from[i];
	    oto[at] = ofrom[i];
	}
	uint64_t *kt = from; from = to; to = kt;
	int *ot = ofrom; ofrom = oto; oto = ot;
    }
    if (from != k) {
	memcpy(k, from, sizeof(uint64_t) * (size_t) m);
	memcpy(o, ofrom, sizeof(int) * (size_t) m);
    }
}

/* A symmetric Gram entry is identified by an ordered pair of columns.
   Pack the keys first, then reuse both private selector arrays for sorting.
   The unique prefix never overwrites an unread permutation entry. */
int xtx_gram_coordinates(int *a, int *b, int count, int *gather)
{
    if (!count) return 0;
    void *mark = xtx_mark();
    uint64_t *keys = xtx_alloc((size_t) count * 2, sizeof(*keys));
    for (int i = 0; i < count; i++) {
        int x = a[i], y = b[i];
        keys[i] = ((uint64_t) (x < y ? x : y) << 32) | (uint32_t) (x < y ? y : x);
        a[i] = i;
    }
    sort_keys(keys, a, count, keys + count, b);
    int k = 0;
    for (int i = 0; i < count; i++) {
        int pos = a[i];
        if (!i || keys[i] != keys[i - 1]) {
            a[k] = (int) (keys[i] >> 32);
            b[k] = (int) (uint32_t) keys[i];
            k++;
        }
        gather[pos] = k - 1;
    }
    xtx_release(mark);
    return k;
}

/* o[0..m), positions in the texts s, in the order of their bytes (that of
   the code points in UTF-8, and of the C locale). Eight bytes at a time. */
static void sort_texts(const char *const *s, size_t at, int *o, int m, uint64_t *k, uint64_t *k2, int *o2)
{
    /* Prefix collisions often leave pairs. One comparison orders both
       suffixes without a radix histogram per pair. */
    if (m == 2) {
        if (strcmp(s[o[0]] + at, s[o[1]] + at) > 0) {
            int t = o[0]; o[0] = o[1]; o[1] = t;
        }
        return;
    }
    while (m > 1) {
	for (int i = 0; i < m; i++) {
	    const unsigned char *c = (const unsigned char *) s[o[i]] + at;
	    uint64_t u = 0;
	    int b = 0;
	    for (; b < 8 && c[b]; b++) u = u << 8 | c[b];
	    k[i] = b == 0 ? 0 : u << (8 * (8 - b));
	}
	sort_keys(k, o, m, k2, o2);
	at += 8;
	int start = 0, end = 1;
	while (end < m && k[end] == k[0]) end++;
	/* (texts that go on after these eight bytes: the last is not 0) */
	if (end == m) {
	    if (!(k[0] & 255)) return;
	    continue;
	}
	for (;;) {
	    if (end - start > 1 && k[start] & 255) sort_texts(s, at, o + start, end - start, k + start, k2, o2);
	    if (end == m) return;
	    start = end++;
	    while (end < m && k[end] == k[start]) end++;
	}
    }
}

/* ------------------------------------------------------------------------
   Codes of one variable
   ------------------------------------------------------------------------ */

static inline uint64_t mix(uint64_t h)
{
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

typedef struct {
    int G;
    const int *codes;    /* 1..G: `out`, or the variable itself */
    int *counts;
    void *levels;        /* of the type that xtx_core.h gives */
} coding;

static size_t level_size(const xtx_key *k)
{
    if (k->kind == XTX_KEY_INT || k->kind == XTX_KEY_CODES) return sizeof(int);
    return k->kind == XTX_KEY_TEXT ? sizeof(xtx_len) : 8;
}

static void *new_levels(const xtx_key *k, int G) { return xtx_alloc((size_t) G + 1, level_size(k)); }

/* The passes over whole numbers in a range: their least and largest, the rows
   with each, and the codes, from a table over the range (NULL: no gaps). */
#define RANGE(NAME, TYPE) \
static void range_##NAME(const TYPE *x, xtx_len n, TYPE *lo, TYPE *hi) \
{ \
    TYPE a = x[0], b = x[0]; \
    for (xtx_len i = 1; i < n; i++) { \
	if (x[i] < a) a = x[i]; \
	if (x[i] > b) b = x[i]; \
    } \
    *lo = a; \
    *hi = b; \
}
#define TABLE_PASSES(NAME, TYPE) \
static void count_##NAME(const TYPE *x, xtx_len n, TYPE lo, int *map) \
{ \
    for (xtx_len i = 0; i < n; i++) map[(int) (x[i] - lo)]++; \
} \
static void codes_##NAME(const TYPE *x, xtx_len n, TYPE lo, const int *map, int *out) \
{ \
    if (!map) for (xtx_len i = 0; i < n; i++) out[i] = (int) (x[i] - lo) + 1; \
    else for (xtx_len i = 0; i < n; i++) out[i] = map[(int) (x[i] - lo)]; \
}
RANGE(int, int)
RANGE(int64, int64_t)
RANGE(uint64, uint64_t)
TABLE_PASSES(int, int)
TABLE_PASSES(int64, int64_t)
TABLE_PASSES(uint64, uint64_t)
TABLE_PASSES(double, double)

enum { TABLE, HASH, MISSING };

/* Limit the map to four ints per row, even for a sparse subset of factor
   codes. Wider spans use hashing and sorting of observed levels only. */
static int choose(const xtx_key *k, xtx_len n, uint64_t *lo, uint64_t *hi)
{
    uint64_t most = n > INT_MAX / 8 ? INT_MAX / 2 : 4 * (uint64_t) n;
    if (k->kind == XTX_KEY_INT || k->kind == XTX_KEY_CODES) {
	int a, b;
	range_int((const int *) k->x, n, &a, &b);
	*lo = from_int(a);
	*hi = from_int(b);
	if (k->kind == XTX_KEY_CODES && (a < 1 || b > k->G)) return MISSING;
	if (k->na && a == INT_MIN) return MISSING;
    } else if (k->kind == XTX_KEY_INT64) {
	int64_t a, b;
	range_int64((const int64_t *) k->x, n, &a, &b);
	*lo = from_int(a);
	*hi = from_int(b);
	if (k->na && a == INT64_MIN) return MISSING;
    } else if (k->kind == XTX_KEY_UINT64) {
	range_uint64((const uint64_t *) k->x, n, lo, hi);
    } else if (k->kind == XTX_KEY_DOUBLE) {
	const double *x = (const double *) k->x;
	double a = x[0], b = x[0];
	for (xtx_len i = 0; i < n; i++) {
	    double v = x[i];
	    if (isnan(v)) return MISSING;
	    if (!(fabs(v) <= 4.5e15) || v != (double) (int64_t) v) return HASH;
	    if (v < a) a = v;
	    if (v > b) b = v;
	}
	*lo = from_int((int64_t) a);
	*hi = from_int((int64_t) b);
    } else {
	return HASH;
    }
    return *hi - *lo < most ? TABLE : HASH;
}

static void code_table(const xtx_key *k, xtx_len n, uint64_t lo, int R, int *out, coding *c)
{
    int *map = (int *) xtx_alloc((size_t) R, sizeof(int));
    memset(map, 0, sizeof(int) * (size_t) R);
    switch (k->kind) {
    case XTX_KEY_DOUBLE: count_double((const double *) k->x, n, (double) to_int(lo), map); break;
    case XTX_KEY_INT64: count_int64((const int64_t *) k->x, n, to_int(lo), map); break;
    case XTX_KEY_UINT64: count_uint64((const uint64_t *) k->x, n, lo, map); break;
    default: count_int((const int *) k->x, n, (int) to_int(lo), map);
    }
    int G = 0;
    for (int r = 0; r < R; r++) G += map[r] > 0;
    c->G = G;
    c->counts = (int *) xtx_alloc((size_t) G + 1, sizeof(int));
    c->levels = new_levels(k, G);
    for (int r = 0, g = 0; r < R; r++) {
	if (!map[r]) continue;
	uint64_t v = lo + (uint64_t) r;
	c->counts[g] = map[r];
	switch (k->kind) {
	case XTX_KEY_DOUBLE: ((double *) c->levels)[g] = (double) to_int(v); break;
	case XTX_KEY_INT64: ((int64_t *) c->levels)[g] = to_int(v); break;
	case XTX_KEY_UINT64: ((uint64_t *) c->levels)[g] = v; break;
	default: ((int *) c->levels)[g] = (int) to_int(v);
	}
	map[r] = ++g;
    }
    c->codes = out;
    if (G == R) map = NULL;
    switch (k->kind) {
    case XTX_KEY_DOUBLE: codes_double((const double *) k->x, n, (double) to_int(lo), map, out); break;
    case XTX_KEY_INT64: codes_int64((const int64_t *) k->x, n, to_int(lo), map, out); break;
    case XTX_KEY_UINT64: codes_uint64((const uint64_t *) k->x, n, lo, map, out); break;
    default:
	if (!map && to_int(lo) == 1) c->codes = (const int *) k->x;
	else codes_int((const int *) k->x, n, (int) to_int(lo), map, out);
    }
}

typedef struct { uint64_t key; int g; } slot; /* g: level + 1, 0 empty */

/* A table of `cap` slots (a power of 2) with the G keys of `level`. */
static slot *new_table(size_t cap, const uint64_t *level, int G)
{
    slot *t = (slot *) xtx_alloc(cap, sizeof(slot));
    memset(t, 0, cap * sizeof(slot));
    for (int g = 0; g < G; g++) {
	size_t h = (size_t) mix(level[g]) & (cap - 1);
	while (t[h].g) h = (h + 1) & (cap - 1);
	t[h].key = level[g];
	t[h].g = g + 1;
    }
    return t;
}

/* A full array of G elements, with more room. */
static void *grow(const void *a, int G, int room, size_t size)
{
    void *b = xtx_alloc((size_t) room, size);
    memcpy(b, a, (size_t) G * size);
    return b;
}

/* Any values, by hashing, then a sort of the levels. 0 for a missing value. */
static int code_hash(const xtx_key *k, xtx_len n, int *out, coding *c)
{
    /* open addressing, load at most 1/2; a run of equal keys skips the table */
    uint64_t u[BATCH];
    int room = 512, G = 0, last = -1, text = k->kind == XTX_KEY_TEXT;
    uint64_t *level = (uint64_t *) xtx_alloc((size_t) room, sizeof(uint64_t));
    xtx_len *first = text ? (xtx_len *) xtx_alloc((size_t) room, sizeof(xtx_len)) : NULL;
    int *count = (int *) xtx_alloc((size_t) room, sizeof(int));
    size_t cap = (size_t) room * 2;
    slot *table = new_table(cap, level, 0);
    for (xtx_len i = 0; i < n; i += BATCH) {
	int m = n - i < BATCH ? (int) (n - i) : BATCH;
	if (!load(k, i, m, u)) return 0;
	for (int j = 0; j < m; j++) {
	    uint64_t key = u[j];
	    if (last < 0 || key != level[last]) {
		size_t h = (size_t) mix(key) & (cap - 1);
		while (table[h].g && table[h].key != key) h = (h + 1) & (cap - 1);
		if (!table[h].g) {
		    if (G == room) {
			if (room > INT_MAX / 8) xtx_error("too many groups");
			room = n < (xtx_len) room * 4 ? (int) n : room * 4;
			while (cap < (size_t) room * 2) cap *= 2;
			level = (uint64_t *) grow(level, G, room, sizeof(uint64_t));
			if (text) first = (xtx_len *) grow(first, G, room, sizeof(xtx_len));
			count = (int *) grow(count, G, room, sizeof(int));
			table = new_table(cap, level, G);
			h = (size_t) mix(key) & (cap - 1);
			while (table[h].g) h = (h + 1) & (cap - 1);
		    }
		    level[G] = key;
		    if (text) first[G] = i + j;
		    count[G] = 0;
		    table[h].key = key;
		    table[h].g = ++G;
		}
		last = table[h].g - 1;
	    }
	    out[i + j] = last + 1;
	    count[last]++;
	}
    }
    size_t size = (size_t) G + 1;
    uint64_t *k2 = (uint64_t *) xtx_alloc(size, sizeof(uint64_t));
    int *order = (int *) xtx_alloc(size, sizeof(int)), *rank = (int *) xtx_alloc(size, sizeof(int));
    for (int g = 0; g < G; g++) order[g] = g;
    if (text) {
	const char **s = (const char **) xtx_alloc(size, sizeof(char *));
	for (int g = 0; g < G; g++) s[g] = k->text(((const void *const *) k->x)[first[g]]);
	sort_texts(s, 0, order, G, level, k2, rank);
    } else {
	sort_keys(level, order, G, k2, rank);
    }
    c->G = G;
    c->codes = out;
    c->counts = (int *) xtx_alloc(size, sizeof(int));
    c->levels = new_levels(k, G);
    int sorted = 1;
    for (int g = 0; g < G; g++) {
	rank[order[g]] = g + 1;
	sorted &= order[g] == g;
	c->counts[g] = count[order[g]];
	switch (k->kind) {
	case XTX_KEY_TEXT: ((xtx_len *) c->levels)[g] = first[order[g]]; break;
	case XTX_KEY_DOUBLE: ((double *) c->levels)[g] = to_double(level[g]); break;
	case XTX_KEY_INT64: ((int64_t *) c->levels)[g] = to_int(level[g]); break;
	case XTX_KEY_UINT64: ((uint64_t *) c->levels)[g] = level[g]; break;
	default: ((int *) c->levels)[g] = (int) to_int(level[g]);
	}
    }
    if (!sorted) for (xtx_len i = 0; i < n; i++) out[i] = rank[out[i] - 1];
    return 1;
}

/* 0 for a missing value. */
static int code_variable(const xtx_key *k, xtx_len n, int *out, coding *c)
{
    uint64_t lo = 0, hi = 0;
    if (n == 0) {
	c->G = 0;
	c->codes = out;
	c->counts = (int *) xtx_alloc(1, sizeof(int));
	c->levels = new_levels(k, 0);
	return 1;
    }
    switch (choose(k, n, &lo, &hi)) {
    case MISSING: return 0;
    case HASH: return code_hash(k, n, out, c);
    default: code_table(k, n, lo, (int) (hi - lo) + 1, out, c);
    }
    return 1;
}

/* ------------------------------------------------------------------------
   Keys of several variables
   ------------------------------------------------------------------------ */

/* Combined codes of two codings, a (1..Ga) and b (1..Gb), as the levels of
   the pairs (a, b) that occur, in lexicographic order (the order of
   (a - 1) Gb + b): codes 1..G, G, the first row of each level (1-based)
   and its number of rows. With codes sorted as levels, the result is
   sorted as the levels of the pairs; applied in turn, as the levels of a
   key of several variables. Direct indexing when the table of the Ga Gb
   pairs is no larger than the memory of a sort of the rows, else a
   counting sort of the rows by b, then (stably) by a, which lists them in
   the order of the pairs: no hashing, no comparison sort.
   cd can be a: each row is read before it is written. */
static int code_pair(const int *a, int Ga, const int *b, int Gb, xtx_len n, int *cd, int **first_out, int **counts_out)
{
    if (n > INT_MAX) xtx_error("too many rows");
    uint64_t P = (uint64_t) Ga * (uint64_t) Gb;
    int G = 0;
    int *first, *cnt;
    /* the direct table (P ints) when it takes no more memory than the
       counting sort (two orders of the rows and a count per level), and its
       keys are ints */
    if (P <= INT_MAX && P <= (uint64_t) 2 * (uint64_t) n + (uint64_t) (Ga > Gb ? Ga : Gb) + 1) {
	/* direct: map[key] counts the rows, then holds the level + 1 */
	int *map = (int *) xtx_alloc((size_t) P, sizeof(int));
	memset(map, 0, sizeof(int) * (size_t) P);
	for (xtx_len i = 0; i < n; i++) {
	    int k = (a[i] - 1) * Gb + (b[i] - 1);
	    cd[i] = k;
	    map[k]++;
	}
	for (uint64_t k = 0; k < P; k++) if (map[k]) G++;
	first = (int *) xtx_alloc((size_t) G + 1, sizeof(int));
	cnt = (int *) xtx_alloc((size_t) G + 1, sizeof(int));
	int g = 0;
	for (uint64_t k = 0; k < P; k++) {
	    if (!map[k]) continue;
	    cnt[g] = map[k];
	    map[k] = ++g;
	}
	for (int u = 0; u < G; u++) first[u] = 0;
	for (xtx_len i = 0; i < n; i++) {
	    int u = map[cd[i]];
	    cd[i] = u;
	    if (!first[u - 1]) first[u - 1] = (int) i + 1;
	}
    } else {
	/* counting sort: the rows by b, then stably by a, so in the order of
	   (a, b) and, within a pair, of the rows; a level is a run of equal
	   pairs, its first row the first of the run */
	int M = (Ga > Gb ? Ga : Gb) + 1;
	int *pos = (int *) xtx_alloc((size_t) M, sizeof(int));
	int *tmp = (int *) xtx_alloc((size_t) n, sizeof(int));
	int *ord = (int *) xtx_alloc((size_t) n, sizeof(int));
	memset(pos, 0, sizeof(int) * (size_t) M);
	for (xtx_len i = 0; i < n; i++) pos[b[i]]++;
	for (int k = 1, s = 0; k <= Gb; k++) { int c = pos[k]; pos[k] = s; s += c; }
	for (xtx_len i = 0; i < n; i++) tmp[pos[b[i]]++] = (int) i;
	memset(pos, 0, sizeof(int) * (size_t) M);
	for (xtx_len i = 0; i < n; i++) pos[a[i]]++;
	for (int k = 1, s = 0; k <= Ga; k++) { int c = pos[k]; pos[k] = s; s += c; }
	for (xtx_len r = 0; r < n; r++) { int i = tmp[r]; ord[pos[a[i]]++] = i; }
	/* levels: runs of equal pairs (at most n) */
	first = tmp;
	cnt = (int *) xtx_alloc((size_t) n, sizeof(int));
	int pa = 0, pb = 0;
	for (xtx_len r = 0; r < n; r++) {
	    int i = ord[r];
	    if (a[i] != pa || b[i] != pb) {
		pa = a[i];
		pb = b[i];
		first[G] = i + 1;
		cnt[G] = 0;
		G++;
	    }
	    cd[i] = G;
	    cnt[G - 1]++;
	}
    }
    *first_out = first;
    *counts_out = cnt;
    return G;
}

int xtx_key_groups(int K, const xtx_key *key, xtx_len n, int *codes, xtx_groups *g)
{
    if (K < 1) xtx_error("a grouping needs a key");
    const void **levels = (const void **) xtx_alloc((size_t) K, sizeof(void *));
    coding *part = (coding *) xtx_alloc((size_t) K, sizeof(coding));
    for (int j = 0; j < K; j++) {
	/* (the codes of the only variable are those of the groups) */
	int *out = K == 1 ? codes : (int *) xtx_alloc((size_t) n, sizeof(int));
	if (!code_variable(key + j, n, out, part + j)) return j + 1;
	levels[j] = part[j].levels;
    }
    g->G = part[0].G;
    g->counts = part[0].counts;
    g->levels = levels;
    g->same = K == 1 && part[0].codes != codes;
    if (K == 1) return 0;
    int *first = NULL, *counts = NULL;
    const int *a = part[0].codes;
    for (int j = 1; j < K; j++) {
	/* (of the variables but the last, only the codes are needed) */
	void *mark = xtx_mark();
	g->G = code_pair(a, g->G, part[j].codes, part[j].G, n, codes, &first, &counts);
	if (j < K - 1) xtx_release(mark);
	a = codes;
    }
    g->counts = counts;
    /* the levels of each variable, from the first row of each group */
    for (int j = 0; j < K; j++) {
	size_t size = level_size(key + j);
	char *to = (char *) new_levels(key + j, g->G);
	for (int l = 0; l < g->G; l++)
	    memcpy(to + (size_t) l * size, (const char *) part[j].levels + (size_t) (part[j].codes[first[l] - 1] - 1) * size, size);
	levels[j] = to;
    }
    return 0;
}

/* ------------------------------------------------------------------------
   The rows of new data among known groups
   ------------------------------------------------------------------------ */

/* A value to compare with those of another type: whole numbers by their
   value (tag 0, or 1 from 2^63), other doubles by their bits (tag 2), so
   that an integer and a double are equal when their values are, exactly.
   Texts by address and codes as they are. Tag 3: missing. */
typedef struct { uint64_t key; int tag, id; } known; /* id: 0 empty */

static inline known identify(const xtx_key *k, xtx_len i)
{
    known v = {0, 0, 0};
    switch (k->kind) {
    case XTX_KEY_INT: {
	int a = ((const int *) k->x)[i];
	v.key = (uint64_t) (int64_t) a;
	if (k->na && a == INT_MIN) v.tag = 3;
	break;
    }
    case XTX_KEY_CODES: {
	int a = ((const int *) k->x)[i];
	v.key = (uint64_t) (int64_t) a;
	if (a < 1 || a > k->G) v.tag = 3;
	break;
    }
    case XTX_KEY_INT64: {
	int64_t a = ((const int64_t *) k->x)[i];
	v.key = (uint64_t) a;
	if (k->na && a == INT64_MIN) v.tag = 3;
	break;
    }
    case XTX_KEY_UINT64:
	v.key = ((const uint64_t *) k->x)[i];
	v.tag = v.key >= SIGN;
	break;
    case XTX_KEY_DOUBLE: {
	double a = ((const double *) k->x)[i];
	if (isnan(a)) {
	    v.tag = 3;
	} else if (a >= -9223372036854775808.0 && a < 9223372036854775808.0 && a == (double) (int64_t) a) {
	    v.key = (uint64_t) (int64_t) a;
	} else if (a >= 9223372036854775808.0 && a < 18446744073709551616.0) {
	    v.key = (uint64_t) a;
	    v.tag = 1;
	} else {
	    memcpy(&v.key, &a, sizeof a);
	    v.tag = 2;
	}
	break;
    }
    default: {
	const void *a = ((const void *const *) k->x)[i];
	v.key = (uint64_t) (uintptr_t) a;
	if (a == k->missing) v.tag = 3;
    }
    }
    return v;
}

/* The slot of v: its own, or the empty one where it goes. */
static inline size_t place(const known *t, size_t cap, known v)
{
    size_t h = (size_t) mix(v.key) & (cap - 1);
    while (t[h].id && (t[h].key != v.key || t[h].tag != v.tag)) h = (h + 1) & (cap - 1);
    return h;
}

int xtx_key_match(int K, const xtx_key *key, xtx_len n, const xtx_key *level, int G, int none, int *codes)
{
    if (K < 1) xtx_error("a grouping needs a key");
    int problem = 0;
    size_t cap = 16;
    while (cap < (size_t) G * 2) cap *= 2;
    known *t = (known *) xtx_alloc(cap, sizeof(known)), *pairs = K > 1 ? (known *) xtx_alloc(cap, sizeof(known)) : NULL;
    /* of[l]: the number of the values of the variables so far in level l,
       and codes[i] that of the same values in row i; 0 for none */
    int *of = (int *) xtx_alloc((size_t) G + 1, sizeof(int)), *of1 = (int *) xtx_alloc((size_t) G + 1, sizeof(int));
    for (int j = 0; j < K; j++) {
	const xtx_key *k = key + j, *l = level + j;
	if ((k->kind >= XTX_KEY_TEXT || l->kind >= XTX_KEY_TEXT) && k->kind != l->kind)
	    xtx_error("internal error: a key and levels of different kinds");
	memset(t, 0, cap * sizeof(known));
	int U = 0;
	for (int g = 0; g < G; g++) {
	    known v = identify(l, g);
	    of1[g] = 0;
	    if (v.tag == 3) { problem |= XTX_KEY_MISSING; continue; }
	    size_t h = place(t, cap, v);
	    if (!t[h].id) { t[h] = v; t[h].id = ++U; }
	    of1[g] = t[h].id;
	}
	/* pairs of (the values so far, this one), numbered in turn */
	if (j) {
	    memset(pairs, 0, cap * sizeof(known));
	    U = 0;
	    for (int g = 0; g < G; g++) {
		if (!of[g] || !of1[g]) { of[g] = 0; continue; }
		known v = {(uint64_t) of[g] << 32 | (uint64_t) of1[g], 0, 0};
		size_t h = place(pairs, cap, v);
		if (!pairs[h].id) { pairs[h] = v; pairs[h].id = ++U; }
		of[g] = pairs[h].id;
	    }
	} else {
	    memcpy(of, of1, sizeof(int) * (size_t) G);
	}
	for (xtx_len i = 0; i < n; i++) {
	    if (j && !codes[i]) continue;
	    known v = identify(k, i);
	    int id = v.tag == 3 ? 0 : t[place(t, cap, v)].id;
	    if (j && id) {
		known p = {(uint64_t) codes[i] << 32 | (uint64_t) id, 0, 0};
		id = pairs[place(pairs, cap, p)].id;
	    }
	    codes[i] = id;
	}
    }
    /* the first level with each number */
    int *at = of1, same = none == 0;
    memset(at, 0, sizeof(int) * ((size_t) G + 1));
    for (int g = 0; g < G; g++) {
	if (!of[g]) continue;
	if (at[of[g]]) problem |= XTX_KEY_REPEATED;
	else at[of[g]] = g + 1;
	same &= of[g] == g + 1;
    }
    at[0] = none;
    if (!same) for (xtx_len i = 0; i < n; i++) codes[i] = at[codes[i]];
    return problem;
}
