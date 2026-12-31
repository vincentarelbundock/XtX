/*
 *  XtX core: the strings that sql.c, sqltext.c, dialect.c and fuse.c append to, and the pieces that the builders write: quoted
 *  names, constants and lists.
 *
 *  Memory failure is sticky (`bad`): the caller checks once at the end, so that a builder reads as straight-line code.
 */
#ifndef XTX_SBUF_H
#define XTX_SBUF_H

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "xtx_core.h"

typedef struct { char *p; size_t n, cap; int bad; } sbuf;

static inline void sb_init(sbuf *b) { b->p = NULL; b->n = b->cap = 0; b->bad = 0; }
static inline void sb_free(sbuf *b) { free(b->p); sb_init(b); }

static inline int sb_reserve(sbuf *b, size_t len)
{
    size_t cap = b->cap ? b->cap : 256;
    char *q;
    if (b->bad) return 0;
    if (len >= SIZE_MAX - b->n) { b->bad = 1; return 0; }
    size_t need = b->n + len + 1;
    if (need <= b->cap) return 1;
    while (cap < need) cap = cap > SIZE_MAX / 2 ? need : cap * 2;
    q = (char *) realloc(b->p, cap);
    if (!q) { b->bad = 1; return 0; }
    b->p = q;
    b->cap = cap;
    return 1;
}

static inline void sb_add(sbuf *b, const char *s, size_t len)
{
    if (!sb_reserve(b, len)) return;
    memcpy(b->p + b->n, s, len);
    b->n += len;
    b->p[b->n] = '\0';
}

static inline void sb_puts(sbuf *b, const char *s) { sb_add(b, s, strlen(s)); }

/* Format in the available tail, retrying only if the buffer has to grow. */
static inline void sb_printf(sbuf *b, const char *fmt, ...)
{
    if (!sb_reserve(b, 0)) return;
    for (;;) {
        va_list ap;
        size_t room = b->cap - b->n;
        va_start(ap, fmt);
        int k = vsnprintf(b->p + b->n, room, fmt, ap);
        va_end(ap);
        if (k < 0) { b->bad = 1; return; }
        if ((size_t) k < room) { b->n += (size_t) k; return; }
        if (!sb_reserve(b, (size_t) k)) return;
    }
}

/* The string, as scratch from xtx_alloc() (the buffer is freed); NULL on failure. */
static inline char *sb_take(sbuf *b)
{
    char *out = NULL;
    if (!b->bad) {
        out = (char *) xtx_alloc(b->n + 1, 1);
        memcpy(out, b->p ? b->p : "", b->n);
        out[b->n] = '\0';
    }
    sb_free(b);
    return out;
}

/* The string, as a malloc'ed copy that outlives the buffer; NULL on failure. */
static inline char *sb_keep(sbuf *b)
{
    char *out = NULL;
    if (!b->bad) {
        out = b->p ? b->p : (char *) calloc(1, 1);
        b->p = NULL;
    }
    sb_free(b);
    return out;
}

/* A name, always quoted: a plain word may be a keyword of the database or of a later version, or be folded to another
   case. */
static inline void quote_into(sbuf *b, const char *name)
{
    sb_puts(b, "\"");
    for (; *name; name++) {
        if (*name == '"') sb_puts(b, "\"\"");
        else sb_add(b, name, 1);
    }
    sb_puts(b, "\"");
}

/* A numeric constant, exactly (the string is parsed with correct rounding), with a point in every locale. */
static inline void double_into(sbuf *b, double x)
{
    char num[40], *p, *q;
    if (isnan(x)) sb_puts(b, "CAST('NaN' AS DOUBLE)");
    else if (x == INFINITY) sb_puts(b, "CAST('Infinity' AS DOUBLE)");
    else if (x == -INFINITY) sb_puts(b, "CAST('-Infinity' AS DOUBLE)");
    else {
        snprintf(num, sizeof num, "%.17g", x);
        for (p = q = num; *p; p++)                      /* (a separator can take several bytes) */
            if (strchr("0123456789+-e", *p)) *q++ = *p;
            else if (q == num || q[-1] != '.') *q++ = '.';
        *q = '\0';
        sb_printf(b, "CAST('%s' AS DOUBLE)", num);
    }
}

/* A text constant: single quotes, doubled inside. */
static inline void string_into(sbuf *b, const char *s)
{
    sb_puts(b, "'");
    for (; *s; s++) {
        if (*s == '\'') sb_puts(b, "''");
        else sb_add(b, s, 1);
    }
    sb_puts(b, "'");
}

/* Strings joined by `sep`, each in parentheses if `paren`. */
static inline void join_into(sbuf *b, int n, const char *const *x, const char *sep, int paren)
{
    int i;
    for (i = 0; i < n; i++) {
        if (i) sb_puts(b, sep);
        if (paren) sb_printf(b, "(%s)", x[i]); else sb_puts(b, x[i]);
    }
}

#endif
