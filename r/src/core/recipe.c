/* A closed language for one projection and up to three reductions.
   Compile once to the ordinary tile instructions. Neither the result nor
   the parser stores a reference to any array in the caller's design. */
#include "xtx_core.h"
#include <math.h>
#include <locale.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char name[XTX_RECIPE_NAME];
    int node;
} binding;

typedef struct {
    const char *p, *start, *coefficient;
    char *error;
    int line, count, names, eta, nodes;
    binding env[2 * XTX_EXPR_MAX];
    int ops[XTX_EXPR_MAX][3], roots[3];
    xtx_recipe *out;
} parser;

static int fail(parser *s, const char *message)
{
    if (!s->error[0])
        snprintf(s->error, 256, "line %d, column %d: %s",
                 s->line, (int)(s->p - s->start) + 1, message);
    return -1;
}

static int digit(char c) { return c >= '0' && c <= '9'; }
static int letter(char c)
{
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

static int identifier(const char *p)
{
    if (!p || !letter(*p)) return 0;
    int i = 1;
    while (i < XTX_RECIPE_NAME && (letter(p[i]) || digit(p[i]))) i++;
    return i;
}

static void space(parser *s)
{
    while (*s->p == ' ' || *s->p == '\t' || *s->p == '\r') s->p++;
}

static int take(parser *s, char c)
{
    space(s);
    if (*s->p != c) return 0;
    s->p++;
    return 1;
}

static int name(parser *s, char *dst)
{
    space(s);
    int n = identifier(s->p);
    if (!n || n >= XTX_RECIPE_NAME) return fail(s, "expected a name of 1 to 63 characters");
    memcpy(dst, s->p, n);
    dst[n] = 0;
    s->p += n;
    return 0;
}

static int match(parser *s, const char *expected)
{
    char word[XTX_RECIPE_NAME];
    return name(s, word) == 0 && !strcmp(word, expected);
}

static int lookup(const parser *s, const char *word)
{
    for (int i = 0; i < s->names; i++)
        if (!strcmp(word, s->env[i].name)) return i;
    return -1;
}

static int available(parser *s, const char *word)
{
    int n = identifier(word);
    if (!n || n >= XTX_RECIPE_NAME || word[n] || !strcmp(word,"X") ||
        !strcmp(word,"output") || !strcmp(word,"outputs"))
        return fail(s, "invalid or reserved name");
    if (!strcmp(word,s->coefficient) || lookup(s,word) >= 0)
        return fail(s, "duplicate name");
    for (int i = 0; i < s->out->outputs; i++)
        if (!strcmp(word,s->out->names[i])) return fail(s, "duplicate output name");
    return 0;
}

static int define(parser *s, const char *word, int node)
{
    if (s->names == 2*XTX_EXPR_MAX) return fail(s, "too many names");
    binding *b = &s->env[s->names++];
    strcpy(b->name, word);
    b->node = node;
    return 0;
}

static int emit(parser *s, int op, int a, int b)
{
    if (s->nodes == XTX_EXPR_MAX) return fail(s, "too many expression steps (limit 128)");
    int *v = s->ops[s->nodes];
    v[0] = op;
    v[1] = a;
    v[2] = b;
    return s->nodes++;
}

/* Accept only decimal literals. Do not inherit strtod's hex or
   infinity syntax, or consume a comma separating two arguments. */
static int number(parser *s)
{
    const char *start = s->p;
    int nonzero = 0;
    while (digit(*s->p)) nonzero |= *s->p++ != '0';
    if (*s->p == '.') {
        s->p++;
        while (digit(*s->p)) nonzero |= *s->p++ != '0';
    }
    if (*s->p == 'e' || *s->p == 'E') {
        s->p++;
        if (*s->p == '+' || *s->p == '-') s->p++;
        if (!digit(*s->p)) return fail(s, "invalid exponent");
        while (digit(*s->p)) s->p++;
    }
    /* The source always uses a dot. Ask strtod for a correctly rounded
       conversion without changing the host process's numeric locale. */
    char text[128], *end;
    size_t len = (size_t)(s->p-start);
    if (len >= 96) return fail(s, "numeric literal too long");
    const char *dot = memchr(start, '.', len);
    if (dot) {
        const char *sep = localeconv()->decimal_point;
        size_t left = (size_t)(dot-start), width = strlen(sep);
        if (!width || width > sizeof text - len) return fail(s, "unsupported decimal separator");
        memcpy(text,start,left);
        memcpy(text+left,sep,width);
        memcpy(text+left+width,dot+1,len-left-1);
        len += width-1;
    } else memcpy(text,start,len);
    text[len] = 0;
    double x = strtod(text,&end);
    if (end != text+len || !isfinite(x) || (x == 0 && nonzero))
        return fail(s, "invalid or out-of-range numeric literal");
    xtx_recipe *r = s->out;
    if (s->count + r->constants >= XTX_EXPR_MAX) return fail(s, "too many inputs and constants");
    int id = r->constants++;
    r->values[id] = x;
    return emit(s,XTX_EXPR_INPUT,s->count+id,-1);
}

static int expression(parser *s, int precedence, int depth);

static int atom(parser *s, int depth)
{
    if (depth > XTX_EXPR_MAX) return fail(s, "expression nested too deeply");
    if (take(s,'-')) {
        int x = atom(s,depth+1);
        return x < 0 ? -1 : emit(s,XTX_EXPR_NEG,x,-1);
    }
    if (take(s,'(')) {
        int x = expression(s,0,depth+1);
        return take(s,')') ? x : fail(s, "expected ')'");
    }
    if (digit(*s->p) || *s->p == '.') return number(s);
    char word[XTX_RECIPE_NAME];
    if (name(s,word) < 0) return -1;
    if (!take(s,'(')) {
        int i = lookup(s,word);
        if (i < 0) return fail(s, "unknown row input or expression name");
        binding *b = &s->env[i];
        if (b->node < 0) b->node = emit(s,XTX_EXPR_INPUT,i,-1);
        return b->node;
    }
    if (!strcmp(word,"project")) {
        if (!match(s,"X") || !take(s,',') || !match(s,s->coefficient) || !take(s,')'))
            return fail(s, "project expects X and the declared coefficient vector");
        if (s->eta < 0) s->eta = emit(s,XTX_EXPR_ETA,-1,-1);
        return s->eta;
    }
    static const struct { const char *word; int op; } unary[] = {
        {"exp",XTX_EXPR_EXP}, {"log",XTX_EXPR_LOG}, {"log1p",XTX_EXPR_LOG1P},
        {"expm1",XTX_EXPR_EXPM1}, {"sqrt",XTX_EXPR_SQRT}, {"abs",XTX_EXPR_ABS},
        {"expit",XTX_EXPR_EXPIT}, {"softplus",XTX_EXPR_SOFTPLUS}
    };
    for (size_t i = 0; i < sizeof unary / sizeof *unary; i++) {
        if (strcmp(word,unary[i].word)) continue;
        int a = expression(s,0,depth+1);
        if (a < 0 || !take(s,')')) return fail(s, "expected one row argument");
        return emit(s,unary[i].op,a,-1);
    }
    if (!strcmp(word,"plogis")) return fail(s,"unsupported plogis, use expit");
    return fail(s,"unsupported row function");
}

static int expression(parser *s, int precedence, int depth)
{
    int lhs = atom(s,depth);
    while (lhs >= 0) {
        space(s);
        char op = *s->p;
        int level = op == '+' || op == '-' ? 1 : op == '*' || op == '/' ? 2 : 0;
        if (level <= precedence) break;
        s->p++;
        int rhs = expression(s,level,depth+1);
        if (rhs < 0) return -1;
        int code = op == '+' ? XTX_EXPR_ADD : op == '-' ? XTX_EXPR_SUB :
                   op == '*' ? XTX_EXPR_MUL : XTX_EXPR_DIV;
        lhs = emit(s,code,lhs,rhs);
    }
    return lhs;
}

static int statement(parser *s)
{
    char word[XTX_RECIPE_NAME];
    if (name(s,word) < 0) return -1;
    int output = !strcmp(word,"output");
    if (output && name(s,word) < 0) return -1;
    if (available(s,word) < 0 || !take(s,'=')) return fail(s,"expected '='");
    if (!output) {
        int node = expression(s,0,0);
        return node < 0 ? -1 : define(s,word,node);
    }
    char fn[XTX_RECIPE_NAME];
    if (name(s,fn) < 0 || !take(s,'(')) return fail(s,"expected a reduction");
    int kind = !strcmp(fn,"sum") ? 0 : !strcmp(fn,"transpose") ? 1 :
               !strcmp(fn,"contract") ? 2 : -1;
    if (kind < 0) return fail(s,"expected sum, transpose or contract");
    xtx_recipe *r = s->out;
    for (int i = 0; i < r->outputs; i++)
        if (r->kinds[i] == kind) return fail(s,"duplicate reduction kind");
    if (kind && (!match(s,"X") || !take(s,','))) return fail(s,"expected X as first argument");
    int root = expression(s,0,0);
    if (root < 0) return -1;
    if (kind == 2 && (!take(s,',') || !match(s,"X"))) return fail(s,"contract requires X on both sides");
    if (!take(s,')')) return fail(s,"expected ')' after reduction");
    int j = r->outputs++;
    strcpy(r->names[j],word);
    r->kinds[j] = kind;
    s->roots[j] = root;
    return 0;
}


/* Each instruction refers only to earlier results. Trace backwards from
   the requested outputs, then compact in order, packing only active inputs. */
static void variant(const parser *s, int mask)
{
    xtx_recipe *r = s->out;
    xtx_recipe_variant *v = &r->variants[mask];
    int keep[XTX_EXPR_MAX] = {0}, map[XTX_EXPR_MAX];
    for (int i = 0; i < r->outputs; i++)
        if (mask & (1 << i)) keep[s->roots[i]] = 1;
    for (int i = s->nodes - 1; i >= 0; i--) {
        const int *op = s->ops[i];
        if (!keep[i] || op[0] < XTX_EXPR_ADD) continue;
        keep[op[1]] = 1;
        if (op[2] >= 0) keep[op[2]] = 1;
    }
    for (int i = 0; i < s->nodes; i++) {
        if (!keep[i]) continue;
        const int *op = s->ops[i];
        int *dest = v->ops + 3 * v->nodes;
        dest[0] = op[0];
        dest[1] = op[0] < XTX_EXPR_ADD ? op[1] : map[op[1]];
        dest[2] = op[2] < 0 ? -1 : map[op[2]];
        if (op[0] == XTX_EXPR_ETA) v->uses_eta = 1;
        if (op[0] == XTX_EXPR_INPUT) {
            v->slots[v->inputs] = op[1];
            dest[1] = v->inputs++;
        }
        map[i] = v->nodes++;
    }
    v->sum = v->g = v->h = -1;
    int *roots[] = {&v->sum, &v->g, &v->h};
    for (int i = 0; i < r->outputs; i++)
        if (mask & (1 << i)) *roots[r->kinds[i]] = map[s->roots[i]];
}

int xtx_recipe_compile(xtx_recipe *out, const char *spec, const char *coefficient,
                       int count, const char *const *inputs, char *error)
{
    if (!error) return 0;
    if (!out || !spec || !coefficient || count < 0 || count > XTX_EXPR_MAX ||
        (count && !inputs) || strlen(spec) > 65536) {
        strcpy(error, "invalid arguments, more than 128 inputs or specification over 65536 bytes");
        return 0;
    }
    error[0] = 0;
    memset(out, 0, sizeof *out);
    parser state = {0};
    parser *s = &state;
    s->p = s->start = spec;
    s->line = 1;
    s->eta = -1;
    s->count = count;
    s->out = out;
    s->error = error;
    s->coefficient = "";
    if (available(s,coefficient) < 0) return 0;
    s->coefficient = coefficient;
    for (int i = 0; i < count; i++)
        if (available(s,inputs[i]) < 0 || define(s,inputs[i],-1) < 0) return 0;
    for (;;) {
        space(s);
        if (*s->p && *s->p != '\n') {
            if (statement(s) < 0) return 0;
            space(s);
            if (*s->p && *s->p != '\n') {
                fail(s,"expected end of line");
                return 0;
            }
        }
        if (!*s->p) break;
        s->start = ++s->p;
        s->line++;
    }
    if (s->eta < 0 || !out->outputs) {
        fail(s,"expected a projection and at least one output");
        return 0;
    }
    for (int mask = 1; mask < (1 << out->outputs); mask++) variant(s,mask);
    return 1;
}
