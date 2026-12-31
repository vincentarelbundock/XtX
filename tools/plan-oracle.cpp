/* Numeric oracle for xtx_plan(): build graphs that evaluate without error, evaluate eagerly,
   then execute the plan from its steps and compare every computed result with the reference.
   make plan-oracle [ORACLE_GRAPHS=1000000 ORACLE_SEED=7]
   Alongside tools/fuzz-plan.c, which also exercises malformed graphs.
   This is a small in-memory model. Integer arithmetic wraps at 3 bits so
   accidental conversion to double is observable on small inputs. R mode
   recycles columns, NumPy mode broadcasts trailing axes. Host name and
   warning behavior is tested separately by the two package suites. */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <string>
#include <vector>
extern "C" {
#include "xtx_core.h"
}
using namespace std;
typedef vector<int> iv;
static const int NONE = XTX_PLAN_NONE;
enum { LG, IN, DB };
struct Val {
    int type = DB, nd = 0, r = 1, c = 1, tag = 0;
    vector<double> x; /* tag: 0 plain, else XTX_VALUE_* of a design */
    double &at(int i, int j) { return x[i + (size_t)r * j]; }
    double at(int i, int j) const { return x[i + (size_t)r * j]; }
};
struct Err {};
static unsigned long long seed = 1;
static bool R;
static int N, K;
static int draw(int k) {
    seed ^= seed << 13;
    seed ^= seed >> 7;
    seed ^= seed << 17;
    return (int)((seed >> 11) % (unsigned)k);
}
static double real() { return (draw(4001) - 2000) / 1000.0 + 0.0003; }
static Val mk(int nd, int r, int c, int type = DB) {
    Val v;
    v.nd = nd;
    v.r = r;
    v.c = c;
    v.type = type;
    v.x.assign((size_t)r * c, 0);
    if (R && nd == 1 && r == 1) v.nd = 0;
    return v;
}
static double wrap(double z) {
    int q = (int)z;
    q = ((q + 4) % 8 + 8) % 8 - 4;
    return q;
}
static bool design(const Val &v) { return v.tag != 0; }
static void ok(const Val &v) {
    for (double z : v.x)
        if (!isfinite(z) || fabs(z) > 1e5) throw Err();
}
/* broadcast index */
static Val arith(int op, const Val &a, const Val &b) {
    if (design(a) || design(b)) {
        if (op != XTX_EXPR_MUL || (design(a) && design(b))) throw Err();
        const Val &d = design(a) ? a : b, &w = design(a) ? b : a;
        Val o = d;
        o.tag = XTX_VALUE_COMBINED;
        if (w.nd == 0) {
            for (double &z : o.x) z *= w.x[0];
            return o;
        }
        if (w.r != d.r || (w.nd == 2 && w.c != 1)) throw Err();
        for (int j = 0; j < d.c; j++)
            for (int i = 0; i < d.r; i++) o.at(i, j) *= w.x[i];
        return o;
    }
    Val o;
    int r, c, nd = max(a.nd, b.nd);
    if (R) {
        if (a.nd == 2 && b.nd == 2) {
            if (a.r != b.r || a.c != b.c) throw Err();
            r = a.r;
            c = a.c;
        } else if (a.nd == 0 || b.nd == 0) {
            const Val &z = a.nd == 0 ? b : a;
            r = z.r;
            c = z.c;
        } else {
            if (a.r != b.r) throw Err();
            r = a.r;
            c = max(a.c, b.c);
        }
        o = mk(nd, r, c);
        for (int j = 0; j < c; j++)
            for (int i = 0; i < r; i++) {
                double u = a.nd == 0 ? a.x[0] : a.at(i, a.c == 1 ? 0 : j),
                       v = b.nd == 0 ? b.x[0] : b.at(i, b.c == 1 ? 0 : j);
                double z;
                switch (op) {
                case XTX_EXPR_ADD:
                    z = u + v;
                    break;
                case XTX_EXPR_SUB:
                    z = u - v;
                    break;
                case XTX_EXPR_MUL:
                    z = u * v;
                    break;
                case XTX_EXPR_DIV:
                    z = u / v;
                    break;
                case XTX_EXPR_POW:
                    z = pow(u, v);
                    break;
                default:
                    z = u < v;
                }
                o.at(i, j) = z;
            }
    } else {
        /* numpy: a vector is a row */
        auto rr = [](const Val &v) { return v.nd == 2 ? v.r : 1; };
        auto cc = [](const Val &v) { return v.nd == 2 ? v.c : v.nd == 1 ? v.r : 1; };
        auto g = [&](const Val &v, int i, int j) {
            i = rr(v) == 1 ? 0 : i;
            j = cc(v) == 1 ? 0 : j;
            return v.nd == 2 ? v.at(i, j) : v.x[j];
        };
        int r1 = rr(a), r2 = rr(b), c1 = cc(a), c2 = cc(b);
        if ((r1 != r2 && r1 != 1 && r2 != 1) || (c1 != c2 && c1 != 1 && c2 != 1)) throw Err();
        r = max(r1, r2);
        c = max(c1, c2);
        if ((long)r * c > 64) throw Err();
        o = nd == 2 ? mk(2, r, c) : nd == 1 ? mk(1, c, 1) : mk(0, 1, 1);
        for (int j = 0; j < c; j++)
            for (int i = 0; i < r; i++) {
                double u = g(a, i, j), v = g(b, i, j), z;
                switch (op) {
                case XTX_EXPR_ADD:
                    z = u + v;
                    break;
                case XTX_EXPR_SUB:
                    z = u - v;
                    break;
                case XTX_EXPR_MUL:
                    z = u * v;
                    break;
                case XTX_EXPR_DIV:
                    z = u / v;
                    break;
                case XTX_EXPR_POW:
                    z = pow(u, v);
                    break;
                default:
                    z = u < v;
                }
                if (nd == 2)
                    o.at(i, j) = z;
                else
                    o.x[j] = z;
            }
    }
    o.type = op == XTX_EXPR_LT                            ? LG
             : (op == XTX_EXPR_DIV || op == XTX_EXPR_POW) ? DB
             : (a.type == DB || b.type == DB)             ? DB
                                                          : IN;
    if (o.type == IN)
        for (double &z : o.x) z = wrap(z);
    return o;
}
static double un(int op, double z) {
    switch (op) {
    case XTX_EXPR_NEG:
        return -z;
    case XTX_EXPR_EXP:
        return exp(z);
    case XTX_EXPR_LOG:
        return log(z);
    case XTX_EXPR_LOG1P:
        return log1p(z);
    case XTX_EXPR_EXPM1:
        return expm1(z);
    case XTX_EXPR_SQRT:
        return sqrt(z);
    case XTX_EXPR_ABS:
        return fabs(z);
    case XTX_EXPR_PLOGIS:
        return 1 / (1 + exp(-z));
    case XTX_EXPR_SIGN:
        return z > 0 ? 1 : z < 0 ? -1 : z;
    }
    abort();
}
static Val tr(const Val &a) {
    if (a.nd == 0) {
        if (!R) return a;
    }
    if (a.nd == 1 && !R) return a;
    Val o = mk(2, a.c, a.r, a.type);
    for (int i = 0; i < a.r; i++)
        for (int j = 0; j < a.c; j++) o.at(j, i) = a.at(i, j);
    return o;
}
static Val plain(Val a) {
    a.tag = 0;
    return a;
}
static Val matmul(Val a, Val b) { /* a %*% b */
    a = plain(a);
    b = plain(b);
    if (!R && (a.nd == 0 || b.nd == 0)) throw Err();
    int na = a.nd, nb = b.nd;
    if (R) {
        if (a.nd < 2) {
            a.nd = 2;
            if (b.nd != 2) throw Err();
            if (a.r == b.r)
                swap(a.r, a.c);
            else if (b.r != 1)
                throw Err();
        }
        if (b.nd < 2) {
            b.nd = 2;
            if (a.c != b.r) {
                if (a.c != 1) throw Err();
                swap(b.r, b.c);
            }
        }
    } else {
        if (na == 1) {
            swap(a.r, a.c);
        }
    }
    if (a.c != b.r) throw Err();
    if ((long)a.r * b.c > 64) throw Err();
    Val o = mk(2, a.r, b.c);
    for (int i = 0; i < a.r; i++)
        for (int j = 0; j < b.c; j++) {
            double s = 0;
            for (int l = 0; l < a.c; l++) s += a.at(i, l) * b.at(l, j);
            o.at(i, j) = s;
        }
    o.type = (a.type == DB || b.type == DB || R) ? DB : IN;
    if (o.type == IN)
        for (double &z : o.x) z = wrap(z);
    if (!R) {
        if (na == 1 && nb == 1) {
            o.nd = 0;
        } else if (na == 1) {
            o.nd = 1;
            swap(o.r, o.c);
        } else if (nb == 1)
            o.nd = 1;
    }
    return o;
}
static Val cross(const Val &a, const Val &b) {
    if (!R) return matmul(design(a) ? tr(plain(a)) : tr(a), b);
    Val x = plain(a), y = plain(b);
    x.nd = y.nd = 2;
    if (x.r != y.r) throw Err();
    return matmul(tr(x), y);
}
static void weight(const Val &x, const Val &w) {
    if (design(w) || w.r != x.r || (w.nd == 2 && w.c != 1) || (w.nd == 0)) throw Err();
}
static Val gram(const Val &x, const Val *w) {
    Val a = plain(x);
    if (a.nd != 2) throw Err();
    if (w) {
        weight(x, *w);
        for (int j = 0; j < a.c; j++)
            for (int i = 0; i < a.r; i++) a.at(i, j) *= w->x[i];
    }
    Val b = plain(x);
    b.nd = a.nd = 2;
    Val o = matmul(tr(b), a);
    o.nd = 2;
    return o;
}
static Val diagv(const Val &m) {
    if (design(m) || m.nd != 2) throw Err();
    int q = min(m.r, m.c);
    Val o = mk(1, q, 1, m.type);
    for (int i = 0; i < q; i++) o.x[i] = m.at(i, i);
    return o;
}
struct Op {
    int kind, scan;
    iv in;
    int s1, s2;
};
static vector<Op> G;
static vector<Val> outv, eager;
static Val select(const Val &m, const Op &o) {
    if (design(m) || m.nd != 2) throw Err();
    int i = o.s1 % m.r, j = o.s2 % m.c;
    Val v;
    if (o.s1 & 1) {
        v = mk(0, 1, 1, m.type);
        v.x[0] = m.at(i, j);
    } else {
        v = mk(1, m.r, 1, m.type);
        for (int q = 0; q < m.r; q++) v.x[q] = m.at(q, j);
    }
    return v;
}
static Val solve(const Val &a, const Val &b) {
    if (design(a) || design(b) || a.nd != 2 || a.r != a.c || b.nd == 0 || b.r != a.r) throw Err();
    int n = a.r;
    Val A = a, B = b;
    B.type = DB;
    for (int p = 0; p < n; p++) {
        int m = p;
        for (int i = p; i < n; i++)
            if (fabs(A.at(i, p)) > fabs(A.at(m, p))) m = i;
        if (fabs(A.at(m, p)) < 0.05) throw Err();
        for (int j = 0; j < n; j++) swap(A.at(p, j), A.at(m, j));
        for (int j = 0; j < B.c; j++) swap(B.at(p, j), B.at(m, j));
        for (int i = 0; i < n; i++)
            if (i != p) {
                double f = A.at(i, p) / A.at(p, p);
                for (int j = 0; j < n; j++) A.at(i, j) -= f * A.at(p, j);
                for (int j = 0; j < B.c; j++) B.at(i, j) -= f * B.at(p, j);
            }
    }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < B.c; j++) B.at(i, j) /= A.at(i, i);
    return B;
}
static Val eval(const Op &o, const vector<Val> &v) {
    int k = o.kind;
    const Val &a = v.size() ? v[0] : outv[0];
    if ((k >= XTX_EXPR_ADD && k <= XTX_EXPR_POW) || k == XTX_EXPR_LT) return arith(k, a, v[1]);
    if (k >= XTX_EXPR_NEG && k <= XTX_EXPR_SIGN) {
        if (design(a)) throw Err();
        Val r = a;
        r.type = (k == XTX_EXPR_NEG || k == XTX_EXPR_ABS || k == XTX_EXPR_SIGN) && a.type != DB ? IN : DB;
        for (double &z : r.x) z = r.type == IN ? wrap(un(k, z)) : un(k, z);
        return r;
    }
    switch (k) {
    case XTX_OP_HOST: {
        if (o.s1 % 3 == 0) {
            Val d = outv[0];
            for (double &z : d.x) z += v.size() && !design(a) ? 0.1 * a.x[0] : 0.2;
            d.tag = o.s2 % 2 ? XTX_VALUE_DESIGN : XTX_VALUE_DENSE;
            return d;
        }
        if (!v.size()) {
            Val r = mk(1, N, 1);
            for (int i = 0; i < N; i++) r.x[i] = 0.3 * i - 0.4;
            return r;
        }
        Val r = plain(a);
        r.type = DB;
        for (auto &q : v)
            for (double &z : r.x) z = z * 1.1 + 0.1 * q.x[0];
        return r;
    }
    case XTX_OP_SAME:
        return a;
    case XTX_OP_COLUMN: {
        if (design(a) || (a.nd != 1 && !(R && a.nd == 0))) throw Err();
        Val r = a;
        r.nd = 2;
        return r;
    }
    case XTX_OP_VECTOR: {
        if (design(a)) throw Err();
        if (R) {
            if (a.nd != 2 || (a.r != 1 && a.c != 1)) return a;
            Val r = a;
            r.r = a.r * a.c;
            r.c = 1;
            r.nd = r.r == 1 ? 0 : 1;
            return r;
        }
        Val r = mk(1, a.r * a.c, 1, a.type);
        int q = 0;
        for (int i = 0; i < a.r; i++)
            for (int j = 0; j < a.c; j++) r.x[q++] = a.at(i, j);
        return r;
    }
    case XTX_OP_TRANSPOSE:
        return tr(plain(a));
    case XTX_OP_INVERSE: {
        if (design(a) || a.nd != 2 || a.r != a.c) throw Err();
        Val I = mk(2, a.r, a.r);
        for (int i = 0; i < a.r; i++) I.at(i, i) = 1;
        return solve(a, I);
    }
    case XTX_OP_PRODUCT:
        return matmul(a, v[1]);
    case XTX_OP_CROSS:
        return cross(a, v[1]);
    case XTX_OP_GRAM:
        return gram(a, v.size() > 1 ? &v[1] : nullptr);
    case XTX_OP_GRAM_DIAGONAL: {
        Val q = diagv(gram(a, v.size() > 1 ? &v[1] : nullptr));
        return q;
    }
    case XTX_OP_QUADRATIC: {
        if (!design(a) || v[1].nd != 2 || design(v[1])) throw Err();
        Val z = matmul(matmul(a, v[1]), tr(plain(a)));
        return diagv(z);
    }
    case XTX_OP_SUM:
    case XTX_OP_MEAN: {
        if (design(a)) throw Err();
        double s = 0;
        for (double z : a.x) s += z;
        Val r = mk(0, 1, 1, k == XTX_OP_MEAN || a.type == DB ? DB : IN);
        r.x[0] = k == XTX_OP_MEAN ? s / a.x.size() : s;
        return r;
    }
    case XTX_OP_COLSUM: {
        if (a.nd != 2) throw Err();
        Val r = mk(1, a.c, 1);
        for (int j = 0; j < a.c; j++)
            for (int i = 0; i < a.r; i++) r.x[j] += a.at(i, j);
        return r;
    }
    case XTX_OP_ROW_COUNT: {
        Val r = mk(0, 1, 1, IN);
        r.x[0] = N;
        return r;
    }
    case XTX_OP_SELECTION:
        return select(a, o);
    case XTX_OP_DIAGONAL:
        return diagv(a);
    case XTX_OP_SOLVE:
        return solve(a, v[1]);
    case XTX_OP_RIGHT_TRANSPOSE: {
        if (!design(v[1])) throw Err();
        return matmul(a, tr(plain(v[1])));
    }
    case XTX_OP_ROW_SCALE: {
        Val d = plain(a);
        if (design(v[1]) || a.tag != XTX_VALUE_DENSE) throw Err();
        return arith(XTX_EXPR_MUL, d, v[1]);
    }
    }
    throw Err();
}
static vector<xtx_value> desc;
static vector<int> graph;
static xtx_value describe(const Val &v) {
    xtx_value d = {};
    d.ndim = v.nd;
    d.rows = v.r;
    d.cols = v.c;
    d.type = v.tag          ? v.tag
             : v.type == DB ? XTX_VALUE_DOUBLE
             : v.type == IN ? XTX_VALUE_INTEGER
                            : XTX_VALUE_LOGICAL;
    return d;
}
static bool same(const Val &a, const Val &b, double tol = 1e-7) {
    if (a.nd != b.nd || a.r != b.r || a.c != b.c || a.type != b.type || design(a) != design(b) ||
        a.x.size() != b.x.size())
        return false;
    double s = 0;
    for (double z : a.x) s = max(s, fabs(z));
    for (size_t i = 0; i < a.x.size(); i++)
        if (!isfinite(b.x[i]) || fabs(a.x[i] - b.x[i]) > tol * (1 + s)) return false;
    return true;
}
static vector<int> st, stage_;
static vector<char> have;
static vector<Val> cur;
static int *plan_, size_;
static long gn;
static unsigned long long s0;
static int plans;
static void show(const Val &v) {
    printf("[t%d nd%d %dx%d tag%d:", v.type, v.nd, v.r, v.c, v.tag);
    for (size_t i = 0; i < v.x.size() && i < 9; i++) printf(" %.4g", v.x[i]);
    printf("]");
}
static map<string, long> fails;
static bool keep_going = false;
struct Bad {};
static void fail(const char *w, int i, const Val *got = nullptr) {
    if (fails[w]++ == 0 || !keep_going) {
        printf("FAIL %s op %d (graph %ld, plan %d, R=%d N=%d K=%d, seed %llu)\n", w, i, gn, plans, R, N, K, s0);
        for (size_t q = 0; q < outv.size(); q++) {
            printf(" out %d ", -1 - (int)q);
            show(outv[q]);
            puts("");
        }
        for (size_t q = 0; q < G.size(); q++) {
            printf(" %2zu %s scan%d state %d stage %d:", q, xtx_plan_name(0, G[q].kind), G[q].scan, st[q],
                   stage_[q]);
            for (int j : G[q].in) printf(" %d", j);
            printf(" s%d,%d ", G[q].s1, G[q].s2);
            show(eager[q]);
            puts("");
        }
        if (got) {
            printf(" got ");
            show(*got);
            puts("");
        }
        for (int k = 1; plan_ && k < size_; k += plan_[k] + 1) {
            printf("   %s", xtx_plan_name(2, plan_[k + 1]));
            for (int j = 2; j <= plan_[k]; j++)
                if (plan_[k + j] == NONE)
                    printf(" .");
                else
                    printf(" %d", plan_[k + j]);
            puts("");
        }
        fflush(stdout);
    }
    if (!keep_going) exit(1);
    throw Bad();
}
static const Val &get(int i) {
    if (i == NONE) fail("read of NONE", i);
    if (i < 0) {
        return outv[-1 - i];
    }
    if (!have[i]) fail("value missing", i);
    return cur[i];
}
static vector<Val> inputs(const Op &o) {
    vector<Val> v;
    for (int j : o.in) v.push_back(get(j));
    return v;
}
static void setv(int i, Val v, vector<int> &done, vector<Val> &tmp) {
    done.push_back(i);
    tmp.push_back(v);
}
static Val vecshape(vector<double> z, int nd) { /* column result */
    Val o = mk(nd, z.size(), 1);
    o.x = z;
    return o;
}
/* interpret a program; returns registers by row (or scalars) */
static vector<vector<double>> run(const Val &X, int coef, const int *in, int k, const int *code, int nodes) {
    int n = X.r;
    vector<vector<double>> g;
    for (int s = 0; s < nodes; s++) {
        int op = code[3 * s], a = code[3 * s + 1], b = code[3 * s + 2];
        vector<double> z(n);
        if (op == XTX_EXPR_INPUT) {
            if (a < 0 || a >= k) fail("bad input id", a);
            const Val &v = get(in[a]);
            if (design(v)) fail("design as input", in[a]);
            if (v.x.size() != 1 && (int)v.x.size() != n) fail("input length", in[a]);
            for (int i = 0; i < n; i++) z[i] = v.x.size() == 1 ? v.x[0] : v.x[i];
        } else if (op == XTX_EXPR_ETA) {
            const Val &b = get(coef);
            if ((int)b.x.size() != X.c) fail("coef length", coef);
            for (int i = 0; i < n; i++)
                for (int j = 0; j < X.c; j++) z[i] += X.at(i, j) * b.x[j];
        } else {
            if (a < 0 || a >= s) fail("register order", s);
            bool two = op <= XTX_EXPR_POW || op == XTX_EXPR_LT;
            if (two && (b < 0 || b >= s)) fail("register order", s);
            for (int i = 0; i < n; i++) {
                double u = g[a][i], v = two ? g[b][i] : 0;
                switch (op) {
                case XTX_EXPR_ADD:
                    z[i] = u + v;
                    break;
                case XTX_EXPR_SUB:
                    z[i] = u - v;
                    break;
                case XTX_EXPR_MUL:
                    z[i] = u * v;
                    break;
                case XTX_EXPR_DIV:
                    z[i] = u / v;
                    break;
                case XTX_EXPR_POW:
                    z[i] = pow(u, v);
                    break;
                case XTX_EXPR_LT:
                    z[i] = u < v;
                    break;
                default:
                    z[i] = un(op, u);
                }
            }
        }
        g.push_back(z);
    }
    return g;
}
static vector<double> xty(const Val &X, const vector<double> &g) {
    vector<double> o(X.c);
    for (int j = 0; j < X.c; j++)
        for (int i = 0; i < X.r; i++) o[j] += X.at(i, j) * g[i];
    return o;
}
static long recomputed, recomp_host, steps[32];
static bool declined_any;
static vector<int> computed;
static int follow() {
    const int *p = plan_;
    for (int k = 1; k < size_; k += p[k] + 1) {
        int step = p[k + 1];
        const int *a = p + k + 2;
        int len = p[k] - 1;
        vector<int> done;
        vector<Val> tmp;
        int own = 0;
        steps[step]++;
        switch (step) {
        case XTX_STEP_AGAIN:
            return 1;
        case XTX_STEP_CONSTANT:
        case XTX_STEP_COUNTS:
            break;
        case XTX_STEP_SCORES:
            for (int j = 1; j < len; j += 2) {
                if (!same(get(a[j]), eager[a[j]])) fail("scores", a[j]);
            }
            break;
        case XTX_STEP_CALL:
            setv(a[0], eval(G[a[0]], inputs(G[a[0]])), done, tmp);
            break;
        case XTX_STEP_TOGETHER:
            for (int j = 0; j < len; j++) setv(a[j], eval(G[a[j]], inputs(G[a[j]])), done, tmp);
            break;
        case XTX_STEP_PREDICT:
            setv(a[0], eval(G[a[0]], inputs(G[a[0]])), done, tmp);
            if (len == 3) {
                Val x = get(G[a[0]].in[0]);
                setv(a[1], diagv(matmul(matmul(x, get(a[2])), tr(plain(x)))), done, tmp);
            } else setv(a[1], eval(G[a[1]], inputs(G[a[1]])), done, tmp);
            own = len == 3 ? 1 : 2;
            break;
        case XTX_STEP_SOLVE:
            for (int j = 0; j < len; j++) setv(a[j], eval(G[a[j]], inputs(G[a[j]])), done, tmp);
            own = len;
            break;
        case XTX_STEP_COPY: {
            Val v = get(a[1]);
            const Op &o = G[a[0]];
            if (o.kind == XTX_OP_SELECTION)
                v = select(v, o);
            else if ((o.kind == XTX_OP_DIAGONAL || o.kind == XTX_OP_GRAM_DIAGONAL) && v.nd == 2)
                v = diagv(v);
            setv(a[0], v, done, tmp);
            own = 1;
            break;
        }
        case XTX_STEP_DIAGONAL: {
            Val w;
            if (a[2] != NONE) w = get(a[2]);
            setv(a[0], diagv(gram(get(a[1]), a[2] == NONE ? nullptr : &w)), done, tmp);
            break;
        }
        case XTX_STEP_SELECTION: {
            Val g = gram(get(a[0]), nullptr);
            for (int j = 1; j < len; j++)
                setv(a[j], G[a[j]].kind == XTX_OP_SELECTION ? select(g, G[a[j]]) : diagv(g), done, tmp);
            own = len - 1;
            break;
        }
        case XTX_STEP_CONTRACTION:
            setv(a[0], diagv(matmul(get(a[1]), tr(plain(get(a[2]))))), done, tmp);
            own = 1;
            break;
        case XTX_STEP_STREAM:
            setv(a[0], diagv(matmul(matmul(get(a[1]), get(a[2])), tr(plain(get(a[1]))))), done, tmp);
            own = 1;
            break;
        case XTX_STEP_GRAM: {
            const Val &X = get(a[1]);
            Val w;
            if (a[2] != NONE) {
                w = get(a[2]);
                if (w.x.size() != (size_t)X.r) fail("weights length", a[2]);
            }
            Val *wp = a[2] == NONE ? nullptr : &w;
            if (wp && wp->nd == 0) wp->nd = 2;
            {
                Val g = gram(X, wp);
                setv(a[0], g, done, tmp);
            }
            own = 1;
            for (int j = 3; j < len; j += 3) {
                Val y = get(a[j + 1]);
                y.type = DB;
                Val y2 = y;
                if (y2.nd < 2) y2.nd = 2;
                if (wp)
                    for (int c = 0; c < y2.c; c++)
                        for (int i = 0; i < y2.r; i++) y2.at(i, c) *= w.x[i];
                if (y2.r != X.r) fail("response length", a[j + 1]);
                Val z;
                bool r0 = R;
                R = true;
                if (a[j + 2]) {
                    Val l = y;
                    l.nd = 2;
                    z = matmul(tr(l), y2);
                } else
                    z = matmul(tr(plain(X)), y2);
                R = r0;
                if (!R && y.nd == 1) {
                    if (a[j + 2])
                        z.nd = 0;
                    else
                        z.nd = 1;
                }
                setv(a[j], z, done, tmp);
            }
            break;
        }
        case XTX_STEP_ROWS: {
            int m = a[11], off = 12 + 3 * m, nk = a[10], nodes = (len - off - nk) / 3;
            const Val &X = get(a[3]);
            auto g = run(X, a[4], a + off, nk, a + off + nk, nodes);
            if (a[1] < 0) fail("no cross", -1);
            {
                Val v = vecshape(xty(X, g.at(a[5])), R || a[8] == 2 ? 2 : 1);
                setv(a[1], v, done, tmp);
            }
            if (a[0] >= 0) {
                Val h = vecshape(g.at(a[6]), 2);
                setv(a[0], gram(X, &h), done, tmp);
            }
            if (a[2] >= 0) {
                double s = 0;
                for (double z : g.at(a[7])) s += z;
                Val v = mk(0, 1, 1, a[9] ? IN : DB);
                v.x[0] = s;
                setv(a[2], v, done, tmp);
            }
            for (int j = 0; j < m; j++)
                setv(a[12 + j], vecshape(g.at(a[12 + m + j]), a[12 + 2 * m + j]), done, tmp);
            own = done.size();
            break;
        }
        case XTX_STEP_PANEL: {
            int m = a[3], nk = a[2], off = 4 + 4 * m, nodes = (len - off - nk) / 3;
            const Val &X = get(a[0]);
            auto g = run(X, a[1], a + off, nk, a + off + nk, nodes);
            for (int j = 0; j < m; j++) {
                int op = a[4 + m + j], r = a[4 + 2 * m + j], nd = a[4 + 3 * m + j];
                vector<double> q = r < 0 ? vector<double>(X.r, 1) : g.at(r);
                Val v;
                if (op == XTX_OP_SUM) {
                    v = mk(0, 1, 1);
                    for (double z : q) v.x[0] += z;
                    if (nd) fail("sum rank", a[4 + j]);
                } else if (op == XTX_OP_GRAM_DIAGONAL) {
                    Val h = vecshape(q, 2);
                    v = diagv(gram(X, &h));
                    if (!R && nd != 1) fail("diag rank", a[4 + j]);
                } else if (op == XTX_OP_COLSUM)
                    v = vecshape(xty(X, q), 1);
                else if (op == XTX_OP_CROSS)
                    v = vecshape(xty(X, q), R ? 2 : nd);
                else if (op == XTX_OP_PRODUCT)
                    v = vecshape(q, nd);
                else
                    fail("panel kind", op);
                setv(a[4 + j], v, done, tmp);
            }
            own = m;
            break;
        }
        case XTX_STEP_DROP:
            for (int j = 0; j < len; j++) {
                if (!have[a[j]] || (st[a[j]] & XTX_OP_REQUESTED)) fail("bad drop", a[j]);
                have[a[j]] = 0;
                st[a[j]] = (st[a[j]] & ~(XTX_OP_DONE | XTX_OP_FRESH)) | XTX_OP_DROPPED;
            }
            break;
        case XTX_STEP_COLLECT:
            for (int j = 0; j < len; j++) get(a[j]);
            break;
        default:
            fail("unknown step", step);
        }
        if (own && !draw(6)) {
            declined_any = true;
            for (int j = 0; j < own; j++)
                st[done[j]] |= step == XTX_STEP_STREAM ? XTX_OP_KEEP_PRODUCT : XTX_OP_DECLINED;
            return 1;
        }
        for (size_t j = 0; j < done.size(); j++) {
            int i = done[j];
            if (have[i]) fail("computed while there", i);
            if (R && tmp[j].nd == 1 && tmp[j].r == 1) tmp[j].nd = 0;
            if (!same(eager[i], tmp[j]))
                fail((string("wrong value from ") + xtx_plan_name(2, step) + " for " +
                      xtx_plan_name(0, G[i].kind))
                         .c_str(),
                     i, &tmp[j]);
            if (computed[i]++) {
                recomputed++;
                if (!declined_any) recomp_host++;
                if (computed[i] > 2) fail("three times", i);
            }
            have[i] = 1;
            cur[i] = tmp[j];
            st[i] |= XTX_OP_DONE | XTX_OP_FRESH;
        }
    }
    return 0;
}
static int pick(initializer_list<int> choices) { return choices.begin()[draw(choices.size())]; }
#define PICK(...) pick({__VA_ARGS__})
int main(int c, char **v) {
    long total = c > 1 ? atol(v[1]) : 1000000;
    if (c > 2) seed = strtoull(v[2], 0, 10);
    keep_going = c > 3;
    if (!seed || total <= 0) return 2;
    s0 = seed;
    long ops = 0;
    int most = 0;
    for (int i = 0; i < 9; i++) draw(7);
    for (gn = 0; gn < total; gn++) {
        R = draw(2);
        N = PICK(1, 2, 3, 4, 5, 5, 5);
        K = PICK(1, 2, 3, 3, N);
        plan_ = nullptr;
        outv.clear();
        G.clear();
        eager.clear();
        declined_any = false;
        auto rnd = [&](int nd, int r, int c, int type) {
            Val z = mk(nd, r, c, type);
            for (double &q : z.x) q = type == DB ? real() : type == IN ? draw(7) - 3 : draw(2);
            return z;
        };
        Val D = rnd(2, N, K, DB);
        D.tag = PICK(XTX_VALUE_DESIGN, XTX_VALUE_DENSE, XTX_VALUE_NUMERIC);
        outv.push_back(D); /* -1 */
        Val E = rnd(2, N, K, DB);
        E.tag = PICK(XTX_VALUE_DESIGN, XTX_VALUE_DENSE, XTX_VALUE_COMBINED);
        outv.push_back(E); /* -2 */
        outv.push_back(rnd(1, N, 1, DB));
        outv.push_back(rnd(1, K, 1, DB)); /* -3 y, -4 b */
        outv.push_back(rnd(1, N, 1, PICK(IN, LG)));
        outv.push_back(rnd(2, N, PICK(1, 1, 2, N), PICK(DB, DB, IN))); /* -5 whole, -6 matrix */
        outv.push_back(rnd(2, K, K, DB));
        outv.push_back(rnd(0, 1, 1, DB));
        outv.push_back(rnd(0, 1, 1, IN)); /* -7 V, -8 number, -9 int */
        {
            Val s = outv[0];
            const Val &w = outv[2];
            for (int j = 0; j < K; j++)
                for (int i = 0; i < N; i++) s.at(i, j) *= w.x[i];
            s.tag = XTX_VALUE_SCALED;
            outv.push_back(s);
        }                                 /* -10 = y*D */
        outv.push_back(rnd(1, N, 1, DB)); /* -11 */
        outv.push_back(rnd(2, K, 1, DB)); /* -12 b matrix */
        desc.clear();
        for (auto &z : outv) desc.push_back(describe(z));
        desc[9].design = -1;
        desc[9].scale = -3;
        int want = 1 + draw(18), mode = draw(3), motif = draw(3) ? 0 : 1 + draw(4), mi = 0;
        st.clear();
        for (int tries = 0; (int)G.size() < want && tries < 200; tries++) {
            int i = G.size();
            Op o;
            o.scan = 0;
            o.s1 = draw(8);
            o.s2 = draw(8);
            auto any = [&]() { return i && draw(3) ? i - 1 - min(draw(i), draw(i)) : -1 - draw(12); };
            auto row = [&]() {
                for (int q = 0; q < 8; q++) {
                    int z = i && draw(5) ? draw(i) : PICK(-3, -5, -6, -11, -8, -3);
                    const Val &t = z < 0 ? outv[-1 - z] : eager[z];
                    if (!design(t) && (t.nd == 0 ? !draw(3) : t.r == N)) return z;
                }
                return -3;
            };
            auto des = [&]() { return mode ? -1 : PICK(-1, -1, -2, -10); };
            int k = PICK(0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                         17, 18, 19, 20, 21);
            switch (k) {
            case 0:
                o.kind = XTX_OP_PRODUCT;
                o.in = {des(), i && !draw(3) ? any() : PICK(-4, -4, -12, -7)};
                break;
            case 1:
                o.kind = draw(9) ? XTX_EXPR_ADD + draw(5) : XTX_EXPR_LT;
                o.in = {row(), row()};
                if (o.kind == XTX_EXPR_POW) o.in[1] = -9;
                break;
            case 2:
                o.kind = XTX_EXPR_NEG + draw(9);
                o.in = {row()};
                break;
            case 3:
                o.kind = XTX_OP_CROSS;
                o.in = {des(), row()};
                break;
            case 4:
                o.kind = draw(3) ? XTX_OP_GRAM : XTX_OP_GRAM_DIAGONAL;
                o.in = {des()};
                if (draw(5)) o.in.push_back(row());
                break;
            case 5:
                o.kind = XTX_OP_QUADRATIC;
                o.in = {des(), -7};
                break;
            case 6:
                o.kind = XTX_EXPR_MUL;
                o.in = {des(), row()};
                if (draw(2)) swap(o.in[0], o.in[1]);
                break;
            case 7:
                o.kind = XTX_OP_CROSS;
                o.in = {des(), any()};
                if (draw(2)) swap(o.in[0], o.in[1]);
                break;
            case 8:
                o.kind = draw(4) ? XTX_OP_SUM : XTX_OP_MEAN;
                o.in = {row()};
                break;
            case 9:
                o.kind = XTX_OP_COLSUM;
                o.in = {des()};
                break;
            case 10:
                o.kind = PICK(XTX_OP_DIAGONAL, XTX_OP_SELECTION);
                o.in = {any()};
                if (i && draw(2)) o.in[0] = i - 1;
                break;
            case 11:
                o.kind = XTX_OP_TRANSPOSE;
                o.in = {any()};
                break;
            case 12:
                o.kind = XTX_OP_SOLVE;
                o.in = {any(), any()};
                break;
            case 13:
                o.kind = XTX_OP_RIGHT_TRANSPOSE;
                o.in = {any(), des()};
                break;
            case 14:
                o.kind = PICK(XTX_OP_COLUMN, XTX_OP_VECTOR, XTX_OP_VECTOR);
                o.in = {any()};
                break;
            case 15:
                o.kind = XTX_OP_ROW_SCALE;
                o.in = {des(), row()};
                break;
            case 16:
                o.kind = XTX_OP_SAME;
                o.in = {any()};
                break;
            case 17:
                o.kind = XTX_OP_HOST;
                if (draw(4)) o.in.push_back(any());
                o.scan = draw(2);
                if (draw(3)) o.s1 |= 1;
                break;
            case 18:
                o.kind = XTX_OP_ROW_COUNT;
                break;
            case 19:
                o.kind = XTX_OP_PRODUCT;
                o.in = {any(), any()};
                break;
            case 20:
                o.kind = XTX_OP_INVERSE;
                o.in = {any()};
                break;
            case 21:
                o.kind = PICK(XTX_OP_CROSS, XTX_OP_PRODUCT);
                o.in = {any(), any()};
                break;
            }
            if (motif && i >= 1 && draw(4)) {
                o.scan = 0;
                auto last = [&](int kd) {
                    for (int q = i - 1; q >= 0; q--)
                        if (G[q].kind == kd) return q;
                    return -1 - draw(12);
                };
                int z = last(XTX_OP_RIGHT_TRANSPOSE), t = last(XTX_OP_TRANSPOSE), gr = last(XTX_OP_GRAM);
                if (motif == 1) {
                    switch (mi++ % 6) {
                    case 0:
                        o.kind = XTX_OP_PRODUCT;
                        o.in = {-1, -7};
                        break;
                    case 1:
                        o.kind = XTX_OP_RIGHT_TRANSPOSE;
                        o.in = {i - 1, -1};
                        break;
                    case 2:
                        o.kind = XTX_OP_TRANSPOSE;
                        o.in = {z};
                        break;
                    case 3:
                    case 4:
                        o.kind = XTX_OP_DIAGONAL;
                        o.in = {draw(2) ? z : t};
                        break;
                    default:
                        o.kind = PICK(XTX_OP_DIAGONAL, XTX_OP_SUM, XTX_OP_SELECTION);
                        o.in = {draw(2) ? z : i - 1};
                    }
                } else if (motif == 2) {
                    switch (mi++ % 7) {
                    case 0:
                        o.kind = PICK(XTX_OP_GRAM, XTX_OP_GRAM, XTX_OP_CROSS);
                        o.in = {-1};
                        if (o.kind == XTX_OP_CROSS) o.in = {-1, -1};
                        break;
                    case 1:
                        o.kind = XTX_OP_TRANSPOSE;
                        o.in = {i - 1};
                        break;
                    case 6:
                        o.kind = XTX_OP_GRAM_DIAGONAL;
                        o.in = {-1};
                        break;
                    default:
                        o.kind = PICK(XTX_OP_DIAGONAL, XTX_OP_SELECTION, XTX_OP_SELECTION);
                        o.in = {draw(3) ? gr : t};
                    }
                } else if (motif == 3) {
                    switch (mi++ % 4) {
                    case 0:
                        o.kind = XTX_OP_GRAM;
                        o.in = {-1};
                        break;
                    default:
                        o.kind = XTX_OP_SOLVE;
                        o.in = {gr, draw(3) ? PICK(-4, -12, -7) : any()};
                    }
                } else {
                    switch (mi++ % 7) {
                    case 0:
                        o.kind = XTX_OP_SAME;
                        o.in = {PICK(-8, -9, -3, -6)};
                        break;
                    case 1:
                        o.kind = XTX_EXPR_MUL;
                        o.in = {PICK(-3, -11), i - 1};
                        break;
                    case 2:
                        o.kind = XTX_OP_CROSS;
                        o.in = {-1, i - 1};
                        break;
                    case 3:
                        o.kind = XTX_OP_SUM;
                        o.in = {any()};
                        break;
                    case 4:
                        o.kind = XTX_OP_SUM;
                        o.in = {last(XTX_OP_SAME)};
                        break;
                    case 5:
                        o.kind = XTX_OP_COLSUM;
                        o.in = {-1};
                        break;
                    case 6:
                        o.kind = XTX_OP_GRAM_DIAGONAL;
                        o.in = {-1, row()};
                    }
                }
            }
            if (o.kind == XTX_OP_SUM || o.kind == XTX_OP_ROW_COUNT) o.scan = 1;
            if (o.kind == XTX_OP_ROW_SCALE && any_of(o.in.begin(), o.in.end(), [&](int j) {
                    return j < 0 && outv[-1 - j].tag == XTX_VALUE_SCALED;
                }))
                continue;
            /* hosts give kinds to operations on designs only for these */
            if ((o.kind == XTX_OP_GRAM || o.kind == XTX_OP_GRAM_DIAGONAL || o.kind == XTX_OP_QUADRATIC ||
                 o.kind == XTX_OP_COLSUM) &&
                !design(o.in[0] < 0 ? outv[-1 - o.in[0]] : eager[o.in[0]]))
                continue;

            try {
                vector<Val> z;
                for (int j : o.in) z.push_back(j < 0 ? outv[-1 - j] : eager[j]);
                Val r = eval(o, z);
                ok(r);
                eager.push_back(r);
                G.push_back(o);
            } catch (Err &) {
                continue;
            }
        }
        int n = G.size();
        if (!n) continue;
        ops += n;
        st.assign(n, 0);
        bool most_req = draw(2);
        for (int i = 0; i < n; i++) st[i] = draw(most_req ? 2 : 4) == 0;
        st[n - 1] |= 1;
        have.assign(n, 0);
        cur.assign(n, Val());
        stage_.assign(n, 0);
        computed.assign(n, 0);
        if (!draw(4))
            for (int i = 0; i < n; i++)
                if (!draw(8)) {
                    st[i] |= XTX_OP_REQUESTED | XTX_OP_DONE;
                    have[i] = 1;
                    cur[i] = eager[i];
                }
        graph.clear();
        for (auto &o : G) {
            graph.push_back(o.kind);
            graph.push_back(o.scan);
            graph.push_back(o.in.size());
            graph.insert(graph.end(), o.in.begin(), o.in.end());
        }
        try {
            int again = 1;
            for (plans = 0; again;) {
                vector<xtx_value> val(n);
                for (int i = 0; i < n; i++)
                    if (have[i]) {
                        val[i] = describe(cur[i]);
                    }
                vector<int> g2(graph), s2(st);
                size_ = 0;
                plan_ = xtx_plan(n, g2.size(), g2.data(), s2.data(), desc.size(), desc.data(), val.data(), R,
                                 stage_.data(), &size_);
                if (!plan_) fail("no plan", 0);
                if (++plans > 3 * n + 1) fail("too many plans", plans);
                again = follow();
                free(plan_);
                plan_ = nullptr;
            }
            most = max(most, plans);
            for (int i = 0; i < n; i++)
                if ((st[i] & 1)) {
                    if (!have[i]) fail("requested missing", i);
                    if (!same(eager[i], cur[i])) fail("wrong final", i, &cur[i]);
                }
        } catch (Bad &) {
            free(plan_);
            plan_ = nullptr;
        }
    }
    printf("%ld graphs, %ld ops, %d plans most, %ld recomputed (%ld with nothing declined)\n", total, ops, most,
           recomputed, recomp_host);
    for (int k = 1; k < 32; k++)
        if (xtx_plan_name(2, k)) printf("%s %ld  ", xtx_plan_name(2, k), steps[k]);
    puts("");
    for (auto &f : fails) printf("%8ld  %s\n", f.second, f.first.c_str());
    return !fails.empty();
}
