# Cancellation and extreme scales together: cells against exact fractions.
import sys, numpy as np, XtX
from fractions import Fraction as Fr
rng = np.random.default_rng(int(sys.argv[1])); bad = {}; runs = 0
def exact(x, y, w):
    s = sum((Fr(float(a))*Fr(float(b))*Fr(float(c)) for a, b, c in zip(x, y, w)), Fr(0))
    try: return float(s), s
    except OverflowError: return (np.inf if s > 0 else -np.inf), s
def check(what, got, x, y, w):
    global runs
    got = np.asarray(got)
    if got.shape != (x.shape[1], y.shape[1]): got = got.reshape(x.shape[1], y.shape[1])
    for _ in range(8):
        i, j = rng.integers(x.shape[1]), rng.integers(y.shape[1]); (e, s), g = exact(x[:, i], y[:, j], w), got[i, j]; runs += 1
        ok = e == g if not np.isfinite(e) else np.isfinite(g) and abs(Fr(float(g))-s) <= max(abs(s)*Fr(2)**-26, Fr(5e-324))
        if not ok:
            bad[what] = bad.get(what, 0)+1
            if bad[what] < 3: print("BAD", what, "n", len(w), "got", g, "want", e, "sizes", np.abs(x[:, i]).max(), np.abs(y[:, j]).max(), np.abs(w).max())
def mirror(a):   # the second half cancels the first, up to a few rows
    h = len(a)//2; a = a.copy(); a[h:2*h] = a[:h]; return a
for rep in range(int(sys.argv[2])):
    XtX.options(threads=int(rng.choice([1, 2, 4]))); n = int(rng.choice([40, 300, 900, 2600])); p = int(rng.choice([2, 4, 9, 13])); h = n//2
    scale = lambda k: 10.**rng.choice([-300, -200, -165, -155, -120, -60, -45, 0, 0, 0, 45, 60, 120, 150, 155], size=k)
    sign = lambda k: np.where((np.arange(n) >= h)[:, None] & (rng.random(k) < .5), -1., 1.)
    A = mirror(rng.normal(size=(n, p)))*sign(p)*scale(p); B = mirror(rng.normal(size=(n, 5)))*sign(5)*scale(5)
    for M in (A, B):
        for _ in range(3): M[rng.integers(n), rng.integers(M.shape[1])] *= 1+1e-9
    if rng.random() < .2: A[:, rng.integers(p)] = 0
    w = mirror(rng.random(n))*scale(1)
    if rng.random() < .4: w *= mirror(rng.choice([-1., 1.], n))
    if rng.random() < .2: w = w*10.**mirror(rng.integers(-60, 1, n).astype(float))
    codes = mirror(rng.integers(0, 4, n)); N = np.column_stack([np.ones(n)]+[codes == k for k in (1, 2, 3)]).astype(float); one = np.ones(n)
    F = XtX.from_blocks([dict(names=["1"]), dict(names=["a", "b", "c"], positions=range(1, 4), codes=codes)], n=n)
    X = XtX.from_array(np.asfortranarray(A)); Y = XtX.from_array(np.asfortranarray(B))
    with np.errstate(all="ignore"):
        check("gram", X.crossprod(), A, A, one); check("wgram", X.crossprod(weights=w), A, A, w)
        check("rect", X.crossprod(Y), A, B, one); check("wrect", X.crossprod(Y, weights=w), A, B, w)
        check("resp", X.T @ B, A, B, one); check("score", X.T @ B[:, 0], A, B[:, :1], one)
        check("fresp", F.T @ A, N, A, one); check("fw", F.crossprod(X, weights=w), N, A, w); check("fgram", F.crossprod(X), N, A, one); check("fwgram", F.crossprod(weights=w), N, N, w)
        for what, v in (("diag", None), ("wdiag", w)):
            g = np.asarray(XtX.gram_diagonal(X, weights=v)).ravel()
            for j in range(p):
                (e, s) = exact(A[:, j], A[:, j], one if v is None else v); runs += 1
                if not (g[j] == e if not np.isfinite(e) else np.isfinite(g[j]) and abs(Fr(float(g[j]))-s) <= max(abs(s)*Fr(2)**-26, Fr(5e-324))):
                    bad[what] = bad.get(what, 0)+1
                    if bad[what] < 3: print("BAD", what, n, g[j], e)
        by = mirror(rng.integers(0, 2, n)); by[:2] = by[h:h+2] = [0, 1]
        G = np.asarray(X.crossprod(by=by, weights=w)); R = np.asarray(X.crossprod(XtX.from_blocks([dict(names=["1"])], n=n), by=by))
        for g in range(2):
            check("bygram", G[g], A, A, w*(by == g)); check("rowsum", R[g], A, np.ones((n, 1)), (by == g).astype(float))
print(runs, "cells", sum(bad.values()), "bad", bad or "")
