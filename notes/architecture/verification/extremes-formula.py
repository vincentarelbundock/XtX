# Formula designs with cancellation and mixed scales: cells against exact fractions.
import sys, numpy as np, XtX, pandas as pd, warnings, formulaic
dm = lambda f, d: formulaic.model_matrix(f, d, materializer=XtX.FormulaicMaterializer)
from fractions import Fraction as Fr
warnings.simplefilter("ignore")
rng = np.random.default_rng(int(sys.argv[1])); bad = {}; runs = 0
def exact(x, y, w):
    s = Fr(0)
    for a, b, c in zip(x, y, w):
        if a and b and c: s += Fr(float(a))*Fr(float(b))*Fr(float(c))
    try: return float(s), s
    except OverflowError: return (np.inf if s > 0 else -np.inf), s
def check(what, got, x, y, w, k=8):
    global runs
    got = np.asarray(got, float).reshape(x.shape[1], y.shape[1])
    for _ in range(k):
        i, j = rng.integers(x.shape[1]), rng.integers(y.shape[1]); (e, s), g = exact(x[:, i], y[:, j], w), got[i, j]; runs += 1
        ok = e == g if not np.isfinite(e) else np.isfinite(g) and abs(Fr(float(g))-s) <= max(abs(s)*Fr(2)**-26, Fr(5e-324))
        if not ok:
            bad[what] = bad.get(what, 0)+1
            if bad[what] < 3: print("BAD", what, "n", len(w), "got", g, "want", e, "sizes", np.abs(x[:, i]).max(), np.abs(y[:, j]).max(), np.abs(w).max())
def mirror(a): h = len(a)//2; a = a.copy(); a[h:2*h] = a[:h]; return a
forms = ["~ x", "~ f + x + z", "~ f * x", "~ x:z + f", "~ f + f:x + z", "~ f * g + x", "~ 0 + f:g + x:z", "~ f + g + x * z", "~ 0 + f + x + z + u", "~ f * g * x", "~ 0 + x + z + u + x:z + x:u + z:u"]
for rep in range(int(sys.argv[2])):
    XtX.options(threads=int(rng.choice([1, 2, 4]))); n = int(rng.choice([40, 300, 900, 2600])); h = n//2
    scale = lambda: 10.**rng.choice([-165, -155, -120, -60, -45, 0, 0, 0, 0, 45, 60, 120, 150])
    flip = lambda: np.where((np.arange(n) >= h) & (rng.random() < .5), -1., 1.)
    d = {k: mirror(rng.normal(size=n))*flip()*scale() for k in "xzu"}
    for k in "xzu":
        d[k][rng.integers(n)] *= 1+1e-9
        if rng.random() < .15: d[k] = np.round(mirror(rng.normal(size=n))*3)
    f, g = rng.integers(0, 4, n), rng.integers(0, 3, n)
    if rng.random() < .5: f.sort(); g[:h].sort()
    f = mirror(f); g = mirror(g); f[:4] = f[h:h+4] = range(4); g[4:7] = g[h+4:h+7] = range(3)
    D = pd.DataFrame(dict(d, f=pd.Categorical([f"a{k}" for k in f]), g=pd.Categorical([f"b{k}" for k in g])))
    X = dm(forms[rng.integers(len(forms))], D); Y = dm(forms[rng.integers(len(forms))], D)
    A, B = np.asarray(X.to_numpy()), np.asarray(Y.to_numpy())
    w = mirror(rng.random(n))*scale(); one = np.ones(n); u = mirror(rng.normal(size=n))*flip()*scale()
    if rng.random() < .4: w *= mirror(rng.choice([-1., 1.], n))
    with np.errstate(all="ignore"):
        check("gram", X.crossprod(), A, A, one); check("wgram", X.crossprod(weights=w), A, A, w)
        check("rect", X.crossprod(Y), A, B, one); check("wrect", X.crossprod(Y, weights=w), A, B, w)
        check("score", X.T @ u, A, u[:, None], one); check("resp", X.T @ np.column_stack([u, w]), A, np.column_stack([u, w]), one)
        at = np.sort(rng.choice(A.shape[1], max(1, A.shape[1]//2), replace=False)); s = X[:, list(at)]
        check("sel", s.crossprod(), A[:, at], A[:, at], one); check("selw", s.crossprod(weights=w), A[:, at], A[:, at], w)
        by = mirror(rng.integers(0, 2, n)); by[:2] = by[h:h+2] = [0, 1]
        G = np.asarray(X.crossprod(by=by, weights=w))
        for k in range(2): check("bygram", G[k], A, A, w*(by == k), 5)
        g1 = np.asarray(XtX.gram_diagonal(X, weights=w)).ravel(); j = rng.integers(A.shape[1]); check("wdiag", g1[j:j+1], A[:, [j]], A[:, [j]], w, 1)
        b = mirror(rng.normal(size=2*(A.shape[1]//2)+2))[:A.shape[1]]
        e = np.asarray(X @ b).ravel()
        for i in rng.integers(n, size=5): check("pred", e[i], A[i][:, None], b[:, None], np.ones(len(b)), 1)
print(runs, "cells", sum(bad.values()), "bad", bad or "")
