# Columns of one sign that hardly overlap, and groups where a column is zero,
# against exact fractions.
import sys, warnings, formulaic, numpy as np, pandas as pd, XtX
from fractions import Fraction as Fr
warnings.simplefilter("ignore")
rng = np.random.default_rng(int(sys.argv[1])); bad = {}; runs = 0
def check(what, g, terms):
    global runs
    runs += 1; s = Fr(0)
    for t in zip(*terms):
        v = Fr(1)
        for a in t: v *= Fr(float(a))
        s += v
    try: e = float(s)
    except OverflowError: e = np.inf if s > 0 else -np.inf
    ok = g == e if not np.isfinite(e) else np.isfinite(g) and abs(Fr(float(g))-s) <= max(abs(s)*Fr(2)**-26, Fr(5e-324))
    if not ok:
        bad[what] = bad.get(what, 0)+1
        if bad[what] < 4: print("BAD", what, "got", g, "want", e)
def bumps(t, p, power):   # smooth columns on short ranges, tiny near their ends
    at = np.linspace(0, 1, p)[None, :]; return np.maximum(0, 1-np.abs(t[:, None]-at)*p*.7)**power
for rep in range(int(sys.argv[2])):
    XtX.options(threads=int(rng.choice([1, 2, 4]))); n = int(rng.choice([30, 500, 1100, 3000, 9000])); p = int(rng.choice([3, 8, 12, 20])); t = rng.random(n); k = int(rng.integers(6))
    if rng.random() < .4: t.sort()
    A = bumps(t, p, float(rng.choice([0, 1, 3, 9, 20])))
    if k == 1: A *= rng.choice([-1., 1.], size=p)
    if k == 2: A[rng.integers(n), rng.integers(p)] *= -1
    if k == 3: A *= 10.**rng.choice([-120, -60, -20, 0, 0, 20, 60, 120], size=p)
    if k == 4: A[:, 0] = rng.normal(size=n); A[:, -1] = 1
    if k == 5: A = (rng.random((n, p)) < .1).astype(float)
    w = None if rng.random() < .5 else rng.random(n)*10.**rng.choice([-160, -60, 0, 0, 0, 60])
    if w is not None and rng.random() < .3: w[rng.integers(n)] *= -1
    u = rng.normal(size=n); one = np.ones(n); ww = one if w is None else w
    codes = rng.integers(0, 5, n); levels = np.unique(codes)
    data = {"v%d" % j: A[:, j] for j in range(p)}; data["f"] = np.array(list("abcde"))[codes]
    X = XtX.from_array(np.asfortranarray(A)) if rng.random() < .4 else formulaic.model_matrix("~0+"+"+".join("v%d" % j for j in range(p))+("+f" if rng.random() < .5 else ""), pd.DataFrame(data), materializer=XtX.FormulaicMaterializer)
    G = int(rng.choice([2, 40, max(2, n//8)])); g = rng.integers(0, G, n)
    if rng.random() < .6: g.sort()
    found, g = np.unique(g, return_inverse=True)
    with np.errstate(all="ignore"):
        C = np.asarray(X.crossprod(weights=w)); D = np.asarray(XtX.design_statistic(X, "sum", by=g, weights=w).values).reshape(len(found), -1); E = np.asarray((X*u).crossprod(XtX.from_blocks([dict(names=["1"])], n=n), by=g)).reshape(len(found), -1)
    for _ in range(12):
        i, j = rng.integers(p, size=2); check("gram", C[i, j], (A[:, i], A[:, j], ww)); assert C[i, j] == C[j, i] or np.isnan(C[i, j])
        m = rng.integers(len(found)); in_ = g == m; check("sums", D[m, j], (A[in_, j], ww[in_])); check("scores", E[m, j], (A[in_, j]*u[in_],))   # the rounded entries
print(runs, "cells", sum(bad.values()), "bad", bad or "")
