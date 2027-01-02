# Sums by group of plain matrices against exact fractions.
import sys, numpy as np, XtX
from fractions import Fraction as Fr
rng = np.random.default_rng(int(sys.argv[1])); bad = {}; runs = 0
for rep in range(int(sys.argv[2])):
    XtX.options(threads=int(rng.choice([1, 2, 4]))); n = int(rng.choice([1, 3, 50, 700, 1500, 5000])); p = int(rng.integers(1, 11)); G = int(rng.choice([1, 2, 7, 60, 900, 4000]))
    A = rng.normal(size=(n, p)); kind = rng.integers(7)
    if kind == 1: A *= 10.**rng.choice([-300, -200, -165, -120, -60, 0, 0, 60, 120, 155, 290], size=p)
    if kind == 2: A[rng.random((n, p)) < .9] = 0
    if kind == 3: A = np.round(A*3)
    h = n//2; g = rng.integers(0, G, n)
    if rng.random() < .5: g[:h].sort(); g[h:].sort()
    if kind in (4, 5): A[h:2*h] = -A[:h]; g[h:2*h] = g[:h]; A[rng.integers(n), :] *= 1+1e-10
    if kind == 5: A *= 10.**rng.choice([-165, -60, 0, 60], size=p)
    if kind == 6: A[rng.integers(n), rng.integers(p)] = rng.choice([np.nan, np.inf, -np.inf, 1e308])
    w = None if rng.random() < .5 else rng.normal(size=n)*10.**rng.choice([-200, -60, 0, 0, 0, 60, 120])
    if w is not None and rng.random() < .3: w[rng.random(n) < .3] = 0
    levels, codes = np.unique(g, return_inverse=True)
    with np.errstate(all="ignore"):
        got = np.asarray(XtX.design_statistic(XtX.from_array(np.asfortranarray(A)), "sum", by=codes, weights=w).values).reshape(len(levels), p)
        for _ in range(25):
            i, j = rng.integers(len(levels)), rng.integers(p); k = codes == i; x = A[k, j]; v = np.ones(k.sum()) if w is None else w[k]; runs += 1; z = got[i, j]
            if np.isfinite(x).all():
                s = sum((Fr(float(a))*Fr(float(b)) for a, b in zip(x, v)), Fr(0))
                try: e = float(s)
                except OverflowError: e = np.inf if s > 0 else -np.inf
                ok = z == e if not np.isfinite(e) else np.isfinite(z) and abs(Fr(float(z))-s) <= max(abs(s)*Fr(2)**-26, Fr(5e-324))
            else:
                e = float(np.sum(x*v)); ok = np.isnan(z) == np.isnan(e) and (np.isnan(e) or z == e)
            if not ok:
                bad[int(kind)] = bad.get(int(kind), 0)+1
                if bad[int(kind)] < 3: print("BAD kind", kind, "n", n, "p", p, "G", G, "weights", w is not None, "got", z, "want", e)
print(runs, "cells", sum(bad.values()), "bad", bad or "")
