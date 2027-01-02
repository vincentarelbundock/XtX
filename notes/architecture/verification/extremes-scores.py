# X'u against exact fractions: the light sums and their repairs.
import sys, numpy as np, XtX
from fractions import Fraction as Fr
rng = np.random.default_rng(int(sys.argv[1])); bad = {}; runs = 0
for rep in range(int(sys.argv[2])):
    XtX.options(threads=int(rng.choice([1, 2, 4]))); n = int(rng.choice([1, 2, 15, 16, 17, 300, 2048, 2100, 5000])); p = int(rng.integers(1, 9))
    A = rng.normal(size=(n, p)); u = rng.normal(size=n); kind = int(rng.integers(10))
    if kind == 1: A *= 10.**rng.choice([-310, -200, -165, -60, 0, 60, 155, 290], size=p); u *= 10.**rng.choice([-310, -150, 0, 10, 150])
    if kind == 2: A[rng.random((n, p)) < .7] = 0; u[rng.random(n) < .5] = 0
    if kind == 3: A = np.round(A*3); u = np.round(u)
    h = n//2
    if kind in (4, 5) and h: A[h:2*h] = -A[:h]; u[h:2*h] = u[:h]; u[rng.integers(n)] *= 1+10.**rng.integers(-16, -1)
    if kind == 5: A *= 10.**rng.choice([-165, -60, 0, 60], size=p); u *= 10.**rng.choice([-150, 0, 150])
    if kind == 6: A[rng.integers(n), rng.integers(p)] = rng.choice([np.nan, np.inf, -np.inf, 1e308])
    if kind == 7: u[rng.integers(n)] = rng.choice([np.nan, np.inf, -np.inf, 1e308]); A[rng.random((n, p)) < .3] = 0
    if kind == 8: u -= A @ np.linalg.lstsq(A, u, rcond=None)[0]
    if kind == 9: A[:, 0] = 1e-200; u = np.full(n, 1e-200)
    with np.errstate(all="ignore"):
        got = np.asarray(XtX.from_array(np.asfortranarray(A)).T @ u).reshape(p)
        for j in range(p):
            x = A[:, j]; z = got[j]; runs += 1
            if np.isfinite(x).all() and np.isfinite(u).all():
                s = sum((Fr(float(a))*Fr(float(b)) for a, b in zip(x, u)), Fr(0))
                try: e = float(s)
                except OverflowError: e = np.inf if s > 0 else -np.inf
                ok = z == e if not np.isfinite(e) else np.isfinite(z) and abs(Fr(float(z))-s) <= max(abs(s)*Fr(2)**-26, Fr(5e-324))
            else:
                e = float(np.sum(x*u)); ok = np.isnan(z) == np.isnan(e) and (np.isnan(e) or z == e)
            if not ok:
                bad[kind] = bad.get(kind, 0)+1
                if bad[kind] < 3: print("BAD kind", kind, "n", n, "p", p, "got", z, "want", e)
print(runs, "cells", sum(bad.values()), "bad", bad or "")
