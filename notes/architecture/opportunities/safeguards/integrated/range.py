"""Independent references for the ordinary dense prototype. No database access."""
from fractions import Fraction
import math
import numpy as np
import XtX


def verify(got, exact):
    try:
        rounded = float(exact)
    except OverflowError:
        rounded = math.copysign(math.inf, 1 if exact > 0 else -1)
    if not math.isfinite(rounded) or abs(rounded) <= np.finfo(float).tiny:
        assert got == rounded, (got, rounded)
    else:
        assert math.isfinite(got)
        assert abs(Fraction(float(got)) - exact) * 2**26 <= abs(exact), (got, rounded)


def check(X, y):
    D = XtX.from_array(np.asfortranarray(X))
    for got, w in ((D.sum(axis=0), np.ones(len(y))), (D.T @ y, y)):
        for x, z in zip(X.T, got, strict=True):
            ref = sum(Fraction(float(x[i])) * Fraction(float(w[i])) for i in np.flatnonzero(x))
            verify(z, ref)


for threads in (1, 4):
    XtX.options(threads=threads)
    rng = np.random.default_rng(193)
    for n in (127, 128, 129, 255, 256, 257, 1025, 4097, 131073):
        X = np.zeros((n, 8))
        y = np.ones(n)
        k = min(n, 1025)
        idx = np.linspace(0, n - 1, k, dtype=int)
        X[idx, :2] = rng.normal(size=(k, 2))
        y[idx] = rng.normal(size=k)
        X[idx, 2] = np.ldexp(rng.uniform(-1, 1, k), rng.integers(-1074, 1010, k))
        i = idx[[0, k // 2, -1]]
        y[i] = [2, 1, 2]
        X[i, 3] = [np.finfo(float).max, 1, -np.finfo(float).max]
        X[i, 4] = [2.**60, 1, -2.**60]
        X[i, 5] = [2.**-1074, 2.**-1074, 2.**-1074]
        X[i, 6] = [1, 2.**-18, -1]
        X[i, 7] = [np.finfo(float).max, 1, np.finfo(float).max]
        check(X, y)
print("288 rational comparisons passed")
