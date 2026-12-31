"""Compare adjacent packed solves, separate hosts and one factor resource."""
import time
import tracemalloc
import warnings
from types import SimpleNamespace

import numpy as np
import scipy.linalg as la
from XtX import _plan


def reuse(a, rhs, extra=False):
    lu, piv = la.lu_factor(a)
    out = [la.lu_solve((lu, piv), b) for b in rhs]
    if extra:
        diag = lu.diagonal()
        sign = (-1.)**np.count_nonzero(piv != np.arange(len(a))) * np.sign(diag).prod()
        out.extend([la.lu_solve((lu, piv), np.eye(len(a))), sign, np.log(np.abs(diag)).sum()])
    return out


def trial(n, width, extra):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(n, n))
    a = x.T @ x + n * np.eye(n)
    rhs = [rng.normal(size=n)] + [rng.normal(size=(n, width)) for _ in range(3)]
    nodes = [SimpleNamespace(args=(SimpleNamespace(value=a), b)) for b in rhs]

    def run(mode):
        if mode == 2:
            return reuse(a, rhs, extra)
        if mode == 1:
            out = _plan.solves(range(4), nodes)
        else:
            out = [np.linalg.solve(a, b) for b in rhs]
        if extra:
            out.extend([np.linalg.inv(a), *np.linalg.slogdet(a)])
        return out

    ref = run(0)
    times = np.empty((5, 3))
    for i in range(5):
        for j in np.roll(np.arange(3), i):
            start = time.perf_counter_ns()
            run(j)
            times[i, j] = (time.perf_counter_ns() - start)/1e6
    for j, name in enumerate(("host", "packed", "LU")):
        tracemalloc.start()
        ans = run(j)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        for got, want in zip(ans, ref):
            assert np.shape(got) == np.shape(want)
            np.testing.assert_allclose(got, want, atol=1e-11)
        delta = max(np.linalg.norm(x-y)/np.linalg.norm(x) for x, y in zip(ans, ref))
        print(n, 1+3*width, int(extra), name, round(np.median(times[:, j]), 4), peak, "%.3g" % delta, sep=",")


def contracts():
    a = np.zeros((2, 2))
    assert np.linalg.slogdet(a) == (0., -np.inf)
    with np.testing.assert_raises(np.linalg.LinAlgError):
        np.linalg.solve(a, np.ones(2))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        x = reuse(a, [np.ones(2)])[0]
        assert any(issubclass(w.category, la.LinAlgWarning) for w in caught)
        assert not np.isfinite(x).all()
    a = np.array([[1., 1.], [1., 1. + 1e-12]])
    b = np.array([1.1, 1.1])
    assert not np.allclose(np.linalg.solve(a, b), np.linalg.inv(a) @ b)
    for n in (3, 7, 11):
        a = np.random.default_rng(n).normal(size=(n, n))
        np.testing.assert_allclose(reuse(a, [], True)[-2:], np.linalg.slogdet(a))


if __name__ == "__main__":
    contracts()
    print("n,rhs_columns,inverse_logdet,mode,median_ms,peak_bytes,relative_delta")
    for n in (8, 128, 384, 768):
        for width, extra in ((1, False), (n, False), (1, True)):
            trial(n, width, extra)
