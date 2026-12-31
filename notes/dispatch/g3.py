"""Consumer experiments for a first-read result. No SQL or scheduling."""
import pickle

import numpy as np
import pandas as pd
import scipy.linalg as la
from numpy.lib.mixins import NDArrayOperatorsMixin


def read(x):
    if isinstance(x, Deferred):
        return x.value()
    if isinstance(x, (tuple, list)):
        return type(x)(read(v) for v in x)
    if isinstance(x, dict):
        return {k: read(v) for k, v in x.items()}
    return x


class Deferred(NDArrayOperatorsMixin):
    def __init__(self, compute, shape):
        self.compute = compute
        self.shape = shape
        self.ndim = len(shape)
        self.size = int(np.prod(shape))
        self.dtype = np.dtype(float)
        self._result = None

    def value(self):
        if self._result is None:
            self._result = self.compute()
            self.compute = None
        return self._result

    def __array__(self, dtype=None, copy=None):
        return np.array(self.value(), dtype=dtype, copy=copy)

    def __array_ufunc__(self, f, method, *args, **kw):
        return getattr(f, method)(*read(args), **read(kw))

    def __array_function__(self, f, types, args, kw):
        return f(*read(args), **read(kw))

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.value(), name)

    def __reduce__(self):
        return self.value().__reduce__()

    def __getitem__(self, i):
        return self.value()[i]

    def __setitem__(self, i, v):
        self.value()[i] = v

    def __len__(self):
        return self.shape[0]

    def __iter__(self):
        return iter(self.value())

    def __float__(self):
        return float(self.value())

    def __bool__(self):
        return bool(self.value())


def update(a):
    a[0, 0] = 17
    np.add(a, 1, out=a)
    return np.asarray(a)


def view(a):
    v = np.asarray(a)
    v[0, 1] = 41
    return a[0, 1]


def clone(a):
    v = np.array(a, copy=True)
    v[0, 1] = 41
    return a[0, 1]


def pandas_view(a):
    v = pd.DataFrame(a, copy=False)
    a[0, 0] = 17
    return v.to_numpy()


def alias(a):
    b = a
    a += 1
    a += 1
    return b


if __name__ == "__main__":
    import XtX
    XtX.options(threads=1)
    print(XtX.__file__)
    M = np.array([[4., 2.], [2., 5.]])
    checks = [np.linalg.inv, np.diag, np.trace, np.linalg.eigvalsh, np.linalg.cholesky,
              np.linalg.det, np.linalg.norm, np.mean, np.asarray, np.array, np.sum,
              lambda a: np.linalg.solve(a, [1., 2.]), lambda a: a @ a, lambda a: M @ a,
              lambda a: np.concatenate([a, a]), lambda a: np.where(a > 2, a, 0),
              lambda a: np.einsum("ij,jk->ik", a, a), lambda a: a.T, lambda a: list(a),
              la.inv, la.cholesky, lambda a: la.solve(a, [1., 2.]),
              lambda a: pd.DataFrame(a).to_numpy(), pandas_view, alias, clone, view, update,
              lambda a: pickle.loads(pickle.dumps(a)), lambda a: isinstance(a, np.ndarray)]
    try:
        import polars as pl
        checks.append(lambda a: pl.DataFrame(a).to_numpy())
    except ImportError:
        print("polars unavailable")
    for i, fn in enumerate(checks):
        ref = fn(M.copy())
        try:
            got = fn(Deferred(M.copy, M.shape))
            if not np.array_equal(got, ref):
                print(i, fn.__name__, "differs", got, ref)
        except Exception as err:
            print(i, fn.__name__, type(err).__name__, str(err)[:100])
    print(len(checks), "checks")
