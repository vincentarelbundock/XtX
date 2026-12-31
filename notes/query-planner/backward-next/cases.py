"""Run under each candidate with its name as the argument."""
import sys

import numpy as np
import XtX
from bench import run


def shapes():
    rng = np.random.default_rng(381)
    for n, m, k in ((3, 5, 7), (5, 3, 8), (1, 1, 1), (0, 2, 1), (4, 8, 0), (512, 384, 9)):
        for dtype in (np.float32, np.float64, int, bool, complex):
            for oa, ob in (("C", "C"), ("C", "F"), ("F", "C"), ("F", "F")):
                a = np.array(rng.normal(size=(n, k)), dtype=dtype, order=oa)
                b = np.array(rng.normal(size=(m, k)), dtype=dtype, order=ob)
                z = a @ b.T
                want = np.diag(z)
                for what, expected in (("diag", want), ("trace", np.trace(z)), ("offset", np.diag(z, 1)),
                                       ("sum", np.sum(z)), ("both", (want, np.trace(z.T))), ("full", (z, want))):
                    got = run(a, b, what)
                    if not isinstance(expected, tuple):
                        got, expected = (got,), (expected,)
                    for x, y in zip(got, expected):
                        assert x.shape == y.shape and x.dtype == y.dtype
                        np.testing.assert_allclose(x, y, atol=1e-11)
                    if what in ("diag", "both"):
                        assert not got[0].flags.writeable
                    if what == "full":
                        np.testing.assert_array_equal(got[0], z)
                        assert not np.shares_memory(*got)


def edges():
    a, b = np.eye(3), np.ones((4, 3))
    with XtX.design_fuse() as f:
        z = f.input(a) @ f.input(b).T
        d = np.diag(z)
        b[1, 1] = 15
        np.testing.assert_array_equal(f.compute(d), np.diag(a @ b.T))
        f.output(full=z)
    np.testing.assert_array_equal(f["full"], a @ b.T)
    with XtX.design_fuse() as f:
        z = f.input(a) @ f.input(b).T
        d = np.diag(z)
        b.resize((2, 3), refcheck=False)
        np.testing.assert_array_equal(f.compute(d), np.diag(a @ b.T))
    with np.errstate(all="raise", under="ignore"):
        b[1, 1] = np.inf
        with np.testing.assert_raises(FloatingPointError):
            run(a, b, "diag")
        with np.testing.assert_raises(ValueError):
            run(a, b.T, "diag")
    with np.errstate(under="raise"):
        with np.testing.assert_raises(FloatingPointError):
            run(a*1.e-200, a*1.e-200, "diag")


def report():
    for k in (3, 8, 16, 64, 512):
        for extra in (0., 1024.):
            a = np.ones((8, k))
            b = a.copy()
            b[:, 0], b[:, 2] = 1.e16, -1.e16
            b[:, -1] += extra
            print(sys.argv[1], k, extra, (a @ b.T)[0, 0], run(a, b, "diag")[0],
                  run(a, b, "trace"), sep=",")


if __name__ == "__main__":
    shapes()
    edges()
    report()
