"""Compact Gram operators with fewer observed cells than possible factor pairs."""

import pickle

import numpy as np
import pandas as pd
from _frames import design_matrix

import XtX


def test_operator_grid():
    old = XtX.options(threads=1)
    try:
        def check(n, shift=0):
            # Ten shuffled pairs in a 6 x 8 domain. Each factor skips level 2
            # (zero based). The reference for f is b, not a.
            i = np.arange(n)
            j = (7 * i + i // 10 + shift) % 10
            f = np.array([4, 1, 0, 3, 5, 4, 0, 1, 5, 3])[j]
            g = np.array([5, 0, 6, 3, 4, 7, 0, 5, 1, 1])[j]
            x = (i % 11 - 5.) / 4
            data = pd.DataFrame(dict(x=x, f=pd.Categorical.from_codes(f, list("abcdef")),
                                    g=pd.Categorical.from_codes(g, list("ijklmnop"))))
            D = design_matrix("~ x + C(f, contr.treatment('b')) + g", data)
            M = np.column_stack((np.ones(n), x, f[:, None] == [0, 2, 3, 4, 5],
                                 g[:, None] == np.arange(1, 8)))
            # More responses than numeric basis columns exercises direct scatter.
            y = (i[:, None] * np.arange(1, 6) % 13 - 6.) / 8
            v = (np.arange(1, 2 * M.shape[1] + 1) % 7 - 3.).reshape(-1, 2, order="F")
            w = (i % 7 + 1.) / 8
            first = XtX.gram_operator(D, weights=w, ridge=1., rhs=y)
            second = XtX.gram_operator(D, weights=w - .5, ridge=1., rhs=y)
            saved = pickle.dumps(first)
            for op, weights in ((first, w), (second, w - .5), (pickle.loads(saved), w)):
                H = M.T @ (weights[:, None] * M) + np.eye(M.shape[1])
                assert op.compact and op.cells == 10
                np.testing.assert_array_equal(op.diagonal, H.diagonal())
                np.testing.assert_array_equal(op.transpose, M.T @ y)
                np.testing.assert_array_equal(op.mult(v), H @ v)
            return len(saved)

        check(40)  # The domain exceeds the row count.
        small = check(160)
        check(160, shift=3)  # New row membership with the same levels and dimensions.
        # Repeating a small grid must cost less than one extra int32 per row.
        assert check(3200) - small < (3200 - 160) * np.dtype(np.int32).itemsize
    finally:
        XtX.options(**old)
