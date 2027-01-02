"""Tiny comparison of grouped dense Grams against exact integer references."""

import numpy as np
import XtX


def check():
    n = 1031
    keys = np.arange(n) % 3
    keys[-1] = 3  # one singleton and level 4 remains empty
    a = np.random.default_rng(42).integers(-4, 5, size=(n, 12))
    x = XtX.from_array(np.asfortranarray(a, dtype=float))
    by = XtX.design_groups(x, keys, levels={"key": list(range(5))})
    for w in (None, np.arange(n) % 7 - 3):
        weights = np.ones(n, dtype=int) if w is None else w
        ref = []
        for g in range(5):
            rows = keys == g
            ref.append(a[rows].T @ (weights[rows, None] * a[rows]))
        actual = x.crossprod(by=by, weights=None if w is None else w.astype(float))
        np.testing.assert_array_equal(actual, ref)

    # Group 0 cancels across non-contiguous rows. Only group 1 sees NaN.
    weights = np.ones(n)
    weights[1] = np.nan
    cols = np.ones((n, 2))
    h = 2.**-27
    cols[keys == 0] = 0
    cols[0] = [1 + h, 1 - h]
    cols[3] = [-1, 1]
    d = XtX.from_array(cols)
    result = d.crossprod(by=keys, weights=weights)
    assert result[0, 0, 1] == -h*h
    assert np.isnan(result[1]).all()
    np.testing.assert_array_equal(result[3], np.ones((2, 2)))
    selected = d.crossprod(by=keys, groups=[3, 0], weights=weights)
    np.testing.assert_array_equal(selected, result[[3, 0]])


if __name__ == "__main__":
    for threads in (1, 4):
        old = XtX.options(threads=threads)
        try:
            check()
        finally:
            XtX.options(**old)
    print("Grouped Gram checks passed")
