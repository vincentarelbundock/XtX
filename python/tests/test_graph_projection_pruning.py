"""Only a few columns of a mixed design contribute to each projected Gram."""

import numpy as np
import pandas as pd
import pytest

import XtX
from _frames import design_matrix


@pytest.mark.parametrize("workers", [1, 4])
def test_projected_numeric_offsets(workers):
    rng = np.random.default_rng(419)
    n = 16387
    unused = {f"u{i}": rng.normal(size=n) for i in range(32)}
    frame = pd.DataFrame(dict(**unused, x=rng.normal(size=n), z=rng.normal(size=n),
                              f=pd.Categorical(np.arange(n) % 7), b=pd.Categorical(np.arange(n) % 2)))
    m = rng.normal(size=(n, 3))
    d = design_matrix("~ " + " + ".join(unused) + " + m + x*f + z*b", frame, context={"m": m})
    x = np.asarray(d)
    names = d.model_spec.column_names
    ref = x.T @ x
    old = XtX.options()["threads"]
    try:
        XtX.options(threads=workers)
        # Keep one late numeric column, then mix generated columns, a slope
        # and nonconsecutive columns of the matrix-valued term.
        for pairs in [
            [("m[2]", "m[2]")],
            [("Intercept", "m[2]"), ("m[2]", "m[0]"), ("m[0]", "m[2]"),
             ("b[T.1]", "m[2]"), ("z:b[T.1]", "x:f[T.6]"), ("x:f[T.6]", "m[0]")],
        ]:
            i, j = np.array([[names.index(a), names.index(b)] for a, b in pairs]).T
            with XtX.design_fuse() as out:
                g = d.T @ d
                result = (g[i, j], g.T[j, i])
                assert out._plan(out._state(result))[1][0][0] == "selection"
                got = out.compute(result)
            for value in got:
                np.testing.assert_allclose(value, ref[i, j], atol=1e-9)

        w = rng.uniform(-1, 1, n)
        with XtX.design_fuse() as out:
            weighted = out.compute(d.crossprod(weights=w))
        np.testing.assert_allclose(weighted, x.T @ (w[:, None] * x), atol=1e-9)

        short = design_matrix("~ m + z*b", frame.iloc[:17], context={"m": m[:17]})
        a = np.asarray(short)
        with XtX.design_fuse() as out:
            np.testing.assert_allclose(out.compute(short.T @ short), a.T @ a, atol=1e-12)
    finally:
        XtX.options(threads=old)
