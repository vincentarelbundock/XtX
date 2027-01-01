"""A shared level need not occupy the same column in two terms."""

import numpy as np
from numpy.testing import assert_array_equal

import XtX


def _products(X, Z, w):
    return dict(gram=X.T @ (w[:, None] * X), mixed=X.T @ (w[:, None] * Z),
                reverse=Z.T @ (w[:, None] * X), other=Z.T @ (w[:, None] * Z))


def test_mixed_support_across_layout_reuse():
    old = XtX.options(threads=1)
    try:
        plan = XtX.design_compile(_products, designs=("X", "Z"), coefficients=None, rows="w")
        # Keep level 3 in the domain, but absent. All other pairs occur
        # equally often, so counts cannot distinguish the two partitions.
        active = np.delete(np.arange(8), 3)
        n = 13 * len(active)**2
        i = 17 * np.arange(n) % n
        f, h = active[i % 7], active[(i // 7) % 7]
        x, z, w = i % 9 - 4., i % 11 - 5., (i % 17 - 8.) / 8
        g, shuffled = [XtX.design_groups(x[:, None], v, levels={"id": np.arange(8)}) for v in (f, h)]
        eye = np.eye(8)
        names = [f"b{j}" for j in range(1, 8)]
        for E in (eye, eye - np.roll(eye, 1, axis=1)):
            # The intercept borrows the omitted level of the first term.
            # Its slope still drops that level, unlike the full table.
            X = XtX.from_blocks([
                dict(names=["one"]), dict(names=names, codes=g, positions=range(1, 8)),
                dict(names=[f"e{j}" for j in range(8)], codes=g, encoding=E, values=[x]),
                dict(names=["x:" + s for s in names], codes=g, positions=range(1, 8), values=[x]),
            ], n=n)
            assert n >= 8 * X.p
            F = eye[f, 1:]
            A = np.column_stack((np.ones(n), F, x[:, None] * E[f], x[:, None] * F))
            for order in (np.arange(1, 8), np.arange(7, 0, -1)):
                for partition, ids in ((g, f), (shuffled, h), (g, f)):
                    Z = XtX.from_blocks([
                        dict(names=["z"], values=[z]),
                        dict(names=names, codes=partition, encoding=eye[:, order]),
                        dict(names=["z:" + s for s in names], codes=partition, encoding=eye[:, order], values=[z]),
                    ], n=n)
                    # Explicit equality tests are independent of the encoding decoder.
                    H = (ids[:, None] == order).astype(float)
                    B = np.column_stack((z, H, z[:, None] * H))
                    ref = _products(A, B, w)  # All intermediate dyadic values are exact.
                    ordinary = _products(X, Z, w)
                    step = plan.bind({"X": X, "Z": Z})
                    full = step(w=w)
                    for name, expected in ref.items():
                        assert_array_equal(ordinary[name], expected)
                        assert_array_equal(full[name], expected)
                        only = step(w=w, outputs=name)[name]
                        assert_array_equal(only.view(np.uint64), full[name].view(np.uint64))
    finally:
        XtX.options(**old)
