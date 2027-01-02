"""Grouping can fix an encoded axis only for the same membership."""

import numpy as np
from numpy.testing import assert_array_equal
import pytest

import XtX


@pytest.fixture(autouse=True)
def _one_thread():
    previous = XtX.options(threads=1)
    try:
        yield
    finally:
        XtX.options(**previous)


def _products(X, Z, w):
    return dict(gram=X.T @ (w[:, None] * X), mixed=X.T @ (w[:, None] * Z),
                reverse=Z.T @ (w[:, None] * X), other=Z.T @ (w[:, None] * Z),
                sx=X.T @ w, sz=Z.T @ w)


def test_rebind_grouped_blocks_with_different_memberships():
    plan = XtX.design_compile(_products, designs=("X", "Z"), coefficients=None, rows="w")
    keys = np.array([30, -4, 90, 3, 81, 12, 19, 40, -1, 20])
    k = len(keys)
    positions = list(range(1, k))
    for empty in (5, 0):
        # Every pair of observed groups occurs once. The keys, counts and
        # empty level agree, including when the reference level is absent.
        active = np.delete(np.arange(k), empty)
        m = len(active)
        n = m * m
        i = (17 * np.arange(n) + 4) % n
        gi, hi = active[i % m], active[i // m]
        x = (i % 17) - 8.
        z = x * np.array([2., -0.5, 1.5, -1.])[i % 4]
        w = ((7 * i + 1) % 19 - 9) / 8.

        def group(ids, domain=keys):
            return XtX.design_groups(x[:, None], {"key": keys[ids]}, levels={"key": domain})

        g, h = group(gi), group(hi)
        F, H = np.eye(k)[gi, 1:], np.eye(k)[hi, 1:]
        X = XtX.from_blocks([
            dict(names=["one"]), dict(names=["x"], values=[x]),
            dict(names=[f"g{j}" for j in positions], codes=g, positions=positions),
            dict(names=[f"gx{j}" for j in positions], codes=g, positions=positions, values=[x]),
            dict(names=[f"hx{j}" for j in positions], codes=h, positions=positions, values=[x]),
        ], n=n)
        A = np.column_stack((np.ones(n), x, F, x[:, None] * F, x[:, None] * H))

        # A reversed full encoding shares g with the treatment slope.
        # A signed contrast also exercises the general reader.
        perm = np.eye(k)[:, ::-1].copy()
        contrast = perm.copy()
        contrast[0] = -1.
        for E in (perm, contrast):
            Z = XtX.from_blocks([
                dict(names=[f"e{j}" for j in range(k)], codes=g, encoding=E),
                dict(names=[f"gz{j}" for j in positions], codes=g, positions=positions, values=[z]),
                dict(names=[f"h{j}" for j in positions], codes=h, positions=positions),
            ], n=n)
            B = np.column_stack((E[gi], z[:, None] * F, H))
            owner = XtX.design_own({"X": X, "Z": Z})
            # Each bind fixes one partition and leaves the other free.
            for by, ids in ((g, gi), (h, hi), (g, gi)):
                step = plan.bind(owner, by=by)
                for outputs in (("mixed",), ("sz", "gram", "sx"), None):
                    v = w if outputs is None else -2 * w
                    got = step(w=v, outputs=outputs)
                    parts = [_products(A, B, v * (ids == j)) for j in range(k)]
                    selected = outputs or tuple(parts[0])
                    assert list(got) == ["keys", *selected]
                    assert_array_equal(got["keys"], keys)
                    for name in selected:
                        assert_array_equal(got[name], np.stack([part[name] for part in parts]))

            # Selected batches omit other groups, retain the empty group
            # and preserve column repetitions and both requested orders.
            left = [A.shape[1] - 1, 0, A.shape[1] - 1, 1]
            right = [k + 4, 1, 0, B.shape[1] - 1, k - 1]
            keep = [k - 1, empty, 1]
            sub = X[:, left].crossprod(w[:, None] * Z[:, right], by=g, groups=keep)
            ref = [A[:, left].T @ ((w * (gi == j))[:, None] * B[:, right]) for j in keep]
            assert_array_equal(sub, np.stack(ref))

        # An omitted observed key is different from a declared empty group.
        with pytest.raises(ValueError, match="without a group"):
            plan.bind(owner, by=group(gi, np.delete(keys, 1)))
