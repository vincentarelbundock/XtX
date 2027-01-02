"""Metadata acceptance 7. Run with the built package on PYTHONPATH.

ulimit -c 0; python notes/architecture/metadata/partition_check.py

tracemalloc covers Python and NumPy buffers, not the native malloc arena.
The probes below witness the exact membership buffer at the shared
row reducer. Run partition_check.R alongside this script to observe
scratch allocations through the R host.
"""

import os
import tracemalloc
from unittest.mock import patch

threads = int(os.environ.get("XTX_THREADS", "1"))
if threads not in (1, 4):
    raise ValueError("XTX_THREADS must be 1 or 4")
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = str(threads)

import numpy as np
import pandas as pd
from formulaic import model_matrix
from numpy.testing import assert_array_equal as same

import XtX
from XtX import _core, _groups

XtX.options(threads=threads)


def scores(X, Z, M, u):
    return dict(sx=X.T @ u, sz=Z.T @ u, sm=M.T @ u)


def fixture(n):
    i = np.arange(1, n + 1)
    data = pd.DataFrame(dict(x=(i % 11 - 5).astype(float), f=np.array(list("ABC"))[i % 3]),
                        index=pd.Index(i + 10, name="case"))

    # Gather in reverse order, leaving one row out.
    take = np.arange(n - 1, 0, -1)

    def design(formula):
        raw = model_matrix(formula, data, materializer=XtX.FormulaicMaterializer)
        return XtX.from_array(raw)[take]

    X, Z = design("~ x * f"), design("~ 0 + f")
    x = data.x.to_numpy()[take]
    B = np.eye(3)[i[take] % 3]
    A = np.column_stack((np.ones(len(x)), x, B[:, 1:], x[:, None] * B[:, 1:]))
    M = np.asfortranarray(np.column_stack((x, -x)))
    key = np.array([9, 2, 7])[(i[take] // 3) % 3]
    keys = np.array([*dict.fromkeys(key), 11])  # first occurrence, then a declared empty group
    g = XtX.design_groups(X, dict(key=key), levels=dict(key=keys))
    G = (key[:, None] == keys).astype(float)
    return dict(X=X, Z=Z, M=M), dict(X=A, Z=B, M=M), g, G, keys


def peak(fn):
    tracemalloc.start()
    try:
        return fn(), tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def reject(fn):
    try:
        fn()
    except ValueError as exc:
        if "row" in str(exc):
            return
        raise
    raise AssertionError("Accepted incompatible row orders")


def unexpected(*args, **kwargs):
    raise AssertionError("Recoded or rescanned rows while binding the same owned inputs")


def named_score(X, u):
    return dict(s=X.T @ u)


def named_keys():
    """Compare the named factor to its native one-based membership as a control."""
    domain = np.array(["c", "a", "b"])
    f = np.array(list("bcabac"))
    x = np.array([3., -1., 4., 0., 7., 2.])
    data = pd.DataFrame(dict(x=x, f=pd.Categorical(f, categories=domain),
                             h=pd.Categorical(f[::-1], categories=domain)))
    X = XtX.from_array(model_matrix("~ x * f", data, materializer=XtX.FormulaicMaterializer))
    A = np.column_stack((np.ones(len(x)), x, f == "a", f == "b", x * (f == "a"), x * (f == "b")))
    plan = XtX.design_compile(named_score, coefficients=None, rows="u")
    g0 = XtX.design_groups(X, "f")
    selections = dict(original=np.arange(6), reordered=[2, 0, 1, 5, 3, 4], absent=[3, 5, 0, 1])
    for case, take in selections.items():
        D = X if case == "original" else X[take]
        if case == "reordered":
            reject(lambda: plan.bind(D, by=g0))
        ids = f[take]
        main, slope = [c for t in D._structure.terms for c in t.components if c.kind == "f"]
        native = main.codes
        assert np.shares_memory(native, slope.codes)
        same(native, (ids[:, None] == domain).argmax(axis=1) + 1)
        same(np.asarray(D), A[take])
        # An already immutable one-based input can survive coding unchanged.
        # Losing the interior level forces the surviving level 3 to become 2.
        control = XtX.design_groups(D, native)
        same(control.levels["key"], np.unique(native))
        assert np.shares_memory(control.codes, native) == (case != "absent")
        # A second source column has the same domain but a different membership.
        if case == "original":
            other = XtX.design_groups(D, "h")
            assert not np.shares_memory(other._sum_codes(), native)
            same(other.T @ D, (f[::-1, None] == domain).T @ A)
        for order in ("named", "first"):
            keys = domain[np.isin(domain, ids)] if order == "named" else np.array([*dict.fromkeys(ids), "empty"])
            levels = None if order == "named" else dict(f=keys)
            g = XtX.design_groups(D, "f", levels=levels)
            shared = np.shares_memory(g._sum_codes(), native)
            print("Python formula", case, order, "shares membership", shared)
            if order == "first" or case == "absent":
                assert not shared
            G = (ids[:, None] == keys).astype(float)
            same(g.levels["f"], keys)
            same(g.codes, G.argmax(axis=1) + 1)
            same(g.counts, G.sum(axis=0))
            same(g.T @ D, G.T @ A[take])
            got = plan.bind(D, by=g)(u=x[take])
            same(got["keys"], keys)
            same(got["s"], G.T @ (A[take] * x[take, None]))
            same(g @ got["s"], G @ got["s"])


def checked_values():
    # Group 1 loses a unit in input order. In group 2 the row product
    # (1+d)*(1-d) must round to 1 before it enters the checked sum.
    d = 2.**-27
    X = XtX.from_array(np.array([[2.**60, 1., 1.], [1., 2., 1.], [-2.**60, 3., 1.],
                                [1. + d, np.inf, 1.], [-1., 4., 1.]]))
    g = XtX.design_groups(X, dict(key=[1, 1, 1, 2, 2]), levels=dict(key=[2, 3, 1]))
    S = X[:, [0, 1, 0]]
    ref = np.array([[d, np.inf, d], [0., 0., 0.], [1., 6., 1.]])
    same(XtX.design_statistic(S, "sum", by=g).values, ref)
    same(g.T @ S, ref)
    with np.errstate(invalid="ignore"):
        same(XtX.design_statistic(S, "mean", by=g).values, ref / np.array([[2], [0], [3]]))
    ref[0, [0, 2]] = 0
    same(XtX.design_statistic(S * np.array([1., 1., 1., 1. - d, 1.]), "sum", by=g).values, ref)


def selected():
    """Reject a parent-width NumPy output even if it is immediately sliced."""
    n, G, p = 8192, 4096, 512
    i = np.arange(n)
    f = (i + 3 * (i // G)) % p
    key = i % G
    X = XtX.from_blocks([dict(names=[f"f{j}" for j in range(p)], codes=f)], n=n)
    g = XtX.design_groups(X, key)
    cols = [p - 1, 1, p - 1]
    ref = np.zeros((G, len(cols)))
    np.add.at(ref, key, f[:, None] == cols)
    for op, fn in (("sum", lambda: XtX.design_statistic(X[:, cols], "sum", by=g).values),
                   ("indicator", lambda: g.T @ X[:, cols])):
        result, size = peak(fn)
        print("selected", op, "peak traced bytes", size, "parent result requires", 8 * G * p)
        assert size < 8 * G * p
        same(result, ref)


def audit():
    if not __debug__:
        raise RuntimeError("Run without -O so the audit assertions are active.")
    checked_values()
    selected()
    plan = XtX.design_compile(scores, designs=("X", "Z", "M"), coefficients=None, rows="u")
    warm, _, small, _, _ = fixture(31)
    for D in warm.values():
        XtX.design_statistic(D, "sum", by=small)
        _ = small.T @ D
    plan.bind(XtX.design_own(warm), by=small)

    inputs, expected, g, G, keys = fixture(2**18 + 1)
    n = len(G)
    limit = n * np.dtype(np.int32).itemsize
    assert peak(lambda: np.empty(n, dtype=np.int32))[1] >= limit, "NumPy buffers were not traced"
    observed = []

    def track(kernel):
        def checked(*args):
            assert any(isinstance(a, np.ndarray) and np.shares_memory(a, g._codes) for a in args)
            result = kernel(*args)
            assert result is not None, "The selected layout declined this ordinary grouping"
            observed.append(kernel.__name__)
            return result
        return checked

    with (patch.object(_core, "tile_expr", track(_core.tile_expr)),
          patch.object(_core, "key_groups", unexpected)):
        for name, D in inputs.items():
            ref = G.T @ expected[name]
            for op, fn in (("sum", lambda: XtX.design_statistic(D, "sum", by=g)),
                           ("indicator", lambda: g.T @ D)):
                count = len(observed)
                result, size = peak(fn)
                print(name, op, "peak traced bytes", size, "one int32 row list", limit)
                assert size < limit and len(observed) == count + 1
                if op == "sum":
                    same(result.index, keys)
                same(np.asarray(result), ref)
                same(g @ result, G @ ref)
        same(g.counts, G.sum(axis=0))
        print("Observed ordinary kernels", observed)

        owned = XtX.design_own(inputs)
        with patch.object(_groups, "_check_order", wraps=_groups._check_order) as checks:
            first = plan.bind(owned, by=g)
            assert checks.call_count > 0, "First binding skipped row alignment"
        # A positional sum must not evict the last owned alignment.
        same(g.T @ inputs["M"], G.T @ inputs["M"])
        with (patch.object(_groups, "_check_order", unexpected),
              patch.object(pd.Index, "equals", unexpected),
              patch.object(np, "array_equal", unexpected)):
            again, size = peak(lambda: plan.bind(owned, by=g))
            plan.bind(owned, by=g)
            assert size < limit
        print("Rebinding peak traced bytes", size, "with no row comparisons")

    with patch.object(_core, "tile_expr", track(_core.tile_expr)):
        for step in (first, again):
            result = step(u=np.ones(n))
            same(result["keys"], keys)
            for k, mat in expected.items():
                same(result["s" + k.lower()], G.T @ mat)

    # A known selection and a live pandas index are evidence. A plain
    # matrix lacking labels is positional. Never cache a live index check.
    bad = dict(inputs, X=inputs["X"][::-1])
    reject(lambda: g.T @ bad["X"])
    reject(lambda: plan.bind(XtX.design_own(bad), by=g))
    labeled = XtX.from_array(pd.DataFrame(inputs["M"], index=inputs["X"].index))
    same(g.T @ labeled, G.T @ inputs["M"])
    labeled.index = labeled.index[::-1]
    reject(lambda: g.T @ labeled)
    reject(lambda: plan.bind(dict(inputs, M=labeled), by=g))
    print("PASS. Checked grouping order, empty groups, broadcasts, indexed selections and binding.")


if __name__ == "__main__":
    named_keys()
    audit()
