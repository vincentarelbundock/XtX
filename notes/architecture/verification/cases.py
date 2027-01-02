"""Python driver for oracle.py. Send unrounded binary64 outputs as hex."""
from pathlib import Path
import os
import sys

import numpy as np
from scipy.special import expit
import XtX

XtX.options(threads=int(os.environ["XTX_THREADS"]))
root = Path(sys.argv[1])


def emit(name, value):
    a = np.asarray(value)
    print(name, ",".join(map(str, a.shape)), " ".join(float(x).hex() for x in a.ravel(order="F")), sep="\t")


def products(X, Z, u, w):
    return dict(score=X.T @ u, gram=X.T @ (w[:, None] * X), rect=X.T @ (w[:, None] * Z))


def masked(X, eta, bad):
    p = expit(eta)
    q = expit(-eta)
    return dict(curvature=X.T @ (p*q), bounded=np.sum(expit(2*bad)), total=np.sum(bad))


plan = XtX.design_compile(products, designs=("X", "Z"), rows=("u", "w"), coefficients=None)


def prepared(name, X, Z, u, w, by=None):
    step = plan.bind(dict(X=X, Z=Z), by=by)
    full = step(u=u, w=w)
    keys = [] if by is None else ["keys"]
    if keys:
        np.testing.assert_array_equal(full["keys"], np.unique(by))
    names = ["score", "gram", "rect"]
    for outputs in (names, names[::-1], *([key] for key in names)):
        got = step(u=u, w=w, outputs=outputs)
        assert list(got) == keys + outputs
        for key in got:
            assert got[key].shape == full[key].shape and got[key].tobytes() == full[key].tobytes(), (name, key)
    for key in names:
        emit(name + "." + key, full[key])


def ordinary(name, X, Z, u, w, z, by):
    A = X[:, [2, 0, 2, 2]]
    V = np.zeros((5, 5))
    V[0, 2] = V[2, 0] = .25
    V[1, 2] = V[2, 1] = -.25
    V[2, 2] = 2.**-603
    out = products(X, Z, u, w)
    out.update(prediction=X @ np.array([2.**60, 2.**60, 1., -2.**60, -2.**60]),
               residual=X @ np.array([-1., -1., 1-2.**-27, 0., 0.]),
               selected=A @ np.array([2.**60, 1., 0., -2.**60]),
               quadratic=XtX.quadratic_diagonal(X, V), diagonal=XtX.gram_diagonal(X, weights=w),
               weighted=XtX.design_statistic(X, "sum", by=by, weights=w),
               scaled=XtX.design_statistic(X * w, "sum", by=by),
               twice=XtX.design_statistic((X * w) * z, "sum", by=by),
               selected_gram=A.crossprod(w[:, None] * A, by=by))
    for key, value in out.items():
        emit(name + "." + key, value)


for source in ("data", "spread"):
    key, f, x, z, u, w = np.fromfile(root / source, "<f8").reshape(-1, 6).T
    key, f = key.astype(int), f.astype(int) - 1
    F = np.eye(2)[f]
    dense = XtX.from_array(np.column_stack((F, x, F * x[:, None])))
    mapped = XtX.from_blocks([
        dict(names=["a", "b"], codes=f, positions=[0, 1]),
        dict(names=["x"], values=[x]),
        dict(names=["ax", "bx"], codes=f, positions=[0, 1], values=[x]),
    ], n=len(f))
    Z = XtX.from_array(np.column_stack((np.ones_like(x), z)))
    for label, X in (("dense", dense), ("mapped", mapped)):
        if source == "data":
            ordinary(label + ".ordinary", X, Z, u, w, z, key)
            prepared(label + ".prepared", X, Z, u, w)
            prepared(label + ".grouped", X, Z, u, w, key)
        else:
            prepared(label + ".spread", X, Z, u, w, key)

block = np.fromfile(root / "overflow", "<f8").reshape(-1, 5)
D = XtX.from_array(block[:, :-1])
emit("overflow", D.T @ block[:, -1])
emit("negative", D.T @ -block[:, -1])

left, right, weight = np.fromfile(root / "extreme", "<f8").reshape(-1, 3).T
A, B = XtX.from_array(np.diag(left)), XtX.from_array(np.diag(right))
emit("extreme_rect", A.T @ (weight[:, None] * B))
emit("extreme_gram", A.T @ (weight[:, None] * A))

eta = np.fromfile(root / "eta", "<f8")
step = XtX.design_prepare(masked, np.eye(len(eta)), coefficients=None, rows=("eta", "bad"))
good = step(eta=eta, bad=np.zeros_like(eta))
emit("curvature", good["curvature"])
for bad in (np.full_like(eta, np.finfo(float).max), np.full_like(eta, np.inf)):
    safe = step(eta=eta, bad=bad, outputs="curvature")
    np.testing.assert_array_equal(safe["curvature"], good["curvature"])
    for outputs in ("bounded", "total", ("curvature", "bounded"), ("total", "curvature")):
        try:
            step(eta=eta, bad=bad, outputs=outputs)
        except ValueError:
            continue
        raise AssertionError(f"Accepted invalid active arithmetic in {outputs}")
    np.testing.assert_array_equal(step(eta=eta, bad=np.zeros_like(eta))["curvature"], good["curvature"])
