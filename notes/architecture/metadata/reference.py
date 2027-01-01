"""Independent checks for matrix metadata. See REFERENCES.md."""

import os
from fractions import Fraction

WORKERS = int(os.environ.get("XTX_THREADS", "1"))
if WORKERS not in (1, 4):
    raise ValueError("XTX_THREADS must be 1 or 4")
for setting in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[setting] = str(WORKERS)

import duckdb
import numpy as np
import pandas as pd
from formulaic import model_matrix
from numpy.testing import assert_array_equal as same

import XtX

XtX.options(threads=WORKERS)

# The R script uses these same 27 permuted triples. Every intermediate
# product of these dyadic values in the dense reference fits in binary64.
i = (7 * np.arange(27) + 5) % 27
f, h = i % 3, (i // 3) % 3
x = 2048. + i - 13
cluster = np.array([-4, 9, 2])[i // 9]
w = ((5 * i + 4) % 11 - 5) / 8
y = np.array([-3, 4, 8])[f] + np.array([1, -2, 7])[f] * (x - 2048)
labels = np.array(list("ABC"))
frame = pd.DataFrame(dict(case_id=i, x=x, f=labels[f], h=labels[h], cluster=cluster, w=w, one=1., y=y))
treatment = np.array([[0., 0.], [1., 0.], [0., 1.]])
effect = np.array([[1., 0.], [0., 1.], [-1., -1.]])
B = np.eye(3)[h]
names = ["Intercept", "x", "f[T.B]", "f[T.C]", "x:f[T.B]", "x:f[T.C]"]
other = ["h[A]", "h[B]", "h[C]"]


def moments(X, Z, w):
    return dict(gram=X.T @ (w[:, None] * X), mixed=X.T @ (w[:, None] * Z), sx=X.T @ w, sz=Z.T @ w)


def finish(sx, sz):
    return dict(meat=sx.T @ sz)


plan = XtX.design_compile(moments, designs=("X", "Z"), coefficients=None, rows="w")


def check(X, Z, A, label, mode, *, remote=False):
    print("Checking", label, flush=True)
    designs = dict(X=X, Z=Z)
    weight = "w" if remote else w
    scale = X.column("w") if remote else w[:, None]
    ref = A.T @ (w[:, None] * A)
    mixed = A.T @ (w[:, None] * B)
    same(X.T @ (scale * X), ref)
    step = plan.bind(designs)
    full = step(w=weight)
    same(full["gram"], ref)
    same(full["mixed"], mixed)
    same(step(w=weight, outputs="mixed")["mixed"], full["mixed"])

    if remote:
        # Recover individual rows by key without assuming a SQL scan order.
        rows = plan.bind(designs, by="case_id")(w="one", outputs=("sx", "sz"))
        same(rows["keys"], np.arange(27))
        same(rows["sx"], A[np.argsort(i)])
        same(rows["sz"], B[np.argsort(i)])
        by, keys = "cluster", np.unique(cluster)
    else:
        same(np.asarray(X), A)
        same(np.asarray(Z), B)
        k, l = [5, 0, 2, 5], [1, 0]
        same(X[:, k].T @ (scale * Z[:, l]), mixed[np.ix_(k, l)])
        keys = np.array([*dict.fromkeys(cluster), 17])
        by = XtX.design_groups(X, dict(cluster=cluster), levels=dict(cluster=keys))
    G = (cluster[:, None] == keys).astype(float)
    sx, sz = G.T @ (w[:, None] * A), G.T @ (w[:, None] * B)
    grouped = plan.bind(designs, by=by)(w=weight)
    same(grouped["keys"], keys)
    same(grouped["sx"], sx)
    same(grouped["sz"], sz)
    for j, mask in enumerate(G.T):
        weights = (w * mask)[:, None]
        same(grouped["gram"][j], A.T @ (weights * A))
        same(grouped["mixed"][j], A.T @ (weights * B))
    meat = plan.bind(designs, by=by, then=finish)(w=weight)["meat"]
    same(meat, sx.T @ sz)
    if not remote:
        same(by @ sx, G @ sx)
        same(by.T @ A, G.T @ A)

    if mode == "treatment":
        same(X.columns, names)
    same(Z.columns, other)
    beta = np.array({
        "treatment": [-2051., 1., 6151., -12277., -3., 6.],
        "sum": [-4093., 2., 2042., 8193., -1., -4.],
        "mixed": [-2051., 2., 6151., -12277., -1., -4.],
    }[mode])
    same(A @ beta, y)
    if not remote:
        same(X @ beta, y)
    fit = XtX.qr(X)
    got = fit.coef("y" if remote else y)
    same(fit.rank, 6)
    np.testing.assert_allclose(got, beta, rtol=np.sqrt(np.finfo(float).eps), atol=0)


def formula(spec, data):
    return model_matrix(spec, data, materializer=XtX.FormulaicMaterializer)


def run(con):
    con.register("data_frame", frame)
    # The remote formula parser accepts C(column) without a contrast.
    # Express the sum basis as two numeric columns in the source table.
    con.execute("""
        CREATE TABLE observations AS SELECT *,
            CASE f WHEN 'A' THEN 1 WHEN 'B' THEN 0 ELSE -1 END AS ea,
            CASE f WHEN 'B' THEN 1 WHEN 'A' THEN 0 ELSE -1 END AS eb
        FROM data_frame
    """)
    relation = con.table("observations")
    direct = XtX.from_blocks([dict(names=other, codes=h)], n=len(i))
    local = formula("~ 0 + h", frame)
    sql = formula("~ 0 + h", relation)
    for mode in ("treatment", "sum", "mixed"):
        is_treatment = mode == "treatment"
        main = effect if mode == "sum" else treatment
        slope = treatment if is_treatment else effect
        A = np.column_stack((np.ones(len(i)), x, main[f], x[:, None] * slope[f]))
        indicator = dict(encoding=effect) if mode == "sum" else dict(positions=[1, 2])
        interaction = dict(positions=[1, 2]) if is_treatment else dict(encoding=effect)
        X = XtX.from_blocks([
            dict(names=names[:1]), dict(names=names[1:2], values=[x]),
            dict(names=names[2:4], codes=f, **indicator),
            dict(names=names[4:], codes=f, values=[x], **interaction),
        ], n=len(i))
        check(X, direct, A, "blocks " + mode, mode=mode)
        # Leave C absent, change row order and repeat one observation.
        take = np.r_[np.flatnonzero(f != 2)[::-1], np.flatnonzero(f == 0)[0]]
        got = plan.bind(dict(X=X[take], Z=direct[take]))(w=w[take], outputs="mixed")
        same(got["mixed"], A[take].T @ (w[take, None] * B[take]))
        if mode == "mixed":
            check(XtX.from_array(A, names=names), XtX.from_array(B, names=other), A, "dense mixed", mode)
            continue
        spec = "~ x * f" if is_treatment else "~ x * C(f, contr.sum)"
        L = formula(spec, frame)
        R = formula(spec if is_treatment else "~ x + ea + eb + x:ea + x:eb", relation)
        same(R.columns, L.columns if is_treatment else ["Intercept", "x", "ea", "eb", "x:ea", "x:eb"])
        check(L, local, A, "formula " + mode, mode=mode)
        check(R, sql, A, "DuckDB " + mode, remote=True, mode=mode)


def check_range(power):
    a = 2.**power
    codes = np.tile([0, 1], 3)
    weights = np.array([1., 1., 1/a, -.5/a, -1., -1.])
    values = np.array([a, a, 1/a, 1/a, a, a])
    X = XtX.from_blocks([dict(names=["a", "b"], codes=codes, values=[values])], n=6)
    Z = XtX.from_array(np.full((6, 1), a))
    # Exact products first. The outer terms overflow in binary64 at
    # power 620, and multiplying the middle weight and value loses both.
    products = [Fraction(u) * Fraction(v) * Fraction(a) for u, v in zip(weights, values)]
    want = np.array([[float(sum(products[k::2]))] for k in (0, 1)])
    same(want, [[1/a], [-.5/a]])
    same(X.T @ (weights[:, None] * Z), want)
    same((weights[:, None] * X).T @ Z, want)
    batch = X[:, [1, 0, 1]].crossprod(weights[:, None] * Z, by=codes, groups=[1, 0])
    same(batch[:, :, 0], np.diag(want[:, 0])[::-1, [1, 0, 1]])
    if power == 80:
        got = plan.bind(dict(X=X, Z=Z))(w=weights, outputs="mixed")
        same(got["mixed"], want)


if __name__ == "__main__":
    with duckdb.connect(config={"threads": WORKERS}) as connection:
        run(connection)
    for exponent in (80, 620):
        check_range(exponent)
    print(f"Metadata references passed in Python with {WORKERS} XtX thread(s).")
