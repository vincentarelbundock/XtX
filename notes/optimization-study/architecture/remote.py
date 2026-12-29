"""From the repository root, run python/.venv/bin/python notes/optimization-study/architecture/remote.py."""

import duckdb
from formulaic import model_matrix
import numpy as np

import XtX
from XtX._numpy import unwrap


def count(label, fn):
    start = len(D._log)
    result = fn()
    print(label, len(D._log) - start)
    return result


three = ["xtx", "xty", "yty"]
six = three + ["xtwx", "xtwy", "ytwy"]


def products(X, y, w):
    return XtX.design_products(X, y=y, w=w, outputs=six)


def graph(X, y, w):
    with XtX.design_fuse() as out:
        out.output(xtx=X.crossprod(), xty=X.T @ y, yty=(y * y).sum(),
                   xtwx=X.crossprod(weights=w), xtwy=X.T @ (w * y), ytwy=(w * y * y).sum())
    return out


with duckdb.connect() as con:
    con.execute("""CREATE TABLE d AS SELECT i::DOUBLE x, sin(i) y, (i%4+1)::DOUBLE w,
                   (i%3+1)::DOUBLE s FROM range(1000) t(i)""")
    D = unwrap(model_matrix("~ x", con, materializer=XtX.FormulaicMaterializer, materializer_params={"table": "d"}))
    y, w, s = (D.column(k) for k in ("y", "w", "s"))
    D.crossprod()  # Exclude first-use metadata.
    for X in (D, s * D):
        print("D" if X is D else "s * D")
        count("three products", lambda: XtX.design_products(X, y=y, outputs=three))
        count("diagonal and X'y", lambda: XtX.design_products(X, y=y, outputs=["diag_xtx", "xty"]))
        count("lazy columns", lambda: XtX.design_products(X, b=np.ones(2), V=np.eye(2), outputs=["xb", "eta", "diag_xvxt"]))
        ref = count("six products", lambda: products(X, y, w))
        direct = count("six graph", lambda: graph(X, y, w))
        batches = count("six streamed", lambda: XtX.design_reduce(X, products, y=y, w=w))
        for result in (direct, batches):
            for k in six:
                np.testing.assert_allclose(result[k], ref[k])
