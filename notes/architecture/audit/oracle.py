"""Generate independent exact binary-rational references for both bindings.

Run from the repository root with R_LIBS pointing at the build under test.
"""
from fractions import Fraction as F
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd
from formulaic import model_matrix
import XtX


def products(X, Z, u, w):
    return dict(g=X.T @ u, H=X.T @ (w[:, None] * X), B=X.T @ (w[:, None] * Z))


def finish(g):
    return dict(meat=g.T @ g)


def expected():
    # Fractions are constructed before any product or accumulation.
    i = np.arange(48)
    x = ((i * 19 % 31) - 15) / 7
    z = ((i * 13 % 29) - 11) / 9
    u = (i % 11 - 4) / 5
    w = (i % 7 - 3) / 3
    key = (i % 5).astype(int)
    X = np.column_stack([np.ones(len(i)), x, (i % 2)]).astype(float)
    Z = np.column_stack([np.ones(len(i)), z])
    b = np.array([.5, -.3, .9])
    V = np.array([[.2, -.1, .01], [-.1, .6, .08], [.01, .08, .8]])
    A, B, r, t, beta, cov = [np.vectorize(F)(a) for a in (X, Z, u, w, b, V)]
    scores = np.stack([A[key == k].T @ r[key == k] for k in sorted(set(key))])
    values = dict(pred=A @ beta, diag=((A @ cov) * A).sum(axis=1), g=A.T @ r,
                  H=A.T @ (t[:, None] * A), B=A.T @ (t[:, None] * B),
                  scores=scores, meat=scores.T @ scores)
    return (X, Z, u, w, key, b, V), {k: v.astype(float) for k, v in values.items()}


def check(got, ref):
    errors = []
    for k, v in got.items():
        assert np.shape(v) == ref[k].shape, k
        errors.append(np.max(abs(v-ref[k]) / (1 + abs(ref[k]))))
        if k == "H":
            np.testing.assert_array_equal(v, v.T)
    assert np.all(np.asarray(errors) < 2e-13), errors
    return max(errors)


def run(data, ref):
    X, Z, u, w, key, b, V = data
    df = pd.DataFrame(dict(x=X[:, 1], f=pd.Categorical(X[:, 2]), z=Z[:, 1]))
    A = model_matrix("~ x + f", df, materializer=XtX.FormulaicMaterializer)
    assert np.array_equal(np.asarray(A), X)
    plan = XtX.design_compile(products, designs=("X", "Z"), rows=("u", "w"), coefficients=None)
    # Exercise the conditioning of a full solve separately from error in G.
    near = np.column_stack((X, X[:, 1] + 1e-4 * Z[:, 1]))
    q, singular, vt = np.linalg.svd(near, full_matrices=False)
    ref_b = vt.T @ ((q.T @ u) / singular)
    ref_se = np.linalg.norm(vt.T / singular, axis=1) * np.linalg.norm(u - near @ ref_b) / np.sqrt(len(u) - 4)
    fit = plan.bind(dict(X=near, Z=Z))(u=u, w=np.ones(len(u)), outputs=("H", "g"))
    coef = np.linalg.solve(fit["H"], fit["g"])
    se = np.sqrt(np.diag(np.linalg.inv(fit["H"]))) * np.linalg.norm(u - near @ coef) / np.sqrt(len(u) - 4)
    gap = max(np.max(abs(a-b)/(1+abs(b))) for a, b in ((coef, ref_b), (se, ref_se)))
    print("Python near-collinear condition and scaled gap", singular[0]/singular[-1], gap)
    assert gap < 5e-6
    for a, label in [(XtX.from_array(X), "dense"), (A, "factor")]:
        for threads in [1, 4]:
            XtX.options(threads=threads)
            bound = dict(X=a, Z=Z)
            step = plan.bind(bound)
            got = step(u=u, w=w)
            got.update(pred=a @ b, diag=XtX.quadratic_diagonal(a, V))
            got["scores"] = plan.bind(bound, by=key)(u=u, w=w, outputs="g")["g"]
            got.update(plan.bind(bound, by=key, then=finish)(u=u, w=w))
            worst = check(got, ref)
            for names in [["g"], ["B"], ["H"], ["B", "H", "g"]]:
                one = step(u=u, w=w, outputs=names)
                worst = max(worst, check(one, ref))
                for k in names:
                    np.testing.assert_array_equal(one[k], step(u=u, w=w, outputs=names)[k])
            direct = products(a, XtX.from_array(Z), u, w)
            with XtX.design_fuse() as scope:
                scope.output(g=a.T @ u, H=a.T @ (w[:, None] * a))
            print("Python", label, threads, max(worst, check(direct, ref), check(dict(scope), ref)))


if __name__ == "__main__":
    XtX.options(threads=1)
    data, ref = expected()
    run(data, ref)
    with tempfile.TemporaryDirectory() as tmp:
        for name, v in {**dict(zip("XZuwkbV", data)), **ref}.items():
            np.savetxt(Path(tmp) / name, v, fmt="%.17g")
        subprocess.run(["Rscript", "--vanilla", Path(__file__).with_suffix(".R"), tmp], check=True)
