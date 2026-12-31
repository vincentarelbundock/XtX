"""End-to-end checks on a small deterministic fixture. Run from the worktree root."""
import duckdb
import numpy as np
import pandas as pd
from formulaic import model_matrix
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm

import XtX

XtX.options(threads=1)


def moments(X, y):
    return dict(G=X.T @ X, r=X.T @ y)


def scores(X, y, b):
    e = y - X @ b
    return dict(score=X.T @ e, meat=X.T @ ((e * e)[:, None] * X))


def meat(score):
    return dict(V=score.T @ score)


def logistic(X, y, b):
    eta = X @ b
    p = expit(eta)
    w = p * expit(-eta)
    return dict(loss=np.sum(np.log1p(np.exp(eta)) - y * eta),
                g=X.T @ (p - y), H=X.T @ (w[:, None] * X))


def poisson(X, y, b):
    eta = X @ b
    mu = np.exp(eta)
    return dict(loss=np.sum(mu - y * eta), g=X.T @ (mu - y), H=X.T @ (mu[:, None] * X))


def gaussian(X, Z, b, a, y):
    log_sd = Z @ a
    e = y - X @ b
    w = np.exp(-2 * log_sd)
    u = w * e
    q = u * e
    return dict(loss=np.sum(log_sd + 0.5 * q + 0.9189385332046727),
                g=X.T @ (-u), h=Z.T @ (1 - q), A=X.T @ (w[:, None] * X),
                B=X.T @ ((2 * u)[:, None] * Z), C=Z.T @ ((2 * q)[:, None] * Z))


def check(got, ref, tol=2e-9):
    assert np.shape(got) == np.shape(ref)
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got, ref, atol=tol, rtol=tol)


def newton(evaluate, size):
    b = np.zeros(size)
    for _ in range(20):
        loss, g, H = evaluate(b)
        assert np.isfinite(loss) and np.array_equal(H, H.T)
        if np.max(np.abs(g)) < 1e-9:
            return b
        b -= np.linalg.solve(H, g)
    raise AssertionError("Newton did not converge")


def regress(step, X, y, penalty):
    # Reuse the same reductions over the entire path. The reference solves
    # the augmented least-squares problem by SVD, without normal equations.
    z = step()
    n = len(X)
    for lam in (0.05, 0.7, 5.0):
        A = z["G"] + lam * penalty.T @ penalty
        pinv = np.linalg.pinv(np.vstack((X, np.sqrt(lam) * penalty)))[:, :n]
        check(np.linalg.solve(A, z["r"]), pinv @ y)
        check(np.trace(np.linalg.solve(A, z["G"])), np.sum(pinv.T * X))
    return np.linalg.inv(z["G"]), np.linalg.solve(z["G"], z["r"])


def validate(con):
    i = np.arange(181)
    x, z = np.sin(1.71 * i), np.cos(0.51 * i)
    f = np.array(["a", "b", "c"])[i % 3]
    y = .4 + .3 * x + .15 * (f == "b") + np.exp(.2 * z) * np.sin(i * 7.31) * 1.4
    d = pd.DataFrame(dict(id=i, x=x, z=z, f=f, y=y, g=(i * 7) % 13 - 3,
                          binary=(y > .3).astype(float), count=(i % 4).astype(float),
                          sq=x*x, cube=x**3, k1=np.maximum(x+.35, 0)**3, k2=np.maximum(x-.25, 0)**3))
    d["period"] = i % 5
    d["pair"] = d.g * 5 + d.period
    remote = con is not None
    if remote:
        con.register("observations", d)

    def design(form):
        return model_matrix(form, con if remote else d, materializer=XtX.FormulaicMaterializer,
                            materializer_params={"table": "observations"} if remote else {})

    def col(k):
        return k if remote else d[k].to_numpy()

    D, E = design("~ x + f"), design("~ z")
    X, Z = np.column_stack((np.ones(len(x)), x, f == "b", f == "c")), np.column_stack((np.ones(len(x)), z))
    p = X.shape[1]
    P = np.eye(p)[1:]
    bind = XtX.design_compile(moments, fixed="y", coefficients=None)
    V, b = regress(bind.bind(D, fixed=dict(y=col("y"))), X, y, P)
    ref = np.linalg.pinv(X)
    check(b, ref @ y)
    e = y - X @ (ref @ y)
    hat = XtX.quadratic_diagonal(D, V)
    if remote:
        hat = hat.to_frame(keep="id").set_index("id").sort_index().to_numpy().ravel()
    check(hat, np.sum(X * ref.T, axis=1))
    n = len(y)
    corr = n / (n - p)
    plan = XtX.design_compile(scores, fixed="y")
    fixed = dict(y=col("y"))
    hc1 = plan.bind(D, fixed=fixed)(b=b, outputs="meat")["meat"]
    influences = ref * e
    check(corr * V @ hc1 @ V, corr * influences @ influences.T)
    grouped = plan.bind(D, fixed=fixed, by=col("g"))(b=b, outputs="score")
    keys = np.unique(d.g)
    check(grouped["keys"], keys)
    sums = np.array([X[d.g == k].T @ e[d.g == k] for k in keys])
    check(grouped["score"], sums)

    def clustered(key):
        cr = plan.bind(D, fixed=fixed, by=col(key), then=meat)(b=b)["V"]
        return V @ cr @ V

    def covariance(*names):
        U = pd.DataFrame(influences.T).groupby([d[k] for k in names]).sum().to_numpy()
        return U.T @ U

    one = clustered("g")
    check(one, covariance("g"))
    check(one + clustered("period") - clustered("pair"),
          covariance("g") + covariance("period") - covariance("g", "period"))

    S = design("~ x + f + sq + cube + k1 + k2")
    M = np.column_stack((X, d[["sq", "cube", "k1", "k2"]]))
    basis = np.eye(M.shape[1])[[1, 4, 5, 6, 7]]
    regress(bind.bind(S, fixed=fixed), M, y, np.diff(basis, n=2, axis=0))

    for fun, name, path in [(logistic, "binary", (.05, .7, 5.)), (poisson, "count", (0.,))]:
        fit = XtX.design_prepare(fun, D, fixed=dict(y=col(name)))
        target = d[name].to_numpy()
        for lam in path:
            R = lam * P.T @ P

            def objective(t):
                val = fit(b=t)
                return val["loss"] + .5*t @ R @ t, val["g"] + R @ t, val["H"] + R

            def reference(t):
                eta = X @ t
                loss = np.logaddexp(0, eta) if fun is logistic else np.exp(eta)
                mu = expit(eta) if fun is logistic else loss
                return loss.sum() - target @ eta + .5*t @ R @ t, X.T @ (mu - target) + R @ t

            answer = newton(objective, p)
            opt = minimize(reference, np.zeros(p), jac=True, method="BFGS", options={"gtol": 1e-9})
            check(answer, opt.x, 1e-7)
            check(objective(answer)[0], opt.fun)
            check(reference(answer)[1], np.zeros(p))

    pair = XtX.design_prepare(gaussian, dict(X=D, Z=E), fixed=fixed, coefficients=("b", "a"))

    def joint(t):
        r = pair(b=t[:p], a=t[p:])
        return r["loss"], np.r_[r["g"], r["h"]], np.block([[r["A"], r["B"]], [r["B"].T, r["C"]]])

    def density(t):
        return -norm.logpdf(y, X @ t[:p], np.exp(Z @ t[p:])).sum()

    origin = np.zeros(p+2)
    assert min(y) < 0 < max(y)
    loss, g, H = joint(origin)
    check(loss, density(origin))
    h = 1e-4
    axes = h * np.eye(p+2)
    check(g, [(density(u) - density(-u))/(2*h) for u in axes], 2e-6)
    check(H, [[(density(u+v)-density(u-v)-density(-u+v)+density(-u-v))/(4*h*h)
               for v in axes] for u in axes], 1e-5)
    answer = newton(joint, p+2)
    opt = minimize(density, origin, method="BFGS", options={"gtol": 1e-7})
    check(answer, opt.x, 2e-6)
    check(joint(answer)[0], opt.fun)
    print("Python passed", "DuckDB" if remote else "memory")


validate(None)
with duckdb.connect(config={"threads": 1}) as db:
    validate(db)
