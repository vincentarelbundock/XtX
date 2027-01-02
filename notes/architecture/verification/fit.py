"""Paired logistic accuracy probe for #43. Set PYTHONPATH, R_LIBS and
XTX_THREADS=1 or 4, then run this script from the worktree root.
The TSV separates evaluation error at the returned coefficients from
distance to the analytic optimum. SE means inverse-information SE.
Signed triplets stress arithmetic but leave the likelihood unchanged.
"""
from decimal import Decimal as D, getcontext
from itertools import product
import os
from pathlib import Path
import subprocess

threads = int(os.environ.get("XTX_THREADS", 1))
if threads not in (1, 4):
    raise ValueError("Use XTX_THREADS=1 or 4")
os.environ.update(XTX_THREADS=str(threads), OMP_NUM_THREADS=str(threads),
                  OMP_DYNAMIC="FALSE", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np
import pandas as pd
from formulaic import model_matrix
import XtX

XtX.options(threads=threads)
assert XtX.options()["threads"] == threads
if os.environ.get("XTX_EXPECT"):
    assert XtX._core.__file__.startswith(os.environ["XTX_EXPECT"] + "/")

# Within every covariate cell, successes/failures = 2**(x+f).
# Thus the score at (0, log(2), 0, log(2)) is exactly zero for either
# basis. The three copies of every observation sum to weight three.
cells = []
for i, (x, v, f) in enumerate(product((-1, 1), (-1, 1), (0, 1))):
    for y in (0, 1):
        count = (512 + 31*i) * 2**max(0, (2*y-1)*(x+f))
        cells.append((x, v, f, y, count))
n = 3 * sum(row[-1] for row in cells)


def logistic(X, b, y, a):
    eta = X @ b
    neg = eta < 0.
    base = (1. - neg) - y
    t = np.exp(-np.abs(eta))
    inv = 1. / (1. + t)
    tail = t * inv
    v = a * (np.log1p(t) + base * eta)
    u = a * (base - (1. - 2. * neg) * tail)
    w = a * (tail * inv)
    return dict(value=np.sum(v), gradient=X.T @ u, hessian=X.T @ (w[:, None] * X))


def fit(X, y, a, mode):
    if mode == "prepared":
        evaluate = XtX.design_prepare(logistic, X, fixed=dict(y=y, a=a))
    elif mode == "block":
        def evaluate(b):
            with XtX.design_fuse() as out:
                out.output(**logistic(X, b, y, a))
            return dict(out)
    else:
        def evaluate(b):
            return logistic(X, b, y, a)
    b = np.array([3., 0., 0., 0.])
    rejected = 0
    for step in range(41):
        q = evaluate(b=b)
        g, h = q["gradient"], q["hessian"]
        converged = np.max(np.abs(g)) <= 1e-9 * n
        if converged or step == 40:
            break
        delta = np.linalg.solve(h, g)
        slope = g @ delta
        assert 0 < slope < np.inf
        for k in range(41):
            trial = b - 2.**-k * delta
            next_q = evaluate(b=trial)
            target = q["value"] - 1e-4 * 2.**-k * slope
            # When the required decrease rounds away, compare scores.
            if (np.max(abs(next_q["gradient"])) < np.max(abs(g))
                    if target == q["value"] else next_q["value"] <= target):
                break
            rejected += 1
        else:
            raise ArithmeticError("line search failed")
        b = trial
    se = np.sqrt(np.diag(np.linalg.inv(h)))
    return np.r_[converged, step, rejected, b, se, q["value"], g, h.ravel(order="F")]


# Independent decimal likelihood on the 16 collapsed cells. Recover the
# inverse by Gauss-Jordan elimination on the positive definite information.
getcontext().prec = 60
optimum = [D(0), D(2).ln(), D(0), D(2).ln()]


def reference(shift, b):
    loss = D(0)
    g = np.full(4, D(0))
    h = np.full((4, 4), D(0))
    for x, v, f, y, count in cells:
        z = D(x) + D(v)/2**shift if shift else D(v)
        row = np.array([D(1), D(x), z, D(f)])
        eta = row @ b
        t = eta.exp()
        p = t / (1+t)
        loss += 3*count*((1+t).ln() - y*eta)
        g += row * (3*count*(p-y))
        h += np.outer(row, row) * (3*count*p*(1-p))
    aug = np.column_stack((h, np.eye(4, dtype=int).astype(object)))
    for j in range(4):
        aug[j] = aug[j] / aug[j, j]
        for i in range(4):
            if i != j:
                aug[i] -= aug[i, j] * aug[j]
    se = [v.sqrt() for v in aug[:, 4:].diagonal()]
    return loss, g, h, se


def report(host, shift, signed, mode, result):
    r = np.asarray(result, dtype=float)
    assert r.size == 32 and np.all(np.isfinite(r))
    ok, steps, rejected = map(int, r[:3])
    b, se = r[3:7], r[7:11]
    value, grad, hess = r[11], r[12:16], r[16:].reshape((4, 4), order="F")
    loss, g, h, _ = reference(shift, list(map(D.from_float, map(float, b))))
    best, _, info, true_se = reference(shift, optimum)
    # Objective, gradient and Hessian errors are max absolute per observation,
    # even for a reference score of zero. The condition number is descriptive.
    metrics = [np.linalg.cond(np.asarray(info, float)), value, np.max(abs(grad))/n,
               float((loss-best)/n), abs(value-float(loss))/n,
               np.max(abs(grad-np.asarray(g, float)))/n,
               np.max(abs(hess-np.asarray(h, float)))/n,
               np.max(abs(b-np.asarray(optimum, float))),
               np.max(abs(se/np.asarray(true_se, float)-1)), *b, *se]
    print(host, threads, n, shift, signed, mode, ok, steps, rejected,
          *(format(x, ".17g") for x in metrics), sep="\t", flush=True)
    if not ok:
        raise ArithmeticError("Newton failed to converge")


if __name__ == "__main__":
    print("host threads n shift signed mode converged steps rejected cond_info objective "
          "grad_inf_n loss_gap_n eval_loss_n eval_grad_n eval_hess_n coef_abs se_rel "
          "b_0 b_x b_z b_f se_0 se_x se_z se_f".replace(" ", "\t"), flush=True)
    fixture = "".join(" ".join(map(str, row)) + "\n" for row in cells)
    output = subprocess.check_output(["Rscript", "--vanilla", Path(__file__).with_suffix(".R")],
                                     text=True, input=fixture)
    assert len(output.splitlines()) == 8
    for line in output.splitlines():
        shift, signed, mode, *result = line.split()
        report("R", int(shift), int(signed), mode, result)
    x, v, f, y = np.repeat(np.asarray(cells)[:, :4], [3*r[-1] for r in cells], axis=0).T.copy()
    for shift in (0, 13):
        z = x + 2.**-shift * v if shift else v.astype(float)
        data = pd.DataFrame(dict(x=x.astype(float), z=z, f=pd.Categorical(f)))
        X = model_matrix("~ x + z + f", data, materializer=XtX.FormulaicMaterializer)
        assert np.array_equal(np.asarray(X), np.column_stack((np.ones(n), x, z, f)))
        for signed in (0, 1):
            a = np.tile([3., 1., -1.] if signed else [1., 1., 1.], n//3)
            for mode in ("ordinary", "prepared" if hasattr(XtX, "design_prepare") else "block"):
                report("Python", shift, signed, mode, fit(X, y.astype(float), a, mode))
