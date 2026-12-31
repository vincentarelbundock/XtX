"""Compare all seven output subsets on identical inputs in R and Python."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import expit
import XtX
from XtX import design_prepare


def logistic(X, b, y, offset, a):
    eta = X @ b + offset
    p = expit(eta)
    q = expit(-eta)
    tail = np.log1p(np.exp(-np.abs(eta)))
    loss = a * (y * (tail + np.maximum(-eta, 0)) + (1 - y) * (tail + np.maximum(eta, 0)))
    u = a * ((1 - y) * p - y * q)
    w = a * p * q
    return dict(value=np.sum(loss), gradient=X.T @ u, hessian=X.T @ (w[:, None] * X))


n = 12_345
rng = np.random.default_rng(1702)
indicators = rng.integers(0, 8, size=n)[:, None] == np.arange(7)
X = np.column_stack((np.ones(n), rng.normal(size=(n, 3)), indicators))
p = X.shape[1]
b = rng.normal(size=p)
y = rng.integers(2, size=n).astype(float)
a = rng.integers(4, size=n).astype(float)
offset = rng.normal(size=n)

with TemporaryDirectory(dir=".arch") as tmp:
    folder = Path(tmp)
    np.concatenate([X.ravel(order="F"), b, y, a, offset]).tofile(folder / "input")
    for threads in (1, 4):
        XtX.options(threads=threads)
        expected = logistic(X, b, y, offset, a)
        step = design_prepare(logistic, X, fixed={"y": y}, rows=("offset", "a"))
        script = f"""
options(xtx.threads = {threads}L)
library(XtX)
logistic <- function(X, b, y, offset, a) {{
    eta <- as.vector(X %*% b) + offset
    p <- plogis(eta)
    q <- plogis(-eta)
    tail <- log1p(exp(-abs(eta)))
    loss <- a * (y * (tail + pmax(-eta, 0)) + (1 - y) * (tail + pmax(eta, 0)))
    u <- a * ((1 - y) * p - y * q)
    w <- a * p * q
    list(value = sum(loss), gradient = crossprod(X, u), hessian = crossprod(X, X * w))
}}
n <- {n}L
p <- {p}L
f <- file("input", "rb")
v <- function(k) readBin(f, "double", k)
X <- matrix(v(n * p), n)
b <- v(p)
y <- v(n)
a <- v(n)
offset <- v(n)
close(f)
expected <- logistic(X, b, y, offset, a)
step <- XtX::design_prepare(logistic, X, fixed = list(y = y), rows = c("offset", "a"))
out <- file("output", "wb")
for (i in 1:7) {{
    wanted <- c("value", "gradient", "hessian")[as.logical(intToBits(i)[1:3])]
    result <- step(b = b, a = a, offset = offset, outputs = wanted)
    stopifnot(identical(names(result), wanted))
    for (key in wanted) {{
        err <- max(abs(as.vector(result[[key]]) - as.vector(expected[[key]])) / (1 + abs(expected[[key]])))
        stopifnot(err < 1e-11)
    }}
    writeBin(unlist(result, use.names = FALSE), out)
}}
close(out)
"""
        subprocess.run(["Rscript", "--vanilla", "-e", script], cwd=folder, check=True)
        py = []
        for i in range(1, 8):
            wanted = [key for j, key in enumerate(["value", "gradient", "hessian"]) if i & (1 << j)]
            result = step(b=b, a=a, offset=offset, outputs=wanted)
            assert list(result) == wanted
            for key in wanted:
                np.testing.assert_allclose(result[key], expected[key], atol=1e-11, rtol=1e-11)
                py.append(np.ravel(result[key], order="F"))
        py = np.concatenate(py)
        r = np.fromfile(folder / "output")
        np.testing.assert_allclose(py, r, atol=1e-11, rtol=1e-11)
        print(threads, "threads,", len(py), "entries, max scaled error", np.max(np.abs(py-r) / (1+np.abs(r))))
