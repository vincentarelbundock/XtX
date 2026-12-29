# One task on several kinds of data and several sizes, as workflow.R: least
# squares coefficients, cluster-robust standard errors, predictions on the
# data and on new data. The dense side and XtX run the same algebra, ols();
# ols_Base() and ols_XtX() differ only in the matrices (formulaic's dense
# matrix or a design of XtX), X'X and the sums by cluster, which use the
# same BLAS kernels and algebra on both sides (setup.py).
#
# The time includes building the matrices, from the formula and the data
# frames. Returns one row per data set, size and package: the median time in
# milliseconds.
from scipy.linalg import cho_factor, cho_solve

# --- The task -----------------------------------------------------------------


# The algebra, shared: X and X_new are dense matrices or designs; `cp`
# computes X'X and `gsum` sums the rows of X, weighted, by cluster.
def ols(X, X_new, y, cl, cp, gsum):
    XtXi = cho_solve(cho_factor(cp(X)), np.eye(X.shape[1]))
    b = XtXi @ (X.T @ y)
    fitted = X @ b
    S = np.asarray(gsum(X, cl, y - fitted))     # scores summed by cluster
    V = XtXi @ (S.T @ S) @ XtXi                 # cluster-robust variance (CR0)
    return b, np.sqrt(np.diag(V)), fitted, X_new @ b


# The two sides differ only in the matrices, X'X and the sums by cluster.
def rhs(f):
    return "~ " + f.split("~", 1)[1]            # the right-hand side, for new data


def ols_Base(f, d, d_new):
    return ols(dense(f, d), dense(rhs(f), d_new), d.y.to_numpy(), d.cl.to_numpy(),
               crossprod_dense, gsum_dense)


def design(f, d):
    m = model_matrix(f, d, materializer=XtX.FormulaicMaterializer)
    return m.rhs if hasattr(m, "rhs") else m


def crossprod_XtX(D):
    return D.crossprod()


def rowsum_XtX(D, cl, w):                       # weighted sums of the rows by cluster
    return XtX.design_statistic(D, "sum", by=cl, weights=w)


def ols_XtX(f, d, d_new):
    return ols(design(f, d), design(rhs(f), d_new), d.y.to_numpy(), d.cl.to_numpy(),
               crossprod_XtX, rowsum_XtX)


# formulaic's dense matrix by its fastest route to NumPy: its default pandas
# output, then .to_numpy() (output="numpy" is slower)
def dense(f, d):
    m = model_matrix(f, d)
    return (m.rhs if hasattr(m, "rhs") else m).to_numpy(dtype=np.float64)


# --- The data -----------------------------------------------------------------


def fac(k, n):
    levels = [f"l{i:02d}" for i in range(1, k + 1)]
    return pd.Categorical(rng.choice(levels, n), categories=levels)


def nums(k, n):
    return {f"x{j}": rng.normal(size=n) for j in range(1, k + 1)}


datasets = {
    "Many factors": ("y ~ x1 + f1 + f2 + f3 + f4 + f5",
                     lambda n: pd.DataFrame({**nums(1, n), "f1": fac(50, n), "f2": fac(20, n),
                                             "f3": fac(10, n), "f4": fac(10, n), "f5": fac(5, n)})),
    "Mixed": ("y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2",
              lambda n: pd.DataFrame({**nums(5, n), "f1": fac(10, n), "f2": fac(5, n)})),
    "Few factors": ("y ~ " + " + ".join(f"x{j}" for j in range(1, 11)) + " + f1",
                    lambda n: pd.DataFrame({**nums(10, n), "f1": fac(5, n)})),
    "Numeric only": ("y ~ " + " + ".join(f"x{j}" for j in range(1, 28)),
                     lambda n: pd.DataFrame(nums(27, n))),
}
sizes = [1_000, 10_000] if quick else [10_000, 100_000, 1_000_000]


def size_iters(n):
    return iters(3 if n >= 1_000_000 else 10 if n >= 100_000 else 20)


# --- Timings ------------------------------------------------------------------

rows = []
for name, (f, make) in datasets.items():
    for n in sizes:
        d = make(n)
        d["y"] = rng.normal(size=n)
        d["cl"] = rng.integers(1, 1001, n)
        d_new = make(n)
        k = size_iters(n)
        for a, b in zip(ols_XtX(f, d, d_new), ols_Base(f, d, d_new)):
            close(a, b)
        p = dense(f, d.iloc[:2]).shape[1]
        for package, task in [("formulaic + NumPy", ols_Base), ("XtX", ols_XtX)]:
            t = median_time(lambda: task(f, d, d_new), k)
            rows.append({"dataset": name, "p": p, "n": n, "package": package,
                         "ms": float(f"{t * 1000:.3g}")})

result = pd.DataFrame(rows)
