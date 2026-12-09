# One step at a time, as the base R chart: building the matrix from the
# formula and the data frame, then each operation on the prebuilt matrices
# (formulaic's dense matrix X, with NumPy; its sparse matrix Xs, with SciPy;
# the design D), for the model with factors and a numeric model with 118
# variables (no sparse matrix: it has no zeros). Returns one row per
# operation and package: the median time in milliseconds (for xtx, the first
# call on a fresh design, except for building the matrix) and the repeated
# time of xtx.
p = 118
num = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"x{j}" for j in range(1, p + 1)])
num["y"] = rng.normal(size=n)
fn = "y ~ " + " + ".join(f"x{j}" for j in range(1, p + 1))
Xn = model_matrix(fn, num).rhs.to_numpy(dtype=np.float64)
Dn = xtx.design_matrix(fn, num)

rows = []


def bench(model, operation, dense, sparse, design, first=None, make=None, check=True):
    """dense, sparse (None for the numeric model) and design: functions of
    no argument; first: the xtx operation as a function of a design."""
    if check:
        close(design(), dense())
        if sparse is not None:
            close(sparse(), dense())
    out = [("NumPy, dense matrix", median_time(dense), None)]
    if sparse is not None:
        out.append(("SciPy, sparse matrix", median_time(sparse), None))
    if first is None:
        out.append(("xtx, design matrix", median_time(design), None))
    else:
        out.append(("xtx, design matrix", *first_call(first, make)))
    for package, ms, rep in out:
        rows.append({"model": model, "operation": operation, "package": package,
                     "ms": round(ms * 1000, 3 - int(np.floor(np.log10(ms * 1000)))),
                     "repeated_ms": None if rep is None else round(rep * 1000, 3 - int(np.floor(np.log10(rep * 1000))))})


for model, f, data, Xd, Xsp, D in [
    ("Numeric and factors", fo, big, X, Xs, DX),
    ("Numeric only", fn, num, Xn, None, Dn),
]:
    make = lambda f=f, data=data: xtx.design_matrix(f, data)
    k = Xd.shape[1]
    b = rng.normal(size=k)
    w = rng.normal(size=n)
    g = big.cl.to_numpy()
    V = rng.normal(size=(k, k))
    V = V.T @ V / k
    sp = Xsp is not None
    bench(model, "build",
         lambda: model_matrix(f, data),
         (lambda: model_matrix(f, data, output="sparse")) if sp else None,
         lambda: xtx.design_matrix(f, data), check=False)
    bench(model, "X @ b", lambda: Xd @ b, (lambda: Xsp @ b) if sp else None, lambda: D @ b,
         first=lambda D: D @ b, make=make)
    bench(model, "X.T @ w", lambda: Xd.T @ w, (lambda: Xsp.T @ w) if sp else None, lambda: D.T @ w,
         first=lambda D: D.T @ w, make=make)
    bench(model, "mean", lambda: Xd.mean(axis=0), (lambda: Xsp.mean(axis=0)) if sp else None, lambda: D.mean(),
         first=lambda D: D.mean(), make=make)
    bench(model, "X.T @ X", lambda: Xd.T @ Xd, (lambda: (Xsp.T @ Xsp).toarray()) if sp else None,
         lambda: D.crossprod(), first=lambda D: D.crossprod(), make=make)
    bench(model, "grouped sum",
         lambda: pd.DataFrame(w[:, None] * Xd).groupby(g).sum(),
         (lambda: indicator(g).T @ Xsp.multiply(w[:, None])) if sp else None,
         lambda: xtx.design_statistic(D, "sum", by=g, w=w),
         first=lambda D: xtx.design_statistic(D, "sum", by=g, w=w), make=make)
    bench(model, "quadratic",
         lambda: ((Xd @ V) * Xd).sum(axis=1),
         (lambda: np.asarray(Xsp.multiply(Xsp @ V).sum(axis=1)).ravel()) if sp else None,
         lambda: xtx.quadratic_diagonal(D, V),
         first=lambda D: xtx.quadratic_diagonal(D, V), make=make)

result = pd.DataFrame(rows)
