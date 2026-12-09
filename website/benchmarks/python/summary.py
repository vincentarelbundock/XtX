# Whole tasks, from the data frame or from a fitted model, as summary.R: each
# time includes building the matrix. formulaic's model spec and the design
# of the model (both prepared once, as R's plan) give the columns on the
# data; formulaic's dense output goes to NumPy, its sparse output to SciPy.
y = big.y.to_numpy()
spec = model_matrix(fo, big).rhs.model_spec   # prepared once
D0 = xtx.design_matrix(fo, big)               # prepared once
beta = np.linalg.solve(D0.crossprod(), D0.T @ y)
e = y - D0 @ beta
V = (e @ e / (n - D0.p)) * np.linalg.inv(D0.crossprod())

tasks = {
    "Predictions on new data": (
        lambda: spec.get_model_matrix(big, output="numpy") @ beta,
        lambda: spec.get_model_matrix(big, output="sparse") @ beta,
        lambda: xtx.design_matrix(D0, big) @ beta),
    "Standard errors of predictions": (
        lambda: (lambda X: np.sqrt(((X @ V) * X).sum(axis=1)))(spec.get_model_matrix(big, output="numpy")),
        lambda: (lambda Xs: np.sqrt(np.asarray(Xs.multiply(Xs @ V).sum(axis=1)).ravel()))(
            spec.get_model_matrix(big, output="sparse").__wrapped__),
        lambda: np.sqrt(xtx.quadratic_diagonal(xtx.design_matrix(D0, big), V))),
    "Least squares coefficients": (
        lambda: (lambda X: np.linalg.solve(X.T @ X, X.T @ y))(model_matrix(fo, big, output="numpy").rhs),
        lambda: (lambda Xs: np.linalg.solve((Xs.T @ Xs).toarray(), Xs.T @ y))(
            model_matrix(fo, big, output="sparse").rhs.__wrapped__),
        lambda: (lambda D: np.linalg.solve(D.crossprod(), D.T @ y))(xtx.design_matrix(fo, big))),
}


def fmt(s):
    ms = s * 1000
    return f"{ms:.3g}ms" if ms < 1000 else f"{s:.3g}s"


rows = []
for task, (dense, sparse, design) in tasks.items():
    close(sparse(), dense())
    close(design(), dense())
    rows.append({"Task": task,
                 "formulaic + NumPy": fmt(median_time(dense, 5)),
                 "formulaic sparse + SciPy": fmt(median_time(sparse, 5)),
                 "xtx": fmt(median_time(design, 5))})
result = pd.DataFrame(rows)
