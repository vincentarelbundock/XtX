#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Standard errors])
#metadata((title: "Standard errors")) <website-metadata>

#import "/benchmarks/bench.typ": bench, bench-table, bench-code

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#calepin.chunk(echo: false, results: "hide")[
```r
options(width = 200)
```
]

#title()

Standard errors need more than the coefficients: the diagonal of $X V X^top$ for predictions and leverage, and, for robust standard errors, products of the design scaled by the residuals and sums of its rows within clusters. `XtX` computes all of them without forming the dense matrix, in memory and on data that stay in a database.

The examples use the data of the benchmarks: 200,000 rows with five numeric variables and two factors, of 10 and 5 levels, and the model `y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2` (28 columns: an intercept, the five numeric variables, and 22 factor dummies and interactions). Each one checks its result against base R, or against NumPy and pandas on the dense matrix in Python, and its benchmark times it on one thread.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
set.seed(1)
n <- 2e5
d <- data.frame(
    y = rnorm(n),
    x1 = rnorm(n), x2 = rnorm(n), x3 = rnorm(n), x4 = rnorm(n), x5 = rnorm(n),
    f1 = factor(sample(sprintf("a%02d", 1:10), n, TRUE)),  # 10 levels
    f2 = factor(sample(letters[1:5], n, TRUE)),            # 5 levels
    cl = sample(1:1000, n, TRUE))                          # 1,000 clusters
fit <- lm(y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2, d)
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import pandas as pd
import XtX
rng = np.random.default_rng(1)
n = 200_000
d = pd.DataFrame({
    "y": rng.normal(size=n),
    **{f"x{k}": rng.normal(size=n) for k in range(1, 6)},
    "f1": pd.Categorical(rng.choice([f"a{i:02d}" for i in range(1, 11)], n)),  # 10 levels
    "f2": pd.Categorical(rng.choice(list("abcde"), n)),                          # 5 levels
    "cl": rng.integers(1, 1001, n)})
D = XtX.design_matrix("y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2", d)
y = d["y"].to_numpy()
bread = np.linalg.inv(D.crossprod())               # (X'X)^-1
beta = bread @ (D.T @ y)                           # least squares
e = y - D @ beta                                   # residuals
```
  ]
]

= Predictions

The standard errors of the predictions are the square roots of the diagonal of `X V X'`, where `V` is the variance-covariance matrix of the coefficients. `quadratic_diagonal()` computes that diagonal without forming the $n times n$ matrix.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
base_predict_se <- function(fit, newdata) {
    predict(fit, newdata, se.fit = TRUE)$se.fit
}
fast_predict_se <- function(fit, newdata) {
    D <- design_matrix(fit, newdata = newdata)
    sqrt(quadratic_diagonal(D, vcov(fit)))
}

a <- base_predict_se(fit, d)
b <- fast_predict_se(fit, d)
all.equal(a, b, check.attributes = FALSE)
```
  ]

  #calepin.elements.tab("Python")[
```python
V = (e @ e / (D.n - D.p)) * bread                  # vcov of the coefficients
def fast_predict_se(D, V, newdata):
    return np.sqrt(XtX.quadratic_diagonal(D.with_data(newdata), V))

X = np.asarray(D)
np.allclose(fast_predict_se(D, V, d), np.sqrt(np.sum((X @ V) * X, axis=1)))
```
  ]
]

For this full-rank linear model, `predict(..., se.fit = TRUE)` returns predictions and standard errors. The helper computes only the standard errors and reuses a prepared design specification.

#bench("predict_se")

= Leverage

The leverage of an observation, its hat value, measures how much it pulls its own fitted value. Hat values are the diagonal of $X (X^top X)^(-1) X^top$: the same quadratic form, with $(X^top X)^(-1)$ in place of `V`. In R, $(X^top X)^(-1)$ is `vcov(fit) / sigma(fit)^2`.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
D <- design_matrix(fit, newdata = d)
a <- hatvalues(fit)
b <- quadratic_diagonal(D, vcov(fit) / sigma(fit)^2)
all.equal(a, b, check.attributes = FALSE)
```
  ]

  #calepin.elements.tab("Python")[
```python
X = np.asarray(D)
a = np.sum((X @ np.linalg.inv(X.T @ X)) * X, axis=1)   # the diagonal of X (X'X)^-1 X'
b = XtX.quadratic_diagonal(D, bread)
np.allclose(a, b)
```
  ]
]

`hatvalues()` works from the QR decomposition stored in the fit. Both manual calculations start with a prebuilt design and the same precomputed inverse crossproduct.

The benchmark runs in a fresh R process. The `XtX` bar times the first call on a freshly built design; its label gives the time of a repeated call on the same design in parentheses.

#bench("leverage")

= Clustered

The cluster-robust covariance matrix is the sandwich `B M B`, with bread `B = (X'X)^-1` and meat `M = S'S`, where row `c` of `S` sums `e_i x_i` over the observations in cluster `c` (without a small-sample correction). The same function works on the dense model matrix and on the design matrix.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
base_cluster_vcov <- function(X, e, cluster, bread) {
    S <- rowsum(e * X, cluster)
    bread %*% crossprod(S) %*% bread
}
fast_cluster_vcov <- function(D, e, cluster, bread) {
    S <- design_statistic(e * D, "sum", by = cluster)
    bread %*% crossprod(S) %*% bread
}
D <- design_matrix(fit, newdata = d)
bread <- vcov(fit) / sigma(fit)^2
a <- base_cluster_vcov(model.matrix(fit), residuals(fit), d$cl, bread)
b <- fast_cluster_vcov(D, residuals(fit), d$cl, bread)
all.equal(a, b, check.attributes = FALSE)
```
  ]

  #calepin.elements.tab("Python")[
```python
def numpy_cluster_vcov(X, e, cluster, bread):
    S = pd.DataFrame(e[:, None] * X).groupby(cluster).sum().to_numpy()
    return bread @ S.T @ S @ bread
def fast_cluster_vcov(D, e, cluster, bread):
    S = XtX.design_statistic(D, "sum", by=cluster, w=e).to_numpy()
    return bread @ S.T @ S @ bread
a = numpy_cluster_vcov(np.asarray(D), e, d["cl"], bread)
b = fast_cluster_vcov(D, e, d["cl"], bread)
np.allclose(a, b)
```
  ]
]

The benchmark runs in a fresh R process. The `XtX` bar times the first call on a freshly built design; its label gives the time of a repeated call on the same design in parentheses.

#bench("cluster")

= On a database

The same computations run on a DuckDB table, with the data left in the database. The remote examples need the DBI and duckdb packages in R, and duckdb in Python.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE))
set.seed(1)
n <- 10000
d <- data.frame(
    id = seq_len(n),
    x = rnorm(n),
    z = sample(1:5, n, TRUE),
    f = sample(c("a", "b", "c"), n, TRUE),
    w = runif(n, 0.5, 2),
    cl = sample(1:50, n, TRUE))
d$y <- d$x + d$z + rnorm(n) * (1 + abs(d$x))
DBI::dbWriteTable(con, "d", d)
```
  ]

  #calepin.elements.tab("Python")[
```python
import duckdb
con = duckdb.connect()
m = 10000
db = pd.DataFrame({
    "id": np.arange(1, m + 1),
    "x": rng.normal(size=m),
    "z": rng.integers(1, 6, m),
    "f": rng.choice(["a", "b", "c"], m),
    "w": rng.uniform(0.5, 2, m),
    "cl": rng.integers(1, 51, m)})
db["y"] = db["x"] + db["z"] + rng.normal(size=m) * (1 + np.abs(db["x"]))
_ = con.register("db", db)
_ = con.execute("CREATE TABLE d AS SELECT * FROM db")
```
  ]
]

The coefficients come from `X'X` and `X'y`, computed in the database (see #link("least_squares.html#on-a-database")[Least squares]). The residuals `e` are then a column in the database. In R, `e * D` scales the rows of the design by that column. A Python design has no row scaling, and a weight must be a column of the table or a SQL expression of its columns, so the residual is written as SQL text, from the coefficients. The heteroskedasticity-consistent (HC1) and clustered (CR1, as in `sandwich::vcovCL()`) covariance matrices follow:

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
D <- design_matrix(y ~ x + f, con, table = "d")
bread <- solve(crossprod(D))
b <- drop(bread %*% crossprod(D, "y"))
e <- with(D, y - D %*% b)
n <- nrow(D)
k <- ncol(D)

meat <- crossprod(D, e * e * D)
V_hc1 <- n / (n - k) * bread %*% meat %*% bread

scores <- design_statistic(e * D, "sum", by = "cl")
G <- nrow(scores)
V_cl <- G / (G - 1) * (n - 1) / (n - k) * bread %*% crossprod(scores) %*% bread
sqrt(cbind(HC1 = diag(V_hc1), CR1 = diag(V_cl)))
```
  ]

  #calepin.elements.tab("Python")[
```python
Dr = XtX.design_matrix("y ~ x + f", con, table="d")
bread_r = np.linalg.inv(Dr.crossprod())
b_r = bread_r @ (Dr.T @ "y")
n_r, k_r = Dr.n, Dr.p
cols = ["1", "x", "(f = 'b')::INT", "(f = 'c')::INT"]      # the columns of the design, in SQL
e_r = "y - (" + " + ".join(f"({float(b)!r}) * {c}" for b, c in zip(b_r, cols)) + ")"

meat = Dr.crossprod(f"({e_r}) * ({e_r})")
V_hc1 = n_r / (n_r - k_r) * bread_r @ meat @ bread_r

scores = XtX.design_statistic(Dr, "sum", by="cl", w=e_r).to_numpy()
G = scores.shape[0]
V_cl = G / (G - 1) * (n_r - 1) / (n_r - k_r) * bread_r @ scores.T @ scores @ bread_r
np.sqrt(np.column_stack([np.diag(V_hc1), np.diag(V_cl)]))
```
  ]
]

The same computation on the dense model matrix:

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
l <- lm(y ~ x + f, d)
X <- model.matrix(l)
e <- residuals(l)
B <- solve(crossprod(X))
S <- rowsum(e * X, d$cl)
c(HC1 = all.equal(V_hc1, n / (n - k) * B %*% crossprod(X, e^2 * X) %*% B, check.attributes = FALSE),
  CR1 = all.equal(V_cl, G / (G - 1) * (n - 1) / (n - k) * B %*% crossprod(S) %*% B, check.attributes = FALSE))
```
  ]

  #calepin.elements.tab("Python")[
```python
X = np.asarray(XtX.design_matrix("y ~ x + f", db))
y_db = db["y"].to_numpy()
e_db = y_db - X @ np.linalg.lstsq(X, y_db, rcond=None)[0]
B = np.linalg.inv(X.T @ X)
S = pd.DataFrame(e_db[:, None] * X).groupby(db["cl"].to_numpy()).sum().to_numpy()
[np.allclose(V_hc1, n_r / (n_r - k_r) * B @ (X.T @ (e_db[:, None] ** 2 * X)) @ B),
 np.allclose(V_cl, G / (G - 1) * (n_r - 1) / (n_r - k_r) * B @ S.T @ S @ B)]
```
  ]
]

#calepin.chunk(echo: false, results: "hide")[
```r
DBI::dbDisconnect(con)
```
]

#calepin.chunk(echo: false, results: "hide")[
```python
con.close()
```
]
