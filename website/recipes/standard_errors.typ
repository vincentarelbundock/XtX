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

Standard errors need more than the coefficients: the diagonal of $X V X^top$ for predictions and leverage, and, for robust standard errors (heteroskedasticity-consistent and clustered), products of the design scaled by the residuals and sums of its rows within clusters. `XtX` computes all of them without forming the dense matrix, in memory and on data that stay in a database.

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
from formulaic import model_matrix
rng = np.random.default_rng(1)
n = 200_000
d = pd.DataFrame({
    "y": rng.normal(size=n),
    **{f"x{k}": rng.normal(size=n) for k in range(1, 6)},
    "f1": pd.Categorical(rng.choice([f"a{i:02d}" for i in range(1, 11)], n)),  # 10 levels
    "f2": pd.Categorical(rng.choice(list("abcde"), n)),                          # 5 levels
    "cl": rng.integers(1, 1001, n)})
D = model_matrix("~ x1 * f1 + x2 + x3 + x4 + x5 + f2", d, materializer=XtX.FormulaicMaterializer)
y = d["y"].to_numpy()
bread = np.linalg.inv(D.crossprod())               # (X'X)^-1
beta = bread @ (D.T @ y)                           # least squares
e = y - D @ beta                                   # residuals
```
  ]
]

= Predictions

The standard errors of the predictions are the square roots of the diagonal of `X V X'`, where `V` is the variance-covariance matrix of the coefficients. The output `diag_xvxt` of `design_products()` is that diagonal, computed without forming the $n times n$ matrix.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
base_predict_se <- function(fit, newdata) {
    predict(fit, newdata, se.fit = TRUE)$se.fit
}
fast_predict_se <- function(fit, newdata) {
    D <- design_matrix(fit, newdata = newdata)
    sqrt(design_products(D, V = vcov(fit), outputs = "diag_xvxt")$diag_xvxt)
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
    D_new = D.model_spec.get_model_matrix(newdata)
    return np.sqrt(XtX.design_products(D_new, V=V, outputs="diag_xvxt")["diag_xvxt"])

X = np.asarray(D)
np.allclose(fast_predict_se(D, V, d), np.sqrt(np.sum((X @ V) * X, axis=1)))
```
  ]
]

For this full-rank linear model, `predict(..., se.fit = TRUE)` returns predictions and standard errors. The benchmark below times a helper that computes only standard errors. To request both predictions and standard errors from XtX, see #link("../fused-operations.html")[Fused operations].

#bench("predict_se")

= Leverage

The leverage of an observation, its hat value, measures how much it pulls its own fitted value. Hat values are the diagonal of $X (X^top X)^(-1) X^top$: the same quadratic form, with $(X^top X)^(-1)$ in place of `V`. In R, $(X^top X)^(-1)$ is `vcov(fit) / sigma(fit)^2`.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
D <- design_matrix(fit, newdata = d)
a <- hatvalues(fit)
b <- design_products(D, V = vcov(fit) / sigma(fit)^2, outputs = "diag_xvxt")$diag_xvxt
all.equal(a, b, check.attributes = FALSE)
```
  ]

  #calepin.elements.tab("Python")[
```python
X = np.asarray(D)
a = np.sum((X @ np.linalg.inv(X.T @ X)) * X, axis=1)   # the diagonal of X (X'X)^-1 X'
b = XtX.design_products(D, V=bread, outputs="diag_xvxt")["diag_xvxt"]
np.allclose(a, b)
```
  ]
]

`hatvalues()` works from the QR decomposition stored in the fit. Both manual calculations start with a prebuilt design and the same precomputed inverse crossproduct.

The benchmark runs in a fresh R process. The `XtX` bar times the first call on a freshly built design; its label gives the time of a repeated call on the same design in parentheses.

#bench("leverage")

= Heteroskedasticity-consistent

The heteroskedasticity-consistent covariance matrices are sandwiches `B M B`, with bread `B = (X'X)^-1` and meat `M = X' Omega X`, where `Omega` is diagonal: the squared residuals `e_i^2` for HC0, divided by `1 - h_i` for HC2 and by `(1 - h_i)^2` for HC3, with `h_i` the hat values of the previous section. The meat is the cross-product of the design with the design scaled by the diagonal, so the same function works on the dense model matrix and on the design matrix.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
hc_vcov <- function(X, omega, bread) {
    bread %*% crossprod(X, omega * X) %*% bread
}
D <- design_matrix(fit, newdata = d)
bread <- vcov(fit) / sigma(fit)^2
e <- residuals(fit)
h <- design_products(D, V = bread, outputs = "diag_xvxt")$diag_xvxt   # hat values
X <- model.matrix(fit)
c(HC0 = all.equal(hc_vcov(D, e^2, bread), hc_vcov(X, e^2, bread), check.attributes = FALSE),
  HC2 = all.equal(hc_vcov(D, e^2 / (1 - h), bread), hc_vcov(X, e^2 / (1 - hatvalues(fit)), bread), check.attributes = FALSE),
  HC3 = all.equal(hc_vcov(D, (e / (1 - h))^2, bread), hc_vcov(X, (e / (1 - hatvalues(fit)))^2, bread), check.attributes = FALSE))
```
  ]

  #calepin.elements.tab("Python")[
```python
def fast_hc_vcov(D, omega, bread):
    return bread @ D.crossprod(weights=omega) @ bread           # X' diag(omega) X
def numpy_hc_vcov(X, omega, bread):
    return bread @ (X.T @ (omega[:, None] * X)) @ bread
h = XtX.design_products(D, V=bread, outputs="diag_xvxt")["diag_xvxt"]   # hat values
X = np.asarray(D)
h_np = np.sum((X @ bread) * X, axis=1)
[np.allclose(fast_hc_vcov(D, e ** 2, bread), numpy_hc_vcov(X, e ** 2, bread)),
 np.allclose(fast_hc_vcov(D, e ** 2 / (1 - h), bread), numpy_hc_vcov(X, e ** 2 / (1 - h_np), bread)),
 np.allclose(fast_hc_vcov(D, (e / (1 - h)) ** 2, bread), numpy_hc_vcov(X, (e / (1 - h_np)) ** 2, bread))]
```
  ]
]

These are `sandwich::vcovHC()` with `type = "HC0"`, `"HC2"` and `"HC3"`; HC1 multiplies HC0 by $n \/ (n - k)$.

= Clustered

The cluster-robust covariance matrix is the sandwich `B M B`, with bread `B = (X'X)^-1` and meat `M = S'S`, where row `c` of `S` sums `e_i x_i` over the observations in cluster `c` (without a small-sample correction). In R, `rowsum()` sums the rows of a design within groups as it does those of a matrix, so the same function works on the dense model matrix and on the design matrix.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
cluster_vcov <- function(X, e, cluster, bread) {
    S <- rowsum(e * X, cluster)              # one row per cluster
    bread %*% crossprod(S) %*% bread
}
D <- design_matrix(fit, newdata = d)
bread <- vcov(fit) / sigma(fit)^2
a <- cluster_vcov(model.matrix(fit), residuals(fit), d$cl, bread)
b <- cluster_vcov(D, residuals(fit), d$cl, bread)
all.equal(a, b, check.attributes = FALSE)
```
  ]

  #calepin.elements.tab("Python")[
```python
def numpy_cluster_vcov(X, e, cluster, bread):
    S = pd.DataFrame(e[:, None] * X).groupby(cluster).sum().to_numpy()
    return bread @ S.T @ S @ bread
def fast_cluster_vcov(D, e, cluster, bread):
    S = XtX.design_statistic(D, "sum", by=cluster, weights=e).to_numpy()
    return bread @ S.T @ S @ bread
a = numpy_cluster_vcov(np.asarray(D), e, d["cl"], bread)
b = fast_cluster_vcov(D, e, d["cl"], bread)
np.allclose(a, b)
```
  ]
]

The benchmark runs in a fresh R process. The `XtX` bar times the first call on a freshly built design; its label gives the time of a repeated call on the same design in parentheses.

#bench("cluster", xtx: "\"DX\"")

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
    cl = sample(1:50, n, TRUE),    # 50 clusters
    t = sample(1:20, n, TRUE))     # and 20 periods, for two-way clustering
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
    "cl": rng.integers(1, 51, m),     # 50 clusters
    "t": rng.integers(1, 21, m)})     # and 20 periods, for two-way clustering
db["y"] = db["x"] + db["z"] + rng.normal(size=m) * (1 + np.abs(db["x"]))
_ = con.register("db", db)
_ = con.execute("CREATE TABLE d AS SELECT * FROM db")
```
  ]
]

The coefficients come from `X'X` and `X'y`, computed in the database (see #link("least_squares.html#on-a-database")[Least squares]). The residuals `e` are then a column in the database, and their squares weight the meat. In R, `e * D` also scales the rows of the design by that column, for the scores of the clusters. A remote Python design has no row scaling, so the residual, a lazy column of the design, weights the products instead. The heteroskedasticity-consistent (HC1 and HC3) and clustered covariance matrices follow, the clustered ones by cluster (CR1, as in `sandwich::vcovCL()`) and by cluster and period. Two-way clustering adds the meats of the clusters and of the periods and subtracts that of their intersections, each with its own $G \/ (G - 1)$ correction. The hat values are a column in the database as well. In R, `design_groups()` makes the intersections from the two columns; in Python, `by` is a SQL expression that pairs them.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
D <- design_matrix(y ~ x + f, con, table = "d")
bread <- solve(crossprod(D))
b <- drop(bread %*% crossprod(D, "y"))
e <- with(D, y - D %*% b)
n <- nrow(D)
k <- ncol(D)

meat <- crossprod(D, weights = e * e)
V_hc1 <- n / (n - k) * bread %*% meat %*% bread
h <- design_products(D, V = bread, outputs = "diag_xvxt")$diag_xvxt   # hat values, a column
V_hc3 <- bread %*% crossprod(D, weights = (e / (1 - h))^2) %*% bread

## the meat of the scores summed within groups, with the correction G / (G - 1)
cluster_meat <- function(by) {
    S <- design_statistic(e * D, "sum", by = by)
    nrow(S) / (nrow(S) - 1) * crossprod(S)
}
V_cl <- (n - 1) / (n - k) * bread %*% cluster_meat("cl") %*% bread
meat2 <- cluster_meat("cl") + cluster_meat("t") - cluster_meat(design_groups(D, c("cl", "t")))
V_cl2 <- (n - 1) / (n - k) * bread %*% meat2 %*% bread
sqrt(cbind(HC1 = diag(V_hc1), HC3 = diag(V_hc3), CR1 = diag(V_cl), CR1_2way = diag(V_cl2)))
```
  ]

  #calepin.elements.tab("Python")[
```python
Dr = model_matrix("~ x + f", con, materializer=XtX.FormulaicMaterializer,
                 materializer_params={"table": "d"})
bread_r = np.linalg.inv(Dr.crossprod())
b_r = bread_r @ (Dr.T @ "y")
n_r, k_r = Dr.n, Dr.p
e_r = Dr.column("y") - Dr @ b_r                        # a lazy column: nothing is read

meat = Dr.crossprod(weights=e_r ** 2)
V_hc1 = n_r / (n_r - k_r) * bread_r @ meat @ bread_r
h_r = XtX.design_products(Dr, V=bread_r, outputs="diag_xvxt")["diag_xvxt"]   # hat values, a lazy column
V_hc3 = bread_r @ Dr.crossprod(weights=(e_r / (1 - h_r)) ** 2) @ bread_r

def cluster_meat(by):                                   # with the correction G / (G - 1)
    S = XtX.design_statistic(Dr, "sum", by=by, weights=e_r).to_numpy()
    G = S.shape[0]
    return G / (G - 1) * S.T @ S
V_cl = (n_r - 1) / (n_r - k_r) * bread_r @ cluster_meat("cl") @ bread_r
meat2 = cluster_meat("cl") + cluster_meat("t") - cluster_meat("concat(cl, '_', t)")
V_cl2 = (n_r - 1) / (n_r - k_r) * bread_r @ meat2 @ bread_r
np.sqrt(np.column_stack([np.diag(V_hc1), np.diag(V_hc3), np.diag(V_cl), np.diag(V_cl2)]))
```
  ]
]

The same estimators from `sandwich` in R, and on the dense model matrix in Python:

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
l <- lm(y ~ x + f, d)
c(HC1 = all.equal(V_hc1, sandwich::vcovHC(l, type = "HC1"), check.attributes = FALSE),
  HC3 = all.equal(V_hc3, sandwich::vcovHC(l, type = "HC3"), check.attributes = FALSE),
  CR1 = all.equal(V_cl, sandwich::vcovCL(l, cluster = ~cl, type = "HC1"), check.attributes = FALSE),
  CR1_2way = all.equal(V_cl2, sandwich::vcovCL(l, cluster = ~cl + t, type = "HC1"), check.attributes = FALSE))
```
  ]

  #calepin.elements.tab("Python")[
```python
X = np.asarray(model_matrix("~ x + f", db, materializer=XtX.FormulaicMaterializer))
y_db = db["y"].to_numpy()
e_db = y_db - X @ np.linalg.lstsq(X, y_db, rcond=None)[0]
B = np.linalg.inv(X.T @ X)
h_db = np.sum((X @ B) * X, axis=1)
def numpy_cluster_meat(groups):
    S = pd.DataFrame(e_db[:, None] * X).groupby(groups).sum().to_numpy()
    G = S.shape[0]
    return G / (G - 1) * S.T @ S
cl_db, t_db = db["cl"].to_numpy(), db["t"].to_numpy()
meat2_db = numpy_cluster_meat(cl_db) + numpy_cluster_meat(t_db) - numpy_cluster_meat([cl_db, t_db])
c = (n_r - 1) / (n_r - k_r)
[np.allclose(V_hc1, n_r / (n_r - k_r) * B @ (X.T @ (e_db[:, None] ** 2 * X)) @ B),
 np.allclose(V_hc3, B @ (X.T @ ((e_db / (1 - h_db))[:, None] ** 2 * X)) @ B),
 np.allclose(V_cl, c * B @ numpy_cluster_meat(cl_db) @ B),
 np.allclose(V_cl2, c * B @ meat2_db @ B)]
```
  ]
]

#calepin.chunk(echo: false, results: "hide")[
```r
DBI::dbDisconnect(con)
```
]

= With sandwich

The `sandwich` package computes these estimators from a fitted model, through its estimating functions: `estfun()`, the residuals times the rows of the model matrix, a dense $n times k$ matrix. A model class can return a design scaled by the residuals instead (`e * D`, the meat of the examples above). With `sandwich` 3.1, `vcovOPG()` and the HAC estimators with a fixed lag or fixed weights (`vcovHAC(weights = )`, `NeweyWest(lag = , prewhite = FALSE)`) then run without forming the dense matrix; `meat()`, `sandwich()`, `vcovCL()` and `vcovPL()` give the same results but form it (they call `as.matrix()` or `apply()` on the estimating functions); `vcovHC()` and the clustered HC2 and HC3 stop, because they recover the residuals by dividing the estimating functions by the model matrix elementwise. Prewhitening and automatic bandwidths fit autoregressions to the columns with `ar()`, on the dense matrix. On a database, `sandwich` needs the residuals, and the cluster or time variable, as vectors in R with one value per row, which a remote design does not have: compute the estimators as above.

#calepin.chunk(echo: false, results: "hide")[
```python
con.close()
```
]
