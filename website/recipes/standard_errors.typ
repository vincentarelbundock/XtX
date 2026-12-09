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

Robust standard errors need more than $X^top X$: they need products of the design scaled by the residuals, and sums of its rows within clusters. `xtx` computes both without forming the dense matrix, in memory and, in R, on data that stay in a database.

The examples use the data of the benchmarks: 200,000 rows with five numeric variables and two factors, of 10 and 5 levels, and the model `y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2` (28 columns: an intercept, the five numeric variables, and 22 factor dummies and interactions). Each one checks its result against base R, or against NumPy and pandas on the dense matrix in Python, and its benchmark times it on one thread. The database section is R only.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(xtx)
set.seed(1)
n <- 2e5
d <- data.frame(
    y = rnorm(n),
    x1 = rnorm(n), x2 = rnorm(n), x3 = rnorm(n), x4 = rnorm(n), x5 = rnorm(n),
    f1 = factor(sample(sprintf("a%02d", 1:10), n, TRUE)),  # 10 levels
    f2 = factor(sample(letters[1:5], n, TRUE)),            # 5 levels
    cl = sample(1:1000, n, TRUE))                          # 1,000 clusters
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import pandas as pd
import xtx
rng = np.random.default_rng(1)
n = 200_000
d = pd.DataFrame({
    "y": rng.normal(size=n),
    **{f"x{k}": rng.normal(size=n) for k in range(1, 6)},
    "f1": pd.Categorical(rng.choice([f"a{i:02d}" for i in range(1, 11)], n)),  # 10 levels
    "f2": pd.Categorical(rng.choice(list("abcde"), n)),                          # 5 levels
    "cl": rng.integers(1, 1001, n)})
```
  ]
]

The first section computes a clustered covariance matrix in memory; the last computes heteroskedasticity-consistent and clustered covariance matrices for data that stay in a database.

= By hand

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
fit <- lm(y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2, d)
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
    S = xtx.design_statistic(D, "sum", by=cluster, w=e).to_numpy()
    return bread @ S.T @ S @ bread
D = xtx.design_matrix("y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2", d)
y = d["y"].to_numpy()
bread = np.linalg.inv(D.crossprod())
e = y - D @ (bread @ (D.T @ y))
a = numpy_cluster_vcov(np.asarray(D), e, d["cl"], bread)
b = fast_cluster_vcov(D, e, d["cl"], bread)
np.allclose(a, b)
```
  ]
]

The benchmark runs in a fresh R process. The `xtx` bar times the first call on a freshly built design; its label gives the time of a repeated call on the same design in parentheses.

#bench("cluster")

= On a database

```r
library(xtx)
con <- DBI::dbConnect(duckdb::duckdb())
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

The coefficients come from `X'X` and `X'y`, computed in the database. The residuals `e` are then a column in the database, a SQL expression that scales the rows of the design. The heteroskedasticity-consistent (HC1) and clustered (CR1, as in `sandwich::vcovCL()`) covariance matrices follow:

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

The same computation on the dense model matrix:

```r
l <- lm(y ~ x + f, d)
X <- model.matrix(l)
e <- residuals(l)
B <- solve(crossprod(X))
all.equal(V_hc1, n / (n - k) * B %*% crossprod(X, e^2 * X) %*% B, check.attributes = FALSE)
S <- rowsum(e * X, d$cl)
all.equal(V_cl, G / (G - 1) * (n - 1) / (n - k) * B %*% crossprod(S) %*% B, check.attributes = FALSE)
```

#calepin.chunk(echo: false, results: "hide")[
```r
DBI::dbDisconnect(con)
```
]
