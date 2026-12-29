#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Demeaning])
#metadata((title: "Demeaning")) <website-metadata>

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#calepin.chunk(echo: false, results: "hide")[
```r
options(width = 200)
```
]

#title()

Fixed-effect estimators remove group means: the within transformation subtracts from each variable its mean in the row's group, and least squares on the demeaned variables gives the fixed-effect slopes, without one dummy column per group. With the #link("../operations.html#groupings")[groupings] of `XtX`, the group means are grouped sums, and the transformation is written once for a data frame and for a database table. The remote examples need the duckdb package (and DBI in R).

= Data

The same data, as a data frame and as a DuckDB table: an outcome `y`, a numeric regressor `x`, and 40 clusters, each with its own intercept.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
set.seed(48)
n <- 5000
d <- data.frame(
    x = rnorm(n),
    f = sample(c("a", "b", "c"), n, TRUE),
    cl = sample(1:40, n, TRUE))
d$y <- 1 + d$x + (d$f == "b") + rnorm(40)[d$cl] + rnorm(n)

con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE))
DBI::dbWriteTable(con, "d", d)

D_mem <- design_matrix(y ~ x + f, d)
D_db  <- design_matrix(y ~ x + f, con, table = "d")
```
  ]

  #calepin.elements.tab("Python")[
```python
import duckdb
import numpy as np
import pandas as pd
import XtX
from formulaic import model_matrix
rng = np.random.default_rng(48)
n = 5000
d = pd.DataFrame({
    "x": rng.normal(size=n),
    "f": rng.choice(["a", "b", "c"], n),
    "cl": rng.integers(1, 41, n)})
d["y"] = 1 + d["x"] + (d["f"] == "b") + rng.normal(size=40)[d["cl"] - 1] + rng.normal(size=n)

con = duckdb.connect()
_ = con.execute("CREATE TABLE d AS SELECT * FROM d")

D_mem = model_matrix("~ x + f", d, materializer=XtX.FormulaicMaterializer)
D_db = model_matrix("~ x + f", con.table("d"), materializer=XtX.FormulaicMaterializer)
```
  ]
]

= Groupings

`design_groups()` codes the groups of a key: in memory from its values, remotely from the name of a column. `g$G` (`g.G` in Python) is the number of groups and `g$levels` the key value of each group, in code order. A grouping acts as the $n times G$ indicator matrix of its groups: `g %*% m` (`g @ m`) gives each row the value of its group in `m`.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
g_mem <- design_groups(D_mem, d["cl"])
g_db  <- design_groups(D_db, "cl")
g_db$G
head(g_db$levels)
```
  ]

  #calepin.elements.tab("Python")[
```python
g_mem = XtX.design_groups(D_mem, d["cl"])
g_db = XtX.design_groups(D_db, "cl")
g_db.G
g_db.levels["cl"][:5]
```
  ]
]

= Keeping group statistics in the database

For many groups, reading the means and sending them back to the database can take longer than computing them. Set `lazy` when you make the grouping. The database then joins each row to its group mean and returns only the small cross-product. The same option lets the database compute the cross-product of group sums for clustered standard errors.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
g <- design_groups(D_db, "cl", lazy = TRUE)
Z <- cbind(with(D_db, x), with(D_db, y))
M <- design_statistic(Z, "mean", by = g)
crossprod(Z - g %*% M)
S <- crossprod(g, Z)
crossprod(S)
```
  ]
  #calepin.elements.tab("Python")[
```python
g = XtX.design_groups(D_db, "cl", lazy=True)
Z = XtX.column_stack([D_db.column("x"), D_db.column("y")])
S = g.T @ Z
M = S / g.counts[:, None]
W = Z - g @ M
W.T @ W
S.T @ S
```
  ]
]

Keep the table unchanged while using a lazy grouping. By default, XtX records the key and reads levels only when needed. Inside a `design_fuse()` block the grouped operations stay lazy automatically. Use `lazy = FALSE` in R or `lazy=False` in Python to validate the key and read levels immediately. Printing or indexing the sums or means reads their values, as do `as.matrix()` and `np.asarray()`. When you demean the result again, XtX can name the previous rows in a common table expression and reuse them in the same statement. SQL Server can fall back to reading the means.

= The within transformation

A column minus its group means is `v - g %*% design_statistic(v, "mean", by = g)` in R. The within (one-way fixed effect) slope of `y` on `x` demeans both and regresses one on the other; `design_statistic(list(...), "sum")` reads the two sums it needs in one query remotely. In Python, `design_statistic()` takes a design, so the group means of a vector are `g.T @ v` divided by the group sizes `g.counts`, and `D.column()` gives the variables.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
within_slope <- function(D, g) {
    demean <- function(v) v - g %*% design_statistic(v, "mean", by = g)[, 1]
    yt <- demean(with(D, y))
    xt <- demean(with(D, x))
    s <- design_statistic(list(xy = xt * yt, xx = xt^2), "sum")
    s[["xy"]] / s[["xx"]]
}

c(memory = within_slope(D_mem, g_mem),
  duckdb = within_slope(D_db, g_db),
  lm = coef(lm(y ~ x + factor(cl), d))[["x"]])
all.equal(within_slope(D_mem, g_mem), within_slope(D_db, g_db))
```
  ]

  #calepin.elements.tab("Python")[
```python
def within_slope(D, g):
    def demean(v):
        return v - g @ ((g.T @ v) / g.counts)
    yt = demean(D.column("y"))
    xt = demean(D.column("x"))
    return (xt @ yt) / (xt @ xt)

X = np.column_stack([d["x"], pd.get_dummies(d["cl"]).to_numpy(float)])
b_lm = np.linalg.lstsq(X, d["y"].to_numpy(), rcond=None)[0][0]   # one dummy column per cluster
within_slope(D_mem, g_mem), within_slope(D_db, g_db), b_lm
```
  ]
]

`lm()` (or least squares on the dummy columns) gets the same slope from a design with one dummy column per cluster; the within transformation never forms those columns.

= Several variables, two groupings and clustered errors

`cbind()` (`XtX.column_stack()` in Python) puts columns side by side as a matrix `Z`, with the products of a matrix: `crossprod(Z)` (`Z.T @ Z`), `Z %*% b` (`Z @ b`). With two groupings, one sweep demeans by each in turn, and the sweeps are repeated until the means are zero. The rest is matrix algebra: the coefficients from the cross-products, the residuals from a product, and the variance clustered by `cl` from the sums of the scores within clusters. The function is the same in memory and in the database.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
two_way <- function(Z, g, h, sweeps = 5) {
    for (i in seq_len(sweeps)) {
        for (k in list(g, h)) {
            Z <- Z - k %*% design_statistic(Z, "mean", by = k)
        }
    }
    A <- crossprod(Z)
    b <- solve(A[-1, -1], A[-1, 1])
    e <- Z %*% c(1, -b)                                             # residuals
    S <- design_statistic(Z[, -1], "sum", by = g, weights = e[, 1]) # scores by cluster
    V <- solve(A[-1, -1])
    cbind(estimate = b, se = sqrt(diag(V %*% crossprod(S) %*% V)))
}

Z_mem <- with(d, cbind(y, x, x2 = x^2))
Z_db  <- cbind(y = with(D_db, y), x = with(D_db, x), x2 = with(D_db, x^2))
two_way(Z_mem, g_mem, design_groups(D_mem, d["f"]))
two_way(Z_db, g_db, design_groups(D_db, "f"))
```
  ]

  #calepin.elements.tab("Python")[
```python
def two_way(Z, g, h, sweeps=5):
    for i in range(sweeps):
        for k in (g, h):
            Z = Z - k @ ((k.T @ Z) / k.counts[:, None])
    A = Z.T @ Z
    b = np.linalg.solve(A[1:, 1:], A[1:, 0])
    e = Z @ np.r_[1, -b]                      # residuals
    S = g.T @ (e[:, None] * Z[:, 1:])         # scores by cluster
    V = np.linalg.inv(A[1:, 1:])
    return b, np.sqrt(np.diag(V @ S.T @ S @ V))

def columns(D):
    return XtX.column_stack([D.column("y"), D.column("x"), D.column("x") ** 2])

two_way(columns(D_mem), g_mem, XtX.design_groups(D_mem, d["f"]))
two_way(columns(D_db), g_db, XtX.design_groups(D_db, "f"))
```
  ]
]

With ordinary eager groupings outside a block, each sweep in the database is one query per grouping, and nothing but the group means comes back. A remote `Z` is computed again by each query that reads it, so the queries grow with the number of sweeps.

#calepin.chunk(echo: false, results: "hide")[
```r
DBI::dbDisconnect(con)
```
]
