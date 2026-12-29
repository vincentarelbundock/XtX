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

Fixed-effect estimators remove group means: the within transformation subtracts from each variable its mean in the row's group, and least squares on the demeaned variables gives the fixed-effect slopes, without one dummy column per group. With the #link("../operations.html#groupings")[groupings] of `XtX`, the group means are grouped sums, and the transformation is written once for a data frame and, in R, for a database table. The remote examples need the DBI and duckdb packages. In Python, groupings are available in memory only (see #link("../operations.html#r-and-python")[R and Python]).

= Data

The same data, as a data frame and, in R, as a DuckDB table: an outcome `y`, a numeric regressor `x`, and 40 clusters, each with its own intercept.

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

D = model_matrix("~ x + f", d, materializer=XtX.FormulaicMaterializer)
```
  ]
]

= Groupings

`design_groups()` codes the groups of a key: in memory from its values, in R remotely from the name of a column. `g$G` (`g.G` in Python) is the number of groups and `g$levels` the key value of each group, in code order. A grouping acts as the $n times G$ indicator matrix of its groups: `g %*% m` (`g @ m`) gives each row the value of its group in `m`.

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
g = XtX.design_groups(D, d["cl"])
g.G
g.levels["cl"][:5]
```
  ]
]

= The within transformation

A column minus its group means is `v - g %*% design_statistic(v, "mean", by = g)` in R. The within (one-way fixed effect) slope of `y` on `x` demeans both and regresses one on the other; `design_statistic(list(...), "sum")` reads the two sums it needs in one query remotely. In Python, `design_statistic()` takes a design, so the group means of a vector are `g.T @ v` divided by the group sizes, and `D.column()` gives the variables.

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
    size = g.T @ np.ones(D.n)
    def demean(v):
        return v - g @ ((g.T @ v) / size)
    yt = demean(D.column("y"))
    xt = demean(D.column("x"))
    return (xt @ yt) / (xt @ xt)

X = np.column_stack([d["x"], pd.get_dummies(d["cl"]).to_numpy(float)])
b_lm = np.linalg.lstsq(X, d["y"].to_numpy(), rcond=None)[0][0]   # one dummy column per cluster
within_slope(D, g), b_lm
```
  ]
]

`lm()` (or least squares on the dummy columns) gets the same slope from a design with one dummy column per cluster; the within transformation never forms those columns.

#calepin.chunk(echo: false, results: "hide")[
```r
DBI::dbDisconnect(con)
```
]
