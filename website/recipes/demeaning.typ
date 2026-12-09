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

Fixed-effect estimators remove group means: the within transformation subtracts from each variable its mean in the row's group, and least squares on the demeaned variables gives the fixed-effect slopes, without one dummy column per group. With the #link("../operations.html#groupings")[groupings] of `XtX`, the group means are grouped sums, and the transformation is written once for a data frame and a database table. The examples are in R: the Python package has no columns or groupings. The remote examples need the DBI and duckdb packages.

= Data

The same data, as a data frame and as a DuckDB table: an outcome `y`, a numeric regressor `x`, and 40 clusters, each with its own intercept.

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

= Groupings

`design_groups()` codes the groups of a key: in memory from its values, remotely from the name of a column. `g$G` is the number of groups and `g$levels` the key value of each group, in code order. A grouping acts as the $n times G$ indicator matrix of its groups, so `g %*% m` gives each row the value of its group in `m`.

```r
g_mem <- design_groups(D_mem, d["cl"])
g_db  <- design_groups(D_db, "cl")
g_db$G
head(g_db$levels)
```

= The within transformation

A column minus its group means is `v - g %*% design_statistic(v, "mean", by = g)`. The within (one-way fixed effect) slope of `y` on `x` demeans both and regresses one on the other; `design_statistic(list(...), "sum")` reads the two sums it needs in one query remotely.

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

`lm()` gets the same slope from a design with one dummy column per cluster; the within transformation never forms those columns.

#calepin.chunk(echo: false, results: "hide")[
```r
DBI::dbDisconnect(con)
```
]
