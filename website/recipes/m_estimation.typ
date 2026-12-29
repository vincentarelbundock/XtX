#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [M-estimation])
#metadata((title: "M-estimation")) <website-metadata>

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#calepin.chunk(echo: false, results: "hide")[
```r
options(width = 200)
```
]

#title()

An M-estimator, such as Huber's robust regression, is fitted by iteratively reweighted least squares: each step computes the residuals, turns them into weights, and solves a weighted least squares problem. Every step is a product, a column or a weighted crossproduct of the design, so the whole estimator is written once with the #link("../operations.html#columns")[columns] of `XtX` and runs on a data frame and on a database table. The remote examples need the DBI and duckdb packages in R, and duckdb in Python. The Python code is the same on both, because a remote column and a NumPy vector are used in the same expressions; the one difference is that Python has no `pmin()` of columns, so the Huber weight `min(1, c / |e|)` is written `c / max(c, |e|)` with `max(a, b) = (a + b + |a - b|) / 2`.

For an in-memory objective with a fixed Huber cutoff, there is also `row_kernel("huber", y, delta = cutoff)`. See #link("../fused-operations.html")[Fused operations] for evaluating a loss and its derivatives in one call.

= Data

The same data, as a data frame and as a DuckDB table: an outcome `y` with a few gross outliers, and a numeric and a categorical regressor.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
set.seed(48)
n <- 5000
d <- data.frame(
    x = rnorm(n),
    f = sample(c("a", "b", "c"), n, TRUE))
d$y <- 1 + d$x + (d$f == "b") + rnorm(n)
out <- sample(n, 50)
d$y[out] <- d$y[out] + 20                     # 50 gross outliers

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
import duckdb
import XtX
from formulaic import model_matrix
rng = np.random.default_rng(48)
n = 5000
d = pd.DataFrame({"x": rng.normal(size=n), "f": rng.choice(["a", "b", "c"], n)})
d["y"] = 1 + d.x + (d.f == "b") + rng.normal(size=n)
out = rng.choice(n, 50, replace=False)
d.loc[out, "y"] += 20                         # 50 gross outliers

con = duckdb.connect()
con.register("d_df", d)
con.execute("CREATE TABLE d AS SELECT * FROM d_df")

D_mem = model_matrix("~ x + f", d, materializer=XtX.FormulaicMaterializer)
D_db = model_matrix("~ x + f", con, materializer=XtX.FormulaicMaterializer,
                 materializer_params={"table": "d"})
```
  ]
]

= Huber regression

The loop starts from least squares. Each step scales the residuals by their median absolute deviation, gives the rows with large residuals the Huber weights `pmin(1, k * s / abs(e))`, and solves the weighted normal equations, until the coefficients stop changing. In R, `with(D, ..., compute = TRUE)` stores the residuals in a temporary table, since they are used several times (in memory it returns the vector). The median of the residuals is computed in R or NumPy, from their values (`np.asarray(e)` reads the residuals of a remote column).

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
huber <- function(D, k = 1.345, tol = 1e-8, maxit = 50) {
    y <- with(D, y)
    z <- design_products(D, y = y, outputs = c("xtx", "xty"))
    b <- drop(solve(z$xtx, z$xty))                        # least squares start
    for (it in seq_len(maxit)) {
        e <- with(D, y - drop(D %*% b), compute = TRUE)
        s <- median(abs(as.vector(e))) / 0.6745           # MAD scale
        w <- with(D, pmin(1, k * s / abs(e)))             # Huber weights
        z <- design_products(D, y = y, w = w, outputs = c("xtwx", "xtwy"))
        b1 <- drop(solve(z$xtwx, z$xtwy))
        if (max(abs(b1 - b)) < tol) break
        b <- b1
    }
    list(coef = b1, scale = s, iterations = it)
}

h_mem <- huber(D_mem)
h_db  <- huber(D_db)
h_db
all.equal(h_mem, h_db)
```
  ]

  #calepin.elements.tab("Python")[
```python
def huber(D, k=1.345, tol=1e-8, maxit=50):
    y = D.column("y")
    b = np.linalg.solve(D.crossprod(), D.T @ y)            # least squares start
    for it in range(1, maxit + 1):
        e = D.column("y") - D @ b
        c = k * np.median(np.abs(np.asarray(e))) / 0.6745  # k times the MAD scale
        w = 2 * c / (c + abs(e) + abs(c - abs(e)))         # Huber weights min(1, c / |e|)
        b1 = np.linalg.solve(D.crossprod(weights=w), D.T @ (w * y))
        if np.max(np.abs(b1 - b)) < tol:
            break
        b = b1
    return {"coef": b1, "scale": float(c / k), "iterations": it}

h_mem = huber(D_mem)
h_db = huber(D_db)
h_db
np.allclose(h_mem["coef"], h_db["coef"], rtol=1e-10)
```
  ]
]

In R, the same estimator in `MASS::rlm()`, with the same tuning constant and scale, gives the same coefficients:

```r
r <- MASS::rlm(y ~ x + f, d, k = 1.345, scale.est = "MAD", acc = 1e-10, maxit = 100)
all.equal(h_db$coef, coef(r))
```

Least squares is pulled by the outliers; the Huber fit stays near the fit on the data without them:

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
rbind(least_squares = coef(lm(y ~ x + f, d)),
      huber = h_db$coef,
      without_outliers = coef(lm(y ~ x + f, d[-out, ])))
```
  ]

  #calepin.elements.tab("Python")[
```python
def coefs(data):
    D = model_matrix("~ x + f", data, materializer=XtX.FormulaicMaterializer)
    return np.linalg.solve(D.crossprod(), D.T @ D.column("y"))

pd.DataFrame({"least_squares": coefs(d), "huber": h_db["coef"],
              "without_outliers": coefs(d.drop(index=out))},
             index=D_mem.columns).T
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
