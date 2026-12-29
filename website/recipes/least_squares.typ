#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Least squares])
#metadata((title: "Least squares")) <website-metadata>

#import "/benchmarks/bench.typ": bench-code

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#calepin.chunk(echo: false, results: "hide")[
```r
options(width = 200)
```
]

#title()

Least squares coefficients need only $X^top X$ and $X^top y$, and `XtX` computes both from the factor codes and the numeric variables, without forming the dense matrix. This page starts with a complete least squares fit, `lmXtX()`, checks it against `lm()`, and compares it with other fast implementations. The recipes that follow fit a linear model by QR and by the normal equations, with missing values, with weights, with factors of many levels and on a database.

= A complete least squares fit

Fast least squares functions return more than the coefficients: `RcppEigen::fastLmPure()`, for example, also returns their standard errors, the residuals, the fitted values, the residual standard error, the rank and the residual degrees of freedom. `lmXtX()` returns all of them, from one design, in R:

#bench-code("lmXtX")

#calepin.chunk(echo: false, results: "hide")[
```r
library(XtX)
source(file.path("..", "benchmarks", "lmXtX.R"))
```
]

On `mtcars`, it gives the same numbers as `lm()` and `summary.lm()`:

```r
f <- mpg ~ wt + hp + factor(cyl)
a <- lmXtX(f, mtcars)
fit <- lm(f, mtcars)
cbind(lmXtX = a$coefficients, lm = coef(fit))
c(coefficients = all.equal(a$coefficients, coef(fit)),
  se = all.equal(a$se, coef(summary(fit))[, "Std. Error"]),
  residuals = all.equal(a$residuals, residuals(fit), check.attributes = FALSE),
  sigma = all.equal(a$s, sigma(fit)))
```

= Against other implementations

#calepin.chunk(echo: false, results: "hide")[
```r
bench_dir <- normalizePath(file.path(Sys.getenv("XTX_ROOT", "../.."), "bench", "ols"))
res <- read.csv(file.path(bench_dir, "results.csv"))
res$p <- as.integer(res$p)
res <- res[res$mode == "formula", ]
ols_n <- unique(res$n)[1]
source(file.path("..", "benchmarks", "ols_chart.R"))
```
]

#calepin.chunk(echo: false, results: "typst")[
```r
cat("The benchmark below compares `lmXtX()` with seven other implementations of least squares: `lm()`, `speedglm::speedlm()`, `RcppEigen::fastLmPure()` with a QR and with a Cholesky decomposition, `RcppArmadillo::fastLmPure()`, `MatrixModels::glm4()` on a sparse matrix, and `fixest::feols()`. It uses ",
    format(ols_n, big.mark = ",", scientific = FALSE),
    " rows of the four kinds of data of the #link(\"../performance.html#data\")[Performance] page (many factors, mixed, few factors and numeric only), and a design with aliased columns. It runs outside this page, because a fair comparison needs a fresh R process for each method and design: `make bench-ols` runs it and writes `bench/ols/results.csv`, which the chart below reads. The protocol:\n", sep = "")
```
]

- Every method starts from the formula and the data, as a user would, so the time includes building its matrix.
- Every method computes all its results, as `lmXtX()` does: `lm()` its fit, and the others whatever they return (standard errors, residuals and so on, depending on the method). Only the coefficients are taken out, to be checked.
- One thread everywhere, including the BLAS.
- Memory is the peak resident memory of the first call in a fresh process, so it counts every allocation, including those made in C++.
- Every result is compared with the coefficients of `lm()`, including which columns are aliased (`NA`). A method that gives a different answer is marked "differs".

`lmXtX()` is in green, the other methods in grey.

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-device-width: 10,
  fig-device-height: 17,
  fig-alt-text: "Bar charts of the median time and peak memory of lmXtX() and seven other least squares methods, each starting from the formula and the data, one row per design (many factors, mixed, few factors, numeric only, and a design with aliased columns), time and memory in columns.",
)[
```r
ols_chart(res, "formula")
```
]

`lmXtX()` is the fastest method on every design, and it has the lowest peak memory: 2 to 11 MB, against 12 to 290 MB for the others. Against RcppEigen's Cholesky, which solves the same normal equations on the dense matrix, it is about 2 times faster on few factors and on the mixed data, 3 times on the numeric data, and 8 times on many factors, whose dummy columns it never forms. Against `lm()`, it is 3 to 10 times faster, and 47 times on many factors. The QR methods (`lm()`, RcppEigen's QR, RcppArmadillo) are slower than the normal equations by construction: a QR decomposition of the $n times p$ matrix does more work than a Cholesky decomposition of $X^top X$, in exchange for better accuracy when the columns are nearly collinear. On the design with aliased columns, only `lmXtX()`, `speedlm()` and `lm()` return `lm()`'s answer, with `NA` for the aliased coefficients; `MatrixModels::glm4()` stops with an error.

#calepin.chunk(echo: false, results: "verbatim")[
```r
cat(readLines(file.path(bench_dir, "machine.txt")), sep = "\n")
```
]

= Data for the recipes

The recipes below use simulated data: 200,000 rows with five numeric variables and two factors, of 10 and 5 levels, and the model `y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2` (28 columns: an intercept, the five numeric variables, and 22 factor dummies and interactions). Each recipe checks its result against `lm()`, or against NumPy on the dense matrix in Python.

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
    f2 = factor(sample(letters[1:5], n, TRUE)))            # 5 levels
fo <- y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2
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
    "f2": pd.Categorical(rng.choice(list("abcde"), n))})                         # 5 levels
fo = "y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2"
```
  ]
]

= Coefficients

In R, `qr()` on a design is the Cholesky factor of $X^top X$, with the pivoting of `lm()` for aliased columns, and `qr.coef()` solves for the coefficients. The normal equations use `design_fuse()` to request both crossproducts together. In Python, `D.crossprod()` and `D.T @ y` give the two products.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
D <- design_matrix(fo, d)
b_qr <- qr.coef(qr(D), d$y)
z <- design_fuse({ list(xtx = crossprod(D), xty = crossprod(D, d$y)) })
b_ne <- drop(solve(z$xtx, z$xty))
fit <- lm(fo, d)
c(qr = all.equal(b_qr, coef(fit)),
  normal_equations = all.equal(b_ne, coef(fit), check.attributes = FALSE))
```
  ]

  #calepin.elements.tab("Python")[
```python
D = model_matrix(fo, d, materializer=XtX.FormulaicMaterializer).rhs
y = d["y"].to_numpy()
b = np.linalg.solve(D.crossprod(), D.T @ y)
X = np.asarray(D)
np.allclose(b, np.linalg.lstsq(X, y, rcond=None)[0])
```
  ]
]

= Missing values

With missing values, the model frame drops the incomplete rows, as `model.matrix()` does, and the design has one row per complete row. `design_matrices()` keeps the design and response together. In Python, `D.index` also gives the row labels.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
d_na <- d
d_na$x3[sample(n, n / 20)] <- NA                # 5% of the rows
m <- design_matrices(fo, d_na)
nrow(m$x)
b <- qr.coef(qr(m$x), m$y)
all.equal(b, coef(lm(fo, d_na)))
```
  ]

  #calepin.elements.tab("Python")[
```python
d_na = d.copy()
d_na.loc[rng.choice(n, n // 20, replace=False), "x3"] = np.nan   # 5% of the rows
D = model_matrix(fo, d_na, materializer=XtX.FormulaicMaterializer).rhs
D.n
y = d_na["y"].loc[D.index].to_numpy()
b = np.linalg.solve(D.crossprod(), D.T @ y)
np.allclose(b, np.linalg.lstsq(np.asarray(D), y, rcond=None)[0])
```
  ]
]

Without missing values, `design_matrix()` builds the model frame without the copy of the whole data that `na.omit()` makes when it drops nothing. With missing values, the rows must be subset, so that part of the gain disappears: see the last task of the #link("../index.html")[introduction].

= Weights

The weighted equations require $X^top W X$ and $X^top W y$. #link("../fused-operations.html")[`design_fuse()`] computes the requested products together.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
w <- runif(n, 0.5, 2)
D <- design_matrix(fo, d)
m <- design_fuse({ list(xtwx = crossprod(D, w * D), xtwy = crossprod(w * D, d$y)) })
b <- drop(solve(m$xtwx, m$xtwy))
all.equal(b, coef(lm(fo, d, weights = w)), check.attributes = FALSE)
```
  ]

  #calepin.elements.tab("Python")[
```python
w = rng.uniform(0.5, 2, n)
D = model_matrix(fo, d, materializer=XtX.FormulaicMaterializer).rhs
y = d["y"].to_numpy()
with XtX.design_fuse() as m:
    m.output(xtwx=D.crossprod(weights=w), xtwy=D.T @ (w * y))
b = np.linalg.solve(m["xtwx"], m["xtwy"]).ravel()
X = np.asarray(D)
np.allclose(b, np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0])
```
  ]
]

= Wide factors: a sparse Gram

With a factor of thousands of levels (firms, workers, products), $X^top X$ is mostly zeros: each row has one entry per factor, and the dense $p times p$ product of 20,000 columns takes 3.2 GB. The sparse matrix of the design, `as(D, "CsparseMatrix")` in R and `D.to_sparse()` in Python, is built from each row's non-zero entries, in time proportional to their number, without the dense matrix. Its Gram stays sparse, and a sparse Cholesky factorization solves the normal equations. In R, `Matrix::solve()` on the symmetric `dsCMatrix` that `crossprod()` returns uses CHOLMOD, and `Matrix::Cholesky()` keeps the factor for several right-hand sides. In Python, `scipy.sparse.linalg.spsolve()` uses SuperLU; `sksparse.cholmod.cholesky()` (the scikit-sparse package) gives CHOLMOD when it is installed.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(Matrix)
set.seed(1)
m <- 2e5
dw <- data.frame(
    y = rnorm(m), x = rnorm(m),
    firm = factor(sample(10000, m, TRUE)),      # 10,000 levels
    year = factor(sample(2001:2020, m, TRUE)))  # 20 levels
D <- design_matrix(y ~ x + firm + year, dw)
S <- as(D, "CsparseMatrix")          # n x p dgCMatrix
G <- crossprod(S)                    # sparse X'X (dsCMatrix)
b <- solve(G, crossprod(S, dw$y))    # sparse Cholesky (CHOLMOD)
max(abs(crossprod(S, dw$y - S %*% b)))  # the normal equations hold

w <- runif(m, 0.5, 2)
Sw <- sqrt(w) * S                    # the rows scaled: still sparse
bw <- solve(crossprod(Sw), crossprod(Sw, sqrt(w) * dw$y))
max(abs(crossprod(S, w * (dw$y - S %*% bw))))
```
  ]

  #calepin.elements.tab("Python")[
```python
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
rng = np.random.default_rng(1)
m = 200_000
dw = pd.DataFrame({
    "y": rng.normal(size=m), "x": rng.normal(size=m),
    "firm": pd.Categorical(rng.integers(0, 10_000, m)),     # 10,000 levels
    "year": pd.Categorical(rng.integers(2001, 2021, m))})   # 20 levels
D = model_matrix("~ x + firm + year", dw, materializer=XtX.FormulaicMaterializer)
S = D.to_sparse()                    # n x p CSC matrix
G = (S.T @ S).tocsc()                # sparse X'X
y = dw["y"].to_numpy()
b = spsolve(G, S.T @ y)
np.abs(S.T @ (y - S @ b)).max()      # the normal equations hold

w = rng.uniform(0.5, 2, m)
Gw = (S.T @ sp.diags(w) @ S).tocsc()  # X'WX, still sparse
bw = spsolve(Gw, S.T @ (w * y))
np.abs(S.T @ (w * (y - S @ bw))).max()
```
  ]
]

Measured on 1,000,000 rows with 20,000 firms and 30 years (20,030 columns), on an AMD Ryzen AI 7 PRO 450 with 8 threads: the sparse matrix takes 0.03 s in R and 0.02 s in Python, its Gram 0.25 s and 0.19 s, and the whole fit (matrix, Gram and sparse solve) 0.8 s in R and 0.3 s in Python. The dense $X^top X$ from `crossprod(D)` takes 2.0 s and 0.7 s and holds 3.2 GB, and solving it took 25 s with NumPy's OpenBLAS (on one thread). Before `XtX` built the sparse matrix from the rows' entries, the conversion alone took 48 s in R and 49 s in Python on this design.

= On a database

A design on a DuckDB table computes $X^top X$ and $X^top y$ in the database: the data stay there, and only the two small products come back. The remote examples need the DBI and duckdb packages in R, and duckdb in Python. In Python, `D.T @ "y"` takes the name of a column of the table, as `crossprod(D, "y")` does in R.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
con <- DBI::dbConnect(duckdb::duckdb(shared_home = FALSE))
set.seed(1)
m <- 10000
db <- data.frame(x = rnorm(m), f = sample(c("a", "b", "c"), m, TRUE))
db$y <- db$x + (db$f == "b") + rnorm(m)
DBI::dbWriteTable(con, "d", db)

D <- design_matrix(y ~ x + f, con, table = "d")
z <- design_fuse({ list(xtx = crossprod(D), xty = crossprod(D, with(D, y))) })
b <- drop(solve(z$xtx, z$xty))
all.equal(b, coef(lm(y ~ x + f, db)), check.attributes = FALSE)
```
  ]

  #calepin.elements.tab("Python")[
```python
import duckdb
con = duckdb.connect()
rng = np.random.default_rng(1)
m = 10000
db = pd.DataFrame({"x": rng.normal(size=m), "f": rng.choice(["a", "b", "c"], m)})
db["y"] = db["x"] + (db["f"] == "b") + rng.normal(size=m)
_ = con.register("db", db)
_ = con.execute("CREATE TABLE d AS SELECT * FROM db")

D = model_matrix("~ x + f", con, materializer=XtX.FormulaicMaterializer,
                 materializer_params={"table": "d"})
b = np.linalg.solve(D.crossprod(), D.T @ "y")
X = np.asarray(model_matrix("~ x + f", db, materializer=XtX.FormulaicMaterializer))
np.allclose(b, np.linalg.lstsq(X, db["y"].to_numpy(), rcond=None)[0])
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

The #link("standard_errors.html#on-a-database")[Standard errors] recipes continue from these coefficients to robust and clustered standard errors on the same kind of table.
