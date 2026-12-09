#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [`lm_xtx()`])
#metadata((title: "lm_xtx()")) <website-metadata>

#import "/benchmarks/bench.typ": bench, bench-table, bench-code
#import "fit_diagrams.typ": fit-diagram

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#calepin.chunk(echo: false, results: "hide")[
```r
options(width = 200)
```
]

#title()

`lm_xtx()` fits a linear model like `lm()`, without the dense model matrix. The same model with both, on a dataset that comes with R:

```r
library(xtx.fit)

fit1 <- lm(mpg ~ wt + hp + factor(cyl), mtcars)
fit2 <- lm_xtx(mpg ~ wt + hp + factor(cyl), mtcars)

all.equal(coef(fit1), coef(fit2))
all.equal(vcov(fit1), vcov(fit2))
```

The coefficients, covariance matrix, residual standard error and degrees of freedom agree with those of `lm()`, aliased columns included. `summary()`, `predict()`, `residuals()`, `fitted()`, `vcov()` and `logLik()` work as for `lm()`.

When many rows share a design pattern (factors and discrete numeric variables), the fit runs on the patterns, with their counts and the sums of the response, and gives the same results as the fit on every row. Fixed effects have their own page: #link("fixed_effects.html")[Fixed effects].

= Benchmark

`lm_xtx()` against `lm()` and other least squares fitters on 200,000 rows, on one thread, on top of the #link("../performance.html#code")[benchmark setup], for three models: the model with factors of the setup (119 columns, mostly dummies), ten numeric predictors (11 columns), and three of them interacting with a factor of 5 levels (27 columns). Each fitter runs at its package defaults and starts from the formula and the data, so the time includes building its matrix; every one gives the coefficients of `lm()`.

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-device-width: 11,
  fig-device-height: 12,
  fig-alt-text: "Bar chart of the median time in milliseconds of lm_xtx(), lm() and other fitters, in three panels: a model with factors (119 columns), a model with ten numeric predictors, and three numeric predictors interacting with a factor of 5 levels.",
)[
```r
source(file.path("..", "benchmarks", "fit_chart.R"))
fit_chart("lm")
```
]

#bench-code("lm")

= Algorithm

`lm_xtx()` solves the normal equations from sums over rows (`R/lm.R` and `R/wls.R` of `xtx.fit`). The least squares core is that of the fits with #link("fixed_effects.html")[fixed effects], with none to absorb (`R/absorb.R`). The diagram follows a fit from the call down, with the conditions that the code tests.

#fit-diagram("lm")

`compress` decides between patterns and rows: `FALSE` fits the rows, `TRUE` the patterns unless every row is one, and `"auto"` (the default) the patterns when they are few. In memory, few means at most half as many patterns as rows: the search stops beyond that, and `options(xtx.dedup = FALSE)` skips it. In a database it means at most 0.1% of the rows and, for a weighted fit, a design with at least 8 numeric columns: see #link("../architecture.html#compression")[Compression]. The patterns come back to R, so a compressed fit runs in memory wherever the rows are.

$kappa$ is the condition number of the kept columns scaled to unit norm, estimated from the Cholesky factor. Up to the threshold the solution of the normal equations is accurate to about `1e-12`, and the residual sum of squares comes from the moments unless it cancels. Otherwise one refinement step corrects the coefficients from the residuals, as for fixed effects; with `options(xtx.fe_refine = )` set to a count, that many steps are always taken. When a collinear column prevents mapping the coefficients of the centered design back, the design is fitted as it is.

= Least squares

Least squares coefficients only need `X'X` and `X'y`, so `qr()` on a design matrix gives them without forming the dense matrix. With weights, use `qr(sqrt(w) * D)` and `sqrt(w) * y`.

```r
library(xtx)
D <- design_matrix(mpg ~ wt + hp + factor(cyl), mtcars)
all.equal(coef(lm(mpg ~ wt + hp + factor(cyl), mtcars)), qr.coef(qr(D), mtcars$mpg))
```

#calepin.chunk(echo: false, results: "typst")[
```r
## (the number of rows, from the results: the run sets it, OLS_BENCH_N)
ols_res <- read.csv(file.path(normalizePath(file.path(Sys.getenv("XTX_ROOT", "../.."), "bench", "ols")), "results.csv"))
ols_n <- unique(ols_res$n)[1]
cat("The benchmark below compares `qr()` on a design matrix with eight other implementations of least squares, on ",
    format(ols_n, big.mark = ",", scientific = FALSE),
    " rows and designs from ", min(ols_res$p), " to ", max(ols_res$p), " columns. It runs outside this page, because a fair comparison needs a fresh R process for each method and design: `bench/ols/run.sh` runs it and writes `bench/ols/results.csv`, which the chart below reads. The protocol:\n", sep = "")
```
]

- Every method starts from the formula and the data, as a user would, so the time includes building its matrix.
- One thread everywhere, including the BLAS. The model frame is built exactly as `model.matrix()` builds it (option `xtx.skip_na_copy = FALSE`).
- Memory is the peak resident memory of the first call in a fresh process, so it counts every allocation, including those made in C++.
- Every result is compared with the coefficients of `lm()`, including which columns are aliased (`NA`). A method that gives a different answer is marked "differs".

`qr()` on a design matrix is in green, the other methods in grey.

#calepin.chunk(echo: false, results: "hide")[
```r
bench_dir <- normalizePath(file.path(Sys.getenv("XTX_ROOT", "../.."), "bench", "ols"))
res <- read.csv(file.path(bench_dir, "results.csv"))
res$p <- as.integer(res$p)
source(file.path("..", "benchmarks", "ols_chart.R"))
```
]

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-device-width: 10,
  fig-device-height: 40,
  fig-alt-text: "Bar charts of the median time and peak memory of qr() on a design matrix and eight other least squares methods, each starting from the formula and the data, one row per design (factors, interactions, numeric variables with a factor, numeric variables, and a design with aliased columns, from 5 to 100 columns), time and memory in columns.",
)[
```r
ols_chart(res, "formula")
```
]

#calepin.chunk(echo: false, results: "verbatim")[
```r
cat(readLines(file.path(bench_dir, "machine.txt")), sep = "\n")
```
]


= On a database

The same call fits data that stay in a DuckDB table or in Parquet files (see #link("../out-of-core.html")[out-of-core data]).

```r
library(xtx)
library(xtx.fit)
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
d$k <- rpois(n, exp(0.2 * d$z))
DBI::dbWriteTable(con, "d", d)
```

`lm_xtx()` fits a linear model on data in a database with the same algorithm as in memory: with few design patterns, on the patterns with their counts and sums of the response; otherwise, from the moments `X'X` and `X'y`, computed in the database in one scan (see #link("#algorithm")[Algorithm]). Either way, the coefficients, aliased columns, covariance and residual standard error are those of `lm()` on the same rows, and `weights` names a column.

```r
fit <- lm_xtx(y ~ x + f, con, table = "d", weights = "w")
all.equal(coef(fit), coef(lm(y ~ x + f, d, weights = w)))
all.equal(vcov(fit), vcov(lm(y ~ x + f, d, weights = w)))

fit_z <- lm_xtx(y ~ factor(z) * f, con, table = "d")
fit_z
```

`weights`, `offset` and `subset` are columns, `DBI::SQL()` expressions or R expressions with a SQL translation, `offset()` terms work, and `na.action` can be `na.omit`, `na.exclude`, `na.fail` or `na.pass`, as for `lm()`. Results with one value per row are tables in the database: `fitted(fit)` (with `.fitted` and `.resid`), and `predict(fit, newdata = con, table = )`, with `se.fit`, confidence and prediction intervals, and the non-estimable cases of a rank-deficient fit, as `predict.lm()`.

```r
fit_s <- lm_xtx(y ~ x + f, con, table = "d", subset = z > 2, offset = log(w))
p <- predict(fit_s, newdata = con, table = "d", interval = "confidence")
head(as.data.frame(p))
```

Expressions with no SQL translation, such as `weights = myfun(x)` or a response `my_transform(y)`, are evaluated in R, batch by batch, into a temporary table on which the fit runs; with `engine = "auto"`, a message names the expression.

#calepin.chunk(echo: false, results: "hide")[
```r
DBI::dbDisconnect(con)
```
]
