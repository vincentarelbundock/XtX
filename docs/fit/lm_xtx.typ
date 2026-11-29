#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [`lm_xtx()`])
#metadata((title: "lm_xtx()")) <website-metadata>

#import "/benchmarks/bench.typ": bench, bench-table, bench-code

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

lm(mpg ~ wt + hp + factor(cyl), mtcars)
fit <- lm_xtx(mpg ~ wt + hp + factor(cyl), mtcars)
fit
```

The coefficients, covariance matrix, residual standard error and degrees of freedom agree with those of `lm()`, aliased columns included. `summary()`, `predict()`, `residuals()`, `fitted()`, `vcov()` and `logLik()` work as for `lm()`.

```r
summary(fit)
```

When many rows share a design pattern (factors and discrete numeric variables), the fit runs on the patterns, with their counts and the sums of the response, and gives the same results as the fit on every row. Fixed effects have their own page: #link("fixed_effects.html")[Fixed effects].

= Benchmark

`lm_xtx()` against `lm()` and other least squares fitters on 200,000 rows, on one thread, on top of the #link("../benchmarks.html#setup")[benchmark setup], for three models: the model with factors of the setup (119 columns, mostly dummies), ten numeric predictors (11 columns), and three of them interacting with a factor of 5 levels (27 columns). Each fitter runs at its package defaults and starts from the formula and the data, so the time includes building its matrix; every one gives the coefficients of `lm()`. `lm_xtx()` is the fastest on all three. With factors, it skips the zeros of the dummies and factors the 119 by 119 cross-product: about 10 times faster than the next fitter. With ten numeric predictors it is about 2.7 times faster than the next (the Cholesky solver of RcppEigen), and with the interactions about 2.5 times. On numeric data, part of the difference is the copy of the data that fitters building a model frame make (see the note under the chart).

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-device-width: 10,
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

#calepin.chunk(
  echo: false,
  eval: true,
  results: "render",
  fig-width: "70%",
  fig-alt-text: "Flowchart of lm_xtx() without fixed effects. The input is a design matrix with its response, a formula with a data frame, or a formula with remote data. After one pass of checks, the fit runs on the patterns of the design when rows share them, otherwise on the rows. Numeric variables far from zero are centered when that is exact. The moments X'WX, X'Wz and z'Wz are computed, then a pivoted Cholesky factorization drops aliased columns, with columns near the threshold judged from the rows. When the design is well conditioned and the residual sum of squares does not cancel, no pass over the rows follows; otherwise one refinement step corrects the coefficients from the residuals.",
)[
```mermaid
%%{init: {"htmlLabels": false, "theme": "neutral", "themeVariables": {"lineColor": "#808080", "fontSize": "14px"}, "flowchart": {"wrappingWidth": 400, "nodeSpacing": 20, "rankSpacing": 26, "padding": 10}}}%%
flowchart TD
  call["lm_xtx(y ~ x, data) or lm_xtx(design, y = )"] --> fe{"formula<br/>y ~ x | fe?"}
  fe -- yes --> fepage(["Fixed effects"])
  fe -- no --> des{"first argument<br/>a design matrix?"}
  des -- yes --> pd["The design, with y,<br/>weights and offset<br/>as vectors"]
  des -- no --> rem{"data: DBI connection<br/>or Parquet paths?"}
  rem -- no --> pm["Model frame and<br/>design, as lm()"]
  rem -- yes --> pr["Remote design; response,<br/>weights and offset as SQL<br/>(or evaluated in R, in<br/>batches, into a table)"]
  pd --> chk
  pm --> chk
  pr --> chk
  chk["One pass (one query): checks of the response<br/>and weights, number of observations"] --> cmp{"rows share<br/>design patterns?<br/>(compress)"}
  cmp -- yes --> pat["Fit on the patterns, in memory:<br/>their design, sums of weights and<br/>mean responses; the sum of<br/>squares within them kept"]
  cmp -- no --> rows["Fit on<br/>the rows"]
  pat --> ctr
  rows --> ctr
  ctr{"xtx.fe_center, a numeric<br/>variable with |mean| > sd,<br/>and an exact shift?"}
  ctr -- "yes: variables shifted,<br/>coefficients mapped<br/>back at the end" --> mom
  ctr -- no --> mom
  mom["X'WX, X'Wz and z'Wz: products with the design<br/>(rows in a database: one scan)"] --> chol["Pivoted Cholesky, columns in order: a column<br/>is aliased when its residual variance is<br/>below tol times its variance"]
  chol --> sus{"a column within<br/>rounding of that<br/>threshold?"}
  sus -- "yes: its residual variance<br/>from the rows, one pass" --> cond
  sus -- no --> cond
  cond{"κ² ≤ 1e4 and<br/>rss > 1e-6 z'Wz?"}
  cond -- yes --> nopass["No pass over the rows:<br/>rss = z'Wz − b'X'Wz"]
  cond -- no --> ref["Refinement: residuals from<br/>the rows (one pass), then<br/>a correction of b"]
  ref --> neg{"correction lowers<br/>rss by more than<br/>1e-20 rss?"}
  neg -- "yes: residuals again,<br/>one more pass" --> fit
  neg -- no --> fit
  nopass --> fit
  fit(["Fit: coefficients, covariance, rss<br/>(plus the sum of squares within patterns)"])
```
]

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
    " rows and designs from ", min(ols_res$p), " to ", max(ols_res$p), " columns. It runs outside this page, because a fair comparison needs a fresh R process for each method and design: `bench/ols/run.sh` runs it and writes `bench/ols/results.csv`, which the tables below read. The protocol:\n", sep = "")
```
]

- Two comparisons. _From formula_: every method starts from the formula and the data, as a user would. _Prebuilt_: the model matrix (or design matrix) is built before timing, and only the fit is timed.
- One thread everywhere, including the BLAS. The model frame is built exactly as `model.matrix()` builds it (option `xtx.skip_na_copy = FALSE`).
- Memory is the peak resident memory of the first call in a fresh process, so it counts every allocation, including those made in C++.
- Every result is compared with the coefficients of `lm()`, including which columns are aliased (`NA`). A method that gives a different answer is marked "no".

#calepin.chunk(echo: false, results: "hide")[
```r
bench_dir <- normalizePath(file.path(Sys.getenv("XTX_ROOT", "../.."), "bench", "ols"))
res <- read.csv(file.path(bench_dir, "results.csv"))
res$p <- as.integer(res$p)
ols_table <- function(mode) {
    x <- res[res$mode == mode, ]
    x$cell <- ifelse(is.na(x$ms), "error",
                     sprintf("%s ms, %s MB%s", format(x$ms, big.mark = ",", trim = TRUE),
                             x$MB, ifelse(x$matches_lm %in% TRUE, "", " (no)")))
    tab <- reshape(x[, c("method", "p", "cell")], idvar = "method", timevar = "p", direction = "wide")
    names(tab) <- c("Method", paste(sort(unique(x$p)), "columns"))
    tab <- tab[order(tab$Method != "xtx qr()", tab$Method), ]
    tinytable::tt(tab)
}
```
]

*From formula*

#calepin.chunk(echo: false, results: "typst")[
```r
ols_table("formula")
```
]

*Prebuilt*

#calepin.chunk(echo: false, results: "typst")[
```r
ols_table("prebuilt")
```
]

#calepin.chunk(echo: false, results: "verbatim")[
```r
cat(readLines(file.path(bench_dir, "machine.txt")), sep = "\n")
```
]

From 20 columns up, `qr()` on a design matrix is the fastest method that matches `lm()` in both comparisons, on every design with a factor. From formula, it is 1.1 to 6 times faster than the next such method, and it uses the least memory, because it never builds the dense matrix. Prebuilt, it is 1.2 to 4 times faster, though some methods need even less memory, since they read the prebuilt matrix in place. The gains are largest when most columns are factor dummies or their interactions, whose zeros the design matrix skips; with many numeric variables and one factor, `qr()` is only slightly ahead (tied prebuilt at 100 columns). On the design with 49 columns, 6 of them aliased, the only other methods that match `lm()` are `speedglm` (3 to 4 times slower) and `.lm.fit()`, the routine that `lm()` uses (6 times slower from formula, 12 times slower prebuilt); the faster alternatives return a different solution or stop with an error.

With numeric variables only, there are no zeros to skip. At 20 columns, `RcppEigen`'s Cholesky decomposition is faster from formula and tied prebuilt; at 50 and 100 columns, `qr()` is 1 to 1.3 times faster than the next method.

With 5 or 6 columns, the dense matrix is small and the gains disappear: `fixest`, which does not build a model frame, is the fastest from formula (by 2 to 5 ms) and usually uses the least memory, and `RcppEigen` is the fastest prebuilt (by 1 to 2 ms).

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

`lm_xtx()` fits a linear model on remote data with the same algorithm as in memory: with few design patterns, on the patterns with their counts and sums of the response; otherwise, from the moments `X'X` and `X'y`, computed in the database in one scan (see #link("#algorithm")[Algorithm]). Either way, the coefficients, aliased columns, covariance and residual standard error are those of `lm()` on the same rows, and `weights` names a column.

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
