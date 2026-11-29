#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [`glm_xtx()`])
#metadata((title: "glm_xtx()")) <website-metadata>

#import "/benchmarks/bench.typ": bench, bench-table, bench-code
#import "fit_diagrams.typ": fit-diagram

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#calepin.chunk(echo: false, results: "hide")[
```r
options(width = 200)
```
]

#title()

`glm_xtx()` fits a generalized linear model like `glm()`, without the dense model matrix. The same model with both, on a dataset that comes with R:

```r
library(xtx.fit)

fit1 <- glm(breaks ~ wool + tension, poisson, warpbreaks)
fit2 <- glm_xtx(breaks ~ wool + tension, poisson, warpbreaks)

all.equal(coef(fit1), coef(fit2))
all.equal(deviance(fit1), deviance(fit2))
```

The iterations are those of `glm.fit()`, step for step (starting values, step halving, convergence rule, warnings), so the coefficients, deviances, AIC and number of iterations agree with those of `glm()`. The covariance matrix agrees to the accuracy of the convergence rule (here a relative difference of $4 dot 10^(-6)$): `glm()` computes it from the working weights of its last iteration, `glm_xtx()` at the solution, where it equals that of `glm()` with a tight `epsilon`.

Rows that share a design pattern and an offset share their fitted value, so the fit runs on the patterns: here, 6 patterns for 54 rows.

The families are those of `stats` (binomial, Poisson, Gaussian, Gamma, inverse Gaussian and the quasi families) with their standard links. Every option of `glm_xtx()` also works on remote data (see #link("../out-of-core.html")[out-of-core data]), which is why `subset`, `etastart`, `mustart` and standard errors of predictions are not offered. Fixed effects have their own page: #link("fixed_effects.html")[Fixed effects].

= Benchmark

`glm_xtx()` against `glm()` and other GLM fitters, a logistic regression on 200,000 rows, on one thread, on top of the #link("../benchmarks.html#setup")[benchmark setup], for three models: the model with factors of the setup (119 columns, mostly dummies), ten numeric predictors (11 columns), and three of them interacting with a factor of 5 levels (27 columns). Each fitter runs at its package defaults and starts from the formula and the data. Coefficients are compared with those of `glm()` to $10^(-6)$, the accuracy its convergence rule leaves; "differs" marks a fitter beyond.

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-device-width: 11,
  fig-device-height: 12,
  fig-alt-text: "Bar chart of the median time in milliseconds of glm_xtx(), glm() and other fitters, in three panels: a model with factors (119 columns), a model with ten numeric predictors, and three numeric predictors interacting with a factor of 5 levels.",
)[
```r
source(file.path("..", "benchmarks", "fit_chart.R"))
fit_chart("glm")
```
]

#bench-code("glm")

= Algorithm

`glm_xtx()` runs the loop of `glm.fit()` on columns: the response, the weights, the linear predictor and the working weights are vectors in memory and SQL expressions in a database (`R/glm.R` of `xtx.fit`). Each iteration is a weighted least squares fit, solved as #link("lm_xtx.html#algorithm")[`lm_xtx()`] solves it.

#fit-diagram("glm")

The units of the loop are the patterns or the rows. `compress = FALSE` takes the rows, `TRUE` the patterns unless every row is one, and `"auto"` (the default) the patterns when they are few: in memory at most half as many as rows, in a database at most 20% of the rows (see #link("../architecture.html#compression")[Compression]). A pattern carries the sum of the prior weights and the mean response of its rows, which give its working weight and response at every iteration. The part of the deviance that the patterns leave out does not depend on the coefficients: it is a sum over the rows, computed once. When that sum is not finite, or the starting values of the patterns are not valid, the fit runs on the rows.

On rows in a database, an iteration is a few queries: the checks of the working weights, one scan for `X'WX` and `X'Wz`, and the deviance. On patterns the iterations run in memory, and the database is read again only for the sums at the solution.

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

`glm_xtx()` takes remote data as `lm_xtx()` does, with `weights` and `offset` naming columns. With few design patterns, one `GROUP BY` returns each pattern with the sums of its weights and responses, and the iterations run in memory; sums over the rows then complete the deviance, the AIC and the dispersion. Otherwise, each iteration computes the linear predictor, the working weights and responses, `X'WX` and `X'Wz` in the database (the family and link are translated to SQL). Either way, the results are those of `glm()` on the same rows.

```r
d2 <- transform(d, k = rpois(n, exp(0.2 * z)), yb = as.integer(y > 5))
DBI::dbWriteTable(con, "d2", d2)
fit <- glm_xtx(k ~ x + f, poisson, con, table = "d2")
all.equal(coef(fit), coef(glm(k ~ x + f, poisson, d2)))
fit$method

fit_z <- glm_xtx(yb ~ factor(z) * f, binomial, con, table = "d2")
all.equal(coef(fit_z), coef(glm(yb ~ factor(z) * f, binomial, d2)))
fit_z$method
```

`predict(fit, newdata = con, table = , type = "response")` scores in the database, and `fitted(fit)` and `residuals(fit, type = )` return tables with `.fitted` (and `.resid`) columns next to the columns of the data.

#calepin.chunk(echo: false, results: "hide")[
```r
DBI::dbDisconnect(con)
```
]
