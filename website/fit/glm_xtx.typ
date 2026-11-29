#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [`glm_xtx()`])
#metadata((title: "glm_xtx()")) <website-metadata>

#import "/benchmarks/bench.typ": bench, bench-table, bench-code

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

glm(breaks ~ wool + tension, poisson, warpbreaks)
fit <- glm_xtx(breaks ~ wool + tension, poisson, warpbreaks)
fit
```

The iterations are those of `glm.fit()`, step for step (starting values, step halving, convergence rule, warnings), so the coefficients, covariance matrix, deviances, AIC and number of iterations agree with those of `glm()`.

```r
summary(fit)
```

Rows that share a design pattern and an offset share their fitted value, so the fit runs on the patterns: here, 6 patterns for 54 rows.

The families are those of `stats` (binomial, Poisson, Gaussian, Gamma, inverse Gaussian and the quasi families) with their standard links. Every option of `glm_xtx()` also works on remote data (see #link("../out-of-core.html")[out-of-core data]), which is why `subset`, `etastart`, `mustart` and standard errors of predictions are not offered. Fixed effects have their own page: #link("fixed_effects.html")[Fixed effects].

= Benchmark

`glm_xtx()` against `glm()` and other GLM fitters, a logistic regression on 200,000 rows, on one thread, on top of the #link("../benchmarks.html#setup")[benchmark setup], for three models: the model with factors of the setup (119 columns, mostly dummies), ten numeric predictors (11 columns), and three of them interacting with a factor of 5 levels (27 columns). Each fitter starts from the formula and the data. Coefficients are compared with those of `glm()` to $10^(-6)$, the accuracy its convergence rule leaves; "differs" marks a fitter beyond. With factors, `glm_xtx()` computes the weighted cross-product of each iteration from sums over rows, without the dummies: it is the fastest, 1.6 times faster than MatrixModels (whose coefficients differ) and 10 times faster than the others. With ten numeric predictors the fitters that solve through the cross-product are close. With the interactions, `glm_xtx()` is the fastest, ahead of speedglm and about 2.5 times faster than `glm()`.

#calepin.chunk(
  echo: false,
  results: "render",
  fig-width: "100%",
  fig-device-width: 10,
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

#calepin.chunk(
  echo: false,
  eval: true,
  results: "render",
  fig-width: "60%",
  fig-alt-text: "Flowchart of glm_xtx() without fixed effects. Numeric variables far from zero are centered once for the fit. After one pass of checks, the units of the loop are the patterns of rows that share a design pattern and an offset, when there are few and their starting values are valid, otherwise the rows. Each iteration computes working weights and responses, a weighted least squares step, then the linear predictor and the deviance; a deviance that is not finite triggers step halving, and the loop ends when the deviance converges or after maxit iterations. Sums over the rows at the solution complete the fit.",
)[
```mermaid
%%{init: {"htmlLabels": false, "theme": "neutral", "themeVariables": {"lineColor": "#808080", "fontSize": "14px"}, "flowchart": {"wrappingWidth": 400, "nodeSpacing": 20, "rankSpacing": 26, "padding": 10}}}%%
flowchart TD
  call["glm_xtx(y ~ x, family, data)"] --> fe{"formula<br/>y ~ x | fe?"}
  fe -- yes --> fepage(["Fixed effects"])
  fe -- no --> inp["Design, response, weights and offset:<br/>vectors in memory, SQL for remote data"]
  inp --> ctr{"no start, xtx.fe_center,<br/>a numeric variable with<br/>|mean| > sd, exact shift?"}
  ctr -- "yes: shifted once<br/>for the fit" --> chk
  ctr -- no --> chk
  chk["One pass (one query): checks of the family,<br/>sums of the weights and responses"] --> cmp{"rows share a design<br/>pattern and an offset?<br/>(compress)"}
  cmp -- yes --> pat["Patterns, in memory: design, sums of<br/>prior weights, mean responses; the part<br/>of the deviance they leave out"]
  pat --> ok{"that part finite, and<br/>their starting values<br/>valid?"}
  ok -- no --> rows
  cmp -- no --> rows["Units:<br/>the rows"]
  ok -- "yes: units, the patterns" --> work
  rows --> work
  work["Working weights and responses at the linear predictor<br/>(first: the starting means of the family, or start)"] --> wls["Weighted least squares step, as lm_xtx(): X'WX and X'Wz,<br/>pivoted Cholesky (tol 1e-9); a pass over the rows<br/>to refine only when badly conditioned"]
  wls --> dev["Linear predictor, fitted means, deviance"]
  dev --> bad{"deviance not finite,<br/>or means not valid?"}
  bad -- "yes: step halving" --> conv
  bad -- no --> conv
  conv{"|Δdev| / (0.1 + |dev|)<br/>< epsilon, or maxit<br/>iterations?"}
  conv -- no --> work
  conv -- yes --> fin["Sums over the rows at the solution: Pearson statistic,<br/>null deviance, log-likelihood of the AIC"]
  fin --> fit(["Fit"])
```
]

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
