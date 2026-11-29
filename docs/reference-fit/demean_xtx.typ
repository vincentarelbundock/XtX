#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: "Demean variables on fixed effects")
#metadata((
  title: "demean_xtx",
  pagetitle: "Demean variables on fixed effects — demean_xtx",
  aliases: ("demean_xtx",),
  "source-files": ("R/demean.R",),
)) <website-metadata>

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#calepin.chunk(echo: false, results: "hide")[
```r
library(xtx)
library(xtx.fit)
```
]

= Demean variables on fixed effects

== Description

`demean_xtx()` centers the columns of `X` on the fixed effects `f`: it returns the residuals of the \(weighted\) least squares projection of each column on the dummies of all the fixed effects, as #link("https://rdrr.io/pkg/fixest/man/demean.html")[`fixest::demean()`] does, by the direct solver of the fits with fixed effects of this package instead of alternating projections\. The same function serves users \(fixed effects of any type, missing values removed\) and packages \(`coded = TRUE`: fixed effects already coded as integers, no checks beyond those that cost no more than a pass over the codes; `details = TRUE`: a list of fixed form with the number of passes, the measured error of each column and, with `fixef = TRUE`, the values of the fixed effects\)\.

== Usage

```r
#| eval: false
demean_xtx(
  X,
  f,
  weights = NULL,
  tol = 1e-10,
  iter = 10L,
  na.rm = TRUE,
  as.matrix = is.atomic(X),
  coded = FALSE,
  counts = NULL,
  fixef = FALSE,
  details = FALSE,
  nthreads = NULL,
  ...
)
```

== Arguments

#table(
  columns: 2,
  table.header([Argument], [Description]),
  [`X`], [The variables to demean: a numeric vector or matrix, or a data frame or list of numeric vectors and matrices with the same number of rows \(integer inputs are converted to double, a copy\)\.],
  [`f`], [The fixed effects, one value per row of `X`\. With `coded = FALSE`: a vector, matrix, data frame or list, one fixed effect per column or element, of any type\. With `coded = TRUE`: an integer vector or a list of integer vectors, one per fixed effect, with codes in `1..G_k` and no `NA` \(an error otherwise\)\.],
  [`weights`], [`NULL` or a numeric vector of non-negative weights, one per row\.],
  [`tol`], [The relative accuracy of the demeaned columns \(see #emph[Accuracy]\)\.],
  [`iter`], [The maximal number of correction passes\. With `iter = 0` the columns are those of the first solve and their error is not measured \(two passes over the rows and one solve; `tol` is not used\)\.],
  [`na.rm`], [With `coded = FALSE`: rows that cannot be used \(see #emph[Rows]\) are removed from the result \(`TRUE`\) or kept as rows of `NA` \(`FALSE`\)\. Not used with `coded = TRUE`\.],
  [`as.matrix`], [Return one matrix \(`TRUE`\) or a result with the shape of `X` \(`FALSE`\); see #emph[The shape of the result]\.],
  [`coded`], [`FALSE` \(the default\): `f` holds fixed effects of any type, coded here, and rows with missing values are looked for\. `TRUE`: `f` holds integer codes and the caller guarantees complete rows\.],
  [`counts`], [With `coded = TRUE`: `NULL`, or a list with, for each fixed effect, the number of rows of each of its levels \(a vector of length `G_k`, whose sum is the number of rows\)\. When given, `G_k` is its length \(else the largest code\), and the rows per level are not counted again \(unweighted only: with `weights`, the weights per level are summed whatever `counts`\)\. Must be `NULL` with `coded = FALSE`\.],
  [`fixef`], [Return the values of the fixed effects \(see #emph[The values of the fixed effects]\)\. Needs `details = TRUE`\.],
  [`details`], [`FALSE` \(the default\): the demeaned values alone\. `TRUE`: a list of fixed form \(see #emph[Value]\)\.],
  [`nthreads`], [`NULL` for the threads of 'xtx' \(option `xtx.threads`\), or a number of threads for this call, as in #link("https://rdrr.io/pkg/xtx/man/design_threads.html")[`xtx::design_threads()`]\. The columns are independent: the result does not depend on it\.],
  [`...`], [Not used: an error, so that arguments of `fixest::demean()` that are not supported do not pass silently\.],
)

== Value

With `details = FALSE`, the demeaned values \(see #emph[The shape of the result]\)\. With `details = TRUE`, a list with, always, the elements

- `x`: the demeaned values, as with `details = FALSE`;
- `fixef`: `NULL`, or with `fixef = TRUE` a list with one `G_k x p` matrix per fixed effect \(named as `f`\), its columns named as those of `x` with `as.matrix = TRUE`;
- `passes`: the passes over the rows \(the sums, and each write of the demeaned values\), the same for every column \(they are solved together\);
- `solves`: the solves of the system of the fixed effects;
- `converged`: `TRUE` when every column reached `tol` \(`NA` with `iter = 0`\);
- `error`: for each column, in order, the root mean square of its measured error relative to the root mean square of the demeaned column \(or to the rounding of the column, when the fixed effects absorb it\); 0 when its sums are at their rounding; `NA` with `iter = 0`;
- `removed`: the indices of the rows of `X` not used \(`integer(0)` with `coded = TRUE`\)\.

== Details

#strong[Method\.] One pass over the rows sums the columns within the levels of each fixed effect; the system of the fixed effects is solved for all the columns at once \(the largest fixed effect is eliminated, the others are solved by a Cholesky factorization or by preconditioned conjugate gradients, as in #link("lm_xtx.typ")[`lm_xtx()`]\); a second pass subtracts the values of the fixed effects from the columns and, at the same time, sums the result within levels\. Those sums would be zero in exact arithmetic\. They measure the error left by rounding and by the solver: one more solve, with the same factorization or preconditioner, turns them into the size of the error and into its correction, subtracted in a further pass when the error is above `tol` \(and then measured again\)\. The time depends little on how the fixed effects are connected, where alternating projections can take hundreds of iterations\.

#strong[Accuracy\.] `tol` bounds the error of the result, not the size of the last step: a column is done when the root mean square of its measured error is below `tol` times the root mean square of the demeaned column, or when its sums within levels are zero up to rounding \(there is then nothing left to measure\)\. A column that the fixed effects absorb \(its exact demeaned values are zero\) is measured against the rounding of its values instead: `tol` times `max(rms(E), eps * rms(X))`, `E` the demeaned column and `X` the column\. The corrections are subtracted from the demeaned values, so the accuracy is relative to the demeaned column even when the column is far from zero or its fixed effects are much larger than what is left\. In `fixest::demean()`, `tol` bounds the change of the fixed-effect coefficients in the last iteration, which can be far from the error when convergence is slow\. When `tol` is not reached, `demean_xtx()` warns, unless `details = TRUE` \(the result then says so in `converged` and `error`\)\.

#strong[The shape of the result\.] It follows `X` and `as.matrix`, never anything else\. With `as.matrix = FALSE` the result has the shape of `X`: a vector for a vector, a matrix \(with the column names\) for a matrix, a data frame for a data frame, a list \(with the names, each element a vector or a matrix as in `X`\) for a list\. With `as.matrix = TRUE` it is one matrix with a column per column of `X`, in order, named as #link("https://rdrr.io/r/base/cbind.html")[`cbind()`] names them: the names of the vectors and the column names of the matrices of a list or data frame \(a vector `X` gives one column without a name\)\. The default, `as.matrix = is.atomic(X)`, is that of `fixest::demean()`: a matrix for a vector or a matrix, a data frame or list for a data frame or list\. A package that demeans a response and regressors together passes `X = list(y, X)`, without a copy into one matrix, and gets back a list of a vector and a matrix \(with `as.matrix = FALSE`, or by default\)\.

#strong[Rows, missing values and weights\.] With `coded = FALSE`, rows with a missing or non-finite value in `X`, a missing value in `f`, or a missing or infinite weight are removed \(`na.rm = TRUE`\) or returned as rows of `NA` \(`na.rm = FALSE`\)\. Rows with a zero weight are kept, as in `fixest`: their demeaned values are their values less the fixed effects estimated on the other rows\. With `coded = TRUE` the caller guarantees complete rows: `X` and `weights` must not hold missing or infinite values \(an error when the sums of squares of `X` are not finite, without saying which rows\), no row is removed, and rows with a zero weight are kept\.

#strong[Levels without weight\.] In both modes, a level of a fixed effect whose weights are all zero \(or, with `coded = TRUE`, a level `1..G_k` without a row\) is kept, as in `fixest` \(whose `feglm()` can give such levels to `demean()`\)\. Its fixed effect is not defined: it does not enter the weighted normal equations, which any value solves\. It is set to 0, as `fixest` sets it, and the demeaned values of its rows are their values less the fixed effects of their other levels \(with one fixed effect, their values\)\. With two or more fixed effects, those other fixed effects are known only up to the normalization \(see #emph[The values of the fixed effects]\), and so are the demeaned values of these rows: they differ from those of `fixest`, whose normalization is another, by a constant within each connected component \(the difference of the two normalizations of the fixed effect of the level without weight\)\. The demeaned values of the other rows do not depend on the normalization\.

#strong[The values of the fixed effects] \(`fixef = TRUE`\) are, for each fixed effect, a `G_k x p` matrix `A_k` \(`p` the columns of `X`\) such that, on the rows used, `X - E = sum_k A_k[codes_k, ]` for every column \(`E` the demeaned values; rows of zero weight included\)\. They are not unique: the normalization is that of the solver\. The fixed effect with the most levels \(the first of them on ties\) has no reference; for each other fixed effect, the first level \(the lowest code\) of each connected component of its graph with the largest fixed effect is set to zero \(two levels are connected when rows of positive weight link them\)\. A level without weight is set to zero, whatever its fixed effect\. With three or more fixed effects whose system is singular beyond those references \(firms assigned round robin over years, a fixed effect nested in another\), the Cholesky factorization sets the levels of its redundant pivots to zero, and conjugate gradients return a solution without a further reference\. In every case the sums over the fixed effects of each row, and the differences that the data identify \(two levels of a fixed effect in the same component, with two fixed effects\), are unique, up to `tol`\. With `coded = FALSE` the rows of `A_k` are named by the levels of the fixed effect among the rows used\.

#strong[Differences with `fixest::demean()`\.] Varying slopes \(`slope.vars`, `slope.flag`\), a formula or a fitted model as `X`, and the settings of the iterations \(`fixef.algo`, `fixef.reorder`, `im_confident`\) are not supported \(an error\)\. No message reports the rows removed \(`removed`, with `details = TRUE`\)\. There is no warm start \(the starting values of the fixed effects that `fixest` takes in the loop of `feglm()`\): the direct solver needs its pass of sums, its solve and its pass of differences whatever the start, so a start would save at most one correction\. A caller with values `S0` in the span of the dummies \(the fixed effects of the previous iteration, `X - E`\) can demean `X - S0` instead: the demeaned values are the same\. As in `fixest`, singletons are kept \(their demeaned values are zero\)\.

== Examples

```r
set.seed(1)
d <- data.frame(x = rnorm(200), y = rnorm(200),
                firm = sample(20, 200, TRUE), year = sample(5, 200, TRUE))
E <- demean_xtx(d[c("x", "y")], d[c("firm", "year")], as.matrix = TRUE)
## the residuals of the regressions on the dummies
all.equal(E[, "x"], unname(resid(lm(x ~ factor(firm) + factor(year), d))))
## Frisch-Waugh-Lovell: the within estimator
coef(lm(E[, "y"] ~ 0 + E[, "x"]))
coef(lm_xtx(y ~ x | firm + year, d))

## For packages: coded fixed effects, a response and regressors without
## cbind(), the values of the fixed effects
firm <- match(d$firm, sort(unique(d$firm)))
year <- d$year
r <- demean_xtx(list(y = d$y, X = cbind(x = d$x)), list(firm = firm, year = year),
                coded = TRUE, fixef = TRUE, details = TRUE)
str(r)
## the fixed effects give back the columns
all.equal(d$y - r$x$y, r$fixef$firm[firm, "y"] + r$fixef$year[year, "y"])
```
