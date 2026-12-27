#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Fused operations with `design_products()`])
#metadata((title: "Fused operations")) <website-metadata>

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#title()

A prediction and its standard error both use the same design row. In R, ask #link("reference/r/design_products.html")[`design_products()`] for both quantities together. XtX can reuse the work of finding the active columns and computing interaction terms.

```r
library(XtX)
fit <- lm(mpg ~ wt * factor(cyl), mtcars)
cars <- head(mtcars, 3)
X <- design_matrix(fit, newdata = cars)

pred <- design_products(X, coef(fit), V = vcov(fit),
                        outputs = c("xb", "diag_xvxt"))
cbind(fit = pred$xb, se = sqrt(pred$diag_xvxt))
```

Here `xb` gives $X b$. With coefficient covariance $V$, `diag_xvxt` gives the variance of the fitted mean at each row, $x_i^top V x_i$. XtX computes the diagonal directly, avoiding an $n times n$ matrix. Check both results against `predict()`.

```r
ref <- predict(fit, cars, se.fit = TRUE)
all.equal(pred$xb, as.vector(ref$fit))
all.equal(sqrt(pred$diag_xvxt), as.vector(ref$se.fit))
```

The same rules apply to every request.

- Supply `outputs` as a character vector of unique names. The result is a named list in that order, even for one output.
- Name all arguments after `loss` and supply only the inputs the outputs use. XtX checks for missing and unused inputs.
- Request `eta` for $X b$ plus an optional `offset`. The offset leaves `xb` unchanged.

= Weighted least squares

Use #link("reference/r/design_matrices.html")[`design_matrices()`] to keep the design, response and weights aligned through subsetting and missing-value removal. For a full-rank weighted least squares fit we need two products, $X^top W X$ and $X^top W y$, where $W = "diag"(w)$. We can skip the response sum of squares.

```r
m <- design_matrices(mpg ~ wt + factor(cyl), mtcars, weights = 1 + am)
z <- design_products(m$x, y = m$y, w = m$weights,
                     outputs = c("xtwx", "xtwy"))
b <- drop(solve(z$xtwx, z$xtwy))
ref <- lm(mpg ~ wt + factor(cyl), mtcars, weights = 1 + am)
all.equal(b, coef(ref))
```

For a matrix of responses $Y$, each column shares the same design and weights. The response products stay matrices, even for a single response.

#table(
  columns: (1fr, 1fr, 1fr),
  [*Quantity*], [*Unweighted*], [*Weighted*],
  [Design crossproduct], [`xtx` $X^top X$], [`xtwx` $X^top W X$],
  [Design and response], [`xty` $X^top Y$], [`xtwy` $X^top W Y$],
  [Response crossproduct], [`yty` $Y^top Y$], [`ytwy` $Y^top W Y$],
  [Design crossproduct diagonal], [`diag_xtx`], [`diag_xtwx`],
)

You can mix both columns in one call. The argument `w` affects only the weighted products. For a centered total sum of squares, compute `sum(w * (y - weighted.mean(y, w))^2)` separately.

= A logistic regression step

At each trial coefficient vector, an optimizer may need the loss, its gradient and its Hessian. Prepare the design once with #link("reference/r/design_prepare.html")[`design_prepare()`] and bind the response to a native #link("reference/r/row_kernel.html")[`row_kernel()`]. The following code takes one Newton step, then requests only the loss to evaluate the proposed coefficients.

```r
m <- design_matrices(am ~ wt + hp, mtcars)
plan <- design_prepare(m$x)
loss <- row_kernel("logit", m$y)
b <- numeric(ncol(m$x))

step <- design_products(plan, b, loss,
                        outputs = c("value", "gradient", "hessian"))
trial <- b - solve(step$hessian, step$gradient)
check <- design_products(plan, trial, loss, outputs = "value")
c(before = step$value, after = check$value)
```

XtX computes the quantities at the supplied coefficients. The caller chooses each step and decides when to stop. The built-in losses are `"gaussian"`, `"logit"`, `"poisson"` and `"huber"`. To weight the loss, use `row_kernel(..., weights = w)`. The separate `y` and `w` arguments of `design_products()` apply to direct products, so a single call can combine loss derivatives and other products.

For example, request the gradient contribution of each group alongside the unweighted design crossproduct. The rows of `scores` follow the first appearance of each group. Their column sums recover the gradient. Here `loss` is the negative log likelihood, so each group contributes the negative of its conventional log-likelihood score.

```r
g <- design_products(plan, b, loss, by = mtcars$cyl,
                     outputs = c("scores", "xtx"))
g$scores
all.equal(colSums(g$scores), step$gradient)
```

= Your own row loss

A custom function receives a block of linear predictors `eta`, their one-based row indices `rows`, and the highest requested derivative order. Compute the loss and its derivatives with respect to each predictor. Use the row indices to select the matching observations. This example implements half squared error.

```r
squared_error <- function(eta, rows, order) {
    e <- eta - m$y[rows]
    out <- list(value = sum(e^2) / 2)
    if (order >= 1) out$d1 <- e
    if (order >= 2) out$d2 <- rep(1, length(e))
    out
}

want <- c("value", "gradient", "diag_hessian", "curvature")
custom <- design_products(plan, b, squared_error, outputs = want)
native <- design_products(plan, b, row_kernel("gaussian", m$y), outputs = want)
all.equal(custom, native)
```

The callback can omit fields that the request does not use.

- At order 0, return the sum `value` for the block. XtX adds these sums across blocks.
- First derivatives `d1` give the coefficient gradient $X^top d_1$ and grouped `scores`.
- Second derivatives `d2` give the Hessian $X^top "diag"(d_2) X$. Request `curvature` for the $n$ row derivatives or `diag_hessian` for the $p$ diagonal entries of the Hessian.

A fourth formal argument, as in `function(eta, rows, order, q)`, receives the block of `diag_xvxt` when you pass `V`. This lets a callback use the quadratic forms without retaining them in the result.

= What runs together

On supported designs XtX processes blocks of rows, called tiles, and can accumulate several outputs before moving to the next tile. A native loss can use multiple threads. An R callback runs serially. Some layouts and combinations of outputs use separate products, and a callback may receive all rows at once. Keep calculations independent of tile boundaries. As with `crossprod()`, sums can differ from a dense calculation by floating-point rounding.

On #link("out-of-core.html")[DuckDB or Parquet data], direct products run in SQL. Weighted and unweighted requests use separate aggregations. Row-wise predictions and quadratic forms stay lazy. Loss functions need local rows. Use #link("reference/r/design_reduce.html")[`design_reduce()`] to supply each batch with its own response and add the partial results. The same pattern works with a replayable reader.

```r
read_batch <- function(i) mtcars[(8 * i - 7):(8 * i), ]
stream <- design_matrix(~ wt + hp, read_batch,
                        n_chunks = 4, prototype = mtcars)
evaluate <- function(X, y) {
    design_products(X, b, row_kernel("logit", y),
                    outputs = c("value", "gradient", "hessian"))
}
all.equal(design_reduce(stream, evaluate, y = "am"), step)
```

For repeated products with a very wide design, #link("reference/r/gram_operator.html")[`gram_operator()`] can apply the weighted Gram to a vector without storing a full $p times p$ matrix.
