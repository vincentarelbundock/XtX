#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Prediction])
#metadata((title: "Prediction")) <website-metadata>

#import "/benchmarks/bench.typ": bench, bench-table, bench-code

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#calepin.chunk(echo: false, results: "hide")[
```r
options(width = 200)
```
]

#title()

These recipes build the design of new data from a fitted model's own encoding, then compute predictions, their standard errors and counterfactual predictions. Each one checks a small example against base R, then times both on 200,000 rows and 119 columns, on one thread.

```r
library(xtx)
d <- data.frame(
    y = c(0.3, -1.2, 0.8, 1.5, -0.4, 0.9, -2.1, 0.2),
    x = c(-1.5, 0.2, 1.1, -0.3, 2.0, 0.7, -0.9, 1.4),
    f = factor(c("a", "b", "c", "a", "b", "c", "a", "b")),
    cl = c(1, 1, 2, 2, 3, 3, 4, 4))
```

The benchmarks run on top of the #link("../benchmarks.html#code")[benchmark setup], in a fresh R process each.

= New data

To make predictions, new rows must be turned into columns exactly as the training rows were. Here, `poly(x, 2)` must use the training polynomial, and `f` must keep one column per training level even though the new data only contain `"b"`. Pass the training design and the new data to `design_matrix()`, then use `as.matrix()` to display the columns.

```r
Dp <- design_matrix(y ~ poly(x, 2) + f, d)
nd <- data.frame(x = c(0, 1), f = "b")
as.matrix(design_matrix(Dp, nd))
```

A fitted model works too, and gives the same result:

```r
fit <- lm(y ~ poly(x, 2) + f, d)
identical(as.matrix(design_matrix(Dp, nd)), as.matrix(design_matrix(fit, newdata = nd)), num.eq = FALSE)
```

When you have many batches, prepare once with `spec <- design_matrix(fit, output = "plan")`, then call `design_matrix(spec, batch)` for each batch. The benchmark below does this for a 100-row batch.

#bench("reuse")

= Predictions

The predictions of a linear model are `X b`, the design matrix times the coefficients.

```r
fast_predict <- function(fit, newdata) {
    D <- design_matrix(fit, newdata = newdata)
    drop(D %*% coef(fit))
}

fit <- lm(y ~ x + f, d)
a <- predict(fit, d)
b <- fast_predict(fit, d)
all.equal(a, b, check.attributes = FALSE)
```

For repeated batches, prepare the specification once and reuse it:

#bench("predict")

= Standard errors

The standard errors of the predictions are the square roots of the diagonal of `X V X'`, where `V` is the variance-covariance matrix of the coefficients.

```r
base_predict_se <- function(fit, newdata) {
    predict(fit, newdata, se.fit = TRUE)$se.fit
}
fast_predict_se <- function(fit, newdata) {
    D <- design_matrix(fit, newdata = newdata)
    sqrt(quadratic_diagonal(D, vcov(fit)))
}

fit <- lm(y ~ x + f, d)
a <- base_predict_se(fit, d)
b <- fast_predict_se(fit, d)
all.equal(a, b, check.attributes = FALSE)
```

For this full-rank linear model, `predict(..., se.fit = TRUE)` returns predictions and standard errors. The helper computes only the standard errors and reuses a prepared design specification.

#bench("predict_se")

= Counterfactual predictions

`within()` gives a design new values of some of its variables, with the same rows, columns and set-up. An input of a transformation, such as `x` in `splines::ns(x, 3)`, is transformed again with the knots of the training data, so the predictions of the model with `x` set to one value in every row are one product:

```r
fit <- lm(y ~ splines::ns(x, 3) + f, d)
D <- design_matrix(fit)
D0 <- within(D, x <- 0)
a <- predict(fit, transform(d, x = 0))
b <- drop(D0 %*% coef(fit))
all.equal(a, b, check.attributes = FALSE)
```

The other variables are shared with `D`, not copied, so designs at many values of `x` cost little more than the products with them. Their difference gives the Jacobian of a comparison, for its standard errors: `quadratic_diagonal(within(D, x <- 1) - D0, vcov(fit))`.
