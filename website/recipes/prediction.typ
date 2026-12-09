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

A prediction starts with new rows coded exactly as the training rows were: the same polynomial, the same factor levels, the same contrasts. These recipes build that design from a fitted model's own encoding, then compute predictions, their standard errors, and counterfactual predictions, all without forming the dense matrix.

The examples use the data of the benchmarks: 200,000 rows with five numeric variables and two factors, of 10 and 5 levels, and the model `y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2` (28 columns: an intercept, the five numeric variables, and 22 factor dummies and interactions). Each recipe checks its result against base R, or against NumPy on the dense matrix in Python. The benchmarks time R on one thread; the Python timings are on the #link("../performance.html")[Performance] page.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(xtx)
set.seed(1)
n <- 2e5
d <- data.frame(
    y = rnorm(n),
    x1 = rnorm(n), x2 = rnorm(n), x3 = rnorm(n), x4 = rnorm(n), x5 = rnorm(n),
    f1 = factor(sample(sprintf("a%02d", 1:10), n, TRUE)),  # 10 levels
    f2 = factor(sample(letters[1:5], n, TRUE)),            # 5 levels
    cl = sample(1:1000, n, TRUE))                          # 1,000 clusters
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import pandas as pd
import xtx
rng = np.random.default_rng(1)
n = 200_000
d = pd.DataFrame({
    "y": rng.normal(size=n),
    **{f"x{k}": rng.normal(size=n) for k in range(1, 6)},
    "f1": pd.Categorical(rng.choice([f"a{i:02d}" for i in range(1, 11)], n)),  # 10 levels
    "f2": pd.Categorical(rng.choice(list("abcde"), n)),                          # 5 levels
    "cl": rng.integers(1, 1001, n)})
```
  ]
]


= New data

To make predictions, new rows must be turned into columns exactly as the training rows were. Here, `poly(x1, 2)` must use the training polynomial, and `f1` and `f2` must keep one column per training level even though the new data contain only one level of each: the two new rows still have 16 columns. Pass the training design and the new data to `design_matrix()`, then use `as.matrix()` to display the first columns.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
Dp <- design_matrix(y ~ poly(x1, 2) + f1 + f2, d)
nd <- data.frame(x1 = c(0, 1), f1 = "a01", f2 = "b")
Xn <- as.matrix(design_matrix(Dp, nd))
dim(Xn)
Xn[, 1:6]
```
  ]

  #calepin.elements.tab("Python")[
```python
Dp = xtx.design_matrix("y ~ poly(x1, 2) + f1 + f2", d)
nd = pd.DataFrame({"x1": [0.0, 1.0], "f1": "a01", "f2": "b"})
Xn = Dp.with_data(nd).to_formulaic()
Xn.shape
Xn.iloc[:, :6]
```
  ]
]

In R, a fitted model works too, and gives the same result:

```r
fit <- lm(y ~ poly(x1, 2) + f1 + f2, d)
identical(as.matrix(design_matrix(Dp, nd)), as.matrix(design_matrix(fit, newdata = nd)), num.eq = FALSE)
```

When you have many batches, prepare once with `spec <- design_matrix(fit, output = "plan")`, then call `design_matrix(spec, batch)` for each batch. In Python, pass the model spec instead: `xtx.design_matrix(D.model_spec, batch)`. The benchmark below does this for a 100-row batch.

#bench("reuse")

= Predictions

The predictions of a linear model are `X b`, the design matrix times the coefficients.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
fast_predict <- function(fit, newdata) {
    D <- design_matrix(fit, newdata = newdata)
    drop(D %*% coef(fit))
}

fit <- lm(y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2, d)
a <- predict(fit, d)
b <- fast_predict(fit, d)
all.equal(a, b, check.attributes = FALSE)
```
  ]

  #calepin.elements.tab("Python")[
```python
D = xtx.design_matrix("y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2", d)
beta = np.linalg.solve(D.crossprod(), D.T @ d.y)   # least squares
def fast_predict(D, beta, newdata):
    return D.with_data(newdata) @ beta

np.allclose(fast_predict(D, beta, d), np.asarray(D) @ beta)
```
  ]
]

For repeated batches, prepare the specification once and reuse it:

#bench("predict")

= Standard errors

The standard errors of the predictions are the square roots of the diagonal of `X V X'`, where `V` is the variance-covariance matrix of the coefficients.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
base_predict_se <- function(fit, newdata) {
    predict(fit, newdata, se.fit = TRUE)$se.fit
}
fast_predict_se <- function(fit, newdata) {
    D <- design_matrix(fit, newdata = newdata)
    sqrt(quadratic_diagonal(D, vcov(fit)))
}

fit <- lm(y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2, d)
a <- base_predict_se(fit, d)
b <- fast_predict_se(fit, d)
all.equal(a, b, check.attributes = FALSE)
```
  ]

  #calepin.elements.tab("Python")[
```python
e = d.y.to_numpy() - D @ beta
sigma2 = e @ e / (D.n - D.p)
V = sigma2 * np.linalg.inv(D.crossprod())         # vcov of the coefficients
def fast_predict_se(D, V, newdata):
    return np.sqrt(xtx.quadratic_diagonal(D.with_data(newdata), V))

X = np.asarray(D)
np.allclose(fast_predict_se(D, V, d), np.sqrt(np.sum((X @ V) * X, axis=1)))
```
  ]
]

For this full-rank linear model, `predict(..., se.fit = TRUE)` returns predictions and standard errors. The helper computes only the standard errors and reuses a prepared design specification.

#bench("predict_se")

= Counterfactual predictions

`within()` gives a design new values of some of its variables, with the same rows, columns and set-up (in Python, `D.with_data()` on the modified data). An input of a transformation, such as `x1` in `splines::ns(x1, 3)`, is transformed again with the knots of the training data, so the predictions of the model with `x1` set to one value in every row are one product. The Python example uses formulaic's `cr()`, a natural cubic spline, because formulaic has no `ns()`:

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
fit <- lm(y ~ splines::ns(x1, 3) + f1 + f2, d)
D <- design_matrix(fit)
D0 <- within(D, x1 <- 0)
a <- predict(fit, transform(d, x1 = 0))
b <- drop(D0 %*% coef(fit))
all.equal(a, b, check.attributes = FALSE)
```
  ]

  #calepin.elements.tab("Python")[
```python
D = xtx.design_matrix("y ~ cr(x1, df=3) + f1 + f2", d)
beta = np.linalg.lstsq(np.asarray(D), d.y, rcond=None)[0]
D0 = D.with_data(d.assign(x1=0.0))                 # the knots of the training data
(D0 @ beta)[:5]
```
  ]
]

The other variables are shared with `D`, not copied, so designs at many values of `x1` cost little more than the products with them. Their difference gives the Jacobian of a comparison, for its standard errors: `quadratic_diagonal(within(D, x <- 1) - D0, vcov(fit))` (R only: Python designs have no arithmetic).
