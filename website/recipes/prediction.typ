#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Predictions])
#metadata((title: "Predictions")) <website-metadata>

#import "/benchmarks/bench.typ": bench, bench-table, bench-code

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#calepin.chunk(echo: false, results: "hide")[
```r
options(width = 200)
```
]

#title()

A prediction starts with new rows coded exactly as the training rows were: the same polynomial, the same factor levels, the same contrasts. These recipes build that design from a fitted model's own encoding, then compute predictions and counterfactual predictions, without forming the dense matrix. See #link("standard_errors.html#predictions")[Standard errors] for their standard errors.

The examples use the data of the benchmarks: 200,000 rows with five numeric variables and two factors, of 10 and 5 levels, and the model `y ~ x1 * f1 + x2 + x3 + x4 + x5 + f2` (28 columns: an intercept, the five numeric variables, and 22 factor dummies and interactions). Each recipe checks its result against base R, or against NumPy on the dense matrix in Python. The benchmarks time R on one thread; the Python timings are on the #link("../performance.html")[Performance] page.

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
    f2 = factor(sample(letters[1:5], n, TRUE)),            # 5 levels
    cl = sample(1:1000, n, TRUE))                          # 1,000 clusters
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
Dp = model_matrix("~ poly(x1, 2) + f1 + f2", d, materializer=XtX.FormulaicMaterializer)
nd = pd.DataFrame({"x1": [0.0, 1.0], "f1": "a01", "f2": "b"})
Xn = Dp.model_spec.get_model_matrix(nd).to_formulaic()
Xn.shape
Xn.iloc[:, :6]
```
  ]
]

A fitted model works too, and gives the same result, when its class is listed in #link("../reference/r/design_parts.html")[`design_parts()`], such as `lm` or `glm` (in R only: Python has no designs of fitted models):

```r
fit <- lm(y ~ poly(x1, 2) + f1 + f2, d)
identical(as.matrix(design_matrix(Dp, nd)), as.matrix(design_matrix(fit, newdata = nd)), num.eq = FALSE)
```

When you have many batches, prepare once with `spec <- design_matrix(fit, output = "plan")`, then call `design_matrix(spec, batch)` for each batch. In Python, the model spec of a design is prepared once: `D.model_spec.get_model_matrix(batch)`. The benchmark below does this for a 100-row batch.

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
D = model_matrix("~ x1 * f1 + x2 + x3 + x4 + x5 + f2", d, materializer=XtX.FormulaicMaterializer)
beta = np.linalg.solve(D.crossprod(), D.T @ d.y)   # least squares
def fast_predict(D, beta, newdata):
    return D.model_spec.get_model_matrix(newdata) @ beta

np.allclose(fast_predict(D, beta, d), np.asarray(D) @ beta)
```
  ]
]

For repeated batches, prepare the specification once and reuse it:

#bench("predict")

= Counterfactual predictions

`within()` gives a design new values of some of its variables, with the same rows, columns and set-up. In Python, `D.model_spec.get_model_matrix(d.assign(...))` does the same. An input of a transformation, such as `x1` in `splines::ns(x1, 3)`, is transformed again with the knots of the training data, so the predictions of the model with `x1` set to one value in every row are one product. The Python example uses formulaic's `cr()`, a natural cubic spline, because formulaic has no `ns()`:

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
D = model_matrix("~ cr(x1, df=3) + f1 + f2", d, materializer=XtX.FormulaicMaterializer)
beta = np.linalg.lstsq(np.asarray(D), d.y, rcond=None)[0]
D0 = D.model_spec.get_model_matrix(d.assign(x1=0.0))        # the knots of the training data
(D0 @ beta)[:5]
```
  ]
]

In R, designs at many values of `x1` share the other variables with `D`. Their difference `J <- within(D, x1 <- 1) - D0` gives the Jacobian of a comparison. For a difference that fits in memory, compute the variances with `rowSums((J %*% vcov(fit)) * as.matrix(J))`. In Python, with coefficient covariance `V`, use `((J @ V) * np.asarray(J)).sum(axis=1)`. Both calculations materialize the difference and avoid a square matrix of observation pairs.
