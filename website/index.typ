#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [XtX: fast operations on design matrices in R and Python])
#metadata((title: "Introduction")) <website-metadata>

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)


#calepin.chunk(echo: false, results: "hide")[
```r
options(width = 200)
```
]

#title()

Many statistical and machine learning tasks require users to build a "model matrix" $X$, with one column per term of a formula. For example, least squares coefficients need $X^top X$ and $X^top y$, predictions need $X beta$, their standard errors need the diagonal of $X V X^top$, and cluster-robust variances need sums of the rows of $X$ by cluster.

Building $X$ with `model.matrix()` can be very expensive in terms of CPU and memory because every factor becomes one dummy column per level, and every interaction a product of columns. The result is mostly zeros and repeated values, often many times larger than the data it came from.

`XtX` creates a design matrix as a "plan": a compact record of the factor codes, the numeric variables and the contrasts, with instructions for combining them into each column of $X$. Then, it uses that plan to compute the quantities of interest, such as cross-products, predictions, quadratic forms and sums by group, without ever forming $X$. It is an R package and a Python package, which share the same C kernels (see #link("operations.html#r-and-python")[R and Python]).

- *Fast.* On a typical task (least squares, cluster-robust standard errors and predictions, from the formula and the data frame, with the same algebra on both sides), `XtX` is about 2 to 5 times faster than base R at 10,000 rows and 6 to 15 times faster at 1,000,000 rows, where it allocates 13 to 47 times less memory; in Python, it is 1.6 to 10 times faster than formulaic and NumPy at 1,000,000 rows. The gain is largest on models with many factors and smallest on those with few factors or none. See #link("performance.html")[Performance].
- *Exact.* `as.matrix()` produces a bit-for-bit copy of the matrix returned by `model.matrix()` in R, and `np.asarray()` of the one returned by formulaic's `model_matrix()` in Python (except that Python interactions of narrow integer or `float32` columns are computed in float64; see #link("operations.html")[Operations]).
- *In or out of core.* Design matrices can be built lazily from in-memory data frames or from out-of-core data stored in DuckDB or Parquet. The #link("operations.html#r-and-python")[comparison table] lists what each language does remotely.

#calepin.chunk(echo: false, results: "hide")[
```r
set.seed(1)
n <- 1000
d <- data.frame(
    x = rnorm(n),
    f1 = factor(sample(letters[1:5], n, TRUE)),
    f2 = factor(sample(LETTERS[1:3], n, TRUE)))
d$y <- d$x + as.integer(d$f1) + rnorm(n)
cl <- sample(1:50, n, TRUE)
fit <- lm(y ~ x * f1 + f2, d)
beta <- coef(fit)
V <- vcov(fit)
e <- residuals(fit)
newdata <- d[1:5, ]
```
]

#calepin.chunk(echo: false, results: "hide")[
```python
import numpy as np
import pandas as pd
rng = np.random.default_rng(1)
n = 1000
d = pd.DataFrame({"x": rng.normal(size=n), "f1": rng.choice(list("abcde"), n), "f2": rng.choice(list("ABC"), n)})
d["y"] = d.x + rng.normal(size=n)
cl = rng.integers(1, 51, n)
```
]

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
D <- design_matrix(y ~ x * f1 + f2, d)        # or "d.parquet", or a DuckDB table
X <- model.matrix(y ~ x * f1 + f2, d)         # the dense matrix, for comparison

XtX <- crossprod(D)                           # X'X
QR <- qr(D)                                   # least squares QR
pred <- design_products(D, beta, V = V, outputs = c("xb", "diag_xvxt"))
yhat <- pred$xb                               # predictions
se <- sqrt(pred$diag_xvxt)                    # standard errors of the fitted means
S <- design_statistic(e * D, "sum", by = cl)  # cluster sums for robust variances
D_new <- design_matrix(fit, newdata = newdata) # a fitted model's columns on new data

c(matrix = identical(as.matrix(D), X),          # bit for bit
  crossprod = all.equal(crossprod(D), crossprod(X)))  # up to rounding
```
  ]

  #calepin.elements.tab("Python")[
```python
import XtX
from formulaic import model_matrix

fo = "y ~ x * f1 + f2"                         # d: pandas or polars data, or "d.parquet"
D = model_matrix(fo, d, materializer=XtX.FormulaicMaterializer).rhs
X = model_matrix(fo, d).rhs                   # the dense matrix, for comparison

XX = D.crossprod()                            # X'X
beta = np.linalg.solve(XX, D.T @ d.y)         # least squares
V = np.linalg.inv(XX)
pred = XtX.design_products(D, beta, V=V, outputs=["xb", "diag_xvxt"])
yhat = pred["xb"]                             # predictions
se = np.sqrt(pred["diag_xvxt"])               # diag(X V X'): standard errors
e = d.y.to_numpy() - yhat
S = XtX.design_statistic(D, "sum", by=cl, weights=e)  # cluster sums for robust variances
D_new = D.model_spec.get_model_matrix(d[:5])  # the same columns on new data

np.array_equal(np.asarray(D), X.to_numpy())   # bit for bit
np.allclose(D.crossprod(), X.T @ X)           # up to rounding
```
  ]
]

See #link("fused-operations.html")[Fused operations] for joint predictions and standard errors, weighted least squares and loss derivatives.

= Installation

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
#| eval: false
# install.packages("remotes")
remotes::install_github("vincentarelbundock/XtX/r")
```
  ]

  #calepin.elements.tab("Python")[
```bash
#| eval: false
pip install "xtx[formula] @ git+https://github.com/vincentarelbundock/XtX#subdirectory=python"
```

The package needs NumPy and SciPy (whose BLAS the kernels call). Formulas also need pandas and formulaic 1.x, which the `formula` extra installs. Data frames can be pandas or polars.
  ]
]

= Guarantees

#table(
  columns: (auto, 1fr),
  align: (left, left),
  [*Exact*], [Model matrices pass `identical(a, b, num.eq = FALSE, single.NA = FALSE, attrib.as.set = FALSE)` against `model.matrix()`: same bits (signed zeros and `NA`/`NaN` payloads included), attributes in the same order, and the same warnings and errors, for any number of threads (the dense fill does not depend on it). In Python, `np.asarray(D)` has the same bits and column names as formulaic's `model_matrix()`, and `D.to_formulaic()` is the same `ModelMatrix`, with the same dtypes and model spec. The exception is deliberate: interactions of narrow integer or `float32` columns are computed in float64 (no wraparound, no `float32` rounding), and such product columns are float64 in `D.to_formulaic()`.],
  [*New~data*], [A design built from a fitted model uses the same columns, factor coding, and transformations that the model uses for prediction. In Python, `D.model_spec.get_model_matrix(data)` uses the levels, contrasts and transform state (`poly()`, `center()`, `bs()`) of the training data.],
  [*Algebra*], [Products and sums computed without the dense matrix agree with the dense computation up to floating point rounding, with `NA` and `NaN` in the same places.],
  [*Sparse*], [In R, sparse model matrices hold the same non-zero values as the dense ones, bit for bit. In Python, `D.to_formulaic("sparse")` builds the sparse matrix from the rows' non-zero entries, without the dense one.],
)

The test suites check these on hundreds of random formulas and data sets, in both languages.
