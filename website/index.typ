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

`XtX` keeps a design instead: a compact record of the factor codes, the numeric variables and the contrasts, with instructions for combining them into each column of $X$. From the design, it computes cross-products, predictions, quadratic forms and sums by group, without ever forming $X$. It is an R package and a Python package, which share the same C code.

- *Fast.* On a typical task (least squares, cluster-robust standard errors and predictions, from the formula and the data frame, with the same algebra on both sides), `XtX` is about 2 to 5 times faster than base R at 10,000 rows and 6 to 15 times faster at 1,000,000 rows, where it allocates 13 to 47 times less memory; in Python, it is 1.6 to 10 times faster than formulaic and NumPy at 1,000,000 rows. The gain is largest on models with many factors and smallest on those with few factors or none. See #link("performance.html")[Benchmark details].
- *Exact.* `as.matrix()` produces a bit-for-bit copy of the matrix returned by `model.matrix()` in R, and `np.asarray()` of the one returned by formulaic's `model_matrix()` in Python (with #link("python.html#differences-from-formulaic")[one exception] for narrow integers and `float32`).
- *In or out of core.* The data can be a data frame, Parquet files or a database table. The database then computes the products, and the rows stay there. See #link("out-of-core.html")[Out-of-core data].

Start with the guide for your language:

- #link("r.html")[R]
- #link("python.html")[Python]
- #link("operations.html")[R vs. Python], a table of equivalents
- #link("explorer/index.html")[Performance], speedups by operation and matrix size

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
yhat <- drop(D %*% beta)
se <- sqrt(quadratic_diagonal(D, V))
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
yhat = D @ beta
se = np.sqrt(XtX.quadratic_diagonal(D, V))
e = d.y.to_numpy() - yhat
S = XtX.design_statistic(D, "sum", by=cl, weights=e)  # cluster sums for robust variances
D_new = D.model_spec.get_model_matrix(d[:5])  # the same columns on new data

np.array_equal(np.asarray(D), X.to_numpy())   # bit for bit
np.allclose(D.crossprod(), X.T @ X)           # up to rounding
```
  ]
]

The guides start with the installation, and the recipes write whole estimators.

= Guarantees

#table(
  columns: (auto, 1fr),
  align: (left, left),
  [*Exact*], [Model matrices pass `identical(a, b, num.eq = FALSE, single.NA = FALSE, attrib.as.set = FALSE)` against `model.matrix()`: same bits (signed zeros and `NA`/`NaN` payloads included), attributes in the same order, and the same warnings and errors, for any number of threads (the dense fill does not depend on it). In Python, `np.asarray(D)` has the same bits and column names as formulaic's `model_matrix()`, and `D.to_formulaic()` is the same `ModelMatrix`, with the same dtypes and model spec. The exception is deliberate: interactions of narrow integer or `float32` columns are computed in float64, so that they neither wrap around nor lose digits.],
  [*New~data*], [A design built from a fitted model uses the same columns, factor coding, and transformations that the model uses for prediction. In Python, `D.model_spec.get_model_matrix(data)` uses the levels, contrasts and transform state (`poly()`, `center()`, `bs()`) of the training data.],
  [*Algebra*], [Products and sums agree with those of the dense matrix up to floating point rounding. In memory, `NA` and `NaN` are in the same places.],
  [*Sparse*], [In R, sparse model matrices hold the same non-zero values as the dense ones, bit for bit. In Python, `D.to_formulaic("sparse")` builds the sparse matrix from the rows' non-zero entries, without the dense one.],
)

The test suites check these on hundreds of random formulas and data sets, in both languages.
