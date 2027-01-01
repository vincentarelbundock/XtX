# XtX

`XtX` computes cross-products, predictions and their standard errors, grouped sums and least squares without building a dense model matrix. It works directly with factor codes, numeric variables and contrasts from a data frame, Parquet files or a database table. When you request the dense matrix, it is identical bit for bit to `model.matrix()` in R and to formulaic's `model_matrix()` in Python.

Local products can recover small values lost to cancellation and finite answers lost to intermediate overflow. Rounding can differ from dense calculations. Database results also depend on the order in which rows are summed.

The R and Python packages share the same C code (`c/`). Documentation, benchmarks and recipes: <https://vincentarelbundock.github.io/XtX>

## R

```r
# install.packages("remotes")
remotes::install_github("vincentarelbundock/XtX/r")
```

```r
library(XtX)
options(xtx.threads = 1L)

dat <- transform(mtcars, cyl = factor(cyl), gear = factor(gear))
D <- design_matrix(~ cyl * hp + gear, dat)

# Base R methods work without forming the dense matrix
crossprod(D)                     # X'X
colSums(D)
D[dat$am == 1, ]                 # a subset is still a design

# The dense matrix is identical to model.matrix()
identical(as.matrix(D), model.matrix(~ cyl * hp + gear, dat))

# Predictions on new data, with the model's own coding, and their standard errors
mod <- lm(mpg ~ cyl * hp + gear, dat)
X <- design_matrix(mod, newdata = head(dat))
yhat <- drop(X %*% coef(mod))
se <- sqrt(quadratic_diagonal(X, vcov(mod)))
cbind(fit = yhat, se = se)

# Column means by group
design_statistic(D, "mean", by = dat$am)

# Reuse the same loss and gradient at different coefficients
least_squares <- function(X, b, y) {
    e <- as.vector(X %*% b) - y
    list(loss = sum(0.5 * e * e), gradient = crossprod(X, e))
}
evaluate <- design_prepare(least_squares, D, fixed = list(y = dat$mpg))
evaluate(b = numeric(ncol(D)))
evaluate(b = unname(coef(mod)), outputs = "loss")
```

Already have factor codes? [Build columns from groups](https://vincentarelbundock.github.io/XtX/r.html#columns-from-groups) with `design_blocks()`. R counts raw codes and column positions from 1. Use `cbind(D, y)` to add a numeric column while keeping the factor codes.

## Python

```bash
pip install formulaic "xtx @ git+https://github.com/vincentarelbundock/XtX#subdirectory=python"
```

```python
import numpy as np
import pandas as pd
import XtX
from formulaic import model_matrix
XtX.options(threads=1)

df = pd.DataFrame({
    "y": np.random.normal(size=1000),
    "x": np.random.normal(size=1000),
    "f": np.random.choice(["a", "b", "c"], size=1000),
    "g": np.random.choice(["u", "v"], size=1000),
})
D = model_matrix("x * f + g", df, materializer=XtX.FormulaicMaterializer)

# Products and sums without forming the dense matrix
y = df["y"].to_numpy()
XtX_ = D.crossprod()             # X'X
beta = np.linalg.solve(XtX_, D.T @ y)
D.mean()

# The dense matrix, identical to formulaic's model_matrix(), or a SciPy sparse
# matrix of the same values, built without the dense one
X = np.asarray(D)
S = D.to_sparse()

# Predictions on new data, with the same coding, and their standard errors
sigma2 = np.sum((y - D @ beta) ** 2) / (D.n - D.p)
V = sigma2 * np.linalg.inv(XtX_)
D_new = D.model_spec.get_model_matrix(df.head())
yhat = D_new @ beta
se = np.sqrt(XtX.quadratic_diagonal(D_new, V))

# Column sums by group
XtX.design_statistic(D, "sum", by="g")
```

For repeated evaluations, define the function in a Python source file so
XtX can inspect it. With the design and response above, prepare it once
and request just the loss at a trial point.

```python
def least_squares(X, b, y):
    e = X @ b - y
    return dict(loss=np.sum(0.5 * e * e), gradient=X.T @ e)

evaluate = XtX.design_prepare(least_squares, D, fixed={"y": y})
initial = evaluate(b=np.zeros(D.p))
trial = evaluate(b=beta, outputs="loss")
```

[Build columns from groups](https://vincentarelbundock.github.io/XtX/python.html#columns-from-groups) with `XtX.from_blocks()`. Python counts raw codes and column positions from 0. Both languages accept a grouping directly as `codes`. Use `XtX.column_stack([D, y])` to add a numeric column while keeping the factor codes.

## Reusing a calculation

`design_prepare()` binds a function to one dataset. Use `design_compile()`
to bind the same function to different datasets, including DuckDB tables.

R keeps private copies of model-frame vectors. Python stores formula
columns in immutable buffers. R matrices and row scales, and NumPy arrays
passed to `XtX.from_array()` or `XtX.from_blocks()`, can share storage
with the design. Changing a shared input in place can affect later products.
Keep it stable during each call.

A local binding takes a snapshot. It shares private columns when possible
and copies borrowed values. To share one snapshot across functions, run
`owned <- design_own(X)` in R or `owned = XtX.design_own(X)` in Python
once and pass `owned` to each binding.

For one-off calculations, use ordinary algebra. To inspect a prepared
function without running it, call `design_explain(evaluate)` in R or
`XtX.design_explain(evaluate)` in Python. See
[the examples](https://vincentarelbundock.github.io/XtX/fused-operations.html).

## More

The website has a [table of equivalents](https://vincentarelbundock.github.io/XtX/operations.html) between the two languages, recipes for whole estimators, and the reference pages. To work on the code, see [`CONTRIBUTING.md`](CONTRIBUTING.md).
