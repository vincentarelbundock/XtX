# Prepared functions

Use `design_prepare` when the data are ready and the coefficients will change.
Use `design_compile` when the same calculation will run on several data sets.
Both take an ordinary function. Running that function directly on dense
matrices gives a reference for checking a fit.

## R

```r
library(XtX)

objective <- function(X, b, y) {
    e <- as.vector(X %*% b) - y
    list(loss = sum(e * e / 2), score = crossprod(X, e))
}

M <- diag(2)
fixed <- list(y = c(1, 3))
step <- design_prepare(objective, M, fixed = fixed)
step(b = c(0, 0), outputs = "loss")  # list(loss = 5)

bind <- design_compile(objective, fixed = "y")
step2 <- bind(M, fixed = fixed)
step2(b = c(1, 1))  # loss 2, score c(0, -2)
```

## Python

Save the function in a source file so Python can inspect its definition.

```python
import numpy as np
import XtX

def objective(X, b, y):
    e = X @ b - y
    return dict(loss=np.sum(e * e / 2), score=X.T @ e)

M = np.eye(2)
fixed = {"y": np.array([1., 3.])}
step = XtX.design_prepare(objective, M, fixed=fixed)
step(b=[0., 0.], outputs="loss")  # {"loss": 5.0}

plan = XtX.design_compile(objective, fixed="y")
step2 = plan.bind(M, fixed=fixed)
step2(b=[1., 1.])  # loss 2, score [0., -2.]
```

## What binding means

| Input | When supplied | Meaning |
| --- | --- | --- |
| `designs` | Compile | Argument names for matrices, default `X`. Pass multiple matrices by name when binding. |
| `coefficients` | Compile or prepare | Names of coefficient vectors, default `b`. Use `NULL` or `None` without projections. |
| `fixed` | Compile, then bind | Declare names at compile time. Supply named values at binding. One-step preparation takes the values directly. |
| `rows` | Compile or prepare | Names of row inputs that change at every evaluation. |
| `by`, `then` | Bind or prepare | Optional grouping key and a second function over the grouped results. |
| `outputs` | Evaluate | One or more final names in the desired order. The default returns every result. |

Supply every dynamic input by name even when selecting one result. Select
`loss` for trial steps to avoid evaluating an unused gradient or Hessian.
Selection always returns a named list or dictionary. A transpose product
against a vector gives a vector, including in R, where ordinary
`crossprod(X, u)` returns a one-column matrix. A Gram or rectangular product
gives a matrix. Allow for floating-point summation order when comparing results.

Local binding snapshots the numerical data. Row inputs are vectors with
exactly one value per observation. Bind plain unscaled designs on matching
rows. On DuckDB, use one connection and source, pass source column names
or direct numeric column references, and keep the connection and data
available. The query reads the current rows.

With `by`, the result includes `keys` and a leading group dimension. With
`then`, a second ordinary function takes named scores or sums as matrices
with one row per group and returns unweighted cross-products.
For example, `function(score) list(meat = crossprod(score))` in R and
a Python function returning `dict(meat=score.T @ score)` compute the
clustered score product. Only the final results are returned.

## Limits and integration

- The compiler accepts required arguments, single assignments, projections,
  elementary row arithmetic and named reductions. Use `crossprod(X, X * w)`
  or `X.T @ (w[:, None] * X)` for a weighted Gram. Keep branches, iteration,
  arbitrary calls and linear solves outside. Expression strings are unsupported.
- R checks bindings in the supplied function's lexical environment.
  Use direct, unmasked calls. Python checks that an undecorated function's
  retrievable source matches its loaded code. An interactive session or
  documentation runner may have no retrievable source.
- Data must be declared arguments. The evaluator does not look up
  data from the original function's environment. Unsupported expressions,
  layouts, excessive widths and non-finite active values can be rejected.
  There is no automatic replay as ordinary host code.
- The public surface adds two functions in each language. The previous
  private entry points have been removed. R uses a callable binder and
  Python uses its existing `.bind()` method. Plan records and native storage
  remain implementation details. No name conflicts were found among the
  existing package exports.
- The public tests in `r/inst/tinytest/test_public_rows.R` and
  `python/tests/test_public_rows.py` cover both entry points, rebinding,
  snapshot isolation, output selection, grouped products and optional
  DuckDB execution.
