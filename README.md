# XtX

`XtX` computes with the model matrix of a formula without building it: cross-products, predictions and their standard errors, sums by group, least squares. A design keeps the factor codes, the numeric variables and the contrasts, and the results are computed from them. The data can be a data frame, Parquet files or a database table. The dense matrix, when you ask for it, is identical bit for bit to `model.matrix()` in R and to formulaic's `model_matrix()` in Python. Products and sums agree with the dense computation up to floating point rounding.

The R and Python packages share the same C code (`c/`). Documentation, benchmarks and recipes: <https://vincentarelbundock.github.io/XtX>

## R

```r
# install.packages("remotes")
remotes::install_github("vincentarelbundock/XtX/r")
```

```r
library(XtX)

dat <- transform(mtcars, cyl = factor(cyl), gear = factor(gear))
D <- design_matrix(~ cyl * hp + gear, dat)

# Base R methods work without forming the dense matrix
crossprod(D)                     # X'X
w <- 1 / dat$hp
crossprod(D, D * w)              # X' diag(w) X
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

# Number of threads
options(xtx.threads = 4)
```

The [guide for R](https://vincentarelbundock.github.io/XtX/r.html) covers least squares, groups, databases and the other operations.

## Python

```bash
pip install formulaic "xtx @ git+https://github.com/vincentarelbundock/XtX#subdirectory=python"
```

```python
import numpy as np
import pandas as pd
import XtX
from formulaic import model_matrix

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
w = 1 / (1 + df["x"].to_numpy() ** 2)
XtWX = D.T @ (w[:, None] * D)    # X' diag(w) X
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

# Number of threads
XtX.options(threads=4)
```

The [guide for Python](https://vincentarelbundock.github.io/XtX/python.html) covers least squares, groups, databases and the other operations.

## More

The website has a [table of equivalents](https://vincentarelbundock.github.io/XtX/operations.html) between the two languages, recipes for whole estimators, and the reference pages. To work on the code, see [`CONTRIBUTING.md`](CONTRIBUTING.md).

### Reading database results

Outside a block, reductions fetch their results immediately. A block can
read several results together when their rows and grouping keys agree.
Keep the table unchanged between requesting and reading a result. Read
all results before writing to the table or closing its connection.
