# XtX

`XtX` builds model matrices from a formula and data, and computes with them without forming the dense matrix. A design keeps the factor codes, the numeric variables and the contrasts; products, sums and quadratic forms are computed from them directly, skipping the zeros of the dummy columns. The dense matrix, when you ask for it, is identical bit for bit to `model.matrix()` in R and to formulaic's `model_matrix()` in Python. Products and sums agree with the dense computation up to floating point rounding.

The R and Python packages share the same C kernels (`c/`). Documentation, benchmarks and recipes: <https://vincentarelbundock.github.io/XtX>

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
colSums(D)
D[dat$am == 1, ]                 # a subset is still a design

# The dense matrix is identical to model.matrix()
identical(as.matrix(D), model.matrix(~ cyl * hp + gear, dat))

# Predictions on new data, with the model's own coding, and their standard errors
mod <- lm(mpg ~ cyl * hp + gear, dat)
X <- design_matrix(mod, newdata = head(dat))
X %*% coef(mod)
sqrt(quadratic_diagonal(X, vcov(mod)))

# Column means by group
design_statistic(D, "mean", by = dat$am)

# Number of threads
options(xtx.threads = 4)
```

### Building iterative estimators in R

Use `design_prepare()` to reuse a design and `gram_operator()` to apply
weighted crossproducts and a preconditioner to one or several directions.
For example, the two columns below share the same design and weights.

```r
plan <- design_prepare(D)
Y <- cbind(mpg = dat$mpg, time = dat$qsec)
w <- 1 + dat$am
A <- gram_operator(plan, weights = w, ridge = 0.5, rhs = w * Y)
direction <- A$precondition(A$transpose)
product <- A$mult(direction)
```

See the [multi-response ridge example and benchmarks](notes/gram-many/README.md)
for a complete solver using only the public R API.

## Python

```bash
pip install "git+https://github.com/vincentarelbundock/XtX#subdirectory=python"
```

```python
import numpy as np
import pandas as pd
import XtX

df = pd.DataFrame({
    "y": np.random.normal(size=1000),
    "x": np.random.normal(size=1000),
    "f": np.random.choice(["a", "b", "c"], size=1000),
    "g": np.random.choice(["u", "v"], size=1000),
})
D = XtX.design_matrix("x * f + g", df)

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
D_new = XtX.design_matrix(D, df.head())
D_new @ beta
np.sqrt(XtX.quadratic_diagonal(D_new, V))

# Column sums by group
XtX.design_statistic(D, "sum", by=df["g"])

# Number of threads
XtX.options(threads=4)
```

The [website](https://vincentarelbundock.github.io/XtX/operations.html#r-and-python) compares what the two packages do, function by function. See [`python/README.md`](python/README.md) for the Python package. To work on the code, see [`CONTRIBUTING.md`](CONTRIBUTING.md).
