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

# The dense matrix, identical to formulaic's model_matrix()
X = np.asarray(D)

# Predictions on new data, with the same coding, and their standard errors
sigma2 = np.sum((y - D @ beta) ** 2) / (D.n - D.p)
V = sigma2 * np.linalg.inv(XtX_)
D_new = D.with_data(df.head())
D_new @ beta
np.sqrt(XtX.quadratic_diagonal(D_new, V))

# Column sums by group
XtX.design_statistic(D, "sum", by=df["g"])

# Number of threads
XtX.threads(4)
```

Python has `qr()`, row selection `D[i]`, row scaling `s * D` and groupings. Python also has designs over DuckDB tables (`XtX.design_matrix(formula, con, table=...)`: `crossprod()`, `D.T @ y`, column sums and grouped statistics, computed in the database with the same SQL generator and assembly as R). Arithmetic between designs (`D1 - D0`), `within()`, designs of fitted models, columns, Parquet sources and compression of remote data are R only. See [`python/README.md`](python/README.md). To work on the code, see [`CONTRIBUTING.md`](CONTRIBUTING.md).
