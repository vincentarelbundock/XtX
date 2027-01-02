#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Recipes])
#metadata((title: "Recipes")) <website-metadata>

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#calepin.chunk(echo: false, results: "hide")[
```r
options(width = 82)
```
]

#title()

Each recipe does one task with `XtX`, and its code runs on its own. The guides for #link("r.html")[R] and #link("python.html")[Python] explain the functions.

= Algebra

== Cross-products

Compute $X^top X$ and $X^top y$ from a formula and a data frame. The dense model matrix is never formed.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d <- read.csv(url)
D <- design_matrix(mpg ~ hp + factor(cyl), d)
crossprod(D)
crossprod(D, d$mpg)
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d = pl.read_csv(url)
D = model_matrix("~ hp + C(cyl)", d, materializer=XtX.FormulaicMaterializer)
D.crossprod()
D.T @ d["mpg"].to_numpy()
```
  ]
]

== Sparse matrix

Build a sparse model matrix directly from the factor codes, without a dense copy.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
library(Matrix)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d <- read.csv(url)
D <- design_matrix(~ factor(cyl) * factor(gear), d)
S <- as(D, "CsparseMatrix")
c(rows = nrow(S), columns = ncol(S), nonzero = nnzero(S))
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d = pl.read_csv(url)
D = model_matrix("~ C(cyl) * C(gear)", d, materializer=XtX.FormulaicMaterializer)
S = D.to_sparse()
S.shape, S.nnz
```
  ]
]

= Groups

== Group sums

Sum the columns of the model matrix within groups. Replace `"sum"` with `"mean"`, `"var"` or `"max"` for other statistics.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d <- read.csv(url)
D <- design_matrix(~ hp + factor(cyl), d)
design_statistic(D, "sum", by = d$gear)
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d = pl.read_csv(url)
D = model_matrix("~ hp + C(cyl)", d, materializer=XtX.FormulaicMaterializer)
XtX.design_statistic(D, "sum", by="gear")
```
  ]
]

== Weighted means

Average wages, schooling and the share of city residents by region, with survey weights.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/wooldridge/card.csv"
d <- read.csv(url)
D <- design_matrix(~ 0 + wage + educ + smsa, d)
design_statistic(D, "mean", by = d$south, weights = d$weight)
```
  ]

  #calepin.elements.tab("Python")[
```python
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/wooldridge/card.csv"
d = pl.read_csv(url)
D = model_matrix("~ 0 + wage + educ + smsa", d, materializer=XtX.FormulaicMaterializer)
XtX.design_statistic(D, "mean", by="south", weights=d["weight"].to_numpy())
```
  ]
]

== Group shares

Compute the share of professors of each rank, by sex. The mean of a dummy column is a share, and the dummies are never built.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/carData/Salaries.csv"
d <- read.csv(url)
D <- design_matrix(~ 0 + rank, d)
design_statistic(D, "mean", by = d$sex)
```
  ]

  #calepin.elements.tab("Python")[
```python
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/carData/Salaries.csv"
d = pl.read_csv(url)
D = model_matrix("~ 0 + rank", d, materializer=XtX.FormulaicMaterializer)
XtX.design_statistic(D, "mean", by="sex")
```
  ]
]

== Crosstabs

Count the rows in each pair of groups. The result is sparse, so both groupings can have thousands of levels.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/carData/Salaries.csv"
d <- read.csv(url)
g <- design_groups(d, "rank")
h <- design_groups(d, "sex")
N <- crossprod(g, h)
dimnames(N) <- list(g$levels$rank, h$levels$sex)
N
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX

url = "https://vincentarelbundock.github.io/Rdatasets/csv/carData/Salaries.csv"
d = pl.read_csv(url)
g = XtX.design_groups(d, "rank")
h = XtX.design_groups(d, "sex")
N = (g.T @ h).tocoo()
pl.DataFrame({
    "rank": np.array(g.levels["rank"])[N.row],
    "sex": np.array(h.levels["sex"])[N.col],
    "n": N.data})
```
  ]
]

== Group covariances

Compute one covariance matrix per group from the grouped cross-products and sums.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d <- read.csv(url)
D <- design_matrix(~ 0 + mpg + wt, d)
g <- design_groups(d, "cyl")
n <- design_statistic(g, "counts")
S <- crossprod(g, D)
A <- crossprod(D, by = g)
V <- lapply(seq_len(g$G), function(k) (A[, , k] - tcrossprod(S[k, ]) / n[k]) / (n[k] - 1))
setNames(V, g$levels$cyl)
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d = pl.read_csv(url)
D = model_matrix("~ 0 + mpg + wt", d, materializer=XtX.FormulaicMaterializer)
g = XtX.design_groups(d, "cyl")
n = g.counts[:, None, None]
S = g.T @ D
A = D.crossprod(by=g)
V = (A - S[:, :, None] * S[:, None, :] / n) / (n - 1)
for cyl, v in zip(g.levels["cyl"], V):
    print(cyl, v.round(3), sep="\n")
```
  ]
]

= Estimation

== Regression table

Report the coefficients of a linear model with their standard errors, t statistics, p-values and $R^2$.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d <- read.csv(url)
D <- design_matrix(~ hp + factor(cyl), d)
y <- d$mpg
V <- solve(crossprod(D))
b <- drop(V %*% crossprod(D, y))
e <- y - drop(D %*% b)
df <- nrow(D) - ncol(D)
se <- sqrt(diag(V) * sum(e^2) / df)
cbind(estimate = b, se = se, t = b / se, p = 2 * pt(-abs(b / se), df))
c(R2 = 1 - sum(e^2) / sum((y - mean(y))^2))
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix
from scipy.stats import t

url = "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d = pl.read_csv(url)
D = model_matrix("~ hp + C(cyl)", d, materializer=XtX.FormulaicMaterializer)
y = d["mpg"].to_numpy()
V = np.linalg.inv(D.crossprod())
b = V @ (D.T @ y)
e = y - D @ b
df = D.n - D.p
se = np.sqrt(np.diag(V) * (e @ e) / df)
pl.DataFrame({"term": list(D.columns), "estimate": b, "se": se,
              "t": b / se, "p": 2 * t.sf(np.abs(b / se), df)})
float(1 - (e @ e) / np.sum((y - y.mean()) ** 2))
```
  ]
]

== Least squares

Fit a linear model with a pivoted QR decomposition, which handles redundant columns as `lm()` does.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d <- read.csv(url)
D <- design_matrix(mpg ~ hp + factor(cyl), d)
qr.coef(qr(D), d$mpg)
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d = pl.read_csv(url)
D = model_matrix("~ hp + C(cyl)", d, materializer=XtX.FormulaicMaterializer)
b = XtX.qr(D).coef(d["mpg"].to_numpy())
dict(zip(D.columns, b.round(4).tolist()))
```
  ]
]

== Weights

Fit weighted least squares by solving $X^top W X beta = X^top W y$.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d <- read.csv(url)
D <- design_matrix(mpg ~ hp + factor(cyl), d)
w <- d$wt
drop(solve(crossprod(D, weights = w), crossprod(D, w * d$mpg)))
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d = pl.read_csv(url)
D = model_matrix("~ hp + C(cyl)", d, materializer=XtX.FormulaicMaterializer)
y, w = d["mpg"].to_numpy(), d["wt"].to_numpy()
b = np.linalg.solve(D.crossprod(weights=w), D.T @ (w * y))
dict(zip(D.columns, b.round(4).tolist()))
```
  ]
]

== Missing values

Drop incomplete rows and keep the response aligned with the design.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/airquality.csv"
d <- read.csv(url)
m <- design_matrices(Ozone ~ Solar.R + Wind + factor(Month), d)
c(data = nrow(d), design = nrow(m$x))
qr.coef(qr(m$x), m$y)
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/airquality.csv"
d = pl.read_csv(url, null_values="NA")
d = d.rename({"Solar.R": "Solar"})
m = model_matrix("Ozone ~ Solar + Wind + C(Month)", d, materializer=XtX.FormulaicMaterializer)
D, y = m.rhs, np.ravel(m.lhs)
d.height, D.n
b = XtX.qr(D).coef(y)
dict(zip(D.columns, b.round(4).tolist()))
```
  ]
]

== Wide factors

Fit a model with thousands of factor levels. The cross-product stays sparse, and so does the solver.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
library(Matrix)
set.seed(1)
n <- 1e5
d <- data.frame(x = rnorm(n), firm = factor(sample(5000, n, TRUE)))
d$y <- 2 * d$x + rnorm(n)
S <- as(design_matrix(~ x + firm, d), "CsparseMatrix")
b <- solve(crossprod(S), crossprod(S, d$y))
b["x", ]
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix
from scipy.sparse.linalg import spsolve

rng = np.random.default_rng(1)
n = 100_000
d = pl.DataFrame({"x": rng.normal(size=n), "firm": rng.integers(0, 5000, n)})
y = 2 * d["x"].to_numpy() + rng.normal(size=n)
D = model_matrix("~ x + C(firm)", d, materializer=XtX.FormulaicMaterializer)
S = D.to_sparse()
b = spsolve((S.T @ S).tocsc(), S.T @ y)
float(b[list(D.columns).index("x")])
```
  ]
]

== Logistic regression

Fit a logit model by Newton's method. Each step needs one matrix-vector product, one score and one weighted cross-product.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/infert.csv"
d <- read.csv(url)
D <- design_matrix(case ~ spontaneous + induced + education, d)
b <- numeric(ncol(D))
for (i in 1:25) {
    p <- plogis(drop(D %*% b))
    step <- drop(solve(crossprod(D, weights = p * (1 - p)), crossprod(D, d$case - p)))
    b <- b + step
    if (max(abs(step)) < 1e-10) break
}
b
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix
from scipy.special import expit

url = "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/infert.csv"
d = pl.read_csv(url)
D = model_matrix("~ spontaneous + induced + education", d, materializer=XtX.FormulaicMaterializer)
y = d["case"].to_numpy()
b = np.zeros(D.p)
for i in range(25):
    p = expit(D @ b)
    step = np.linalg.solve(D.crossprod(weights=p * (1 - p)), D.T @ (y - p))
    b = b + step
    if np.max(np.abs(step)) < 1e-10:
        break
dict(zip(D.columns, b.round(4).tolist()))
```
  ]
]

== Poisson regression

Fit a model of counts by Newton's method, starting from the mean of the response.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/warpbreaks.csv"
d <- read.csv(url)
D <- design_matrix(~ wool + tension, d)
y <- d$breaks
b <- c(log(mean(y)), numeric(ncol(D) - 1))
for (i in 1:25) {
    mu <- exp(drop(D %*% b))
    step <- drop(solve(crossprod(D, weights = mu), crossprod(D, y - mu)))
    b <- b + step
    if (max(abs(step)) < 1e-10) break
}
b
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/warpbreaks.csv"
d = pl.read_csv(url)
D = model_matrix("~ wool + tension", d, materializer=XtX.FormulaicMaterializer)
y = d["breaks"].to_numpy()
b = np.zeros(D.p)
b[0] = np.log(y.mean())
for i in range(25):
    mu = np.exp(D @ b)
    step = np.linalg.solve(D.crossprod(weights=mu), D.T @ (y - mu))
    b = b + step
    if np.max(np.abs(step)) < 1e-10:
        break
dict(zip(D.columns, b.round(4).tolist()))
```
  ]
]

== Robust regression

Fit Huber's M-estimator by iteratively reweighted least squares, so that outliers get less weight.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/carData/Duncan.csv"
d <- read.csv(url)
D <- design_matrix(prestige ~ income + education, d)
y <- d$prestige
w <- rep(1, nrow(D))
b <- numeric(ncol(D))
for (i in 1:100) {
    old <- b
    b <- drop(solve(crossprod(D, weights = w), crossprod(D, w * y)))
    if (max(abs(b - old)) < 1e-8) break
    e <- y - drop(D %*% b)
    s <- median(abs(e)) / 0.6745
    w <- pmin(1, 1.345 * s / abs(e))
}
b
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/carData/Duncan.csv"
d = pl.read_csv(url)
D = model_matrix("~ income + education", d, materializer=XtX.FormulaicMaterializer)
y = d["prestige"].to_numpy()
w = np.ones(D.n)
b = np.zeros(D.p)
for i in range(100):
    old = b
    b = np.linalg.solve(D.crossprod(weights=w), D.T @ (w * y))
    if np.max(np.abs(b - old)) < 1e-8:
        break
    e = y - D @ b
    s = np.median(np.abs(e)) / 0.6745
    w = np.minimum(1, 1.345 * s / np.abs(e))
dict(zip(D.columns, b.round(4).tolist()))
```
  ]
]

== Ridge

Shrink the slopes with a penalty in proportion to the variance of each column. One cross-product serves every penalty, and the intercept is not penalized.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d <- read.csv(url)
D <- design_matrix(~ hp + wt + qsec + drat, d)
A <- crossprod(D)
c <- crossprod(D, d$mpg)
P <- diag(nrow(D) * design_statistic(D, "var"))
sapply(c("0" = 0, "0.1" = 0.1, "1" = 1), function(k) drop(solve(A + k * P, c)))
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d = pl.read_csv(url)
D = model_matrix("~ hp + wt + qsec + drat", d, materializer=XtX.FormulaicMaterializer)
A = D.crossprod()
c = D.T @ d["mpg"].to_numpy()
P = np.diag(D.n * XtX.design_statistic(D, "var"))
b = {str(k): np.linalg.solve(A + k * P, c) for k in [0, 0.1, 1]}
pl.DataFrame({"term": list(D.columns), **b})
```
  ]
]

== Group regressions

Fit one regression per continent: life expectancy on the years since 1952. A single call computes the cross-products of every group.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/gapminder/gapminder.csv"
d <- read.csv(url)
D <- design_matrix(~ I(year - 1952), d)
g <- design_groups(d, "continent")
A <- crossprod(D, by = g)
c <- design_statistic(d$lifeExp * D, "sum", by = g)
b <- t(sapply(seq_len(g$G), function(k) solve(A[, , k], c[k, ])))
data.frame(g$levels, intercept = b[, 1], slope = b[, 2])
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/gapminder/gapminder.csv"
d = pl.read_csv(url)
D = model_matrix("~ I(year - 1952)", d, materializer=XtX.FormulaicMaterializer)
g = XtX.design_groups(d, "continent")
A = D.crossprod(by=g)
c = g.T @ (d["lifeExp"].to_numpy() * D)
b = np.linalg.solve(A, c[:, :, None])[:, :, 0]
pl.DataFrame({"continent": g.levels["continent"], "intercept": b[:, 0], "slope": b[:, 1]})
```
  ]
]

== Instrumental variables

Estimate the return to education by two-stage least squares, with proximity to a college as the instrument.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/wooldridge/card.csv"
d <- read.csv(url)
X <- design_matrix(~ educ + exper + black + south + smsa, d)
Z <- design_matrix(~ nearc4 + exper + black + south + smsa, d)
ZX <- crossprod(Z, X)
H <- solve(crossprod(Z), ZX)                   # first stage
V <- solve(crossprod(ZX, H))
b <- drop(V %*% crossprod(H, crossprod(Z, d$lwage)))
e <- d$lwage - drop(X %*% b)
se <- sqrt(diag(V) * sum(e^2) / (nrow(X) - ncol(X)))
cbind(estimate = b, se = se)
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/wooldridge/card.csv"
d = pl.read_csv(url)
X = model_matrix("~ educ + exper + black + south + smsa", d, materializer=XtX.FormulaicMaterializer)
Z = model_matrix("~ nearc4 + exper + black + south + smsa", d, materializer=XtX.FormulaicMaterializer)
y = d["lwage"].to_numpy()
ZX = Z.T @ X
H = np.linalg.solve(Z.crossprod(), ZX)          # first stage
V = np.linalg.inv(ZX.T @ H)
b = V @ (H.T @ (Z.T @ y))
e = y - X @ b
se = np.sqrt(np.diag(V) * (e @ e) / (X.n - X.p))
pl.DataFrame({"term": list(X.columns), "estimate": b, "se": se})
```
  ]
]

= Predictions

== New data

Predict for new rows, coded with the factor levels and the polynomial of the training data.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d <- read.csv(url)
D <- design_matrix(mpg ~ poly(hp, 2) + factor(cyl), d)
b <- qr.coef(qr(D), d$mpg)
new <- data.frame(hp = c(100, 150), cyl = 4)
drop(design_matrix(D, new) %*% b)
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d = pl.read_csv(url)
D = model_matrix("~ poly(hp, 2) + C(cyl)", d, materializer=XtX.FormulaicMaterializer)
b = XtX.qr(D).coef(d["mpg"].to_numpy())
new = pl.DataFrame({"hp": [100, 150], "cyl": [4, 4]})
D.model_spec.get_model_matrix(new) @ b
```
  ]
]

== Counterfactuals

Set a variable to one value in every row, then average the predictions.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d <- read.csv(url)
D <- design_matrix(mpg ~ poly(hp, 2) + factor(cyl), d)
b <- qr.coef(qr(D), d$mpg)
sapply(c(hp100 = 100, hp200 = 200), function(v) mean(within(D, hp <- v) %*% b))
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d = pl.read_csv(url)
D = model_matrix("~ poly(hp, 2) + C(cyl)", d, materializer=XtX.FormulaicMaterializer)
b = XtX.qr(D).coef(d["mpg"].to_numpy())
def average(v):
    D_v = D.model_spec.get_model_matrix(d.with_columns(hp=pl.lit(v)))
    return float(np.mean(D_v @ b))

{v: average(v) for v in [100, 200]}
```
  ]
]

== Average effects

Estimate the average effect of a change in one variable, with its standard error from the delta method.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d <- read.csv(url)
D <- design_matrix(mpg ~ poly(hp, 2) + factor(cyl), d)
b <- qr.coef(qr(D), d$mpg)
e <- d$mpg - drop(D %*% b)
V <- solve(crossprod(D)) * sum(e^2) / (nrow(D) - ncol(D))
J <- colMeans(within(D, hp <- d$hp + 10) - D)
c(estimate = sum(J * b), se = sqrt(drop(J %*% V %*% J)))
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d = pl.read_csv(url)
D = model_matrix("~ poly(hp, 2) + C(cyl)", d, materializer=XtX.FormulaicMaterializer)
b = XtX.qr(D).coef(d["mpg"].to_numpy())
e = d["mpg"].to_numpy() - D @ b
V = np.linalg.inv(D.crossprod()) * (e @ e) / (D.n - D.p)
D_10 = D.model_spec.get_model_matrix(d.with_columns(pl.col("hp") + 10))
J = (D_10 - D).mean(axis=0)
{"estimate": float(J @ b), "se": float(np.sqrt(J @ V @ J))}
```
  ]
]

== Cross-validation

Estimate the out-of-sample error with five folds. Subtract the cross-product of a fold from the total to get its training set, without reading the rows again.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d <- read.csv(url)
D <- design_matrix(~ hp + wt, d)
y <- d$mpg
fold <- rep(1:5, length.out = nrow(D))          # use sample() to shuffle
A <- crossprod(D, by = fold)
c <- design_statistic(y * D, "sum", by = fold)
b <- sapply(1:5, function(k) solve(rowSums(A, dims = 2) - A[, , k], colSums(c) - c[k, ]))
yhat <- (D %*% b)[cbind(seq_along(y), fold)]
c(RMSE = sqrt(mean((y - yhat)^2)))
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d = pl.read_csv(url)
D = model_matrix("~ hp + wt", d, materializer=XtX.FormulaicMaterializer)
y = d["mpg"].to_numpy()
fold = np.arange(D.n) % 5                       # use rng.permutation() to shuffle
A = D.crossprod(by=fold)
c = XtX.design_statistic(y * D, "sum", by=fold).to_numpy()
b = np.linalg.solve(A.sum(axis=0) - A, (c.sum(axis=0) - c)[:, :, None])[:, :, 0]
yhat = (D @ b.T)[np.arange(D.n), fold]
float(np.sqrt(np.mean((y - yhat) ** 2)))
```
  ]
]

= Uncertainty

== Intervals

Compute a 95% confidence interval for each fitted value. `quadratic_diagonal()` gives the diagonal of $X V X^top$ without the $n times n$ matrix.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d <- read.csv(url)
D <- design_matrix(mpg ~ hp + factor(cyl), d)
B <- solve(crossprod(D))
b <- drop(B %*% crossprod(D, d$mpg))
e <- d$mpg - drop(D %*% b)
df <- nrow(D) - ncol(D)
fit <- drop(D %*% b)
se <- sqrt(quadratic_diagonal(D, B * sum(e^2) / df))
head(cbind(fit, low = fit - qt(0.975, df) * se, high = fit + qt(0.975, df) * se), 3)
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix
from scipy.stats import t

url = "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d = pl.read_csv(url)
D = model_matrix("~ hp + C(cyl)", d, materializer=XtX.FormulaicMaterializer)
y = d["mpg"].to_numpy()
B = np.linalg.inv(D.crossprod())
b = B @ (D.T @ y)
e = y - D @ b
df = D.n - D.p
fit = D @ b
se = np.sqrt(XtX.quadratic_diagonal(D, B * (e @ e) / df))
q = t.ppf(0.975, df)
pl.DataFrame({"fit": fit, "low": fit - q * se, "high": fit + q * se}).head(3)
```
  ]
]

== Leverage

Find the observations that pull most on their own fitted values: the diagonal of $X (X^top X)^(-1) X^top$.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d <- read.csv(url)
D <- design_matrix(~ hp + factor(cyl), d)
h <- quadratic_diagonal(D, solve(crossprod(D)))
head(data.frame(car = d$rownames, leverage = h)[order(-h), ], 3)
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d = pl.read_csv(url)
D = model_matrix("~ hp + C(cyl)", d, materializer=XtX.FormulaicMaterializer)
h = XtX.quadratic_diagonal(D, np.linalg.inv(D.crossprod()))
pl.DataFrame({"car": d["rownames"], "leverage": h}).sort("leverage", descending=True).head(3)
```
  ]
]

== Heteroskedasticity

Compute HC3 standard errors, which allow the error variance to differ across observations.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d <- read.csv(url)
D <- design_matrix(mpg ~ hp + factor(cyl), d)
B <- solve(crossprod(D))
b <- drop(B %*% crossprod(D, d$mpg))
e <- d$mpg - drop(D %*% b)
h <- quadratic_diagonal(D, B)
V <- B %*% crossprod(D, weights = (e / (1 - h))^2) %*% B
sqrt(diag(V))
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d = pl.read_csv(url)
D = model_matrix("~ hp + C(cyl)", d, materializer=XtX.FormulaicMaterializer)
y = d["mpg"].to_numpy()
B = np.linalg.inv(D.crossprod())
b = B @ (D.T @ y)
e = y - D @ b
h = XtX.quadratic_diagonal(D, B)
V = B @ D.crossprod(weights=(e / (1 - h)) ** 2) @ B
dict(zip(D.columns, np.sqrt(np.diag(V)).round(4).tolist()))
```
  ]
]

== Clusters

Compute standard errors clustered by firm from the sums of the scores $e_i x_i$ within firms, without a small-sample correction.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/sandwich/PetersenCL.csv"
d <- read.csv(url)
D <- design_matrix(y ~ x, d)
B <- solve(crossprod(D))
b <- drop(B %*% crossprod(D, d$y))
e <- d$y - drop(D %*% b)
S <- design_statistic(e * D, "sum", by = d$firm)
sqrt(diag(B %*% crossprod(S) %*% B))
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/sandwich/PetersenCL.csv"
d = pl.read_csv(url)
D = model_matrix("~ x", d, materializer=XtX.FormulaicMaterializer)
y = d["y"].to_numpy()
B = np.linalg.inv(D.crossprod())
b = B @ (D.T @ y)
e = y - D @ b
S = XtX.design_statistic(e * D, "sum", by="firm").to_numpy()
dict(zip(D.columns, np.sqrt(np.diag(B @ S.T @ S @ B)).round(4).tolist()))
```
  ]
]

== Two-way clusters

Cluster by firm and by year: add the two clustered matrices, then subtract the one for their intersections.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/sandwich/PetersenCL.csv"
d <- read.csv(url)
D <- design_matrix(y ~ x, d)
B <- solve(crossprod(D))
b <- drop(B %*% crossprod(D, d$y))
e <- d$y - drop(D %*% b)
meat <- function(key) {
    crossprod(design_statistic(e * D, "sum", by = design_groups(D, d[key])))
}
M <- meat("firm") + meat("year") - meat(c("firm", "year"))
sqrt(diag(B %*% M %*% B))
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/sandwich/PetersenCL.csv"
d = pl.read_csv(url)
D = model_matrix("~ x", d, materializer=XtX.FormulaicMaterializer)
y = d["y"].to_numpy()
B = np.linalg.inv(D.crossprod())
b = B @ (D.T @ y)
e = y - D @ b

def meat(key):
    S = XtX.design_statistic(e * D, "sum", by=XtX.design_groups(D, key)).to_numpy()
    return S.T @ S

M = meat("firm") + meat("year") - meat(["firm", "year"])
dict(zip(D.columns, np.sqrt(np.diag(B @ M @ B)).round(4).tolist()))
```
  ]
]

== Bootstrap

Refit the model 999 times with random weights, on a design built only once. The nonparametric bootstrap counts how often each row is drawn, and the Bayesian bootstrap draws exponential weights.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/sandwich/PetersenCL.csv"
d <- read.csv(url)
D <- design_matrix(~ x, d)
n <- nrow(D)
set.seed(1)
refit <- function(w) drop(solve(crossprod(D, weights = w), crossprod(D, w * d$y)))
nonparametric <- replicate(999, refit(tabulate(sample(n, replace = TRUE), n)))
bayesian <- replicate(999, refit(rexp(n)))
cbind(nonparametric = apply(nonparametric, 1, sd), bayesian = apply(bayesian, 1, sd))
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/sandwich/PetersenCL.csv"
d = pl.read_csv(url)
D = model_matrix("~ x", d, materializer=XtX.FormulaicMaterializer)
y = d["y"].to_numpy()
rng = np.random.default_rng(1)

def refit(w):
    return np.linalg.solve(D.crossprod(weights=w), D.T @ (w * y))

def counts():
    return np.bincount(rng.integers(0, D.n, D.n), minlength=D.n)

nonparametric = np.array([refit(counts()) for _ in range(999)])
bayesian = np.array([refit(rng.exponential(size=D.n)) for _ in range(999)])
pl.DataFrame({
    "term": list(D.columns),
    "nonparametric": nonparametric.std(axis=0, ddof=1),
    "bayesian": bayesian.std(axis=0, ddof=1)})
```
  ]
]

== Cluster bootstrap

Draw whole firms instead of rows. Compute one cross-product per firm, then add up those of the firms drawn: no replicate reads the rows again.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/sandwich/PetersenCL.csv"
d <- read.csv(url)
D <- design_matrix(~ x, d)
g <- design_groups(d, "firm")
A <- matrix(crossprod(D, by = g), ncol = g$G)   # one column per firm
c <- design_statistic(d$y * D, "sum", by = g)   # one row per firm
set.seed(1)
b <- replicate(999, {
    w <- tabulate(sample(g$G, replace = TRUE), g$G)
    drop(solve(matrix(A %*% w, ncol(D)), crossprod(c, w)))
})
setNames(apply(b, 1, sd), colnames(D))
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/sandwich/PetersenCL.csv"
d = pl.read_csv(url)
D = model_matrix("~ x", d, materializer=XtX.FormulaicMaterializer)
g = XtX.design_groups(d, "firm")
A = D.crossprod(by=g)                           # one matrix per firm
c = g.T @ (d["y"].to_numpy() * D)               # one row per firm
rng = np.random.default_rng(1)

def draw():
    w = np.bincount(rng.integers(0, g.G, g.G), minlength=g.G)
    return np.linalg.solve(np.tensordot(w, A, axes=1), w @ c)

b = np.array([draw() for _ in range(999)])
dict(zip(D.columns, b.std(axis=0, ddof=1).round(4).tolist()))
```
  ]
]

= Fixed effects

== Demeaning

Compute the cross-product of the columns in deviation from their group means. It needs only $X^top X$ and the sums by group, so the demeaned matrix is never formed.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d <- read.csv(url)
D <- design_matrix(~ 0 + mpg + hp + wt, d)
g <- design_groups(d, "cyl")
n <- design_statistic(g, "counts")
S <- crossprod(g, D)
crossprod(D) - crossprod(S / sqrt(n))
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/datasets/mtcars.csv"
d = pl.read_csv(url)
D = model_matrix("~ 0 + mpg + hp + wt", d, materializer=XtX.FormulaicMaterializer)
g = XtX.design_groups(d, "cyl")
S = g.T @ D
D.crossprod() - S.T @ (S / g.counts[:, None])
```
  ]
]

== One-way

Estimate a slope with firm fixed effects. Solve the demeaned normal equations instead of building one dummy column per firm.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/sandwich/PetersenCL.csv"
d <- read.csv(url)
D <- design_matrix(~ 0 + x, d)
g <- design_groups(d, "firm")
n <- design_statistic(g, "counts")
S <- crossprod(g, D)
A <- crossprod(D) - crossprod(S / sqrt(n))
b <- crossprod(D, d$y) - crossprod(S, crossprod(g, d$y) / n)
drop(solve(A, b))
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/sandwich/PetersenCL.csv"
d = pl.read_csv(url)
D = model_matrix("~ 0 + x", d, materializer=XtX.FormulaicMaterializer)
g = XtX.design_groups(d, "firm")
S = g.T @ D
y = d["y"].to_numpy()
A = D.crossprod() - S.T @ (S / g.counts[:, None])
b = D.T @ y - S.T @ ((g.T @ y) / g.counts)
np.linalg.solve(A, b)
```
  ]
]

== Two-way

Add year fixed effects: keep the years as a factor in the design, and demean by firm. The first column is the intercept, which demeaning removes.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/sandwich/PetersenCL.csv"
d <- read.csv(url)
D <- design_matrix(~ x + factor(year), d)
g <- design_groups(d, "firm")
n <- design_statistic(g, "counts")
S <- crossprod(g, D)
A <- crossprod(D) - crossprod(S / sqrt(n))
b <- crossprod(D, d$y) - crossprod(S, crossprod(g, d$y) / n)
solve(A[-1, -1], b[-1, ])["x"]
```
  ]

  #calepin.elements.tab("Python")[
```python
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/sandwich/PetersenCL.csv"
d = pl.read_csv(url)
D = model_matrix("~ x + C(year)", d, materializer=XtX.FormulaicMaterializer)
g = XtX.design_groups(d, "firm")
S = g.T @ D
y = d["y"].to_numpy()
A = D.crossprod() - S.T @ (S / g.counts[:, None])
b = D.T @ y - S.T @ ((g.T @ y) / g.counts)
beta = np.linalg.solve(A[1:, 1:], b[1:])
float(beta[list(D.columns)[1:].index("x")])
```
  ]
]

= Databases

== DuckDB

Compute coefficients and clustered standard errors in a DuckDB table. The rows stay in the database, and only small matrices come back.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/sandwich/PetersenCL.csv"
d <- read.csv(url)
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbWriteTable(con, "panel", d)
D <- design_matrix(y ~ x, con, table = "panel")
B <- solve(crossprod(D))
b <- drop(B %*% crossprod(D, "y"))
e <- with(D, y - D %*% b)
S <- design_statistic(e * D, "sum", by = "firm")
cbind(estimate = b, se = sqrt(diag(B %*% crossprod(S) %*% B)))
DBI::dbDisconnect(con)
```
  ]

  #calepin.elements.tab("Python")[
```python
import duckdb
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/sandwich/PetersenCL.csv"
d = pl.read_csv(url)
con = duckdb.connect()
_ = con.execute("CREATE TABLE panel AS SELECT * FROM d")
D = model_matrix("~ x", con.table("panel"), materializer=XtX.FormulaicMaterializer)
B = np.linalg.inv(D.crossprod())
b = B @ (D.T @ "y")
e = D.column("y") - D @ b
S = XtX.design_statistic(e * D, "sum", by="firm").to_numpy()
se = np.sqrt(np.diag(B @ S.T @ S @ B))
pl.DataFrame({"term": list(D.columns), "estimate": b, "se": se})
con.close()
```
  ]
]

== Parquet

Fit a linear model on a Parquet file by giving its path in place of the data frame. DuckDB reads the file.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/sandwich/PetersenCL.csv"
d <- read.csv(url)
path <- tempfile(fileext = ".parquet")
con <- DBI::dbConnect(duckdb::duckdb())
duckdb::duckdb_register(con, "d", d)
invisible(DBI::dbExecute(con, sprintf("COPY d TO '%s' (FORMAT PARQUET)", path)))
DBI::dbDisconnect(con)

D <- design_matrix(y ~ x, path)
drop(solve(crossprod(D), crossprod(D, "y")))
```
  ]

  #calepin.elements.tab("Python")[
```python
import os
import tempfile
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/sandwich/PetersenCL.csv"
d = pl.read_csv(url)
path = os.path.join(tempfile.mkdtemp(), "panel.parquet")
d.write_parquet(path)

D = model_matrix("~ x", path, materializer=XtX.FormulaicMaterializer)
np.linalg.solve(D.crossprod(), D.T @ "y")
```
  ]
]

== Lazy demeaning

Estimate a slope with firm fixed effects in the database. With `lazy`, the firm means stay there too.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
url <- "https://vincentarelbundock.github.io/Rdatasets/csv/sandwich/PetersenCL.csv"
d <- read.csv(url)
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbWriteTable(con, "panel", d)
D <- design_matrix(y ~ x, con, table = "panel")
g <- design_groups(D, "firm", lazy = TRUE)
Z <- cbind(x = with(D, x), y = with(D, y))
A <- crossprod(Z - g %*% design_statistic(Z, "mean", by = g))
A[1, 2] / A[1, 1]
DBI::dbDisconnect(con)
```
  ]

  #calepin.elements.tab("Python")[
```python
import duckdb
import numpy as np
import polars as pl
import XtX
from formulaic import model_matrix

url = "https://vincentarelbundock.github.io/Rdatasets/csv/sandwich/PetersenCL.csv"
d = pl.read_csv(url)
con = duckdb.connect()
_ = con.execute("CREATE TABLE panel AS SELECT * FROM d")
D = model_matrix("~ x", con.table("panel"), materializer=XtX.FormulaicMaterializer)
g = XtX.design_groups(D, "firm", lazy=True)
Z = XtX.column_stack([D.column("x"), D.column("y")])
W = Z - g @ ((g.T @ Z) / g.counts[:, None])
A = W.T @ W
float(A[0, 1] / A[0, 0])
con.close()
```
  ]
]
