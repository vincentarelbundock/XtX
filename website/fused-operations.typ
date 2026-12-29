#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Fused operations with `design_fuse()` and `design_fuse()`])
#metadata((title: "Fused operations")) <website-metadata>

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#calepin.chunk(echo: false, results: "hide")[
```python
import numpy as np
import pandas as pd
import XtX

mtcars = pd.DataFrame({
    "mpg": [21, 21, 22.8, 21.4, 18.7, 18.1, 14.3, 24.4, 22.8, 19.2, 17.8, 16.4, 17.3, 15.2, 10.4, 10.4, 14.7, 32.4, 30.4, 33.9, 21.5, 15.5, 15.2, 13.3, 19.2, 27.3, 26, 30.4, 15.8, 19.7, 15, 21.4],
    "cyl": [6, 6, 4, 6, 8, 6, 8, 4, 4, 6, 6, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 8, 8, 8, 8, 4, 4, 4, 8, 6, 8, 4],
    "hp": [110, 110, 93, 110, 175, 105, 245, 62, 95, 123, 123, 180, 180, 180, 205, 215, 230, 66, 52, 65, 97, 150, 150, 245, 175, 66, 91, 113, 264, 175, 335, 109],
    "wt": [2.62, 2.875, 2.32, 3.215, 3.44, 3.46, 3.57, 3.19, 3.15, 3.44, 3.44, 4.07, 3.73, 3.78, 5.25, 5.424, 5.345, 2.2, 1.615, 1.835, 2.465, 3.52, 3.435, 3.84, 3.845, 1.935, 2.14, 1.513, 3.17, 2.77, 3.57, 2.78],
    "am": [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
}).astype({"mpg": float})
```
]

#title()

A prediction and its standard error use the same design. Compute the fitted means with ordinary multiplication and the variances with `quadratic_diagonal()`. Use #link("reference/r/design_fuse.html")[`design_fuse()`] to combine operations such as the weighted products below.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
fit <- lm(mpg ~ wt * factor(cyl), mtcars)
cars <- head(mtcars, 3)
X <- design_matrix(fit, newdata = cars)

yhat <- drop(X %*% coef(fit))
se <- sqrt(quadratic_diagonal(X, vcov(fit)))
cbind(fit = yhat, se = se)
```
  ]

  #calepin.elements.tab("Python")[
```python
from formulaic import model_matrix

D = model_matrix("~ wt * C(cyl)", mtcars, materializer=XtX.FormulaicMaterializer)
y = mtcars["mpg"].to_numpy()
XX = D.crossprod()
beta = np.linalg.solve(XX, D.T @ y)
V = np.linalg.inv(XX) * np.sum((y - D @ beta) ** 2) / (D.n - D.p)
X = D.model_spec.get_model_matrix(mtcars[:3])

yhat = X @ beta
se = np.sqrt(XtX.quadratic_diagonal(X, V))
pd.DataFrame({"fit": yhat, "se": se})
```
  ]
]

With coefficient covariance $V$, the variance of the fitted mean at row $i$ is $x_i^top V x_i$. XtX computes the diagonal of $X V X^top$ directly, avoiding an $n times n$ matrix. Check both results against a reference calculation.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
ref <- predict(fit, cars, se.fit = TRUE)
all.equal(yhat, as.vector(ref$fit))
all.equal(se, as.vector(ref$se.fit))
```
  ]

  #calepin.elements.tab("Python")[
```python
dense = np.asarray(X)
np.allclose(yhat, dense @ beta)
np.allclose(se, np.sqrt(np.diag(dense @ V @ dense.T)))
```
  ]
]

= Weighted least squares

Use #link("reference/r/design_matrices.html")[`design_matrices()`] to keep the design, response and weights aligned through subsetting and missing-value removal. For a full-rank weighted least squares fit we need two products, $X^top W X$ and $X^top W y$, where $W = "diag"(w)$. We can skip the response sum of squares.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
m <- design_matrices(mpg ~ wt + factor(cyl), mtcars, weights = 1 + am)
X <- m$x
w <- m$weights
z <- design_fuse({
    list(xtwx = crossprod(X, w * X), xtwy = crossprod(w * X, m$y))
})
b <- drop(solve(z$xtwx, z$xtwy))
ref <- lm(mpg ~ wt + factor(cyl), mtcars, weights = 1 + am)
all.equal(b, coef(ref))
```
  ]

  #calepin.elements.tab("Python")[
```python
m = model_matrix("mpg ~ wt + C(cyl)", mtcars, materializer=XtX.FormulaicMaterializer)
D = m.rhs
y, w = np.ravel(m.lhs), D.column("1 + am")
with XtX.design_fuse() as z:
    z.output(xtwx=D.crossprod(weights=w), xtwy=D.T @ (w * y))
b = np.linalg.solve(z["xtwx"], z["xtwy"]).ravel()
dict(zip(D.columns, b.round(4).tolist()))
```
  ]
]

The names `xtwx` and `xtwy` are up to you. For a response vector, add `sum(w * y^2)` in R or `(w * y**2).sum()` in Python if you also need $y^top W y$. For the diagonal alone, use `gram_diagonal(X, weights = w)` in R or `XtX.gram_diagonal(D, weights=w)` in Python.

= A logistic regression step

For a binary response, the gradient of the negative log likelihood is $X^top (p - y)$ and its Hessian is $X^top W X$, where $p$ is the fitted probability and $W$ has diagonal $p (1-p)$. Write the two products and the loss in a #link("reference/r/design_fuse.html")[`design_fuse()`] block. The helper computes $log(1+exp(s))$ using only nonpositive arguments to the exponential, even for large predictors.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
m <- design_matrices(am ~ wt + hp, mtcars)
b <- numeric(ncol(m$x))

binary_loss <- function(eta, y) {
    s <- (1 - 2 * y) * eta
    a <- abs(s)
    sum((s / 2 + a / 2) + log1p(exp(-a)))
}

evaluate <- function(X, y) {
    design_fuse({
        eta <- X %*% b
        p <- plogis(eta)
        w <- p * (1 - p)
        list(value = binary_loss(eta, y),
             gradient = crossprod(X, p - y),
             hessian = crossprod(X, w * X))
    })
}

step <- evaluate(m$x, m$y)
trial <- b - drop(solve(step$hessian, step$gradient))
c(before = step$value, after = binary_loss(m$x %*% trial, m$y))
```
  ]

  #calepin.elements.tab("Python")[
```python
from scipy.special import expit

m = model_matrix("am ~ wt + hp", mtcars, materializer=XtX.FormulaicMaterializer)
D, y = m.rhs, np.ravel(m.lhs)
b = np.zeros(D.p)

def binary_loss(eta, y):
    s = (1 - 2 * y) * eta
    a = np.abs(s)
    return np.sum((s / 2 + a / 2) + np.log1p(np.exp(-a)))

def evaluate(X, y):
    with XtX.design_fuse() as out:
        eta = X @ b
        p = expit(eta)
        w = p * (1 - p)
        out.output(value=binary_loss(eta, y),
                   gradient=X.T @ (p - y),
                   hessian=X.crossprod(weights=w))
    return dict(out)

step = evaluate(D, y)
trial = b - np.linalg.solve(step["hessian"], step["gradient"])
{"before": round(step["value"], 5), "after": round(binary_loss(D @ trial, y), 5)}
```
  ]
]

This takes one Newton step. The caller decides whether to accept the proposed coefficients and when to stop. In R, call `plogis()` directly inside the block so XtX can defer it. In Python, pass a one-dimensional response to match the shape of `X @ b`.

= Grouped scores

The gradient contributions of observations with the same number of cylinders can be summed with a grouped product. Their column sums recover the gradient. Since the objective is the negative log likelihood, these contributions have the opposite sign to the log-likelihood scores.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
X <- m$x
g <- design_groups(X, mtcars$cyl)
scores <- design_fuse({
    p <- plogis(X %*% b)
    crossprod(g, (p - m$y) * X)
})
all.equal(colSums(scores), drop(step$gradient))
```
  ]
  #calepin.elements.tab("Python")[
```python
g = XtX.design_groups(D, mtcars["cyl"])
with XtX.design_fuse() as out:
    p = expit(D @ b)
    out.output(scores=g.T @ ((p - y) * D))
np.allclose(np.asarray(out["scores"]).sum(axis=0), step["gradient"])
```
  ]
]

= What runs together

For supported in-memory designs, `design_fuse()` can evaluate the predictor, row arithmetic, a weighted Gram, a right-hand side and an optional scalar sum in small blocks called tiles. Requesting a full row vector such as `p` can require a separate calculation. As with `crossprod()`, sums can differ from a dense calculation by floating-point rounding.

On #link("out-of-core.html")[DuckDB or Parquet data], direct products run in SQL, and weighted and unweighted products share a scan. To share it with other operations too, see #link("#any-operations-of-a-database")[`design_fuse()`]. Row-wise predictions and quadratic forms stay lazy. To evaluate a local loss on batches of rows, use #link("reference/r/design_reduce.html")[`design_reduce()`] to supply each batch with its own response and add the partial results. The same pattern works with a replayable reader.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
read_batch <- function(i) mtcars[(8 * i - 7):(8 * i), ]
stream <- design_matrix(~ wt + hp, read_batch,
                        n_chunks = 4, prototype = mtcars)
all.equal(design_reduce(stream, evaluate, y = "am"), step)
```
  ]

  #calepin.elements.tab("Python")[
```python
def read_batch(i):                       # i = 0, 1, 2, 3
    return mtcars[8 * i:8 * (i + 1)]

stream = XtX.from_batches(D, read_batch, n_chunks=4)
total = XtX.design_reduce(stream, evaluate, "am")
all(np.allclose(total[k], step[k]) for k in step)
```
  ]
]

For repeated products with a very wide design, #link("reference/r/gram_operator.html")[`gram_operator()`] can apply the weighted Gram to a vector without storing a full $p times p$ matrix.

= Any operations of a database

#link("reference/r/design_fuse.html")[`design_fuse()`] takes any operations of the package, each under a name. On the data of a database, those that sum over the same rows become one query, in which each sum appears once.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbWriteTable(con, "cars", mtcars)
D <- design_matrix(~ wt + factor(cyl), con, table = "cars")
mpg <- with(D, mpg)

z <- design_fuse(
    xtx = crossprod(D),
    xty = crossprod(D, mpg),
    b = solve(xtx, xty),
    rss = sum((mpg - D %*% b)^2),
    meat = crossprod(D, (mpg - D %*% b)^2 * D)
)
bread <- solve(z$xtx)
cbind(b = drop(z$b), se = sqrt(diag(bread %*% z$meat %*% bread)))
```
  ]

  #calepin.elements.tab("Python")[
```python
import duckdb

con = duckdb.connect()
_ = con.execute("CREATE TABLE cars AS SELECT * FROM mtcars")
R = model_matrix("~ wt + C(cyl)", con.table("cars"), materializer=XtX.FormulaicMaterializer)
mpg = R.column("mpg")

z = XtX.design_fuse(
    xtx=lambda: R.crossprod(),
    xty=lambda: R.T @ mpg,
    b=lambda xtx, xty: np.linalg.solve(xtx, xty),
    rss=lambda b: ((mpg - R @ b) ** 2).sum(),
    meat=lambda b: R.crossprod(weights=(mpg - R @ b) ** 2),
)
bread = np.linalg.inv(z["xtx"])
pd.DataFrame({"b": z["b"], "se": np.sqrt(np.diag(bread @ z["meat"] @ bread))}, index=R.columns)
```
  ]
]

Each expression is written as it would be alone, and gives the same result, up to floating-point rounding. In Python it is a function, because Python would otherwise compute it before the call.

An expression can use the results of earlier arguments, by their names in R and as the arguments of the function in Python. Here `b` waits for `xtx` and `xty`, and `rss` and `meat` wait for `b`. The sums that are ready at the same time are computed together, so this regression with robust standard errors takes two queries. In R, a name refers to an earlier argument if there is one, and otherwise to a variable.

The operations may use several designs, columns and groupings. What they share decides the number of queries:

- Operations on the same rows of the same table share a scan. A design leaves out its rows with missing values, so designs with other missing values have other rows.
- Sums by the factors of the designs share a query when their levels have at most 10,000 combinations. XtX adds the cells up again for each operation.
- Sums by a grouping, `by = g`, share a query with other sums by `g` over the same factors, such as weighted and unweighted sums of one design, or sums of several sets of columns.

In the named form, a step inside of an expression is not seen: `sum((y - mean(y))^2)` needs two queries and runs the second alone. Write `m = mean(y), tss = sum((y - m)^2)` to share both. In memory the named operations run one after the other.

= Writing the regression as a block

A block lets you reuse a helper function unchanged. XtX records the operations on its objects while the helper runs. It follows dependencies from the requested results, skips unused operations and combines independent reductions. The regression below uses one query for the normal equations and another for the residual sums of squares and the middle matrix of the robust covariance estimator.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
robust <- function(D, y) {
    A <- crossprod(D)
    b <- solve(A, crossprod(D, y))
    e <- y - D %*% b
    meat <- crossprod(D, weights = e^2)
    V <- solve(A) %*% meat %*% solve(A)
    list(beta = b, se = sqrt(diag(V)), rss = sum(e^2))
}
out <- design_fuse({ robust(D, mpg) })
cbind(beta = drop(out$beta), se = out$se)
```
  ]
  #calepin.elements.tab("Python")[
```python
def robust(D, y):
    A = D.T @ D
    b = np.linalg.solve(A, D.T @ y)
    e = y - D @ b
    meat = D.crossprod(weights=e ** 2)
    V = np.linalg.inv(A) @ meat @ np.linalg.inv(A)
    return b, np.sqrt(np.diag(V)), (e ** 2).sum()

with XtX.design_fuse() as out:
    beta, se, rss = robust(R, mpg)
    out.output(beta=beta, se=se, rss=rss)
pd.DataFrame({"beta": out["beta"], "se": out["se"]}, index=R.columns)
```
  ]
]

R returns the last expression of the block. Python collects the values you name in `out.output()` when the context closes. Use the returned values outside the block. Keep the source data unchanged until evaluation finishes. Plain R or NumPy operations on ordinary inputs execute immediately. In Python, `out.input(x)` brings an array into the graph.

Inside a block, `design_explain(x)` in R or `out.explain(x)` in Python shows the plan for `x`. Negative stages mark unused nodes. Odd stages group independent reductions and even stages run the algebra between them. Use `design_compute(x)` or `out.compute(x)` when a condition or an external function needs a concrete value. Printing or coercion can also trigger evaluation.

= Compressing a block

For a DuckDB design with many repeated predictor values, request compression once for the whole block. XtX groups the rows by predictor values and any cluster keys. It collects the count and the sums needed by the requested products. A local solve can then feed a second reduction over the same cells.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
compressed <- design_fuse({ robust(D, mpg) }, compress = TRUE)
all.equal(compressed, out)
```
  ]
  #calepin.elements.tab("Python")[
```python
with XtX.design_fuse(compress=True) as compressed:
    beta, se, rss = robust(R, mpg)
    compressed.output(beta=beta, se=se, rss=rss)
np.allclose(compressed["beta"], out["beta"])
```
  ]
]

This example needs the sums of `y` and its square in each cell to preserve variation within cells. For a fresh R design with SQL predictors, XtX learns factor levels from the grouped rows. Asking for column names or width first may cause separate queries. DuckDB also checks the source schema without reading observations. Explicit computation inside the block starts a new batch. Use one remote design per compressed block. The cell design must fit in memory, with a default limit of one million cells. Unsupported row operations raise an error. Leave compression off when you need individual rows, or when large offsets or nearly perfect fits make subtraction of raw moments inaccurate.

= Grouped transformations

For a #link("recipes/demeaning.html")[within transformation], the block can compute the local cross-product in blocks of rows without storing a full matrix of demeaned values. With a database, XtX can join grouped means directly and reuse rows in later sweeps through common table expressions.

For example, suppose `g` and `h` are two groupings of a remote design `Z`. On DuckDB, creating these groupings and running the block together take one statement. The same holds when a helper creates the groupings inside the block. Only the final cross-product comes back.

```r
Z <- D
g <- design_groups(Z, "cyl")
h <- design_groups(Z, "am")
design_fuse({
    M <- design_statistic(Z, "mean", by = g)
    W <- Z - g %*% M
    S <- design_statistic(W, "sum", by = h)
    crossprod(S)
})
```

```python
Z = R
g = XtX.design_groups(Z, "cyl")
h = XtX.design_groups(Z, "am")
with XtX.design_fuse() as out:
    M = (g.T @ Z) / g.counts[:, None]
    W = Z - g @ M
    S = h.T @ W
    out.output(gram=S.T @ S)
```

If you also need the number of groups, return `list(gram = crossprod(S), groups = h$G)` in R or request `out.output(gram=S.T @ S, groups=h.G)` in Python. The database can count the grouped rows in the same statement. Returning the grouped sums themselves reads the keys and sums together, then orders them locally.

One statement can still read the same table several times. The database decides whether to store or recompute the rows of a common table expression. A local solve usually separates two database statements. Compression can avoid the second scan when the first one supplies all the required sums.

#calepin.chunk(echo: false, results: "hide")[
```r
DBI::dbDisconnect(con, shutdown = TRUE)
```
]

= Differences in Python

- `design_reduce()` numbers the batches from 0. Its inputs can also go by keyword, as `design_reduce(stream, evaluate, y="am")`, which its argument `compress` needs.
- With DuckDB or Parquet data, the response of the formula must be numeric.

Reference: #link("reference/python/XtX.design_fuse.html")[design_fuse], #link("reference/python/XtX.from_batches.html")[from_batches], #link("reference/python/XtX.design_reduce.html")[design_reduce], #link("reference/python/XtX.gram_operator.html")[gram_operator].
