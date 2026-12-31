#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Several results at once with `design_fuse()` and `design_reduce()`])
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

`design_fuse()` computes the results of a block of code together. The code is ordinary R or Python, and the results are those of the operations one by one, up to rounding. In memory, products that share a prediction or weights are computed in small blocks of rows, without storing one vector per step. In a database, sums over the same rows share queries.

In a block, a weighted cross-product may scale rows by the square root of the weights, so rounding differences can become visible when large terms nearly cancel. For the arithmetic as written, compute that product outside the block.

`design_reduce()` calls a function on batches of rows and adds the results. It is for data that arrive in pieces, and for functions that `design_fuse()` cannot follow.

= A logistic regression step

For a binary response, the gradient of the negative log likelihood is $X^top (p - y)$ and its Hessian is $X^top W X$, where $p$ is the fitted probability and $W$ has diagonal $p (1-p)$. The block returns the two products and the loss. The helper computes $log(1+exp(s))$ without large exponentials.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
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
        list(value = binary_loss(eta, y),
             gradient = crossprod(X, p - y),
             hessian = crossprod(X, weights = p * (1 - p)))
    })
}

step <- evaluate(m$x, m$y)
trial <- b - drop(solve(step$hessian, step$gradient))
c(before = step$value, after = binary_loss(m$x %*% trial, m$y))
```
  ]

  #calepin.elements.tab("Python")[
```python
from formulaic import model_matrix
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
        out.output(value=binary_loss(eta, y),
                   gradient=X.T @ (p - y),
                   hessian=X.crossprod(weights=p * (1 - p)))
    return dict(out)

step = evaluate(D, y)
trial = b - np.linalg.solve(step["hessian"], step["gradient"])
{"before": round(step["value"], 5), "after": round(binary_loss(D @ trial, y), 5)}
```
  ]
]

This takes one Newton step. The caller decides whether to accept the coefficients and when to stop. In R, write `plogis()` in the block itself. In Python, use a response with one dimension, as `X @ b` has.

A grouping gives the sums of the gradient by group. Here the groups are the numbers of cylinders, and the sums over groups give the gradient back:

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

= A regression in a database

The function below computes least squares coefficients, their robust covariance matrix and the residual sum of squares. It knows nothing of databases. Called alone, each sum is a query. In a block, this regression takes two: one for $X^top X$ and $X^top y$, and one for the sums that need the coefficients. A design with factors may need one more, to read their levels.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
robust <- function(D, y) {
    A <- crossprod(D)
    b <- solve(A, crossprod(D, y))
    e <- y - D %*% b
    meat <- crossprod(D, weights = e^2)
    list(beta = b, vcov = solve(A) %*% meat %*% solve(A), rss = sum(e^2))
}

con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbWriteTable(con, "cars", mtcars)
D <- design_matrix(~ wt + factor(cyl), con, table = "cars")
mpg <- with(D, mpg)

out <- design_fuse({ robust(D, mpg) })
cbind(beta = drop(out$beta), se = sqrt(diag(out$vcov)))
```
  ]
  #calepin.elements.tab("Python")[
```python
import duckdb

def robust(D, y):
    A = D.crossprod()
    b = np.linalg.solve(A, D.T @ y)
    e = y - D @ b
    meat = D.crossprod(weights=e ** 2)
    return b, np.linalg.inv(A) @ meat @ np.linalg.inv(A), (e ** 2).sum()

con = duckdb.connect()
_ = con.execute("CREATE TABLE cars AS SELECT * FROM mtcars")
R = model_matrix("~ wt + C(cyl)", con.table("cars"), materializer=XtX.FormulaicMaterializer)
mpg = R.column("mpg")

with XtX.design_fuse() as out:
    beta, vcov, rss = robust(R, mpg)
    out.output(beta=beta, vcov=vcov, rss=rss)
pd.DataFrame({"beta": out["beta"], "se": np.sqrt(np.diag(out["vcov"]))}, index=R.columns)
```
  ]
]

In R the block returns its last expression. In Python, `out.output()` names the results, which are ready when the block ends. Only what these results need is computed.

R can defer products of ordinary double matrices. Inside a loop those products run eagerly, so put a block inside each iteration to optimize them. In Python, register an array with `out.input()`. For an R design, `diag(D %*% V %*% t(D))` returns an unnamed vector even when the dense matrix has row names. Results of the block are not numbers yet. In R, a function that XtX does not know, such as one of another package, gets their values, and so does a condition. In Python, `out.compute(x)` gives the value of `x` (in R, `design_compute(x)`). `design_explain(x)` or `out.explain(x)` shows how `x` will be computed. Leave the data unchanged until the block ends. In Python, blocks cannot be nested.

= Named results

The results can also be given as arguments, each with a name. A later one can use the earlier ones, by their names in R and as arguments of a function in Python:

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
z <- design_fuse(
    xtx = crossprod(D),
    xty = crossprod(D, mpg),
    b = solve(xtx, xty),
    rss = sum((mpg - D %*% b)^2),
    meat = crossprod(D, weights = (mpg - D %*% b)^2)
)
all.equal(z$rss, out$rss)
```
  ]

  #calepin.elements.tab("Python")[
```python
z = XtX.design_fuse(
    xtx=lambda: R.crossprod(),
    xty=lambda: R.T @ mpg,
    b=lambda xtx, xty: np.linalg.solve(xtx, xty),
    rss=lambda b: ((mpg - R @ b) ** 2).sum(),
    meat=lambda b: R.crossprod(weights=(mpg - R @ b) ** 2),
)
np.allclose(z["rss"], out["rss"])
```
  ]
]

This form is for databases: in memory, the operations run one after the other. A step inside an expression is not shared. `sum((y - mean(y))^2)` takes two queries and shares only the first, so write `m = mean(y), tss = sum((y - m)^2)`.

= What shares a query

Operations share a query only if they read the same rows of the same table. A design leaves out its rows with missing values, so designs with other missing values have other rows. Among them, these share a query:

- Sums by the factors of the designs, when their levels have at most 10,000 combinations.
- Sums by the same groups, such as weighted and unweighted sums of one design.

Otherwise a shared query would compute sums that nobody reads, so `design_fuse()` sends separate ones. For a design of three factors with 100 levels each, $X^top X$ and $X^top y$ are two queries, because $X^top X$ needs the pairs of factors and $X^top y$ needs each factor. In a block, `design_explain(x, details = TRUE)` or `out.explain(x, details=True)` shows the queries.

= Compressing the rows

When many rows have the same predictors, ask for one query that groups them. XtX reads the number of rows and the sums of each group, then computes everything else from the groups, here the whole regression:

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
    beta, vcov, rss = robust(R, mpg)
    compressed.output(beta=beta, vcov=vcov, rss=rss)
np.allclose(compressed["vcov"], out["vcov"])
```
  ]
]

Compression needs DuckDB or Parquet data, a block in braces or a `with` statement, and one design. The groups must fit in memory: more than a million is an error, unless you raise the option `remote_compress_max`. Results with one value per row are an error. The sums of squares are computed from the sums of $y$ and $y^2$, which loses digits when the fit is nearly perfect or $y$ is far from zero.

= Demeaned variables

A block can subtract the means of a grouping without writing the demeaned rows. For a database, the block below is one query, and only the final $p times p$ matrix comes back. It gives the cross-product of the sums by `h` of the variables demeaned by `g`:

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
g <- design_groups(D, "am")
h <- design_groups(D, "cyl")
design_fuse({
    W <- D - g %*% design_statistic(D, "mean", by = g)
    crossprod(design_statistic(W, "sum", by = h))
})
```
  ]
  #calepin.elements.tab("Python")[
```python
g = XtX.design_groups(R, "am")
h = XtX.design_groups(R, "cyl")
with XtX.design_fuse() as out:
    W = R - g @ ((g.T @ R) / g.counts[:, None])
    S = h.T @ W
    out.output(gram=S.T @ S)
out["gram"].round(4)
```
  ]
]

See #link("recipes/demeaning.html")[Demeaning] for regressions with fixed effects.

= Batches of rows

The function of `design_reduce()` receives a design in memory and the matching rows of the other inputs. Its results are added over the batches, so return sums and not means. The batches come from a function that reads piece `i`, from Arrow data, or from a database. On a design in memory the function is called once.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
read_batch <- function(i) mtcars[(8 * i - 7):(8 * i), ]    # i = 1, 2, 3, 4
stream <- design_matrix(~ wt + hp, read_batch, n_chunks = 4, prototype = mtcars)
all.equal(design_reduce(stream, evaluate, "am"), step)
```
  ]

  #calepin.elements.tab("Python")[
```python
def read_batch(i):                                         # i = 0, 1, 2, 3
    return mtcars[8 * i:8 * (i + 1)]

stream = XtX.from_batches(D, read_batch, n_chunks=4)
total = XtX.design_reduce(stream, evaluate, "am")
all(np.allclose(total[k], step[k]) for k in step)
```
  ]
]

#calepin.chunk(echo: false, results: "hide")[
```r
DBI::dbDisconnect(con, shutdown = TRUE)
```
]

Reference for R: #link("reference/r/design_fuse.html")[`design_fuse()`], #link("reference/r/design_reduce.html")[`design_reduce()`]. For Python: #link("reference/python/XtX.design_fuse.html")[`design_fuse()`], #link("reference/python/XtX.design_reduce.html")[`design_reduce()`], #link("reference/python/XtX.from_batches.html")[`from_batches()`].
