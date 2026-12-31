#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Preparing functions and sharing work in blocks])
#metadata((title: "Fused operations")) <website-metadata>

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#calepin.chunk(echo: false, results: "hide")[
```python
import numpy as np
import pandas as pd
import XtX
XtX.options(threads=1)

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

Use `design_prepare()` to evaluate an ordinary function repeatedly with different coefficients. Use `design_compile()` to bind the same function to different datasets. For a single calculation, `design_fuse()` records a block and evaluates the requested results. For data that arrive in pieces, `design_reduce()` calls a function on each batch and adds its results.

= A logistic regression step

For a binary response, the gradient of the negative log likelihood is $X^top (p - y)$ and its Hessian is $X^top W X$, where $p$ is the fitted probability and $W$ has diagonal $p (1-p)$. The block returns the two products and the loss. The expression for the loss computes $log(1+exp(s))$ without large exponentials.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
options(xtx.threads = 1L)
m <- design_matrices(am ~ wt + hp, mtcars)
b <- numeric(ncol(m$x))

evaluate <- function(X, y) {
    design_fuse({
        eta <- X %*% b
        p <- plogis(eta)
        s <- (1 - 2 * y) * eta
        a <- abs(s)
        list(value = sum((s / 2 + a / 2) + log1p(exp(-a))),
             gradient = crossprod(X, p - y),
             hessian = crossprod(X, X * as.vector(p * (1 - p))))
    })
}

step <- evaluate(m$x, m$y)
trial <- b - drop(solve(step$hessian, step$gradient))
s <- (1 - 2 * m$y) * (m$x %*% trial)
c(before = step$value, after = sum(pmax(s, 0) + log1p(exp(-abs(s)))))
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
                   hessian=X.T @ ((p * (1 - p))[:, None] * X))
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
    out.output(scores=g.T @ ((p - y)[:, None] * D))
np.allclose(np.asarray(out["scores"]).sum(axis=0), step["gradient"])
```
  ]
]

= Repeated evaluations

Use `design_prepare()` when a solver will call the same function at new coefficients. Write a function that takes a design `X`, coefficients `b` and any row inputs. Use simple assignments and return named sums, scores or cross-products. Keep loops, branching, helper calls and linear solves in the caller. The function below also works on a dense matrix.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
objective <- function(X, b, y) {
    e <- as.vector(X %*% b) - y
    list(loss = sum(0.5 * e * e), score = crossprod(X, e))
}
A <- design_matrix(~ wt, mtcars)
data <- list(y = mtcars$mpg)
run <- design_prepare(objective, A, fixed = data)
run(b = c(30, -3))
run(b = c(35, -5), outputs = "loss")

bind <- design_compile(objective, fixed = "y")
by_cyl <- bind(A, fixed = data, by = mtcars$cyl)
by_cyl(b = c(35, -5), outputs = "score")
```
  ]
  #calepin.elements.tab("Python")[
Save this example in a Python source file so XtX can inspect the function.

```python
#| eval: false
import numpy as np
import XtX
XtX.options(threads=1)

def objective(X, b, y):
    e = X @ b - y
    return dict(loss=np.sum(0.5 * e * e), score=X.T @ e)

A = XtX.from_array(np.array([[1., 2.6], [1., 2.9], [1., 2.3], [1., 3.2]]))
data = {"y": np.array([21., 21., 22.8, 21.4])}
run = XtX.design_prepare(objective, A, fixed=data)
run(b=[30., -3.])
run(b=[35., -5.], outputs="loss")

plan = XtX.design_compile(objective, fixed="y")
by_cyl = plan.bind(A, fixed=data, by=np.array([6, 6, 4, 6]))
by_cyl(b=[35., -5.], outputs="score")
```
  ]
]

`design_compile()` takes the names of the fixed inputs. Bind the resulting plan to as many datasets as needed, supplying the values each time. Local bindings take a snapshot of the design and fixed columns. For a DuckDB design, supply a column name such as `"mpg"` and keep the source available. Pass changing row inputs by declaring their names in `rows` and supplying their values at each call.

With `by`, the result includes sorted `keys` and one row per group. To compute the cross-product of grouped scores, add `then` at binding. Its function takes the grouped result by name and returns named cross-products. In R use `function(score) list(G = crossprod(score))`. In Python define a function taking `score` and returning `dict(G=score.T @ score)`. Select the final result by its name, `G`.

= A regression in a database

The next block computes least squares coefficients, their robust covariance matrix and the residual sum of squares. Products that use the residuals must wait for the coefficients. A design with factors may need an additional query to read the levels.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
robust <- function(D, y, compress = FALSE) {
    design_fuse({
        A <- crossprod(D)
        b <- solve(A, crossprod(D, y))
        e <- y - D %*% b
        meat <- crossprod(D, D * (e^2))
        list(beta = b, vcov = solve(A) %*% meat %*% solve(A), rss = sum(e^2))
    }, compress = compress)
}

con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbWriteTable(con, "cars", mtcars)
D <- design_matrix(~ wt + factor(cyl), con, table = "cars")
mpg <- with(D, mpg)

out <- robust(D, mpg)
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

In R, use simple local assignments and direct calls to supported functions. Put helper calls, loops, conditions and changes to parts of an object outside the braces. A helper can wrap the whole block, as `robust()` does. In Python, blocks cannot be nested. Keep inputs unchanged until the block ends.

Use `design_compute(x)` in R or `out.compute(x)` in Python to obtain an intermediate value. To inspect the plan, use `design_explain(x)` or `out.explain(x)`.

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
    meat = crossprod(D, D * ((mpg - D %*% b)^2))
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

Named expressions in R and keyword callbacks in Python run directly in the order supplied. Each database operation issues its own queries. Evaluation stops at the first error.

= What work can be shared?

- *Common subexpression elimination* reuses a calculation such as `exp(eta)` when it occurs several times with the same operands in a row program. Writing the calculation once and naming it can make the code easier to read.
- *Shared evaluation* computes several results together. A loss and a gradient can use the same prediction while traversing a batch of rows.
- *SQL generation* can put several reductions in a single query when they belong to one mathematical program over the same source. XtX no longer merges independently generated SQL statements. The database decides how many scans a query requires.

Prepared DuckDB functions use the row program directly. For eligible DuckDB blocks, this path is experimental. Enable it with `options(xtx.sql_rows = TRUE)` in R or `XTX_SQL_ROWS=1` in Python. A block can still run separate operations. Inspect the planned SQL with `design_explain(x, details = TRUE)` or `out.explain(x, details=True)`.

= Compressing the rows

When many rows have the same predictors, ask for one query that groups them. XtX reads the number of rows and the sums of each group, then computes everything else from the groups, here the whole regression:

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
compressed <- robust(D, mpg, compress = TRUE)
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

A block can subtract the means of a grouping without writing the demeaned rows. The database can compute the grouped sums and return only the final $p times p$ matrix. It gives the cross-product of the sums by `h` of the variables demeaned by `g`:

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

R reference pages include #link("reference/r/design_compile.html")[`design_compile()` and `design_prepare()`], #link("reference/r/design_fuse.html")[`design_fuse()`], #link("reference/r/design_reduce.html")[`design_reduce()`]. Python reference pages include #link("reference/python/XtX.design_compile.html")[`design_compile()`], #link("reference/python/XtX.design_prepare.html")[`design_prepare()`], #link("reference/python/XtX.design_fuse.html")[`design_fuse()`], #link("reference/python/XtX.design_reduce.html")[`design_reduce()`], #link("reference/python/XtX.from_batches.html")[`from_batches()`].
