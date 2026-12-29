#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [Fused operations with `design_products()`])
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

A prediction and its standard error both use the same design row. Ask #link("reference/r/design_products.html")[`design_products()`] for both quantities together. The two packages have the same arguments and output names, and #link("#differences-in-python")[the last section] lists the differences. XtX can reuse the work of finding the active columns and computing interaction terms.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
library(XtX)
fit <- lm(mpg ~ wt * factor(cyl), mtcars)
cars <- head(mtcars, 3)
X <- design_matrix(fit, newdata = cars)

pred <- design_products(X, coef(fit), V = vcov(fit),
                        outputs = c("xb", "diag_xvxt"))
cbind(fit = pred$xb, se = sqrt(pred$diag_xvxt))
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

pred = XtX.design_products(X, beta, V=V, outputs=["xb", "diag_xvxt"])
pd.DataFrame({"fit": pred["xb"], "se": np.sqrt(pred["diag_xvxt"])})
```
  ]
]

Here `xb` gives $X b$. With coefficient covariance $V$, `diag_xvxt` gives the variance of the fitted mean at each row, $x_i^top V x_i$. XtX computes the diagonal directly, avoiding an $n times n$ matrix. Check both results against `predict()`.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
ref <- predict(fit, cars, se.fit = TRUE)
all.equal(pred$xb, as.vector(ref$fit))
all.equal(sqrt(pred$diag_xvxt), as.vector(ref$se.fit))
```
  ]

  #calepin.elements.tab("Python")[
```python
dense = np.asarray(X)
np.allclose(pred["xb"], dense @ beta)
np.allclose(pred["diag_xvxt"], np.diag(dense @ V @ dense.T))
```
  ]
]

The same rules apply to every request.

- Supply `outputs` as a character vector of unique names (in Python, a list of strings). The result is a named list (a dict) in that order, even for one output.
- Name all arguments after `loss` and supply only the inputs the outputs use. XtX checks for missing and unused inputs.
- Request `eta` for $X b$ plus an optional `offset`. The offset leaves `xb` unchanged.
- Supply a design with rows and finite entries. A request for only `xb`, `eta`, `diag_xtx`, `diag_xtwx` and `diag_xvxt` accepts any design.

= Weighted least squares

Use #link("reference/r/design_matrices.html")[`design_matrices()`] to keep the design, response and weights aligned through subsetting and missing-value removal. For a full-rank weighted least squares fit we need two products, $X^top W X$ and $X^top W y$, where $W = "diag"(w)$. We can skip the response sum of squares.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
m <- design_matrices(mpg ~ wt + factor(cyl), mtcars, weights = 1 + am)
z <- design_products(m$x, y = m$y, w = m$weights,
                     outputs = c("xtwx", "xtwy"))
b <- drop(solve(z$xtwx, z$xtwy))
ref <- lm(mpg ~ wt + factor(cyl), mtcars, weights = 1 + am)
all.equal(b, coef(ref))
```
  ]

  #calepin.elements.tab("Python")[
```python
m = model_matrix("mpg ~ wt + C(cyl)", mtcars, materializer=XtX.FormulaicMaterializer)
D = m.rhs
z = XtX.design_products(D, y=m.lhs, w=D.column("1 + am"), outputs=["xtwx", "xtwy"])
b = np.linalg.solve(z["xtwx"], z["xtwy"]).ravel()
dict(zip(D.columns, b.round(4).tolist()))
```
  ]
]

For a matrix of responses $Y$, each column shares the same design and weights. The response products stay matrices, even for a single response.

#table(
  columns: (1fr, 1fr, 1fr),
  [*Quantity*], [*Unweighted*], [*Weighted*],
  [Design crossproduct], [`xtx` $X^top X$], [`xtwx` $X^top W X$],
  [Design and response], [`xty` $X^top Y$], [`xtwy` $X^top W Y$],
  [Response crossproduct], [`yty` $Y^top Y$], [`ytwy` $Y^top W Y$],
  [Design crossproduct diagonal], [`diag_xtx`], [`diag_xtwx`],
)

You can mix both columns in one call. The argument `w` affects only the weighted products. For a centered total sum of squares, compute `sum(w * (y - weighted.mean(y, w))^2)` separately.

= A logistic regression step

At each trial coefficient vector, an optimizer may need the loss, its gradient and its Hessian. Prepare the design once with #link("reference/r/design_prepare.html")[`design_prepare()`] and bind the response to a native #link("reference/r/row_kernel.html")[`row_kernel()`]. The following code takes one Newton step, then requests only the loss to evaluate the proposed coefficients.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
m <- design_matrices(am ~ wt + hp, mtcars)
plan <- design_prepare(m$x)
loss <- row_kernel("logit", m$y)
b <- numeric(ncol(m$x))

step <- design_products(plan, b, loss,
                        outputs = c("value", "gradient", "hessian"))
trial <- b - solve(step$hessian, step$gradient)
check <- design_products(plan, trial, loss, outputs = "value")
c(before = step$value, after = check$value)
```
  ]

  #calepin.elements.tab("Python")[
```python
m = model_matrix("am ~ wt + hp", mtcars, materializer=XtX.FormulaicMaterializer)
D = m.rhs
loss = XtX.row_kernel("logit", m.lhs)
b = np.zeros(D.p)

step = XtX.design_products(D, b, loss, outputs=["value", "gradient", "hessian"])
trial = b - np.linalg.solve(step["hessian"], step["gradient"])
check = XtX.design_products(D, trial, loss, outputs="value")
{"before": round(step["value"], 5), "after": round(check["value"], 5)}
```
  ]
]

XtX computes the quantities at the supplied coefficients. The caller chooses each step and decides when to stop. The built-in losses are `"gaussian"`, `"logit"`, `"poisson"` and `"huber"`. To weight the loss, use `row_kernel(..., weights = w)`. The separate `y` and `w` arguments of `design_products()` apply to direct products, so a single call can combine loss derivatives and other products.

For example, request the gradient contribution of each group alongside the unweighted design crossproduct. The rows of `scores` follow the first appearance of each group. Their column sums recover the gradient. Here `loss` is the negative log likelihood, so each group contributes the negative of its conventional log-likelihood score.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
g <- design_products(plan, b, loss, by = mtcars$cyl,
                     outputs = c("scores", "xtx"))
g$scores
all.equal(colSums(g$scores), step$gradient)
```
  ]

  #calepin.elements.tab("Python")[
```python
g = XtX.design_products(D, b, loss, by=mtcars["cyl"], outputs=["scores", "xtx"])
g["scores"]
np.allclose(g["scores"].values.sum(axis=0), step["gradient"])
```
  ]
]

= Your own row loss

A custom function receives a block of linear predictors `eta`, their one-based row indices `rows`, and the highest requested derivative order. Compute the loss and its derivatives with respect to each predictor. Use the row indices to select the matching observations. This example implements half squared error.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
squared_error <- function(eta, rows, order) {
    e <- eta - m$y[rows]
    out <- list(value = sum(e^2) / 2)
    if (order >= 1) out$d1 <- e
    if (order >= 2) out$d2 <- rep(1, length(e))
    out
}

want <- c("value", "gradient", "diag_hessian", "curvature")
custom <- design_products(plan, b, squared_error, outputs = want)
native <- design_products(plan, b, row_kernel("gaussian", m$y), outputs = want)
all.equal(custom, native)
```
  ]

  #calepin.elements.tab("Python")[
```python
def squared_error(eta, rows, order):
    e = eta - np.ravel(m.lhs)[rows]
    out = {"value": np.sum(e**2) / 2}
    if order >= 1:
        out["d1"] = e
    if order >= 2:
        out["d2"] = np.ones(len(e))
    return out

want = ["value", "gradient", "diag_hessian", "curvature"]
custom = XtX.design_products(D, b, squared_error, outputs=want)
native = XtX.design_products(D, b, XtX.row_kernel("gaussian", np.ravel(m.lhs)), outputs=want)
all(np.allclose(custom[k], native[k]) for k in want)
```
  ]
]

The callback can omit fields that the request does not use.

- At order 0, return the sum `value` for the block. XtX adds these sums across blocks.
- First derivatives `d1` give the coefficient gradient $X^top d_1$ and grouped `scores`.
- Second derivatives `d2` give the Hessian $X^top "diag"(d_2) X$. Request `curvature` for the $n$ row derivatives or `diag_hessian` for the $p$ diagonal entries of the Hessian.

A fourth formal argument, as in `function(eta, rows, order, q)`, receives the block of `diag_xvxt` when you pass `V`. This lets a callback use the quadratic forms without retaining them in the result.

= What runs together

On supported designs XtX processes blocks of rows, called tiles, and can accumulate several outputs before moving to the next tile. A native loss can use multiple threads. An R callback runs serially. Some layouts and combinations of outputs use separate products, and a callback may receive all rows at once. Keep calculations independent of tile boundaries. As with `crossprod()`, sums can differ from a dense calculation by floating-point rounding.

On #link("out-of-core.html")[DuckDB or Parquet data], direct products run in SQL, and weighted and unweighted products share a scan. To share it with other operations too, see #link("#any-operations-of-a-database")[`design_fuse()`]. Row-wise predictions and quadratic forms stay lazy. Loss functions need local rows. Use #link("reference/r/design_reduce.html")[`design_reduce()`] to supply each batch with its own response and add the partial results. The same pattern works with a replayable reader.

#calepin.elements.tabs(group: "lang")[
  #calepin.elements.tab("R", active: true)[
```r
read_batch <- function(i) mtcars[(8 * i - 7):(8 * i), ]
stream <- design_matrix(~ wt + hp, read_batch,
                        n_chunks = 4, prototype = mtcars)
evaluate <- function(X, y) {
    design_products(X, b, row_kernel("logit", y),
                    outputs = c("value", "gradient", "hessian"))
}
all.equal(design_reduce(stream, evaluate, y = "am"), step)
```
  ]

  #calepin.elements.tab("Python")[
```python
def read_batch(i):                       # i = 0, 1, 2, 3
    return mtcars[8 * i:8 * (i + 1)]

stream = XtX.from_batches(D, read_batch, n_chunks=4)

def evaluate(X, y):
    return XtX.design_products(X, b, XtX.row_kernel("logit", y), outputs=["value", "gradient", "hessian"])

total = XtX.design_reduce(stream, evaluate, "am")
all(np.allclose(total[k], step[k]) for k in step)
```
  ]
]

For repeated products with a very wide design, #link("reference/r/gram_operator.html")[`gram_operator()`] can apply the weighted Gram to a vector without storing a full $p times p$ matrix.

= Any operations of a database

`design_products()` has a fixed list of outputs. #link("reference/r/design_fuse.html")[`design_fuse()`] takes any operations of the package, each under a name. On the data of a database, those that sum over the same rows become one query, in which each sum appears once.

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

One statement can still read the same table several times. The database decides whether to store or recompute the rows of a common table expression. A local solve between two database operations requires separate statements.

#calepin.chunk(echo: false, results: "hide")[
```r
DBI::dbDisconnect(con, shutdown = TRUE)
```
]

= Differences in Python

- `design_products()` returns a dict, and `outputs` is a string or a list of strings.
- There is no `design_prepare()`: a design keeps what it prepares for the next call.
- A loss of your own is called once, with all the rows: `rows` is a slice, and `eta[0]` is the predictor of row 0.
- `design_reduce()` numbers the batches from 0. Its inputs can also go by keyword, as `design_reduce(stream, evaluate, y="am")`, which its argument `compress` needs.
- With DuckDB or Parquet data, the response of the formula must be numeric.
- The tiles serve the derivatives of the native losses. Other requests use separate products, which are as fast there.

Reference: #link("reference/python/XtX.design_products.html")[design_products], #link("reference/python/XtX.design_fuse.html")[design_fuse], #link("reference/python/XtX.row_kernel.html")[row_kernel], #link("reference/python/XtX.from_batches.html")[from_batches], #link("reference/python/XtX.design_reduce.html")[design_reduce], #link("reference/python/XtX.gram_operator.html")[gram_operator].
