#import "/.calepin/calepin.typ" as calepin
#show: calepin.document

#set document(title: [R])
#metadata((title: "R")) <website-metadata>

#calepin.setup(echo: true, eval: true, results: "verbatim", warning: false, message: false)

#calepin.chunk(echo: false, results: "hide")[
```r
options(width = 82, xtx.threads = 1L)
```
]

#title()

`XtX` computes with the model matrix $X$ of a formula without building it: $X^top X$, $X beta$, the standard errors of predictions, sums by group, least squares. The rows can be in a data frame, in Parquet files or in a database. This page is a complete tour of the R package. The #link("python.html")[guide for Python] does the same for that language, and a #link("operations.html")[table] puts the two side by side.

= Installation

```r
#| eval: false
# install.packages("remotes")
remotes::install_github("vincentarelbundock/XtX/r")
```

Parquet files and databases also need the packages DBI and duckdb.

The examples use the wages of 2,000 workers in 100 firms:

```r
library(XtX)
set.seed(1)
n <- 2000
d <- data.frame(
    id = seq_len(n),
    hours = round(rnorm(n, 38, 6)),
    educ = sample(c("college", "graduate", "school"), n, TRUE),
    firm = sample(100, n, TRUE),
    w = runif(n, 0.5, 2))
d$wage <- 10 + 0.2 * d$hours + 5 * (d$educ == "graduate") + rnorm(n, sd = 3)
```

= Making a design

#link("reference/r/design_matrix.html")[`design_matrix()`] takes a formula and a data frame, as `model.matrix()` does. The design represents $X$ by its variables and factor encodings. XtX copies the vectors of the model frame. A matrix or matrix-valued term can share its source's storage. Keep it unchanged during each call.

```r
D <- design_matrix(wage ~ hours * educ, d)
D
identical(as.matrix(D), model.matrix(wage ~ hours * educ, d))
```

`as.matrix(D)` builds the dense matrix, and `as(D, "CsparseMatrix")` the sparse one. The products below form neither. `dim(D)` and `colnames(D)` give the size and the column names. Rows with a missing value are left out, as in `model.matrix()`: `na.action`, by default `getOption("na.action")`, can also be `na.pass`, which keeps them, or `na.fail`, which makes them an error. It works in the same way on a database.

*Response and weights.* A design is only $X$. #link("reference/r/design_matrices.html")[`design_matrices()`] takes the arguments of `lm()` and returns a list with the design `x`, the response `y`, `weights` and `offset`, all on the rows that remain after `subset` and `na.action`:

```r
m <- design_matrices(wage ~ hours * educ, d, weights = w, subset = hours > 30)
dim(m$x)
length(m$y)
```

*New data.* Give a design in place of the formula. The new rows are coded with the levels, the contrasts and the parameters of transformations, such as those of `poly()`, of the first data. A fitted model of a class listed in `?design_parts` works too, such as `lm`, `glm` or `lmer`; for any other, start from the training data. For a supported model:

```r
new <- data.frame(hours = c(30, 40), educ = "school")
as.matrix(design_matrix(D, new))
fit <- lm(wage ~ hours * educ, d)
D_new <- design_matrix(fit, newdata = new)
```

When new data come in many batches, prepare the coding once with `spec <- design_matrix(fit, output = "plan")`, then call `design_matrix(spec, new)` for each batch.

*Without a formula.* `design_matrix(X)` wraps a dense numeric matrix. If you have group codes and numeric columns, #link("reference/r/design_blocks.html")[`design_blocks()`] can build a compact design. See #link("#columns-from-groups")[Columns from groups].

= Products

The operators and functions of base R work on a design as on the matrix. Local products check for rounding error and can recover small values lost to cancellation in a dense product. `weights` holds one number per row.

#table(
  columns: (1fr, 1fr),
  align: (left, left),
  [*Call*], [*Result*],
  [`D %*% b`], [$X b$, for a vector or a matrix `b`],
  [`crossprod(D)`], [$X^top X$],
  [`crossprod(D, y)`], [$X^top y$, for a vector or a matrix `y`],
  [`crossprod(D, weights = w)`], [$X^top W X$],
  [`crossprod(w * D, y)`], [$X^top W y$],
  [`crossprod(D, Z)`], [$X^top Z$, for two designs on the same rows],
  [`crossprod(D[, 1:2], D[, "hours"])`], [a block of $X^top X$, without the rest],
  [`crossprod(D, by = g)`], [$X^top X$ within each group, a $p times p times G$ array],
  [`colSums(D)`, `colMeans(D)`, `rowSums(D)`, `rowMeans(D)`], [sums and means],
  [`gram_diagonal(D, weights = w)`], [the diagonal of $X^top W X$],
  [`quadratic_diagonal(D, V)`], [the diagonal of $X V X^top$],
  [`design_finite(D)`], [whether every entry is finite],
)

With `by`, `groups` selects some of the groups by their number, and `max_size` limits the number of values of the result (default $10^8$).

= Predictions and standard errors

The variance of the prediction $x_i^top beta$ is $x_i^top V x_i$, with $V$ the covariance matrix of the coefficients. #link("reference/r/quadratic_diagonal.html")[`quadratic_diagonal()`] computes it for every row:

```r
yhat <- drop(D_new %*% coef(fit))
se <- sqrt(quadratic_diagonal(D_new, vcov(fit)))
cbind(yhat, se)
```

`within()` gives new values to the variables of a design. Transformations of these variables, such as `poly(hours, 2)`, are computed again with their first parameters. The difference of two designs is a design as well, so the effect of ten more hours for each worker and its standard error are:

```r
effect <- within(D, hours <- hours + 10) - D
b <- drop(effect %*% coef(fit))
se <- sqrt(quadratic_diagonal(effect, vcov(fit)))
head(cbind(b, se), 3)
```

See #link("recipes.html#average-effects")[Average effects] for the average over the rows.

= Least squares

`qr()` gives the QR decomposition from $X^top X$, with the pivoting rule of `lm()`. The functions of base R take the result: `qr.coef()`, `qr.fitted()`, `qr.resid()`, `qr.qty()`, `qr.qy()`, `qr.Q()`, `qr.R()` and `solve()`.

```r
q <- qr(D)
q$rank
beta <- qr.coef(q, d$wage)
all.equal(beta, coef(fit))
```

A redundant column has the coefficient `NA`, as in `lm()`. `qr.Q()` and `qr.qty()` return the first `rank` columns or rows, and the signs of $Q$ and $R$ can differ from those of `qr(as.matrix(D))`. For weighted least squares, scale the rows of both sides by the square root of the weights: `qr.coef(qr(sqrt(w) * D), sqrt(w) * y)`.

When no column is redundant, `solve(crossprod(D), crossprod(D, y))` gives the same coefficients. Prefer `qr()` when columns are nearly collinear. See #link("recipes.html#estimation")[Estimation] for weights, missing values and wide factors.

= Sums by group

#link("reference/r/design_statistic.html")[`design_statistic()`] gives one number per column, or per group and column. The statistics are `"sum"`, `"mean"`, `"var"`, `"sd"`, `"min"`, `"max"`, `"nobs"` (values that are not missing) and `"varying"` (whether the column varies within groups). `by` has one value per row:

```r
design_statistic(D, "mean", by = d$educ, weights = d$w)
```

The sums of the scores $e_i x_i$ by firm give the standard errors clustered by firm:

```r
scores <- design_statistic(residuals(fit) * D, "sum", by = d$firm)
bread <- solve(crossprod(D))
sqrt(diag(bread %*% crossprod(scores) %*% bread))
```

*Groupings.* #link("reference/r/design_groups.html")[`design_groups()`] sorts the rows into groups once, for several uses, from one or more key variables. It stands for the matrix with one indicator column per group:

```r
g <- design_groups(D, d["firm"])
g
all.equal(crossprod(g, D), design_statistic(D, "sum", by = g))
```

The key is a data frame, a list, or a vector that is not character: a character vector names variables of the formula. A grouping has these operations:

#table(
  columns: (1fr, 1fr),
  align: (left, left),
  [*Call*], [*Result*],
  [`crossprod(g, x)`], [sums by group of a design or of columns],
  [`crossprod(w * g, x)`], [weighted sums],
  [`g %*% values`], [the value of its group for each row],
  [`crossprod(g1, g2)`], [the number of rows of each pair of groups, sparse],
  [`design_statistic(g, "counts")`], [the number of rows of each group],
  [`g$levels`, `g$codes`, `g$G`], [the groups, the number of the group of each row, how many groups],
)

By default, XtX sorts numbers by value, factors in level order and text in the C locale, with upper case before lower case. A text vector given as `by` follows the locale of the session instead, as in `rowsum()`.

Missing keys normally raise an error. To match new observations to an existing grouping, supply `levels = g$levels` to `design_groups()`. Missing and unknown keys then get code `NA`. With any missing codes, only lookups such as `g %*% values` are available.

To subtract the means of the groups, write `y - g %*% design_statistic(y, "mean", by = g)`. See #link("recipes.html#fixed-effects")[Fixed effects].

== With sandwich

The `sandwich` package computes these estimators from a fitted model, through its estimating functions: `estfun()`, the residuals times the rows of the model matrix, a dense $n times k$ matrix. A model class can return a design scaled by the residuals instead (`e * D`). With `sandwich` 3.1, `vcovOPG()` and the HAC estimators with a fixed lag or fixed weights (`vcovHAC(weights = )`, `NeweyWest(lag = , prewhite = FALSE)`) then run without forming the dense matrix; `meat()`, `sandwich()`, `vcovCL()` and `vcovPL()` give the same results but form it (they call `as.matrix()` or `apply()` on the estimating functions); `vcovHC()` and the clustered HC2 and HC3 stop, because they recover the residuals by dividing the estimating functions by the model matrix elementwise. Prewhitening and automatic bandwidths fit autoregressions to the columns with `ar()`, on the dense matrix. On a database, `sandwich` needs the residuals, and the cluster or time variable, as vectors in R with one value per row, which a remote design does not have: compute the estimators as in #link("recipes.html#duckdb")[DuckDB].

== Columns from groups

Suppose the college group's slope for hours is the average of the graduate and school slopes. Each group has its own intercept. We can fit that model with one grouping and two encodings. The groups, in order, are college, graduate and school.

```r
edu <- design_groups(d, "educ")
h <- d$hours
crossprod(edu, cbind(count = 1, hours = h, hours2 = h^2))
```

The same grouping that gave the counts and sums now supplies two indicators and a contrast. `positions` selects the indicators. `encoding` gives the multiplier of `h` in each group. R counts both positions and raw codes from 1.

```r
B <- design_blocks(list(
    list(names = "intercept"),
    list(names = c("graduate", "school"), codes = edu, positions = 2:3),
    list(names = "hours:contrast", codes = edu, values = list(h),
         encoding = matrix(c(0, 1, -1)))
), n = n)
B <- cbind(B, hours = h)
```

Here is a check against ordinary columns. Signed weights subtract the contribution of workers below 38 hours from the cross-product. The QR fit gives every worker equal weight.

```r
grad <- d$educ == "graduate"
school <- d$educ == "school"
X <- cbind(1, grad, school, h * (grad - school), h)
s <- ifelse(h < 38, -1, 1)
est <- qr.coef(qr(B), d$wage)
stopifnot(
    identical(unname(as.matrix(B)), unname(X)),
    all.equal(unname(crossprod(B, B * s)), unname(crossprod(X, X * s))),
    all.equal(unname(est), unname(qr.coef(qr(X), d$wage)))
)
round(est, 3)
```

= Rows, columns and scales

Each of these gives a design:

#table(
  columns: (1fr, 1fr),
  align: (left, left),
  [*Call*], [*Result*],
  [`D[i, ]`], [some rows, by number or logical vector],
  [`D[, j]`], [some columns, by number, name or logical vector],
  [`w * D`, `D / w`, `-D`], [rows multiplied by a number, or by one number per row],
  [`D1 - D0`, `s1 * D1 + s0 * D0`], [the sum or difference of two designs with the same columns],
  [`within(D, hours <- 0)`], [new values of variables],
)

`cbind(D, y)` adds numeric columns to a local design while keeping its factor codes. Selections can reorder or repeat columns. Keep the original formula design for `within()` and prediction on new data. A combination holds at most two designs.

#link("reference/r/design_sweep.html")[`design_sweep(D, stats)`] subtracts one number per column. It returns a dense matrix, as does `rbind(D1, D2)`.

= Several results at once

Write the residual calculation as a function. Use `design_prepare()` to reuse it at other coefficients. The sum of squares and the middle matrix for robust standard errors share the residuals.

```r
residuals_at <- function(X, b, y) {
    e <- y - as.vector(X %*% b)
    w <- e * e
    list(rss = sum(w), meat = crossprod(X, X * w))
}
run <- design_prepare(residuals_at, D, fixed = list(y = d$wage))
z <- run(b = as.vector(beta))
sqrt(diag(bread %*% z$meat %*% bread))
```

Use `design_compile()` to bind the function to different datasets. See #link("fused-operations.html")[Fused operations].

#link("reference/r/design_reduce.html")[`design_reduce()`] calls a function on batches of rows and adds the results. Use it when the data arrive in pieces, or for a function that needs ordinary R control flow. Here `read(i)` returns the `i`-th piece, and `prototype` holds some rows with every level of the factors:

```r
read <- function(i) d[(500 * i - 499):(500 * i), ]
s <- design_matrix(~ hours * educ, read, n_chunks = 4, prototype = d)
z <- design_reduce(s, function(X, y) {
    list(xtx = crossprod(X), xty = crossprod(X, y))
}, "wage")
all.equal(drop(solve(z$xtx, z$xty)), beta)
```

For iterative solvers on wide designs, #link("reference/r/gram_operator.html")[`gram_operator()`] multiplies $X^top W X$ by a vector without storing it: `A <- gram_operator(D, weights = w)`, then `A$mult(v)`.

= Databases and Parquet files

Give a path, or a connection and the name of a table, in place of the data frame. The rows stay where they are, and the database computes the products:

```r
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbWriteTable(con, "workers", d)
R <- design_matrix(wage ~ hours * educ, con, table = "workers")
R
all.equal(crossprod(R), crossprod(D))
all.equal(qr.coef(qr(R), "wage"), beta, check.attributes = FALSE)
```

`table` can also be a view, for the rows of a query. Parquet files need no connection: `design_matrix(wage ~ hours * educ, "data/*.parquet")`. DuckDB reads the files. PostgreSQL, MySQL, SQLite and #link("out-of-core.html#other-databases")[others] work through their DBI connections.

Database rows have no order, so a vector of R cannot be matched with them. Give the name of a column, a `DBI::SQL()` expression, or a column of the design made by `with()`:

```r
y <- with(R, wage)
e <- y - R %*% beta
e
remote <- design_prepare(residuals_at, R, fixed = list(y = "wage"))
z <- remote(b = as.vector(beta))
z$rss
head(design_statistic(R, "mean", by = "firm", weights = "w"), 3)
```

Such a column is lazy: the database computes it when a sum, a product or its values are needed. Columns have arithmetic, comparisons, `log()`, `exp()`, `ifelse()`, `pmin()`, `pmax()`, `pnorm()`, `plogis()`, `%in%` and other functions, comparisons of dates, `sum()`, `mean()`, `min()` and `max()`. In memory, `with(D, wage)` is an ordinary vector, so that the same code runs on both. There it finds the variables of the formula only: take others from the data frame.

An expression that pairs several values of R with the rows works in memory, and is an error here: `with(R, wage * d$wage)`, or the term `I(hours * v)` with a vector `v`. The same holds for the response, `weights`, `offset` and `subset` of `design_matrices()`. Store the values in a column of the table first. Single numbers, lookups and parameters work: `with(R, wage %in% v)`, `with(R, tab[firm])`, the term `cut(hours, breaks = v)`.

#table(
  columns: (1fr, 1fr),
  align: (left, left),
  [*Call*], [*Result*],
  [`as.vector(e)`], [the values, in the order in which the database sends them],
  [`as.data.frame(e, keep = "id")`], [the values, with columns that identify the rows],
  [`with(R, wage^2, compute = TRUE)`], [a column stored in a temporary table, or in a permanent one with `compute = "name"`. If that table exists, it is an error, unless `overwrite = TRUE` (see #link("out-of-core.html#what-to-know-about-remote-rows")[Stored columns])],
  [`R[with(R, hours > 40), ]`], [a design of the rows that satisfy a condition],
  [`with(R, w) * R`], [a design with scaled rows],
  [`cbind(R, y)`], [columns side by side, with `crossprod()`, `%*%` and `colSums()`],
  [`design_groups(R, "firm")`], [a grouping by one or more columns of the table],
  [`design_matrix(fit, con, table = "workers")`], [the design of a model fitted in R, to predict in the database],
  [`as.matrix(R)`], [the matrix, up to 100,000 rows unless `force = TRUE`],
)

What differs from a data frame:

- SQL computes numeric columns, factors, `factor()` of whole numbers, interactions, arithmetic, `log()`, `exp()`, `sqrt()` and `abs()`. With DuckDB, R evaluates other terms, such as `poly()` or `cut()`, on every row, and stores them in a temporary table. `summary(R)` shows which terms these are, and `engine = "sql"` makes them an error. `addNA()` is always an error.
- `qr.fitted()`, `qr.resid()`, `qr.qy()` and `qr.Q()` make a temporary view (a temporary table on MySQL and MariaDB), which `as.data.frame()` reads. XtX does not drop it: it stays until the connection closes. `with(R, wage - R %*% beta)` gives the residuals without a view. `qr(R, y = "wage")` saves the query of `qr.coef()`.
- Every statistic has its groups in the same order: numbers by value, text in the C locale, and a DuckDB `ENUM` as its type declares it. When R would round a key, such as a `BIGINT` from $2^53$, the levels are text with all the digits.
- These need a design in memory: rows by number, `within()`, `rbind()`, `D1 - D0`, `crossprod()` of two designs or with `by`, `gram_operator()` and `design_finite()`.
- The table must #link("out-of-core.html#what-to-know-about-remote-rows")[stay the same] while the design is in use.

#calepin.chunk(echo: false, results: "hide")[
```r
DBI::dbDisconnect(con, shutdown = TRUE)
```
]

= Options

`options(xtx.threads = 4)` sets an option, and `NULL` restores its default.

#table(
  columns: (auto, auto, 1fr),
  align: (left, left, left),
  [*Option*], [*Default*], [*Meaning*],
  [`xtx.threads`], [half of the threads], [The number of threads: a count, `0` for all, or a fraction. The default is lower in a container with a smaller CPU limit. #link("explorer/index.html")[Performance] compares one and four threads.],
  [`xtx.dedup`], [`"auto"`], [Whether products are computed once for equal rows: `"auto"`, `TRUE` or `FALSE`. The results are the same.],
  [`xtx.structured`], [`TRUE`], [`FALSE` computes products row by row, without the methods that use the structure of the columns.],
  [`xtx.chunk_size`], [`250000`], [Rows per batch when R evaluates variables of a database in batches.],
  [`xtx.remote_max_rows`], [`1e5`], [The most rows that `as.matrix()` reads from a database without `force = TRUE`.],
  [`xtx.remote_compress_max`], [`1e6`], [The most distinct rows that `design_reduce(compress = TRUE)` may have.],
)

= What the R package does not have

- The rows of a query without a view.
- Formulas other than those of R. The Python package uses formulaic, whose column names and transformations differ, so that the same formula can give another matrix.
