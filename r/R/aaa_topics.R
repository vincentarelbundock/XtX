## The main blocks of documentation pages that gather several methods.
## They come first in the collation order, so that roxygen names each
## page after its topic rather than after the first method it documents.

#' Base R methods on a design
#'
#' A `design_matrix` works with the usual base R functions for matrices,
#' which compute from the factor codes and numeric variables without
#' forming the dense matrix `X`.
#'
#' @section Products and sums:
#' * `x %*% beta`: `X %*% beta`, an `nrow(x)` by `ncol(beta)` matrix.
#' * `crossprod(x, w)`: `t(X) %*% w`, an `ncol(x)` by `ncol(w)` matrix.
#' * `crossprod(w, x)`: `t(w) %*% X`, as for a Jacobian pulled back through
#'   a contrast matrix. `w` can be a sparse matrix of the Matrix package
#'   (rows of the design that feed several results, with weights): the
#'   result is a base matrix, computed from grouped sums.
#' * `crossprod(x)` and `crossprod(x, y)` with `y` another `design_matrix`
#'   with the same rows: `t(X) %*% X` and `t(X) %*% Y`. Weighted
#'   crossproducts are `crossprod(x, w * x)`; [design_moments()] computes
#'   `X'WX`, `X'Wz` and `z'Wz` in one pass. The result can go to [chol()],
#'   [chol2inv()], [eigen()] or [solve()]; for least squares, see
#'   [qr()][design_qr].
#' * `colSums(x)`, `colMeans(x)`, `rowSums(x)` and `rowMeans(x)`: as for
#'   the dense matrix, without `na.rm` or `dims`. Sums and means within
#'   groups of rows, or weighted, are [design_statistic()]; the diagonal of
#'   `X V X'` is [quadratic_diagonal()].
#'
#' The results agree with the same computation on the dense matrix up to
#' floating point rounding (the order of the sums differs), with `NA` and
#' `NaN` in the same places. Only `design %*% beta`, `crossprod(design, w)`
#' and `crossprod(design, design)` are supported, with a design first.
#' `beta` must be finite: the kernels skip structural zeros, so `0 * Inf`
#' terms that the dense product would turn into `NaN` are not computed.
#' Designs that the kernels cannot handle (non-formula objects, terms with
#' more than 32 variables) fall back to dense algebra.
#'
#' @section Arithmetic:
#' Scaling rows and adding or subtracting designs gives another design.
#' Row `i` of the result is `s1[i] * x1_i + s2[i] * x2_i`, for at most two
#' designs with the same rows and columns:
#' * `s * D`, `D * s`, `D / s` and `-D`: scale the rows of `D` by `s`, a
#'   number or a vector with one value per row.
#' * `D1 + D2` and `D1 - D2`: add or subtract two designs.
#'
#' This covers the Jacobians of delta-method standard errors: `dmu * D` for
#' predictions with a link, `dmu1 * D1 - dmu0 * D0` for a comparison
#' between two counterfactual data sets, and weighted designs such as
#' `w * D` in `crossprod(D, w * D)`. Scales are combined before any product
#' is taken: `as.matrix(s2 * (s1 * D))` is `(s2 * s1) * as.matrix(D)`. A
#' result that would combine more than two designs is an error.
#'
#' @section Subsets:
#' `x[i, ]` keeps the rows `i`: the factor codes and numeric variables of
#' those rows are copied, and the result is a design. For a design built by
#' applying a plan to `newdata`, `design_matrix(plan, newdata)[i, ]` is
#' identical to `design_matrix(plan, newdata[i, ])`. Scaled rows and
#' combinations of two designs keep their scales for the selected rows.
#' `i` can be positive integers (repeats allowed), negative integers or a
#' logical vector, without missing values. Rows of a remote design have no
#' order: they are selected by a logical remote column or a `DBI::SQL()`
#' predicate.
#'
#' `x[, j]` gives the columns `j` of the model matrix, as `as.matrix(x)[, j]`
#' would, without forming the other columns: in memory a numeric matrix,
#' for a remote design (see [design_remote]) a column (see
#' [with.xtx_matrix()]). `j` can be positive or negative integers, a
#' logical vector or column names. `x[i, j]` selects the rows, then the
#' columns.
#'
#' @section Dense and sparse matrices:
#' `as.matrix(x)` returns the dense matrix, identical bit for bit to
#' [stats::model.matrix()]. `as(x, "CsparseMatrix")` (or
#' `as(x, "dgCMatrix")`) builds a column-compressed sparse matrix without
#' forming the dense one, column by column: it is identical to converting
#' `as.matrix(x)` to a general `dgCMatrix` (exact zeros are dropped, `NA`
#' and `NaN` kept, and the sign of `-0` is lost), never a triangular or
#' symmetric class. It is not the matrix of [Matrix::sparse.model.matrix()],
#' which has its own rules for contrasts and column names.
#'
#' @section Repeated rows:
#' The kernels can group rows whose inputs (factor codes, numeric values,
#' scales and group) have the same bits, compute once per pattern, and
#' expand. Row-wise results are then identical bit for bit to computing
#' every row; `crossprod()` and grouped column summaries first sum the
#' weights within each pattern, which changes only the rounding. Designs
#' built from a formula rarely need it: their kernels cost little per row.
#' It pays on combinations of designs, such as `s1 * D1 - s0 * D0`. The
#' groups are found once per object and cached. The option `xtx.dedup`
#' controls this: `"auto"` (default) groups when the work saved certainly
#' pays for hashing every row, `TRUE` always groups and `FALSE` never does.
#'
#' @param x A design: a `design_matrix`, or a remote design for `[`.
#' @param na.rm,dims Only the defaults are supported.
#' @return `%*%` and `crossprod()`: base R matrices. `colSums()` and
#'   `colMeans()`: a vector with one value per column; `rowSums()` and
#'   `rowMeans()`: one value per row (for a remote design, a column).
#'   Arithmetic and `x[i, ]`: a design. `x[, j]`: a numeric matrix in memory,
#'   a column remotely. `as(x, "CsparseMatrix")`: a `dgCMatrix` with the
#'   row and column names of `as.matrix(x)`.
#' @examples
#' d <- data.frame(x = rnorm(100), f = gl(4, 25))
#' D <- design_matrix(~ x * f, d)
#' X <- model.matrix(~ x * f, d)
#' b <- rnorm(ncol(D))
#' all.equal(D %*% b, X %*% b, check.attributes = FALSE)
#' all.equal(crossprod(D), crossprod(X))
#' colMeans(D)
#' J <- design_matrix(D, transform(d, x = x + 1)) - D
#' crossprod(J, rep(1, 100))
#' D[1:3, c("x", "f2")]
#' as(D[1:5, ], "CsparseMatrix")
#' @aliases coerce,xtx_matrix,CsparseMatrix-method coerce,xtx_matrix,dgCMatrix-method
#' @name design_methods
NULL

#' Columns of a design from R expressions
#'
#' `with(D, expr)` evaluates an R expression over the variables of a design
#' and returns a *column*, one value per row of the design. In memory, it is
#' ordinary R: `expr` is evaluated with the variables of the model frame of
#' the design (the response and the variables of the formula, by their names
#' in the model frame: `` `log(z)` ``) in scope, then the environment where
#' `with()` is called, and the result is whatever R returns. A design in
#' memory keeps only the variables of its model frame: other columns of the
#' data are used from the calling environment (`d$id`). For a remote
#' design (see [design_remote]), the same expression becomes a lazy SQL
#' expression over the rows of the design, which nothing evaluates until
#' its values are asked for. So the same code runs on a data frame and on a
#' DuckDB table:
#'
#' ```
#' eta <- D %*% beta                    # a vector in memory, a column remotely
#' r   <- with(D, y - exp(eta))
#' with(D, ifelse(r > 0, r, 0))
#' as.vector(r)                         # the values, in R
#' ```
#'
#' `within(D, a <- value)` returns the design with new values of some of its
#' variables (see *Replacing variables*).
#'
#' @section Remote columns:
#' In the expression, the names of columns of the remote data are columns
#' over the rows of the design: numeric and logical columns as doubles
#' (logical as 0 and 1), text and factor columns as text, which compares
#' with strings (`firm == "a"`, `is.na(firm)`). Other names, such as `eta`
#' above, are looked up where `with()` is called: numbers, and columns of the
#' same design (products with it, results of earlier calls), which are
#' inlined. A column of the remote data takes precedence over an object of the
#' same name in the calling environment, as a column of a data frame does in
#' `with()`. A `DBI::SQL()` expression is taken as SQL over the columns of the
#' remote data.
#'
#' These have a SQL translation, with R's results and missing values:
#' arithmetic and comparisons (`+`, `-`, `*`, `/`, `^`, `==`, `<`, ...,
#' `&`, `|`, `!`), `is.na()`, `is.nan()`, `is.finite()`, `is.infinite()`,
#' the `Math` functions (`exp()`, `log()` (with a base: a number or a column),
#' `sqrt()`, `abs()`, `log1p()`, `expm1()`, `log2()`, `log10()`, `cos()`,
#' `sin()`, `tan()`, `floor()`, `ceiling()`, `sign()`, `trunc()`,
#' `round(x, digits)` (R's algorithm), `signif(x, digits)`, `gamma()`,
#' `lgamma()`), `ifelse()`, `pmin()`, `pmax()`, and `pnorm()`, `qnorm()`,
#' `dnorm()` and `pcauchy()` (with `mean`/`sd` or `location`/`scale`, and
#' `lower.tail`). `pmax()` of columns known never to be missing (variables
#' of the model, after `na.omit`, and numbers) is DuckDB's `greatest()`,
#' without the guards that give R's `NA` and `NaN` otherwise.
#'
#' An expression that has no translation (a function of yours, say) and that
#' uses only columns of the remote data is evaluated in R, batch by batch,
#' into a temporary table that the column then reads, with a message; one
#' that also uses columns from the calling environment is an error.
#'
#' The base generics then work on a remote column as on a vector:
#' arithmetic and the functions above build new columns lazily (no query);
#' `sum()`, `prod()`, `min()`, `max()`, `range()`, `any()`, `all()` and
#' `mean()` return numbers, one query whatever the number of arguments;
#' `as.vector()`, `as.matrix()` and `as.data.frame()` read the values (with
#' `keep`, columns of the remote data to read with them, such as a key);
#' `cbind()` binds columns of the same design side by side; `rowSums()`
#' sums them. [design_statistic()] gives the sums or means of several
#' columns, within groups and weighted, in one query.
#'
#' Columns of different designs do not combine (a subset `D[i, ]` is another
#' design). SQL `NULL` is `NA` and IEEE `NaN` is `NaN`, with R's rules.
#' Remote values are doubles: a comparison sums to a double, and
#' `as.vector()` returns it as 0 and 1. Sums over many rows can differ from
#' R's in the last bits. Remote rows have no order: `x[i]` with numbers is
#' refused, and `x[, j]` selects columns of a column with several.
#'
#' @section Replacing variables:
#' `within(D, a <- value)` (in memory only) evaluates the assignments with
#' the variables of the model frame in scope and returns the design with
#' the variables they change: the same rows, columns, contrasts and set-up,
#' and products equal to those of the design of the data with these values.
#' A value is one per row, or a single value for every row; a factor takes
#' a factor with the same levels, or the labels of levels. A variable of the
#' model frame can be assigned under its own name (`` `log(z)` <- ... ``). A
#' name that is not one, such as `a` in `y ~ splines::ns(a, 3) * f`, is an
#' input of the variables computed from it, which are computed again from
#' the new values with the parameters of the model frame (its `predvars`:
#' the knots of the spline fitted to the training data). The other variables
#' are shared, not copied, so designs of the same model at many values of a
#' few variables (counterfactual predictions over a grid, say) cost little
#' more than the products with them.
#'
#' @section Storing a column:
#' `with(D, expr, compute = TRUE)` computes a remote column once into a
#' temporary table and returns a column that reads it: later queries scan
#' the table instead of recomputing the expression and the products under
#' it. `compute = "preds"` stores it in a permanent table `preds` of the
#' connection instead (`CREATE TABLE ... AS`; an error if the table exists,
#' unless `overwrite = TRUE`), for use outside the package: the table holds
#' the rows of the design, each with the columns of the data, the values
#' (named `nm`) and internal columns of the
#' package (names starting with `__xtx_`), which can be ignored. Join on a
#' key column of the data to match the values with other data. Two columns
#' each stored separately do not combine (the database has no key to align
#' the rows of two tables): store one column made from both. In memory,
#' `compute` is ignored.
#'
#' @section Lifetime:
#' A remote column is valid while its connection is open: the temporary
#' tables it reads live in the session of that connection. To keep values
#' beyond the session, store them in a permanent table (`compute = "name"`)
#' or read them with `as.data.frame()`.
#'
#' @param data A design: a `design_matrix` or a remote design (`with()`); a
#'   `design_matrix` in memory (`within()`).
#' @param expr An R expression: for `with()`, the column to compute; for
#'   `within()`, assignments of new values to variables.
#' @param compute For a remote design: `FALSE` (default), a lazy column;
#'   `TRUE`, the column stored in a temporary table; a string, the name of a
#'   permanent table to store it in (see *Storing a column*).
#' @param overwrite With `compute` a table name: replace a table of that
#'   name if it exists.
#' @param x For the methods of columns, a column.
#' @param mode As in [as.vector()].
#' @param row.names,optional Not used.
#' @param keep For `as.data.frame()`: names of columns of the remote data to
#'   read with the values (for instance a key, to match the rows with other
#'   data).
#' @param nm Names of the value columns, one per column (default: `.fitted`
#'   for `D %*% b`, `.rowsum`, `.rowmean`, `.quad`, the column name for a
#'   column of the data, else `.value`): of the data frame for
#'   `as.data.frame()`, of the permanent table for `with()` with `compute` a
#'   table name.
#' @param i Not supported for a remote column (remote rows have no order).
#' @param j Indices (numeric or logical) of columns of `x`.
#' @param drop Not used.
#' @param na.rm For the `Summary` methods and `mean()`, drop `NA` and `NaN`
#'   values (as base R). For `rowSums()`, only the default.
#' @param trim Only `0` is supported for a remote column.
#' @param deparse.level Not used.
#' @param dims For `rowSums()`, only the default.
#' @param ... For `cbind()`, columns or numbers. Otherwise not used, or as
#'   in base R.
#' @return `with()`: in memory, the value of `expr`; remotely, a column (or a
#'   number, for an expression that uses no column). `within()`: a design
#'   with the rows and columns of `data`. `as.vector()`: a double vector
#'   (one column). `as.matrix()`: an `n x k` double matrix.
#'   `as.data.frame()`: a data frame. The `Summary` methods and `mean()`: a
#'   number, two for `range()`, a logical value for `any()` and `all()`.
#' @examples
#' d <- data.frame(y = rnorm(100), x = rnorm(100), f = gl(4, 25))
#' D <- design_matrix(y ~ x * f, d)
#' b <- solve(crossprod(D), crossprod(D, d$y))
#' eta <- D %*% b
#' r <- with(D, y - eta)
#' with(D, ifelse(abs(r) > 1, sign(r), r))[1:5]
#'
#' ## counterfactual designs
#' fit <- lm(y ~ splines::ns(x, 3) * f, data = d)
#' D <- design_matrix(fit)
#' D0 <- within(D, x <- 0)
#' all.equal(drop(D0 %*% coef(fit)), unname(predict(fit, transform(d, x = 0))))
#'
#' if (requireNamespace("duckdb", quietly = TRUE)) {
#'     con <- DBI::dbConnect(duckdb::duckdb())
#'     d$id <- seq_len(nrow(d))
#'     DBI::dbWriteTable(con, "d", d)
#'     R <- design_matrix(y ~ x * f, con, table = "d")
#'     eta <- R %*% b
#'     r <- with(R, y - eta)
#'     r
#'     sum(with(R, pmax(r, 0)))
#'     head(as.data.frame(r, keep = "id", nm = "resid"))
#'     DBI::dbDisconnect(con)
#' }
#' @name with.xtx_matrix
#' @aliases with.xtx_remote within.xtx_matrix
NULL
