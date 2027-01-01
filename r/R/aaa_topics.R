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
#' * `M %*% x`: `M %*% X`, a `nrow(M)` by `ncol(x)` matrix, computed as
#'   `crossprod(t(M), x)` (in memory only; a vector `M` is one row).
#' * `crossprod(w, x)`: `t(w) %*% X`, as for a Jacobian pulled back through
#'   a contrast matrix. `w` can be a sparse matrix of the Matrix package
#'   (rows of the design that feed several results, with weights): the
#'   result is a base matrix, computed from grouped sums.
#' * `crossprod(x)` and `crossprod(x, y)` with `y` another `design_matrix`
#'   with the same rows: `t(X) %*% X` and `t(X) %*% Y`. The result can go
#'   to [chol()], [chol2inv()], [eigen()] or [solve()]; for least squares,
#'   see [qr()][design_methods]. `y` can be a design of another formula on
#'   the same rows, in the same order (the same data): `crossprod(x, y)` is
#'   the cross-Gram `X'Z`, from the rows of the two designs, without
#'   forming either.
#' * `crossprod(x, weights = w)` and `crossprod(x, y, weights = w)`: the
#'   weighted Gram matrices `X'WX` and `X'WY` of designs, `W = diag(w)`,
#'   with `w` a numeric vector with one value per row (of any sign; a
#'   missing or infinite weight gives the `NA`, `NaN` and `Inf` of the dense
#'   `crossprod(X, w * Y)`). This is the product with the rows of `y`
#'   scaled, `crossprod(x, w * y)`, and it is computed as that one is;
#'   only for a combination of two designs, `J <- D1 - D0`, does
#'   `crossprod(J, weights = w)` take the symmetric product of `J`, where
#'   `crossprod(J, w * J)` multiplies two designs (the same values up to
#'   rounding). `weights` is given by name (`crossprod(x, w)` is
#'   `t(X) %*% w`), with a design as `x` and a design or `NULL` as `y`: the
#'   other products scale an operand instead, `crossprod(w * x, y)` for a
#'   numeric `y`. Use [design_prepare()] to compute several products together.
#' * `crossprod(x[, i], x[, j], weights = w)`: a block of `X'WX`, in the
#'   order of `i` and `j` (repeats kept). When the block has at most a
#'   sixteenth as many entries as the full product, or the full product
#'   cannot use the structured kernels, it is computed from
#'   the selected columns only, row by row, without the `p x p` product (a
#'   block of a few columns of a design with a factor of 20,000 levels costs
#'   one pass over the rows); otherwise it is the full product at the
#'   columns. Remotely, always the full product (one scan) at the columns.
#' * `crossprod(x, y, weights = NULL, by = g, groups = NULL, max_size = 1e8)`:
#'   the Gram matrices `t(X_g) %*% Y_g` of the rows of each group, from one pass over
#'   the rows (a few large groups of one structured design, averaging 2,048
#'   rows or more: the structured product of each group's rows), as a `ncol(x)` by `ncol(y)` by `G` array (the third dimension
#'   named by the levels of a key of one variable). `x` and `y` (`NULL`:
#'   `x`) are designs in memory or columns of them; with `weights = w`,
#'   the blocks are `t(X_g) %*% diag(w_g) %*% Y_g` (the weights that a
#'   grouping carries, `by = w * g`, multiply them). `g` is a grouping made
#'   by [design_groups()] or a vector
#'   of groups with one value per row (sorted, as [rowsum()]). Every group
#'   has all the columns: a group without a level of a factor has zeros in
#'   its rows and columns. The blocks sum to `crossprod(x, y)`, and
#'   `crossprod(x, weights = w)` minus the block of a group is the Gram
#'   matrix of the other rows (leave one group out). `groups` (codes `1..G`, no
#'   repeats) computes a batch of groups, in that order, so that memory
#'   follows the batch; a result of more than `max_size` values is an
#'   error that gives its size. Pass `weights`, `by`, `groups` and
#'   `max_size` by name (`crossprod()` is a primitive: they are read from
#'   the call). `by` is not for remote designs.
#' * `colSums(x)`, `colMeans(x)`, `rowSums(x)` and `rowMeans(x)`: as for
#'   the dense matrix, without `na.rm` or `dims`. Sums and means within
#'   groups of rows, or weighted, are [design_statistic()]. The diagonals of
#'   `X V X'` and of `crossprod(x, weights = w)` are [quadratic_diagonal()]
#'   and [gram_diagonal()].
#' * `rowsum(x, group)`: the column sums within groups, as [base::rowsum()]
#'   on the dense matrix: `design_statistic(x, "sum", by = group)`, so
#'   `group` can also be a grouping made by [design_groups()] or, remotely,
#'   a column name. Groups are sorted, or with `reorder = FALSE` in the order
#'   in which they first occur (in memory, `group` a vector; sorting many
#'   distinct keys can cost more than the sums), and may not be missing; no
#'   `na.rm`.
#' * `as.ts(x)`: the dense matrix as a time series (in memory), for
#'   functions that call [ar()], such as prewhitened HAC estimators.
#' * `t(x)`: the transpose, without forming it, so that code written for
#'   matrices runs on a design: `t(x) %*% y` is `crossprod(x, y)` (`y` a
#'   vector, matrix or design; remotely, column names), and `M %*% t(x)`
#'   is `t(x %*% t(M))` (in memory only). `t(t(x))` is `x`;
#'   `as.matrix(t(x))` forms the dense transpose. `x %*% t(x)`, an `n` by
#'   `n` matrix, is an error.
#' * `tcrossprod(x, y)` is `x %*% t(y)`, so the products above:
#'   `tcrossprod(x, M)` is `x %*% t(M)` (remotely, a column),
#'   `tcrossprod(M, x)` is `M %*% t(x)` (in memory only),
#'   `tcrossprod(t(x), M)` is `crossprod(x, t(M))` and `tcrossprod(t(x))`
#'   is `crossprod(x)`. A vector first is a row, a vector second a column,
#'   as in base R. `tcrossprod(x)` and `tcrossprod(x, x)`, `n` by `n`
#'   matrices, are errors.
#'
#' The results agree with the same computation on the dense matrix up to
#' floating point rounding (the order of the sums differs), with `NA` and
#' `NaN` in the same places. Only `design %*% beta`, `M %*% design`,
#' `crossprod(design, w)`, `crossprod(w, design)` and
#' `crossprod(design, design)` (with `weights =` and `by =`) are supported.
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
#'   number, or a vector or a matrix of one column with one value per row,
#'   such as `exp(D %*% b) * D`.
#' * `D1 + D2` and `D1 - D2`: add or subtract two designs.
#'
#' This covers the Jacobians of delta-method standard errors: `dmu * D` for
#' predictions with a link, `dmu1 * D1 - dmu0 * D0` for a comparison
#' between two counterfactual data sets, and weighted designs such as
#' `w * D` in `crossprod(D, w * D)`. Scales are combined before any product
#' is taken: `as.matrix(s2 * (s1 * D))` is `(s2 * s1) * as.matrix(D)`. A
#' result that would combine more than two designs is an error.
#'
#' With a divisor `S` of the same dimensions and more than one column,
#' `D / S` divides each entry by the corresponding entry of `S`. This returns
#' a matrix in memory or columns on a database.
#'
#' @section Subsets:
#' `x[i, ]` keeps the rows `i`: the factor codes and numeric variables of
#' those rows are copied, and the result is a design. For a design built by
#' applying a plan to new data, `design_matrix(plan, data)[i, ]` is
#' identical to `design_matrix(plan, data[i, ])`. Scaled rows and
#' combinations of two designs keep their scales for the selected rows.
#' `i` can be positive integers (repeats allowed), negative integers or a
#' logical vector, without missing values. Rows of a remote design have no
#' order: they are selected by a logical remote column or a `DBI::SQL()`
#' predicate.
#'
#' `x[, j]` is a design: the columns `j` of `x`, in memory or remote, which
#' every method above accepts. `as.matrix(x[, j])` is `as.matrix(x)[, j]`,
#' formed without the other columns, and `as.vector(x[, "v"])` the values of
#' one column. The other operations compute with `x`: results column by
#' column (`crossprod()`, `colSums()`, [design_statistic()]) are those of `x` at the columns `j`, and cost what
#' they cost on `x` (except blocks of `crossprod()` of a wide design,
#' computed from the columns `j`: see *Products and sums*); products that mix columns (`%*%`, `rowSums()`,
#' [quadratic_diagonal()]) take zeros for the other columns, and in memory a
#' row where another column is not finite comes from its dense row, so
#' that `NA`, `NaN` and `Inf` are where `as.matrix(x)[, j]` puts them. So
#' the columns of a fit that are not aliased, `D[, !is.na(coef(fit))]`, stay
#' a design. A subset is scaled (`w * x[, j]`) and combined with another
#' subset of the same columns of a design with the same columns (`D1[, j] -
#' D0[, j]`); `x[, j][i, ]`, `with()`, `within()`, `terms()`,
#' [design_groups()] and `design_matrix(x[, j], data)` work with `x`.
#' All the columns in order give `x` itself. `j` can be positive or
#' negative integers (repeats allowed), a logical vector or column names.
#' `x[i, j]` selects the rows, then the columns.
#'
#' @section Dense and sparse matrices:
#' `as.matrix(x)` returns the dense matrix, identical bit for bit to
#' [stats::model.matrix()]. `as(x, "CsparseMatrix")` (or
#' `as(x, "dgCMatrix")`) builds a column-compressed sparse matrix without
#' forming the dense one, from each row's non-zero entries (in time
#' proportional to their number): it is identical to converting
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
#' (`"auto"`, `TRUE` or `FALSE`) controls this: see the section Options of
#' [XtX-package].
#'
#' @section QR decomposition:
#' `qr(x)` decomposes a `design_matrix` as `X P = Q R` without forming the
#' dense matrix `X` or the `n` by `p` matrix `Q`. It returns an object of
#' class `c("xtx_qr", "qr")`, which the usual base R functions accept:
#' `qr.coef()`, `qr.fitted()`, `qr.resid()`, `qr.qty()`, `qr.qy()`, `qr.Q()`,
#' `qr.R()` and `solve()`. This gives least squares coefficients, fitted values and
#' residuals at the cost of a few passes over the rows.
#'
#' **Method.** `R` is the Cholesky factor of `X'X`, computed by
#' `crossprod(x)` without forming `X`. Columns are pivoted as in
#' `qr(as.matrix(x))` (LINPACK's limited pivoting, used by [lm()]): they
#' are taken in order, and a column whose residual norm is below `tol`
#' times its norm is moved to the end and counts as aliased. From `X'X`, a
#' residual norm is accurate only to about `sqrt(.Machine$double.eps)`
#' times the column norm, which cannot separate an aliased column from one
#' just above `tol`; the residual norms of such columns are computed from
#' the data (one product with `x` per block of columns). `Q` is
#' `X[, pivot] %*% solve(R)`, never formed. Coefficients solve the normal
#' equations and are then refined from the residuals `y - X b`, each step
#' costing one `x %*% b` and one `crossprod(x, r)`. Refinement recovers
#' the accuracy that the normal equations lose on badly conditioned
#' designs. When `X'X` is badly conditioned and numeric variables are far
#' from zero (`x + 1e7`), the values of `R` come from the `X'X` of the
#' design with those variables centered, when that is an exact linear
#' transform `X T` of the design (`R` is then `R~ T^-1`). A dense design whose
#' first column is all ones has its other columns centered on their means
#' (weighted by the squared row scales).
#' When `X'X` has lost too many digits even so (nearly collinear columns,
#' powers of a variable), one or two more passes over the rows correct `R` for
#' the few columns concerned, whatever the other columns, such as the levels of
#' a factor: `R`, and the standard errors that `chol2inv(qr.R(q))` gives, then
#' have the accuracy of a Householder QR, and so has the choice of the columns
#' kept. A pass costs about as much as `qr.coef()` with a response per such
#' column; other designs cost nothing more. For a remote design, `X'X` and `X'y` are sums
#' computed by the database. A sample of 2000 rows supplies candidate shifts.
#' The terms must establish an exact change of basis for every row. If a
#' required lower-order term is missing, the design stays unshifted and
#' correction can require extra queries. As with a centered design, the
#' coefficients are refined from these sums. When the design is still badly
#' conditioned, each pass that corrects `R` is a query, and the coefficients
#' are refined from the rows, with one query per step.
#'
#' **Agreement with `qr()`.** Results agree with those of
#' `qr(as.matrix(x))` up to floating point rounding, not bit for bit. On
#' badly conditioned designs they agree to fewer digits, as two Householder QR
#' do. A column whose residual norm is within rounding
#' of `tol` can be aliased by one decomposition and not the other. Rows of `R` can
#' differ in sign (the diagonal here is positive), and so can the columns
#' of `Q` and the values of `qr.qty()`. For an aliased design, the block of
#' `R` for the aliased columns is zero.
#'
#' **What is not formed.** The complete `Q` (`n` by `n`) is never formed,
#' so:
#' * `qr.Q(q)` returns the `n` by `rank` matrix of the first `rank` columns
#'   of `Q`, which spans the columns of `X`; `complete = TRUE` is not
#'   supported (base R's `qr.Q()` supports it: see *Calling the methods*).
#' * `qr.qty(q, y)` returns the first `rank` rows of `t(Q) %*% y`.
#' * `qr.qy(q, y)` takes `y` with `rank` rows and returns `Q[, 1:rank] %*% y`.
#' * `qr.fitted()` only supports `k = q$rank`.
#'
#' Non-finite entries in `x` are an error, as in [qr()]. `y` must be finite.
#' When `X'X` cannot represent the columns' scale (entries whose squares
#' overflow or underflow, around `1e154` and `1e-154`), `qr()` falls back
#' to the dense QR of `qr(as.matrix(x))`, kept in the object, and the
#' methods give its results.
#'
#' **Calling the methods.** `qr.R()` is base R's function: it reads `R`
#' from the object, from any package, without forming anything, so that
#' `chol2inv(qr.R(qr(x)))` is `solve(crossprod(x))`. `qr.coef()`,
#' `qr.fitted()`, `qr.resid()`, `qr.qty()`, `qr.qy()` and `qr.Q()` are the
#' S4 generics of the Matrix package, which this package exports again:
#' they dispatch when XtX or Matrix is attached, or when called as
#' `XtX::qr.coef()`, and compute as above. `qr()` and `solve()` are S3
#' generics and always dispatch.
#'
#' Base R's functions also work on the object, for code (in another package,
#' say) that calls `base::qr.coef()` and the others, `qr.solve()` and
#' `qr.X()`: the object is a base QR decomposition (`is.qr()`). Its `qr` and
#' `qraux` stand for the compact Householder form of `X[, pivot]` that base
#' R's functions read, with the pivot and rank of the object. The rows of
#' `qr` within the first `p` are `R`; the rest is the dense `n` by `p`
#' Householder form, computed the first time a base function needs it and
#' kept in the object. The results are then base R's, for that
#' decomposition: `base::qr.Q(q)` has `min(n, p)` columns, `base::qr.qty()`
#' returns `n` rows, coefficients of aliased columns are `NA`. Its
#' reflectors give `R` a positive diagonal, as here, so that `base::qr.Q(q)`
#' goes with `qr.R(q)` (their product is `X[, pivot]` up to rounding) and
#' agrees with `XtX::qr.Q(q)`. (With `n <= p`, LINPACK has no reflector for
#' the last row: `qr.R(q)` then comes from the compact form, whose last
#' diagonal entry keeps the sign of the data.) The coefficients have the accuracy of a
#' Householder QR. For a remote design, whose rows have no order, base
#' functions other than `qr.R()` are an error.
#'
#' @section Columns:
#' `with(D, expr)` evaluates an R expression over the variables of a design
#' and returns a *column*, one value per row of the design. In memory, it is
#' ordinary R: `expr` is evaluated with the variables of the model frame of
#' the design (the response and the variables of the formula, by their names
#' in the model frame: `` `log(z)` ``) in scope, then the environment where
#' `with()` is called, and the result is whatever R returns. A design in
#' memory keeps only the variables of its model frame: other columns of the
#' data are used from the calling environment (`d$id`). For a remote
#' design (see [design_matrix()]), the same expression becomes a lazy SQL
#' expression over the rows of the design, which nothing evaluates until
#' its values are asked for. So the same code runs on a data frame and on a
#' database table:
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
#' @section Remote designs:
#' The operations of a design in memory (see [design_methods]), computed in the database:
#' * `crossprod(D)`: `X'X`; `crossprod(D, "y")`: `X'y` for one or more
#'   columns of the remote data (or a `DBI::SQL()` expression). Do not solve
#'   with `X'X` for columns that are nearly collinear, such as a year and its
#'   square: the coefficients keep few digits, fewer on more rows. Use
#'   `qr.coef(qr(D), "y")`, which centers the variables in the database.
#' * `qr(D)`: the response of its methods is the name of a column, a
#'   `DBI::SQL()` expression or a remote column. `qr(D, y = "wage")` computes
#'   `X'y` in the query of `X'X`, for one or more column names, so that
#'   `qr.coef(q, "wage")` sends no other. `qr.coef()` and `qr.qty()` return their values. `qr.fitted()`, `qr.resid()`,
#'   `qr.qy()` and `qr.Q()` make a temporary view (a temporary table on MySQL
#'   and MariaDB), with the columns of the remote data: read it with
#'   `as.data.frame()`. The view is not dropped: it stays until the connection
#'   closes, and until then PostgreSQL refuses to drop the table that it reads.
#'   For residuals without a view, use `with(D, y - D %*% b)`.
#' * Scaled rows: `"w" * D` (a column name), `DBI::SQL("1 / v") * D` (an
#'   expression over the columns), `2 * D`, `D / "w"` and `-D` scale each
#'   row, as `w * D` with a numeric vector in memory. So `crossprod(D, "w" *
#'   D)` is `X'WX`, `crossprod("w" * D, "y")` is `X'Wy` and
#'   `design_statistic("w" * D, "sum", by = "g")` the weighted sums within
#'   groups. Only one design is involved: `crossprod(x, y)` needs `y` to be
#'   `x` with other scales.
#' * `crossprod(D, weights = "w")`: `X'WX`, as in memory, with the weights a
#'   column name, a `DBI::SQL()` expression or a remote column of the design
#'   (`with(D, ...)`, `D %*% b`); the same scan as `crossprod(D, "w" * D)`.
#'   The values of a vector are not weights of remote rows, which have no
#'   order.
#' * `colSums(D)` and `colMeans(D)`; within groups, or weighted,
#'   [design_statistic()] with `by` a grouping or `"g"` (a column, or a
#'   `DBI::SQL()` expression: the groups in the order of
#'   [design_groups()]); the weighted sums of squares of the columns, [gram_diagonal()].
#' * `D %*% beta`, `rowSums(D)`, `rowMeans(D)` and [quadratic_diagonal()]: a remote column (see [design_methods]),
#'   a lazy SQL expression over the rows of the design, where a design in
#'   memory returns a vector. Arithmetic on it builds another column;
#'   `as.vector(p)` reads its values into R, `as.data.frame(p, keep = "id")`
#'   reads them with columns of the remote data (to join them back), and
#'   `with(D, p, compute = "preds")` stores it in a table. `with(D, y)`
#'   makes a column from a column of the remote data, and `D[, "v"] %*% 1`
#'   from a column of the design. Columns of one design
#'   combine, separate products included (`D %*% b1 + D %*% b2`): a
#'   product is SQL that each query reading it computes over the rows of
#'   the design, with the other columns of that query; reading a column
#'   creates nothing in the database.
#' * `as.matrix(D)` collects the rows and builds the dense matrix, only when
#'   there are at most as many rows as the option `xtx.remote_max_rows`
#'   allows (see the section Options of [XtX-package]) or with `force = TRUE`.
#' * `design_matrix(D, data)` applies the design to a data frame, and
#'   `design_matrix(D, con, table = ...)` to other remote data.
#' * `summary(D)`: the engine and, for each term, whether SQL computes it.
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
#' `lgamma()`), `ifelse()`, `pmin()`, `pmax()`, `%in%` with a vector of
#' numbers, strings or dates, a comparison of a date with another or with a
#' string such as `"2020-01-31"`, and `pnorm()`, `qnorm()`, `dnorm()`, `pcauchy()` and
#' `plogis()` (with `mean`/`sd` or `location`/`scale`, and
#' `lower.tail`; for `plogis()`, `location` and `scale` are numbers). `pmax()` of columns known never to be missing (variables
#' of the model, after `na.omit`, and numbers) is DuckDB's `greatest()`,
#' without the guards that give R's `NA` and `NaN` otherwise. The database
#' orders text by its bytes: `g > "a"` has a translation only in the C locale.
#'
#' An expression that has no translation (`rank(x)`, or a
#' function of yours that calls `rank()`) and that uses only columns of the remote data is
#' evaluated in R, on all the rows of the design, into a temporary table that
#' the column then reads, with a message; when it gives one value, as
#' `median(x)`, that value is returned. One that also uses columns from the
#' calling environment is an error.
#'
#' Remote rows have no order, so several values in R cannot be paired with
#' them: `with(D, y * v)`, with a vector `v`, is an error, and so are
#' `ifelse(v > 3, y, 0)` and a function of yours of `y` and one value per row.
#' Store the values in a column of the remote data. Single numbers, lookups
#' and parameters work: `y %in% v`, `v[g]`, `findInterval(y, v)`.
#'
#' The base generics then work on a remote column as on a vector:
#' arithmetic and the functions above build new columns lazily (no query);
#' `sum()`, `prod()`, `min()`, `max()`, `range()`, `any()`, `all()` and
#' `mean()` return numbers, one query whatever the number of arguments;
#' `as.vector()`, `as.matrix()` and `as.data.frame()` read the values (with
#' `keep`, columns of the remote data to read with them, such as a key);
#' [design_statistic()] gives the sums or means of several columns, within
#' groups and weighted, in one query.
#'
#' @section Matrices of columns:
#' `cbind()` binds columns of one design, and designs, side by side:
#' `Z <- cbind(D, y = with(D, y))`. In memory, numeric and logical
#' results are dense designs, preserving weighted product dispatch.
#' Remote results are columns and require no query. A design enters by
#' its columns, one per factor level (in memory, by its dense matrix), so
#' `crossprod(D)` remains the faster product for a design with many levels.
#' `cbind()` of a grouping is an error. `rbind()` of designs in memory is the
#' matrix of their rows; it is an error for remote ones.
#'
#' A remote `Z` has the algebra of the matrix in memory, with the same names:
#' * `crossprod(Z)`, `crossprod(Z, X)`, `crossprod(Z, D)`, `crossprod(D, Z)`,
#'   `t(Z) %*% X`, `colSums(Z)` and `colMeans(Z)` are matrices and vectors
#'   in R, one query each. For weights, `crossprod(Z, w * Z)`.
#' * `Z %*% B`, `tcrossprod(Z, B)`, `rowSums(Z)`, `rowMeans(Z)` and
#'   arithmetic are remote columns; `Z[, j]` selects columns by number or by
#'   name.
#' * `D - Z` and `D + Z` are the columns of the design minus or plus `Z`
#'   (in memory a matrix; also with a vector, one value per row).
#'
#' With `g <- design_groups(D, "firm")`, one step of a within transformation
#' is `Z - g %*% design_statistic(Z, "mean", by = g)`. A remote column is
#' computed again by each query that reads it, so many such steps in a row
#' make long queries.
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
#' A value is one per row, or a single value for every row; a matrix takes
#' a matrix with one row per row, or a single value or one row (a vector
#' with one value per column) for every row; a factor takes
#' a factor with the same levels, or the labels of levels. A variable of the
#' model frame can be assigned under its own name (`` `log(z)` <- ... ``).
#' Every name assigned is an input of the variables computed from it, a
#' variable of the model frame or not: in
#' `y ~ x + I(x^2) + splines::ns(a, 3) * f`, `x <- 0` sets both `x` and
#' `I(x^2)`, and `a <- 0.5` the spline basis. These are computed again from
#' the new values with the parameters of the training data (the `predvars`
#' of `terms(D)`: the knots of the spline, the coefficients of
#' [stats::poly()]; and the levels of a factor such as `factor(k)`), so the
#' design is that of `design_matrix(D, data)` on the modified data (a
#' single value stands for one in every row, so `I(cumsum(x))` sums them). A
#' variable assigned in the same call keeps its assigned value, even if one
#' of its inputs changes too, and even if that value is its old one
#' (`` { x <- 0; `I(x^2)` <- `I(x^2)` } `` keeps `I(x^2)`); an assignment
#' counts when it is evaluated (not in a branch not taken). The other inputs
#' of a variable computed again are the variables of the model frame and
#' the values in the environment of the formula (a constant such as `c0` in
#' `I(x - c0)`); an input that was a column of the data but is not a
#' variable of the model frame must be assigned as well (`w` in
#' `I(x * w)`). `design_matrix()` records the columns of a data frame that
#' are inputs, so these are an error when not assigned. A design without
#' that record (that of a fitted model, or of a model frame) is checked
#' instead: a variable whose values in the design the inputs do not give is
#' an error, but a value in the environment that gives them by coincidence
#' (`w` with `x` all 0) is taken for the column. Interactions follow their variables. The other
#' variables are shared, not copied, so designs of the same model at many
#' values of a few variables (counterfactual predictions over a grid, say)
#' cost little more than the products with them.
#'
#' @section Storing a column:
#' `with(D, expr, project = TRUE)` assigns the expression a name inside a
#' nested SQL query. Further expressions can reuse that name without
#' repeating its SQL. Each query reads the source again. The projection
#' creates no table or view. This is useful for intermediate values of
#' iterative algorithms on large data.
#'
#' `with(D, expr, compute = TRUE)` computes a remote column once into a
#' temporary table and returns a column that reads it: later queries scan
#' the table instead of recomputing the expression and the products under
#' it. `compute = "preds"` stores it in a permanent table `preds` of the
#' connection instead (`CREATE TABLE ... AS`; an error if the table exists,
#' unless `overwrite = TRUE`), for use outside the package: the table holds
#' the rows of the design, each with the columns of the data and the values
#' (named `nm`). Join on a key column of the data to match the values with other data. Two columns
#' each stored separately do not combine (the database has no key to align
#' the rows of two tables): store one column made from both. In memory,
#' `compute` is ignored.
#'
#' With `overwrite = TRUE`, DuckDB, PostgreSQL, SQLite, MySQL and MariaDB
#' replace the table in one step: other sessions see the old table or the new
#' one. Spark, Trino and BigQuery do not. The new table is written under
#' another name, then the two are renamed: for a moment no table has the
#' name, and a query of another session can fail.
#'
#' @section Lifetime of a remote column:
#' A remote column is valid while its connection is open: the temporary
#' tables it reads live in the session of that connection. To keep values
#' beyond the session, store them in a permanent table (`compute = "name"`)
#' or read them with `as.data.frame()`.
#'
#' @section Precision of remote designs:
#' Remote designs keep only the *Algebra* promise of the package: results
#' agree with the in-memory computation up to floating point rounding. With
#' infinite values in the data, the placement of `NaN` and `Inf` in sums can
#' differ from the dense computation, and `NaN` may appear where the dense
#' result has `NA`.
#'
#' @param x A design (in memory or remote); for the methods of columns, a
#'   column.
#' @param y For `%*%`, a numeric vector of length `ncol(x)` or a matrix with
#'   `ncol(x)` rows (the coefficients). For `crossprod()`, a numeric vector
#'   with one value per row or a matrix with `nrow(x)` rows,
#'   another `design_matrix` with the same rows, or `NULL` for `t(X) %*% X`;
#'   remotely, column names. For `qr()` of a remote design, the names of the
#'   responses to come (or a `DBI::SQL()` expression or a remote column), whose
#'   coefficients then need no other query. For the QR methods, the response for
#'   `qr.coef()`, `qr.fitted()`, `qr.resid()` and `qr.qty()` (`nrow(x)`
#'   rows), or the values to multiply by `Q` for `qr.qy()` (`rank` rows).
#' @param object For `summary()`, a remote design.
#' @param sql For `summary()`: also print the generated SQL (the query that
#'   computes the model variables, and the aggregates of `crossprod()`).
#' @param na.rm Only the default, except for the `Summary` methods and
#'   `mean()` of a column: drop `NA` and `NaN` values, as base R.
#' @param dims Only the default.
#' @param group For `rowsum()`, the groups, as `by` in [design_statistic()].
#' @param reorder For `rowsum()`, `TRUE` (the default) sorts the groups;
#'   `FALSE` keeps them in the order in which they first occur (in memory
#'   only).
#' @param i Rows to keep. Not supported for a remote column (remote rows
#'   have no order).
#' @param j Columns to extract; for a column with several, indices of its
#'   columns.
#' @param drop Ignored: `x[i, ]` and `x[, j]` are always designs, even for
#'   one row or column.
#' @param tol For `qr()`, the tolerance for detecting aliased columns, as in
#'   [qr()].
#' @param qr A `"xtx_qr"` object, from `qr()` on a design.
#' @param k The rank for `qr.fitted()`; only `qr$rank` is supported.
#' @param complete,Dvec Not supported; only the defaults are accepted.
#' @param a,b For `solve()`: a `"xtx_qr"` object and the right-hand side,
#'   as in [solve.qr()].
#' @param data A design: a `design_matrix` or a remote design (`with()`); a
#'   `design_matrix` in memory (`within()`).
#' @param expr An R expression: for `with()`, the column to compute; for
#'   `within()`, assignments of new values to variables.
#' @param compute For a remote design: `FALSE` (default), a lazy column;
#'   `TRUE`, the column stored in a temporary table; a string, the name of a
#'   permanent table to store it in (see *Storing a column*).
#' @param project For a remote design with `compute = FALSE`, name the
#'   expression in a lazy SQL projection.
#' @param overwrite With `compute` a table name: replace a table of that
#'   name if it exists.
#' @param mode As in [as.vector()].
#' @param row.names,optional Not used.
#' @param keep For `as.data.frame()`: names of columns of the remote data to
#'   read with the values (for instance a key, to match the rows with other
#'   data). Names starting with `__xtx_` are refused: the data of a design
#'   can hold columns that XtX stored under such names.
#' @param nm Names of the value columns, one per column (default: `.fitted`
#'   for `D %*% b`, `.rowsum`, `.rowmean`, `.quad`, the column name for a
#'   column of the data, else `.value`): of the data frame for
#'   `as.data.frame()`, of the permanent table for `with()` with `compute` a
#'   table name.
#' @param trim Only `0` is supported for a remote column.
#' @param deparse.level Not used.
#' @param recursive Not used.
#' @param ... Not used (an extra argument to `colSums()` and friends is an
#'   error), except: for `crossprod()`, `weights`, `by`, `groups` and
#'   `max_size`, by name (see *Products and sums*); for `cbind()`, columns, designs
#'   or numbers; for `qr()` on a
#'   remote design, `y`, a column of the design whose products `X'y` are
#'   computed in the scan that computes `X'X`, and kept for
#'   `qr.coef(qr, y)` on that column.
#' @return `%*%` and `crossprod()`: base R matrices. `colSums()` and
#'   `colMeans()`: a vector with one value per column; `rowSums()` and
#'   `rowMeans()`: one value per row (for a remote design, a column).
#'   Arithmetic, `x[i, ]` and `x[, j]`: a design. `as(x, "CsparseMatrix")`: a `dgCMatrix` with the
#'   row and column names of `as.matrix(x)`.
#'   `qr()`: An object of class `c("xtx_qr", "qr")`: a list with `design`
#'   (`x`), `R` (the `p` by `p` upper triangular factor, columns in pivoted
#'   order), `rank`, `pivot`, `tol`, and `qr` and `qraux` for base R's
#'   functions (see *Calling the methods*). `qr.coef()` on a remote design returns the
#'   coefficients with an attribute `"moments"`: a list with `b` (the
#'   coefficients of the kept columns), `h` (their `X'y`) and `G` (their
#'   `X'X`), from which sums of squares follow without another pass over
#'   the rows (`y'y - sum(b * h)` is the residual sum of squares); these
#'   are those of the centered design when the factor is.
#'   `with()`, `within()` and the methods of columns: `with()`: in memory, the value of `expr`; remotely, a column (or a
#'   number, for an expression that uses no column). `within()`: a design
#'   with the rows and columns of `data`. `as.vector()`: a double vector
#'   (one column). `as.matrix()`: an `n x k` double matrix.
#'   `as.data.frame()`: a data frame. The `Summary` methods and `mean()`: a
#'   number, two for `range()`, a logical value for `any()` and `all()`.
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
#'
#' ## weights, blocks, cross-Grams and Gram matrices per group
#' w <- runif(100)
#' all.equal(crossprod(D, weights = w), crossprod(X, w * X))
#' crossprod(D[, c("x", "f2", "x")], D[, "f3"], weights = w)
#' Z <- design_matrix(~ poly(x, 2), d)
#' all.equal(crossprod(D, Z, weights = w),
#'           crossprod(X, w * model.matrix(~ poly(x, 2), d)), check.attributes = FALSE)
#' G <- crossprod(D, weights = w, by = d$f)
#' dim(G)
#' all.equal(apply(G, 1:2, sum), crossprod(D, weights = w))
#'
#' ## QR decomposition and least squares
#' set.seed(1)
#' d <- data.frame(y = rnorm(100), x = rnorm(100), f = gl(4, 25))
#' D <- design_matrix(y ~ x * f, d)
#' q <- qr(D)
#' all.equal(qr.coef(q, d$y), coef(lm(y ~ x * f, d)))
#' all.equal(qr.fitted(q, d$y), unname(fitted(lm(y ~ x * f, d))))
#'
#' ## columns
#' d <- data.frame(y = rnorm(100), x = rnorm(100), f = gl(4, 25))
#' D <- design_matrix(y ~ x * f, d)
#' b <- solve(crossprod(D), crossprod(D, d$y))
#' eta <- D %*% b
#' r <- with(D, y - eta)
#' with(D, ifelse(abs(r) > 1, sign(r), r))[1:5]
#'
#' ## a within transformation: the slope of x with the groups of f absorbed
#' g <- design_groups(D, "f")
#' Z <- cbind(y = with(D, y), x = with(D, x))
#' Z <- Z - g %*% design_statistic(Z, "mean", by = g)
#' A <- crossprod(Z)
#' A["x", "y"] / A["x", "x"]
#'
#' ## counterfactual designs
#' fit <- lm(y ~ splines::ns(x, 3) * f, data = d)
#' D <- design_matrix(fit)
#' D0 <- within(D, x <- 0)
#' all.equal(drop(D0 %*% coef(fit)), unname(predict(fit, transform(d, x = 0))))
#' ## x is an input of I(x^2) and of poly(x, 2), computed again
#' D <- design_matrix(y ~ x + I(x^2) + poly(x, 2), d)
#' D1 <- within(D, x <- 1)
#' all.equal(as.matrix(D1), as.matrix(design_matrix(D, transform(d, x = 1))))
#'
#' if (requireNamespace("DBI", quietly = TRUE) && requireNamespace("duckdb", quietly = TRUE)) {
#'     con <- DBI::dbConnect(duckdb::duckdb(config = list(threads = "1")))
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
#' @aliases coerce,xtx_matrix,CsparseMatrix-method coerce,xtx_matrix,dgCMatrix-method coerce,xtx_remote,CsparseMatrix-method coerce,xtx_remote,dgCMatrix-method with.xtx_remote within.xtx_matrix
#' @aliases colSums,xtx_sub-method colMeans,xtx_sub-method rowSums,xtx_sub-method rowMeans,xtx_sub-method coerce,xtx_sub,CsparseMatrix-method coerce,xtx_sub,dgCMatrix-method crossprod,sparseMatrix,xtx_sub-method
#' @aliases qr.coef qr.fitted qr.resid qr.qty qr.qy qr.Q
#' @name design_methods
NULL
