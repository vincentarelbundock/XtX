#' Compute a block of algebra or a sequence of named results
#'
#' A block in braces returns its last expression, often a list. XtX records
#' operations on designs, groupings, remote columns and their results.
#' Only the operations needed for the requested results run. Plain R
#' arithmetic runs as usual.
#'
#' Named arguments run in order. An expression can refer to earlier
#' results by name. Each database operation sends its own queries.
#'
#' @section Blocks:
#' Write a straight-line sequence of algebraic expressions. Assign results
#' to local names with `<-`, then use those names in later expressions.
#' You can build lists, index results and call supported functions directly.
#' These include `crossprod()`, `design_statistic()`, `sum()`, `colSums()`,
#' `mean()`, `solve()`, `chol()`, `t()`, `diag()`, `drop()`, `c()` and `cbind()`.
#'
#' Keep helper calls, loops, conditions and changes to parts of an object
#' such as `A[1, 1] <- 0` outside the block. A helper can wrap the whole
#' `design_fuse()` call. For an iterative fit, put the block inside the
#' loop and check convergence after the block returns.
#'
#' `design_compute(x)` computes and keeps a result explicitly.
#' `design_explain(x)` reports the operations needed for `x` without running
#' them. A negative stage is unused, an odd stage contains reductions
#' that can share work, and an even stage contains the intervening algebra.
#'
#' Keep inputs and database tables unchanged until the block finishes.
#' In memory a block can share a Gram and a response product and form the cross-product of demeaned
#' rows in bounded blocks. On remote designs, grouped statistics can
#' remain in SQL even when the grouping was made before the block.
#' Repeated demeaning can use common table expressions in one statement.
#' A single statement can still scan the source more than once.
#'
#' For unweighted means `M` and sample standard deviations `S` of the
#' same design by the same grouping `g`, `(X - g %*% M) / (g %*% S)`
#' can share one grouped query and join. Choose columns with positive
#' group standard deviations before dividing. In particular, omit the
#' intercept. A lookup `g %*% M` is constant within `g`. The planner
#' tracks this through scalar arithmetic so that a subsequent
#' `design_statistic(..., "varying", by = g)` can skip regrouping and
#' still check for missing values.
#'
#' For a remote design of plain numeric columns, the schema can suffice
#' at construction. A product can supply the row count in the same scan.
#' If the count is unknown, `nrow(D)` inside a block is a deferred result.
#' Read the row count before the block if a condition needs it immediately.
#' Factors and data-dependent transformations can require earlier queries.
#' When both grouped scores and their cross-product are outputs, the block
#' can compute the cross-product from the scores already returned to R.
#'
#' @section In-memory weighted products:
#' A block can evaluate a linear prediction, row arithmetic, a weighted
#' Gram matrix and a one-column response product in small batches. A sum
#' that shares the row arithmetic can run in the same pass. A sum and
#' response product alone can also share a pass. This lets a first-order
#' optimizer compute its loss and gradient without forming a Gram. Return only
#' the reductions to avoid allocating full-length intermediate vectors.
#' Returning a shared prediction can require ordinary evaluation. Use `design_explain(result, analyze = TRUE)` inside
#' the block to check for `tiled row expressions`.
#'
#' Supported expressions include arithmetic, `exp()`, `log()`, `expm1()`,
#' `log1p()`, `sqrt()`, `abs()`, `sign()`, `<` and `plogis()`, the inverse
#' logit. With remote data, the database computes `plogis(eta)`; outside a
#' block, write `with(D, plogis(eta))`.
#'
#' @param compress Use one grouped scan for polynomial reductions over a
#'   single DuckDB design in a braced block. Defaults to `FALSE`.
#' @section Explicit compression:
#' With `compress = TRUE`, XtX groups by predictor values and any requested
#' cluster keys. It deduplicates sums of products of row operands across
#' the block, then evaluates predictions and dependent reductions locally.
#' For example, `sum((y - D %*% b)^2)` needs counts and the sums of `y` and
#' `y^2` in each cell. The compressed design must fit in memory and the
#' number of cells cannot exceed `xtx.remote_compress_max`. When a new DuckDB
#' design uses SQL predictors, the grouped scan can also supply the factor
#' levels. Requesting column names or width first can trigger separate
#' level queries. Explicit evaluation can require another scan.
#' Unsupported operations, including returning individual residuals, fail.
#' Raw moments can lose precision for nearly perfect fits or large offsets.
#' Use the default in those cases.
#'
#' Alternatively, specify grouped sums directly.
#'
#' When many rows of a design are identical, group by all predictors and
#' sum the columns in each cell. For a table of cell totals `S`, a block
#' can compute `crossprod(S[, cols, drop = FALSE] / sqrt(S[, 1]))` and
#' `sum(S[, j])` in SQL. Use positive integer column positions and put
#' cell counts in the divisor column. Nonpositive or missing divisors
#' fall back to ordinary R arithmetic. Compression is always explicit.
#' Some backends, including SQLite, may first read the distinct group
#' keys once to validate them.
#'
#' For example, with `D` containing an intercept, `x` and `z`, and `y`
#' a response column on the same rows, compute the augmented Gram matrix
#' as follows. The last diagonal needs the sum of individual squares
#' because responses may differ within a cell.
#' ```r
#' g <- design_groups(D, c("x", "z"))
#' fit <- design_fuse({
#'     S <- crossprod(g, cbind(1, D, y, y * y))
#'     list(gram = crossprod(S[, 2:5, drop = FALSE] / sqrt(S[, 1])),
#'          yy = sum(S[, 6]), n = sum(S[, 1]))
#' })
#' fit$gram[4, 4] <- fit$yy
#' ```
#' @section Named arguments:
#' In `design_fuse(xtx = crossprod(D), xty = crossprod(D, y),
#' b = solve(xtx, xty), rss = sum((y - D %*% b)^2))`, the third expression
#' uses the first two results. The fourth uses the coefficient vector `b`.
#'
#' A name refers to an earlier argument if there is one, and otherwise to
#' a variable in the caller. For example, `y = sum(y^2)` uses the caller's
#' `y`. Later expressions see the sum. Columns inside `with()` take
#' precedence as usual. Call `design_fuse()` directly when one named
#' expression uses another.
#' @param ... A single block in braces, or named expressions, which can use the results of those before
#'   them. An expression without sums, such as a column of a remote design,
#'   stays as it is.
#' @return The last value of a block, or a named list with the value of each
#'   argument, in order. `design_compute()` returns the requested value and
#'   `design_explain()` returns a data frame by default. With `details` or
#'   `analyze` it returns a list of operations, database statements, selected
#'   optimizations and pending operation identifiers. Evaluation of named
#'   arguments stops at the first error.
#' @seealso [quadratic_diagonal()], [gram_diagonal()], [design_reduce()]
#' @examples
#' D <- design_matrix(~ wt + factor(cyl), mtcars)
#' y <- mtcars$mpg
#' design_fuse({
#'     b <- solve(crossprod(D), crossprod(D, y))
#'     list(beta = b, rss = sum((y - D %*% b)^2))
#' })
#' # One logistic update with the weighted response written without division
#' beta <- rep(0.1, ncol(D))
#' design_fuse({
#'     eta <- D %*% beta
#'     mu <- plogis(eta)
#'     w <- mu * (1 - mu)
#'     list(A = crossprod(D, w * D),
#'          b = crossprod(D, w * eta + (mtcars$am - mu)))
#' })
#' z <- design_fuse(
#'     xtx = crossprod(D),
#'     xty = crossprod(D, mtcars$mpg),
#'     b = solve(xtx, xty),
#'     means = design_statistic(D, "mean", by = mtcars$am)
#' )
#' z$b
#' if (requireNamespace("duckdb", quietly = TRUE)) {
#'     con <- DBI::dbConnect(duckdb::duckdb())
#'     DBI::dbWriteTable(con, "cars", mtcars)
#'     D <- design_matrix(~ wt + am, con, table = "cars")
#'     mpg <- with(D, mpg)
#'     # Least squares with robust standard errors
#'     z <- design_fuse(
#'         xtx = crossprod(D),
#'         xty = crossprod(D, mpg),
#'         b = solve(xtx, xty),
#'         rss = sum((mpg - D %*% b)^2),
#'         meat = crossprod(D, (mpg - D %*% b)^2 * D),
#'         se = sqrt(diag(solve(xtx, t(solve(xtx, meat)))))
#'     )
#'     z$se
#'     DBI::dbDisconnect(con, shutdown = TRUE)
#' }
#' @export
design_fuse <- function(..., compress = FALSE) {
    checkmate::assert_flag(compress)
    n <- ...length()
    nms <- names(substitute(list(...)))[-1L]
    if (n == 1L && !length(nms)) {
        block <- substitute(list(...))[[2L]]
        if (is.call(block) && identical(block[[1L]], quote(`{`))) {
            return(xtx_graph_block(block, parent.frame(), compress))
        }
    }
    if (compress) stop("Use a braced block for compressed design_fuse().", call. = FALSE)
    if (length(nms) != n || !all(nzchar(nms))) {
        stop("Name each argument of design_fuse().")
    }
    if (anyDuplicated(nms)) {
        stop("The names of the arguments of design_fuse() must be unique.")
    }
    exprs <- as.list(substitute(list(...)))[-1L]
    needs <- lapply(seq_len(n), function(i) which(nms[seq_len(i - 1L)] %in% xtx_argument_names(exprs[[i]])))
    ## (an expression that came through the `...` of another function belongs to
    ## an environment that base R does not give)
    if (any(lengths(needs)) && any(vapply(as.list(sys.call())[-1L], identical, NA, quote(...)))) {
        i <- which(lengths(needs) > 0L)[1L]
        stop(sprintf(
            "`%s` uses `%s`, another argument: call design_fuse() directly, not with the `...` of a function.",
            nms[i],
            nms[needs[[i]][1L]]
        ))
    }
    env <- parent.frame()
    out <- setNames(vector("list", n), nms)
    for (i in seq_len(n)) {
        deps <- needs[[i]]
        value <- if (length(deps)) eval(exprs[[i]], out[deps], env) else ...elt(i)
        out[i] <- list(value)
    }
    out
}

## The names of the variables in an expression (not those after `$` and `@`).
xtx_argument_names <- function(e) {
    if (!is.call(e)) {
        return(all.vars(e))
    }
    if (identical(e[[1L]], quote(`$`)) || identical(e[[1L]], quote(`@`))) {
        return(xtx_argument_names(e[[2L]]))
    }
    parts <- as.list(e)
    if (is.symbol(e[[1L]])) {
        parts <- parts[-1L]
    }
    parts <- parts[!vapply(parts, identical, NA, quote(expr = ))]
    unique(unlist(lapply(parts, xtx_argument_names)))
}
