#' Compute several operations with fewer scans
#'
#' Pass a block in braces or name the operations individually. A block
#' returns its last expression, often a list. While the block runs, XtX
#' records operations on designs, groupings, remote columns and their
#' results, including calls inside your helper functions. Only the
#' operations required for the returned values run. Assignments are local
#' to the block. The block also recognizes products of ordinary double
#' matrices. Other operations on plain R values run as usual.
#'
#' In the named form, give operations as named arguments. On a remote
#' design, those that sum over the same rows share queries. The results are
#' those of the operations called one by one.
#'
#' Operations inside `design_fuse()` are
#' written as they would be alone, and may use several designs, columns and
#' groupings of the same data.
#'
#' Each argument is evaluated until it first needs a sum from the
#' database. When all of them have, the sums are computed together:
#' * only operations on the same rows (the same table and the same filter, which
#'   leaves out the rows with missing values of a design) can share a query;
#' * a sum that several operations of a query need, such as the number of rows
#'   or an entry of `X'X`, is computed once;
#' * sums by the factors of the designs share a query if there are at most
#'   10,000 combinations of their levels. With more, those by the same factors
#'   share one, and the others are separate, since one query would compute sums
#'   that no operation reads: `X'X` of a design with several factors needs their
#'   pairs, and `X'y` each factor;
#' * sums by a grouping (`by`) share a query with other sums by the same
#'   grouping and the same factors. The others are separate queries.
#'
#' @section Blocks:
#' In a block, a weighted cross-product may scale rows by the square root
#' of the weights, so rounding differences can become visible when large
#' terms nearly cancel. For the arithmetic as written, compute that product
#' outside the block.
#' Products,
#' grouped means and sums, arithmetic, mathematical functions, reductions
#' such as `sum()`, `colSums()` and `mean()`, `solve()`, `chol()`, `t()`,
#' `diag()`, `drop()`, `c()`, `cbind()` and indexing are deferred, also in
#' lists, in `lapply()` and inside helper functions: those that you define,
#' or those of the package that wrote the block.
#'
#' Any other function gets ordinary values. The results that a call names
#' are computed when it runs, and the operations written in the call do not
#' share their work with the rest of the block. So do `if`, `while`, an
#' assignment to a part of a result (`A[1, 1] <- 0`), the functions of other
#' packages, and functions that read the code of their call, with
#' `substitute()` for example. `design_compute(x)` computes and keeps a
#' result explicitly.
#' Reassigning a variable leaves earlier references intact. Unused
#' deferred operations may be skipped, including their warnings and errors.
#' Compute a result explicitly before using it in a stateful call.
#' `design_explain(x)` reports the operations needed for `x` without running
#' them. A negative stage is unused, an odd stage contains reductions
#' that can share work, and an even stage contains the intervening algebra.
#'
#' Keep inputs and database tables unchanged until the block finishes.
#' Ordinary matrix products run eagerly in for, while and repeat loops.
#' Put a block inside each iteration to optimize its products, especially
#' when computing only the diagonal of a large matrix. Use one block per
#' iteration when later iterations depend on the values
#' of earlier ones. A block inside of another one runs on its own. In memory a block can share
#' a Gram and a response product and form the cross-product of demeaned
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
#' Use `design_compute(nrow(D))` if a loop or condition needs it immediately.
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
#' A shared prediction can also be returned from that pass. Unsupported
#' expressions use ordinary evaluation. Use `design_explain(result, analyze = TRUE)` inside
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
#' level queries. Explicit evaluation starts a new batch.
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
#' With data in memory, named operations run one after the other.
#' @section Results that use other results:
#' An expression can use the results of earlier arguments by their names. In
#' `design_fuse(xtx = crossprod(D), xty = crossprod(D, y), b = solve(xtx, xty),
#' rss = sum((y - D %*% b)^2))`, `b` waits for `xtx` and `xty`, and `rss` waits
#' for `b`. The sums that are ready at the same time are computed together, so
#' this takes two queries.
#'
#' A name refers to an earlier argument if there is one, and otherwise to a
#' variable: `y = sum(y^2)` uses the variable `y`, and the arguments after it
#' that name `y` use the sum. Columns inside of `with()` come first, as always.
#'
#' A step inside of an expression is not seen. `sum((y - mean(y))^2)` needs two
#' queries and runs the second alone. Write `m = mean(y), tss = sum((y - m)^2)`
#' to share both. Operations that write a temporary table do so alone.
#' @param ... A single block in braces, or named expressions, which can use the results of those before
#'   them. An expression without sums, such as a column of a remote design,
#'   stays as it is.
#' @return The last value of a block, or a named list with the value of each
#'   argument, in order. `design_compute()` returns the requested value and
#'   `design_explain()` returns a data frame by default. With `details` or
#'   `analyze` it returns a list of operations, database statements, selected
#'   optimizations and pending operation identifiers. If some named expressions
#'   fail, the error of the first.
#' @section Diagonals in memory:
#' For an ordinary double matrix `X`, a vector `y` and a square double
#' matrix `V`, the block can compute
#' `design_fuse({list(diag(crossprod(X)), crossprod(X, y), diag(X %*% V %*% t(X)))})`
#' without storing either square product. Asking for the full Gram uses
#' the original matrix with `base::crossprod()`. Use the default
#' `matprod` option and positional arguments for these optimizations.
#' The block can also compute `V` itself, for example with `solve(crossprod(X))`
#' for leverage when the Gram matrix is nonsingular.
#'
#' Use `design_fuse({diag(crossprod(D, weights = w))})` for weighted column
#' sums of squares and `design_fuse({diag(D %*% V %*% t(D))})` for prediction
#' variances. Unsupported expressions can allocate the full matrix.
#' For a nonsingular upper triangular factor `R` and a column permutation
#' `pivot`, use `colSums(backsolve(R, t(as.matrix(D)[, pivot, drop = FALSE]), transpose = TRUE)^2)`.
#' This dense solve materializes the design and solution. Check numerical rank first.
#' @seealso [design_reduce()]
#' @examples
#' D <- design_matrix(~ wt + factor(cyl), mtcars)
#' coefficients <- function(D, y) solve(crossprod(D), crossprod(D, y))
#' design_fuse({
#'     b <- coefficients(D, mtcars$mpg)
#'     list(beta = b, rss = sum((mtcars$mpg - D %*% b)^2))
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
#'     # least squares with robust standard errors, in two queries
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
    needs <- lapply(seq_len(n), function(i) which(nms[seq_len(i - 1L)] %in% xtx_fuse_names(exprs[[i]])))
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
    funs <- lapply(seq_len(n), function(i) {
        if (!length(needs[[i]])) {
            return(function() ...elt(i))
        }
        function(...) eval(exprs[[i]], list2env(structure(list(...), names = nms[needs[[i]]]), parent = env))
    })
    out <- xtx_fuse(funs, needs)
    names(out) <- nms
    out
}

## The names of the variables in an expression (not those after `$` and `@`).
xtx_fuse_names <- function(e) {
    if (!is.call(e)) {
        return(all.vars(e))
    }
    if (identical(e[[1L]], quote(`$`)) || identical(e[[1L]], quote(`@`))) {
        return(xtx_fuse_names(e[[2L]]))
    }
    parts <- as.list(e)
    if (is.symbol(e[[1L]])) {
        parts <- parts[-1L]
    }
    parts <- parts[!vapply(parts, identical, NA, quote(expr = ))]
    unique(unlist(lapply(parts, xtx_fuse_names)))
}

## How it works.  xtx_query() is the one place where a sum is asked of the
## database.  While functions are being fused, a query that can share a
## statement (C_xtx_c_sql_fusible) is not sent: it is put in `pending`, and the
## next function is evaluated there, inside of the call, until none is left.
## The innermost call then sends all that is pending as few statements
## (C_xtx_c_sql_fuse, c/src/fuse.c), and the functions go on, the last first.
## A function that needs the values of others is `waiting` until they are there.
xtx_fusing <- new.env(parent = emptyenv())
xtx_fusing$todo <- NULL # functions not started; NULL: nothing is being fused
xtx_fusing$waiting <- list() # functions that need a value that is not there
xtx_fusing$pending <- list() # queries (environments) without a result
xtx_fusing$running <- FALSE # is a function being evaluated?
XTX_FUSE_DEPTH <- 50L # the most functions evaluated inside of each other

## The values of functions, their queries fused. The arguments of function i are
## the values of the functions needs[[i]], before it. Within another
## xtx_fuse(), they join its functions.
xtx_fuse <- function(funs, needs = vector("list", length(funs))) {
    F <- xtx_fusing
    n <- length(funs)
    if (n < 2L && is.null(F$todo)) {
        return(lapply(funs, function(f) f()))
    }
    if (is.null(F$todo)) {
        on.exit({
            F$todo <- NULL
            F$waiting <- F$pending <- list()
        })
    }
    ## (an error passes only through the calls of its own function)
    context <- xtx_fuse_context()
    cells <- lapply(funs, function(f) xtx_fuse_cell(f = f, context = context))
    for (i in seq_len(n)) {
        cells[[i]]$needs <- cells[needs[[i]]]
    }
    first <- lengths(needs) == 0L
    F$todo <- c(cells[first], F$todo)
    F$waiting <- c(cells[!first], F$waiting)
    while (!all(vapply(cells, function(cell) cell$done, NA))) {
        xtx_fuse_next()
    }
    xtx_fuse_values(cells)
}

## A function to evaluate or a query to send, then its value or its error.
xtx_fuse_cell <- function(...) {
    list2env(list(..., done = FALSE, error = NULL, value = NULL, signals = list()), parent = emptyenv())
}

## What surrounds the code that runs: the block that records it, the counts it
## is asked for, its trace, and the contrasts. A function is evaluated inside
## of the call of another one, but in the context where it was written.
xtx_fuse_context <- function(set = NULL) {
    G <- xtx_graph_context
    old <- list(G$current, G$paused, G$counts, G$inspect, getOption("contrasts"))
    if (!is.null(set)) {
        G$current <- set[[1L]]
        G$paused <- set[[2L]]
        G$counts <- set[[3L]]
        G$inspect <- set[[4L]]
        if (!identical(old[[5L]], set[[5L]])) options(contrasts = set[[5L]])
    }
    old
}

## Their values, or the first error, after the warnings and messages of each.
xtx_fuse_values <- function(cells) {
    lapply(cells, function(cell) {
        for (s in cell$signals) if (inherits(s, "warning")) warning(s) else message(s)
        if (is.null(cell$error)) cell$value else stop(cell$error)
    })
}

xtx_fuse_next <- function() {
    F <- xtx_fusing
    cell <- F$todo[[1L]]
    F$todo <- F$todo[-1L]
    ## Does this one run inside of the call of another?
    inside <- F$running
    F$running <- TRUE
    here <- if (inside) xtx_fuse_context(cell$context)
    cell$error <- simpleError("An expression of design_fuse() was left before its end.")
    ## (also when a handler of a function that waits takes control)
    on.exit({
        F$running <- inside
        if (inside) xtx_fuse_context(here)
        cell$done <- TRUE
        ## the functions that this makes ready
        ready <- vapply(F$waiting, function(w) all(vapply(w$needs, function(need) need$done, NA)), NA)
        now <- F$waiting[ready]
        F$waiting <- F$waiting[!ready]
        F$todo <- c(now, F$todo)
    })
    failed <- Filter(function(need) !is.null(need$error), cell$needs)
    if (length(failed)) { # (its error, once)
        cell$error <- failed[[1L]]$error
        return()
    }
    args <- lapply(cell$needs, function(need) need$value)
    run <- function() do.call(cell$f, args, quote = TRUE)
    ## (kept for xtx_fuse_values(): the handlers of the other function are not
    ## for them)
    keep <- function(restart) function(s) {
        cell$signals <- c(cell$signals, list(s))
        invokeRestart(restart)
    }
    tryCatch(
        {
            cell$value <- if (inside) {
                withCallingHandlers(run(), warning = keep("muffleWarning"), message = keep("muffleMessage"))
            } else {
                run()
            }
            cell$error <- NULL
        },
        error = function(e) cell$error <- e
    )
}

## `expr` with no function waiting: its queries run at once. For what several
## functions need and one computes for all (a promise), which would otherwise
## be asked for again while its own queries wait.
xtx_fuse_apart <- function(expr) {
    F <- xtx_fusing
    old <- mget(c("todo", "waiting", "pending", "running"), envir = F)
    on.exit(list2env(old, envir = F))
    F$running <- FALSE
    F$todo <- NULL
    F$waiting <- F$pending <- list()
    expr
}

## The results of queries of a design that do not depend on each other.
xtx_queries <- function(D, sql, base = NULL) {
    if (!is.null(xtx_graph_context$inspect)) xtx_preview_queries(D, sql)
    F <- xtx_fusing
    if (is.null(F$todo)) {
        return(lapply(sql, function(q) xtx_query_now(D, q)))
    }
    share <- if (is.null(base)) {
        vapply(sql, function(q) .Call(C_xtx_c_sql_fusible, enc2utf8(q), FALSE), NA, USE.NAMES = FALSE)
    } else {
        rep(.Call(C_xtx_c_sql_fusible, enc2utf8(base), TRUE), length(sql))
    }
    cells <- lapply(sql, function(q) xtx_fuse_cell(D = D, sql = q))
    F$pending <- c(F$pending, cells[share])
    for (cell in cells[!share]) {
        cell$value <- xtx_query_now(D, cell$sql)
        cell$done <- TRUE
    }
    while (!all(vapply(cells, function(cell) cell$done, NA))) {
        if (length(F$todo) && length(F$pending) < XTX_FUSE_DEPTH) xtx_fuse_next() else xtx_fuse_flush()
    }
    xtx_fuse_values(cells)
}

## Send the pending queries, by connection.
xtx_fuse_flush <- function() {
    F <- xtx_fusing
    cells <- F$pending
    F$pending <- list()
    if (!length(cells)) stop("Fusion is waiting for a query that is no longer pending.")
    tryCatch({
        while (length(cells)) {
            con <- xtx_con(cells[[1L]]$D)
            same <- vapply(cells, function(cell) identical(xtx_con(cell$D), con), NA)
            xtx_fuse_send(cells[same])
            cells <- cells[!same]
        }
    }, error = function(e) {
        ## Resume every caller, even when planning or splitting failed.
        for (cell in cells) if (!cell$done) {
            cell$error <- e
            cell$done <- TRUE
        }
    })
}

## Estimates must not trigger layout discovery, even during a preview.
xtx_fuse_levels <- function(cell) {
    if (!is.null(xtx_pending_schema(cell$D))) return(integer())
    vapply(cell$D$vars, function(v) length(v$levels), 1L, USE.NAMES = FALSE)
}

## Was a query stopped (an interrupt, a timeout), or its connection lost? It
## must not be sent again. Names and values of the data in a message are not
## read.
xtx_fuse_stopped <- function(e) {
    type <- if (inherits(e, "duckdb_error")) e$error_type
    text <- if (is.null(type)) {
        gsub("\"[^\"]*\"|'[^']*'|`[^`]*`|(LINE [0-9]+|no such [a-z]+): [^\n]*", "", conditionMessage(e))
    } else {
        type
    }
    grepl("interrupt|cancel|timeout|timed out|time limit|connection|shutdown", text, ignore.case = TRUE)
}

xtx_fuse_send <- function(cells) {
    first <- NULL # the error of the first shared statement that fails
    alone <- function(cell) {
        ## (an error ends a transaction, and those after it only say so)
        tryCatch(cell$value <- xtx_query_now(cell$D, cell$sql), error = function(e) {
            aborted <- !is.null(first) && grepl("transaction is aborted", conditionMessage(e), fixed = TRUE)
            cell$error <- if (aborted) first else e
        })
        cell$done <- TRUE
    }
    if (length(cells) > 1L) {
        levels <- lapply(cells, xtx_fuse_levels)
        sql <- enc2utf8(vapply(cells, function(cell) cell$sql, ""))
        con <- xtx_con(cells[[1L]]$D)
        plan <- .Call(C_xtx_c_sql_fuse, sql, levels, if (xtx_is_db(con)) con$dialect)
        for (k in which(!is.na(plan[[1L]]))) {
            own <- which(vapply(plan[[2L]], function(r) !is.null(r) && r[[1L]] == k, NA))
            ## (if the shared statement fails, each runs alone and reports its own error, unless the query was stopped)
            res <- tryCatch(xtx_query_now(cells[[own[1L]]]$D, plan[[1L]][k]), error = function(e) {
                if (is.null(first)) first <<- e
                if (xtx_fuse_stopped(e)) {
                    for (cell in cells[own]) {
                        cell$error <- e
                        cell$done <- TRUE
                    }
                }
                NULL
            })
            trace <- xtx_graph_context$inspect
            if (!is.null(trace) && length(own) > 1L && !is.null(res)) trace$fused <- TRUE
            for (i in if (!is.null(res)) own) {
                cells[[i]]$value <- xtx_fuse_part(res, plan[[2L]][[i]])
                cells[[i]]$done <- TRUE
            }
        }
    }
    for (cell in cells) {
        if (!cell$done) {
            alone(cell)
        }
    }
}

## The rows and columns of one query from those of the shared statement. Its
## columns `part[[4]]` are (column, kind, column that is 1 where a sum is
## NULL); kind 0: a key, 1: a sum, 2: a sum that is 0 without rows, 4: the
## number of the grouping set. `part[[5]]`: these numbers, and `part[[6]]`: the
## keys of each set.
xtx_fuse_part <- function(res, part) {
    col <- part[[4L]]
    out <- if (!part[[2L]]) {
        lapply(col[, 1L], function(j) res[[j]])
    } else if (!length(part[[5L]])) {
        xtx_fuse_fold(res, col, col[, 2L] == 0L)
    } else {
        sets <- lapply(seq_along(part[[5L]]), function(s) xtx_fuse_fold(res, col, part[[6L]][, s], part[[5L]][s]))
        lapply(seq_len(nrow(col)), function(j) do.call(c, lapply(sets, `[[`, j)))
    }
    names(out) <- part[[3L]]
    structure(out, class = "data.frame", row.names = .set_row_names(length(out[[1L]])))
}

## The sums of the rows of `res` with the same values of the columns `by`.
xtx_fuse_fold <- function(res, col, by, mask = NA) {
    id <- rep(1L, nrow(res))
    for (j in which(by)) {
        v <- res[[col[j, 1L]]]
        u <- unique(v)
        id <- (id - 1) * length(u) + match(v, u)
        id <- match(id, unique(id))
    }
    first <- which(!duplicated(id))
    m <- if (any(by)) length(first) else 1L
    lapply(seq_len(nrow(col)), function(j) {
        kind <- col[j, 2L]
        if (kind == 4L) {
            return(rep(mask, m))
        }
        x <- res[[col[j, 1L]]]
        if (kind == 0L) {
            return(if (by[j]) x[first] else x[rep(NA_integer_, m)])
        }
        x <- as.double(x)
        none <- if (kind != 2L) as.double(res[[col[j, 3L]]]) == 1 else logical(length(x))
        if (kind > 4L) { # the smallest, the largest (NaN is the largest)
            f <- if (kind == 6L) max else function(v) if (all(is.nan(v))) NaN else min(v, na.rm = TRUE)
            s <- split(x[!none], factor(id[!none], seq_len(m)))
            return(vapply(s, function(v) if (length(v)) f(v) else NA_real_, 0, USE.NAMES = FALSE))
        }
        x[none] <- 0
        s <- rep(0, m)
        if (length(x)) {
            s[] <- if (m == 1L) sum(x) else rowsum(x, id, reorder = FALSE)[, 1L]
        }
        if (kind == 1L) {
            s[tabulate(id[!none], m) == 0L] <- NA_real_
        }
        s
    })
}
