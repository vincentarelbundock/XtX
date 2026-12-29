#' Compute several operations with fewer scans
#'
#' Give any operations of the package as named arguments. On a remote
#' design, those that sum over the same rows are computed by one query, in
#' which each sum appears once. The results are those of the operations
#' called one by one.
#'
#' `design_fuse()` generalizes [design_products()]: the operations are
#' written as they would be alone, and may use several designs, columns and
#' groupings of the same data.
#'
#' Each argument is evaluated until it first needs a sum from the
#' database. When all of them have, the sums are computed together:
#' * operations on the same rows (the same table and the same filter, which
#'   leaves out the rows with missing values of a design) share a scan;
#' * a sum that several operations need, such as the number of rows or an
#'   entry of `X'X`, is computed once;
#' * sums by the factors of the designs share a query if there are at most
#'   10,000 combinations of their levels;
#' * sums by a grouping (`by`) share a query with other sums by the same
#'   grouping and the same factors. The others are separate queries.
#'
#' An operation that needs a second query, after the result of its first,
#' runs it alone. So do operations that write a temporary table. With data in
#' memory, the operations are computed one after the other.
#' @param ... Named expressions. They are independent: one cannot use the
#'   result of another. An expression without sums, such as a column of a
#'   remote design, stays as it is.
#' @return A named list with the value of each argument, in order. If some
#'   fail, the error of the first.
#' @seealso [design_products()] for products and losses in memory, whose work is shared by blocks of rows.
#' @examples
#' D <- design_matrix(~ wt + factor(cyl), mtcars)
#' z <- design_fuse(
#'     xtx = crossprod(D),
#'     xty = crossprod(D, mtcars$mpg),
#'     means = design_statistic(D, "mean", by = mtcars$am)
#' )
#' drop(solve(z$xtx, z$xty))
#' if (requireNamespace("duckdb", quietly = TRUE)) {
#'     con <- DBI::dbConnect(duckdb::duckdb())
#'     DBI::dbWriteTable(con, "cars", mtcars)
#'     D <- design_matrix(~ wt + am, con, table = "cars")
#'     mpg <- with(D, mpg)
#'     z <- design_fuse( # one query
#'         xtx = crossprod(D),
#'         xty = crossprod(D, mpg),
#'         tss = sum((mpg - 20)^2)
#'     )
#'     DBI::dbDisconnect(con, shutdown = TRUE)
#' }
#' @export
design_fuse <- function(...) {
    n <- ...length()
    nms <- names(substitute(list(...)))[-1L]
    if (length(nms) != n || !all(nzchar(nms))) {
        stop("Name each argument of design_fuse().")
    }
    if (anyDuplicated(nms)) {
        stop("The names of the arguments of design_fuse() must be unique.")
    }
    out <- xtx_fuse(lapply(seq_len(n), function(i) function() ...elt(i)))
    names(out) <- nms
    out
}

## How it works.  xtx_query() is the one place where a sum is asked of the
## database.  While functions are being fused, a query that can share a
## statement (C_xtx_c_sql_fusible) is not sent: it is put in `pending`, and the
## next function is evaluated there, inside of the call, until none is left.
## The innermost call then sends all that is pending as few statements
## (C_xtx_c_sql_fuse, c/src/fuse.c), and the functions go on, the last first.
xtx_fusing <- new.env(parent = emptyenv())
xtx_fusing$todo <- NULL # functions not started; NULL: nothing is being fused
xtx_fusing$pending <- list() # queries (environments) without a result
XTX_FUSE_DEPTH <- 50L # the most functions evaluated inside of each other

## The values of functions without arguments, their queries fused. Within
## another xtx_fuse(), they join its functions.
xtx_fuse <- function(funs) {
    F <- xtx_fusing
    n <- length(funs)
    if (n < 2L && is.null(F$todo)) {
        return(lapply(funs, function(f) f()))
    }
    if (is.null(F$todo)) {
        on.exit({
            F$todo <- NULL
            F$pending <- list()
        })
    }
    ## (an error passes only through the calls of its own function)
    cells <- lapply(funs, function(f) xtx_fuse_cell(f = f))
    F$todo <- c(cells, F$todo)
    while (!all(vapply(cells, function(cell) cell$done, NA))) {
        xtx_fuse_next()
    }
    for (cell in cells) {
        if (!is.null(cell$error)) {
            stop(cell$error)
        }
    }
    lapply(cells, function(cell) cell$value)
}

## A function to evaluate or a query to send, then its value or its error.
xtx_fuse_cell <- function(...) {
    list2env(list(..., done = FALSE, error = NULL, value = NULL), parent = emptyenv())
}

xtx_fuse_next <- function() {
    F <- xtx_fusing
    cell <- F$todo[[1L]]
    F$todo <- F$todo[-1L]
    tryCatch(cell$value <- cell$f(), error = function(e) cell$error <- e)
    cell$done <- TRUE
}

## The results of queries of a design that do not depend on each other.
xtx_queries <- function(D, sql) {
    F <- xtx_fusing
    if (is.null(F$todo)) {
        return(lapply(sql, function(q) xtx_query_now(D, q)))
    }
    share <- vapply(sql, function(q) .Call(C_xtx_c_sql_fusible, enc2utf8(q)), NA, USE.NAMES = FALSE)
    cells <- lapply(sql, function(q) xtx_fuse_cell(D = D, sql = q))
    F$pending <- c(F$pending, cells[share])
    for (cell in cells[!share]) {
        cell$value <- xtx_query_now(D, cell$sql)
        cell$done <- TRUE
    }
    while (!all(vapply(cells, function(cell) cell$done, NA))) {
        if (length(F$todo) && length(F$pending) < XTX_FUSE_DEPTH) xtx_fuse_next() else xtx_fuse_flush()
    }
    for (cell in cells) {
        if (!is.null(cell$error)) {
            stop(cell$error)
        }
    }
    lapply(cells, function(cell) cell$value)
}

## Send the pending queries, by connection.
xtx_fuse_flush <- function() {
    F <- xtx_fusing
    cells <- F$pending
    F$pending <- list()
    while (length(cells)) {
        con <- xtx_con(cells[[1L]]$D)
        same <- vapply(cells, function(cell) identical(xtx_con(cell$D), con), NA)
        xtx_fuse_send(cells[same])
        cells <- cells[!same]
    }
}

xtx_fuse_send <- function(cells) {
    alone <- function(cell) {
        tryCatch(cell$value <- xtx_query_now(cell$D, cell$sql), error = function(e) cell$error <- e)
        cell$done <- TRUE
    }
    if (length(cells) > 1L) {
        levels <- lapply(cells, function(cell) {
            vapply(cell$D$vars, function(v) length(v$levels), 1L, USE.NAMES = FALSE)
        })
        sql <- enc2utf8(vapply(cells, function(cell) cell$sql, ""))
        plan <- .Call(C_xtx_c_sql_fuse, sql, lapply(levels, as.integer))
        for (k in which(!is.na(plan[[1L]]))) {
            own <- which(vapply(plan[[2L]], function(r) !is.null(r) && r[[1L]] == k, NA))
            ## (if the shared statement fails, each runs alone and reports its own error)
            res <- tryCatch(xtx_query_now(cells[[own[1L]]]$D, plan[[1L]][k]), error = function(e) NULL)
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
