#' Apply one number to each column
#'
#' `design_sweep(x, stats, op)` applies `x[, j] op stats[j]` to each column.
#' It operates on the columns of the expanded design, including any intercept,
#' indicator and interaction columns. Use zero for an additive shift or one
#' for a scale to leave a column unchanged.
#'
#' @param x A design, a numeric matrix or remote columns.
#' @param stats A numeric vector with one value per column in column order.
#'   Names are ignored. Values are never recycled.
#' @param op One of `"-"` (the default), `"+"`, `"*"` or `"/"`.
#' @return A dense matrix in memory, or lazy columns on the database.
#'   Remote arithmetic runs in the query that consumes the result.
#' @examples
#' D <- design_matrix(~ 0 + wt + hp, mtcars)
#' centered <- design_sweep(D, colMeans(D))
#' scaled <- design_sweep(centered, c(1, 100), "/")
#' crossprod(scaled)
#' @export
design_sweep <- function(x, stats, op = "-") {
    operations <- c("-", "+", "*", "/")
    if (!is.character(op) || length(op) != 1L || !op %in% operations) {
        stop("`op` must be one of '-', '+', '*' or '/'.", call. = FALSE)
    }
    if (!is.numeric(stats) || !is.null(dim(stats))) {
        stop("`stats` must be a numeric vector.", call. = FALSE)
    }
    term <- if (inherits(x, "xtx_matrix")) xtx_matrix_term(x)
    if (!is.null(term) && ncol(term)) {
        ## Borrow the values, but retain the formula's labels.
        labels <- dimnames(x)
        x <- term
    } else if (xtx_is_any_design(x)) {
        x <- xtx_design_columns(x)
    }
    if (!xtx_is_column(x) && !(is.matrix(x) && is.numeric(x))) {
        stop("`x` must be a design, numeric matrix or remote columns.", call. = FALSE)
    }
    p <- xtx_ncols(x)
    if (length(stats) != p) {
        stop(sprintf("`stats` must have one value per column (%d).", p), call. = FALSE)
    }
    if (!p) return(x)
    stats <- as.double(stats)
    if (is.double(x) && !is.object(x)) {
        out <- .Call(C_xtx_sweep, x, stats, match(op, operations), design_threads())
        if (is.null(term)) attributes(out) <- attributes(x) else dimnames(out) <- labels
        return(out)
    }
    fun <- get(op, envir = baseenv())
    if (xtx_is_column(x)) {
        constants <- vapply(stats, xtx_column_operand, "")
        return(fun(x, xtx_column(unclass(x)$frame, constants)))
    }
    ## Avoid allocating a second n by p matrix of repeated statistics.
    for (j in seq_len(p)) x[, j] <- fun(x[, j], stats[j])
    x
}
