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
    if (!is.character(op) || length(op) != 1L || !op %in% c("-", "+", "*", "/")) {
        stop("`op` must be one of '-', '+', '*' or '/'.", call. = FALSE)
    }
    if (!is.numeric(stats) || !is.null(dim(stats))) {
        stop("`stats` must be a numeric vector.", call. = FALSE)
    }
    term <- if (inherits(x, "xtx_matrix")) xtx_matrix_term(x)
    if (!is.null(term) && ncol(term)) {
        ## The term already has the right numbers. Work on a plain copy,
        ## without attaching the formula's row labels to every column.
        design_threads()
        labels <- dimnames(x)
        x <- term
        attributes(x) <- list(dim = dim(x))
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
    fun <- get(op, envir = baseenv())
    stats <- as.double(stats)
    if (xtx_is_column(x)) {
        constants <- vapply(stats, xtx_column_operand, "")
        return(fun(x, xtx_column(unclass(x)$frame, constants)))
    }
    ## Avoid allocating a second n by p matrix of repeated statistics.
    for (j in seq_len(p)) x[, j] <- fun(x[, j], stats[j])
    if (!is.null(term)) dimnames(x) <- labels
    x
}
