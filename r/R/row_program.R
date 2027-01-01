## A rows step names its input designs and columns, then the reductions
## in output order. Each four-integer record is one column of results.
xtx_row_code <- function(ids) {
    nd <- ids[1L]
    nc <- ids[2L]
    nr <- ids[3L]
    start <- 3L + nd + nc
    list(designs = ids[3L + seq_len(nd)], columns = ids[3L + nd + seq_len(nc)],
         results = matrix(ids[start + seq_len(4L * nr)], 4L),
         ops = ids[-seq_len(start + 4L * nr)])
}

xtx_primitive <- function(X, op, value, Y = NULL, by = NULL, scale_left = FALSE) {
    ## A matrix term needs no structured regrouping. Its values may be
    ## within dense product bounds even when structured scans decline.
    if (inherits(X, "xtx_matrix")) X <- xtx_matrix_term(X) %||% X
    if (inherits(Y, "xtx_matrix")) Y <- xtx_matrix_term(Y) %||% Y
    designs <- if (is.null(Y)) list(X) else list(X, Y)
    code <- the$plan$primitive[[op]]
    xtx_run_rows(code, designs, if (length(code$columns)) list(value) else list(), by = by, ordinary = TRUE, scale_left = scale_left)[[1L]]
}

## Selection happens once. An outer product names the grouped results
## it needs, in the same compact order for the local and SQL executors.
xtx_run_rows <- function(code, designs, columns, selected = NULL, by = NULL, then = NULL,
                         ordinary = FALSE, sources = NULL, scale_left = FALSE) {
    if (!is.null(then)) {
        results <- then$results[, selected, drop = FALSE]
        operands <- then$inputs[results[2:3, ] + 1L]
        selected <- unique(operands)
        results[2:3, ] <- match(operands, selected) - 1L
        then$results <- results
    }
    if (!is.null(selected)) code$results <- code$results[, selected, drop = FALSE]
    if (inherits(designs[[1L]], "xtx_remote")) {
        return(xtx_run_sql_rows(code, designs, columns, by, then, sources))
    }
    groups <- if (is.null(by)) 1L else NROW(by$keys)
    ## Only a recoded selection uses zero for an excluded row.
    control <- c(ordinary, isTRUE(by$omit_zero), scale_left)
    codes <- by$codes
    if (typeof(codes) == "externalptr") codes <- xtx_partition(codes)$codes
    z <- .Call(C_xtx_graph_tiles, designs, columns, code$ops, as.integer(code$results),
               design_threads(), codes, groups, control, code$layouts)
    if (is.null(z) || is.null(by) || ordinary) return(z)
    if (!is.null(then)) return(xtx_run_rows(then, z, list()))
    xtx_row_results(z, code$results, by$widths, by$keys)
}

## Grouped native outputs are matrices with one flattened result per row.
## DuckDB supplies the same columns together in a single data frame.
xtx_row_results <- function(z, results, widths, keys = NULL) {
    dims <- lapply(seq_len(ncol(results)), function(i) {
        axes <- results[2:3, i]
        unname(widths[axes[axes >= 0L] + 1L])
    })
    groups <- if (!is.null(keys)) NROW(keys)
    if (is.data.frame(z)) {
        ends <- cumsum(vapply(dims, prod, 0))
        if (nrow(z) != (groups %||% 1L) || ncol(z) != ends[length(ends)]) {
            stop("Unexpected DuckDB reduction dimensions.")
        }
        values <- as.double(unlist(z, use.names = FALSE))
        if (any(!is.finite(values))) stop("Non-finite result in DuckDB reduction.")
        dim(values) <- dim(z)
        z <- lapply(seq_along(ends), function(i) {
            j <- seq.int(to = ends[i], length.out = prod(dims[[i]]))
            values[, j, drop = FALSE]
        })
    }
    for (i in seq_along(z)) {
        shape <- c(groups, dims[[i]])
        dim(z[[i]]) <- if (length(shape) > 1L) shape
    }
    if (is.null(keys)) z else c(list(keys), z)
}
