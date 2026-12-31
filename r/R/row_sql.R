## Lower a prepared row program over a single DuckDB relation. Distinct
## formulas may share the relation without sharing their design IDs.
xtx_run_sql_rows <- function(code, designs, columns, selected = NULL, by = NULL, pairs = NULL) {
    results <- code$results
    if (!is.null(selected)) results <- results[, selected, drop = FALSE]
    D <- designs[[1L]]
    filters <- character()
    check_frame <- function(x) {
        if (!inherits(x, "xtx_remote") || xtx_is_sub(x) || !is.null(x$scale) ||
            xtx_is_db(xtx_con(x)) || !identical(xtx_con(D), xtx_con(x)) ||
            !identical(D$src$select, x$src$select)) {
            stop("Prepared rows require unscaled DuckDB designs and columns from the same source.")
        }
        filters <<- c(filters, x$filter)
    }
    for (x in designs) check_frame(x)
    widths <- vapply(designs, function(x) x$p, 0L)
    if (any(widths < 1L | as.double(widths)^2 > the$table_cap)) {
        stop("Design width exceeds the prepared SQL column selector budget.")
    }

    ## A remote column must be a direct reference created by design_column.
    ## Recreate its SQL from the checked name rather than interpolating text.
    first <- length(code$design_names) + length(code$coefficients)
    last <- first + length(code$fixed) + length(code$rows)
    inputs <- lapply(seq_along(columns), function(i) {
        slot <- -code$columns[[i]]
        value <- columns[[i]]
        if (slot <= first || slot > last) {
            xtx_recipe_column(value, NULL, "numeric input")
            if (!length(value) || any(!is.finite(value))) stop("Expected finite coefficients and literals.")
            return(xtx_sql_double(value))
        }
        ref <- if (xtx_is_column(value)) unclass(value)
        if (!is.null(ref)) {
            check_frame(ref$frame)
            value <- ref$label
        }
        if (!xtx_recipe_names(value) || length(value) != 1L) {
            stop("Use a numeric source column name or a simple design_column() for a remote row input.")
        }
        xtx_numeric_cols(D, xtx_remote_column(D, value, "row input"))
        sql <- xtx_sql_number(value)
        if (!is.null(ref) && !identical(ref$sql, sprintf("(%s)", sql))) {
            stop("Only simple design_column() references are supported for remote row inputs.")
        }
        sql
    })

    ## Compare membership per source row, including NULL predicates. Equal
    ## row counts do not establish that two formulas kept the same rows.
    filters <- unique(filters)
    filter <- filters[[1L]]
    if (length(filters) > 1L) {
        different <- sprintf("((%s) IS TRUE) <> ((%s) IS TRUE)", filter, filters[-1L])
        filter <- sprintf("CASE WHEN %s THEN error('Designs must use the same rows') ELSE (%s) END",
                          paste(different, collapse = " OR "), filter)
    }
    src <- D$src
    if (!identical(filter, "TRUE")) src$select <- xtx_sql_text(D, "rows", src$select, filter, "s.*", NULL, -1L)

    ## A separate projection per design keeps factor lookup joins local
    ## to that design while the source is still read only once.
    parts <- lapply(designs, function(x) unclass(xtx_p_columns(x, seq_len(x$p))))
    nodes <- lapply(parts, function(part) {
        nodes <- xtx_frame_nodes(part$frame)
        nodes[[length(nodes)]]
    })
    names(nodes) <- vapply(nodes, `[[`, "", "id")
    source <- xtx_root_render(src, nodes)$select
    query <- .Call(C_xtx_c_rows_sql, source, lapply(parts, `[[`, "sql"), inputs, code$ops,
                   as.integer(results), by, pairs)
    if (is.null(query)) stop("Unsupported prepared row program for DuckDB.")
    result <- xtx_query_now(D, query)
    grouped <- !is.null(by) && is.null(pairs)
    if (grouped) {
        keys <- result[[1L]]
        if (anyNA(keys)) stop("Missing grouping keys in prepared DuckDB reduction.")
        result <- result[-1L]
    }
    shape <- c(1L, unname(widths))
    nr <- shape[results[2L, ] + 2L]
    nc <- shape[results[3L, ] + 2L]
    if (!is.null(pairs)) {
        nc <- nr[pairs[c(FALSE, TRUE)] + 1L]
        nr <- nr[pairs[c(TRUE, FALSE)] + 1L]
    }
    ends <- cumsum(as.double(nr) * nc)
    if ((!grouped && nrow(result) != 1L) || ncol(result) != sum(nr * nc)) {
        stop("Unexpected DuckDB reduction dimensions.")
    }
    values <- as.double(unlist(result, use.names = FALSE))
    if (any(!is.finite(values))) stop("Non-finite result in prepared DuckDB reduction.")
    dim(values) <- c(nrow(result), ncol(result))
    z <- lapply(seq_along(ends), function(i) {
        j <- seq.int(ends[i] - nr[i] * nc[i] + 1, ends[i])
        v <- values[, j, drop = !grouped]
        if (!grouped && (!is.null(pairs) || results[3L, i] >= 0L)) dim(v) <- c(nr[i], nc[i])
        v
    })
    if (grouped) xtx_grouped_rows(z, keys, results, widths) else z
}
