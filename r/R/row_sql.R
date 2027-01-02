## A direct reference must agree with the SQL generated from its name.
## Use only the freshly quoted identifier in the query.
xtx_sql_row_column <- function(x, D) {
    ref <- if (xtx_is_column(x)) unclass(x)
    name <- if (is.null(ref)) x else ref$label
    if (!xtx_recipe_names(name) || length(name) != 1L || !name %in% names(D$src$types) ||
        !D$src$types[[name]] %in% c("double", "integer", "logical")) return(NULL)
    sql <- xtx_sql_number(name)
    if (!is.null(ref) && !identical(ref$sql, sprintf("(%s)", sql))) return(NULL)
    sql
}

xtx_run_sql_rows <- function(code, designs, columns, by, then, sources) {
    D <- sources$designs[[1L]]
    owners <- lapply(Filter(xtx_is_column, sources$rows), function(x) unclass(x)$frame)
    frames <- c(sources$designs, owners)
    same <- function(x) inherits(x, "xtx_remote") && !xtx_is_sub(x) && is.null(x$scale) &&
        !xtx_is_db(xtx_con(x)) && identical(xtx_con(D), xtx_con(x)) &&
        identical(D$src$select, x$src$select) && identical(D$src$types, x$src$types)
    if (!all(vapply(frames, same, NA))) {
        stop("Expected unscaled DuckDB designs and columns from the same source.", call. = FALSE)
    }
    filters <- vapply(frames, function(x) x$filter, "")
    rows <- lapply(sources$rows, xtx_sql_row_column, D = D)
    if (any(vapply(rows, is.null, NA))) {
        stop("Use a numeric source column name or a simple column reference.", call. = FALSE)
    }
    records <- as.integer(code$results)
    use <- .Call(C_xtx_graph_dependencies, designs, columns, code$ops, records)
    widths <- integer(length(designs))
    widths[use$design] <- vapply(designs[use$design], function(x) x$p, 0L)
    if (any(widths[use$design] < 1L) || any(as.double(widths)^2 > the$table_cap)) {
        stop("Design width exceeds the SQL column selector budget.", call. = FALSE)
    }

    first <- length(code$design_names) + length(code$coefficients)
    last <- first + length(rows)
    inputs <- rep(list(character()), length(columns))
    for (i in seq_along(columns)) {
        slot <- -code$columns[[i]]
        x <- columns[[i]]
        if (slot > first && slot <= last) {
            if (use$input[i]) inputs[[i]] <- rows[[slot - first]]
        } else {
            if (is.object(x) || !(is.numeric(x) || is.logical(x)) || !length(x) ||
                !is.null(dim(x)) || (use$input[i] && any(!is.finite(x)))) {
                stop("Expected finite numeric coefficients and literals.", call. = FALSE)
            }
            if (use$input[i]) inputs[[i]] <- xtx_sql_double(x)
        }
    }

    src <- D$src
    src$select <- xtx_sql_text(D, "row_source", src$select, unique(filters))

    ## All frames constrain the sample above. Only live designs require
    ## factor lookup joins. Empty vectors preserve the original slot numbers.
    parts <- lapply(designs[use$design], function(x) unclass(xtx_p_columns(x, seq_len(x$p))))
    projections <- rep(list(character()), length(designs))
    projections[use$design] <- lapply(parts, `[[`, "sql")
    nodes <- lapply(parts, function(part) {
        nodes <- xtx_frame_nodes(part$frame)
        nodes[[length(nodes)]]
    })
    names(nodes) <- vapply(nodes, `[[`, "", "id")
    source <- xtx_root_render(src, nodes)$select
    results <- code$results
    pairs <- if (!is.null(then)) as.integer(then$results[2:3, ])
    query <- .Call(C_xtx_c_rows_sql, source, projections, inputs, code$ops, records, by, pairs)
    if (is.null(query)) stop("Unsupported row program for DuckDB.", call. = FALSE)
    ## From this point a failure belongs to this query. Never retry it.
    result <- xtx_query(D, query)
    keys <- NULL
    if (!is.null(then)) {
        widths <- c(1L, widths)[results[2L, ] + 2L]
        results <- then$results
    } else if (!is.null(by)) {
        keys <- result[[1L]]
        if (anyNA(keys)) stop("Missing grouping keys in DuckDB reduction.")
        result <- result[-1L]
    }
    xtx_row_results(result, results, widths, keys)
}
