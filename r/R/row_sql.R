## Blocks can decline before sending SQL. Never resolve a pending layout
## to decide whether an ordinary block is eligible.
xtx_sql_row_design <- function(x, block = TRUE) {
    inherits(x, "xtx_remote") && !xtx_is_sub(x) &&
        (!block || (xtx_remote_ready(x) && !length(x$nodes))) &&
        is.null(x$scale) && !xtx_is_db(xtx_con(x))
}

## A direct reference must agree with the SQL generated from its name.
## Use only the freshly quoted identifier in the query.
xtx_sql_row_column <- function(x, D = NULL) {
    ref <- if (xtx_is_column(x)) unclass(x)
    if (is.null(D)) {
        D <- ref$frame
        if (!xtx_sql_row_design(D)) return(NULL)
    }
    name <- if (is.null(ref)) x else ref$label
    if (!xtx_recipe_names(name) || length(name) != 1L || !name %in% names(D$src$types) ||
        !D$src$types[[name]] %in% c("double", "integer", "logical")) return(NULL)
    sql <- xtx_sql_number(name)
    if (!is.null(ref) && !identical(ref$sql, sprintf("(%s)", sql))) return(NULL)
    sql
}

xtx_run_sql_rows <- function(code, designs, columns, by, then, block) {
    decline <- function(message) {
        if (!block) stop(message, call. = FALSE)
        NULL
    }
    D <- designs[[1L]]
    frames <- c(designs, lapply(Filter(xtx_is_column, columns), function(x) unclass(x)$frame))
    same <- function(x) xtx_sql_row_design(x, block) && identical(xtx_con(D), xtx_con(x)) &&
        identical(D$src$select, x$src$select)
    if (!all(vapply(frames, same, NA))) {
        return(decline("Expected unscaled DuckDB designs and columns from the same source."))
    }
    filters <- vapply(frames, `[[`, "", "filter")
    widths <- vapply(designs, function(x) x$p, 0L)
    if (any(widths < 1L | as.double(widths)^2 > the$table_cap)) {
        return(decline("Design width exceeds the SQL column selector budget."))
    }

    first <- length(code$design_names) + length(code$coefficients)
    last <- first + length(code$fixed) + length(code$rows)
    inputs <- vector("list", length(columns))
    for (i in seq_along(columns)) {
        slot <- -code$columns[[i]]
        x <- columns[[i]]
        column <- if (block) xtx_is_column(x) else slot > first && slot <= last
        if (column) {
            sql <- xtx_sql_row_column(x, D)
            if (is.null(sql)) return(decline("Use a numeric source column name or a simple design_column() reference."))
            inputs[[i]] <- sql
        } else {
            if (is.object(x) || !(is.numeric(x) || is.logical(x)) || !length(x) ||
                (!is.null(dim(x)) && !(block && is.matrix(x) && ncol(x) == 1L)) || any(!is.finite(x))) {
                return(decline("Expected finite numeric coefficients and literals."))
            }
            inputs[[i]] <- xtx_sql_double(x)
        }
    }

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
    results <- code$results
    pairs <- if (!is.null(then)) as.integer(then$results[2:3, ])
    query <- .Call(C_xtx_c_rows_sql, source, lapply(parts, `[[`, "sql"), inputs, code$ops,
                   as.integer(results), by, pairs)
    if (is.null(query)) return(decline("Unsupported row program for DuckDB."))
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
