## Compile once from names alone. The returned binder can own different
## matrices or refer to DuckDB designs without revisiting the function.
xtx_compile_rows <- function(fun, designs = "X", coefficients = "b", fixed = character(), rows = character()) {
    code <- xtx_row_plan(fun, designs, coefficients, fixed, rows)
    fun <- NULL
    function(X, fixed = list(), by = NULL, then = NULL) {
        data <- xtx_row_data(X, fixed, code$design_names, by)
        xtx_bind_rows(code, data, then)
    }
}

xtx_prepare_rows <- function(fun, X, fixed = list(), coefficients = "b", rows = character(), by = NULL, then = NULL) {
    bind <- xtx_own_rows(X, fixed, by)
    bind(fun, coefficients, rows, then)
}

## Conversely, own the data once and bind several functions to it.
xtx_own_rows <- function(X, fixed = list(), by = NULL) {
    data <- xtx_row_data(X, fixed, by = by)
    X <- fixed <- by <- NULL
    function(fun, coefficients = "b", rows = character(), then = NULL) {
        code <- xtx_row_plan(fun, names(data$X), coefficients, names(data$fixed), rows)
        xtx_bind_rows(code, data, then)
    }
}

xtx_row_data <- function(X, fixed, designs = "X", by = NULL) {
    if (typeof(fixed) != "list" || is.object(fixed) || !is.null(dim(fixed)) ||
        (length(fixed) && (is.null(names(fixed)) || anyDuplicated(names(fixed)) || anyNA(names(fixed)) || any(!nzchar(names(fixed)))))) {
        stop("Fixed inputs must be a named list.")
    }
    if (!is.list(X) || is.object(X)) {
        if (length(designs) != 1L) stop("Supply a named list of designs.")
        X <- setNames(list(X), designs)
    }
    if (!length(X) || is.null(names(X)) || anyNA(names(X)) || any(!nzchar(names(X))) || anyDuplicated(names(X))) {
        stop("Supply a single design or a named list of designs.")
    }
    remote <- vapply(X, xtx_is_remote, NA)
    if (any(remote)) {
        if (!all(remote) || any(vapply(X, function(x) xtx_is_sub(x) || xtx_is_db(xtx_con(x)), NA))) {
            stop("Remote inputs require all designs to be DuckDB designs.")
        }
        if (!is.null(by)) {
            if (!xtx_recipe_names(by) || length(by) != 1L) stop("Use a single DuckDB column name for by.")
            by <- xtx_remote_cols(X[[1L]], by, "key", numeric = FALSE)$sql
        }
        return(list(X = X, fixed = fixed, remote = TRUE, by = by))
    }
    X <- lapply(X, xtx_own_design)
    sizes <- vapply(X, `[[`, 0, "n")
    n <- sizes[[1L]]
    if (any(sizes != n)) stop("All designs must have the same number of rows.")
    for (k in names(fixed)) xtx_recipe_column(fixed[[k]], n, k)
    if (!is.null(by)) {
        if (!is.atomic(by) || !is.null(dim(by)) || length(by) != n || anyNA(by)) {
            stop("Supply one nonmissing grouping key per row.")
        }
        keys <- sort(unique(unname(by)))
        by <- list(keys = keys, codes = match(by, keys) - 1L, widths = vapply(X, `[[`, 0, "p"))
    }
    list(X = lapply(X, `[[`, "design"), fixed = .Call(C_xtx_snapshot, fixed), remote = FALSE, n = n, by = by)
}

xtx_bind_rows <- function(code, data, then = NULL) {
    if (!setequal(names(data$X), code$design_names) || !setequal(names(data$fixed), code$fixed)) {
        stop("Supply the declared designs and fixed inputs by name.")
    }
    data$X <- data$X[code$design_names]
    data$fixed <- data$fixed[code$fixed]
    dynamic <- c(code$coefficients, code$rows)
    if (!is.null(then)) {
        if (is.null(data$by)) stop("Supply a grouping key for then.")
        then <- xtx_group_products(then, code)
    }
    labels <- names(if (is.null(then)) code$outputs else then$outputs)
    if (!is.null(data$by) && is.null(then) && "keys" %in% labels) stop("Grouped output reserves the name 'keys'.")
    if (!data$remote && !is.null(data$by)) {
        data$by$widths <- data$by$widths[code$design_names][-code$designs]
    }
    run <- if (data$remote) xtx_run_sql_rows else xtx_run_rows

    function(..., outputs = NULL) {
        values <- list(...)
        keys <- names(values)
        if (length(values) != length(dynamic) || anyDuplicated(keys) || !all(dynamic %in% keys)) {
            stop("Supply each dynamic input once by name: ", paste(dynamic, collapse = ", "), ".")
        }
        for (key in code$coefficients) {
            xtx_recipe_column(values[[key]], NULL, key)
            values[[key]] <- as.double(values[[key]])
        }
        if (!data$remote) for (k in code$rows) xtx_recipe_column(values[[k]], data$n, k)

        if (is.null(outputs)) outputs <- labels
        if (!xtx_recipe_names(outputs) || !length(outputs) || anyDuplicated(outputs) || !all(outputs %in% labels)) {
            stop("Select one or more distinct output names from ", paste(labels, collapse = ", "), ".")
        }
        inputs <- c(data$X, values[code$coefficients], data$fixed, values[code$rows], code$constants)
        designs <- inputs[-code$designs]
        columns <- inputs[-code$columns]
        if (is.null(then)) {
            ans <- run(code, designs, columns, code$outputs[outputs], data$by)
            if (!is.null(data$by)) outputs <- c("keys", outputs)
        } else {
            ## Compact the selected operands once for either backend.
            results <- then$results[, then$outputs[outputs], drop = FALSE]
            operands <- then$inputs[results[2:3, ] + 1L]
            selected <- unique(operands)
            pairs <- match(operands, selected) - 1L
            if (data$remote) {
                ans <- xtx_run_sql_rows(code, designs, columns, selected, data$by, pairs)
            } else {
                ans <- xtx_run_rows(code, designs, columns, selected, data$by, raw = TRUE)
                if (!is.null(ans)) {
                    results[2:3, ] <- pairs
                    outer <- then
                    outer$results <- results
                    ans <- xtx_run_rows(outer, ans, list())
                }
            }
        }
        if (is.null(ans)) {
            stop("Prepared evaluation failed: non-finite value, arithmetic domain error or unsupported product range.")
        }
        setNames(ans, outputs)
    }
}

xtx_recipe_column <- function(x, size, name) {
    if (is.object(x) || !(is.double(x) || is.integer(x) || is.logical(x)) ||
        (!is.null(size) && length(x) != size) || !is.null(dim(x))) {
        stop("Input '", name, "' must be a numeric vector", if (!is.null(size)) paste("of length", size), ".")
    }
}
