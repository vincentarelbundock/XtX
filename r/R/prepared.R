## Compile once from names alone. The returned binder can own different
## matrices or refer to DuckDB designs without revisiting the function.
xtx_compile_rows <- function(fun, designs = "X", coefficients = "b", fixed = character(), rows = character()) {
    code <- xtx_row_plan(fun, designs, coefficients, fixed, rows)
    fun <- NULL
    function(X, fixed = list()) {
        data <- xtx_row_data(X, fixed, code$design_names)
        xtx_bind_rows(code, data)
    }
}

xtx_prepare_rows <- function(fun, X, fixed = list(), coefficients = "b", rows = character()) {
    bind <- xtx_own_rows(X, fixed)
    bind(fun, coefficients, rows)
}

## Conversely, own the data once and bind several functions to it.
xtx_own_rows <- function(X, fixed = list()) {
    data <- xtx_row_data(X, fixed)
    X <- fixed <- NULL
    function(fun, coefficients = "b", rows = character()) {
        code <- xtx_row_plan(fun, names(data$X), coefficients, names(data$fixed), rows)
        xtx_bind_rows(code, data)
    }
}

xtx_row_data <- function(X, fixed, designs = "X") {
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
        return(list(X = X, fixed = fixed, remote = TRUE))
    }
    X <- lapply(X, xtx_own_design)
    sizes <- vapply(X, `[[`, 0, "n")
    n <- sizes[[1L]]
    if (any(sizes != n)) stop("All designs must have the same number of rows.")
    for (k in names(fixed)) xtx_recipe_column(fixed[[k]], n, k)
    list(X = lapply(X, `[[`, "design"), fixed = .Call(C_xtx_snapshot, fixed), remote = FALSE, n = n)
}

xtx_bind_rows <- function(code, data) {
    if (!setequal(names(data$X), code$design_names) || !setequal(names(data$fixed), code$fixed)) {
        stop("Supply the declared designs and fixed inputs by name.")
    }
    data$X <- data$X[code$design_names]
    data$fixed <- data$fixed[code$fixed]
    dynamic <- c(code$coefficients, code$rows)
    labels <- names(code$outputs)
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
        selected <- code$outputs[outputs]
        inputs <- c(data$X, values[code$coefficients], data$fixed, values[code$rows], code$constants)
        ans <- run(code, inputs[-code$designs], inputs[-code$columns], selected)
        if (is.null(ans)) {
            stop("Prepared evaluation failed: non-finite value, arithmetic domain error or unsupported product range.")
        }
        setNames(ans, outputs)
    }
}

xtx_own_design <- function(X) {
    if (xtx_is_remote(X) || xtx_is_sub(X) || (inherits(X, "xtx_matrix") && xtx_is_comb(X))) {
        stop("Expected a plain local design or numeric matrix.")
    }
    if (inherits(X, "xtx_matrix") && !is.null(X$dense)) X <- X$dense
    if (inherits(X, "xtx_matrix")) {
        ## Retain the layout and values, without the formula environment,
        ## source data or a validation cached by the original design.
        X <- structure(list(
            setup = .Call(C_xtx_snapshot, X$setup),
            vars = .Call(C_xtx_snapshot, X$vars),
            n = X$n, path = X$path, cache = new.env(parent = emptyenv())
        ), class = "xtx_matrix")
        attr(X$setup, "xtx_shared") <- new.env(parent = emptyenv())
        if (!length(X$vars) || !xtx_struct_ok(X)) stop("Unsupported structured design layout or product range.")
    } else if (!is.matrix(X) || is.object(X) || !(is.numeric(X) || is.logical(X))) {
        stop("Expected a plain local design or numeric matrix.")
    }
    n <- nrow(X)
    p <- ncol(X)
    if (!n || !p) stop("The design must have at least one row and one column.")
    if (!inherits(X, "xtx_matrix")) X <- .Call(C_xtx_dense_snapshot, X)
    list(design = X, n = n, p = p)
}

xtx_recipe_column <- function(x, size, name) {
    if (is.object(x) || !(is.double(x) || is.integer(x) || is.logical(x)) ||
        (!is.null(size) && length(x) != size) || !is.null(dim(x))) {
        stop("Input '", name, "' must be a numeric vector", if (!is.null(size)) paste("of length", size), ".")
    }
}
