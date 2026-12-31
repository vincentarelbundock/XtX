## R owns the operands and instructions of a prepared function.
## Dense snapshots carry a private validation marker, never a data pointer.
xtx_prepare_rows <- function(fun, X, fixed = list(), coefficients = "b", rows = character()) {
    bind <- xtx_own_rows(X, fixed)
    bind(fun, coefficients, rows)
}

## Only the snapshot owns the data. Several functions can be compiled
## against it without a new copy or a scan of the original variables.
xtx_own_rows <- function(X, fixed = list()) {
    if (typeof(fixed) != "list" || is.object(fixed) || !is.null(dim(fixed)) ||
        (length(fixed) && (is.null(names(fixed)) || anyDuplicated(names(fixed)) || anyNA(names(fixed)) || any(!nzchar(names(fixed)))))) {
        stop("Fixed inputs must be a named list.")
    }
    if (!is.list(X) || is.object(X)) X <- list(X = X)
    if (!length(X) || is.null(names(X)) || anyNA(names(X)) || any(!nzchar(names(X))) || anyDuplicated(names(X))) {
        stop("Supply a single design or a named list of designs.")
    }
    X <- lapply(X, xtx_own_design)
    sizes <- vapply(X, `[[`, 0, "n")
    n <- sizes[[1L]]
    if (any(sizes != n)) stop("All designs must have the same number of rows.")
    X <- lapply(X, `[[`, "design")
    for (k in names(fixed)) xtx_recipe_column(fixed[[k]], n, k)
    fixed <- .Call(C_xtx_snapshot, fixed)

    function(fun, coefficients = "b", rows = character()) {
        strings <- function(x) is.character(x) && !is.object(x) && is.null(dim(x)) && !anyNA(x)
        if (!is.null(coefficients) && !strings(coefficients)) stop("Declare coefficient names or NULL.")
        if (!strings(rows)) stop("Declare row inputs with a character vector of names.")
        dynamic <- c(coefficients, rows)
        if ("outputs" %in% dynamic) stop("The name 'outputs' is reserved for output selection.")
        plan <- xtx_recipe_function(fun, coefficients, c(names(fixed), rows), names(X))
        fun <- NULL  # Do not retain the author's environment.

        labels <- names(plan$outputs)

        function(..., outputs = NULL) {
            values <- list(...)
            keys <- names(values)
            if (length(values) != length(dynamic) || anyDuplicated(keys) || !all(dynamic %in% keys)) {
                stop("Supply each dynamic input once by name: ", paste(dynamic, collapse = ", "), ".")
            }
            for (i in seq_along(coefficients)) {
                key <- coefficients[[i]]
                xtx_recipe_column(values[[key]], NULL, key)
                values[[key]] <- as.double(values[[key]])
            }
            for (k in rows) xtx_recipe_column(values[[k]], n, k)

            if (is.null(outputs)) outputs <- labels
            if (!strings(outputs) || !length(outputs) || anyDuplicated(outputs) || !all(outputs %in% labels)) {
                stop("Select one or more distinct output names from ", paste(labels, collapse = ", "), ".")
            }
            selected <- plan$outputs[outputs]
            inputs <- c(X, values[coefficients], fixed, values[rows], plan$constants)
            ans <- xtx_run_rows(plan, inputs[-plan$designs], inputs[-plan$columns], selected)
            if (is.null(ans)) {
                stop("Prepared evaluation failed: non-finite value, arithmetic domain error or unsupported product range.")
            }
            setNames(ans, outputs)
        }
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
