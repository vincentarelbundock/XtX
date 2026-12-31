#' Prepare repeated calculations on design matrices
#'
#' Use `design_prepare()` to bind an ordinary function to one data set.
#' Use `design_compile()` to compile it once and bind it to several data sets.
#' XtX inspects the function body without running it.
#'
#' @param fun An ordinary R function with required arguments, simple assignments
#'   and a final named list of reductions. See Details.
#' @param designs Names of design arguments. The default is `"X"`.
#' @param coefficients Names of coefficient vectors, each used in a projection.
#'   Use `NULL` for a function without projections.
#' @param fixed In `design_compile()`, names of fixed row inputs. At binding or in
#'   `design_prepare()`, a named list of their values.
#' @param rows Names of row inputs supplied at each evaluation.
#' @param X A numeric matrix, an unscaled local design, or a DuckDB design.
#'   For several designs, use a named list with the same rows in each design.
#'   DuckDB designs must share a connection and source.
#' @param by One nonmissing grouping key per row, or a DuckDB column name.
#' @param then With `by`, an optional function returning named unweighted
#'   cross-products of grouped sums or scores. For example,
#'   `function(score) list(meat = crossprod(score))`.
#' @details
#' Declare each function argument once. For a single design in
#' `design_prepare()`, name the argument `X`. Use numeric vectors with one
#' value per row for fixed and changing row inputs. XtX takes a snapshot
#' of local designs and fixed inputs. For DuckDB, use numeric source
#' column names or simple column references and keep the source available.
#'
#' Form row vectors with `as.vector(X %*% b)` or `drop(X %*% b)`, arithmetic,
#' `<`, `exp`, `log`, `expm1`, `log1p`, `sqrt`, `abs`, `pmax` or `plogis`.
#' Return reductions such as `sum(u)`, `crossprod(X, u)`, `crossprod(X)`
#' or `crossprod(X, Z * w)`. Keep helper calls, branches, loops and solves
#' in the caller. Captured data and source strings are unsupported.
#' @return
#' `design_compile()` returns a function called as
#' `bind(X, fixed = list(), by = NULL, then = NULL)`. Both `bind()` and
#' `design_prepare()` return an evaluator. Call it with all coefficient
#' and changing row vectors by name. Pass `outputs` to select final results
#' by name in the requested order.
#'
#' The evaluator returns a named list of numbers, vectors and matrices.
#' A single score is a vector. With `by` alone, `keys` comes first and the
#' first dimension of each result indexes groups.
#' @examples
#' objective <- function(X, b, y) {
#'     e <- as.vector(X %*% b) - y
#'     list(loss = sum(e * e / 2), score = crossprod(X, e))
#' }
#' X <- diag(2)
#' data <- list(y = c(1, 3))
#' step <- design_prepare(objective, X, fixed = data)
#' step(b = c(0, 0))
#' bind <- design_compile(objective, fixed = "y")
#' other <- bind(X, fixed = data)
#' other(b = c(1, 1), outputs = "loss")
#' @export
design_compile <- function(fun, designs = "X", coefficients = "b", fixed = character(), rows = character()) {
    code <- xtx_row_plan(fun, designs, coefficients, fixed, rows)
    fun <- NULL
    function(X, fixed = list(), by = NULL, then = NULL) {
        data <- xtx_row_data(X, fixed, code$design_names, by)
        xtx_bind_rows(code, data, then)
    }
}

#' @rdname design_compile
#' @export
design_prepare <- function(fun, X, fixed = list(), coefficients = "b", rows = character(), by = NULL, then = NULL) {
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
    positions <- if (is.null(then)) code$outputs else then$outputs
    labels <- names(positions)
    aliases <- anyDuplicated(positions) > 0L
    if (!is.null(data$by) && is.null(then) && "keys" %in% labels) stop("Grouped output reserves the name 'keys'.")
    if (!data$remote && !is.null(data$by)) {
        data$by$widths <- data$by$widths[code$design_names][-code$designs]
    }

    step <- function(..., outputs = NULL) {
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

        outputs <- xtx_output_names(outputs, labels)
        inputs <- c(data$X, values[code$coefficients], data$fixed, values[code$rows], code$constants)
        selected <- positions[outputs]
        slots <- if (aliases) unique(selected) else selected
        ans <- xtx_run_rows(code, inputs[-code$designs], inputs[-code$columns], slots, data$by, then)
        if (is.null(ans)) {
            stop("Prepared evaluation failed: non-finite value, arithmetic domain error or unsupported product range.")
        }
        if (!is.null(data$by) && is.null(then)) {
            outputs <- c("keys", outputs)
            selected <- c(0L, selected)
            slots <- c(0L, slots)
        }
        if (aliases) ans <- ans[match(selected, slots)]
        setNames(ans, outputs)
    }
    ## Store only the execution description. Inspection never needs the data,
    ## including pending database layouts or call-time arguments.
    results <- if (is.null(then)) code$results else then$results
    reductions <- ifelse(results[2L, positions] < 0L, "sum",
                         ifelse(results[3L, positions] < 0L, "transpose", "crossprod"))
    attr(step, "xtx_program") <- list(
        backend = if (data$remote) "duckdb" else "memory",
        grouped = !is.null(data$by), stages = if (is.null(then)) 1L else 2L,
        outputs = labels, reductions = setNames(reductions, labels)
    )
    step
}

xtx_output_names <- function(outputs, labels) {
    if (is.null(outputs)) return(labels)
    if (!xtx_recipe_names(outputs) || !length(outputs) || anyDuplicated(outputs) || !all(outputs %in% labels)) {
        stop("Select one or more distinct output names from ", paste(labels, collapse = ", "), ".")
    }
    outputs
}

xtx_recipe_column <- function(x, size, name) {
    if (is.object(x) || !(is.double(x) || is.integer(x) || is.logical(x)) ||
        (!is.null(size) && length(x) != size) || !is.null(dim(x))) {
        stop("Input '", name, "' must be a numeric vector", if (!is.null(size)) paste("of length", size), ".")
    }
}
