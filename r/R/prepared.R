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
#'   `design_prepare()` or `design_own()`, a named list of their values.
#' @param rows Names of row inputs supplied at each evaluation.
#' @param X A numeric matrix, an unscaled local design from [design_matrix()]
#'   or [design_blocks()], or a DuckDB design. Convert a local column subset
#'   to a matrix with `as.matrix(X[, j])` before binding. For several designs,
#'   use a named list with the same rows in the same order in each design.
#'   DuckDB designs must share a connection and source. Use only local inputs
#'   in `design_own()`. A binding or `design_prepare()` also accepts its result.
#' @param by One nonmissing grouping key per row, an unweighted local
#'   [design_groups()] result, or a DuckDB column name.
#' @param then With `by`, an optional function returning named unweighted
#'   cross-products of grouped sums or scores. For example,
#'   `function(score) list(meat = crossprod(score))`.
#' @details
#' Declare each function argument once. For a single design in
#' `design_prepare()`, name the argument `X`. Use numeric vectors with one
#' value per row for fixed and changing row inputs. For DuckDB, use numeric
#' source column names or simple column references and keep the source available.
#'
#' A local binding takes a snapshot of the designs and fixed inputs needed
#' by any result. It can share private design columns and copies borrowed
#' values. To reuse a snapshot across functions, call `design_own()` once
#' and pass the result as `X` to each binding.
#' You can supply additional fixed inputs under new names and choose a
#' different `by` at each binding.
#' Each function must declare all supplied designs and fixed inputs.
#'
#' Binding checks the dimensions and row alignment of all local designs.
#' For each design used by any result, it also checks that values are finite
#' and within the supported range. `design_own()` checks all designs.
#' At evaluation, `outputs` determines which row inputs and arithmetic XtX
#' checks for finite values.
#'
#' Form row vectors with `as.vector(X %*% b)` or `drop(X %*% b)`, arithmetic,
#' `<`, `exp`, `log`, `expm1`, `log1p`, `sqrt`, `abs`, `pmax` or `plogis`.
#' Return reductions such as `sum(u)`, `crossprod(X, u)`, `crossprod(X)`
#' or `crossprod(X, Z * w)`. Keep helper calls, branches, loops and solves
#' in the caller. Captured data and source strings are unsupported.
#' @return
#' `design_own()` returns a reusable snapshot of local designs and fixed
#' inputs. It is independent of later changes to the original data.
#'
#' `design_compile()` returns a function called as
#' `bind(X, fixed = list(), by = NULL, then = NULL)`. Both `bind()` and
#' `design_prepare()` return an evaluator. Call it with all coefficient
#' and changing row vectors by name. Pass `outputs` to select final results
#' by name in the requested order.
#'
#' The evaluator returns a named list of numbers, vectors and matrices.
#' A single score is a vector. With `by` alone, `keys` comes first and the
#' first dimension of each result indexes groups. A local grouping keeps
#' the order of its levels, including empty groups. Its `keys` are a vector
#' for one key or a data frame for several. The evaluator retains the
#' group codes and level order at binding. Independent inputs align by
#' position. When selecting rows, use the same selection for grouping and
#' binding, or supply keys by position.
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
#' owned <- design_own(X, fixed = data)
#' other <- bind(owned)
#' other(b = c(1, 1), outputs = "loss")
#' g <- design_groups(X, c(1L, 1L))
#' score <- function(X, u) list(s = crossprod(X, u))
#' meat <- function(s) list(V = crossprod(s))
#' clustered <- design_prepare(score, X, coefficients = NULL, rows = "u",
#'                             by = g, then = meat)
#' clustered(u = c(2, -1))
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
    data <- xtx_row_data(X, fixed, by = by)
    code <- xtx_row_plan(fun, names(data$X), coefficients, names(data$fixed), rows)
    xtx_bind_rows(code, data, then)
}

#' @rdname design_compile
#' @export
design_own <- function(X, fixed = list()) {
    owner <- new.env(parent = emptyenv())
    owner$.rows <- xtx_snapshot_rows(xtx_row_data(X, fixed, own = TRUE))
    if (any(names(owner$.rows$fixed) %in% names(owner$.rows$X))) {
        stop("Designs and fixed inputs must have distinct names.")
    }
    class(owner) <- "xtx_owned"
    lockEnvironment(owner, bindings = TRUE)
    owner
}

xtx_row_data <- function(X, fixed, designs = "X", by = NULL, own = FALSE) {
    if (typeof(fixed) != "list" || is.object(fixed) || !is.null(dim(fixed)) ||
        (length(fixed) && (is.null(names(fixed)) || anyDuplicated(names(fixed)) || anyNA(names(fixed)) || any(!nzchar(names(fixed)))))) {
        stop("Fixed inputs must be a named list.")
    }
    data <- xtx_design_data(X, designs, own)
    if (data$remote) {
        if (!is.null(by)) {
            if (!xtx_recipe_names(by) || length(by) != 1L) stop("Use a single DuckDB column name for by.")
            by <- xtx_remote_cols(data$X[[1L]], by, "key", numeric = FALSE)$sql
        }
        return(list(X = data$X, fixed = fixed, remote = TRUE, by = by))
    }
    if (length(fixed)) {
        if (any(names(fixed) %in% names(data$fixed))) stop("Supply each fixed input only once.")
        data$extra <- names(fixed)
        data$fixed <- c(data$fixed, fixed)
    }
    data$by <- by
    data
}

## Bind the union of inputs reachable from all selectable results. A
## second stage may consume only some first-stage tables. Use the same
## instruction walk as evaluation, with the original argument offsets.
xtx_live_inputs <- function(code, then) {
    records <- code$results
    if (!is.null(then)) records <- records[, then$inputs, drop = FALSE]
    use <- .Call(C_xtx_graph_dependencies, as.list(code$designs), as.list(code$columns),
                 code$ops, as.integer(records))
    fixed <- length(code$design_names) + length(code$coefficients) + seq_along(code$fixed)
    c(code$design_names[-code$designs[use$design]], code$fixed[fixed %in% -code$columns[use$input]])
}

## design_own() has no program yet, so every slot is live. Existing
## snapshots already carry rows, widths and checked storage handles.
xtx_snapshot_rows <- function(data, code = NULL, then = NULL) {
    live <- if (is.null(code)) c(names(data$X), names(data$fixed)) else xtx_live_inputs(code, then)
    active <- names(data$X) %in% live
    if (is.null(data$n)) {
        data$alignment <- lapply(data$X, xtx_row_alignment)
        X <- Map(xtx_own_design, data$X, active)
        sizes <- vapply(X, `[[`, 0, "n")
        data$n <- sizes[[1L]]
        if (any(sizes != data$n)) stop("All designs must have the same number of rows.")
        data$widths <- vapply(X, `[[`, 0, "p")
        data$X <- lapply(X, `[[`, "design")
    }
    ## Even dormant slots must agree with the selected rows.
    if (!inherits(data$by, "xtx_groups") && (length(data$alignment) > 1L || length(data$alignment[[1L]]$view) > 1L)) {
        xtx_groups_aligned(NULL, data$n, data$alignment)
    }
    if (length(data$extra)) {
        for (k in data$extra) xtx_recipe_column(data$fixed[[k]], data$n, k)
        keep <- intersect(data$extra, live)
        if (length(keep)) data$fixed[keep] <- .Call(C_xtx_snapshot, data$fixed[keep])
        data$extra <- NULL
    }
    if (is.null(code)) return(data)
    if (!is.null(data$by)) {
        data$by <- xtx_bind_groups(data$by, data)
        data$by$widths <- data$widths[code$design_names][-code$designs]
    }
    ## Only slots in the compiled program need a width. Even a pure sum
    ## has a shape-only slot for the number of rows.
    if (any(!active)) {
        data$X[!active] <- list(NULL)
        for (k in intersect(names(data$X)[!active], code$design_names[-code$designs])) {
            data$X[[k]] <- as.integer(c(data$n, data$widths[[k]]))
        }
    }
    if (length(data$fixed)) data$fixed[!names(data$fixed) %in% live] <- list(NULL)
    data$widths <- data$alignment <- NULL
    data
}

## Bind the public order and the corresponding one-based codes together.
## A trusted membership frame contains no reference to the input design.
## Snapshot borrowed and restored codes after checking them.
xtx_bind_groups <- function(by, data) {
    if (inherits(by, "xtx_groups")) {
        if (inherits(by$design, "xtx_remote")) stop("Supply a local grouping for local designs.")
        if (!is.null(by$weights)) stop("Supply an unweighted grouping and include weights in the function.")
        owner <- xtx_groups_check(by, "by")
        xtx_groups_aligned(by, data$n, data$alignment)
        levels <- .Call(C_xtx_unwrap_vars, by$levels, NULL, TRUE)[[1L]]
        keys <- if (ncol(levels) == 1L) levels[[1L]] else levels
        codes <- owner %||% .Call(C_xtx_snapshot, xtx_membership(by, native = TRUE))
    } else {
        if (!is.atomic(by) || !is.null(dim(by)) || length(by) != data$n || anyNA(by)) {
            stop("Supply one nonmissing grouping key per row or a grouping from design_groups().")
        }
        part <- xtx_vector_codes(unname(by))
        keys <- part$levels
        codes <- .Call(C_xtx_snapshot, part$codes)
    }
    list(keys = keys, codes = codes, widths = data$widths)
}

xtx_bind_rows <- function(code, data, then = NULL) {
    if (!setequal(names(data$X), code$design_names) || !setequal(names(data$fixed), code$fixed)) {
        stop("Supply the declared designs and fixed inputs by name.")
    }
    dynamic <- c(code$coefficients, code$rows)
    if (!is.null(then)) {
        if (is.null(data$by)) stop("Supply a grouping key for then.")
        then <- xtx_group_products(then, code)
    }
    positions <- if (is.null(then)) code$outputs else then$outputs
    labels <- names(positions)
    aliases <- anyDuplicated(positions) > 0L
    if (!is.null(data$by) && is.null(then) && "keys" %in% labels) stop("Grouped output reserves the name 'keys'.")
    ## DuckDB uses all sources to check alignment and render filters.
    if (!data$remote) data <- xtx_snapshot_rows(data, code, then)
    data$X <- data$X[code$design_names]
    data$fixed <- data$fixed[code$fixed]

    step <- function(..., outputs = NULL) {
        values <- list(...)
        keys <- names(values)
        if (length(values) != length(dynamic) || anyDuplicated(keys) || !all(dynamic %in% keys)) {
            stop("Supply each dynamic input once by name: ", paste(dynamic, collapse = ", "), ".")
        }
        ## Both real and integer inputs are native operands. Check the contract
        ## for every argument, but read values only for selected reductions.
        for (key in code$coefficients) xtx_recipe_column(values[[key]], NULL, key)
        if (!data$remote) for (k in code$rows) xtx_recipe_column(values[[k]], data$n, k)

        outputs <- xtx_output_names(outputs, labels)
        inputs <- c(data$X, values[code$coefficients], data$fixed, values[code$rows], code$constants)
        selected <- positions[outputs]
        slots <- if (aliases) unique(selected) else selected
        ans <- xtx_run_rows(code, inputs[-code$designs], inputs[-code$columns], slots, data$by, then,
                            sources = list(designs = data$X, rows = c(data$fixed, values[code$rows])))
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
