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
#'   or [design_blocks()], or a DuckDB design. For several designs, use a
#'   named list with the same rows in the same order in each design.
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
#' value per row for fixed and changing row inputs. XtX takes a snapshot
#' of local designs and fixed inputs. For DuckDB, use numeric source
#' column names or simple column references and keep the source available.
#'
#' A local binding can share private design columns. It copies borrowed
#' values and fixed inputs. To reuse one snapshot across several functions,
#' call `design_own()` once and pass the result as `X` to each binding.
#' You can supply additional fixed inputs under new names and choose a
#' different `by` at each binding.
#' Each function must declare all supplied designs and fixed inputs.
#' Arithmetic and finite values are checked for the requested results.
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
    owner$.rows <- xtx_row_data(X, fixed, own = TRUE)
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
    ## A grouping carries its own views. With vector keys or no keys
    ## there can still be conflicting selections among the designs.
    if (!inherits(by, "xtx_groups") && (length(data$alignment) > 1L || length(data$alignment[[1L]]$view) > 1L)) {
        xtx_groups_aligned(NULL, data$n, data$alignment)
    }
    if (length(fixed)) {
        if (any(names(fixed) %in% names(data$fixed))) stop("Supply each fixed input only once.")
        for (k in names(fixed)) xtx_recipe_column(fixed[[k]], data$n, k)
        data$fixed <- c(data$fixed, .Call(C_xtx_snapshot, fixed))
    }
    if (!is.null(by)) data$by <- xtx_bind_groups(by, data)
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
    if (!data$remote) {
        if (!is.null(data$by)) data$by$widths <- data$by$widths[code$design_names][-code$designs]
        ## Keep the compiler's argument positions, but release local
        ## buffers absent from every result. A pure sum retains its
        ## row-count source. DuckDB needs all sources to align rows.
        if (length(data$X) > length(code$designs)) {
            data$X[!seq_along(data$X) %in% -code$designs] <- list(NULL)
        }
        if (length(data$fixed)) {
            fixed_slots <- length(data$X) + length(code$coefficients) + seq_along(data$fixed)
            data$fixed[!fixed_slots %in% -code$columns] <- list(NULL)
        }
    }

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
