## A single unnamed design takes its name from the compiled function.
## Named lists keep their names regardless of the order used at binding.
xtx_design_data <- function(X, designs, own) {
    if (inherits(X, "xtx_owned")) {
        if (own || !is.environment(X) || !environmentIsLocked(X) ||
            !exists(".rows", X, inherits = FALSE) || bindingIsActive(".rows", X) ||
            !bindingIsLocked(".rows", X)) stop("Expected a snapshot from design_own().")
        data <- X$.rows
        if (data$single && length(designs) == 1L && !identical(names(data$X), designs)) {
            names(data$X) <- names(data$widths) <- designs
        }
        return(data)
    }
    single <- !is.list(X) || is.object(X)
    if (single) {
        if (length(designs) != 1L) stop("Supply a named list of designs.")
        X <- setNames(list(X), designs)
    }
    if (!length(X) || is.null(names(X)) || anyNA(names(X)) || any(!nzchar(names(X))) || anyDuplicated(names(X))) {
        stop("Supply a single design or a named list of designs.")
    }
    remote <- vapply(X, xtx_is_remote, NA)
    if (any(remote)) {
        if (own) stop("design_own() requires local designs.")
        if (!all(remote) || any(vapply(X, function(x) xtx_is_sub(x) || xtx_is_db(xtx_con(x)), NA))) {
            stop("Remote inputs require all designs to be DuckDB designs.")
        }
        return(list(X = X, remote = TRUE))
    }
    X <- lapply(X, xtx_own_design, private = own)
    sizes <- vapply(X, `[[`, 0, "n")
    n <- sizes[[1L]]
    if (any(sizes != n)) stop("All designs must have the same number of rows.")
    list(X = lapply(X, `[[`, "design"), fixed = list(), remote = FALSE, n = n,
         widths = vapply(X, `[[`, 0, "p"), single = single)
}

## Structured designs track owned columns. Validation is lazy. Raw matrices
## have no design cache and are copied at every bind.
xtx_own_design <- function(X, private = FALSE) {
    if (xtx_is_remote(X) || xtx_is_sub(X) || (inherits(X, "xtx_matrix") && xtx_is_comb(X))) {
        stop("Expected a plain local design or numeric matrix.")
    }
    ## Explicit ownership isolates even the source design's private
    ## columns and cached scans. Never copy those again on a later bind.
    if (private && inherits(X, "xtx_matrix")) X$cache <- NULL
    if (!inherits(X, "xtx_matrix") || !is.environment(X$cache) ||
        !is.null(X$dense) || isTRUE(X$cache$borrowed)) {
        return(xtx_snapshot_design(X))
    }

    ## A modified copy can still share the cache. Compare the fields that
    ## determine the numbers. For unchanged fields identical() sees the
    ## same R objects and never visits their rows.
    cache <- X$cache
    source <- list(X$setup, X$vars, X$dense, X$n, X$path)
    owned <- cache$owned_rows
    if (!is.null(owned) && identical(source, owned$source, num.eq = FALSE)) {
        return(owned$value)
    }
    owned <- new.env(parent = emptyenv())
    owned$source <- source
    owned$value <- xtx_snapshot_design(X)
    lockEnvironment(owned, bindings = TRUE)
    cache$owned_rows <- owned
    owned$value
}

xtx_snapshot_design <- function(X) {
    if (inherits(X, "xtx_matrix") && !is.null(X$dense)) X <- X$dense
    if (inherits(X, "xtx_matrix")) {
        ## Share only the numerical payloads. Drop model-frame attributes
        ## and retain a separate cache for the bound layout. The native scan
        ## cache checks each column by pointer, including after replacement.
        cache <- X$cache
        prior <- cache$owned_vars
        known <- if (!isTRUE(cache$borrowed)) cache$struct_scan
        vars <- .Call(C_xtx_unwrap_vars, X$vars, prior, if (is.null(known)) list() else known)[[1L]]
        attributes(vars) <- list(names = names(vars))
        X <- structure(list(
            setup = .Call(C_xtx_snapshot, X$setup),
            vars = vars, n = X$n, path = X$path, cache = new.env(parent = emptyenv())
        ), class = "xtx_matrix")
        attr(X$setup, "xtx_shared") <- new.env(parent = emptyenv())
        X$cache$struct_scan <- known
        if (length(vars) && xtx_struct_ok(X)) {
            if (is.environment(cache) && !isTRUE(cache$borrowed) && is.null(cache$struct_scan)) {
                cache$struct_scan <- X$cache$struct_scan
            }
            X$vars <- X$cache$struct_scan[[3L]]
        } else {
            ## No regrouping is required for a single numeric block.
            X <- xtx_matrix_term(X)
            if (is.null(X)) stop("Unsupported structured design layout or product range.")
        }
    } else if (!is.matrix(X) || is.object(X) || !(is.numeric(X) || is.logical(X))) {
        stop("Expected a plain local design or numeric matrix.")
    }
    n <- nrow(X)
    p <- ncol(X)
    if (!n || !p) stop("The design must have at least one row and one column.")
    if (!inherits(X, "xtx_matrix")) X <- .Call(C_xtx_dense_snapshot, X)
    list(design = X, n = n, p = p)
}
