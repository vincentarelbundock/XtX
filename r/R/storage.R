## Structured designs track owned columns. Validation is lazy. Raw matrices
## have no design cache and are copied at every bind.
xtx_own_design <- function(X) {
    if (xtx_is_remote(X) || xtx_is_sub(X) || (inherits(X, "xtx_matrix") && xtx_is_comb(X))) {
        stop("Expected a plain local design or numeric matrix.")
    }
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
