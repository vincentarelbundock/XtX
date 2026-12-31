## A design owns its validated storage from the first bind. Raw matrices
## have no design cache and are copied at every bind.
xtx_own_design <- function(X) {
    if (xtx_is_remote(X) || xtx_is_sub(X) || (inherits(X, "xtx_matrix") && xtx_is_comb(X))) {
        stop("Expected a plain local design or numeric matrix.")
    }
    if (!inherits(X, "xtx_matrix") || !is.environment(X$cache)) {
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
        ## Keep the layout and values without the formula environment,
        ## source data or validation cached by the original design.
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
