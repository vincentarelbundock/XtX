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

## A structured design owns its numeric vectors. A matrix term may still
## point to caller storage. Keep the individual ownership marks so a new
## design can detach just the columns it borrows.
xtx_column_cache <- function(vars, storage = NULL) {
    cache <- new.env(parent = emptyenv())
    ## The owner list must survive replacement of a source column in place.
    cache$owned_vars <- if (!is.null(storage)) storage[[2L]] else .subset(vars, seq_along(vars))
    cache
}

## Only cache properties of immutable inputs. A scaled view can borrow
## the caller's scale even if both of its parents own all their columns.
## Dense designs expose their backing matrix through as.matrix(). A
## copied or restored list must establish its own storage identity.
xtx_data_cache <- function(x) {
    x <- xtx_unsub(x)
    if (xtx_is_comb(x)) {
        if (!is.null(x$scale) || !is.null(x$scale2) ||
            is.null(xtx_data_cache(x$design)) ||
            (!is.null(x$design2) && is.null(xtx_data_cache(x$design2)))) return(NULL)
    } else if (is.null(x$vars) || !.Call(C_xtx_same_storage, x$vars, x$cache$owned_vars)) {
        return(NULL)
    }
    x$cache
}

## QR, operators and bound programs must retain the rows they saw at
## construction. A copy made here still has the original labels, terms and
## factor contrasts. A plain matrix has no ownership marks.
xtx_freeze <- function(x) {
    if (is.matrix(x)) return(.Call(C_xtx_unwrap_vars, list(x), NULL, TRUE)[[1L]][[1L]])
    if (xtx_is_sub(x)) {
        return(xtx_sub(xtx_freeze(xtx_sub_of(x)), .Call(C_xtx_snapshot, xtx_sub_cols(x))))
    }
    if (xtx_is_comb(x)) {
        first <- xtx_freeze(x$design)
        second <- if (!is.null(x$design2)) {
            if (.Call(C_xtx_same_storage, x$design, x$design2)) first else xtx_freeze(x$design2)
        }
        return(xtx_combine(first, .Call(C_xtx_snapshot, x$scale),
                           second, .Call(C_xtx_snapshot, x$scale2)))
    }
    if (!is.null(x$dense)) {
        x$dense <- xtx_freeze(x$dense)
        x$cache <- new.env(parent = emptyenv())
    } else {
        storage <- .Call(C_xtx_unwrap_vars, x$vars, x$cache$owned_vars, TRUE)
        x$vars <- storage[[1L]]
        if (is.null(xtx_data_cache(x))) x$cache <- xtx_column_cache(x$vars, storage)
    }
    x
}

## Bindings need only the checked numerical payload and its layout.
## Reuse the design's own scans and integer conversions across bindings.
## Explicit ownership also detaches from the source design's private data.
xtx_own_design <- function(X, private = FALSE) {
    if (xtx_is_remote(X) || xtx_is_sub(X) || (inherits(X, "xtx_matrix") && xtx_is_comb(X))) {
        stop("Expected a plain local design or numeric matrix.")
    }
    if (inherits(X, "xtx_matrix")) {
        if (private) X$cache <- NULL
        ## Give a borrowed single block directly to the dense snapshot.
        ## It copies and validates the matrix in one constructor.
        if (is.null(xtx_data_cache(X))) X <- X$dense %||% xtx_matrix_term(X) %||% X
    }
    if (inherits(X, "xtx_matrix")) {
        X <- xtx_freeze(X)
        if (length(X$vars) && xtx_struct_ok(X)) {
            scan <- X$cache$struct_scan
            vars <- .subset(scan[[3L]], seq_along(scan[[3L]]))
            cache <- xtx_column_cache(vars)
            cache$struct_ok <- cache$struct_sums <- TRUE
            cache$struct_scan <- list(cache$owned_vars, scan[[2L]], cache$owned_vars)
            X <- structure(list(setup = .Call(C_xtx_snapshot, X$setup), vars = vars,
                                n = X$n, path = X$path, cache = cache), class = "xtx_matrix")
            attr(X$setup, "xtx_shared") <- new.env(parent = emptyenv())
        } else {
            ## A single matrix may satisfy the wider dense product bounds.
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
