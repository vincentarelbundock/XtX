## A single unnamed design takes its name from the compiled function.
## Named lists keep their names regardless of the order used at binding.
xtx_design_data <- function(X, designs, own) {
    if (inherits(X, "xtx_owned")) {
        if (own || !is.environment(X) || !environmentIsLocked(X) ||
            !exists(".rows", X, inherits = FALSE) || bindingIsActive(".rows", X) ||
            !bindingIsLocked(".rows", X)) stop("Expected a snapshot from design_own().")
        data <- X$.rows
        if (data$single && length(designs) == 1L && !identical(names(data$X), designs)) {
            names(data$X) <- names(data$widths) <- names(data$alignment) <- designs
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
    ## Wait for both stages of the program before taking local snapshots.
    list(X = X, fixed = list(), remote = FALSE, single = single)
}

## The native handle keeps the data frame and its columns out of the
## public list. Only trusted readers use xtx_vars(). User expressions and
## field access see a copy. Replacing the field with an ordinary list
## makes it borrowed and immediately disables the former cache.
xtx_vars <- function(x) .Call(C_xtx_frame_vars, .subset2(x, "vars"))

xtx_layout <- function(x) .Call(C_xtx_layout, .subset2(x, "setup"))

xtx_layout_owner <- function(setup) {
    attr(setup, "xtx_shared") <- new.env(parent = emptyenv())
    .Call(C_xtx_seal_layout, setup)
}

xtx_private_layout <- function(x) {
    setup <- .subset2(x, "setup")
    if (typeof(setup) == "externalptr") setup else xtx_layout_owner(.Call(C_xtx_snapshot, setup))
}

xtx_frame_owner <- function(x) {
    ptr <- .subset2(x, "vars")
    if (typeof(ptr) == "externalptr") ptr
}

xtx_copy_column <- function(v) .Call(C_xtx_unwrap_vars, list(v), NULL, TRUE)[[1L]][[1L]]

## A class method can keep or mutate its arguments by reference.
xtx_method_input <- function(v) if (is.object(v)) xtx_copy_column(v) else v

#' @export
`$.xtx_matrix` <- function(x, name) {
    value <- .subset2(x, name, exact = FALSE)
    if (typeof(value) == "externalptr") .Call(C_xtx_public_vars, value) else value
}

#' @export
`[[.xtx_matrix` <- function(x, i, ..., exact = TRUE) {
    if (length(i) > 1L) return(x[[i[[1L]], exact = exact]][[i[-1L], exact = exact]])
    value <- .subset2(x, i, ..., exact = exact)
    if (typeof(value) == "externalptr") .Call(C_xtx_public_vars, value) else value
}

## A newly gathered frame owns all columns. A model frame at construction
## may still borrow a matrix, marked in storage by xtx_unwrap_vars().
xtx_store_vars <- function(x, vars, storage = NULL, prior = NULL) {
    marks <- if (isTRUE(storage[[3L]])) storage[[2L]]
    owner <- .Call(C_xtx_seal_vars, vars, marks, prior)
    x$vars <- owner
    x$cache <- new.env(parent = emptyenv())
    x$cache$owner <- owner
    x$cache$layout <- .subset2(x, "setup")
    if (is.null(x$alignment)) x$alignment <- xtx_row_source()
    x
}

## A design and its grouping can be serialized separately before either
## participates in a product. Give each source and selection a value at
## construction. tempfile() supplies a session label without creating a
## file or touching R's RNG. The PID distinguishes forks of one session.
xtx_row_token <- function() {
    if (is.null(the$row_session)) {
        the$row_session <- paste(basename(tempdir()), basename(tempfile("xtx")), sep = "-")
        the$row_sequence <- 0
    }
    the$row_sequence <- the$row_sequence + 1
    sprintf("%s-%d-%.0f", the$row_session, Sys.getpid(), the$row_sequence)
}

xtx_row_source <- function() {
    id <- xtx_row_token()
    list(source = id, view = id)
}

## Row identity detects incompatible selections. It confers no authority
## to reuse validation or assume two inputs share a numerical buffer.
xtx_row_alignment <- function(x) {
    if (!inherits(x, "xtx_matrix")) return(NULL)
    if (xtx_is_comb(x)) x <- x$design
    a <- x$alignment
    if (!is.character(a$source) || !is.character(a$view) ||
        !length(a$source) || length(a$source) != length(a$view))
        stop("Missing row identity. Rebuild the design with design_matrix().", call. = FALSE)
    a
}

## One pair per contributing view, regardless of column or row count.
## Distinct selections of one source must remain distinct after a gather.
xtx_row_views <- function(alignments) {
    ids <- function(key) unlist(lapply(alignments, `[[`, key), use.names = FALSE) %||% character()
    views <- ids("view")
    keep <- !duplicated(views)
    list(source = ids("source")[keep], view = views[keep])
}

xtx_row_selection <- function(x) {
    a <- xtx_row_alignment(x)
    a$view <- paste0(xtx_row_token(), ":", seq_along(a$view))
    a
}

## QR proofs can contain a full square matrix. Keep them on ordinary
## designs, outside the numerical schema shared with bound programs.
## Their validity depends on the layout, independently of the rows.
xtx_layout_cache <- function(x) {
    ptr <- .subset2(x, "setup")
    cache <- .subset2(x, "cache")
    if (typeof(ptr) == "externalptr" && identical(ptr, cache$layout, extptr.as.ref = TRUE)) cache
}

## Only cache properties of immutable inputs. A scaled view can borrow
## the caller's scale even if both of its parents own all their columns.
## Dense designs expose their backing matrix through as.matrix(). A
## copied or restored list must establish its own storage identity.
xtx_data_cache <- function(x) {
    x <- xtx_unsub(x)
    if (xtx_is_comb(x)) {
        if (!is.null(x$scale) || !is.null(x$scale2) || !is.null(x$outer) ||
            is.null(xtx_data_cache(x$design)) ||
            (!is.null(x$design2) && is.null(xtx_data_cache(x$design2)))) return(NULL)
        return(x$cache)
    }
    if (.Call(C_xtx_same_storage, xtx_frame_owner(x), .subset2(x, "cache")$owner)) xtx_layout_cache(x)
}

## QR, operators and bound programs must retain the rows they saw at
## construction. A copy made here still has the original labels, terms and
## factor contrasts. A plain matrix has no ownership marks.
xtx_freeze <- function(x) {
    if (is.matrix(x)) return(xtx_copy_column(x))
    if (xtx_is_sub(x)) {
        return(xtx_sub(xtx_freeze(xtx_sub_of(x)), .Call(C_xtx_snapshot, xtx_sub_cols(x))))
    }
    if (xtx_is_comb(x)) {
        first <- xtx_freeze(x$design)
        second <- if (!is.null(x$design2)) {
            if (.Call(C_xtx_same_storage, x$design, x$design2)) first else xtx_freeze(x$design2)
        }
        return(xtx_combine(first, .Call(C_xtx_snapshot, x$scale),
                           second, .Call(C_xtx_snapshot, x$scale2),
                           .Call(C_xtx_snapshot, x$outer)))
    }
    if (!is.null(x$dense)) {
        x$dense <- xtx_freeze(x$dense)
        x$cache <- new.env(parent = emptyenv())
    } else if (is.null(xtx_data_cache(x))) {
        ## Copy only borrowed columns. Restored handles and unsealed
        ## replacement lists have no trusted ownership marks.
        x$setup <- xtx_private_layout(x)
        prior <- xtx_frame_owner(x)
        storage <- .Call(C_xtx_unwrap_vars, xtx_vars(x), prior, TRUE)
        x <- xtx_store_vars(x, storage[[1L]], prior = prior)
    }
    x
}

## Bindings need only the checked numerical payload and its layout.
## An xtx_owned handle reuses this payload and its validation across bindings.
xtx_own_design <- function(X, active = TRUE) {
    if (xtx_is_remote(X) || xtx_is_sub(X) || (inherits(X, "xtx_matrix") && xtx_is_comb(X))) {
        stop("Expected a plain local design or numeric matrix.")
    }
    owner <- NULL
    if (inherits(X, "xtx_matrix") && active) {
        ## A single block takes the dense path whether owned or borrowed.
        ## Only a private slot for that exact matrix can vouch for its range.
        owner <- xtx_frame_owner(X)
        X <- X$dense %||% xtx_matrix_term(X) %||% X
    } else if (inherits(X, "xtx_matrix")) {
        ## Check even a dormant frame against the schema. Neither
        ## converting integer columns nor scanning their values is needed.
        if (is.null(X$dense)) {
            if (!kernel_ok(X)) stop("Unsupported structured design layout.")
            .Call(C_xtx_struct_info, X)
        } else X <- X$dense
    }
    if (!inherits(X, "xtx_matrix") &&
        (!is.matrix(X) || is.object(X) || !(is.numeric(X) || is.logical(X)))) {
        stop("Expected a plain local design or numeric matrix.")
    }
    n <- nrow(X)
    p <- ncol(X)
    if (!n || !p) stop("The design must have at least one row and one column.")
    if (!active) return(list(design = NULL, n = n, p = p))
    if (inherits(X, "xtx_matrix")) {
        ## Only an owned frame can supply its validation. Check mixed or
        ## restored inputs on the private snapshot of the active slots.
        source <- xtx_data_cache(X)
        if (is.null(source)) X$setup <- xtx_private_layout(X)
        if (!length(xtx_vars(X)) || !kernel_ok(X)) stop("Unsupported structured design layout or product range.")
        cache <- new.env(parent = emptyenv())
        setup <- cache$layout <- .subset2(X, "setup")
        vars <- cache$owner <- .Call(C_xtx_numeric_frame, X)
        bound <- structure(list(setup = setup, vars = vars, n = X$n, path = X$path,
                                alignment = X$alignment, cache = cache), class = "xtx_matrix")
        if (!xtx_row_layout_ok(if (is.null(source)) bound else X))
            stop("Unsupported structured design layout or product range.")
        if (!is.null(source)) {
            cache$struct_ok <- source$struct_ok
            cache$struct_sums <- source$struct_sums
            cache$rows_ok <- source$rows_ok
        }
        X <- bound
    } else {
        X <- .Call(C_xtx_dense_snapshot, X, owner)
    }
    list(design = X, n = n, p = p)
}
