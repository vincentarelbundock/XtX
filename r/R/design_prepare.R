## Cache only the layout and cell mappings. Storing the design in its
## own cache would create a cycle. Numeric matrices have no owned cache.
xtx_execution_plan <- function(x, cells = TRUE) {
    if (inherits(x, "xtx_execution")) return(x)
    cache <- if (xtx_is_sub(x)) .subset2(x, "sub_env") else if (inherits(x, "xtx_matrix")) x$cache
    layout <- cache$execution
    if (is.null(layout)) {
        if (!nrow(x) || !ncol(x) || !design_finite(x)) stop("Supply a nonempty finite design.")
        if (is.matrix(x) && !is.double(x)) storage.mode(x) <- "double"
        args <- if (inherits(x, "xtx_matrix") && jac_kernel_ok(J <- as_jac(x))) jac_args(J)
        layout <- list(blocks = design_blocks(x), args = args, cells = new.env(parent = emptyenv()))
        if (is.environment(cache)) cache$execution <- layout
    }
    structure(list(x = x, blocks = layout$blocks, args = layout$args,
                   cells = if (cells) layout$cells else new.env(parent = emptyenv()), joint = cells),
              class = "xtx_execution")
}

xtx_vector_arg <- function(v, n, finite = TRUE) {
    checkmate::assert_numeric(v, len = n, finite = finite, any.missing = !finite)
    if (!is.null(dim(v))) stop("Expected a vector.")
    as.double(v)
}

xtx_rhs_arg <- function(v, n, finite = TRUE) {
    if (is.null(dim(v))) return(xtx_vector_arg(v, n, finite))
    checkmate::assert_matrix(v, nrows = n, min.cols = 1L)
    checkmate::assert_numeric(v, finite = finite, any.missing = !finite)
    if (!is.double(v)) storage.mode(v) <- "double"
    v
}

xtx_rhs_result <- function(z, v, cn) {
    if (is.matrix(v)) {
        if (!is.matrix(z)) dim(z) <- c(length(z) %/% ncol(v), ncol(v))
        dimnames(z) <- if (!is.null(cn) || !is.null(colnames(v))) list(cn, colnames(v))
    } else {
        if (!is.null(dim(z))) z <- as.vector(z)
        names(z) <- cn
    }
    z
}
