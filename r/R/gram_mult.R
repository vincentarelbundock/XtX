## Inputs have already been validated by the operator. Prepared designs
## retain the compiled Jacobian arguments across applications.
xtx_gram_rows <- function(x, v, weights, args = NULL) {
    if (is.null(args) && inherits(x, "xtx_matrix") && jac_kernel_ok(J <- as_jac(x)))
        args <- jac_args(J)
    if (!is.null(args))
        return(.Call(C_xtx_jac_gram_mult, args[[1L]], args[[2L]], args[[3L]],
                     args[[4L]], args[[5L]], args[[6L]], weights, v, design_threads()))
    if (is.matrix(x) && is.double(x)) {
        out <- .Call(C_xtx_eval_mult, x, v, weights, design_threads())
        if (!is.null(out) && xtx_all_finite(out)) return(out)
    }
    z <- x %*% v
    crossprod(x, if (is.null(weights)) z else weights * z)
}

design_blocks <- function(x) {
    if (!inherits(x, "xtx_matrix") || xtx_is_comb(x) || is.null(x$setup)) return(list())
    s <- x$setup
    if (!any(s$nlevs > 0)) return(list())
    by_term <- split(seq_along(s$assign), s$assign)
    out <- list()
    for (j in seq_len(s$nterms)) {
        codes <- s$factors[, j]
        vars <- which(codes != 0L)
        f <- vars[s$nlevs[vars] > 0L]
        if (length(f) != 1L || length(vars) > 2L) next
        map <- if (codes[f] == 1L) s$contr1[[f]] else s$contr2[[f]]
        if (!inherits(map, "xtx_cmap")) next
        base <- by_term[["0"]]
        if (length(vars) == 2L) {
            k <- vars[vars != f]
            if (s$columns[k] != 1L) next
            term <- which(s$factors[k, ] != 0L & colSums(s$factors != 0L) == 1L)
            if (length(term) != 1L) next
            base <- by_term[[as.character(term)]]
        }
        cols <- by_term[[as.character(j)]]
        if (length(base) == 1L && length(cols))
            out[[length(out) + 1L]] <- list(base = base, columns = cols)
    }
    out
}
