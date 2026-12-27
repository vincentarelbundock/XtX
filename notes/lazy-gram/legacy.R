gram_mult <- function(x, v, weights = NULL) {
    if (inherits(x, "xtx_remote") || !(inherits(x, "xtx_matrix") || xtx_is_sub(x) || is.matrix(x) && is.numeric(x))) {
        stop("Supply an in-memory design or numeric matrix.")
    }
    v <- xtx_rhs_arg(v, ncol(x))
    if (!is.null(weights)) {
        checkmate::assert_numeric(weights, len = nrow(x))
        if (!is.null(dim(weights))) stop("weights must be a vector.")
        weights <- as.double(weights)
    }
    out <- if (is.matrix(x)) .Call(C_xtx_eval_mult, x, v, weights, design_threads())
    if (!is.null(out) && all(is.finite(out))) {
        return(xtx_rhs_result(out, v, colnames(x)))
    }
    if (inherits(x, "xtx_matrix") && jac_kernel_ok(J <- as_jac(x))) {
        out <- do.call(.Call, c(list(C_xtx_jac_gram_mult), jac_args(J),
                                list(weights, v, design_threads())))
    } else {
        z <- x %*% v
        out <- crossprod(x, if (is.null(weights)) z else weights * z)
    }
    xtx_rhs_result(out, v, colnames(x))
}
