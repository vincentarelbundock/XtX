#' @importClassesFrom Matrix CsparseMatrix dgCMatrix
#' @importFrom methods as new setAs setOldClass
#' @importMethodsFrom methods coerce
NULL

## the conversion behind as(<design_matrix>, "CsparseMatrix")
xtx_sparse <- function(x) {
    checkmate::assert_class(x, "xtx_matrix")
    J <- as_jac(x)
    if (!jac_kernel_ok(J)) {
        X <- methods::as(as.matrix(J), "dMatrix")
        return(methods::as(methods::as(X, "generalMatrix"), "CsparseMatrix"))
    }
    parts <- if (!xtx_is_comb(x) && !inherits(x, "xtx_remote") && !identical(x$path, "dense")) {
        ## a plain design: column by column, from the fill of D[, j]
        sp <- .Call(C_xtx_sparse_columns, x$setup, x$vars)
        ## two NaN operands can propagate different payloads in the dense
        ## fill of an interaction (see xtx_p_columns()): the row kernel then
        if (anyNA(sp[[3L]]) && any(base::colSums(x$setup$factors != 0L) > 1L)) NULL else sp
    }
    if (is.null(parts)) parts <- do.call(.Call, c(list(C_xtx_jac_sparse), jac_args(J)))
    d <- dim(x)
    dn <- dimnames(x)
    if (is.null(dn[[1L]]) && is.null(dn[[2L]])) dn <- list(NULL, NULL)
    methods::new("dgCMatrix", i = parts[[2L]], p = parts[[1L]], x = parts[[3L]],
                 Dim = as.integer(d), Dimnames = dn)
}

## as(<design_matrix>, "CsparseMatrix") and as(..., "dgCMatrix")
#' @exportMethod coerce
NULL
setAs("xtx_matrix", "CsparseMatrix", function(from) xtx_sparse(from))
setAs("xtx_matrix", "dgCMatrix", function(from) xtx_sparse(from))
