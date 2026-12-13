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
    ## from the row entries, O(n + nnz + p)
    parts <- do.call(.Call, c(list(C_xtx_jac_sparse), jac_args(J), list(design_threads())))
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
