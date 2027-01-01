#' @importClassesFrom Matrix CsparseMatrix dgCMatrix
#' @importFrom methods as new setAs setOldClass
#' @importMethodsFrom methods coerce
NULL

## the conversion behind as(<design_matrix>, "CsparseMatrix")
xtx_sparse <- function(x) {
    checkmate::assert_class(x, "xtx_matrix")
    J <- as_jac(x)
    if (!jac_kernel_ok(J)) return(xtx_sparse_dense(J))
    ## from the row entries, O(n + nnz + p)
    parts <- .Call(C_xtx_jac_sparse, J, design_threads())
    d <- dim(x)
    dn <- dimnames(x)
    if (is.null(dn[[1L]]) && is.null(dn[[2L]])) {
        dn <- list(NULL, NULL)
    }
    methods::new("dgCMatrix", i = parts[[2L]], p = parts[[1L]], x = parts[[3L]], Dim = as.integer(d), Dimnames = dn)
}

xtx_sparse_dense <- function(x) {
    X <- methods::as(as.matrix(x), "dMatrix")
    methods::as(methods::as(X, "generalMatrix"), "CsparseMatrix")
}

## A dense conversion should expand the narrower operand. The native
## sparse reader never expands the parent and can select after conversion.
xtx_sub_sparse <- function(x) {
    P <- xtx_sub_of(x)
    if (!xtx_is_remote(P) && ncol(x) < ncol(P) && !jac_kernel_ok(P) && !xtx_classed_dense(P))
        return(xtx_sparse_dense(x))
    methods::as(P, "CsparseMatrix")[, xtx_sub_cols(x), drop = FALSE]
}

## as(<design_matrix>, "CsparseMatrix") and as(..., "dgCMatrix")
#' @exportMethod coerce
NULL
setAs("xtx_matrix", "CsparseMatrix", function(from) xtx_sparse(from))
setAs("xtx_matrix", "dgCMatrix", function(from) xtx_sparse(from))
