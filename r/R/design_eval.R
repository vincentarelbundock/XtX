# Share packed panels for numeric matrices, term blocks and contrast
# lookups for structured designs, or active columns for general row designs.
xtx_joint_prediction <- function(x, b, V) {
    if (inherits(x, "xtx_matrix") && identical(x$path, "dense") && is.double(x$dense)) {
        return(.Call(C_xtx_dense_predict, x$dense, b, V, design_threads()))
    }
    if (inherits(x, "xtx_matrix") && nrow(x) && ncol(x)) {
        st <- xtx_struct_single(as_jac(x), b)
        if (!is.null(st) && xtx_safe_product(V) &&
            !(xtx_quad_sparse_rows(st$design) && .Call(C_xtx_symmetric, V))) {
            ans <- .Call(C_xtx_contract_predict, st$design, b, V,
                         the$table_cap, design_threads(), FALSE)
            if (!is.null(ans)) {
                if (!is.null(st$scale)) {
                    ans$xb <- st$scale * ans$xb
                    ans$diag_xvxt <- st$scale^2 * ans$diag_xvxt
                }
                if (xtx_all_finite(ans$diag_xvxt) && xtx_all_finite(ans$xb)) return(ans)
            }
        }
    }
    J <- cols <- g <- NULL
    if (xtx_is_sub(x) && nrow(x) && ncol(x)) {
        parent <- as_jac(xtx_sub_of(x))
        # A repeated or permuted subset uses the parent's projection order.
        # Keep its existing cancellation behavior.
        if (!is.unsorted(xtx_sub_cols(x), strictly = TRUE) && !is.null(xtx_struct_single(parent, b))) {
            cols <- xtx_sub_cols(x)
            J <- parent
        }
    }
    if (is.null(cols)) {
        if (!inherits(x, "xtx_matrix") || !jac_kernel_ok(J <- as_jac(x))) return(NULL)
        # Rows that repeat are computed once.
        if (!xtx_is_comb(x)) g <- xtx_dedup_groups(J, cost = xtx_row_cost(J)^2)
    }
    z <- .Call(C_xtx_jac_predict, J, cols, b, V, g$first, design_threads())
    if (is.null(g)) z else lapply(z, `[`, g$map)
}

## Execute a compiled local row graph. NULL tells the scheduler to keep
## ordinary R evaluation, including its warnings and missing-value rules.
xtx_graph_tile_eval <- function(X, beta, ops, inputs, roots) {
    if (xtx_is_remote(X) || xtx_is_sub(X) ||
        !(inherits(X, "xtx_matrix") || is.matrix(X) && is.double(X))) return(NULL)
    if (is.matrix(roots) && inherits(X, "xtx_matrix")) X <- X$dense %||% X
    z <- .Call(C_xtx_graph_tiles, X, beta, ops, inputs, roots, nrow(X), design_threads())
    if (is.matrix(roots)) return(z)
    if (is.null(z)) return(NULL)
    c(list(gram = z$info, rhs = matrix(z$gradient, ncol = 1L),
           value = if (roots[[3L]]) z$value), attr(z, "stored", exact = TRUE))
}
