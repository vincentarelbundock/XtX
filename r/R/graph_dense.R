## Ordinary matrices have a design role only on the relevant edges of
## the graph. Keep the original array for all host products, including
## a requested full Gram. In particular, no range scan is needed here.
xtx_plain_matrix <- function(x) {
    !is.object(x) && is.double(x) && is.matrix(x) && nrow(x) > 0L && ncol(x) > 0L &&
        identical(getOption("matprod"), "default")
}

xtx_plain_design <- function(graph, x) {
    if (is.null(graph$plain)) graph$plain <- utils::hashtab("address")
    d <- utils::gethash(graph$plain, x)
    if (is.null(d)) {
        d <- xtx_dense_design(x)
        d$plain <- TRUE
        utils::sethash(graph$plain, x, d)
    }
    d
}

xtx_plain_gram <- function(x, y = NULL) base::crossprod(x$dense, y)
xtx_plain_left <- function(x, y) x$dense %*% y
xtx_plain_right <- function(x, y) x %*% t(y$design$dense)

xtx_block_cross <- function(f, x, y = NULL) {
    graph <- xtx_graph_context$current
    if (!is.null(graph) && !graph$compress && !isTRUE(graph$loop) && identical(f, base::crossprod) && xtx_plain_matrix(x) &&
        (is.null(y) || xtx_graph_node(y) || (!is.object(y) && is.double(y) && (is.null(dim(y)) || is.matrix(y)) &&
                         NROW(y) == nrow(x) && NCOL(y) > 0L))) {
        args <- list(xtx_plain_design(graph, x))
        if (!is.null(y)) args[[2L]] <- y
        return(xtx_graph_add(graph, "crossprod", xtx_plain_gram, args, TRUE, host_leaf = !xtx_graph_node(y)))
    }
    if (nargs() == 2L) f(x) else f(x, y)
}

## When the second operand is t(z), delay the transpose long enough to
## see whether the product has a common design on the left and right.
xtx_block_product <- function(f, x, y, transpose = NULL) {
    graph <- xtx_graph_context$current
    if (!is.null(graph) && !graph$compress && !isTRUE(graph$loop) && identical(f, base::`%*%`)) {
        if (xtx_plain_matrix(x) && is.null(transpose) && (xtx_graph_node(y) ||
            (!is.object(y) && is.double(y) && is.null(dim(y)) && length(y) == ncol(x)) ||
            (xtx_plain_matrix(y) && ncol(x) == nrow(y) && ncol(x) == ncol(y)))) {
            return(xtx_graph_add(graph, "%*%", xtx_plain_left, list(xtx_plain_design(graph, x), y), host_leaf = !xtx_graph_node(y)))
        }
        if (xtx_graph_node(x) && identical(x$fun, xtx_plain_left) && identical(x$graph, graph) &&
            (xtx_graph_node(x$args[[2L]]) || is.matrix(x$args[[2L]])) && xtx_plain_matrix(y) &&
            identical(utils::gethash(graph$plain, y), x$args[[1L]]) && xtx_base_transpose(transpose)) {
            return(xtx_graph_add(graph, "%*%", xtx_plain_right, list(x, t(x$args[[1L]]))))
        }
    }
    if (is.null(transpose)) f(x, y) else f(x, transpose(y))
}

xtx_base_transpose <- function(f) {
    if (identical(f, base::t)) return(TRUE)
    if (!inherits(f, "standardGeneric")) return(FALSE)
    method <- methods::selectMethod(f, "matrix", optional = TRUE)
    inherits(method, "derivedDefaultMethod") && identical(method@.Data, base::t)
}
