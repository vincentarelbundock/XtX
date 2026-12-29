## A lookup has one value per key, even if that value is missing.
## Keep a proof only for row-preserving operations. Neither a weighted
## grouping nor an arbitrary length-n vector is constant by construction.
xtx_constant_group <- function(op, args) {
    if (op == "%*%" && inherits(args[[1L]], "xtx_deferred_groups") &&
        is.null(args[[1L]]$weights)) return(attr(args[[1L]], "group_cache"))
    if (!op %in% c("+", "-", "*", "/", "^", "abs", "sqrt", "exp", "log", "design_sweep")) return(NULL)
    if (op == "design_sweep") args <- args[1L]
    group <- NULL
    for (x in args) {
        if (xtx_graph_node(x)) {
            if (is.null(x$constant_group)) return(NULL)
            if (!is.null(group) && !identical(group, x$constant_group)) return(NULL)
            group <- x$constant_group
        } else if (is.object(x) || !is.numeric(x) || length(x) != 1L || !is.null(dim(x))) {
            return(NULL)
        }
    }
    group
}

xtx_constant_varying <- function(x, stat, by, weights) {
    xtx_stat_extra(x, stat, by, weights, constant = TRUE)
}
