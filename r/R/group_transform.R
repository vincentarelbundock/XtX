## Recognize (X - g %*% M) / (g %*% S) only when both lookups
## are unweighted statistics of the same columns and the same grouping.
## Earlier expressions stay in the graph for any other consumers.
xtx_standardize_args <- function(centered, scale) {
    if (!xtx_graph_node(centered) || centered$op != "-" || length(centered$args) != 2L) return(NULL)
    x <- centered$args[[1L]]
    if (!(inherits(x, "xtx_remote") || xtx_is_column(x) || xtx_graph_node(x))) return(NULL)
    if (!xtx_graph_node(scale) || scale$op != "%*%") return(NULL)
    g <- scale$args[[1L]]
    if (!inherits(g, "xtx_groups") || !inherits(g$design, "xtx_remote") || !is.null(g$weights) ||
        (is.null(attr(g, "xtx_key")) && is.null(g$lazy_key))) return(NULL)
    matches <- function(lookup, stat) {
        if (!xtx_graph_node(lookup) || lookup$op != "%*%" || !identical(lookup$args[[1L]], g)) return(FALSE)
        s <- lookup$args[[2L]]
        xtx_graph_node(s) && s$op == "design_statistic" && identical(s$args, list(x, stat, g, NULL))
    }
    if (matches(centered$args[[2L]], "mean") && matches(scale, "sd")) list(x, g)
}

xtx_group_standardize <- function(x, g) {
    ## Keep the estimates side by side through one join. The first half
    ## contains means and the second half sample standard deviations.
    z <- xtx_lazy_stat(x, "mean_sd", g, NULL)
    if (is.null(z)) {
        m <- design_statistic(x, "mean", by = g)
        s <- design_statistic(x, "sd", by = g)
        return((x - g %*% m) / (g %*% s))
    }
    joined <- g %*% z
    p <- z$k %/% 2L
    at <- seq_len(p)
    pick <- function(j) {
        if (xtx_is_column(joined)) xtx_column_pick(joined, j) else joined[, j, drop = FALSE]
    }
    xtx_c_freeze((x - pick(at)) / pick(p + at))
}
