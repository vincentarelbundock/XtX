## A joined mean and standard deviation of the same columns and groups
## can use one grouped query. Other arithmetic builds ordinary SQL columns.
xtx_group_center <- function(x, m) {
    lookup <- attr(m, "xtx_lookup", exact = TRUE)
    if (!identical(lookup$stat, "mean") || !identical(x, lookup$x)) return(NULL)
    attr(m, "xtx_lookup") <- NULL
    out <- xtx_c_freeze(x - m)
    attr(out, "xtx_center") <- lookup
    out
}

xtx_group_standardize <- function(centered, scale) {
    m <- attr(centered, "xtx_center", exact = TRUE)
    s <- attr(scale, "xtx_lookup", exact = TRUE)
    if (is.null(m) || !identical(s$stat, "sd") || !identical(m$group, s$group) || !identical(m$x, s$x)) {
        return(NULL)
    }
    g <- m$group
    x <- m$x
    z <- xtx_lazy_stat(x, "mean_sd", g, NULL)
    if (is.null(z)) return(NULL)
    joined <- g %*% z
    p <- z$k %/% 2L
    at <- seq_len(p)
    xtx_c_freeze((x - xtx_column_pick(joined, at)) / xtx_column_pick(joined, p + at))
}
