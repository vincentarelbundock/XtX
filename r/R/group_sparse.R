## In a fused expression a grouped single column scales rows of a grouped
## matrix. Divide only stored entries, preserving structural zeros.
xtx_sparse_divide <- function(x, d) {
    if (inherits(d, "xtx_group_stat")) d <- as.matrix(d)
    if (!is.matrix(d) || ncol(d) != 1L) return(x / d)
    if (inherits(x, "xtx_group_stat")) x <- as.matrix(x)
    if (nrow(x) != nrow(d)) stop("The row scale must have one value per group.", call. = FALSE)
    d <- as.numeric(d)
    if (inherits(x, "dgCMatrix")) {
        if (any(!is.finite(d) | d == 0)) {
            stop("Group weight totals must be finite and nonzero.", call. = FALSE)
        }
        x@x <- x@x / d[x@i + 1L]
        return(x)
    }
    x / d
}
