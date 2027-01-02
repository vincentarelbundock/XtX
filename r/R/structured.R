## Column-structured algebra on a plain design (see src/structured.c).
##
## Term t of the design has X_t[i, colmap_t[u, k]] = N_t(i)[u] C_t[F_t(i), k],
## with F_t(i) the combined level of its factors, N_t(i) the products of its
## numerics and C_t the Kronecker product of its contrasts.
## The C kernels can sum within levels and apply the contrasts separately
## when the input ranges permit. Option `xtx.structured = FALSE` forces
## the general row kernels.

## The eligibility verdict depends on the whole design. Its component
## scans belong to individual immutable buffers in the native frame.
## A mixed design rechecks only borrowed buffers and combines all scans.
## sums = TRUE: for products with vectors, sums and diagonals, which need
## the cells of each term but not those of the pairs of terms.
xtx_struct_ok <- function(d, sums = FALSE) {
    if (!isTRUE(getOption("xtx.structured", TRUE))) {
        return(FALSE)
    }
    if (xtx_is_comb(d)) return(FALSE)
    cache <- xtx_data_cache(d)
    if (!is.null(cache$struct_ok)) {
        return(if (sums) cache$struct_sums else cache$struct_ok)
    }
    if (!kernel_ok(d)) return(FALSE)
    r <- .Call(C_xtx_struct_ok, d, the$table_cap, TRUE)
    if (!is.null(cache)) {
        cache$struct_ok <- r[[1L]]
        cache$struct_sums <- r[[2L]]
    }
    if (sums) r[[2L]] else r[[1L]]
}

## A table verdict can prove row safety, but exceeding a table budget
## says nothing about the rows. Row programs bound their own workspace.
xtx_row_layout_ok <- function(x) {
    if (!isTRUE(getOption("xtx.structured", TRUE)) || xtx_is_comb(x)) return(FALSE)
    cache <- xtx_data_cache(x)
    if (isTRUE(cache$struct_sums)) return(TRUE)
    if (!is.null(cache$rows_ok)) return(cache$rows_ok)
    if (!kernel_ok(x)) return(FALSE)
    ok <- .Call(C_xtx_struct_ok, x, NULL, TRUE)
    if (!is.null(cache)) cache$rows_ok <- ok
    ok
}

## A contrast of the set-up is a matrix, or an index map (xtx#1qr7): for
## the contrasts of stats::contr.treatment() and contrasts(x, FALSE), an
## integer vector of class "xtx_cmap" holding the 0-based column of each
## level's single 1 (-1 for none), with attributes "ncol", "colnames" and
## "levels" (src/modelmatrix.c), so that a factor of L levels does not hold
## an L x (L - 1) matrix. These read either; xtx_contr_rows() and
## xtx_contr_dense() give rows of the matrix, or all of it.
xtx_contr_nrow <- function(m) if (inherits(m, "xtx_cmap")) length(m) else nrow(m)
xtx_contr_ncol <- function(m) if (inherits(m, "xtx_cmap")) attr(m, "ncol") else ncol(m)
xtx_contr_rows <- function(m, i) {
    if (!inherits(m, "xtx_cmap")) {
        return(m[i, , drop = FALSE])
    }
    r <- seq_along(m)
    names(r) <- attr(m, "levels")
    r <- r[i]
    out <- matrix(0, length(r), attr(m, "ncol"), dimnames = list(names(r), attr(m, "colnames")))
    j <- unclass(m)[r]
    on <- !is.na(j) & j >= 0L
    out[cbind(which(on), j[on] + 1L)] <- 1
    out[is.na(j), ] <- NA
    out
}
xtx_contr_dense <- function(m) if (inherits(m, "xtx_cmap")) xtx_contr_rows(m, seq_along(m)) else m
