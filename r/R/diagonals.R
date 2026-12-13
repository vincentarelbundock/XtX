## Diagonals of products without the products: diag(X V Y'), one value per
## row.
##
## In memory both go through the row kernels of the core (core/rows.c):
## the entries of each row of the design, or of the joint row of a
## combination (the two rows added before any product), are listed and
## multiplied, so that nothing of size n x p is formed. A plain numeric
## matrix takes the dense computation; a column subset that of its parent
## (padded with zeros).

#' The diagonal of a bilinear form of two designs
#'
#' `bilinear_diagonal(x, V, y)` is `rowSums((X %*% V) * Y)`, the diagonal
#' of `X V Y'`, for two designs with the same rows, without forming `X`,
#' `Y` or the `n` by `n` matrix. For the Jacobians of two predictions and
#' the covariance of the coefficients, these are the covariances of the
#' two predictions, row by row (the cross term of the delta method for a
#' ratio or a difference of predictions of two models).
#' [quadratic_diagonal()] is the case `y = x`: `bilinear_diagonal(x, V, x)`
#' returns `quadratic_diagonal(x, V)`.
#'
#' `V` has `ncol(x)` rows and `ncol(y)` columns and must be finite; it is
#' never assumed symmetric. The columns of `x` and `y` may differ (other
#' formulas, other contrasts); the rows must correspond: `x` and `y` must
#' have the same number of rows, row `i` of one being row `i` of the other.
#' Each of `x` and `y` can be a design, a design with scaled rows, a
#' combination (`D1 - D0`), a column subset (`D[, j]`) or a plain numeric
#' matrix. The entries of each row are listed and multiplied (the rows of a
#' combination are added first), with the `NA`, `NaN` and `Inf` of the
#' dense computation; the result agrees with it up to rounding.
#'
#' For a remote design, `x` and `y` must be the same remote design
#' (possibly with different row scales, or column subsets of it): with the
#' singular value decomposition `V = U S W'`, the result is the lazy column
#' `sum_k s_k (X u_k) (Y w_k)` (see [design_methods]).
#'
#' @param x,y Designs (`design_matrix`, remote designs, their scaled rows,
#'   combinations and column subsets) or numeric matrices, with the same
#'   rows.
#' @param V A finite numeric matrix with `ncol(x)` rows and `ncol(y)`
#'   columns.
#' @return A vector with one value per row (for remote designs, a column).
#' @seealso [quadratic_diagonal()]
#' @examples
#' d <- data.frame(x = rnorm(100), f = gl(4, 25))
#' D1 <- design_matrix(~ x * f, d)
#' D2 <- design_matrix(~ x + f, d, contrasts.arg = list(f = "contr.sum"))
#' V <- matrix(rnorm(ncol(D1) * ncol(D2)), ncol(D1))
#' all.equal(bilinear_diagonal(D1, V, D2),
#'           rowSums((as.matrix(D1) %*% V) * as.matrix(D2)))
#' @export
bilinear_diagonal <- function(x, V, y) {
    rx <- xtx_is_remote(x)
    ry <- xtx_is_remote(y)
    for (a in list(x, y))
        if (!inherits(xtx_unsub(a), c("xtx_matrix", "xtx_remote")))
            checkmate::assert_matrix(a, mode = "numeric", .var.name = if (identical(a, x)) "x" else "y")
    checkmate::assert_matrix(V, mode = "numeric", nrows = ncol(x), ncols = ncol(y), any.missing = FALSE)
    checkmate::assert_true(all(is.finite(V)))
    storage.mode(V) <- "double"
    if (rx || ry) return(xtx_remote_bilinear(x, V, y))
    if (nrow(x) != nrow(y))
        stop(sprintf("`x` and `y` must have the same rows: they have %d and %d.", nrow(x), nrow(y)), call. = FALSE)
    xtx_bilinear(x, V, y)
}

## In memory (x and y checked).
xtx_bilinear <- function(x, V, y) {
    if (identical(x, y)) return(quadratic_diagonal(x, V))
    sx <- xtx_is_sub(x)
    sy <- xtx_is_sub(y)
    if (sx || sy) return(xtx_sub_bilinear(x, V, y))
    ## (X V, then its product with the entries of Y: the order, and so the
    ## NaN of 0 * Inf, of rowSums((X %*% V) * Y))
    if (is.matrix(y)) return(unname(rowSums((if (is.matrix(x)) x %*% V else xtx_p_mult(x, V)) * y)))
    if (is.matrix(x)) return(unname(rowSums((x %*% V) * as.matrix(y))))
    A <- as_jac(x)
    B <- as_jac(y)
    if (jac_kernel_ok(A) && jac_kernel_ok(B))
        return(do.call(.Call, c(list(C_xtx_jac_bilinear), jac_args(A), jac_args(B),
                                list(V, NULL, design_threads()))))
    ## (a design the kernels decline is dense)
    unname(rowSums((if (jac_kernel_ok(A)) xtx_p_mult(x, V) else as.matrix(x) %*% V) * as.matrix(y)))
}

## The rows of V (or, with `cols = TRUE`, its columns) of the selected
## columns of a subset as those of its parent: zero for the other columns,
## summed over a repeated column.
xtx_sub_pad_side <- function(x, V, cols = FALSE) {
    if (cols) return(t(xtx_sub_pad_side(x, t(V))))
    sc <- xtx_sub_cols(x)
    out <- matrix(0, ncol(xtx_sub_of(x)), ncol(V))
    out[sort(unique(sc)), ] <- rowsum(V, sc, reorder = TRUE)
    out
}

## bilinear_diagonal() with a column subset on either side, in memory (as
## xtx_sub_quad()): the parents' with V padded by zeros, the rows where a
## parent is not finite (its zeros would meet an Inf) from their dense
## rows; every row so, when summing the entries of V over a repeated
## column could overflow or lose a NaN.
xtx_sub_bilinear <- function(x, V, y) {
    sx <- xtx_is_sub(x)
    sy <- xtx_is_sub(y)
    n <- nrow(x)
    if ((sx && xtx_sub_dense_only(x, V, quad = TRUE)) || (sy && xtx_sub_dense_only(y, V, quad = TRUE))) {
        q <- numeric(n)
        rows <- seq_len(n)
    } else {
        Vp <- V
        if (sx) Vp <- xtx_sub_pad_side(x, Vp)
        if (sy) Vp <- xtx_sub_pad_side(y, Vp, cols = TRUE)
        q <- xtx_bilinear(xtx_unsub(x), Vp, xtx_unsub(y))
        rows <- sort(unique(c(if (sx) xtx_sub_bad(x, quad = TRUE), if (sy) xtx_sub_bad(y, quad = TRUE))))
    }
    dense <- function(a, r) if (is.matrix(a)) a[r, , drop = FALSE] else unname(as.matrix(a[r, ]))
    step <- max(1L, 262144L %/% max(1L, ncol(xtx_unsub(x)), ncol(xtx_unsub(y))))
    for (k in seq(1L, length.out = ceiling(length(rows) / step), by = step)) {
        r <- rows[k:min(length(rows), k + step - 1L)]
        q[r] <- rowSums((dense(x, r) %*% V) * dense(y, r))
    }
    q
}

## Remote: x and y the same remote design (scaled rows and column subsets
## of it). With V = U S W', x'Vy = sum_k s_k (x'u_k) (y'w_k): one product
## X U S and one Y W, as lazy columns.
xtx_remote_bilinear <- function(x, V, y) {
    msg <- "`bilinear_diagonal()` of remote designs needs `x` and `y` from the same remote design (possibly with scaled rows or a subset of its columns)."
    if (!(xtx_is_remote(x) && xtx_is_remote(y))) stop(msg, call. = FALSE)
    if (xtx_is_sub(x)) {
        V <- xtx_sub_pad_side(x, V)
        x <- xtx_sub_of(x)
    }
    if (xtx_is_sub(y)) {
        V <- xtx_sub_pad_side(y, V, cols = TRUE)
        y <- xtx_sub_of(y)
    }
    if (!xtx_remote_same(x, y)) stop(msg, call. = FALSE)
    zero <- xtx_column(x, "CAST(0 AS DOUBLE)")
    if (!length(V)) return(xtx_column_label(zero, ".bilinear"))
    s <- svd(V)
    keep <- which(s$d > 0)
    if (!length(keep)) return(xtx_column_label(zero, ".bilinear"))
    P <- xtx_p_mult(x, s$u[, keep, drop = FALSE] %*% diag(s$d[keep], length(keep)))
    Q <- xtx_p_mult(y, s$v[, keep, drop = FALSE])
    xtx_column_label(xtx_c_rowsums(P * Q), ".bilinear")
}
