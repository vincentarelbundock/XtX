## Diagonals of products without the products: diag(X V Y') (one value per
## row) and diag(X' W X) (one value per column).
##
## In memory both go through the row kernels of the core (core/rows.c):
## the entries of each row of the design, or of the joint row of a
## combination (the two rows added before any product), are listed and
## multiplied, so that nothing of size n x p or p x p is formed. A plain
## numeric matrix takes the dense computation; a column subset that of its
## parent (padded with zeros, or at its columns).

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
#' @seealso [quadratic_diagonal()], [gram_diagonal()]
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
    for (a in list(x, y)) {
        if (!inherits(xtx_unsub(a), c("xtx_matrix", "xtx_remote"))) {
            checkmate::assert_matrix(a, mode = "numeric", .var.name = if (identical(a, x)) "x" else "y")
        }
    }
    checkmate::assert_matrix(V, mode = "numeric", nrows = ncol(x), ncols = ncol(y), any.missing = FALSE)
    checkmate::assert_true(all(is.finite(V)))
    storage.mode(V) <- "double"
    if (rx || ry) {
        return(xtx_remote_bilinear(x, V, y))
    }
    if (nrow(x) != nrow(y)) {
        stop(sprintf("`x` and `y` must have the same rows: they have %d and %d.", nrow(x), nrow(y)), call. = FALSE)
    }
    xtx_bilinear(x, V, y)
}

## In memory (x and y checked).
xtx_bilinear <- function(x, V, y) {
    if (identical(x, y)) {
        return(quadratic_diagonal(x, V))
    }
    sx <- xtx_is_sub(x)
    sy <- xtx_is_sub(y)
    if (sx || sy) {
        return(xtx_sub_bilinear(x, V, y))
    }
    ## (X V, then its product with the entries of Y: the order, and so the
    ## NaN of 0 * Inf, of rowSums((X %*% V) * Y))
    if (is.matrix(y)) {
        return(unname(rowSums((if (is.matrix(x)) x %*% V else xtx_p_mult(x, V)) * y)))
    }
    if (is.matrix(x)) {
        return(unname(rowSums((x %*% V) * as.matrix(y))))
    }
    A <- as_jac(x)
    B <- as_jac(y)
    if (jac_kernel_ok(A) && jac_kernel_ok(B)) {
        return(do.call(.Call, c(list(C_xtx_jac_bilinear), jac_args(A), jac_args(B), list(V, NULL, design_threads()))))
    }
    ## (a design the kernels decline is dense)
    unname(rowSums((if (jac_kernel_ok(A)) xtx_p_mult(x, V) else as.matrix(x) %*% V) * as.matrix(y)))
}

## The rows of V (or, with `cols = TRUE`, its columns) of the selected
## columns of a subset as those of its parent: zero for the other columns,
## summed over a repeated column.
xtx_sub_pad_side <- function(x, V, cols = FALSE) {
    if (cols) {
        return(t(xtx_sub_pad_side(x, t(V))))
    }
    unname(xtx_sub_pad(x, V))
}

## bilinear_diagonal() with a column subset on either side, in memory: the parents' with V padded by zeros, the rows where a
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
        if (sx) {
            Vp <- xtx_sub_pad_side(x, Vp)
        }
        if (sy) {
            Vp <- xtx_sub_pad_side(y, Vp, cols = TRUE)
        }
        q <- xtx_bilinear(xtx_unsub(x), Vp, xtx_unsub(y))
        rows <- sort(unique(c(if (sx) xtx_sub_bad(x, quad = TRUE), if (sy) xtx_sub_bad(y, quad = TRUE))))
    }
    dense <- function(a, r) if (is.matrix(a)) a[r, , drop = FALSE] else unname(as.matrix(a[r, ]))
    step <- .Call(C_xtx_repair_rows, max(ncol(x), ncol(y), ncol(xtx_unsub(x)), ncol(xtx_unsub(y))))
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
    if (!(xtx_is_remote(x) && xtx_is_remote(y))) {
        stop(msg, call. = FALSE)
    }
    if (xtx_is_sub(x)) {
        V <- xtx_sub_pad_side(x, V)
        x <- xtx_sub_of(x)
    }
    if (xtx_is_sub(y)) {
        V <- xtx_sub_pad_side(y, V, cols = TRUE)
        y <- xtx_sub_of(y)
    }
    if (!xtx_remote_same(x, y)) {
        stop(msg, call. = FALSE)
    }
    zero <- xtx_column(x, "CAST(0 AS DOUBLE)")
    if (!length(V)) {
        return(xtx_column_label(zero, ".bilinear"))
    }
    s <- svd(V)
    keep <- which(s$d > 0)
    if (!length(keep)) {
        return(xtx_column_label(zero, ".bilinear"))
    }
    P <- xtx_p_mult(x, s$u[, keep, drop = FALSE] %*% diag(s$d[keep], length(keep)))
    Q <- xtx_p_mult(y, s$v[, keep, drop = FALSE])
    xtx_column_label(xtx_c_rowsums(P * Q), ".bilinear")
}

#' The weighted sums of squares of the columns of a design
#'
#' `gram_diagonal(x, weights = w)` is `colSums(w * X^2)`, the diagonal of
#' `crossprod(x, w * x)`, without forming `X` or the `p` by `p` Gram
#' matrix: memory of order `p` (per thread) instead of `p^2`, and work of
#' order the number of non-zero entries. For column norms, the scaling of
#' columns, diagonal (Jacobi) preconditioners, ridge penalties and
#' coordinate descent, and to find the columns with no weight.
#'
#' Each row's entries are listed (for an indicator, its one; for a numeric
#' variable times an indicator, the variable at the level; for other
#' contrasts, their values), and `w[i]` times each entry squared is added
#' to its column. A design with scaled rows, `s * D`, gives the squares of
#' the scaled entries (`s^2 w`); a combination, `D1 - D0`, those of its
#' rows, added before they are squared; a column subset, its parent's
#' values at the columns. The weights can be negative or zero, and a
#' result is then not necessarily positive. `w * x^2` is formed without an
#' intermediate overflow or underflow where it is representable, as in
#' `crossprod(x, w * x)`; `NA`, `NaN` and `Inf` give those of the dense
#' computation (a non-finite weight meets the zeros of its row).
#'
#' For a remote design, one scan: by cell of the factors of each term, the
#' sum of `w` times the square of the product of its numeric variables,
#' then the squared contrasts. `weights` is then the name of a column of the
#' remote data, a [DBI::SQL()] expression or a remote column of the design;
#' the row scale of `s * D` multiplies it by `s^2`.
#'
#' @param x A `design_matrix` (or scaled rows, a combination or a column
#'   subset of one), a remote design, or a numeric matrix.
#' @param weights `NULL` (all ones) or the weights: one value per row (for a
#'   remote design, see Details).
#' @return A vector with one value per column, named by the columns.
#' @seealso [crossprod()][design_methods], [bilinear_diagonal()]
#' @examples
#' d <- data.frame(x = rnorm(100), f = gl(20, 5))
#' D <- design_matrix(~ x * f, d)
#' w <- runif(100)
#' all.equal(gram_diagonal(D, w), diag(crossprod(D, w * D)))
#' @export
gram_diagonal <- function(x, weights = NULL) {
    if (xtx_is_sub(x)) {
        out <- gram_diagonal(xtx_sub_of(x), weights)[xtx_sub_cols(x)]
        names(out) <- colnames(x)
        return(out)
    }
    if (inherits(x, "xtx_remote")) {
        return(xtx_remote_gram_diag(x, weights))
    }
    if (!inherits(x, "xtx_matrix")) {
        checkmate::assert_matrix(x, mode = "numeric")
    }
    n <- nrow(x)
    if (!is.null(weights)) {
        checkmate::assert_numeric(weights, len = n)
        if (!is.null(dim(weights)) && length(dim(weights)) != 2L) {
            stop("`weights` must be a vector.", call. = FALSE)
        }
        weights <- as.double(weights)
    }
    out <- if (is.matrix(x)) {
        if (!is.double(x)) {
            storage.mode(x) <- "double"
        }
        if (is.null(weights)) colSums(x * x) else colSums(x * (weights * x))
    } else {
        J <- as_jac(x)
        st <- xtx_struct_single(J, weights)
        g <- if (!is.null(st)) xtx_struct_gram_diag(st, weights)
        g %||%
            if (jac_kernel_ok(J)) {
                do.call(.Call, c(list(C_xtx_jac_gram_diag), jac_args(J), list(weights, NULL, design_threads())))
            } else {
                X <- as.matrix(J)
                if (is.null(weights)) colSums(X * X) else colSums(X * (weights * X))
            }
    }
    out <- as.vector(out)
    names(out) <- colnames(x)
    out
}

## A plain design with a safe row scale (xtx_struct_single()) and weights
## within range: the column sums of its "squared" design, weighted by s^2 w,
## through the structured kernels (sums by cell, then the squared
## contrasts). Each column of a design is one product of its components'
## values, so the column of the squared design (numeric variables and
## contrasts squared entry by entry; an index map is its own square) is the
## square of the column. NULL when the squared variables are out of the
## bounds of the structured kernels, or a sum is not finite.
xtx_struct_gram_diag <- function(st, w) {
    d <- st$design
    sq <- function(m) if (is.null(m) || inherits(m, "xtx_cmap")) m else m * m
    s <- d$setup
    s$contr1 <- lapply(s$contr1, sq)
    s$contr2 <- lapply(s$contr2, sq)
    if (!is.null(s$contrast_rows)) {
        s$contrast_rows <- vector("list", length(s$contrast_rows))
    }
    attr(s, "xtx_shared") <- NULL
    v <- d$vars
    for (j in seq_along(v)) {
        if (is.numeric(v[[j]]) && !is.factor(v[[j]])) {
            y <- v[[j]]
            storage.mode(y) <- "double"
            v[[j]] <- y * y
        }
    }
    d2 <- d
    d2$setup <- s
    d2$vars <- v
    d2$cache <- new.env(parent = emptyenv())
    if (!xtx_struct_ok(d2)) {
        return(NULL)
    }
    ww <- if (!is.null(st$scale)) xtx_scale_product(st$scale, st$scale, w) else w
    if (!is.null(ww)) {
        ww <- matrix(rep_len(as.double(ww), nrow(d)), ncol = 1L)
    }
    out <- xtx_struct_xty(d2, ww)
    if (xtx_all_finite(out)) out else NULL
}

## Remote: the column sums (xtx_sql_colsums(), not compressed) of the
## "squared" design, whose parts have their numeric products squared and
## their contrasts squared entry by entry. Two parts of a term never share
## a column (each writes the columns of its own numeric product), so the
## square of a column is the square of its one part: no cross terms.
xtx_remote_gram_diag <- function(x, w) {
    wsql <- NULL
    if (!is.null(w)) {
        wc <- xtx_remote_cols(x, w, "weights")
        x <- wc$D
        wsql <- wc$sql
    }
    wsql <- xtx_sql_times(x$scale, x$scale, wsql)
    out <- xtx_sql_colsums(xtx_remote_squared(xtx_remote_unscaled(x)), NULL, wsql, FALSE)
    names(out) <- x$colnames
    out
}

xtx_remote_squared <- function(D) {
    sq <- function(m) if (is.null(m) || inherits(m, "xtx_cmap")) m else m * m
    D$sql_terms <- lapply(D$sql_terms, function(t) {
        t$M <- c(t$M, t$M)
        t$C <- t$C * t$C
        t
    })
    if (!is.null(D$sql_comps)) {
        D$sql_comps <- lapply(D$sql_comps, function(cm) {
            if (!is.null(cm)) {
                cm$cm <- lapply(cm$cm, sq)
            }
            cm
        })
    }
    ## (a copy of the cache, without the units of the assembly, which are
    ## those of the contrasts)
    cache <- new.env(parent = emptyenv())
    for (nm in setdiff(ls(D$cache, all.names = TRUE), "units")) {
        assign(nm, get(nm, D$cache), envir = cache)
    }
    D$cache <- cache
    D
}
