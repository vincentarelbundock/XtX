## The diagonal of X'WX without forming it (one value per column).
##
## In memory it goes through the row kernels of the core (core/rows.c):
## the entries of each row of the design, or of the joint row of a
## combination (the two rows added before any product), are listed and
## squared, so that nothing of size n x p or p x p is formed. A plain
## numeric matrix takes the dense computation; a column subset that of its
## parent, at its columns.

## colSums(w * X^2): one value per column, named by the columns. `weights`
## is NULL (all ones) or any value per row (signed, zero, not finite); for
## a remote design, a column name, a DBI::SQL() expression or a remote
## column. A row scale multiplies the weights by s^2. w x^2 is formed
## without an intermediate overflow or underflow where it is representable,
## with the NA, NaN and Inf of the dense computation.
#' Diagonal of a Gram matrix
#'
#' Compute the weighted or unweighted sum of squares for each column
#' without allocating the full Gram matrix.
#' @param x A design or numeric matrix.
#' @param weights Optional row weights. For remote data use a column,
#'   column name or SQL expression.
#' @return A numeric vector with one entry per column.
#' @examples
#' X <- design_matrix(~ wt, mtcars)
#' gram_diagonal(X)
#' @export
gram_diagonal <- function(x, weights = NULL) {
    if (!is.null(xtx_graph_context$current)) return(xtx_defer("gram_diagonal", list(x, weights), TRUE))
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
        weights <- xtx_as_number(weights)
        checkmate::assert_numeric(weights, len = n)
        if (!is.null(dim(weights)) && length(dim(weights)) != 2L) {
            stop("`weights` must be a vector.", call. = FALSE)
        }
        weights <- as.double(weights)
    }
    out <- if (is.matrix(x)) {
        xtx_dense_gram_diagonal(x, weights)
    } else {
        J <- as_jac(x)
        st <- xtx_struct_single(J, weights)
        g <- if (!is.null(st)) xtx_struct_gram_diag(st, weights)
        g %||%
            if (jac_kernel_ok(J)) {
                .Call(C_xtx_jac_gram_diag, J, weights, NULL, design_threads())
            } else {
                xtx_dense_gram_diagonal(as.matrix(J), weights)
            }
    }
    out <- as.vector(out)
    names(out) <- colnames(x)
    out
}

## Keep matrix-free callers bounded to one column of temporary products.
xtx_dense_gram_diagonal <- function(x, weights) {
    vapply(seq_len(ncol(x)), function(j) {
        v <- as.double(x[, j])
        sum(v * (if (is.null(weights)) v else weights * v))
    }, 0)
}

## A plain design with a safe row scale (xtx_struct_single()) and weights
## within range: the sums of s^2 w N^2 by cell, N the numeric product of a
## term, then the squared contrasts. Each column of a design is one product
## of its components' values, so its square is the product of their squares.
## NULL when a sum is not finite.
xtx_struct_gram_diag <- function(st, w) {
    ww <- if (!is.null(st$scale)) xtx_scale_product(st$scale, st$scale, w) else w
    ww <- xtx_row_vector(ww, nrow(st$design))
    out <- .Call(C_xtx_struct_gram_diag, st$design, ww, design_threads())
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
    out <- xtx_sql_colsums(xtx_remote_squared(x), NULL, wsql, FALSE, diagonal = TRUE)
    names(out) <- x$colnames
    out
}

xtx_remote_squared <- function(D) {
    sq <- function(m) if (is.null(m) || inherits(m, "xtx_cmap")) m else m * m
    D$sql_terms <- lapply(D$sql_terms, function(t) {
        ## The Gram generator squares the scaled numeric product once
        ## per part, before the squared contrasts are applied.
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
