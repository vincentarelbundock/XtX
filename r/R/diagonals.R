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
    if (xtx_is_sub(x)) {
        out <- gram_diagonal(xtx_sub_of(x), weights)[xtx_sub_cols(x)]
        names(out) <- colnames(x)
        return(out)
    }
    if (inherits(x, "xtx_remote")) {
        return(xtx_remote_gram_diag(x, weights))
    }
    if (!inherits(x, "xtx_matrix")) {
        checkmate::assert_matrix(x, mode = if (is.logical(x) && !is.object(x)) "logical" else "numeric")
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
        if (jac_kernel_ok(J)) {
            .Call(C_xtx_jac_gram_diag, J, weights, design_threads())
        } else {
            xtx_dense_gram_diagonal(xtx_jac_matrix(J), weights)
        }
    }
    out <- as.vector(out)
    names(out) <- colnames(x)
    out
}

## Keep matrix-free callers bounded to one column of temporary products.
xtx_dense_gram_diagonal <- function(x, weights) {
    ## Promote before multiplying so a finite sum can survive overflowing terms.
    if (!is.object(x) && (is.integer(x) || is.logical(x))) storage.mode(x) <- "double"
    host <- function(j) {
        v <- as.double(x[, j])
        sum(v * (if (is.null(weights)) v else weights * v))
    }
    if (!is.double(x) || is.object(x) || !identical(getOption("matprod"), "default")) {
        return(vapply(seq_len(ncol(x)), host, 0))
    }
    out <- .Call(C_xtx_jac_gram_diag, x, weights, design_threads())
    if (anyNA(out)) {
        bad <- which(is.na(out))
        out[bad] <- vapply(bad, host, 0)
    }
    out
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
