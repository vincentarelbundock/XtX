## The local reducer uses the same column twice in each product.
## It needs one sum per requested column, including repeats.
#' Diagonal of a Gram matrix
#'
#' Compute one weighted or unweighted sum of squares per column without
#' forming the full Gram matrix. The local C reducer checks rounding
#' and overflow as it does for a weighted cross-product. Remote
#' designs sum the squared terms in SQL.
#' @param x A design or a numeric or logical matrix.
#' @param weights Optional weights, one per row, of either sign.
#'   For remote data use a column, column name or SQL expression.
#' @return A numeric vector with one entry per column.
#' @examples
#' X <- design_matrix(~ wt, mtcars)
#' gram_diagonal(X)
#' @export
gram_diagonal <- function(x, weights = NULL) {
    parent <- xtx_unsub(x)
    cols <- if (xtx_is_sub(x)) xtx_sub_cols(x)
    if (inherits(parent, "xtx_remote")) {
        out <- xtx_remote_gram_diag(parent, weights)
        if (is.null(cols)) return(out)
        out <- out[cols]
        names(out) <- colnames(x)
        return(out)
    }
    if (!inherits(parent, "xtx_matrix")) {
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
    out <- xtx_local_gram_diagonal(parent, cols, weights)
    names(out) <- colnames(x)
    out
}

xtx_local_gram_diagonal <- function(x, cols, weights) {
    default <- identical(getOption("matprod"), "default")
    if (inherits(x, "xtx_matrix")) {
        ## Use the dense buffer directly for a whole matrix. A selection
        ## uses the same narrow row view as a selected cross-product.
        if (is.null(cols) && identical(x$path, "dense")) {
            x <- x$dense
        } else if (!jac_kernel_ok(as_jac(x), dense = default)) {
            x <- if (is.null(cols)) xtx_jac_matrix(as_jac(x)) else xtx_p_columns(x, cols)
            cols <- NULL
        }
    }

    ## R resolves NA versus NaN for individual exceptional columns.
    host <- function(j) {
        v <- as.double(if (is.matrix(x)) x[, j] else xtx_p_columns(x, j))
        sum(v * (if (is.null(weights)) v else weights * v))
    }
    if (is.matrix(x) && (!default || is.object(x) || !typeof(x) %in% c("double", "integer", "logical"))) {
        return(vapply(seq_len(ncol(x)), host, 0))
    }
    out <- .Call(C_xtx_jac_gram_diag, x, cols, weights, design_threads())
    if (anyNA(out)) {
        bad <- which(is.na(out))
        out[bad] <- vapply(if (is.null(cols)) bad else cols[bad], host, 0)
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
        if (!is.null(t$C)) t$C <- t$C * t$C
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
