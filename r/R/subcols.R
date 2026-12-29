## Column subsets of a design: D[, j] is a design, the columns j of the
## parent design (in memory or remote), kept as the parent and the indices
## of the columns. A separate class (not a design_matrix), so that code
## that reads the fields of a design fails loudly on a subset instead of
## reading NULL. Every operation goes to the parent:
##
## * results that are column by column (crossprod(), colSums(), the
##   statistics within groups, xtx_augmented_gram()) are those of the parent at
##   the selected columns: each entry depends on its own columns only, so
##   they are exact;
## * quadratic_diagonal() lists the selected row entries only, and can
##   aggregate repeated rows and columns of V before the product;
## * %*%, rowSums() and rowMeans() take coefficients that are zero for the other
##   columns. In memory, a row where another column is not finite would get
##   0 * Inf = NaN where the dense X[, j] has none: those rows (rows that are
##   not finite in the parent, then checked on its dense rows) are computed
##   from their dense rows, found once and kept, a block at a time.
##   With a repeated column, the
##   coefficients summed over it could overflow or lose a NaN unless they
##   and the parent are within range: otherwise every row is computed from
##   its dense row (xtx_sub_dense_only()). Remotely, the product skips
##   the terms whose coefficients are all zero (xtx_sql_predict() with
##   `select`, as xtx_p_columns() does); remote designs keep only the
##   promise of the algebra for non-finite values.
##
## The fields are named so that `$`, which matches names partially on a
## list, never takes one of them for a field of a design (`x$p`, `x$s...`).

setOldClass("xtx_sub")

xtx_is_sub <- function(x) inherits(x, "xtx_sub")
xtx_sub_of <- function(x) .subset2(x, "sub_of")
xtx_sub_cols <- function(x) .subset2(x, "sub_cols")
xtx_unsub <- function(x) if (xtx_is_sub(x)) xtx_sub_of(x) else x

## A remote design, or a column subset of one.
xtx_is_remote <- function(x) inherits(xtx_unsub(x), "xtx_remote")

## The columns `cols` (positive indices, repeats allowed) of design x: x
## itself when they are all its columns in order. A subset of a subset is a
## subset of the parent.
xtx_sub <- function(x, cols) {
    if (xtx_is_sub(x)) {
        cols <- xtx_sub_cols(x)[cols]
        x <- xtx_sub_of(x)
    }
    cols <- as.integer(cols)
    if (identical(cols, seq_len(ncol(x)))) {
        return(x)
    }
    structure(list(sub_of = x, sub_cols = cols, sub_env = new.env(parent = emptyenv())), class = "xtx_sub")
}

## Coefficients B (one per selected column: a vector, or a matrix with one
## row per selected column) as coefficients of the parent: zero for the
## other columns; a repeated column takes the sum of its coefficients.
xtx_sub_pad <- function(x, B) {
    cols <- xtx_sub_cols(x)
    Bm <- if (is.matrix(B)) B else matrix(B, ncol = 1L)
    if (nrow(Bm) != length(cols)) {
        stop("non-conformable arguments", call. = FALSE)
    }
    if (!is.numeric(Bm)) {
        stop("non-numeric coefficients", call. = FALSE)
    }
    storage.mode(Bm) <- "double"
    out <- .Call(C_xtx_sub_collapse, ncol(xtx_sub_of(x)), cols, Bm, FALSE)
    colnames(out) <- colnames(Bm)
    if (is.matrix(B)) out else out[, 1L]
}

## In memory: the rows where a column of the parent that is not selected is
## not finite (see the top of the file). Found once, kept with the subset.
xtx_sub_bad <- function(x) {
    env <- .subset2(x, "sub_env")
    if (!is.null(env$bad)) {
        return(env$bad)
    }
    P <- xtx_sub_of(x)
    cols <- xtx_sub_cols(x)
    other <- setdiff(seq_len(ncol(P)), cols)
    cand <- if (length(other)) which(!finite_rows(P)) else integer()
    hit <- logical(length(cand))
    xtx_sub_blocks(x, cand, function(r, Xc, pos) {
        hit[pos] <<- rowSums(!is.finite(Xc[, other, drop = FALSE])) > 0
    })
    env$bad <- cand[hit]
    env$bad
}

## f(r, Xc, pos) for the rows `rows` of the parent of x, about 2 MiB at a
## time: r = rows[pos], Xc their dense rows (all the parent's columns).
xtx_sub_blocks <- function(x, rows, f, output_width = 0L) {
    P <- xtx_sub_of(x)
    step <- .Call(C_xtx_repair_rows, max(ncol(P), ncol(x), output_width))
    for (k in seq(1L, length.out = ceiling(length(rows) / step), by = step)) {
        pos <- k:min(length(rows), k + step - 1L)
        r <- rows[pos]
        f(r, unname(as.matrix(P[r, ])), pos)
    }
}

## Must every row be computed from its dense row? With a repeated column, the
## product of the parent sums its coefficients first: only when that cannot
## overflow or change a NaN (coefficients within [1e-100, 1e100], the
## parent's entries within the bounds of the structured kernels or, dense,
## within [1e-100, 1e100], with safe scales). The scaled entries are then
## within 1e+-150 and x b within 1e+-250; the quadratic diagonal (`quad`)
## squares them, so it also needs s^2 |V| within [1e-100, 1e100], for x s V
## s x within 1e+-300.
xtx_sub_dense_only <- function(x, operand, quad = FALSE) {
    if (!anyDuplicated(xtx_sub_cols(x))) {
        return(FALSE)
    }
    if (!xtx_sub_bounded(x)) {
        return(TRUE)
    }
    scales <- if (quad) xtx_sub_bounded(x, scales = TRUE)
    !xtx_safe_product(operand, scales)
}

## Are the parent's entries and scales within range (above)? With `scales`,
## the range of the non-zero magnitudes of its row scales (1 for none).
xtx_sub_bounded <- function(x, scales = FALSE) {
    env <- .subset2(x, "sub_env")
    if (is.null(env$bounded)) {
        terms <- xtx_terms(xtx_sub_of(x))
        env$bounded <- all(vapply(
            terms,
            function(t) {
                d <- t$design
                xtx_safe_scale(t$scale) &&
                    (xtx_struct_ok(d) || (identical(d$path, "dense") && xtx_safe_product(d$dense)))
            },
            logical(1)
        ))
        a <- unlist(lapply(terms, function(t) if (is.null(t$scale)) 1 else abs(t$scale)))
        a <- a[a != 0]
        env$scales <- if (length(a)) range(a) else c(1, 1)
    }
    if (scales) env$scales else env$bounded
}

## x %*% B for a subset x: the product of the parent with the coefficients
## padded with zeros (remotely, without the terms of zero coefficients),
## with the rows of xtx_sub_bad() from their dense rows (all the rows, when
## xtx_sub_dense_only()).
xtx_sub_mult <- function(x, B) {
    P <- xtx_sub_of(x)
    Bm <- if (is.matrix(B)) B else matrix(B, ncol = 1L)
    if (xtx_is_remote(P)) {
        return(xtx_p_mult(P, xtx_sub_pad(x, Bm), select = TRUE))
    }
    cols <- xtx_sub_cols(x)
    if (xtx_sub_dense_only(x, Bm)) {
        if (nrow(Bm) != length(cols)) {
            stop("non-conformable arguments", call. = FALSE)
        }
        ## (the checks of xtx_mult())
        beta <- Bm
        checkmate::assert_matrix(beta, mode = "numeric", any.missing = FALSE)
        checkmate::assert_true(all(is.finite(beta)))
        out <- matrix(0, nrow(P), ncol(Bm)) # (unnamed, as the product of the parent)
        rows <- seq_len(nrow(P))
    } else {
        out <- P %*% xtx_sub_pad(x, Bm)
        rows <- xtx_sub_bad(x)
    }
    xtx_sub_blocks(x, rows, function(r, Xc, pos) out[r, ] <<- Xc[, cols, drop = FALSE] %*% Bm, output_width = ncol(Bm))
    out
}

## Use only the selected entries. Sum repeats first when safe, keeping
## arbitrary scales and non-finite values on the unaggregated path.
xtx_sub_quad <- function(x, V) {
    P <- xtx_sub_of(x)
    cols <- xtx_sub_cols(x)
    storage.mode(V) <- "double"
    remote <- xtx_is_remote(P)
    ## Preserve cancellation order across distinct columns.
    if (length(cols) > 1L && all(cols == cols[1L])) {
        safe <- if (remote) xtx_safe_product(V) else !xtx_sub_dense_only(x, V, quad = TRUE)
        if (safe) {
            V <- .Call(C_xtx_sub_collapse, 1L, rep.int(1L, length(cols)), V, TRUE)
            cols <- cols[1L]
        }
    }
    if (remote) {
        return(xtx_column_label(xtx_remote_quad(xtx_sub(P, cols), V), ".quad"))
    }
    if (!length(cols)) {
        return(numeric(nrow(P)))
    }
    J <- as_jac(P)
    if (jac_kernel_ok(J)) {
        return(do.call(.Call, c(list(C_xtx_jac_quad_sel), jac_args(J), list(cols, V, design_threads()))))
    }
    q <- numeric(nrow(P))
    xtx_sub_blocks(x, seq_len(nrow(P)), function(r, Xc, pos) {
        X <- Xc[, cols, drop = FALSE]
        q[r] <<- rowSums((X %*% V) * X)
    })
    q
}

## A statistic of the parent (a vector, a G x p matrix or a list of them) at
## the selected columns.
xtx_sub_select <- function(out, cols) {
    if (is.list(out) && !is.matrix(out)) {
        return(lapply(out, xtx_sub_select, cols = cols))
    }
    if (is.matrix(out)) out[, cols, drop = FALSE] else out[cols]
}

#' @export
dim.xtx_sub <- function(x) c(nrow(xtx_sub_of(x)), length(xtx_sub_cols(x)))

#' @export
dimnames.xtx_sub <- function(x) {
    dn <- dimnames(xtx_sub_of(x))
    list(dn[[1L]], dn[[2L]][xtx_sub_cols(x)])
}

#' @export
print.xtx_sub <- function(x, ...) {
    d <- dim(x)
    cat(sprintf("<design_matrix: %s rows x %d columns>\n", format(d[1L]), d[2L]))
    cat(sprintf(
        "%d of the %d columns of a %sdesign\n",
        d[2L],
        ncol(xtx_sub_of(x)),
        if (xtx_is_remote(x)) "remote " else ""
    ))
    xtx_print_columns(dimnames(x)[[2L]])
    invisible(x)
}

#' @export
`[.xtx_sub` <- function(x, i, j, ..., drop = FALSE) {
    if (nargs() - as.integer(!missing(drop)) < 3L) {
        stop("Select rows with `x[i, ]` and columns with `x[, j]`.", call. = FALSE)
    }
    P <- xtx_sub_of(x)
    cols <- xtx_sub_cols(x)
    if (!missing(i)) {
        P <- P[i, ]
    }
    if (!missing(j)) {
        cols <- cols[xtx_col_index(j, colnames(x), ncol(x))]
    }
    xtx_sub(P, cols)
}

#' @export
as.matrix.xtx_sub <- function(x, ...) {
    P <- xtx_sub_of(x)
    if (xtx_is_remote(P)) {
        return(as.matrix(as.matrix(P, ...)[, xtx_sub_cols(x), drop = FALSE]))
    }
    xtx_p_columns(P, xtx_sub_cols(x))
}

## (the values of the dense columns, as as.vector() of a matrix)
#' @export
as.vector.xtx_sub <- function(x, mode = "any") as.vector(as.matrix(x), mode)

#' @export
as.ts.xtx_sub <- function(x, ...) stats::as.ts(as.matrix(x), ...)

#' @export
t.xtx_sub <- function(x) structure(list(design = x), class = "xtx_t")

#' @exportS3Method stats::terms
terms.xtx_sub <- function(x, ...) stats::terms(xtx_sub_of(x), ...)

#' @export
`%*%.xtx_sub` <- function(x, y) {
    if (!is.null(xtx_graph_context$current)) {
        return(xtx_defer("%*%", list(x, y)))
    }
    if (!xtx_is_sub(x)) {
        return(xtx_left_mult(x, y))
    }
    if (inherits(y, c("xtx_matrix", "xtx_remote", "xtx_sub", "xtx_column"))) {
        stop("Only `design %*% beta` is supported, with `beta` numeric.", call. = FALSE)
    }
    out <- xtx_sub_mult(x, y)
    if (xtx_is_remote(x)) {
        k <- NCOL(y)
        lab <- if (k == 1L) ".fitted" else colnames(y)
        if (k > 1L && (is.null(lab) || anyNA(lab) || any(lab == "") || anyDuplicated(lab))) {
            lab <- paste0(".fitted", seq_len(k))
        }
        out <- xtx_column_label(out, lab)
    }
    out
}

#' @method crossprod xtx_sub
#' @export
crossprod.xtx_sub <- function(x, y = NULL, ...) {
    if (!is.null(xtx_graph_context$current)) {
        return(xtx_defer_cross(sys.call(), c(list(x), if (!missing(y)) list(y), list(...)), parent.frame()))
    }
    a <- xtx_crossprod_args(sys.call(), c(list(x), if (!missing(y)) list(y), list(...)), parent.frame())
    if (!is.null(a)) {
        return(xtx_crossprod_by(a$x, a$y, a$by, a$groups, a$max_size, a$weights))
    }
    ## a block of the Gram matrix of designs in memory: from the selected
    ## columns when that pays (xtx_sel_pays()), else the columns of the
    ## full product
    if (
        inherits(x, c("xtx_matrix", "xtx_sub")) &&
            !xtx_is_remote(x) &&
            (is.null(y) || (inherits(y, c("xtx_matrix", "xtx_sub")) && !xtx_is_remote(y)))
    ) {
        X <- xtx_unsub(x)
        Y <- if (is.null(y)) NULL else xtx_unsub(y)
        cx <- if (xtx_is_sub(x)) xtx_sub_cols(x)
        cy <- if (is.null(y)) {
            cx
        } else if (xtx_is_sub(y)) {
            xtx_sub_cols(y)
        }
        same <- is.null(Y) || identical(X, Y)
        if (!is.null(Y) && nrow(Y) != nrow(X)) {
            stop("The design matrices must have the same number of rows.", call. = FALSE)
        }
        if (
            xtx_sel_pays(
                X,
                if (same) NULL else Y,
                length(cx %||% seq_len(ncol(X))),
                length(cy %||% seq_len(ncol(Y %||% X))),
                symmetric = same && identical(cx, cy)
            )
        ) {
            out <- xtx_gram_sel(X, if (same) NULL else Y, cx, cy)
            dimnames(out) <- list(colnames(x), colnames(y %||% x))
            return(out)
        }
    }
    if (xtx_is_sub(x)) {
        cx <- xtx_sub_cols(x)
        X <- xtx_sub_of(x)
        if (is.null(y)) {
            return(crossprod(X)[cx, cx, drop = FALSE])
        }
        if (xtx_is_sub(y)) {
            return(crossprod(X, xtx_sub_of(y))[cx, xtx_sub_cols(y), drop = FALSE])
        }
        return(crossprod(X, y)[cx, , drop = FALSE])
    }
    ## y is the subset
    cy <- xtx_sub_cols(y)
    Y <- xtx_sub_of(y)
    if (inherits(x, c("xtx_matrix", "xtx_remote"))) {
        return(crossprod(x, Y)[, cy, drop = FALSE])
    }
    t(crossprod(y, x))
}

#' @export
chooseOpsMethod.xtx_sub <- function(x, y, mx, my, cl, reverse) TRUE

## Arithmetic: scales and combinations of the parents, the same columns.
#' @export
Ops.xtx_sub <- function(e1, e2) {
    if (!is.null(xtx_graph_context$current)) {
        return(xtx_defer(.Generic, if (missing(e2)) list(e1) else list(e1, e2)))
    }
    op <- .Generic
    f <- get(op, envir = baseenv())
    if (nargs() == 1L) {
        return(xtx_sub(f(xtx_sub_of(e1)), xtx_sub_cols(e1)))
    }
    s1 <- xtx_is_sub(e1)
    s2 <- xtx_is_sub(e2)
    is_design <- function(e) inherits(e, c("xtx_matrix", "xtx_remote", "xtx_sub"))
    if (op %in% c("*", "/")) {
        if (is_design(e1) && is_design(e2)) {
            stop(sprintf("`%s` between two design matrices is not supported.", op), call. = FALSE)
        }
        D <- if (s1) e1 else e2
        out <- if (s1) f(xtx_sub_of(e1), e2) else f(e1, xtx_sub_of(e2))
        return(xtx_sub(out, xtx_sub_cols(D)))
    }
    if (op %in% c("+", "-")) {
        out <- xtx_ops_columns(op, e1, e2)
        if (!is.null(out)) {
            return(out)
        }
        if (
            !(s1 && s2) ||
                !identical(xtx_sub_cols(e1), xtx_sub_cols(e2)) ||
                !identical(colnames(xtx_sub_of(e1)), colnames(xtx_sub_of(e2)))
        ) {
            stop(
                sprintf(
                    "`%s` of column subsets needs two designs with the same columns, subset alike: take the columns of the result, `(D1 %s D0)[, j]`.",
                    op,
                    op
                ),
                call. = FALSE
            )
        }
        return(xtx_sub(f(xtx_sub_of(e1), xtx_sub_of(e2)), xtx_sub_cols(e1)))
    }
    stop(sprintf("`%s` is not supported for design matrices.", op), call. = FALSE)
}

#' @export
with.xtx_sub <- function(data, expr, ...) {
    cl <- match.call()
    cl[[1L]] <- quote(with)
    cl$data <- xtx_sub_of(data)
    eval(cl, parent.frame())
}

#' @export
within.xtx_sub <- function(data, expr, ...) {
    cl <- match.call()
    cl[[1L]] <- quote(within)
    cl$data <- xtx_sub_of(data)
    xtx_sub(eval(cl, parent.frame()), xtx_sub_cols(data))
}

#' @export
rowsum.xtx_sub <- xtx_rowsum

#' @method qr xtx_sub
#' @export
qr.xtx_sub <- function(x, tol = 1e-07, ...) {
    if (!xtx_is_remote(x)) {
        return(qr.xtx_matrix(x, tol = tol, ...))
    }
    ## remotely, as qr() of a remote design, without its centering (which
    ## needs the terms) and without a dense fallback
    checkmate::assert_number(tol, lower = 0, finite = TRUE)
    G <- crossprod(x)
    storage.mode(G) <- "double"
    if (!all(is.finite(G))) {
        stop("NA/NaN/Inf in 'x'", call. = FALSE)
    }
    ch <- xtx_qr_chol(x, G, tol)
    if (is.null(ch)) {
        stop("The squares of some entries of the design underflow.", call. = FALSE)
    }
    R <- ch$R
    cn <- colnames(x)
    if (!is.null(cn)) {
        colnames(R) <- cn[ch$pivot]
    }
    xtx_qr_base(structure(list(design = x, R = R, rank = ch$rank, pivot = ch$pivot, tol = tol), class = "xtx_qr"))
}

setMethod("colSums", "xtx_sub", function(x, na.rm = FALSE, dims = 1, ...) {
    if (!is.null(xtx_graph_context$current)) return(xtx_defer("colSums", list(x, na.rm = na.rm, dims = dims, ...), TRUE))
    xtx_no_extra_args("colSums", ...)
    xtx_defaults_only(na.rm, dims)
    colSums(xtx_sub_of(x))[xtx_sub_cols(x)]
})

setMethod("colMeans", "xtx_sub", function(x, na.rm = FALSE, dims = 1, ...) {
    if (!is.null(xtx_graph_context$current)) return(xtx_defer("colMeans", list(x, na.rm = na.rm, dims = dims, ...), TRUE))
    xtx_no_extra_args("colMeans", ...)
    xtx_defaults_only(na.rm, dims)
    colMeans(xtx_sub_of(x))[xtx_sub_cols(x)]
})

setMethod("rowSums", "xtx_sub", function(x, na.rm = FALSE, dims = 1, ...) {
    xtx_no_extra_args("rowSums", ...)
    xtx_defaults_only(na.rm, dims)
    out <- xtx_sub_mult(x, rep(1, ncol(x)))
    if (xtx_is_remote(x)) xtx_column_label(out, ".rowsum") else xtx_sub_rowvec(out, x)
})

setMethod("rowMeans", "xtx_sub", function(x, na.rm = FALSE, dims = 1, ...) {
    xtx_no_extra_args("rowMeans", ...)
    xtx_defaults_only(na.rm, dims)
    out <- xtx_sub_mult(x, rep(1 / ncol(x), ncol(x)))
    if (xtx_is_remote(x)) xtx_column_label(out, ".rowmean") else xtx_sub_rowvec(out, x)
})

## A row-wise result in memory as rowSums() of a design gives it.
xtx_sub_rowvec <- function(out, x) {
    out <- as.vector(out)
    names(out) <- rownames(x)
    out
}

setAs("xtx_sub", "CsparseMatrix", function(from) {
    methods::as(xtx_sub_of(from), "CsparseMatrix")[, xtx_sub_cols(from), drop = FALSE]
})
setAs("xtx_sub", "dgCMatrix", function(from) {
    methods::as(xtx_sub_of(from), "CsparseMatrix")[, xtx_sub_cols(from), drop = FALSE]
})

setMethod("crossprod", signature(x = "sparseMatrix", y = "xtx_sub"), function(x, y = NULL, ...) {
    xtx_crossprod_sparse_only(...)
    if (xtx_is_remote(y)) {
        stop("`crossprod(<sparse matrix>, design)` needs a design in memory.", call. = FALSE)
    }
    xtx_crossprod_sparse(x, xtx_sub_of(y))[, xtx_sub_cols(y), drop = FALSE]
})

## The rows where the selected columns are finite (see finite_rows()).
xtx_sub_finite_rows <- function(x) {
    P <- xtx_sub_of(x)
    cols <- xtx_sub_cols(x)
    if (xtx_is_remote(P)) {
        S <- xtx_p_columns(P, cols)
        return(xtx_column(
            unclass(S)$frame,
            paste(sprintf("COALESCE(isfinite(%s), FALSE)", unclass(S)$sql), collapse = " AND ")
        ))
    }
    fr <- finite_rows(P)
    cand <- which(!fr)
    if (length(cand)) {
        fr[cand] <- rowSums(!is.finite(as.matrix(P[cand, ])[, cols, drop = FALSE])) == 0
    }
    fr
}
