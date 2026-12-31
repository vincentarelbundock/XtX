## the S3 class, registered for S4 methods (colSums() and friends, as())
#' @importFrom methods setOldClass
NULL
setOldClass("xtx_matrix")


#' @rdname design_methods
#' @param e1,e2 For arithmetic, a `design_matrix`, or a number or numeric vector
#'   for `*` and `/`.
#' @export
Ops.xtx_matrix <- function(e1, e2) {
    if (!is.null(xtx_graph_context$current)) {
        return(xtx_defer(.Generic, if (missing(e2)) list(e1) else list(e1, e2)))
    }
    op <- .Generic
    if (nargs() == 1L) {
        if (op == "+") {
            return(e1)
        }
        if (op == "-") return(xtx_scale(e1, -1))
    } else if (op %in% c("*", "/")) {
        d1 <- inherits(e1, "xtx_matrix")
        d2 <- inherits(e2, "xtx_matrix")
        if (d1 && d2) {
            stop(sprintf("`%s` between two design matrices is not supported.", op), call. = FALSE)
        }
        if (op == "/" && d2) {
            stop("Only `design / number` is supported, with the design first.", call. = FALSE)
        }
        s <- if (d1) e2 else e1
        if (op == "/") {
            s <- 1 / s
        }
        return(xtx_scale(if (d1) e1 else e2, s))
    } else if (op %in% c("+", "-")) {
        if (!inherits(e1, "xtx_matrix") || !inherits(e2, "xtx_matrix")) {
            out <- xtx_ops_columns(op, e1, e2)
            if (!is.null(out)) {
                return(out)
            }
            stop(
                sprintf(
                    "`%s` needs two design matrices, or a design and a numeric vector or matrix with one value or row per row of it.",
                    op
                ),
                call. = FALSE
            )
        }
        t2 <- xtx_terms(e2)
        if (op == "-") {
            t2 <- lapply(t2, function(t) {
                t$scale <- xtx_times(t$scale, -1)
                t
            })
        }
        return(xtx_from_terms(c(xtx_terms(e1), t2)))
    }
    stop(sprintf("`%s` is not supported for design matrices.", op), call. = FALSE)
}

## (a design in memory with a remote column: the design's method, for its
## error)
#' @export
chooseOpsMethod.xtx_matrix <- function(x, y, mx, my, cl, reverse) inherits(y, "xtx_column")

## Is `x` a combination of scaled designs (rather than one plain design)?
xtx_is_comb <- function(x) !is.null(x[["design"]])

## A design matrix as a list of terms, each a plain design and its row scale
## (NULL for 1).
xtx_terms <- function(x) {
    if (!xtx_is_comb(x)) {
        return(list(list(design = x, scale = NULL)))
    }
    out <- list(list(design = x$design, scale = x$scale))
    if (!is.null(x$design2)) {
        out[[2L]] <- list(design = x$design2, scale = x$scale2)
    }
    out
}

## The error for a scale (or the weights of a fit, design_problem() of xtx.fit) that
## is not one value per row of a design of n rows.
xtx_scale_length_msg <- function(n) {
    sprintf("A design matrix can only be scaled by a number or a numeric vector of length %d (one value per row).", n)
}

## scale * s, where a NULL scale is 1 and s is a number or a vector of length n
xtx_times <- function(scale, s) {
    s <- as.double(s)
    if (is.null(scale)) s else scale * s
}

## Row scales or weights (a number, or one value per row; NULL for none) as
## a plain double vector of n values
xtx_row_vector <- function(w, n) {
    if (is.null(w) || is.double(w) && length(w) == n && is.null(attributes(w))) w else rep_len(as.double(w), n)
}

xtx_scale <- function(x, s) {
    n <- nrow(x)
    s <- xtx_as_number(s)
    ## (one column, as D %*% b, has one value per row: no other meaning is possible)
    if (is.matrix(s) && identical(dim(s), c(n, 1L))) dim(s) <- NULL
    if (!is.numeric(s) || !(length(s) %in% c(1L, n)) || !is.null(dim(s))) {
        stop(xtx_scale_length_msg(n), call. = FALSE)
    }
    terms <- lapply(xtx_terms(x), function(t) {
        t$scale <- xtx_times(t$scale, s)
        t
    })
    xtx_from_terms(terms)
}

xtx_from_terms <- function(terms) {
    if (length(terms) > 2L) {
        stop("A design matrix can combine at most two designs.", call. = FALSE)
    }
    t1 <- terms[[1L]]
    if (length(terms) == 1L && is.null(t1$scale)) {
        return(t1$design)
    }
    t2 <- if (length(terms) == 2L) terms[[2L]] else list(design = NULL, scale = NULL)
    xtx_combine(t1$design, t1$scale, t2$design, t2$scale)
}

## Row i is scale[i] * x1_i + scale2[i] * x2_i, for plain designs x1 and x2
## (x2 optional) with the same rows and columns.
xtx_combine <- function(design, scale = NULL, design2 = NULL, scale2 = NULL) {
    if (
        !is.null(design2) &&
            (nrow(design2) != nrow(design) || !identical(colnames(design2), colnames(design)))
    ) {
        stop("The design matrices must have the same rows and columns.", call. = FALSE)
    }
    structure(
        list(design = design, scale = scale, design2 = design2, scale2 = scale2, cache = new.env(parent = emptyenv())),
        class = "xtx_matrix"
    )
}

## the dense matrix of a combination
xtx_comb_dense <- function(x) {
    if (jac_kernel_ok(x)) {
        J <- .Call(C_xtx_jac_dense, x, design_threads())
        ## with a NaN anywhere, use R's arithmetic, whose NaN payloads
        ## (NA or NaN) the kernel cannot guarantee to reproduce
        if (is.null(attr(J, "xtx_nan"))) {
            dimnames(J) <- dimnames(x$design)
            return(J)
        }
    }
    X <- as.matrix(x$design)
    J <- if (is.null(x$scale)) X else x$scale * X
    if (!is.null(x$design2)) {
        X2 <- as.matrix(x$design2)
        J <- J + (if (is.null(x$scale2)) X2 else x$scale2 * X2)
    }
    attributes(J) <- attributes(X)[c("dim", "dimnames")]
    J
}

## Can the C kernels handle this object? Otherwise use dense algebra.
kernel_ok <- function(d) {
    if (is.null(d$setup)) {
        return(FALSE)
    }
    s <- d$setup
    ## (a property of the set-up: cached where its designs share it)
    xtx_memo(attr(s, "xtx_shared"), "kernel_ok",
             s$nterms == 0L || max(colSums((s$factors != 0) & (s$columns != 0))) <= 31L)
}

## `value`, evaluated once and kept in the environment `cache` under `key`
## (NULL: not kept). For values that are never NULL.
xtx_memo <- function(cache, key, value) {
    if (is.null(cache)) value else cache[[key]] %||% (cache[[key]] <- value)
}

as_jac <- function(x) {
    if (xtx_is_comb(x)) {
        return(x)
    }
    J <- xtx_combine(x)
    J$cache <- x$cache # a design's groups are those of its plain combination
    J
}

jac_kernel_ok <- function(J) {
    kernel_ok(J$design) && (is.null(J$design2) || kernel_ok(J$design2))
}


## The matrix of J, not a copy of it when J is a dense design.
xtx_jac_matrix <- function(J) {
    d <- J$design
    if (is.null(J$design2) && is.null(J$scale) && identical(d$path, "dense") && is.double(d$dense)) d$dense else as.matrix(J)
}

## X %*% B for a design matrix: an n x K matrix.
xtx_mult <- function(x, beta) {
    p <- ncol(x)
    beta <- xtx_as_number(beta)
    if (is.matrix(beta)) {
        checkmate::assert_matrix(beta, mode = "numeric", nrows = p, any.missing = FALSE)
    } else {
        checkmate::assert_numeric(beta, len = p, any.missing = FALSE)
    }
    checkmate::assert_true(all(is.finite(beta)))
    B <- beta
    if (!is.matrix(B)) {
        B <- matrix(B, ncol = 1L)
    }
    storage.mode(B) <- "double"
    J <- as_jac(x)
    ## Scale into a small BLAS buffer before multiplying, preserving the
    ## rounding of each scaled entry even for nearly cancelling columns.
    if (
        is.null(J$design2) &&
            is.double(J$scale) &&
            identical(J$design$path, "dense") &&
            is.double(J$design$dense) &&
            !is.object(J$design$dense) &&
            !is.object(B) &&
            identical(getOption("matprod"), "default")
    ) {
        out <- .Call(C_xtx_scaled_dense_mult, J$design$dense, J$scale, B)
        if (!is.null(out)) {
            if (!is.null(colnames(beta))) colnames(out) <- colnames(beta)
            return(out)
        }
    }
    out <- NULL
    if (!is.null(st <- xtx_struct_single(J, B))) {
        ## (the scale is applied after the product: within the bounds no
        ## order overflows, see xtx_safe_product())
        out <- xtx_struct_mult(st$design, B)
        if (!is.null(st$scale)) out <- st$scale * out
    }
    if (!is.null(out)) {
        ## done
    } else if (!jac_kernel_ok(J)) {
        out <- xtx_jac_matrix(J) %*% B
    } else {
        g <- xtx_dedup_groups(J, cost = xtx_row_cost(J) * ncol(B))
        out <- .Call(C_xtx_jac_mult, J, B, if (is.null(g)) NULL else g$first, design_threads())
        if (!is.null(g)) out <- out[g$map, , drop = FALSE]
    }
    out <- unname(out)
    if (!is.null(colnames(beta))) colnames(out) <- colnames(beta)
    out
}

## Logical values as 0 and 1, as base R takes them in a product.
xtx_as_number <- function(x) {
    if (is.logical(x)) storage.mode(x) <- "double"
    x
}

## t(X) %*% W: a p x K matrix.
xtx_crossprod <- function(x, w) {
    n <- nrow(x)
    w <- xtx_as_number(w)
    if (is.matrix(w)) {
        checkmate::assert_matrix(w, mode = "numeric", nrows = n, .var.name = "y")
    } else {
        checkmate::assert_numeric(w, len = n, .var.name = "y")
    }
    J <- as_jac(x)
    W <- w
    if (!is.double(W)) {
        storage.mode(W) <- "double"
    }
    st <- xtx_struct_single(J, W)
    out <- NULL
    if (!is.null(st)) {
        ## The scale moves to the weights within the existing bounds.
        ## C accepts a vector directly. Preserve reshaping for classed
        ## inputs and arrays with non-matrix dimensions.
        sW <- if (is.null(st$scale)) W else st$scale * W
        if (!is.matrix(sW) && (is.object(sW) || !is.null(dim(sW)))) {
            dim(sW) <- c(n, 1L)
        }
        out <- xtx_struct_xty(st$design, sW)
    }
    if (is.null(out) && !is.matrix(W)) {
        dim(W) <- c(n, 1L)
    }
    out <- out %||%
        if (jac_kernel_ok(J)) {
            xtx_crossprod_kernel(J, W)
        } else {
            crossprod(xtx_jac_matrix(J), W)
        }
    dimnames(out) <- list(colnames(x), colnames(w))
    out
}

## With group codes, accumulate each column of W separately for each group.
xtx_crossprod_kernel <- function(J, W, codes = NULL, G = 1L) {
    g <- xtx_dedup_groups(J, codes, cost = xtx_row_cost(J) * ncol(W))
    first <- NULL
    if (!is.null(g)) {
        W <- rowsum(W, g$map, reorder = TRUE)
        first <- g$first
        if (!is.null(codes)) codes <- codes[first]
    }
    .Call(C_xtx_jac_crossprod, J, W, codes, G, first, design_threads())
}

## The codes 1..G of a vector of groups, in the order of rowsum(): the
## sorted values that occur. Integer codes 1..G with every code present are
## their own codes: no unique(), sort() or match(), and their counts (rows
## per group) come with them.
xtx_vector_codes <- function(group) {
    n <- length(group)
    if (is.integer(group) && n > 0L) {
        r <- range(group, na.rm = FALSE)
        if (!anyNA(r) && r[1L] == 1L && r[2L] <= n) {
            counts <- tabulate(group, nbins = r[2L])
            if (all(counts > 0L)) return(list(codes = group, levels = seq_len(r[2L]), counts = counts))
        }
    }
    ugroup <- sort(unique(group), na.last = TRUE, method = "quick")
    list(codes = xtx_match_values(group, ugroup), levels = ugroup)
}

## match() compares dates and times by their text, which loses the fraction
## of a day (or a second): compare the numbers.
xtx_match_values <- function(x, table) {
    number <- function(v) if (inherits(v, c("Date", "POSIXct", "difftime"))) as.double(unclass(v)) else v
    if (identical(class(x), class(table))) match(number(x), number(table)) else match(x, table)
}

## The G x p sums of the columns of design x (an xtx_matrix: plain, scaled,
## or a combination of two) within the groups of codes 1..G (no
## NA), without dimension names; groups without rows are zero.
xtx_group_sums_codes <- function(x, codes, G) {
    n <- nrow(x)
    dense <- xtx_group_sums_dense(x, codes, G)
    if (!is.null(dense)) {
        return(unname(dense))
    }
    J <- as_jac(x)
    if (!jac_kernel_ok(J)) {
        X <- as.matrix(x)
        if (is.integer(X) || is.logical(X)) {
            storage.mode(X) <- "double"
        }
        out <- matrix(0, G, ncol(X))
        out[sort(unique(codes)), ] <- base::rowsum(X, codes)
        return(unname(out))
    }
    ## a design with scaled rows: the scale is a weight, so that rows with
    ## the same inputs but different weights can still be grouped
    w <- 1
    if (is.null(J$design2) && !is.null(J$scale)) {
        w <- J$scale
        J <- as_jac(J$design)
    }
    out <- NULL
    ## A plain design within the bounds of the structured kernels: the
    ## sums by column and group in one pass over the columns (the kernel
    ## of xtx_p_colsums_groups()), whatever the number of entries per row.
    ## The row kernel below visits each entry of each row, which costs
    ## several times more when rows are dense (numeric variables).
    if (is.null(J$design2) && is.null(J$scale) && xtx_colsums_struct_ok(J$design, G) && xtx_safe_scale(w)) {
        ws <- if (!identical(w, 1)) xtx_row_vector(w, n)
        out <- xtx_gsums_memory(J$design, ws, list(list(G = G, codes = codes)))[[1L]]
    }
    ## A combination of two designs (D1 - D0, the Jacobian of a
    ## contrast): the sum of its scaled parts, each by the structured
    ## kernel when the part alone would take it.
    if (is.null(out) && !is.null(J$design2)) {
        tx <- xtx_terms(x)
        part_ok <- function(t) xtx_colsums_struct_ok(t$design, G)
        if (all(vapply(tx, part_ok, NA)) && xtx_can_fold(J$scale, J$scale2)) {
            out <- Reduce(
                `+`,
                lapply(tx, function(t) {
                    xtx_gsums_memory(t$design, xtx_row_vector(t$scale, n), list(list(G = G, codes = codes)))[[1L]]
                })
            )
        }
    }
    if (is.null(out)) {
        W <- matrix(w, nrow = n, ncol = 1L)
        out <- t(xtx_crossprod_kernel(J, W, codes, G))
    }
    unname(out)
}

## Sums by group for dense-backed designs. One thread accumulates a plain
## matrix in row order, including when large values cancel. For scaled and
## combined designs, a sparse indicator carries each term's row scales so
## the product reads the dense matrix without making a scaled copy.
xtx_group_sums_dense <- function(x, codes, G) {
    if (!inherits(x, "xtx_matrix")) {
        return(NULL)
    }
    if (identical(x$path, "dense") && is.double(x$dense) && !is.object(x$dense)) {
        return(.Call(C_xtx_fe_gsum, codes, as.integer(G), x$dense, 1L))
    }
    terms <- xtx_terms(x)
    if (!all(vapply(terms, function(t) identical(t$design$path, "dense"), NA))) {
        return(NULL)
    }
    n <- nrow(x)
    out <- NULL
    for (t in terms) {
        X <- t$design$dense
        if (!is.double(X)) {
            storage.mode(X) <- "double"
        }
        W <- Matrix::sparseMatrix(i = seq_len(n), j = codes, x = xtx_row_vector(t$scale %||% 1, n), dims = c(n, G))
        S <- as.matrix(Matrix::crossprod(W, X))
        out <- if (is.null(out)) S else out + S
    }
    out
}

xtx_defaults_only <- function(na.rm = FALSE, dims = 1) {
    if (!isFALSE(na.rm)) {
        stop("`na.rm = TRUE` is not supported for design matrices.", call. = FALSE)
    }
    if (!identical(dims, 1) && !identical(dims, 1L)) {
        stop("Only `dims = 1` is supported for design matrices.", call. = FALSE)
    }
}

xtx_col_sums <- function(x) {
    ## a structured design sums its columns in place (one pass over each
    ## variable): unscaled, without a vector of ones to read; scaled, with
    ## its scale as the other operand (s * x, as t(s * X) %*% 1 has it)
    st <- xtx_struct_single(as_jac(x))
    if (!is.null(st)) {
        out <- xtx_struct_xty(st$design, xtx_row_vector(st$scale, nrow(x)))[, 1L]
        names(out) <- colnames(x)
        return(out)
    }
    out <- xtx_crossprod(x, rep(1, nrow(x)))[, 1L]
    names(out) <- colnames(x)
    out
}

xtx_row_sums <- function(x) {
    out <- xtx_mult(x, rep(1, ncol(x)))[, 1L]
    names(out) <- rownames(x)
    out
}

## Extra arguments to colSums() and friends of a design are an error, never
## ignored: colSums(D, group = g) was once a grouped sum.
xtx_no_extra_args <- function(fun, ...) {
    if (!...length()) {
        return(invisible())
    }
    ex <- as.list(substitute(list(...)))[-1L]
    nm <- names(ex) %||% rep("", length(ex))
    if ("group" %in% nm && fun %in% c("colSums", "colMeans")) {
        stop(
            sprintf(
                "`group` is not supported: use design_statistic(x, \"%s\", by = group).",
                if (fun == "colSums") "sum" else "mean"
            ),
            call. = FALSE
        )
    }
    bad <- if (nzchar(nm[1L])) nm[1L] else paste(deparse(ex[[1L]]), collapse = " ")
    stop(sprintf("unused argument: `%s`.", bad), call. = FALSE)
}

#' @rdname design_methods
#' @importFrom methods setMethod
#' @export
setMethod("colSums", "xtx_matrix", function(x, na.rm = FALSE, dims = 1, ...) {
    if (!is.null(xtx_graph_context$current)) return(xtx_defer("colSums", list(x, na.rm = na.rm, dims = dims, ...), TRUE))
    xtx_no_extra_args("colSums", ...)
    xtx_defaults_only(na.rm, dims)
    xtx_col_sums(x)
})

#' @rdname design_methods
#' @export
setMethod("colMeans", "xtx_matrix", function(x, na.rm = FALSE, dims = 1, ...) {
    if (!is.null(xtx_graph_context$current)) return(xtx_defer("colMeans", list(x, na.rm = na.rm, dims = dims, ...), TRUE))
    xtx_no_extra_args("colMeans", ...)
    xtx_defaults_only(na.rm, dims)
    xtx_col_sums(x) / nrow(x)
})

#' @rdname design_methods
#' @export
setMethod("rowSums", "xtx_matrix", function(x, na.rm = FALSE, dims = 1, ...) {
    xtx_no_extra_args("rowSums", ...)
    xtx_defaults_only(na.rm, dims)
    xtx_row_sums(x)
})

#' @rdname design_methods
#' @export
setMethod("rowMeans", "xtx_matrix", function(x, na.rm = FALSE, dims = 1, ...) {
    xtx_no_extra_args("rowMeans", ...)
    xtx_defaults_only(na.rm, dims)
    xtx_row_sums(x) / ncol(x)
})

## V is finite and need not be symmetric. The dense
## columns go through a triangular matrix product by blocks of rows, and the
## factors through tables of their levels: the dense computation up to
## rounding, with NA and NaN in the same places. A row's last bits can
## depend on its place in a block, and on the threads of the BLAS. For a
## remote design, a lazy column.
#' Diagonal of a row-wise quadratic form
#'
#' Compute the diagonal of X V X' without constructing the square result.
#' Use this with `x %*% b` inside [design_fuse()] to share prediction work.
#' @param x A design or numeric matrix.
#' @param V A finite square numeric matrix with one row per column of `x`.
#' @param factor In memory, supply a finite nonsingular upper triangular R
#'   instead of `V`. Compute squared row norms of `x[, pivot] %*% solve(R)`
#'   by blocked triangular solves. Use `chol(A)` for the inverse of a positive
#'   definite A, or `qr.R(q)` with `pivot = q$pivot` after checking full rank.
#'   No numerical rank test is applied. Designs with repeated factor levels
#'   can be faster with `V`.
#' @param pivot Optional one-based column permutation. Defaults to the pivot
#'   attribute of `factor` if present, otherwise the original order.
#' @return A numeric vector, or a lazy column for a remote design.
#' @examples
#' X <- design_matrix(~ wt, mtcars)
#' quadratic_diagonal(X, diag(2))
#' quadratic_diagonal(X, factor = chol(crossprod(X)))
#' @export
quadratic_diagonal <- function(x, V = NULL, factor = NULL, pivot = NULL) {
    if (!is.null(factor)) {
        if (!is.null(V)) stop("Supply only one of V and factor.")
        if (!is.null(xtx_graph_context$current)) {
            return(xtx_defer("quadratic_diagonal", list(x, factor = factor, pivot = pivot)))
        }
        if (xtx_is_remote(x)) stop("factor requires an in-memory design.")
        reuse <- getOption("xtx.dedup", "auto")
        groups <- if (isFALSE(reuse)) FALSE
        cache <- NULL
        if (inherits(x, "xtx_matrix") || xtx_is_sub(x)) {
            if (xtx_is_sub(x) || xtx_is_comb(x)) {
                x <- as.matrix(x)
            } else if (identical(x$path, "dense")) {
                x <- x$dense
            } else if (!kernel_ok(x)) {
                x <- as.matrix(x)
            } else if (!isFALSE(reuse)) {
                cache <- x$cache
                groups <- if (isTRUE(reuse)) xtx_dedup_groups(as_jac(x)) else cache$groups
            }
        }
        if (!inherits(x, "xtx_matrix")) {
            checkmate::assert_matrix(x, mode = "numeric")
            storage.mode(x) <- "double"
        }
        p <- ncol(x)
        checkmate::assert_matrix(factor, mode = "numeric", nrows = p, ncols = p)
        storage.mode(factor) <- "double"
        rank <- attr(factor, "rank", exact = TRUE)
        if (!is.null(rank) && rank < p) stop("factor is rank deficient.")
        if (is.null(pivot)) pivot <- attr(factor, "pivot", exact = TRUE)
        if (!is.null(pivot)) {
            checkmate::assert_integerish(pivot, lower = 1, upper = p, len = p, any.missing = FALSE, tol = 0)
            pivot <- as.integer(pivot) - 1L
        }
        ans <- .Call(C_xtx_factor_diagonal, x, factor, pivot, design_threads(), groups)
        if (!is.list(ans)) return(ans)
        ## Save a newly proven partition for other operations on this design.
        if (!is.null(cache)) cache$groups <- list(map = ans[[2L]], first = ans[[3L]])
        return(ans[[1L]])
    }
    if (!is.null(pivot)) stop("pivot requires factor.")
    if (!is.null(xtx_graph_context$current)) return(xtx_defer("quadratic_diagonal", list(x, V)))
    if (xtx_is_sub(x)) {
        checkmate::assert_matrix(V, mode = "numeric", nrows = ncol(x), ncols = ncol(x), any.missing = FALSE)
        checkmate::assert_true(all(is.finite(V)))
        return(xtx_sub_quad(x, V))
    }
    if (!inherits(x, c("xtx_matrix", "xtx_remote"))) {
        checkmate::assert_matrix(x, mode = "numeric")
    }
    p <- ncol(x)
    checkmate::assert_matrix(V, mode = "numeric", nrows = p, ncols = p, any.missing = FALSE)
    checkmate::assert_true(all(is.finite(V)))
    ## a plain matrix: the dense computation, without wrapping
    if (is.matrix(x)) {
        storage.mode(V) <- "double"
        return(xtx_dense_quad(x, V))
    }
    ## a vector in memory, a remote column (design_column) remotely
    if (inherits(x, "xtx_remote")) {
        return(xtx_column_label(xtx_p_quad(x, V), ".quad"))
    }
    xtx_p_output(x, list(.quad = xtx_p_quad(x, V)), memory = function(d) d$.quad)
}

## diag(x V x') of a matrix: the core's product by blocks of rows, or, for
## values out of its bounds, the products as written.
xtx_dense_quad <- function(x, V) {
    .Call(C_xtx_dense_quad, x, V, design_threads()) %||% unname(rowSums((x %*% V) * x))
}

## Groups of identical rows (same bits in every input of the row), or NULL.
##
## Option `xtx.dedup`: FALSE (never), TRUE (always) or "auto".
## Groups are computed once per object and cached (the object's inputs never
## change). In "auto" mode the search is made only when it pays for itself:
## with `cost` the work of the kernel per row (in the units of
## xtx_row_cost()), U distinct rows save (n - U) * cost and the search costs
## n * xtx_dedup_hash_cost(U) (see there), so it pays when U is below
## xtx_dedup_limit(n, cost). U is not known before the search;
## xtx_dedup_bound_below() bounds it from above by the product of the
## distinct values of each input (cheap, and cached per column), and the
## search is made when that bound is below the limit. Rows that repeat
## although every input has many values (continuous variables that repeat
## together) are then missed: the results are the same bit for bit with or
## without groups, only slower. Groups derived from those of the designs
## (xtx_groups_from_designs(), no search) are used when they are below the
## limit.
xtx_dedup_groups <- function(J, group = NULL, cost = Inf) {
    mode <- getOption("xtx.dedup", "auto")
    if (isFALSE(mode)) {
        return(NULL)
    }
    always <- isTRUE(mode)
    cache <- J$cache
    g <- cache$groups
    if (is.null(g)) {
        limit <- if (always) Inf else xtx_dedup_limit(nrow(J), cost)
        g <- xtx_groups_from_designs(J)
        if (!is.null(g)) {
            if (length(g$first) >= limit) {
                return(NULL)
            }
        } else {
            if (!always && !xtx_dedup_bound_below(J, limit)) {
                return(NULL)
            }
            g <- .Call(C_xtx_row_groups, J)
            names(g) <- c("map", "first")
        }
        if (!is.null(cache)) cache$groups <- g
    }
    if (!is.null(group)) {
        ## patterns within groups: combine the cached ids with the group codes
        if (anyNA(group)) group[is.na(group)] <- 0L
        g <- xtx_regroup(g$map, length(g$first), as.integer(group), max(1L, group))
    }
    g
}

## Combine integer partitions in first-appearance order. A Cartesian key
## stored in a double can lose low bits when both id ranges are large.
xtx_regroup <- function(map, levels, other = NULL, other_levels = NULL) {
    g <- .Call(C_xtx_regroup, map, other, as.integer(c(levels, other_levels)))
    names(g) <- c("map", "first")
    g
}

## A Jacobian's groups from the cached groups of its designs: rows in the
## same group of every design, whose scales also have the same bits, give
## the same Jacobian row. NULL when the designs have no cached groups or a
## scale differs within a group (the caller then hashes the Jacobian).
xtx_groups_from_designs <- function(J) {
    if (!xtx_is_comb(J) || identical(J$cache, J$design$cache)) {
        return(NULL)
    }
    g1 <- J$design$cache$groups
    if (is.null(g1)) {
        return(NULL)
    }
    if (!is.null(J$design2)) {
        g2 <- J$design2$cache$groups
        if (is.null(g2)) {
            return(NULL)
        }
        g1 <- xtx_regroup(g1$map, length(g1$first), g2$map, length(g2$first))
    }
    for (s in list(J$scale, J$scale2)) {
        if (
            length(s) > 1L &&
                !identical(s, s[g1$first][g1$map], num.eq = FALSE, single.NA = FALSE)
        ) {
            return(NULL)
        }
    }
    g1
}

## The cost of the search for identical rows per row (hashing the row,
## confirming the match, and expanding the results by the map) when U rows
## are distinct, in units of the `cost` that callers of xtx_dedup_groups()
## give: the entries of the row kernels (xtx_row_cost()), squared for
## quadratic_diagonal() and the Gram product. It grows with the hash table
## (U) as it leaves the caches. Measured in December 2026 on one core of
## an x86-64 machine (taskset, one thread, little other load), with 1e6
## rows and U from 50 to 1e6, against the quadratic row kernel
## (C_xtx_jac_predict), in ns per row for the search and per unit of `cost`
## for the kernel:
##   U                 1e3   3e3   1e4   2e4   5e4   1e5   2e5  4.3e5  1e6
##   ~ x1 * f, search    8    11    10    13    16    19    25    39    31
##     H (kernel 3.4) 2.4   3.3   3.0   3.9   4.8   5.7   7.4  11.4   9.2
##   ~ poly(x1, 3) * f  13    17    22    29    33    38    44    65    48
##     H (kernel 1.4) 9.4  11.8  15.4  20.3  23.8  27.0  31.7  46.9  34.1
## (search 8 to 16 ns per row below 1e3 as well; at 3e5 rows the same
## curve). The search cost rises smoothly with log U rather than in one
## step, and the kernel's cost per unit of `cost` depends on the width of
## the rows (its work per row is spread over more entries), so H is taken
## from the wider design, which is the larger: the points below (rounded;
## below 1e3 the largest value measured there, 11 at U = 60), interpolated
## linearly in log10(U), constant beyond the ends.
## (Under heavy load from other processes the search was up to ten times
## slower and the kernel much less: H is then underestimated.)
xtx_dedup_cost_points <- list(
    log10U = log10(c(1e3, 3e3, 1e4, 2e4, 5e4, 1e5, 2e5, 4.3e5)),
    H = c(11, 12, 15, 20, 24, 27, 32, 47)
)
xtx_dedup_hash_cost <- function(U) {
    x <- xtx_dedup_cost_points$log10U
    H <- xtx_dedup_cost_points$H
    u <- log10(max(U, 1))
    k <- findInterval(u, x)
    if (k == 0L) {
        return(H[1L])
    }
    if (k == length(x)) {
        return(H[k])
    }
    H[k] + (H[k + 1L] - H[k]) * (u - x[k]) / (x[k + 1L] - x[k])
}

## Return the first integer pattern count that fails the strict savings
## test, or zero when even one pattern would not pay. The right side
## decreases as U increases. Searching integer counts avoids a tolerance
## or iteration budget and keeps the boundary exact for all callers.
xtx_dedup_limit <- function(n, cost) {
    pays <- function(U) U < n * (1 - xtx_dedup_hash_cost(U) / cost)
    if (n <= 1 || !pays(1)) return(0)
    lo <- 1
    hi <- as.double(n)
    while (hi - lo > 1) {
        mid <- floor((lo + hi) / 2)
        if (pays(mid)) lo <- mid else hi <- mid
    }
    hi
}

## Is the number of distinct rows of the inputs of J certainly below
## `limit`? The rows have at most as many patterns as the product of the
## distinct values of each input: the factors (their levels, and NA), the
## numeric variables (the distinct rows of each one's values, by their
## bits: a double column with 50 values counts 50) and the row scales of a
## combination. Inputs that two designs of a combination share count once.
## Each count stops as soon as it shows that the product reaches the limit
## (it is then a lower bound), and is cached (xtx_distinct_count()).
xtx_dedup_bound_below <- function(J, limit) {
    if (!(limit > 1)) {
        return(FALSE)
    }
    designs <- if (xtx_is_comb(J)) Filter(Negate(is.null), list(J$design, J$design2)) else list(J)
    P <- 1
    numeric <- list()
    seen <- list()
    for (d in designs) {
        s <- d$setup
        memo <- attr(s, "xtx_shared") %||% d$cache
        for (i in xtx_key_vars(s)) {
            v <- .subset2(d$vars, i)
            if (any(vapply(seen, xtx_same_bits, NA, v))) {
                next
            }
            seen[[length(seen) + 1L]] <- v
            if (s$nlevs[i] > 0L) {
                P <- P * xtx_distinct_count(v, Inf, memo, i, s$nlevs[i])
            } else {
                numeric[[length(numeric) + 1L]] <- list(v = v, memo = memo, key = i)
            }
        }
    }
    if (P >= limit) {
        return(FALSE)
    }
    ## the scales of a combination last: their counts are not shared with
    ## other objects, and the counts of the variables may already reach the
    ## limit
    if (xtx_is_comb(J)) {
        for (k in 1:2) {
            sc <- J[[c("scale", "scale2")[k]]]
            if (length(sc) > 1L) numeric[[length(numeric) + 1L]] <- list(v = sc, memo = J$cache, key = -k)
        }
    }
    for (x in numeric) {
        P <- P * xtx_distinct_count(x$v, ceiling(limit / P) - 1, x$memo, x$key)
        if (P >= limit) return(FALSE)
    }
    TRUE
}

## The variables of a set-up that the rows of its designs read: those of a
## term with columns, as design_keys() in src/groups.c. Cached with the set-up.
xtx_key_vars <- function(s) {
    xtx_memo(attr(s, "xtx_shared"), "key_vars", {
        on <- (seq_len(s$nterms) - 1L) != s$rhs_response & s$count > 0L
        if (any(on)) which(rowSums(s$factors[, on, drop = FALSE] != 0L) > 0L & s$columns != 0L) else integer()
    })
}

## identical() by the bits of the values (0 and -0, NA and NaN differ)
xtx_same_bits <- function(a, b) identical(a, b, num.eq = FALSE, single.NA = FALSE)

## The distinct values (rows, for a matrix) of the input v, or `limit` + 1
## when there are more than `limit`. A factor has its levels (`nlevs`),
## and one more for NA. Cached in the environment `memo` under `key`: the
## environment of the set-up (shared by designs made from it, such as those
## of design_replace(), whose unchanged variables are the same vectors),
## or the object's own cache (scales). An entry keeps the vector it counted
## and is used only for one with the same bits (identical() compares the
## pointers first, so this costs nothing for the same vector), as the
## centered design of xtx_center_memory() is; a count stopped at a limit is
## used only for a limit no larger.
xtx_distinct_count <- function(v, limit, memo = NULL, key = NULL, nlevs = 0L) {
    slot <- if (!is.null(memo)) paste0("distinct", key)
    hit <- if (!is.null(slot)) memo[[slot]]
    if (!is.null(hit) && xtx_same_bits(hit$v, v) && (hit$exact || hit$count > limit)) {
        return(hit$count)
    }
    if (nlevs > 0L) {
        count <- nlevs + anyNA(unclass(v)) # (anyNA() of a factor dispatches is.na())
        exact <- TRUE
    } else {
        count <- .Call(C_xtx_distinct_rows, v, limit)
        exact <- count >= 0
        if (!exact) count <- limit + 1
    }
    if (!is.null(slot)) {
        memo[[slot]] <- list(v = v, count = count, exact = exact)
    }
    count
}

## Average number of entries per row over the first rows (a cost estimate),
## cached.
xtx_row_cost <- function(J) {
    xtx_memo(J$cache, "entries", .Call(C_xtx_jac_entries_mean, J, 256L))
}

#' @rdname design_methods
#' @export
`%*%.xtx_matrix` <- function(x, y) {
    if (!is.null(xtx_graph_context$current)) {
        return(xtx_defer("%*%", list(x, y)))
    }
    if (!inherits(x, "xtx_matrix")) {
        return(xtx_left_mult(x, y))
    }
    xtx_mult(x, y)
}

## M %*% x for a design x (in memory) and a numeric matrix M with one column
## per row of x (a vector is a row): a K x p matrix, t(crossprod(x, t(M))),
## computed as crossprod(t(M), x).
xtx_left_mult <- function(M, x) {
    if (xtx_is_remote(x)) {
        stop(
            "`M %*% design` is not supported for a remote design: its rows have no order to match the columns of `M`.",
            call. = FALSE
        )
    }
    M <- xtx_as_number(M)
    if (!is.numeric(M) || inherits(M, c("xtx_matrix", "xtx_sub", "xtx_column"))) {
        stop("Only `design %*% beta` and `M %*% design` are supported, with `beta` and `M` numeric.", call. = FALSE)
    }
    W <- if (is.matrix(M)) t(M) else matrix(M, ncol = 1L)
    if (nrow(W) != nrow(x)) {
        stop("non-conformable arguments", call. = FALSE)
    }
    crossprod(W, x)
}

#' @rdname design_methods
#' @method crossprod xtx_matrix
#' @export
crossprod.xtx_matrix <- function(x, y = NULL, ...) {
    if (!is.null(xtx_graph_context$current)) {
        return(xtx_defer_cross(sys.call(), c(list(x), if (!missing(y)) list(y), list(...)), parent.frame()))
    }
    a <- xtx_crossprod_args(sys.call(), c(list(x), if (!missing(y)) list(y), list(...)), parent.frame())
    if (!is.null(a)) {
        return(xtx_crossprod_by(a$x, a$y, a$by, a$groups, a$max_size, a$weights))
    }
    if (!inherits(x, "xtx_matrix")) {
        ## t(W) %*% X, a K x p matrix: the transpose of crossprod(X, W). This
        ## is the form of a Jacobian pulled back through a linear map (a
        ## contrast matrix W with one row per row of the design).
        x <- xtx_as_number(x)
        if (!inherits(y, "xtx_matrix") || !is.numeric(x)) {
            stop(
                "Only `crossprod(design, w)`, `crossprod(w, design)` and `crossprod(design, design)` are supported.",
                call. = FALSE
            )
        }
        return(t(xtx_crossprod(y, x)))
    }
    if (is.null(y) || inherits(y, "xtx_matrix")) {
        return(xtx_gram(x, y))
    }
    if (is.character(y) || xtx_is_column(y)) {
        stop(
            "In memory, `y` holds one numeric value per row of the design, such as `crossprod(D, d$wage)` (column names and remote columns are for remote designs).",
            call. = FALSE
        )
    }
    xtx_crossprod(x, y)
}

## The arguments of a call crossprod(x, y, weights =, by =, groups =,
## max_size =) of a design, or NULL for a call without named arguments.
## crossprod() is a primitive whose dispatch drops the names of the
## arguments (they all arrive as x, y, ...): they are read from the call,
## and those of arguments forwarded through `...` (lapply(designs,
## crossprod, weights = w)) from the dots of the caller, in `env`. `args`:
## the values, in the order of the call.
xtx_crossprod_args <- function(call, args, env = NULL) {
    cl <- as.list(call)[-1L]
    nm <- names(cl) %||% character(length(cl))
    dots <- vapply(cl, identical, NA, quote(...))
    if (any(dots) && is.environment(env)) {
        dn <- tryCatch(eval(quote(...names() %||% character(...length())), env), error = function(e) NULL)
        nm <- unlist(lapply(seq_along(cl), function(k) if (dots[k]) dn else nm[k])) %||% character()
    }
    if (all(nm == "")) {
        ## (a third argument was once ignored)
        if (length(args) > 2L) {
            stop(
                "`crossprod()` takes at most two unnamed arguments, `x` and `y`: give `weights`, `by`, `groups` and `max_size` by name.",
                call. = FALSE
            )
        }
        return(NULL)
    }
    if (length(nm) != length(args)) {
        stop("Call `crossprod(x, y, by = g)` with its arguments written out (not through `...`).", call. = FALSE)
    }
    known <- c("x", "y", "weights", "by", "groups", "max_size")
    bad <- setdiff(nm[nm != ""], known)
    if (length(bad)) {
        stop(
            sprintf(
                "`crossprod()` of a design takes `x`, `y`, `weights`, `by`, `groups` and `max_size`, not `%s`.",
                bad[1L]
            ),
            call. = FALSE
        )
    }
    if (anyDuplicated(nm[nm != ""])) {
        stop("An argument of `crossprod()` is given twice.", call. = FALSE)
    }
    out <- list(x = NULL, y = NULL, weights = NULL, by = NULL, groups = NULL, max_size = the$group_max)
    named <- nm != ""
    out[nm[named]] <- args[named]
    free <- setdiff(c("x", "y"), nm[named])
    if (sum(!named) > length(free)) {
        stop("`crossprod()` takes at most two unnamed arguments, `x` and `y`.", call. = FALSE)
    }
    out[free[seq_len(sum(!named))]] <- args[!named]
    if (is.null(out$by)) {
        if (!is.null(out$groups) || "max_size" %in% nm) {
            stop("`groups` and `max_size` go with `by`: `crossprod(x, y, by = g, groups = 1:10)`.", call. = FALSE)
        }
        if (is.null(out$x)) {
            stop("`crossprod()` needs `x`.", call. = FALSE)
        }
        ## (no grouping: the call as without names, but for the weights)
        return(list(x = out$x, y = out$y, weights = out$weights, by = NULL))
    }
    out
}

## crossprod(x, y, by = g): the Gram matrices t(X_g) %*% Y_g of the groups
## of g, from one pass over the rows (see the topic design_methods); with
## `weights`, t(X_g) %*% diag(w_g) %*% Y_g. A call without `by` (names
## only) is the ordinary product, or the weighted one.
xtx_crossprod_by <- function(x, y, by, groups = NULL, max_size = the$group_max, weights = NULL) {
    if (is.null(by)) {
        if (!is.null(weights)) {
            return(xtx_crossprod_weights(x, y, weights))
        }
        return(if (is.null(y)) crossprod(x) else crossprod(x, y))
    }
    is_mem <- function(d) inherits(d, c("xtx_matrix", "xtx_sub")) && !xtx_is_remote(d)
    if (
        xtx_is_remote(x) || (!is.null(y) && xtx_is_remote(y)) || inherits(by, "xtx_groups") && xtx_is_column(by$codes)
    ) {
        stop(
            "`crossprod(x, y, by = g)` is not available for remote designs: compute the Gram matrix of each group's rows, `crossprod(D[DBI::SQL(\"g = 1\"), ])`.",
            call. = FALSE
        )
    }
    if (!is_mem(x) || !(is.null(y) || is_mem(y))) {
        stop("With `by`, `x` and `y` must be designs in memory (or columns of them, `D[, j]`).", call. = FALSE)
    }
    n <- nrow(x)
    if (!is.null(y) && nrow(y) != n) {
        stop("The design matrices must have the same number of rows.", call. = FALSE)
    }
    if (!is.null(weights)) {
        weights <- xtx_crossprod_weights_memory(weights, n)
    }
    checkmate::assert_number(max_size, lower = 0)
    w <- NULL
    if (inherits(by, "xtx_groups")) {
        xtx_groups_check(by, "by")
        if (by$n != n) {
            stop(sprintf("`by` groups %d rows, and `x` has %d.", by$n, n), call. = FALSE)
        }
        codes <- by$codes
        G <- by$G
        w <- by$weights
        lv <- if (ncol(by$levels) == 1L) as.character(by$levels[[1L]])
    } else if (is.atomic(by) && is.null(dim(by))) {
        if (length(by) != n) {
            stop(sprintf("`by` must have one value per row of `x`: %d, not %d.", n, length(by)), call. = FALSE)
        }
        if (anyNA(by)) {
            stop(xtx_groups_na_msg("by"), call. = FALSE)
        }
        gc <- xtx_vector_codes(by)
        codes <- gc$codes
        G <- length(gc$levels)
        lv <- as.character(gc$levels)
    } else {
        stop("`by` must be a grouping made by design_groups() or a vector of groups.", call. = FALSE)
    }
    if (!is.null(w)) {
        if (!is.numeric(w) || length(w) != n) {
            stop(
                sprintf("The weights of the grouping must be a numeric vector with one value per row (%d).", n),
                call. = FALSE
            )
        }
        y <- w * (y %||% x)
    }
    if (is.null(groups)) {
        groups <- seq_len(G)
    } else {
        groups <- checkmate::asInteger(groups, lower = 1L, upper = G, any.missing = FALSE)
        if (anyDuplicated(groups)) stop("`groups` has a group twice.", call. = FALSE)
    }
    m <- length(groups)
    p <- ncol(x)
    q <- ncol(y %||% x)
    size <- .Call(C_xtx_group_values, m, p, q)
    if (size > max_size) {
        stop(
            sprintf(
                "The Gram matrices of %d groups would hold %d x %d x %d = %.4g values (%s), above `max_size` = %.4g: take the groups in batches (`groups = `), or raise `max_size`.",
                m,
                m,
                p,
                q,
                size,
                format(structure(8 * size, class = "object_size"), units = "auto"),
                max_size
            ),
            call. = FALSE
        )
    }
    cg <- if (identical(groups, seq_len(G))) as.integer(codes) else match(codes, groups, nomatch = 0L)
    s <- xtx_gram_sides(x, y)
    out <- xtx_gram_groups_loop(s$X, s$Y, s$cx, s$cy, cg, m, weights) %||%
        xtx_gram_sel(s$X, s$Y, s$cx, s$cy, codes = cg, G = m, weights = weights)
    dimnames(out) <- list(colnames(x), colnames(y %||% x), if (!is.null(lv)) lv[groups])
    out
}

## crossprod(x, y, weights = w): the Gram matrix t(X) %*% diag(w) %*% Y of
## designs (y NULL: x), as Python's D.crossprod(other, weights=). The
## other products of crossprod() take no weights (nor do Python's
## D.T @ y and g.T @ D): the rows of the design are scaled instead.
xtx_crossprod_weights <- function(x, y, weights) {
    is_design <- function(d) inherits(d, c("xtx_matrix", "xtx_sub", "xtx_remote"))
    if (inherits(x, "xtx_groups")) {
        stop("`weights` goes with designs; a grouping carries its own weights: `crossprod(w * g, x)`.", call. = FALSE)
    }
    if (!is_design(x) || !(is.null(y) || is_design(y))) {
        stop(
            "`weights` goes with the Gram matrix of designs, `crossprod(D, weights = w)` or `crossprod(D, D2, weights = w)`; in another product, scale the rows of the design: `crossprod(w * D, y)`.",
            call. = FALSE
        )
    }
    if (!is.null(y) && xtx_is_remote(x) != xtx_is_remote(y)) {
        stop("`crossprod(x, y)` needs two designs in memory, or one remote design.", call. = FALSE)
    }
    if (xtx_is_remote(x)) {
        return(crossprod(x, xtx_remote_weighted(y %||% x, weights)))
    }
    xtx_gram_block(x, y, xtx_crossprod_weights_memory(weights, nrow(x)))
}

## The weights of crossprod(x, y, weights = w) of designs in memory: one
## value per row, as doubles. Any values (the product then has the NA, NaN
## and Inf of crossprod(X, w * Y)): Python checks their number only.
xtx_crossprod_weights_memory <- function(w, n) {
    if (xtx_is_column(w) || is.character(w)) {
        stop(
            "In memory, `weights` is a numeric vector (column names and remote columns are for remote designs).",
            call. = FALSE
        )
    }
    if (!(is.numeric(w) || is.logical(w)) || NCOL(w) != 1L || length(dim(w)) > 2L) {
        stop("`weights` must be a numeric vector with one value per row of `x`.", call. = FALSE)
    }
    if (length(w) != n) {
        stop(sprintf("`weights` must have one value per row of `x`: %d, not %d.", n, length(w)), call. = FALSE)
    }
    as.double(w)
}

## The sides of a product of designs in memory, or of columns of them (y
## NULL: x), as the designs X and Y and their columns cx and cy (NULL: all).
## Y is NULL when both sides are columns of the same design.
xtx_gram_sides <- function(x, y) {
    X <- xtx_unsub(x)
    Y <- if (!is.null(y)) xtx_unsub(y)
    cx <- if (xtx_is_sub(x)) xtx_sub_cols(x)
    cy <- if (is.null(y)) cx else if (xtx_is_sub(y)) xtx_sub_cols(y)
    if (!is.null(Y) && nrow(Y) != nrow(X)) {
        stop("The design matrices must have the same number of rows.", call. = FALSE)
    }
    if (!is.null(Y) && identical(X, Y)) {
        Y <- NULL
        ## (all the columns of the same design: not the symmetric product)
        if (is.null(cy) && !is.null(cx)) cy <- seq_len(ncol(X))
    }
    list(X = X, Y = Y, cx = cx, cy = cy)
}

## t(X) %*% diag(w) %*% Y of designs in memory or columns of them (y NULL:
## x), w one value per row (NULL: 1): a block from the selected columns when
## that pays (xtx_sel_pays()), else the columns of the full product, as
## crossprod(X, w * Y) computes it.
xtx_gram_block <- function(x, y, w = NULL) {
    s <- xtx_gram_sides(x, y)
    px <- s$cx %||% seq_len(ncol(s$X))
    py <- s$cy %||% seq_len(ncol(s$Y %||% s$X))
    block <- !is.null(s$cx) || !is.null(s$cy)
    if (block && xtx_sel_pays(s$X, s$Y, length(px), length(py), w)) {
        out <- xtx_gram_sel(s$X, s$Y, s$cx, s$cy, weights = w)
        dimnames(out) <- list(colnames(x), colnames(y %||% x))
        return(out)
    }
    xtx_gram(s$X, if (!is.null(y)) xtx_unsub(y), w)[px, py, drop = FALSE]
}

## A grouped structured product uses a stable row partition from the
## core. NULL delegates the product to the selected-column row kernel.
xtx_gram_groups_loop <- function(x, y, cx, cy, codes, G, weights = NULL) {
    if (!.Call(C_xtx_large_groups, codes, G)) {
        return(NULL)
    }
    n <- nrow(x)
    xw <- xtx_gram_weights(x, y, weights)
    if (!is.null(xw$y) || !xtx_struct_ok(xw$x)) {
        return(NULL)
    }
    w <- xtx_row_vector(xw$w, n)
    if (is.null(cx)) {
        cx <- seq_len(ncol(x))
    }
    if (is.null(cy)) {
        cy <- if (is.null(y)) cx else seq_len(ncol(x))
    }
    plan <- .Call(C_xtx_gram_partition, ncol(x), length(cx), length(cy), as.integer(codes), G, w)
    if (is.null(plan)) {
        return(NULL)
    }
    rows <- plan[[1L]]
    cuts <- plan[[2L]]
    out <- array(0, c(length(cx), length(cy), G))
    for (k in seq_len(G)) {
        if (cuts[k] == cuts[k + 1L]) {
            next
        }
        r <- rows[seq.int(cuts[k] + 1L, cuts[k + 1L])]
        Gk <- xtx_struct_gram(xw$x[r, ], w[r])
        out[,, k] <- Gk[cx, cy, drop = FALSE]
    }
    out
}

## t(): the transpose of a design, kept lazy (class "xtx_t"), so that code
## written for matrices, t(X) %*% y or M %*% t(X), runs through crossprod()
## and %*% without forming X: t(D) %*% y is crossprod(D, y), and
## M %*% t(D) is t(D %*% t(M)). In memory and remotely for t(D) %*% y; a
## remote column has no row order to transpose, so M %*% t(R) is in memory
## only.
#' @rdname design_methods
#' @export
t.xtx_matrix <- function(x) structure(list(design = x), class = "xtx_t")

#' @rdname design_methods
#' @export
t.xtx_remote <- t.xtx_matrix

#' @export
t.xtx_t <- function(x) x$design

#' @export
dim.xtx_t <- function(x) rev(dim(x$design))

#' @export
dimnames.xtx_t <- function(x) rev(dimnames(x$design))

#' @export
as.matrix.xtx_t <- function(x, ...) t(as.matrix(x$design, ...))

#' @export
print.xtx_t <- function(x, ...) {
    cat("Transpose of a design:\n")
    print(x$design, ...)
    invisible(x)
}

#' @export
`%*%.xtx_t` <- function(x, y) {
    if (!is.null(xtx_graph_context$current)) {
        return(xtx_defer("%*%", list(x, y)))
    }
    tx <- inherits(x, "xtx_t")
    ty <- inherits(y, "xtx_t")
    if (tx && !ty) {
        return(crossprod(x$design, y))
    }
    x <- xtx_as_number(x)
    if (ty && !tx && is.numeric(x) && !is.object(x)) {
        if (xtx_is_remote(y$design)) {
            stop(
                "`M %*% t(design)` is not supported for a remote design (its rows have no order); use `t(design %*% t(M))` in memory.",
                call. = FALSE
            )
        }
        if (is.null(dim(x))) {
            x <- matrix(x, nrow = 1L)
        }
        return(t(y$design %*% t(x)))
    }
    stop(
        "Only `t(design) %*% y`, `t(design) %*% design` and `M %*% t(design)` are supported (`design %*% t(design)` would be n x n).",
        call. = FALSE
    )
}

## %*% with a transpose on one side and a design on the other: the method
## of the transpose decides (t(D) %*% D2 is crossprod(D, D2), D %*% t(D) an
## error)
#' @export
chooseOpsMethod.xtx_t <- function(x, y, mx, my, cl, reverse) TRUE

## tcrossprod(x, y) is x %*% t(y), each case one of the products above:
## tcrossprod(design, M) is design %*% t(M) (remotely, a column),
## tcrossprod(M, design) is M %*% t(design), tcrossprod(t(design), M) is
## crossprod(design, t(M)), tcrossprod(M, t(design)) is M %*% design and
## tcrossprod(t(design)) is crossprod(design). A vector x is one row and a
## vector y one column, as in base R. tcrossprod(design) and a product of two
## designs would be n x n.
#' @rdname design_methods
#' @method tcrossprod xtx_matrix
#' @export
tcrossprod.xtx_matrix <- function(x, y = NULL, ...) {
    is_design <- function(e) inherits(e, c("xtx_matrix", "xtx_remote", "xtx_sub"))
    if (is.null(y)) {
        if (inherits(x, "xtx_t")) {
            return(crossprod(x$design))
        }
        stop("`tcrossprod(design)` would be an n x n matrix: `crossprod(design)` is t(X) %*% X.", call. = FALSE)
    }
    if (is_design(x) && is_design(y)) {
        stop("`tcrossprod(design, design)` would be an n x n matrix.", call. = FALSE)
    }
    if (is.numeric(x) && !is.matrix(x)) {
        x <- matrix(x, nrow = 1L)
    }
    if (is.numeric(y) && !is.matrix(y)) {
        y <- matrix(y, ncol = 1L)
    }
    x %*% t(y)
}

#' @method tcrossprod xtx_remote
#' @export
tcrossprod.xtx_remote <- tcrossprod.xtx_matrix

#' @method tcrossprod xtx_sub
#' @export
tcrossprod.xtx_sub <- tcrossprod.xtx_matrix

#' @method tcrossprod xtx_t
#' @export
tcrossprod.xtx_t <- tcrossprod.xtx_matrix

#' @rdname design_methods
#' @importClassesFrom Matrix sparseMatrix
#' @exportMethod crossprod
setMethod("crossprod", signature(x = "sparseMatrix", y = "xtx_matrix"), function(x, y = NULL, ...) {
    xtx_crossprod_sparse_only(...)
    xtx_crossprod_sparse(x, y)
})

## crossprod(W, x) with a sparse W takes no other argument (one was once
## ignored, `weights` included): the weights are a row scale of the design.
xtx_crossprod_sparse_only <- function(...) {
    if (...length()) {
        stop(
            "`crossprod(W, x)` with a sparse matrix `W` takes only `W` and `x`; for weights, scale the rows of the design: `crossprod(W, w * x)`.",
            call. = FALSE
        )
    }
}

## t(W) %*% X for a sparse W (n x m, from the Matrix package), as dense
## m x p matrix: aggregation with weights, where a row of the design can
## feed several results (W with several entries in a row). The k-th entry
## of each row of W (its "layer") assigns that row to at most one column of
## W: a weighted grouping of the rows of the design, whose grouped sums
## come from the kernels of xtx_p_colsums_groups(), without the dense n x p
## matrix. Rows without a k-th entry go to a group of their own, with
## weight 0, which is dropped. Each layer is a pass over all the rows, at
## the design's cost per row (the products the structured kernel adds per
## row, else p); a row with more entries than the layers (such as a
## reference row compared with every other row) is made dense instead (p)
## and multiplied by its entries (p each). The number of layers is the one
## with the least of that work in all. A design
## that combines two designs (D1 - D0) is the sum of its scaled parts. As
## for sparse products, an entry of W that is not stored contributes
## nothing (not 0 * NA).
xtx_crossprod_sparse <- function(W, X) {
    n <- nrow(X)
    if (nrow(W) != n) {
        stop("non-conformable arguments", call. = FALSE)
    }
    G <- ncol(W)
    W <- methods::as(methods::as(methods::as(W, "dMatrix"), "generalMatrix"), "RsparseMatrix")
    nz <- diff(W@p)
    S <- matrix(0, G, ncol(X))
    if (length(W@x)) {
        p <- ncol(X)
        tx <- xtx_terms(X)
        per_row <- sum(vapply(
            tx,
            function(t) {
                if (xtx_struct_ok(t$design)) 1 + xtx_struct_info(t$design)$width else p
            },
            1
        ))
        ## (rows with exactly l entries, l = 1..max; work with L layers:
        ## L n per_row, plus (1 + nz) p for each row with nz > L)
        rows <- tabulate(nz, max(nz))
        dense <- rev(cumsum(rev(rows * (1 + seq_along(rows)) * p)))
        work <- seq_along(rows) * (n * per_row) + c(dense[-1L], 0)
        L <- which.min(work)
        heavy <- nz > L
        if (any(heavy)) {
            h <- which(heavy)
            S <- S + as.matrix(Matrix::crossprod(W[h, , drop = FALSE], as.matrix(X[h, , drop = FALSE])))
        }
        j <- W@j + 1L
        one <- L == 1L && !any(heavy)
        if (one) {
            ## (at most one entry per row: the entries are the one layer)
            i <- which(nz > 0L)
        } else {
            i <- rep.int(seq_len(n), nz)
            layer <- seq_along(i) - rep.int(W@p[-(n + 1L)], nz)
            if (any(heavy)) layer[heavy[i]] <- 0L
        }
        for (l in seq_len(L)) {
            k <- if (one) seq_along(i) else which(layer == l)
            codes <- rep.int(G + 1L, n)
            codes[i[k]] <- j[k]
            w <- numeric(n)
            w[i[k]] <- W@x[k]
            ## (the design with the layer's weights as row scales, each part
            ## scaled: xtx_group_sums_codes() takes each part's own path)
            Xw <- xtx_from_terms(lapply(tx, function(t) {
                list(design = t$design, scale = if (is.null(t$scale)) w else t$scale * w)
            }))
            S <- S + xtx_group_sums_codes(Xw, codes, G + 1L)[seq_len(G), , drop = FALSE]
        }
    }
    dimnames(S) <- list(colnames(W), colnames(X))
    S
}

## The scales of x and y as weights of one plain design, when both are
## (scaled) rows of it, within xtx_safe_scale(): list(x, y, w), y NULL and w
## the product of the scales (NULL for none); else x, y unchanged.
## `weights` (crossprod(x, y, weights = w): one double per row) are one
## more row scale of y, so that the product is that of crossprod(x, w * y),
## except for a combination of two designs with itself, which has no
## single scale to fold: they are the weights of its symmetric product (as
## in Python; half the products of the two-design kernel, and its
## identical rows group), within xtx_safe_scale().
xtx_gram_weights <- function(x, y, weights = NULL) {
    w <- NULL
    tx <- xtx_terms(x)
    if (!is.null(weights)) {
        if (length(tx) == 2L && (is.null(y) || identical(x, y)) && xtx_safe_scale(weights)) {
            return(list(x = x, y = NULL, w = weights))
        }
        y <- xtx_scale(y %||% x, weights)
    }
    if (is.null(y)) {
        if (length(tx) == 1L && !is.null(tx[[1L]]$scale) && xtx_safe_scale(tx[[1L]]$scale)) {
            w <- xtx_scale_product(tx[[1L]]$scale, tx[[1L]]$scale)
            x <- tx[[1L]]$design
        }
    } else {
        ty <- xtx_terms(y)
        if (
            length(tx) == 1L &&
                length(ty) == 1L &&
                identical(tx[[1L]]$design, ty[[1L]]$design) &&
                xtx_can_fold(tx[[1L]]$scale, ty[[1L]]$scale)
        ) {
            w <- if (is.null(tx[[1L]]$scale)) {
                ty[[1L]]$scale %||% 1
            } else {
                xtx_scale_product(tx[[1L]]$scale, ty[[1L]]$scale %||% 1)
            }
            x <- tx[[1L]]$design
            y <- NULL
        }
    }
    list(x = x, y = y, w = w)
}

## t(X[, cx]) %*% Y[, cy] for designs in memory (y NULL: X), from the row
## entries of the selected columns only (xtx_rows_gram_sel()): cx, cy
## columns in any order, repeats allowed (NULL: all). With `codes` (one per
## row, 1..G; 0 for a row left out) the G blocks, an array, from one pass
## over the rows. Identical rows (of the same group) are grouped when both
## sides are rows of one design. Unnamed.
xtx_gram_sel <- function(x, y = NULL, cx = NULL, cy = NULL, codes = NULL, G = 1L, weights = NULL) {
    n <- nrow(x)
    if (!is.null(y) && nrow(y) != n) {
        stop("The design matrices must have the same number of rows.", call. = FALSE)
    }
    xw <- xtx_gram_weights(x, y, weights)
    x <- xw$x
    y <- xw$y
    w <- xtx_row_vector(xw$w, n)
    na <- if (is.null(cx)) ncol(x) else length(cx)
    nb <- if (is.null(cy)) ncol(y %||% x) else length(cy)
    ## the symmetric product: one selection of one design
    sym <- is.null(y) && identical(cx, cy)
    if (is.null(y) && !sym && is.null(cy)) {
        cy <- seq_len(ncol(x))
    }
    A <- as_jac(x)
    B <- if (is.null(y)) NULL else as_jac(y)
    if (!jac_kernel_ok(A) || (!is.null(B) && !jac_kernel_ok(B))) {
        XA <- as.matrix(A)
        XB <- if (is.null(B)) XA else as.matrix(B)
        if (!is.null(cx)) {
            XA <- XA[, cx, drop = FALSE]
        }
        if (!is.null(cy)) {
            XB <- XB[, cy, drop = FALSE]
        }
        if (!is.null(w)) {
            XB <- w * XB
        }
        if (is.null(codes)) {
            return(unname(crossprod(XA, XB)))
        }
        out <- array(0, c(na, nb, G))
        for (g in seq_len(G)) {
            r <- which(codes == g)
            if (length(r)) out[,, g] <- crossprod(XA[r, , drop = FALSE], XB[r, , drop = FALSE])
        }
        return(out)
    }
    rows <- NULL
    ## The direct path reads only the selection. Avoid scanning the whole
    ## parent for duplicates unless explicitly requested.
    direct <- is.null(B) && (!is.null(cx) || !is.null(cy)) && xtx_direct_numeric(x) &&
        !isTRUE(getOption("xtx.dedup"))
    if (is.null(B) && !direct) {
        cost <- xtx_row_cost(A)
        g <- xtx_dedup_groups(A, codes, cost = cost * cost * na * nb / max(1, ncol(x))^2 + cost)
        if (!is.null(g)) {
            w <- as.vector(rowsum(w %||% rep(1, n), g$map, reorder = TRUE))
            rows <- g$first
            if (!is.null(codes)) codes <- codes[rows]
        }
    }
    ## rows of no group (a batch of groups): left out of the pass
    if (!is.null(codes) && any(codes == 0L)) {
        keep <- which(codes != 0L)
        rows <- if (is.null(rows)) keep else rows[keep]
        codes <- codes[keep]
        w <- w[keep]
    }
    .Call(C_xtx_jac_gram_sel, A, B, if (is.null(cx)) NULL else as.integer(cx),
          if (sym || is.null(cy)) NULL else as.integer(cy), w, rows, codes, as.integer(G), design_threads())
}

xtx_direct_numeric <- function(x) {
    !xtx_is_comb(x) && kernel_ok(x) && !any(x$setup$nlevs > 0L) && all(colSums(x$setup$factors != 0L) <= 1L)
}

## Avoid checking the entire parent when a full product would be oversized.
xtx_sel_pays <- function(x, y, na, nb, weights = NULL) {
    pp <- as.double(ncol(x)) * ncol(y %||% x)
    if (.Call(C_xtx_gram_select_plan, pp, na, nb)) return(TRUE)
    xw <- xtx_gram_weights(x, y, weights)
    if (is.null(xw$y)) return(!xtx_struct_ok(xw$x))
    xtx_is_comb(xw$x) || xtx_is_comb(xw$y) ||
        any(xw$x$setup$nlevs > 0L) || any(xw$y$setup$nlevs > 0L) ||
        !xtx_struct_ok(xw$x) || !xtx_struct_ok(xw$y)
}

## t(X) %*% Y of two (scaled) designs from the core's sums by cell, unnamed;
## NULL for a combination of designs, a value or a scale out of the bounds of
## xtx_struct_ok(), or when the core prefers the row entries.
xtx_cross <- function(x, y) {
    tx <- xtx_terms(x)
    ty <- xtx_terms(y)
    if (length(tx) != 1L || length(ty) != 1L) {
        return(NULL)
    }
    tx <- tx[[1L]]
    ty <- ty[[1L]]
    if (!xtx_struct_ok(tx$design) || !xtx_struct_ok(ty$design) || !xtx_can_fold(tx$scale, ty$scale)) {
        return(NULL)
    }
    w <- if (!is.null(tx$scale) || !is.null(ty$scale)) {
        xtx_row_vector(xtx_scale_product(tx$scale %||% 1, ty$scale %||% 1), nrow(x))
    }
    .Call(C_xtx_cross, tx$design, ty$design, w, the$table_cap, design_threads())
}

## t(X) %*% Y for two design matrices (Y = X when `y` is NULL): a base
## matrix. When both are scaled rows of the same plain design, the scales
## become weights of a symmetric product, so that identical rows of the
## design can be grouped.
xtx_gram <- function(x, y = NULL, weights = NULL) {
    n <- nrow(x)
    if (!is.null(y) && nrow(y) != n) {
        stop("The design matrices must have the same number of rows.", call. = FALSE)
    }
    nm <- list(colnames(x), colnames(y %||% x))
    xw <- xtx_gram_weights(x, y, weights)
    x <- xw$x
    y <- xw$y
    w <- xtx_row_vector(xw$w, n)
    ## With only numeric terms BLAS multiplies the actual columns. Check the
    ## result for overflow or missing data instead of scanning X.
    if (is.null(y) && is.null(w) && !xtx_is_comb(x) && is.null(x$cache$struct_ok) &&
        isTRUE(getOption("xtx.structured", TRUE)) && kernel_ok(x) && !any(x$setup$nlevs > 0L) &&
        ncol(x) * (ncol(x) + 1) <= the$table_cap) {
        out <- xtx_struct_gram(x)
        if (all(is.finite(out))) {
            dimnames(out) <- nm
            return(out)
        }
    }
    ## (w: a product of scales within xtx_safe_scale(), hence finite. With
    ## the bounds of xtx_struct_ok() every term of the structured sums is
    ## within 1e+-300, see xtx_safe_product(): the sums are finite unless 1.8e8
    ## rows or more are all at the bounds, where the diagonal of the dense
    ## product overflows as well.)
    if (is.null(y) && xtx_struct_ok(x)) {
        out <- xtx_struct_gram(x, w)
        dimnames(out) <- nm
        return(out)
    }
    out <- if (!is.null(y)) xtx_cross(x, y)
    if (!is.null(out)) {
        dimnames(out) <- nm
        return(out)
    }
    A <- as_jac(x)
    B <- if (is.null(y)) NULL else as_jac(y)
    if (!jac_kernel_ok(A) || (!is.null(B) && !jac_kernel_ok(B))) {
        XA <- as.matrix(A)
        out <- if (is.null(B)) {
            if (is.null(w)) crossprod(XA) else crossprod(XA, w * XA)
        } else {
            crossprod(XA, as.matrix(B))
        }
        dimnames(out) <- nm
        return(out)
    }
    first <- NULL
    if (is.null(B)) {
        g <- xtx_dedup_groups(A, cost = xtx_row_cost(A)^2)
        if (!is.null(g)) {
            w <- as.vector(rowsum(w %||% rep(1, n), g$map, reorder = TRUE))
            first <- g$first
        }
    }
    out <- .Call(C_xtx_jac_gram_sel, A, B, NULL, NULL, w, first, NULL, 1L, design_threads())
    dimnames(out) <- nm
    out
}

## Share the design moments for X'WX and X'Wz. Dense products and
## per-cell sums may round differently in the last bits. On decline keep
## the original order since (w * X)'z and X'(w * z) may overflow differently.
xtx_gram_xty <- function(x, z, w = NULL, response_gram = FALSE) {
    n <- nrow(x)
    if (xtx_is_comb(x) || !xtx_struct_ok(x) || !is.double(z) ||
        (if (is.matrix(z)) nrow(z) != n else length(z) != n) ||
        (!is.null(w) && (!is.numeric(w) || length(w) != n)) || !xtx_can_fold(z, w)) {
        return(NULL)
    }
    w <- xtx_row_vector(w, n)
    cn <- colnames(x)
    yn <- colnames(z)
    if (!is.matrix(z) && !is.null(attributes(z))) z <- as.vector(z)
    if (!response_gram) {
        dn <- list(list(cn, cn), list(cn, yn))
        out <- .Call(C_xtx_struct_pair, x, w, z, design_threads(), dn)
        if (!is.null(out)) names(out) <- c("xtx", "xty")
        return(out)
    }
    G <- xtx_struct_gram(x, w, z)
    ix <- seq_len(ncol(x))
    iy <- ncol(x) + seq_len(NCOL(z))
    xx <- G[ix, ix, drop = FALSE]
    xy <- G[ix, iy, drop = FALSE]
    yy <- G[iy, iy, drop = FALSE]
    dimnames(xx) <- list(cn, cn)
    dimnames(xy) <- list(cn, yn)
    if (!is.null(yn)) dimnames(yy) <- list(yn, yn)
    list(xtx = xx, xty = xy, yty = yy)
}

## A plain design with row scales that the structured kernels can handle
## (moving the scale outside the product is safe), as list(design, scale),
## or NULL.
xtx_struct_single <- function(J, operand = NULL) {
    if (!is.null(J$design2) || !xtx_struct_ok(J$design, sums = TRUE)) {
        return(NULL)
    }
    if (!xtx_can_fold(J$scale, operand = operand)) {
        return(NULL)
    }
    list(design = J$design, scale = J$scale)
}

## The core checks the two parts together with the optional operand.
## A combination in R has already distributed its outer scale to the parts.
xtx_can_fold <- function(left, right = NULL, operand = NULL) {
    if (!is.null(left) && !is.double(left)) {
        left <- as.double(left)
    }
    if (!is.null(right) && !is.double(right)) {
        right <- as.double(right)
    }
    if (!is.null(operand) && !is.double(operand)) {
        storage.mode(operand) <- "double"
    }
    .Call(C_xtx_can_fold, left, right, operand)
}

## The inputs have already passed the fold check.
xtx_scale_product <- function(left, right, w = NULL) {
    .Call(C_xtx_scale_product, as.double(left), as.double(right), if (!is.null(w)) as.double(w))
}

## Can row scales be combined or moved to the other factor of a product
## (s^2 * x * x for (s * x) * (s * x), say) without overflow or underflow
## that the product in its original order would not have? NULL is 1.
xtx_safe_scale <- function(s) {
    if (is.null(s)) {
        return(TRUE)
    }
    .Call(C_xtx_safe_scale, as.double(s))
}

## The structured kernels regroup products; with inputs within the bounds
## that xtx_struct_ok() enforces (1e-50 to 1e50 per factor), row scales
## within xtx_safe_scale() and the other operand of a product within
## [1e-100, 1e100], no intermediate leaves 1e+-300, so regrouping cannot
## overflow or underflow.
xtx_safe_product <- function(x, scales = NULL) {
    if (!is.null(scales)) {
        scales <- as.double(scales)
    }
    if (!is.double(x)) {
        storage.mode(x) <- "double"
    }
    .Call(C_xtx_safe_product, x, scales)
}

## Are all values of a numeric vector or matrix finite? (No allocation.)
xtx_all_finite <- function(x) {
    if (!is.double(x)) {
        storage.mode(x) <- "double"
    }
    .Call(C_xtx_all_finite, x)
}

#' Are all entries of a design matrix finite?
#'
#' Checks without forming the matrix and, in the usual case, without any
#' product over its columns. Each column of a design is a product of the
#' variables of its term (a factor contributes a contrast value), so its
#' entries are bounded by the product of the largest absolute values of
#' those variables. When every variable used is finite and every bound is
#' far from overflow, all entries are finite. Otherwise (a missing value, a
#' value so large that a product could overflow) the matrix is checked
#' exactly.
#'
#' @param x A design matrix (also a scaled combination of designs, or a
#'   design backed by a dense matrix) or a numeric matrix.
#' @return `TRUE` or `FALSE`.
#' @examples
#' fit <- lm(mpg ~ factor(cyl) * wt, data = mtcars)
#' X <- design_matrix(fit)
#' design_finite(X)
#' design_finite(2 * X - X)
#' @export
design_finite <- function(x) {
    if (xtx_is_sub(x)) {
        if (xtx_is_remote(x)) {
            return(design_finite(xtx_sub_of(x)))
        }
        return(xtx_design_bounded(xtx_sub_of(x)) || all(xtx_sub_finite_rows(x)))
    }
    if (inherits(x, "xtx_remote")) {
        stop(
            "design_finite() is not available for a remote design, whose rows stay in the database (rows with a missing variable are left out).",
            call. = FALSE
        )
    }
    if (!inherits(x, "xtx_matrix")) {
        checkmate::assert_matrix(x, mode = "numeric")
        return(xtx_all_finite(x))
    }
    if (nrow(x) == 0L || ncol(x) == 0L) {
        return(TRUE)
    }
    if (xtx_design_bounded(x)) {
        return(TRUE)
    }
    ## the bound over all terms, scales included; NULL if none can be given
    bound <- 0
    for (t in xtx_terms(x)) {
        b <- xtx_design_bound(t$design)
        if (is.null(b)) {
            return(xtx_all_finite_exact(x))
        }
        if (!is.null(t$scale)) {
            if (!xtx_all_finite(t$scale)) {
                return(xtx_all_finite_exact(x))
            }
            b <- b * max(abs(t$scale))
        }
        bound <- bound + b
    }
    if (is.finite(bound) && bound <= 1e300) {
        return(TRUE)
    }
    xtx_all_finite_exact(x)
}

## Are the variables and the row scales of a design within the bounds of the
## structured kernels? Its entries are then finite. (The check of the
## variables is cached.)
xtx_design_bounded <- function(x) {
    all(vapply(xtx_terms(x), function(t) xtx_struct_ok(t$design) && xtx_safe_scale(t$scale), NA))
}

## The largest absolute value any entry of a plain design can take, from the
## variables and contrasts; NULL when a variable used is not finite or of an
## unknown kind.
xtx_design_bound <- function(d) {
    ## (cached: a design is checked again in every combination built from it)
    cache <- d$cache
    if (is.environment(cache) && exists("finite_bound", envir = cache, inherits = FALSE)) {
        return(cache$finite_bound)
    }
    b <- xtx_design_bound_compute(d)
    if (is.environment(cache)) {
        assign("finite_bound", b, envir = cache)
    }
    b
}

xtx_design_bound_compute <- function(d) {
    if (identical(d$path, "dense")) {
        X <- d$dense
        if (!xtx_all_finite(X)) {
            return(NULL)
        }
        return(if (length(X)) max(abs(X)) else 0)
    }
    s <- d$setup
    fac <- s$factors
    bounds <- rep(1, max(nrow(fac), 0L))
    used <- if (length(fac)) which(rowSums(fac != 0) > 0) else integer()
    nm <- rownames(fac)
    for (i in used) {
        v <- if (!is.null(nm) && nm[i] %in% names(d$vars)) d$vars[[nm[i]]] else d$vars[[i]]
        if (is.factor(v) || s$nlevs[i] > 0L) {
            if (anyNA(v)) {
                return(NULL)
            }
            ## (an index map's entries are 0 and 1)
            ent <- function(m) if (inherits(m, "xtx_cmap")) 1 else unlist(m)
            cm <- c(ent(s$contr1[[i]]), ent(s$contr2[[i]]), 1)
            if (!is.numeric(cm) || !xtx_all_finite(cm)) {
                return(NULL)
            }
            bounds[i] <- max(abs(cm))
        } else if (is.numeric(v) || is.logical(v)) {
            if (!xtx_all_finite(v)) {
                return(NULL)
            }
            bounds[i] <- if (length(v)) max(1, abs(range(v))) else 1
        } else {
            return(NULL)
        }
    }
    ## each term's entries: the product of its variables' bounds
    term_bound <- if (ncol(fac)) apply(fac != 0, 2L, function(z) prod(bounds[z])) else numeric()
    max(c(1, term_bound)) # (1: the intercept)
}

## The exact check: the column sums of the matrix itself, a non-finite
## entry making its column's sum non-finite (as marginaleffects did).
xtx_all_finite_exact <- function(x) {
    is.finite(sum(crossprod(x, rep(1, nrow(x)))))
}
