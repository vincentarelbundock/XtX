## Matrix algebra on the columns of a remote design: a column with k SQL
## expressions is the n x k matrix Z that cbind() makes in memory, with the
## same products (crossprod(), %*%, t(), tcrossprod()), sums (colSums(),
## colMeans(), rowMeans()) and column names. Each result with one value per
## row is a lazy column; the others are one query.

## ---- column names ----

## A column with the names `nm` of its columns (NULL, or none that is not
## empty: without names), as colnames() of a matrix in memory. They are
## apart from `label`, the default names of as.data.frame().
xtx_column_name <- function(x, nm) {
    u <- unclass(x)
    u$cn <- if (length(nm) == length(u$sql) && any(nzchar(nm))) nm
    structure(u, class = "xtx_column")
}

## The names of the result of an operation column by column on `...`: those
## of the first operand that has them (as R arithmetic on matrices).
xtx_column_names_of <- function(k, ...) {
    for (a in list(...)) {
        nm <- if (xtx_is_column(a)) unclass(a)$cn
        if (length(nm) == k) return(nm)
    }
    NULL
}

#' @export
dimnames.xtx_column <- function(x) {
    nm <- unclass(x)$cn
    if (!is.null(nm)) list(NULL, nm)
}

## ---- designs and columns ----

## The columns of a design (or of a subset D[, j]) as columns: in memory
## its dense matrix, remotely a column with ncol(D) expressions.
xtx_design_columns <- function(D) {
    if (!xtx_is_remote(D)) {
        out <- as.matrix(D)
        attr(out, "assign") <- attr(out, "contrasts") <- NULL
        return(out)
    }
    ## A selector for ordinary numeric columns needs neither an identity
    ## coefficient matrix nor a prediction join. The complete-case filter
    ## already proves these columns non-NULL. Keep na.pass nullable.
    base <- xtx_unsub(D)
    if (is.null(base$scale) && base$p && length(base$terms) == base$p &&
        all(vapply(base$vars, function(v) v$kind == "numeric" && is.name(v$expr), NA)) &&
        all(vapply(base$terms, function(t) length(t$vars) == as.integer(t$index != 0L), NA))) {
        terms <- if (xtx_is_sub(D)) base$terms[xtx_sub_cols(D)] else base$terms
        sql <- vapply(terms, function(t) {
            if (!t$index) xtx_sql_double(1) else base$vars[[t$vars]]$sql
        }, "")
        return(xtx_column_name(xtx_column(base, sql, notnull = !identical(base$na, "pass")), colnames(D)))
    }
    xtx_column_name(xtx_p_columns(D, seq_along(colnames(D))), colnames(D))
}

xtx_is_any_design <- function(x) inherits(x, c("xtx_matrix", "xtx_remote", "xtx_sub"))

## Is `y` a value that `+` and `-` combine with the columns of design D? In
## memory a vector with one value per row or an n x p matrix, remotely a
## column. (A number is refused, as it always was: `D - 1` is usually a
## mistake for a design with an intercept.)
xtx_is_rowwise <- function(y, D) {
    if (xtx_is_remote(D)) {
        return(xtx_is_column(y))
    }
    if (is.object(y) || !(is.numeric(y) || is.logical(y))) {
        return(FALSE)
    }
    if (is.null(dim(y))) length(y) == nrow(D) else identical(as.numeric(dim(y)), as.numeric(dim(D)))
}

## `D - Z` and `Z - D` (or `+`), a design and columns: columns, or NULL when
## the operands are something else.
xtx_ops_columns <- function(op, e1, e2) {
    d1 <- xtx_is_any_design(e1)
    if (d1 == xtx_is_any_design(e2)) {
        return(NULL)
    }
    if (!xtx_is_rowwise(if (d1) e2 else e1, if (d1) e1 else e2)) {
        return(NULL)
    }
    f <- get(op, envir = baseenv())
    if (d1) f(xtx_design_columns(e1), e2) else f(e1, xtx_design_columns(e2))
}

## When two selectors have the same parent, generate their factor joins
## only once. Each shared column then has the same SQL name.
xtx_cbind_designs <- function(ds) {
    if (length(ds) > 1L && xtx_is_remote(ds[[1L]])) {
        parent <- xtx_unsub(ds[[1L]])
        if (is.null(parent$scale) && all(vapply(ds, function(d) identical(xtx_unsub(d), parent), NA))) {
            cols <- lapply(ds, function(d) if (xtx_is_sub(d)) xtx_sub_cols(d) else seq_len(parent$p))
            keep <- unique(unlist(cols, use.names = FALSE))
            z <- xtx_design_columns(xtx_sub(parent, keep))
            return(lapply(cols, function(j) xtx_column_pick(z, match(j, keep))))
        }
    }
    lapply(ds, xtx_design_columns)
}

## cbind() of designs and columns: the same function for each class, as R
## asks of the methods of cbind() for arguments of several classes.
xtx_cbind <- function(..., deparse.level = 1) {
    args <- list(...)
    ## (names as cbind(): given, else the symbol of a vector)
    nm <- names(args) %||% character(length(args))
    if (!identical(as.integer(deparse.level), 0L)) {
        ex <- as.list(substitute(list(...)))[-1L]
        sym <- vapply(ex, is.symbol, NA)
        if (length(ex) == length(args)) nm[sym & nm == ""] <- vapply(ex[sym & nm == ""], as.character, "")
    }
    if (!is.null(xtx_graph_context$current) && any(vapply(args, xtx_graph_node, NA))) {
        names(args) <- nm
        return(xtx_defer("cbind", c(args, list(deparse.level = 0L))))
    }
    keep <- !vapply(args, is.null, NA)
    args <- args[keep]
    nm <- nm[keep]
    grouped <- vapply(args, inherits, NA, "xtx_group_stat")
    args[grouped] <- lapply(args[grouped], as.matrix)
    if (any(vapply(args, inherits, NA, "xtx_groups"))) {
        stop(
            "A grouping has no columns to bind: use one grouping of both keys, or `g %*% values` for a value per row.",
            call. = FALSE
        )
    }
    design <- vapply(args, xtx_is_any_design, NA)
    remote <- vapply(args, function(a) xtx_is_column(a) || xtx_is_remote(a), NA)
    if (any(remote) && any(design & !remote)) {
        stop("cbind() needs designs and columns that are all in memory, or all of one remote design.", call. = FALSE)
    }
    if (!any(remote) && design[1L] && sum(design) == 1L && inherits(args[[1L]], "xtx_matrix")) {
        out <- xtx_append_columns(args[[1L]], args[-1L], nm[-1L])
        if (!is.null(out)) return(out)
    }
    args[design] <- xtx_cbind_designs(args[design])
    if (!any(design | remote)) {
        names(args) <- nm
        return(do.call(cbind, args))
    }
    if (!any(remote)) {
        names(args) <- nm
        n <- nrow(args[[which(design)[1L]]])
        bad <- vapply(args, function(a) !(NROW(a) == n || is.null(dim(a)) && length(a) == 1L), NA)
        if (any(bad)) {
            stop(sprintf("The columns to bind must have %d rows, as the design.", n), call. = FALSE)
        }
        out <- do.call(cbind, args)
        if (!is.numeric(out) && !is.logical(out)) return(out)
        storage.mode(out) <- "double"
        return(xtx_dense_design(out))
    }
    for (i in seq_along(args)) {
        xtx_col_check(args[[i]], sprintf("..%d", i))
    }
    cn <- lapply(seq_along(args), function(i) {
        a <- args[[i]]
        colnames(a) %||% if (xtx_ncols(a) == 1L) nm[i] else character(xtx_ncols(a))
    })
    xtx_column_name(do.call(xtx_c_cbind, args), unlist(cn))
}

#' @rdname design_methods
#' @export
cbind.xtx_matrix <- xtx_cbind

#' @export
cbind.xtx_remote <- xtx_cbind

#' @export
cbind.xtx_sub <- xtx_cbind

#' @rdname design_methods
#' @export
cbind.xtx_column <- xtx_cbind

#' @export
cbind.xtx_groups <- xtx_cbind

#' @export
cbind.xtx_group_stat <- xtx_cbind

## rbind() of designs is the matrix of their rows: designs with other levels
## or transformations have no common design. One function for each class, as
## for cbind().
xtx_rbind <- function(..., deparse.level = 1) {
    args <- list(...)
    nm <- names(args) %||% character(length(args))
    if (!identical(as.integer(deparse.level), 0L)) {
        ex <- as.list(substitute(list(...)))[-1L]
        sym <- vapply(ex, is.symbol, NA)
        if (length(ex) == length(args)) nm[sym & nm == ""] <- vapply(ex[sym & nm == ""], as.character, "")
    }
    names(args) <- nm
    if (!is.null(xtx_graph_context$current) && any(vapply(args, xtx_graph_node, NA))) {
        return(xtx_defer("rbind", c(args, list(deparse.level = 0L))))
    }
    if (any(vapply(args, function(a) xtx_is_column(a) || xtx_is_remote(a), NA))) {
        stop("The rows of remote data stay in the database: make a view of both tables, and one design of it.", call. = FALSE)
    }
    if (any(vapply(args, inherits, NA, "xtx_groups"))) {
        stop("A grouping has no rows to bind: make one grouping of the values of both.", call. = FALSE)
    }
    dense <- vapply(args, function(a) xtx_is_any_design(a) || inherits(a, "xtx_group_stat"), NA)
    args[dense] <- lapply(args[dense], as.matrix)
    do.call(rbind, args)
}

#' @rdname design_methods
#' @export
rbind.xtx_matrix <- xtx_rbind

#' @export
rbind.xtx_remote <- xtx_rbind

#' @export
rbind.xtx_sub <- xtx_rbind

#' @export
rbind.xtx_column <- xtx_rbind

#' @export
rbind.xtx_groups <- xtx_rbind

#' @export
rbind.xtx_group_stat <- xtx_rbind

#' @export
rbind.xtx_graph_node <- xtx_rbind

## Which values of a design are missing: those of its matrix.
#' @rdname design_methods
#' @export
is.na.xtx_matrix <- function(x) is.na(if (xtx_is_remote(x)) xtx_design_columns(x) else as.matrix(x))

#' @export
is.na.xtx_remote <- is.na.xtx_matrix

#' @export
is.na.xtx_sub <- is.na.xtx_matrix

#' @export
is.na.xtx_group_stat <- function(x) is.na(as.matrix(x))

#' @rdname design_methods
#' @export
anyNA.xtx_matrix <- function(x, recursive = FALSE) {
    if (xtx_is_remote(x)) {
        return(anyNA(xtx_design_columns(x)))
    }
    if (design_finite(x)) {
        return(FALSE)
    }
    ## (an infinite value is not missing: read the rows that are not finite)
    rows <- which(!finite_rows(x))
    for (first in seq.int(1L, length(rows), by = 10000L)) {
        if (anyNA(as.matrix(x[rows[first:min(first + 9999L, length(rows))], ]))) return(TRUE)
    }
    FALSE
}

#' @export
anyNA.xtx_remote <- anyNA.xtx_matrix

#' @export
anyNA.xtx_sub <- anyNA.xtx_matrix

#' @export
anyNA.xtx_column <- function(x, recursive = FALSE) any(xtx_column_aggregates(x, "missing")$missing > 0)

#' @export
anyNA.xtx_group_stat <- function(x, recursive = FALSE) anyNA(as.matrix(x))

## ---- products ----

## Repeated columns of cbind(X, Z, y) need only one projection and one
## set of products. Reduce each operand separately so that x_i * (w * x_j)
## keeps its original order even when a partial product overflows.
xtx_product_index <- function(x) {
    sql <- unclass(x)$sql
    if (!anyDuplicated(sql)) return(NULL)
    first <- match(sql, sql)
    for (i in unique(first[duplicated(first)])) {
        if (!.Call(C_xtx_c_sql_repeatable, sql[i])) first[first == i] <- which(first == i)
    }
    keep <- unique(first)
    if (length(keep) < length(sql)) list(keep = keep, index = match(first, keep))
}

## X'Y of remote columns (X'X without y), a k x m matrix from one query. As
## in memory, a missing value in a column makes its products NA.
xtx_column_products <- function(x, y = NULL) {
    left <- xtx_product_index(x)
    right <- if (is.null(y)) left else xtx_product_index(y)
    x0 <- if (is.null(left)) x else xtx_column_pick(x, left$keep)
    y0 <- if (is.null(right) || is.null(y)) y else xtx_column_pick(y, right$keep)
    k <- xtx_ncols(x0)
    z <- if (is.null(y0)) x0 else xtx_c_cbind(x0, y0)
    kind <- as.numeric(rep_len(unclass(z)$notnull %||% FALSE, xtx_ncols(z)))
    kind[unclass(z)$sql == sprintf("(%s)", xtx_sql_double(1))] <- 2
    ## (each column is in several products: computed once, in a projection)
    z <- xtx_c_freeze(z)
    sql <- unclass(z)$sql
    m <- if (!is.null(y)) length(sql) - k
    fr <- unclass(z)$frame
    if (length(xtx_graph_context$counts) && !length(xtx_frame_root(fr)$carried)) {
        fr$nodes <- lapply(xtx_frame_nodes(fr), function(nd) nd$scalar_count %||% nd)
    }
    fr <- xtx_frame_ready(fr, sql, prune = TRUE)
    counts <- unname(Filter(function(nd) !is.null(nd$count_cache), xtx_frame_nodes(fr)))
    text <- function(field) vapply(counts, function(nd) nd[[field]] %||% "", "")
    row <- xtx_query(fr, xtx_sql_text(
        fr, "products", fr$src$select, fr$filter, sql, kind, if (!is.null(y)) k,
        text("id"), text("count_cte"), text("count_sql")
    ))
    if (is.null(xtx_nrows(fr))) xtx_remote_set_n(fr, row$n)
    for (i in seq_along(counts)) xtx_group_learn(counts[[i]]$count_cache, row[[paste0("g", i)]])
    out <- xtx_row_gram(row, k, m = m)
    if (!is.null(left) || !is.null(right)) {
        out <- out[left$index %||% seq_len(k), right$index %||% seq_len(ncol(out)), drop = FALSE]
    }
    a <- unclass(x)$cn
    b <- if (is.null(y)) a else unclass(y)$cn
    if (!is.null(a) || !is.null(b)) {
        dimnames(out) <- list(a, b)
    }
    out
}

## (with a remote design, crossprod.xtx_remote() is chosen)
#' @rdname design_methods
#' @method crossprod xtx_column
#' @export
crossprod.xtx_column <- function(x, y = NULL, ...) {
    if (!is.null(xtx_graph_context$current)) {
        return(xtx_defer_cross(sys.call(), c(list(x), if (!missing(y)) list(y), list(...)), parent.frame()))
    }
    a <- xtx_crossprod_args(sys.call(), c(list(x), if (!missing(y)) list(y), list(...)), parent.frame())
    if (!is.null(a)) {
        if (!is.null(a$weights) && is.null(a$by) && xtx_is_column(a$weights) && xtx_ncols(a$weights) == 1L) {
            return(xtx_column_products(a$x, a$weights * (a$y %||% a$x)))
        }
        if (!is.null(a$weights) || !is.null(a$by)) {
            stop(
                "`crossprod()` of remote columns takes only `x` and `y`: for weights, `crossprod(x, w * y)`.",
                call. = FALSE
            )
        }
        x <- a$x
        y <- a$y
    }
    if (!xtx_is_column(x) || !(is.null(y) || xtx_is_column(y))) {
        stop(
            "`crossprod(x, y)` of remote columns needs `y` to be columns of the same design, not a vector in memory.",
            call. = FALSE
        )
    }
    xtx_column_valid(x)
    xtx_column_products(x, y)
}

#' @rdname design_methods
#' @export
`%*%.xtx_column` <- function(x, y) {
    if (!is.null(xtx_graph_context$current)) {
        return(xtx_defer("%*%", list(x, y)))
    }
    if (!xtx_is_column(x) || !is.numeric(y) || is.object(y)) {
        stop(
            "Only `x %*% b`, `b` a numeric vector or matrix, and `crossprod(x, y)` multiply remote columns.",
            call. = FALSE
        )
    }
    k <- xtx_ncols(x)
    if (!is.matrix(y)) {
        ## (a vector is a column, or a row for one column: as in memory)
        y <- matrix(y, nrow = if (length(y) == k) k else 1L)
    }
    if (nrow(y) != k) {
        stop("non-conformable arguments", call. = FALSE)
    }
    checkmate::assert_matrix(y, mode = "numeric", min.cols = 1L, any.missing = FALSE, .var.name = "b")
    checkmate::assert_true(all(is.finite(y)), .var.name = "all(is.finite(b))")
    ## (several products of the columns: each computed once)
    z <- if (ncol(y) > 1L) xtx_c_freeze(x) else x
    a <- xtx_column_arith(z)
    sql <- vapply(
        seq_len(ncol(y)),
        function(j) {
            b <- vapply(y[, j], function(v) xtx_sql_double(as.double(v)), "")
            paste(sprintf("%s * %s", a, b), collapse = " + ")
        },
        ""
    )
    xtx_column_name(xtx_column(unclass(z)$frame, sql), colnames(y))
}

#' @rdname design_methods
#' @export
t.xtx_column <- function(x) structure(list(design = x), class = "xtx_t")

#' @method tcrossprod xtx_column
#' @export
tcrossprod.xtx_column <- function(x, y = NULL, ...) {
    a <- xtx_crossprod_args(sys.call(), c(list(x), if (!missing(y)) list(y), list(...)), parent.frame())
    if (!is.null(a)) {
        if (!is.null(a$weights) || !is.null(a$by)) {
            stop("`tcrossprod()` here takes only `x` and `y`. Scale the rows before taking the product.", call. = FALSE)
        }
        x <- a$x
        y <- a$y
    }
    if (is.null(y)) {
        stop("`tcrossprod(x)` would be an n x n matrix: `crossprod(x)` is t(x) %*% x.", call. = FALSE)
    }
    if (is.numeric(y) && !is.matrix(y)) {
        y <- matrix(y, ncol = 1L)
    }
    x %*% t(y)
}

## ---- sums ----

methods::setOldClass("xtx_column")

#' @rdname design_methods
#' @export
setMethod("colSums", "xtx_column", function(x, na.rm = FALSE, dims = 1, ...) {
    if (!is.null(xtx_graph_context$current)) return(xtx_defer("colSums", list(x, na.rm = na.rm, dims = dims, ...), TRUE))
    xtx_no_extra_args("colSums", ...)
    xtx_defaults_only(na.rm, dims)
    xtx_stat_columns(x, "sum")
})

#' @rdname design_methods
#' @export
setMethod("colMeans", "xtx_column", function(x, na.rm = FALSE, dims = 1, ...) {
    if (!is.null(xtx_graph_context$current)) return(xtx_defer("colMeans", list(x, na.rm = na.rm, dims = dims, ...), TRUE))
    xtx_no_extra_args("colMeans", ...)
    xtx_defaults_only(na.rm, dims)
    xtx_stat_columns(x, "mean")
})

#' @rdname design_methods
#' @export
setMethod("rowSums", "xtx_column", function(x, na.rm = FALSE, dims = 1, ...) {
    xtx_no_extra_args("rowSums", ...)
    xtx_defaults_only(na.rm, dims)
    xtx_c_rowsums(x)
})

#' @rdname design_methods
#' @export
setMethod("rowMeans", "xtx_column", function(x, na.rm = FALSE, dims = 1, ...) {
    xtx_no_extra_args("rowMeans", ...)
    xtx_defaults_only(na.rm, dims)
    xtx_c_rowsums(x) / xtx_ncols(x)
})

## Append a numeric term to the existing factor layout. Rebuild the cache,
## since every product and the term-to-column assignment have changed.
xtx_append_columns <- function(x, extra, nm) {
    if (is.null(x$setup) || xtx_is_comb(x) || !length(extra)) return(NULL)
    if (!all(vapply(extra, function(a) (is.numeric(a) || is.logical(a)) &&
            !is.object(a) && NROW(a) == nrow(x) && length(dim(a)) <= 2L, NA))) return(NULL)
    names(extra) <- nm
    z <- do.call(cbind, extra)
    if (!ncol(z)) return(x)
    storage.mode(z) <- "double"
    s <- x$setup
    s$factors <- cbind(rbind(s$factors, integer(s$nterms)), c(integer(s$nVar), 1L))
    s$nVar <- s$nVar + 1L
    s$nterms <- s$nterms + 1L
    s$contr1 <- c(s$contr1, list(NULL))
    s$contr2 <- c(s$contr2, list(NULL))
    s$nlevs <- c(s$nlevs, 0L)
    s$columns <- c(s$columns, ncol(z))
    s$count <- c(s$count, ncol(z))
    s$xnames <- c(s$xnames, colnames(z) %||% character(ncol(z)))
    s$assign <- c(s$assign, rep.int(s$nterms, ncol(z)))
    attr(s, "xtx_shared") <- new.env(parent = emptyenv())
    vars <- x$vars
    vars[[s$nVar]] <- z
    xtx_new_design(NULL, vars, x$contrasts, s)
}
