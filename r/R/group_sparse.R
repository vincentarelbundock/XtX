## In a fused expression a grouped single column scales rows of a grouped
## matrix. Divide only stored entries, preserving structural zeros.
xtx_sparse_divide <- function(x, d) {
    if (inherits(d, "xtx_group_stat")) d <- as.matrix(d)
    if (!is.matrix(d) || ncol(d) != 1L) return(x / d)
    if (inherits(x, "xtx_group_stat")) x <- as.matrix(x)
    if (nrow(x) != nrow(d)) stop("The row scale must have one value per group.", call. = FALSE)
    d <- as.numeric(d)
    if (inherits(x, "dgCMatrix")) {
        if (any(!is.finite(d) | d == 0)) stop("Sparse row divisors must be finite and nonzero.", call. = FALSE)
        x@x <- x@x / d[x@i + 1L]
        return(x)
    }
    x / d
}

## Recognise N' (N / d) and N' (b / d). Keep the actual denominator and
## right-hand side nodes so other consumers can still use their results.
xtx_sparse_args <- function(N, ratio) {
    is_op <- function(x, op) xtx_graph_node(x) && !x$done && x$op == op && length(x$args) == 2L
    if (!is_op(N, "crossprod") || !is_op(ratio, "/")) return(NULL)
    g <- N$args[[1L]]
    wh <- N$args[[2L]]
    b <- ratio$args[[1L]]
    d <- ratio$args[[2L]]
    if (!inherits(g, "xtx_deferred_groups") || !is.null(g$weights) || !is_op(wh, "*") ||
        !is_op(d, "crossprod") || !identical(d$args[[1L]], g) || !xtx_is_column(d$args[[2L]]) ||
        xtx_ncols(d$args[[2L]]) != 1L || xtx_is_db(xtx_con(g$design))) return(NULL)
    w <- wh$args[[1L]]
    h <- wh$args[[2L]]
    if (!inherits(h, "xtx_deferred_groups") || !is.null(h$weights) ||
        !xtx_is_column(w) || !identical(xtx_column_key(w), xtx_column_key(d$args[[2L]])) ||
        xtx_ncols(attr(h, "group_cache")$key) != 1L || xtx_ncols(attr(g, "group_cache")$key) != 1L) return(NULL)
    for (x in list(w, attr(g, "group_cache")$key, attr(h, "group_cache")$key)) {
        if (!.Call(C_xtx_c_sql_repeatable, unclass(x)$sql[[1L]])) return(NULL)
    }
    if (identical(N, b)) return(list(g, wh, d, NULL))
    if (!is_op(b, "crossprod") || !identical(b$args[[1L]], g) || !is_op(b$args[[2L]], "*")) return(NULL)
    rhs <- b$args[[2L]]$args
    if (!xtx_is_column(rhs[[1L]]) || !identical(xtx_column_key(rhs[[1L]]), xtx_column_key(w)) ||
        !(xtx_is_column(rhs[[2L]]) || inherits(rhs[[2L]], "xtx_remote"))) return(NULL)
    list(g, wh, d, b)
}

xtx_sparse_product <- function(g, h, d, b) {
    z <- xtx_sparse_products(g, h, d, b, is.null(b))
    if (is.null(b)) z$gram else z$rhs
}

## Both products can share one grouped scan and one result frame.
xtx_sparse_pairs <- function(batch, paired) {
    sparse <- which(vapply(batch, function(x) x$op == "sparse_product", NA))
    for (i in sparse) {
        x <- batch[[i]]
        if (paired[i] || !is.null(x$args[[4L]])) next
        for (j in sparse) {
            y <- batch[[j]]
            if (paired[j] || is.null(y$args[[4L]]) || !identical(x$args[1:3], y$args[1:3])) next
            a <- xtx_graph_value(y$args)
            result <- xtx_sparse_products(a[[1L]], a[[2L]], a[[3L]], a[[4L]])
            x$value <- result$gram
            y$value <- result$rhs
            paired[c(i, j)] <- TRUE
            break
        }
    }
    paired
}

xtx_sparse_products <- function(g, h, d, b, gram = TRUE) {
    xtx_groups_design(g$design, h)
    collected <- function() {
        N <- crossprod(g, h)
        list(gram = if (gram) crossprod(N, xtx_sparse_divide(N, d)),
             rhs = if (!is.null(b)) crossprod(N, xtx_sparse_divide(b, d)))
    }
    if (!inherits(d, "xtx_group_stat") || (!is.null(b) && !inherits(b, "xtx_group_stat"))) {
        ## A design_compute() between recording the product and executing
        ## it may already have collected the grouped inputs.
        return(collected())
    }
    key <- xtx_lazy_stat(1, "sum", h, NULL)
    fr <- xtx_frame_merge(d$frame, key$frame)
    if (!is.null(b)) fr <- xtx_frame_merge(fr, b$frame)
    vals <- c(d$keys, key$keys, d$expressions, b$expressions)
    fr <- xtx_frame_ready(fr, vals, prune = TRUE)
    names <- sprintf("v%d", seq_along(b$expressions))
    items <- paste(vals, "AS", c("kg", "kh", "wt", names))
    ## GROUPING SETS sums the denominator and RHS directly over rows of
    ## each group. Summing cell totals instead would regroup signed weights.
    totals <- sprintf("CASE WHEN COUNT(%s) = COUNT(*) THEN SUM(CAST(%s AS DOUBLE)) END AS %s",
                      names, names, names)
    sql <- sprintf(paste(
        "WITH raw AS (SELECT %s FROM (%s) AS s WHERE %s),",
        "sums AS (SELECT kg, kh, GROUPING(kh) AS total, COUNT(*) AS nr, %s",
        "FROM raw GROUP BY GROUPING SETS ((kg, kh), (kg))),",
        "cells AS (SELECT kg, kh, n, nr FROM sums WHERE total = 0),",
        "totals AS (SELECT *, COUNT(*) OVER () AS ng FROM sums WHERE total = 1),",
        "a AS (SELECT c.kg, c.kh, c.n, c.nr, t.ng, CASE WHEN t.n IS NULL OR NOT isfinite(t.n) OR t.n = 0",
        "THEN error('Sparse row divisors must be finite and nonzero.') ELSE t.n END AS d%s",
        "FROM cells c JOIN totals t ON c.kg = t.kg)"),
        paste(items, collapse = ", "), fr$src$select, fr$filter,
        paste(c("CASE WHEN COUNT(wt) = COUNT(*) THEN SUM(CAST(wt AS DOUBLE)) END AS n", totals), collapse = ", "),
        if (length(names)) paste0(", ", paste(names, collapse = ", ")) else "")
    queries <- character()
    if (gram) {
        info <- if (length(names)) "NULL AS nr, NULL AS ng" else "SUM(a.nr) AS nr, MAX(a.ng) AS ng"
        fields <- c(info, "SUM(a.n * (c.n / a.d)) AS z", "SUM(c.n * (a.n / a.d)) AS zt",
                    if (length(names)) paste("NULL AS", names))
        queries <- sprintf(paste("SELECT 0 AS tag, a.kh AS i, c.kh AS j, %s",
                                 "FROM a JOIN cells c ON a.kg = c.kg AND a.kh <= c.kh GROUP BY a.kh, c.kh"),
                           paste(fields, collapse = ", "))
    }
    if (length(names)) {
        products <- sprintf("CASE WHEN COUNT(%s) = COUNT(*) THEN SUM(n * (%s / d)) END AS %s", names, names, names)
        queries <- c(queries, sprintf(paste("SELECT 1 AS tag, kh AS i, kh AS j, SUM(nr) AS nr, MAX(ng) AS ng,",
                                            "NULL AS z, NULL AS zt, %s FROM a GROUP BY kh"),
                                      paste(products, collapse = ", ")))
    }
    rows <- xtx_query(fr, paste(sql, paste(queries, collapse = " UNION ALL ")))
    ## Each observed level occurs exactly once on the diagonal and RHS.
    rhs <- rows$tag == 1L
    keep <- if (length(names)) rhs else rows$i == rows$j
    keys <- rows$i[keep]
    if (xtx_key_rounded(fr, key$keys, list(keys))) return(collected())
    ord <- xtx_key_order(list(keys), FALSE)
    levels <- keys[ord]
    G <- length(levels)
    cache <- attr(h, "group_cache")
    cache$G <- G
    cache$levels <- stats::setNames(xtx_key_levels(data.frame(levels)), cache$names)
    cache$counts <- as.numeric(rows$nr[keep])[ord]
    cache$summary <- xtx_group_sizes(cache$counts)
    first <- attr(g, "group_cache")
    first$G <- if (G) as.integer(rows$ng[keep][1L]) else 0L
    xtx_remote_set_n(fr, sum(cache$counts))
    if (gram) {
        i <- match(rows$i, levels)
        j <- match(rows$j, levels)
        off <- !rhs & i != j
        S <- Matrix::sparseMatrix(i = c(i[!rhs], j[off]), j = c(j[!rhs], i[off]),
                                  x = c(rows$z[!rhs], rows$zt[off]), dims = c(G, G))
    }
    if (length(names)) {
        B <- as.matrix(rows[rhs, names, drop = FALSE])[ord, , drop = FALSE]
        B <- methods::new("dgeMatrix", Dim = dim(B), Dimnames = list(NULL, b$cn), x = as.numeric(B))
    }
    list(gram = if (gram) S, rhs = if (length(names)) B)
}
