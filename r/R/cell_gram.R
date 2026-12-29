## Keep a cell table in SQL when its consumers need a normalized
## Gram or column totals. Require the same node on both sides of division:
## two groupings with equal lengths need not have aligned rows.
xtx_cell_reduction <- function(op, args) {
    selected <- function(z, keep_matrix = FALSE) {
        if (!xtx_graph_node(z) || z$op != "[") return(NULL)
        a <- z$args
        if (length(a) != 3L + keep_matrix || !identical(a[[2L]], quote(expr = )) ||
            (keep_matrix && !identical(a[["drop"]], FALSE))) return(NULL)
        if (identical(a[[3L]], quote(expr = ))) return(NULL)
        j <- a[[3L]]
        if (!is.numeric(j) || is.object(j) || !is.null(dim(j)) || !length(j) ||
            any(!is.finite(j) | j < 1 | j != floor(j)) || (!keep_matrix && length(j) != 1L)) return(NULL)
        list(source = a[[1L]], index = j)
    }
    z <- args[[1L]]
    cols <- NULL
    if (op == "sum" && length(args) == 2L && identical(args$na.rm, FALSE)) {
        one <- selected(z)
    } else if (op == "crossprod" && length(args) == 1L && z$op == "/") {
        scale <- z$args[[2L]]
        if (!xtx_graph_node(scale) || scale$op != "sqrt" || length(scale$args) != 1L) return(NULL)
        one <- selected(scale$args[[1L]])
        if (is.null(one)) return(NULL)
        num <- z$args[[1L]]
        if (!identical(num, one$source)) {
            pick <- selected(num, TRUE)
            if (is.null(pick) || !identical(pick$source, one$source)) return(NULL)
            cols <- pick$index
        }
    } else return(NULL)
    s <- one$source
    if (!xtx_graph_node(s) || s$done) return(NULL)
    g <- if (s$op == "crossprod" && length(s$args) == 2L && !inherits(s$args[[2L]], "xtx_groups")) {
        s$args[[1L]]
    } else if (s$op == "design_statistic" && identical(s$args[[2L]], "sum")) s$args[[3L]]
    if (!inherits(g, "xtx_groups") || !inherits(g$design, "xtx_remote") || isTRUE(g$matched)) return(NULL)
    list(s, one$index, cols, op == "sum")
}

xtx_cell_reduce <- function(s, j, cols, total) {
    ordinary <- function() {
        m <- if (inherits(s, "xtx_group_stat")) as.matrix(s) else s
        if (total) return(sum(m[, j]))
        a <- if (is.null(cols)) m else m[, cols, drop = FALSE]
        crossprod(a / sqrt(m[, j]))
    }
    if (!inherits(s, "xtx_group_stat") || j > s$k || any(cols > s$k)) return(ordinary())
    if (is.null(cols)) cols <- seq_len(s$k)
    d <- sprintf("s.v%d", j)
    items <- "COUNT(*) AS ng"
    if (total) {
        items <- c(items, sprintf("COALESCE(SUM(%s), 0) AS val", d), sprintf("COUNT(%s) AS present", d))
    } else {
        p <- length(cols)
        ij <- which(upper.tri(matrix(FALSE, p, p), diag = TRUE), arr.ind = TRUE)
        ## Preserve the division before multiplication. Do not evaluate
        ## sqrt() on a negative value or divide by a zero denominator.
        ok <- sprintf("%1$s > 0 AND isfinite(%1$s)", d)
        den <- sprintf("SQRT(CASE WHEN %s THEN %s END)", ok, d)
        a <- sprintf("(s.v%d / %s)", cols, den)
        products <- sprintf("%s * %s", a[ij[, 1L]], a[ij[, 2L]])
        items <- c(items, sprintf("COUNT(CASE WHEN %s THEN 1 END) AS valid", ok),
                   sprintf("COALESCE(SUM(%s), 0) AS p%d", products, seq_along(products)),
                   sprintf("COUNT(s.v%d) AS n%d", cols, seq_along(cols)))
    }
    ## Identical sources let the existing planner combine these statements.
    sql <- sprintf("SELECT %s FROM (%s) AS s WHERE 1 = 1", paste(items, collapse = ", "), s$sql)
    row <- xtx_query(s$group$design, sql)
    cache <- attr(s$group, "group_cache")
    if (!is.null(cache)) cache$G <- as.integer(row$ng)
    if (total) return(if (row$present == row$ng) as.double(row$val) else NA_real_)
    if (row$valid != row$ng) return(ordinary())
    missing <- as.numeric(row[1L, paste0("n", seq_len(p)), drop = FALSE]) != row$ng
    values <- as.numeric(row[1L, paste0("p", seq_along(products)), drop = FALSE])
    values[missing[ij[, 1L]] | missing[ij[, 2L]]] <- NA_real_
    cn <- s$cn[cols]
    out <- matrix(0, p, p, dimnames = if (!is.null(cn)) list(cn, cn))
    out[ij] <- out[ij[, 2:1, drop = FALSE]] <- values
    out
}
