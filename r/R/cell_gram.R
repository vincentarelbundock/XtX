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
    fr <- s$group$design
    ## Identical sources let the existing planner combine these statements.
    row <- xtx_query(fr, xtx_sql_text(fr, "gram", s$sql, if (!total) cols, j))
    cache <- attr(s$group, "group_cache")
    if (!is.null(cache)) cache$G <- as.integer(row$n)
    if (total) return(if (row$present == row$n) as.double(row$total) else NA_real_)
    if (row$valid != row$n) return(ordinary())
    xtx_row_gram(row, length(cols), s$cn[cols])
}
