## Keep the original key for the join. Its codes would require a second
## lookup, and converting a floating point key to text can lose precision.
xtx_lazy_stat <- function(x, stat, g, weights) {
    xtx_groups_check(g, "by")
    key <- g$lazy_key
    if (xtx_is_any_design(x)) {
        xtx_groups_design(xtx_unsub(x), g)
        if (!ncol(x)) return(NULL)
        cn <- colnames(x)
        z <- xtx_design_columns(x)
    } else {
        cn <- xtx_groups_colnames(x)
        z <- xtx_groups_col(x, g, "x")
    }
    den <- "COUNT(*)"
    if (!is.null(weights)) {
        w <- xtx_groups_col(weights, g, "weights")
        if (xtx_ncols(w) != 1L) stop("`weights` must be one column.", call. = FALSE)
        ## SQL division by zero differs across engines.
        if (stat == "mean" && inherits(xtx_con(g$design), "xtx_db")) return(NULL)
        z <- z * w
        den <- sprintf("SUM(CAST((%s) AS DOUBLE))", unclass(w)$sql)
    }
    keys <- unclass(key)$sql
    v <- unclass(z)$sql
    fr <- xtx_frame_ready(xtx_column_frame(key, z), c(keys, v))
    nested <- any(vapply(xtx_frame_nodes(fr), function(nd) nd$kind == "group", NA))
    sums <- sprintf("SUM(CAST((%s) AS DOUBLE))", v)
    if (stat == "mean") sums <- sprintf("(%s / %s)", sums, den)
    items <- c(
        sprintf("%s AS k%d", keys, seq_along(keys)),
        sprintf("CASE WHEN COUNT((%s)) = COUNT(*) THEN %s END AS v%d", v, sums, seq_along(v))
    )
    prefix <- sprintf("SELECT %s FROM ", paste(items, collapse = ", "))
    suffix <- sprintf(" AS s WHERE %s GROUP BY %s", fr$filter, paste(keys, collapse = ", "))
    sql <- paste0(prefix, "(", fr$src$select, ")", suffix)
    if (length(cn) != length(v)) cn <- NULL
    eager <- g
    eager$lazy_key <- NULL
    structure(
        list(group = g, sql = sql, k = length(v), cn = cn, nested = nested,
             prefix = prefix, suffix = suffix, frame = fr,
             args = list(x, stat, eager, weights)),
        class = "xtx_group_stat"
    )
}

xtx_group_join <- function(x) {
    key <- x$group$lazy_key
    keys <- unclass(key)$sql
    fr <- unclass(key)$frame
    stem <- xtx_node_stem("grp", fr)
    cols <- paste0(stem, "_", seq_len(x$k))
    on <- paste(sprintf("%s = l.k%d", keys, seq_along(keys)), collapse = " AND ")
    ## A later sweep reads the previous rows twice. Bind them once
    ## when rendering the frame, after combining all input nodes.
    cte <- NULL
    sql <- x$sql
    if (x$nested) {
        fr <- x$frame
        cte <- paste0(stem, "_rows")
        sql <- paste0(x$prefix, cte, x$suffix)
    }
    nd <- xtx_node("group", stem, cols, xtx_frame_nodes(fr),
                   sprintf("l.v%d AS %s", seq_len(x$k), cols),
                   sprintf(" LEFT JOIN (%s) AS l ON %s", sql, on))
    nd$cte <- cte
    xtx_column(xtx_frame_add(fr, nd), paste0("s.", cols))
}

#' @export
#' @method crossprod xtx_group_stat
crossprod.xtx_group_stat <- function(x, y = NULL, ...) {
    if (!is.null(y)) {
        if (inherits(x, "xtx_group_stat")) x <- as.matrix(x)
        if (inherits(y, "xtx_group_stat")) y <- as.matrix(y)
        return(crossprod(x, y, ...))
    }
    ij <- which(upper.tri(matrix(FALSE, x$k, x$k), diag = TRUE), arr.ind = TRUE)
    products <- sprintf("v%d * v%d", ij[, 1L], ij[, 2L])
    items <- sprintf("CASE WHEN COUNT(%s) = COUNT(*) THEN SUM(%s) END AS p%d",
                     products, products, seq_along(products))
    sql <- sprintf("SELECT %s FROM (%s) AS s", paste(items, collapse = ", "), x$sql)
    row <- xtx_query(x$group$design, sql)
    out <- matrix(0, x$k, x$k, dimnames = if (!is.null(x$cn)) list(x$cn, x$cn))
    if (x$group$G) out[ij] <- out[ij[, 2:1, drop = FALSE]] <- as.numeric(row[1L, ])
    out
}

#' @export
dim.xtx_group_stat <- function(x) c(x$group$G, x$k)

#' @export
dimnames.xtx_group_stat <- function(x) {
    lv <- x$group$levels
    list(if (ncol(lv) == 1L) as.character(lv[[1L]]), x$cn)
}

#' @export
as.matrix.xtx_group_stat <- function(x, ...) do.call(design_statistic, x$args)

#' @export
print.xtx_group_stat <- function(x, ...) {
    print(as.matrix(x), ...)
    invisible(x)
}

#' @export
`[.xtx_group_stat` <- function(x, ...) as.matrix(x)[...]

#' @export
Ops.xtx_group_stat <- function(e1, e2) {
    if (inherits(e1, "xtx_group_stat")) e1 <- as.matrix(e1)
    if (missing(e2)) return(do.call(.Generic, list(e1)))
    if (inherits(e2, "xtx_group_stat")) e2 <- as.matrix(e2)
    do.call(.Generic, list(e1, e2))
}

#' @export
length.xtx_group_stat <- function(x) prod(dim(x))

#' @export
t.xtx_group_stat <- function(x) t(as.matrix(x))

#' @export
Math.xtx_group_stat <- function(x, ...) do.call(.Generic, list(as.matrix(x), ...))

#' @export
Summary.xtx_group_stat <- function(..., na.rm = FALSE) {
    args <- lapply(list(...), function(x) if (inherits(x, "xtx_group_stat")) as.matrix(x) else x)
    do.call(.Generic, c(args, list(na.rm = na.rm)))
}
