## Keep the original key for the join. Its codes would require a second
## lookup, and converting a floating point key to text can lose precision.
xtx_lazy_stat <- function(x, stat, g, weights) {
    if (!stat %in% c("sum", "mean")) return(xtx_stat_extra(x, stat, g, weights))
    deferred <- inherits(g, "xtx_deferred_groups") && !xtx_is_db(xtx_con(g$design))
    if (!deferred) xtx_groups_check(g, "by")
    key <- g$lazy_key
    if (xtx_is_any_design(x)) {
        xtx_groups_design(xtx_unsub(x), g)
        width <- if (inherits(x, "xtx_remote")) x$p else ncol(x)
        if (!width) return(NULL)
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
    if (deferred) {
        ## Validate only the rows of the design, as part of the grouped query.
        keys <- sprintf(paste0("CASE WHEN (%s) IS NULL OR (typeof(%s) IN ('FLOAT','DOUBLE') ",
                               "AND isnan(TRY_CAST((%s) AS DOUBLE))) THEN error('group key has missing values') ",
                               "ELSE (%s) END"), keys, keys, keys, keys)
    }
    v <- unclass(z)$sql
    fr <- xtx_frame_ready(xtx_column_frame(key, z), c(keys, v), prune = TRUE)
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
    structure(
        list(group = g, sql = sql, k = length(v), cn = cn, nested = nested,
             prefix = prefix, suffix = suffix, frame = fr, nkeys = length(keys),
             keys = keys, expressions = v),
        class = "xtx_group_stat"
    )
}

## Use the very same validated key, columns and row filter as the mean.
## The input to this rewrite is always an unweighted mean of x by g.
xtx_remote_within <- function(x, g, m) {
    centered <- x - g %*% m
    if (!inherits(m, "xtx_group_stat") || m$nkeys != 1L || m$nested) return(crossprod(centered))
    fr <- m$frame
    con <- xtx_con(fr)
    dialect <- if (xtx_is_db(con)) con$dialect else "duckdb"
    cols <- sprintf("CAST((%s) AS DOUBLE) AS x%d", m$expressions, seq_len(m$k))
    rows <- sprintf("SELECT %s AS g, %s FROM (%s) AS s WHERE %s",
                    m$keys, paste(cols, collapse = ", "), fr$src$select, fr$filter)
    sql <- xtx_sql_text(fr, "within", dialect, g$G, m$k, rows, xtx_nrows(fr) %||% 0)
    if (!nzchar(sql)) return(crossprod(centered))
    row <- xtx_query(fr, sql)
    if (!isTRUE(as.logical(row$valid))) return(crossprod(centered))
    xtx_remote_set_n(fr, row$nrows)
    out <- matrix(0, m$k, m$k)
    ij <- which(upper.tri(out, diag = TRUE), arr.ind = TRUE)
    out[ij] <- out[ij[, 2:1, drop = FALSE]] <- as.numeric(row[1L, seq_len(nrow(ij))])
    cn <- unclass(centered)$cn
    if (!is.null(cn)) dimnames(out) <- list(cn, cn)
    out
}

## When no grouped reduction supplied the count, request one scalar.
## Use the same key validation and missing-row filter as grouped sums.
xtx_group_count <- function(g) {
    cache <- attr(g, "group_cache")
    if (!is.null(cache$G)) return(cache$G)
    if (xtx_is_db(xtx_con(g$design))) return(g$G)
    grouped <- xtx_lazy_stat(1, "sum", g, NULL)
    sql <- sprintf("SELECT COUNT(*) AS ng FROM (%s) AS grouped_rows", grouped$sql)
    cache$G <- as.integer(xtx_query(g$design, sql)$ng)
    cache$G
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
    items <- sprintf("l.v%d AS %s", seq_len(x$k), cols)
    cache <- attr(x$group, "group_cache")
    requested <- !is.null(cache) && is.null(cache$G) && !xtx_is_db(xtx_con(x$group$design)) &&
        any(vapply(xtx_graph_context$counts, identical, NA, cache))
    if (requested) items <- c(items, sprintf("l.ng AS %s_ng", stem))
    lookup_join <- function(sql) {
        ## Count the grouped rows before the join expands them again.
        if (requested) sql <- sprintf("SELECT *, COUNT(*) OVER () AS ng FROM (%s) AS grouped_rows", sql)
        sprintf(" LEFT JOIN (%s) AS l ON %s", sql, on)
    }
    nd <- xtx_node("group", stem, cols, xtx_frame_nodes(fr), items, lookup_join(sql))
    ## Repeating a factor lookup costs a second join. Restrict the
    ## extra CTE to one prediction column, leaving wide inputs inline.
    producers <- xtx_frame_nodes(x$frame)
    if (length(producers) == 1L) {
        p <- producers[[1L]]
        if (p$kind == "mult" && is.null(p$ref$scale) && nzchar(p$join) && length(p$cols) == 1L) {
            name <- paste0(stem, "_rows")
            nd$shared_input <- list(source = x$frame$src$select, cte = name,
                                    join = lookup_join(paste0(x$prefix, name, x$suffix)))
        }
    }
    if (requested) {
        nd$count_cache <- cache
        ## Only a terminal product can bind a grouped query in the same
        ## scope as both the join and the scalar count. Keep the ordinary
        ## node for other consumers, nested inputs and arbitrary SQL.
        name <- paste0(stem, "_groups")
        if (!length(producers) && length(x$expressions) && !is.null(x$frame$src$base_table) &&
            !grepl(name, x$sql, ignore.case = TRUE) &&
            all(vapply(c(keys, x$expressions), function(e) .Call(C_xtx_c_sql_repeatable, e), NA))) {
            alt <- nd
            alt$count_cte <- name
            alt$count_sql <- sql
            alt$join <- sprintf(" LEFT JOIN %s AS l ON %s", name, on)
            ## A key participating in an equality match cannot be NULL.
            ## Carry only a hit flag to preserve zero on an unmatched join.
            items[length(items)] <- sprintf("l.k1 IS NOT NULL AS %s_ng", stem)
            alt$items <- paste(items, collapse = ", ")
            nd$scalar_count <- alt
        }
    }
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
    items <- sprintf("CASE WHEN COUNT(%s) = COUNT(*) THEN COALESCE(SUM(%s), 0) END AS p%d",
                     products, products, seq_along(products))
    sql <- sprintf("SELECT %s, COUNT(*) AS ng FROM (%s) AS s", paste(items, collapse = ", "), x$sql)
    row <- xtx_query(x$group$design, sql)
    out <- matrix(0, x$k, x$k, dimnames = if (!is.null(x$cn)) list(x$cn, x$cn))
    cache <- attr(x$group, "group_cache")
    if (!is.null(cache)) cache$G <- as.integer(row$ng)
    out[ij] <- out[ij[, 2:1, drop = FALSE]] <- as.numeric(row[1L, seq_along(items)])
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
as.matrix.xtx_group_stat <- function(x, ...) {
    ## Read the grouped relation directly. Its rows are already unique,
    ## so ordering the keys also gives the permutation of the values.
    g <- x$group
    res <- xtx_query(g$design, x$sql)
    if (any(res$bad_weight > 0, na.rm = TRUE)) xtx_frequency_error()
    keys <- res[seq_len(x$nkeys)]
    for (j in seq_along(keys)) {
        if (is.factor(keys[[j]])) keys[[j]] <- as.character(keys[[j]])
        if (is.logical(keys[[j]])) keys[[j]] <- as.integer(keys[[j]])
    }
    ord <- do.call(order, c(unname(as.list(keys)), method = "radix"))
    cache <- attr(g, "group_cache")
    if (!is.null(cache)) {
        cache$G <- nrow(keys)
        if (is.null(cache$levels)) {
            names(keys) <- cache$names
            levels <- keys[ord, , drop = FALSE]
            rownames(levels) <- NULL
            cache$levels <- levels
        }
    }
    out <- as.matrix(res[x$nkeys + seq_len(x$k)])
    storage.mode(out) <- "double"
    xtx_groups_dimnames(out[ord, , drop = FALSE], g, x$cn)
}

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
