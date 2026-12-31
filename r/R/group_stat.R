## Keep the original key for the join. Its codes would require a second
## lookup, and converting a floating point key to text can lose precision.
xtx_lazy_stat <- function(x, stat, g, weights) {
    if (!stat %in% c("sum", "mean")) return(xtx_stat_extra(x, stat, g, weights))
    key <- xtx_groups_key(g)
    ## (only DuckDB refuses a missing key inside a statement)
    if (xtx_is_db(xtx_con(g$design))) xtx_group_info(g)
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
    w <- NULL
    if (!is.null(weights)) {
        w <- xtx_groups_col(weights, g, "weights")
        if (xtx_ncols(w) != 1L) stop("`weights` must be one column.", call. = FALSE)
        ## SQL division by zero differs across engines.
        if (stat == "mean" && inherits(xtx_con(g$design), "xtx_db")) return(NULL)
    }
    xtx_group_stat(g, stat, key, z, w, cn)
}

## A statistic by group, whose statement the core writes (xtx_sql_reduce()
## in core/sqltext.c). `sql`: the statement for a join or another statement
## to read, where the database itself refuses a missing key and an invalid
## weight; `query(source, strict, text)`: the statement over another relation
## than the frame, or for as.matrix(), which checks its rows.
xtx_group_stat <- function(g, stat, key, x, w, cn) {
    keys <- unclass(key)$sql
    v <- unclass(x)$sql
    fr <- xtx_frame_ready(xtx_column_frame(key, x, w), c(keys, v, unclass(w)$sql), prune = TRUE)
    query <- function(source = sprintf("(%s)", fr$src$select), strict = TRUE, text = NULL) {
        xtx_sql_reduce(fr, stat, keys, v, unclass(w)$sql, source, strict, text)
    }
    k <- length(v) * (1L + (stat == "mean_sd"))
    structure(
        ## Repeated lookups of this statistic share a join in the merged frame.
        list(group = g, sql = query(), k = k, stem = xtx_node_stem("grp", fr),
             cn = if (length(cn) == length(v)) rep(cn, length.out = k),
             nested = any(vapply(xtx_frame_nodes(fr), function(nd) nd$kind == "group", NA)),
             query = query, frame = fr, nkeys = length(keys), keys = keys,
             expressions = if (is.null(w)) v else xtx_sql_fn("*", v, unclass(w)$sql)),
        class = "xtx_group_stat"
    )
}

## The symmetric matrix whose upper triangle, by column, is in the first
## columns of a row; with m, the k x m matrix there. n1, ..., if any: the
## values present in each column of the factor (of the k, then of the m), of
## the row's n.
xtx_row_gram <- function(row, k, cn = NULL, m = NULL) {
    out <- matrix(0, k, m %||% k, dimnames = if (!is.null(cn)) list(cn, cn))
    ij <- which(if (is.null(m)) upper.tri(out, diag = TRUE) else out == 0, arr.ind = TRUE)
    v <- vapply(row[seq_len(nrow(ij))], as.double, 0)
    v[is.na(v)] <- NaN # NULL: SQLite has no NaN (a sum of no rows is 0 in SQL)
    out[ij] <- v
    if (is.null(m)) out[ij[, 2:1, drop = FALSE]] <- v
    missing <- vapply(seq_len(k + (m %||% 0L)), function(j) {
        n <- row[[paste0("n", j)]]
        !is.null(n) && as.numeric(n) != as.numeric(row$n)
    }, NA)
    out[missing[seq_len(k)], ] <- NA_real_
    out[, if (is.null(m)) missing else missing[-seq_len(k)]] <- NA_real_
    out
}

## When no grouped reduction supplied the count, request one scalar.
## Use the same key validation and missing-row filter as grouped sums.
xtx_group_count <- function(g) {
    cache <- attr(g, "group_cache")
    if (!is.null(cache$G)) return(cache$G)
    if (xtx_is_db(xtx_con(g$design))) return(xtx_group_info(g)$G)
    grouped <- xtx_lazy_stat(1, "sum", g, NULL)
    xtx_group_learn(cache, xtx_query(g$design, xtx_sql_count(g$design, grouped$sql))$n)
    cache$G
}

xtx_group_join <- function(x) {
    key <- xtx_groups_key(x$group)
    keys <- unclass(key)$sql
    fr <- unclass(key)$frame
    stem <- x$stem
    cols <- paste0(stem, "_", seq_len(x$k))
    ## A later sweep reads the previous rows twice. Bind them once
    ## when rendering the frame, after combining all input nodes.
    cte <- NULL
    sql <- x$sql
    if (x$nested) {
        fr <- x$frame
        cte <- paste0(stem, "_rows")
        sql <- x$query(cte)
    }
    cache <- attr(x$group, "group_cache")
    requested <- !is.null(cache) && is.null(cache$G) && isTRUE(x$group$lazy) && !xtx_is_db(xtx_con(x$group$design))
    count <- if (requested) paste0(stem, "_ng")
    items <- xtx_sql_text(fr, "joined", cols, count)
    lookup_join <- function(sql) xtx_sql_text(fr, "join", sprintf("(%s)", sql), keys, NULL, requested)
    nd <- xtx_node("group", stem, cols, xtx_frame_nodes(fr), items, lookup_join(sql))
    ## Repeating a factor lookup costs a second join. Restrict the
    ## extra CTE to one prediction column, leaving wide inputs inline.
    producers <- xtx_frame_nodes(x$frame)
    ## (their SQL is in the join, with the temporary tables that it names)
    nd$held <- producers
    if (length(producers) == 1L) {
        p <- producers[[1L]]
        if (p$kind == "mult" && is.null(p$ref$scale) && nzchar(p$join) && length(p$cols) == 1L) {
            name <- paste0(stem, "_rows")
            nd$shared_input <- list(source = x$frame$src$select, cte = name,
                                    join = lookup_join(x$query(name)))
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
            alt$join <- xtx_sql_text(fr, "join", name, keys)
            ## A key participating in an equality match cannot be NULL.
            ## Carry only a hit flag to preserve zero on an unmatched join.
            alt$items <- xtx_sql_text(fr, "joined", cols, count, TRUE)
            nd$scalar_count <- alt
        }
    }
    nd$cte <- cte
    out <- xtx_column_name(xtx_column(xtx_frame_add(fr, nd), paste0("s.", cols)), x$cn)
    attr(out, "xtx_lookup") <- x$lookup
    out
}

#' @export
#' @method crossprod xtx_group_stat
crossprod.xtx_group_stat <- function(x, y = NULL, ...) {
    args <- c(list(x), if (!missing(y)) list(y), list(...))
    ## Resolve names dropped by the primitive without putting a lazy
    ## statistic in a literal call. Formatting that call on a database
    ## error may request its dimensions while the connection is busy.
    nm <- xtx_crossprod_names(sys.call(), parent.frame())
    named <- nm != ""
    free <- setdiff(c("x", "y"), nm[named])
    if (length(nm) != length(args) || anyDuplicated(nm[named]) || sum(!named) > length(free) ||
        !all(nm[named] %in% c("x", "y", "columns", "normalize"))) {
        stop("Unexpected argument to grouped crossprod().", call. = FALSE)
    }
    nm[!named] <- free[seq_len(sum(!named))]
    names(args) <- nm
    x <- args$x
    y <- args$y
    columns <- args$columns
    normalize <- args$normalize
    if (!is.null(y) && !identical(x, y)) {
        if (!is.null(columns) || !is.null(normalize)) stop("Only a self-product can select or normalize columns.")
        if (inherits(x, "xtx_group_stat")) x <- as.matrix(x)
        if (inherits(y, "xtx_group_stat")) y <- as.matrix(y)
        return(crossprod(x, y))
    }
    cols <- columns %||% seq_len(x$k)
    check <- function(j) is.numeric(j) && is.null(dim(j)) && length(j) > 0L &&
        all(is.finite(j) & j >= 1 & j <= x$k & j == floor(j))
    if (!check(cols) || (!is.null(normalize) && (length(normalize) != 1L || !check(normalize)))) {
        stop("Invalid grouped column index.", call. = FALSE)
    }
    row <- xtx_query(x$group$design, xtx_sql_text(x$frame, "gram", x$sql, cols, normalize))
    xtx_group_learn(attr(x$group, "group_cache"), row$n)
    if (!is.null(normalize) && row$valid != row$n) {
        m <- as.matrix(x)
        return(crossprod(m[, cols, drop = FALSE] / sqrt(m[, normalize])))
    }
    xtx_row_gram(row, length(cols), x$cn[cols])
}

setOldClass("xtx_group_stat")

#' @export
setMethod("colSums", "xtx_group_stat", function(x, na.rm = FALSE, dims = 1L) {
    if (na.rm || dims != 1L) return(colSums(as.matrix(x), na.rm, dims))
    j <- seq_len(x$k)
    sql <- xtx_sql_text(x$frame, "aggregates", x$sql, "1 = 1",
                        rep(c("sum", "null"), each = x$k), paste0("s.v", j), rep(j, 2L))
    row <- xtx_query(x$group$design, sql)
    xtx_group_learn(attr(x$group, "group_cache"), row$n)
    out <- as.numeric(row[j])
    out[as.numeric(row[x$k + j]) > 0] <- NA_real_
    names(out) <- x$cn
    out
})

#' @export
dim.xtx_group_stat <- function(x) c(x$group$G, x$k)

#' @export
dimnames.xtx_group_stat <- function(x) {
    lv <- x$group$levels
    list(if (ncol(lv) == 1L) as.character(lv[[1L]]), x$cn)
}

#' @export
as.matrix.xtx_group_stat <- function(x, ...) {
    ## Read the grouped relation directly, with the levels of its rows.
    g <- x$group
    cache <- attr(g, "group_cache")
    r <- xtx_group_rows(x$frame, x$keys, cache, function(text) x$query(strict = FALSE, text = text))
    if (any(r$rows$bad_weight > 0)) xtx_frequency_error()
    xtx_group_learn(cache, nrow(r$levels), r$levels, r$rows$n)
    ## (a count may be an integer64)
    out <- do.call(cbind, lapply(r$rows[x$nkeys + seq_len(x$k)], as.double))
    xtx_groups_dimnames(out, g, x$cn)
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
mean.xtx_group_stat <- function(x, ...) mean(as.matrix(x), ...)

#' @export
t.xtx_group_stat <- function(x) t(as.matrix(x))

#' @export
Math.xtx_group_stat <- function(x, ...) do.call(.Generic, list(as.matrix(x), ...))

#' @export
Summary.xtx_group_stat <- function(..., na.rm = FALSE) {
    args <- lapply(list(...), function(x) if (inherits(x, "xtx_group_stat")) as.matrix(x) else x)
    do.call(.Generic, c(args, list(na.rm = na.rm)))
}
