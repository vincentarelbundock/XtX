## Grouping diagnostics work on observed groups. A matched grouping with
## missing codes cannot be used for reductions.
xtx_group_diagnostic <- function(g, stat, h, weights) {
    if (!is.null(weights)) stop("Grouping diagnostics do not use weights.", call. = FALSE)
    if (stat == "counts" && !is.null(h)) stop("Use `counts` without `by`.", call. = FALSE)
    if (!is.null(h) || stat %in% c("nested", "components")) {
        if (!inherits(h, "xtx_groups")) stop("`by` must be a grouping made by design_groups().", call. = FALSE)
        xtx_groups_design(g$design, h)
    }
    if (inherits(g$design, "xtx_remote")) {
        if (isTRUE(g$matched) || isTRUE(h$matched)) {
            stop("Matched remote groupings support lookups only.", call. = FALSE)
        }
        return(xtx_remote_group_diagnostic(g, stat, h))
    }
    if (stat == "nested") return(group_nested(g, h))
    if (is.null(h)) {
        xtx_groups_check(g, "x")
        n <- tabulate(g$codes, g$G)
        if (stat == "counts") {
            if (ncol(g$levels) == 1L) names(n) <- as.character(g$levels[[1L]])
            return(n)
        }
        n <- n[n > 0L]
    } else {
        cells <- group_crosstab(g, h)
        if (stat == "components") {
            return(xtx_group_components(cells@i, rep.int(seq_len(h$G), diff(cells@p))))
        }
        n <- cells@x
        if (stat == "balanced" && length(n) != sum(tabulate(g$codes) > 0) * as.double(sum(tabulate(h$codes) > 0))) {
            return(FALSE)
        }
    }
    xtx_group_sizes(n)[[stat]]
}

xtx_group_sizes <- function(n) {
    list(occupied = length(n), singletons = sum(n == 1), min_size = if (length(n)) min(n) else 0,
         max_size = if (length(n)) max(n) else 0, balanced = !length(n) || min(n) == max(n))
}

## A symmetric adjacency pattern with a full diagonal has one irreducible
## block per connected component. Only levels incident to an edge count.
xtx_group_components <- function(i, j) {
    if (!length(i)) return(0L)
    i <- match(i, unique(i))
    j <- match(j, unique(j)) + max(i)
    v <- seq_len(max(j))
    edges <- Matrix::sparseMatrix(i = c(i, j, v), j = c(j, i, v))
    length(Matrix::dmperm(edges, nAns = 4L)$r) - 1L
}

## Cache only scalar summaries. Keep the other key's identity, not its
## levels, edge list or design. The reverse orientation swaps nesting.
xtx_cached_group_summary <- function(cache, key, result = NULL) {
    if (is.null(cache)) return(NULL)
    if (is.null(key)) {
        if (!is.null(result)) cache$summary <- result
        return(cache$summary)
    }
    id <- xtx_column_key(key)
    at <- which(vapply(cache$pairs, function(pair) identical(pair$id, id), NA))
    if (is.null(result)) return(if (length(at)) cache$pairs[[at]]$result)
    if (!length(at)) at <- length(cache$pairs) + 1L
    cache$pairs[[at]] <- list(id = id, result = result)
    invisible(NULL)
}

## One row per occupied cell inside SQL. Nesting needs exactly one cell per
## first key. Balance also needs every pair and a common cell size.
xtx_remote_group_diagnostic <- function(g, stat, h) {
    key <- function(x) if (!is.null(x$lazy_key)) x$lazy_key else attr(x, "xtx_key")
    a <- key(g)
    b <- key(h)
    cache <- attr(g, "group_cache")
    cache2 <- attr(h, "group_cache")
    previous <- xtx_cached_group_summary(cache, b)
    if (!is.null(previous[[stat]])) return(previous[[stat]])
    if (is.null(h) && !is.null(cache$counts)) return(cache$counts)
    keys <- c(unclass(a)$sql, unclass(b)$sql)
    fr <- xtx_frame_ready(xtx_column_frame(a, b), keys)
    cols <- paste0("k", seq_along(keys))
    cells <- sprintf("SELECT %s, COUNT(*) AS ncell FROM (%s) AS s WHERE %s GROUP BY %s",
                     paste(paste(keys, "AS", cols), collapse = ", "), fr$src$select, fr$filter,
                     paste(unique(keys), collapse = ", "))
    if (stat == "counts") {
        rows <- xtx_query(fr, cells)
        lv <- rows[cols]
        if (anyNA(lv)) stop("The group key has missing values.", call. = FALSE)
        for (j in seq_along(lv)) {
            if (is.factor(lv[[j]])) lv[[j]] <- as.character(lv[[j]])
            if (is.logical(lv[[j]])) lv[[j]] <- as.integer(lv[[j]])
        }
        ord <- do.call(order, c(unname(as.list(lv)), method = "radix"))
        n <- as.numeric(rows$ncell)[ord]
        if (length(cols) == 1L) names(n) <- as.character(lv[[1L]][ord])
        if (!is.null(cache)) {
            cache$counts <- n
            cache$summary <- xtx_group_sizes(n)
            cache$G <- length(n)
            names(lv) <- cache$names
            cache$levels <- lv[ord, , drop = FALSE]
            rownames(cache$levels) <- NULL
        }
        return(n)
    }
    missing <- sprintf("%s IS NULL", cols)
    if (!xtx_is_db(xtx_con(fr))) {
        missing <- c(missing, sprintf("typeof(%s) IN ('FLOAT','DOUBLE') AND isnan(TRY_CAST(%s AS DOUBLE))", cols, cols))
    }
    invalid <- sprintf("CASE WHEN %s THEN 1 ELSE 0 END", paste(missing, collapse = " OR "))
    first <- seq_along(unclass(a)$sql)
    sets <- list(na1 = cols[first])
    if (!is.null(h)) sets$na2 <- cols[-first]
    rank_sql <- function(k) sprintf("DENSE_RANK() OVER (ORDER BY %s)", paste(k, collapse = ", "))
    if (stat == "components") {
        ## Connectivity needs incidence, not original key values. Transfer
        ## one edge per occupied pair, retaining only scalar summaries.
        sql <- sprintf("SELECT %s AS i, %s AS j, ncell, %s AS bad FROM (%s) AS cells",
                       rank_sql(sets$na1), rank_sql(sets$na2), invalid, cells)
        edges <- xtx_query(fr, sql)
        if (any(edges$bad != 0)) stop("The group key has missing values.", call. = FALSE)
        i <- as.integer(edges$i)
        j <- as.integer(edges$j)
        result <- xtx_group_sizes(as.numeric(edges$ncell))
        ng <- if (length(i)) max(i) else 0L
        nh <- if (length(j)) max(j) else 0L
        result$components <- xtx_group_components(i, j)
    } else {
        items <- c("COUNT(*) AS nc", "MIN(ncell) AS lo", "MAX(ncell) AS hi",
                   "COUNT(CASE WHEN ncell = 1 THEN 1 END) AS ns", sprintf("MAX(%s) AS bad", invalid))
        ## Composite keys use collision-free ranks instead of concatenation.
        ranks <- character()
        if (!is.null(h)) for (nm in names(sets)) {
            k <- sets[[nm]]
            if (length(k) == 1L) {
                items <- c(items, sprintf("COUNT(DISTINCT %s) AS %s", k, nm))
            } else {
                ranks <- c(ranks, sprintf("%s AS r%s", rank_sql(k), nm))
                items <- c(items, sprintf("MAX(r%s) AS %s", nm, nm))
            }
        }
        if (length(ranks)) cells <- sprintf("SELECT *, %s FROM (%s) AS t", paste(ranks, collapse = ", "), cells)
        row <- xtx_query(fr, sprintf("SELECT %s FROM (%s) AS cells", paste(items, collapse = ", "), cells))
        nc <- as.numeric(row$nc)
        if (nc && row$bad != 0) stop("The group key has missing values.", call. = FALSE)
        result <- list(occupied = nc, singletons = as.numeric(row$ns),
                       min_size = if (nc) as.numeric(row$lo) else 0,
                       max_size = if (nc) as.numeric(row$hi) else 0,
                       balanced = !nc || row$lo == row$hi)
        ng <- if (is.null(h) || !nc) as.integer(nc) else as.integer(row$na1)
        nh <- if (is.null(h) || !nc) 0L else as.integer(row$na2)
    }
    if (!is.null(cache)) cache$G <- ng
    if (!is.null(h)) {
        if (!is.null(cache2)) cache2$G <- nh
        nc <- result$occupied
        full <- nc == as.double(ng) * nh
        result$balanced <- full && result$balanced
        if (nc == ng || nc == nh) result$components <- min(ng, nh)
        else if (full) result$components <- 1L
        result$nested <- nc == nh
        xtx_cached_group_summary(cache2, a, result)
        result$nested <- nc == ng
    }
    xtx_cached_group_summary(cache, b, result)
    result[[stat]]
}
