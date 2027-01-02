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
        n <- xtx_membership_counts(g)
        if (stat == "counts") {
            n <- .Call(C_xtx_snapshot, n)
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
        if (stat == "balanced" && length(n) != sum(xtx_membership_counts(g) > 0) *
            as.double(sum(xtx_membership_counts(h) > 0))) {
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
    if (stat == "counts") {
        cache <- xtx_group_info(g)
        if (length(cache$names) > 1L) return(cache$counts)
        return(stats::setNames(cache$counts, as.character(cache$levels[[1L]])))
    }
    a <- xtx_groups_key(g)
    b <- if (!is.null(h)) xtx_groups_key(h)
    cache <- attr(g, "group_cache")
    cache2 <- attr(h, "group_cache")
    if (is.null(h) && !is.null(cache$counts)) return(xtx_group_sizes(cache$counts)[[stat]])
    previous <- xtx_cached_group_summary(cache, b)
    if (!is.null(previous[[stat]])) return(previous[[stat]])
    keys <- c(unclass(a)$sql, unclass(b)$sql)
    fr <- xtx_frame_ready(xtx_column_frame(a, b), keys)
    row <- xtx_query(fr, xtx_sql_text(fr, "cells", xtx_dialect(fr), sprintf("(%s)", fr$src$select), fr$filter,
                                      unclass(a)$sql, unclass(b)$sql, stat == "components"))
    if (any(row$bad != 0, na.rm = TRUE)) stop(xtx_groups_na_msg(c(cache$names, cache2$names)), call. = FALSE)
    if (stat == "components") {
        ## Connectivity needs incidence, not original key values. Transfer
        ## one edge per occupied pair, retaining only scalar summaries.
        i <- as.integer(row$i)
        j <- as.integer(row$j)
        result <- xtx_group_sizes(as.numeric(row$ncell))
        ng <- if (length(i)) max(i) else 0L
        nh <- if (length(j)) max(j) else 0L
        result$components <- xtx_group_components(i, j)
    } else {
        nc <- as.numeric(row$nc)
        result <- list(occupied = nc, singletons = as.numeric(row$ns),
                       min_size = if (nc) as.numeric(row$lo) else 0,
                       max_size = if (nc) as.numeric(row$hi) else 0,
                       balanced = !nc || row$lo == row$hi)
        ng <- if (is.null(h) || !nc) as.integer(nc) else as.integer(row$ng)
        nh <- if (is.null(h) || !nc) 0L else as.integer(row$nh)
    }
    xtx_group_learn(cache, ng)
    if (!is.null(h)) {
        xtx_group_learn(cache2, nh)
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
