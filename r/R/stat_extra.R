## Column reductions beyond sums and means. Resolve column names and row
## alignment before choosing a local or SQL implementation.
xtx_stat_extra <- function(x, stat, by, weights, constant = FALSE) {
    if (!is.null(weights) && !stat %in% c("var", "sd")) {
        stop("Only sums, means, variances and standard deviations take weights.", call. = FALSE)
    }
    if (is.list(by) && is.null(oldClass(by))) {
        if (!length(by) || !all(vapply(by, inherits, NA, "xtx_groups"))) {
            stop("A list `by` must hold groupings made by design_groups().", call. = FALSE)
        }
        return(lapply(by, function(g) xtx_stat_extra(x, stat, g, weights, constant)))
    }
    g <- if (inherits(by, "xtx_groups")) by
    if (xtx_is_any_design(x)) {
        if (!is.null(g)) xtx_groups_design(xtx_unsub(x), g)
        if (!is.null(weights)) weights <- xtx_stat_design_weights(xtx_unsub(x), weights)
        cn <- colnames(x)
        if (xtx_is_remote(x)) {
            width <- if (xtx_is_sub(x)) length(xtx_sub_cols(x)) else x$p
            if (!width) {
                if (stat == "mean_sd") return(NULL)
                if (is.null(by)) return(if (stat == "varying") logical() else numeric())
                if (is.null(g)) g <- design_groups(x, by)
                if (stat == "varying") return(logical())
                return(xtx_groups_dimnames(matrix(0, g$G, 0L), g))
            }
            x <- xtx_design_columns(x)
        }
    } else {
        cn <- xtx_groups_colnames(x)
        x <- if (is.null(g)) xtx_stat_bind(x) else xtx_groups_col(x, g, "x")
        if (!is.null(weights)) {
            weights <- if (is.null(g)) xtx_stat_column_weights(x, weights) else xtx_groups_col(weights, g, "weights")
            if (xtx_ncols(weights) != 1L) stop("`weights` must be one column.", call. = FALSE)
        }
    }
    if (xtx_is_column(x)) {
        if (is.null(g) && !is.null(by)) {
            if (!xtx_is_group_name(by)) stop("For remote rows, use a grouping or a column name.", call. = FALSE)
            g <- design_groups(unclass(x)$frame, by)
        }
        return(xtx_extra_sql(x, stat, g, weights, cn, constant))
    }
    xtx_extra_local(x, stat, by, weights, cn)
}

xtx_frequency_error <- function() {
    stop("Frequency weights must be finite, nonnegative integers without missing values.", call. = FALSE)
}

xtx_extra_local <- function(x, stat, by, w, cn) {
    if (!is.null(w) && any(!is.finite(w) | w < 0 | w != floor(w))) xtx_frequency_error()
    n <- NROW(x)
    if (is.null(by)) {
        codes <- NULL
        G <- 1L
    } else if (inherits(by, "xtx_groups")) {
        xtx_groups_check(by, "by")
        codes <- by$codes
        G <- by$G
    } else {
        if (!is.atomic(by) || !is.null(dim(by)) || length(by) != n || anyNA(by)) {
            stop("`by` must have one nonmissing value per row of `x`.", call. = FALSE)
        }
        groups <- xtx_vector_codes(by)
        codes <- groups$codes
        G <- length(groups$levels)
    }
    if (xtx_is_any_design(x)) {
        ## Bound temporary storage by one expanded column, even for factors.
        out <- matrix(0, G, ncol(x))
        for (j in seq_len(ncol(x))) {
            out[, j] <- xtx_group_stat_kernel(xtx_p_columns(x, j), codes, G, stat, w)
        }
    } else {
        out <- xtx_group_stat_kernel(x, codes, G, stat, w)
    }
    if (stat == "varying") {
        v <- vapply(seq_len(ncol(out)), function(j) if (n) any(as.logical(out[, j])) else NA, NA)
        return(xtx_stat_names(v, cn))
    }
    if (is.null(by)) return(xtx_stat_names(out[1L, ], cn))
    if (inherits(by, "xtx_groups")) return(xtx_groups_dimnames(out, by, cn))
    rownames(out) <- as.character(groups$levels)
    xtx_stat_names(out, cn)
}

## Bind expressions once before grouping. The split at the source relation
## lets a subsequent group lookup reuse the same intermediate rows.
xtx_extra_sql <- function(x, stat, g, w, cn, constant) {
    key <- g$lazy_key %||% attr(g, "xtx_key")
    if (!is.null(g) && is.null(key)) stop("Matched remote groupings support lookups only.", call. = FALSE)
    keys <- unclass(key)$sql
    v <- unclass(x)$sql
    fr <- xtx_frame_ready(xtx_column_frame(key, x, w), c(keys, v, unclass(w)$sql), prune = TRUE)
    duck <- !xtx_is_db(xtx_con(fr))
    if (!is.null(g)) {
        if (inherits(g, "xtx_deferred_groups") && duck) {
            keys <- sprintf(paste0("CASE WHEN (%s) IS NULL OR (typeof(%s) IN ('FLOAT','DOUBLE') ",
                                   "AND isnan(TRY_CAST((%s) AS DOUBLE))) THEN error('group key has missing values') ",
                                   "ELSE (%s) END"), keys, keys, keys, keys)
        } else {
            xtx_groups_check(g, "by")
        }
    }
    k <- if (length(keys)) paste0("k", seq_along(keys))
    a <- paste0("x", seq_along(v))
    cols <- c(if (length(k)) paste(keys, "AS", k), sprintf("CAST(%s AS DOUBLE) AS %s", v, a))
    if (!is.null(w)) cols <- c(cols, sprintf("CAST(%s AS DOUBLE) AS freq", unclass(w)$sql))
    prefix <- sprintf("SELECT %s FROM ", paste(cols, collapse = ", "))
    suffix <- sprintf(" AS s WHERE %s", fr$filter)
    group <- if (length(k)) paste(" GROUP BY", paste(k, collapse = ", ")) else ""
    valid <- sprintf("COUNT(CASE WHEN NOT isnan(%1$s) THEN %1$s END)", a)
    complete <- sprintf("%s = COUNT(*) AND COUNT(*) > 0", valid)
    check <- NULL
    if (stat == "nobs") {
        values <- valid
    } else if (stat == "varying") {
        if (isTRUE(constant)) {
            group <- ""
            if (length(k)) {
                checks <- paste(sprintf("COUNT(%s) = COUNT(*)", k), collapse = " AND ")
                complete <- paste(complete, "AND", checks)
            }
            values <- sprintf("CASE WHEN %s THEN 0 END", complete)
        } else {
            values <- sprintf("CASE WHEN %s THEN CASE WHEN MIN(%s) <> MAX(%s) THEN 1 ELSE 0 END END", complete, a, a)
        }
    } else if (stat %in% c("min", "max")) {
        values <- sprintf("CASE WHEN %s THEN %s(%s) END", complete, toupper(stat), a)
    } else {
        ## A centered second pass avoids cancellation in E[x^2] - E[x]^2.
        ## Keep both passes in one statement, including for frequency weights.
        over <- if (length(k)) paste("PARTITION BY", paste(k, collapse = ", ")) else ""
        mu <- paste0("mu", seq_along(v))
        good <- sprintf("%1$s IS NOT NULL AND isfinite(%1$s)", a)
        if (is.null(w)) {
            means <- sprintf("AVG(%s) OVER (%s)", a, over)
            den <- "COUNT(*)"
            delta <- sprintf("(%s - %s)", a, mu)
            ss <- sprintf("SUM(CASE WHEN %s THEN %s * %s END)", good, delta, delta)
            residual <- sprintf("SUM(CASE WHEN %s THEN %s END)", good, delta)
            complete <- sprintf("COUNT(CASE WHEN %s THEN 1 END) = COUNT(*)", good)
        } else {
            bad <- "freq IS NULL OR NOT isfinite(freq) OR freq < 0 OR freq <> FLOOR(freq)"
            if (duck) {
                guard <- sprintf("CASE WHEN %s THEN error('Invalid frequency weights') ELSE freq END", bad)
                prefix <- sprintf("SELECT %s, %s AS wt FROM (%s", paste(c(k, a), collapse = ", "), guard, prefix)
                suffix <- paste0(suffix, ") AS checked")
            } else {
                check <- sprintf("MAX(CASE WHEN %s THEN 1 ELSE 0 END) AS bad_weight", bad)
            }
            wt <- if (duck) "wt" else "freq"
            ok <- sprintf("%s > 0 AND %s", wt, good)
            den <- sprintf("SUM(%s)", wt)
            means <- sprintf("SUM(CASE WHEN %s THEN %s * %s END) OVER (%s) / NULLIF(%s OVER (%s), 0)",
                             ok, wt, a, over, den, over)
            delta <- sprintf("(%s - %s)", a, mu)
            ss <- sprintf("SUM(CASE WHEN %s THEN %s * %s * %s END)", ok, wt, delta, delta)
            residual <- sprintf("SUM(CASE WHEN %s THEN %s * %s END)", ok, wt, delta)
            complete <- sprintf("COUNT(CASE WHEN %s = 0 OR %s THEN 1 END) = COUNT(*)", wt, good)
        }
        prefix <- sprintf("SELECT *, %s FROM (%s", paste(paste(means, "AS", mu), collapse = ", "), prefix)
        suffix <- paste0(suffix, ") AS measured")
        ## Correct for rounding of the window mean at large offsets.
        ss <- sprintf("(%s - %s / NULLIF(%s, 0) * %s)", ss, residual, den, residual)
        variance <- sprintf("%s / NULLIF(%s - 1, 0)", ss, den)
        values <- sprintf("CASE WHEN %s AND %s > 1 THEN GREATEST(%s, 0) END", complete, den, variance)
        if (stat != "var") values <- sprintf("SQRT(%s)", values)
        if (stat == "mean_sd") {
            values <- c(sprintf("CASE WHEN COUNT(%s) = COUNT(*) THEN MAX(%s) END", a, mu), values)
            cn <- rep(cn, 2L)
        }
    }
    ids <- paste0("v", seq_along(values))
    items <- c(if (nzchar(group)) k, paste(values, "AS", ids), check)
    prefix <- sprintf("SELECT %s FROM (%s", paste(items, collapse = ", "), prefix)
    suffix <- paste0(suffix, ") AS reduced", group)
    sql <- paste0(prefix, "(", fr$src$select, ")", suffix)
    if (stat == "varying" && length(k) && !isTRUE(constant)) {
        ## any(): TRUE dominates a missing group, otherwise missing propagates.
        items <- sprintf(
            "CASE WHEN MAX(%s) = 1 THEN 1 WHEN COUNT(*) > 0 AND COUNT(%s) = COUNT(*) THEN 0 END AS %s",
            ids, ids, ids
        )
        sql <- sprintf("SELECT %s FROM (%s) AS flags", paste(items, collapse = ", "), sql)
    }
    if (is.null(g) || stat == "varying") {
        row <- xtx_query(fr, sql)
        if (isTRUE(row$bad_weight > 0)) xtx_frequency_error()
        out <- as.double(row[1L, ids, drop = FALSE])
        if (stat == "varying") out <- as.logical(out)
        return(xtx_stat_names(out, cn))
    }
    nested <- any(vapply(xtx_frame_nodes(fr), function(nd) nd$kind == "group", NA))
    result <- structure(
        list(group = g, sql = sql, k = length(values), cn = cn, nested = nested,
             prefix = prefix, suffix = suffix, frame = fr, nkeys = length(keys),
             keys = keys, expressions = v),
        class = "xtx_group_stat"
    )
    if (!is.null(g$lazy_key) && is.null(check)) result else as.matrix(result)
}
