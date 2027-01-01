## Column reductions beyond sums and means. Resolve column names and row
## alignment before choosing a local or SQL implementation.
xtx_stat_extra <- function(x, stat, by, weights) {
    if (!is.null(weights) && !stat %in% c("var", "sd")) {
        stop("Only sums, means, variances and standard deviations take weights.", call. = FALSE)
    }
    if (is.list(by) && is.null(oldClass(by))) {
        if (!length(by) || !all(vapply(by, inherits, NA, "xtx_groups"))) {
            stop("A list `by` must hold groupings made by design_groups().", call. = FALSE)
        }
        return(lapply(by, function(g) xtx_stat_extra(x, stat, g, weights)))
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
            g <- xtx_bare_groups(unclass(x)$frame, by)
        }
        return(xtx_extra_sql(x, stat, g, weights, cn))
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
        codes <- xtx_membership(by, native = TRUE)
        G <- by$G
    } else {
        if (!is.atomic(by) || !is.null(dim(by)) || length(by) != n) {
            stop("`by` must have one value per row of `x`.", call. = FALSE)
        }
        if (anyNA(by)) stop(xtx_groups_na_msg("by"), call. = FALSE)
        groups <- xtx_vector_codes(by)
        codes <- groups$codes
        G <- length(groups$levels)
    }
    if (inherits(x, "xtx_matrix")) x <- x$dense %||% xtx_matrix_term(x) %||% x
    out <- if (!xtx_is_any_design(x)) {
        xtx_group_stat_kernel(x, codes, G, stat, w)
    } else if (inherits(x, "xtx_matrix") && is.null(w) && stat %in% c("var", "sd") &&
               xtx_struct_ok(x, sums = TRUE)) {
        xtx_group_stat_kernel(x, codes, G, stat)
    }
    if (is.null(out)) {
        ## Match the native panel width. Bound both the expansion and
        ## the temporary result by 8 MiB each, or one column if larger.
        p <- ncol(x)
        width <- max(1L, min(16L, 2^20 %/% max(1, n, G)))
        out <- matrix(0, G, p)
        if (p) for (start in seq.int(1L, p, by = width)) {
            j <- seq.int(start, min(p, start + width - 1L))
            out[, j] <- xtx_group_stat_kernel(xtx_p_columns(x, j), codes, G, stat, w)
        }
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

xtx_extra_sql <- function(x, stat, g, w, cn) {
    key <- if (!is.null(g)) xtx_groups_key(g)
    db <- xtx_is_db(xtx_con(xtx_column_frame(key, x, w)))
    result <- xtx_group_stat(g, stat, key, x, w, cn)
    if (is.null(g) || stat == "varying") {
        row <- xtx_query(result$frame, result$query(strict = FALSE))
        if (isTRUE(row$bad_weight > 0)) xtx_frequency_error()
        if (isTRUE(row$bad_key > 0)) stop(xtx_groups_na_msg(attr(g, "group_cache")$names), call. = FALSE)
        out <- as.double(row[1L, paste0("v", seq_len(result$k)), drop = FALSE])
        if (stat == "varying") out <- as.logical(out)
        return(xtx_stat_names(out, result$cn))
    }
    ## (only DuckDB can refuse an invalid weight inside a statement)
    if (!isTRUE(g$lazy) || (db && !is.null(w))) return(as.matrix(result))
    if (db) xtx_group_info(g)
    result
}
