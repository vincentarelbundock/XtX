## design_statistic(): the one verb for column statistics that base R has no
## generic for (within groups, weighted). Without groups it gives the values
## of colSums()/colMeans() for a design and of sum()/mean() for columns;
## within groups it is the grouped sums of xtx_group_sums() (groups_public.R),
## divided by the counts for "mean". A weighted mean divides the dot
## product with the weights by their sum over the same rows.

#' Column statistics of a design and grouping diagnostics
#'
#' Compute a statistic for each column, over all rows or within groups.
#' On remote data the database computes the statistics. Only the results
#' are read into R. Products across columns go through `%*%` (see
#' [design_methods]).
#'
#' @section Column statistics:
#' `"sum"` and `"mean"` give column totals and averages. `"min"` and
#' `"max"` give the extremes, or `NA` without rows. `"nobs"` counts
#' nonmissing values, excluding both `NA` and `NaN`.
#'
#' In memory, sums use the same arithmetic checks with or without groups.
#' An unweighted mean can remain finite even when the sum overflows.
#' For example, averaging two copies of `.Machine$double.xmax` gives that
#' same value.
#'
#' `"var"` and `"sd"` give the sample variance and standard deviation.
#' Both use centered differences and divide the sum of squared deviations
#' by the sample size minus one. A sample with fewer than two observations
#' or a nonfinite value gives `NA`.
#'
#' `"varying"` returns one logical value per column. It is `TRUE` if the
#' minimum and maximum differ in at least one group, `FALSE` if all groups
#' are constant, and `NA` if no group shows variation and any group
#' contains missing values, or if there are no observations.
#'
#' @section Weights versus scaling:
#' For `"sum"` and `"mean"`, weights may have either sign. In memory,
#' `weights = w` computes a dot product of each column with `w`. Writing
#' `w * D` rounds each product before summation. The totals can differ
#' when large terms cancel or a product overflows. The means also use
#' different divisors within each group.
#'
#' * `design_statistic(w * D, "mean", by = g)` divides by the group size.
#' * `design_statistic(D, "mean", by = g, weights = w)` divides by `sum(w)`.
#'   In memory, a zero divisor gives `NaN` for a zero total and `Inf` or
#'   `-Inf` for a nonzero finite total.
#'
#' In memory, grouped sums and means use the same cancellation checks
#' as `crossprod(g, x)`. Results can differ from `base::rowsum()` when
#' large terms nearly cancel. See [design_groups()].
#'
#' For `"var"` and `"sd"`, weights are frequencies. They must be finite
#' nonnegative integers. Zero weights exclude a row, even when its value is
#' missing. The sample size is the sum of the frequencies, as if each row
#' appeared that many times. Other column statistics besides these four
#' do not take weights.
#'
#' @section Missing values:
#' Missing values can give `NA` or `NaN` in sums and means. A group without
#' rows has mean `NaN`. Use `"nobs"` to count values that are present.
#' There is no `na.rm` argument. To replace missing values first, use
#' `with(D, ifelse(is.na(v), 0, v))` (see [design_methods]).
#'
#' @section Grouping diagnostics:
#' For a grouping `g`, `design_statistic(g, "counts")` gives the number of
#' rows in each group, in level order. `"nested"` checks whether each
#' observed group of `g` belongs to just one group of `by`. `"balanced"`
#' checks whether all observed groups have equal sizes. With a second
#' grouping in `by`, every pair of observed levels must occur equally often,
#' with no missing pairs. Diagnostics are unweighted. On remote designs,
#' nesting and balance return a single summary row from the database.
#'
#' `"occupied"` counts observed groups, `"singletons"` counts groups of size
#' one, and `"min_size"` and `"max_size"` give the smallest and largest
#' observed sizes (zero for empty data). With `by`, these refer to occupied
#' pairs. `"components"` requires `by` and counts connected components of the
#' bipartite graph linking the two groupings. It may read one edge per
#' occupied pair. Remote groupings reuse scalar summaries. Make fresh
#' groupings and designs after changing the source data.
#'
#' @param x A grouping from [design_groups()] for grouping diagnostics.
#'   Otherwise a design (a `design_matrix` or a remote design: all its columns,
#'   possibly scaled, `s * D`, or a difference of two designs, `D1 - D0`), or
#'   columns: in memory a numeric (or logical) vector with one value per row,
#'   a matrix or a data frame; for a remote design a remote column (see
#'   [design_methods]; with one or more columns). A list of columns is bound side by side into one
#'   (a number in it is a constant column), and its names name the result.
#'   With a grouping in `by`, also a character vector of column names or a
#'   `DBI::SQL()` expression (taken as a column of `g$design`), or a
#'   single number, a constant column: `design_statistic(1, "sum", by = g)`
#'   counts the rows of each group.
#' @param stat `"sum"` (default), `"mean"`, `"var"`, `"sd"`, `"min"`, `"max"`,
#'   `"nobs"` or `"varying"` for columns, or
#'   one of the grouping diagnostics described above.
#' @param by `NULL` (all the rows), or the groups: a grouping made by
#'   [design_groups()], a list of groupings (the statistic within each of
#'   them), in memory a vector of groups with
#'   one value per row (any atomic type, as for [rowsum()]), for a remote
#'   design a column name or a `DBI::SQL()` expression. The groups are sorted
#'   (see *Levels and their order* in [design_groups()]) and a missing key is an
#'   error.
#' @param weights `NULL`, or weights: one column over the rows of `x`, in the same
#'   form as a column `x` (in memory a numeric vector with one value per
#'   row; for a remote design a remote column, a column name or a
#'   `DBI::SQL()` expression). See *Weights versus scaling*.
#' @return For a grouping, a vector of counts, a scalar count or a logical value.
#'   For columns with `by = NULL`, a numeric vector with one value per column of
#'   `x`, named by the columns (unnamed for a bare vector or an unnamed
#'   column). With `by` a grouping, a vector or a column name, a
#'   `G x k` numeric matrix, one row per group and one column per column of
#'   `x` (see *Rows, designs and backends* in [design_groups] for its rows
#'   and names). For `"varying"` the result is always a logical vector,
#'   even with a grouping. With `by` a list of groupings the result is a
#'   list with one matrix or vector per grouping.
#'   With a remote grouping made by [design_groups()] with `lazy = TRUE`,
#'   the matrix can be a lazy `xtx_group_stat`. Use `as.matrix()` to read it.
#'   Calling `colSums()` on that result with its default arguments sums the
#'   groups in SQL and returns just the column totals.
#'   Later sweeps can share the preceding rows through common table expressions.
#'   Weighted means outside DuckDB return an ordinary matrix.
#' @aliases colSums,xtx_group_stat-method
#' @seealso [design_groups()] for groupings, and the section *Rows, designs
#'   and backends* there for the columns and groups of each backend.
#' @examples
#' set.seed(1)
#' d <- data.frame(y = rnorm(200), x = rnorm(200), w = runif(200),
#'                 firm = sample(c("a", "b", "c", "d"), 200, TRUE))
#' D <- design_matrix(y ~ x, d)
#' g <- design_groups(D, d["firm"])
#' design_statistic(g, "counts")
#' design_statistic(g, "balanced")
#'
#' design_statistic(D, "sd", by = g)
#' design_statistic(D, "varying", by = g)
#' design_statistic(D)                                # colSums(D)
#' design_statistic(D, "mean", by = g)                # means within firms
#' design_statistic(D, "mean", by = d$firm)           # by a plain vector
#' design_statistic(D, "mean", by = g, weights = d$w) # weighted means
#' design_statistic(d$w * D, "sum", by = g)           # the same numerators
#' design_statistic(1, "sum", by = g)[, 1]            # rows per firm
#'
#' # columns, and missing values replaced first
#' z <- with(D, ifelse(y > 1, NA, y))
#' design_statistic(list(n = !is.na(z), total = with(D, ifelse(is.na(z), 0, z))))
#'
#' if (requireNamespace("DBI", quietly = TRUE) && requireNamespace("duckdb", quietly = TRUE)) {
#'     con <- DBI::dbConnect(duckdb::duckdb(config = list(threads = "1")))
#'     DBI::dbWriteTable(con, "d", d)
#'     R <- design_matrix(y ~ x, con, table = "d")
#'     gr <- design_groups(R, "firm")
#'     design_statistic(R, "mean", by = gr)
#'     design_statistic(R, "mean", by = "firm", weights = "w")
#'     design_statistic("y", "sum", by = gr)
#'     design_statistic(with(R, y), "mean")
#'     DBI::dbDisconnect(con)
#' }
#' @export
design_statistic <- function(x, stat = "sum", by = NULL, weights = NULL) {
    if (inherits(x, "xtx_groups")) {
        checkmate::assert_choice(stat, c("counts", "nested", "balanced", "singletons", "min_size",
                                         "max_size", "occupied", "components"))
        return(xtx_group_diagnostic(x, stat, by, weights %||% x$weights %||% if (is.list(by)) by$weights))
    }
    checkmate::assert_choice(stat, c("sum", "mean", "var", "sd", "min", "max", "nobs", "varying"))
    ## The weights of a grouping `w * g` are those of the statistic.
    if (inherits(by, "xtx_groups") && !is.null(by$weights)) {
        if (!is.null(weights)) stop("Give the weights once: in `by` (`w * g`) or in `weights`.", call. = FALSE)
        weights <- by$weights
        by$weights <- NULL
    }
    if (is.list(by) && is.null(oldClass(by)) && any(vapply(by, function(g) is.list(g) && !is.null(g$weights), NA))) {
        return(lapply(by, function(g) design_statistic(x, stat, g, weights)))
    }
    if (inherits(by, "xtx_groups") && isTRUE(by$lazy) && stat %in% c("sum", "mean", "sd")) {
        result <- xtx_lazy_stat(x, stat, by, weights)
        if (inherits(result, "xtx_group_stat") && is.null(weights) && stat != "sum" &&
            (xtx_is_any_design(x) || xtx_is_column(x))) {
            result$lookup <- list(stat = stat, x = x, group = by)
        }
        if (!is.null(result)) return(result)
        by$lazy <- NULL
    }
    if (!stat %in% c("sum", "mean")) return(xtx_stat_extra(x, stat, by, weights))
    if (xtx_is_sub(x) && xtx_is_remote(x) && (!is.null(by) || !is.null(weights))) {
        return(xtx_sub_select(design_statistic(xtx_sub_of(x), stat, by, weights), xtx_sub_cols(x)))
    }
    if (xtx_is_group_name(by)) {
        ## (columns: of the design that made them)
        frame <- if (inherits(x, "xtx_remote")) x else Find(xtx_is_column, if (is.list(x) && is.null(oldClass(x))) x else list(x))
        if (xtx_is_column(frame)) frame <- unclass(frame)$frame
        if (!is.null(frame)) by <- xtx_bare_groups(frame, by)
    }
    if (!is.null(weights)) {
        return(xtx_stat_weighted(x, stat, by, weights))
    }
    if (is.null(by)) {
        return(xtx_stat_columns(x, stat))
    }
    if (stat == "sum") {
        return(xtx_group_sums(x, by))
    }
    ## (remotely, one query for the sums and the counts)
    if (inherits(x, "xtx_remote") && inherits(by, "xtx_groups")) {
        return(xtx_remote_colsums(x, by, mean = TRUE))
    }
    ## One local partition serves the sums and counts of each grouping.
    local_group <- function(g) inherits(g, "xtx_groups") && !inherits(g$design, "xtx_remote")
    if (!inherits(x, "xtx_remote") && (is.atomic(by) || local_group(by) ||
        (is.list(by) && is.null(oldClass(by)) && all(vapply(by, local_group, NA))))) {
        return(xtx_group_sums(x, by, mean = TRUE))
    }
    ## (remote columns: the counts are the sums of a constant, in the same query)
    cn <- if (!xtx_is_any_design(x)) xtx_groups_colnames(x)
    z <- xtx_stat_grouped_column(x, by)
    if (!is.null(z)) {
        return(xtx_stat_ratio(z, xtx_c_const(z, 1), by, cn))
    }
    S <- xtx_group_sums(x, by)
    n <- if (is.list(by) && is.null(oldClass(by))) {
        lapply(by, xtx_groups_counts)
    } else {
        xtx_groups_counts(by)
    }
    if (is.list(S) && !is.matrix(S)) Map(`/`, S, n) else S / n
}

## The remote columns `x` of a grouped statistic as one column object, or NULL
## for anything else (a design, values in memory).
xtx_stat_grouped_column <- function(x, by) {
    if (xtx_is_any_design(x)) {
        return(NULL)
    }
    g <- if (is.list(by) && is.null(oldClass(by))) Find(function(gi) inherits(gi, "xtx_groups"), by) else by
    if (inherits(g, "xtx_groups") && inherits(g$design, "xtx_remote")) {
        x <- xtx_groups_col(x, g, "x")
    }
    if (xtx_is_column(x)) x
}

## The grouped sums of the remote columns `x` over those of the column `d`
## (the weights, or a constant for the counts), from one query.
xtx_stat_ratio <- function(x, d, by, cn) {
    k <- xtx_ncols(x)
    S <- xtx_group_sums(xtx_c_cbind(x, d), by)
    ratio <- function(S) S[, seq_len(k), drop = FALSE] / S[, k + 1L]
    xtx_stat_names(if (is.list(S) && !is.matrix(S)) lapply(S, ratio) else ratio(S), cn)
}

## a column of the remote data that groups the rows (as rowsum())
xtx_is_group_name <- function(by) (is.character(by) && length(by) == 1L) || inherits(by, "SQL")

## The statistic over all the rows: the values of colSums()/colMeans() for a
## design, of sum()/mean() for columns (remotely one query for all of them).
xtx_stat_columns <- function(x, stat) {
    mean <- stat == "mean"
    if (xtx_is_remote(x)) {
        out <- xtx_remote_colsums(xtx_unsub(x), NULL, mean)
        return(if (xtx_is_sub(x)) out[xtx_sub_cols(x)] else out)
    }
    cn <- NULL
    if (!xtx_is_any_design(x)) {
        cn <- xtx_groups_colnames(x)
        x <- xtx_stat_bind(x)
    }
    if (xtx_is_column(x)) {
        ## (NA when a value is NULL, else the sum, NaN with a NaN: as sum();
        ## over the rows for the mean, as mean())
        s <- xtx_column_aggregates(x, c("sum", "null"))
        out <- if (mean) s$sum / s$n else s$sum
        out[s$null > 0] <- NA_real_
        return(xtx_stat_names(out, cn))
    }
    out <- xtx_p_checked_sums(x)
    if (mean) out <- xtx_checked_mean(x, out, NROW(x))
    xtx_stat_names(out, cn)
}

## Columns as one column object: a list bound side by side (a number a
## constant column), a data frame as a matrix. Names need a design to be
## resolved against.
xtx_stat_bind <- function(x) {
    if (is.character(x) || inherits(x, "SQL")) {
        stop("Columns given by name need a design: use `with(D, y)`, or a grouping in `by`.", call. = FALSE)
    }
    if (is.list(x) && is.null(oldClass(x))) {
        if (!length(x)) {
            stop("`x` has no columns.", call. = FALSE)
        }
        if (any(vapply(x, xtx_is_column, NA))) {
            return(do.call(xtx_c_cbind, unname(x)))
        }
        x <- do.call(cbind, x)
    }
    if (xtx_is_column(x)) {
        return(x)
    }
    if (is.data.frame(x)) {
        x <- as.matrix(x)
    }
    if (!(is.numeric(x) || is.logical(x)) || !(is.null(dim(x)) || length(dim(x)) == 2L)) {
        stop(
            "`x` must be a design, a numeric vector or matrix, a column of a remote design, or a list of columns.",
            call. = FALSE
        )
    }
    x
}

## The names of the columns on a result (a vector, a matrix, or a list of
## matrices), when there is one per column.
xtx_stat_names <- function(S, cn) {
    if (is.null(cn)) {
        return(S)
    }
    if (is.list(S) && !is.matrix(S)) {
        return(lapply(S, xtx_stat_names, cn = cn))
    }
    if (is.matrix(S)) {
        if (length(cn) == ncol(S)) colnames(S) <- cn
    } else if (length(cn) == length(S)) {
        names(S) <- cn
    }
    S
}

## Both totals use the same groups and row order.
xtx_stat_weighted <- function(x, stat, by, w) {
    cn <- NULL
    if (xtx_is_any_design(x)) {
        w <- xtx_stat_design_weights(xtx_unsub(x), w)
        if (inherits(x, "xtx_remote") && (is.null(by) || inherits(by, "xtx_groups"))) {
            return(xtx_remote_colsums(x, by, stat == "mean", weights = w))
        }
    } else {
        g <- if (inherits(by, "xtx_groups")) {
            by
        } else if (is.list(by) && is.null(oldClass(by))) {
            Find(function(gi) inherits(gi, "xtx_groups"), by)
        }
        ## Local groupings can have different row orders. Resolve the
        ## columns of each design after removing repeated groupings.
        if (!is.null(g) && !inherits(g$design, "xtx_remote")) {
            return(xtx_group_sums(x, by, mean = stat == "mean", weights = w))
        }
        cn <- xtx_groups_colnames(x)
        if (!is.null(g)) {
            x <- xtx_groups_col(x, g, "x")
            w <- xtx_groups_col(w, g, "weights")
        } else {
            x <- xtx_stat_bind(x)
            w <- xtx_stat_column_weights(x, w)
        }
        if (xtx_ncols(w) != 1L) {
            stop("`weights` must be one column.", call. = FALSE)
        }
    }
    if (!inherits(x, "xtx_remote") && !xtx_is_column(x)) {
        if (!is.null(by)) {
            out <- xtx_group_sums(x, by, mean = stat == "mean", weights = w)
        } else {
            out <- xtx_p_checked_sums(x, weights = w)
            if (stat == "mean") out <- out / xtx_p_checked_sums(w)
        }
        return(xtx_stat_names(out, cn))
    }
    xw <- if (xtx_is_any_design(x)) xtx_p_scale(x, w) else x * w
    if (stat == "mean" && !is.null(by) && xtx_is_column(xw) && xtx_is_column(w)) {
        return(xtx_stat_ratio(xw, w, by, cn))
    }
    num <- xtx_stat_names(design_statistic(xw, "sum", by), cn)
    if (stat == "sum") {
        return(num)
    }
    den <- design_statistic(w, "sum", by)
    if (is.list(num) && !is.matrix(num)) {
        return(Map(function(a, b) a / b[, 1L], num, den))
    }
    if (is.matrix(num)) {
        return(num / den[, 1L])
    }
    num / unname(den)
}

## The weights of a design as one column of its rows: remotely a column of
## the design (names and DBI::SQL() resolved with design_column()), in
## memory a double vector with one value per row.
xtx_stat_design_weights <- function(x, w) {
    if (inherits(x, "xtx_remote")) {
        if (is.character(w) && length(w) != 1L) {
            stop("`weights` must be one column.", call. = FALSE)
        }
        if (is.character(w) || inherits(w, "SQL")) {
            w <- design_column(x, w)
        }
        if (!xtx_is_column(w)) {
            stop(
                paste(
                    "For a remote design, `weights` must be a column of the design (such as `with(D, w)`), a",
                    "column name or a DBI::SQL() expression."
                ),
                call. = FALSE
            )
        }
        if (xtx_ncols(w) != 1L) {
            stop("`weights` must be one column.", call. = FALSE)
        }
        return(w)
    }
    xtx_stat_memory_weights(w, nrow(x))
}

## The weights of columns without a grouping: a column of the same rows.
xtx_stat_column_weights <- function(x, w) {
    if (is.character(w) || inherits(w, "SQL")) {
        stop("Columns given by name need a design: use `with(D, y)`, or a grouping in `by`.", call. = FALSE)
    }
    if (xtx_is_column(x)) {
        if (!xtx_is_column(w)) {
            stop(
                paste(
                    "`weights` must be a column of the design of `x`: remote rows have no order, so values",
                    "in R cannot be matched with them."
                ),
                call. = FALSE
            )
        }
        return(w)
    }
    xtx_stat_memory_weights(w, NROW(x))
}

xtx_stat_memory_weights <- function(w, n) {
    if (xtx_is_column(w)) {
        stop("`weights` is a remote column, and `x` is in memory.", call. = FALSE)
    }
    if (is.data.frame(w)) {
        w <- as.matrix(w)
    }
    if (!(is.numeric(w) || is.logical(w)) || !(is.null(dim(w)) || length(dim(w)) == 2L)) {
        stop("`weights` must be a numeric vector with one value per row of `x`.", call. = FALSE)
    }
    if (NCOL(w) != 1L) {
        stop("`weights` must be one column.", call. = FALSE)
    }
    w <- as.double(w)
    if (length(w) != n) {
        stop(sprintf("`weights` must have one value per row of `x`: %d, not %d.", n, length(w)), call. = FALSE)
    }
    w
}

## rowsum(): base R's grouped column sums, for a design. A thin wrapper of
## design_statistic(x, "sum", by = group), whose groups come sorted, as
## rowsum()'s default `reorder = TRUE` has them. With `reorder = FALSE`, the
## groups are in the order in which they first occur, as in
## rowsum.default(): their codes 1..G in that order, then the values as row
## names. (Sorting many distinct keys, such as pasted strings, can cost far
## more than the sums.) Rows of a remote design have no order, nor does a
## grouping made by design_groups() keep one of first occurrence.
xtx_rowsum <- function(x, group, reorder = TRUE, na.rm = FALSE, ...) {
    xtx_no_extra_args("rowsum", ...)
    checkmate::assert_flag(reorder)
    if (!isFALSE(na.rm)) {
        stop("`na.rm = TRUE` is not supported for design matrices.", call. = FALSE)
    }
    if (reorder) {
        return(design_statistic(x, "sum", by = group))
    }
    if (xtx_is_remote(x)) {
        stop(
            "`reorder = FALSE` orders the groups by their first row, and the rows of a remote design have no order: use `reorder = TRUE`.",
            call. = FALSE
        )
    }
    if (!is.atomic(group) || !is.null(dim(group))) {
        stop("`reorder = FALSE` needs `group` as a vector with one value per row.", call. = FALSE)
    }
    ## Set first-occurrence labels on the completed matrix, never on a graph node.
    ugroup <- unique(group[!is.na(group)])
    out <- design_statistic(x, "sum", by = xtx_match_values(group, ugroup)) # NA stays NA: an error there
    rownames(out) <- as.character(ugroup)
    out
}

#' @rdname design_methods
#' @export
rowsum.xtx_matrix <- xtx_rowsum

#' @rdname design_methods
#' @export
rowsum.xtx_remote <- xtx_rowsum
