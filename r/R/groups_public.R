## Public groupings (Kata design.matrix#0ncx, tier T2 of pg3k): documented
## wrappers over the coded groupings of the fitting core (xtx_key_groups(),
## xtx_c_codes(), xtx_p_groupsum(), xtx_p_crosstab(), xtx_c_lookup(),
## xtx_p_nested(); see primitives.R and primitives_lookup.R). A grouping
## (class design_groups) holds integer codes 1..G of the rows of a design
## (an integer vector in memory, a lookup column remotely), G, and
## the levels of the key per code, sorted as the levels of fixed effects.
##
## Remotely, the codes are a lookup node on the table of levels written
## once by design_groups(): the join is part of the SQL of each query that
## reads the codes, with the other columns of that query, so that a
## grouping combines with any column of its design and with other
## groupings, used in any order.

#' Group rows of a design, matrix or data frame
#'
#' A *grouping* gives each row of a design the number of its group, from the
#' values of one or more key variables: integer codes `1..G`, one per level
#' of the key. Grouped sums, lookups of a value per group and crosstabs then
#' work from the codes, in memory and on a remote design (see
#' [design_matrix()]). A grouping acts like the `n x G` matrix of indicators
#' for its groups. The operators of base R work directly on the codes.
#'
#' * `design_statistic(x, "sum", by = g)`, or `crossprod(g, x)`: the sums of
#'   the columns of `x` (a design, without forming it, or columns) within
#'   each group, a `G x k` matrix (one query remotely); `"mean"` for means.
#' * `g %*% values`: the value of its group in each row. The within
#'   (demeaning) transformation of a column is
#'   `y - g %*% design_statistic(y, "mean", by = g)`.
#' * `crossprod(g1, g2)`: the number of rows in each pair of groups, a sparse
#'   `G1 x G2` [Matrix::dgCMatrix-class].
#'
#' @section The grouping object:
#' A list of class `xtx_groups` with elements
#' \describe{
#'   \item{`codes`}{The group of each row, integers `1..G`: in memory an
#'     integer vector with one value per row of the design; for a remote
#'     design, a remote column (lazy: a join of the rows with a table of the
#'     levels, made when its values are first needed). `as.vector(g$codes)`
#'     reads it.}
#'   \item{`G`}{The number of groups (an integer).}
#'   \item{`levels`}{A data frame with `G` rows, one column per key variable:
#'     the values of the key in each group, in code order (row `l` is group
#'     `l`).}
#'   \item{`n`}{The number of rows of the design (remotely, `NULL` when not
#'     yet known).}
#'   \item{`design`}{The source design, or `NULL` for a plain matrix or data frame.}
#' }
#' Treat it as read-only. To use these groups as predictor columns, pass
#' a local grouping as `codes` to [design_blocks()]. Several blocks can
#' share the same grouping and give its levels different encodings.
#'
#' @section Levels and their order:
#' The groups are the combinations of key values that occur in the rows of
#' the design, sorted by the first key variable, then the second, and so on;
#' numbers in increasing order, strings in the C locale (as
#' `sort(method = "radix")`: upper case before lower case), `FALSE` before
#' `TRUE`. Logical keys give integer levels `0` and `1`. Factors in memory
#' are sorted in the order of their levels, and so are DuckDB `ENUM`
#' columns, in the order that the type declares. Every statistic of a remote
#' design has its groups in this order, also with `by` the name of a column.
#' Numbers that R would round, such as `BIGINT` values from 2^53, keep their
#' groups apart: their levels are strings with all the digits. A character
#' vector given as `by` for a design in memory is sorted in the locale of the
#' session instead, as [rowsum()] does.
#'
#' @section Missing keys:
#' Every row of the design must have a group: a key with a missing value
#' (`NA` or `NaN` in memory, SQL `NULL` or `NaN` remotely) in a row of the
#' design is an error, on both backends, also in products of groupings.
#' Select the rows first: for a remote design, `D[DBI::SQL("k IS NOT NULL"), ]`; in memory, make the design from
#' the rows with a key. Missing values in the *columns* are kept: as
#' [rowsum()] does, `design_statistic(x, "sum", by = g)` gives `NA` for a
#' group with a missing value.
#'
#' @section Rows, designs and backends:
#' In memory, columns are plain vectors (or matrices) with one value per row
#' of the design, in the order of its rows. For a remote design, columns are
#' remote columns of that design (see [design_methods]; or, where a
#' column is expected, the name of a column of the remote data or a
#' `DBI::SQL()` expression): remote rows have no order, so a vector in R
#' cannot be matched with them, and results with one value per row
#' (`g %*% values`) are columns. A remote grouping requires its original design.
#' In memory, reuse a grouping on other matrices and designs in the same
#' row order. Independent inputs align by position. Separate row selections
#' of one design count as different views, even if the same index was used
#' twice. Group and use the same view, or supply keys in row order.
#' For a grouping built from a plain matrix or data frame, supply subsequent
#' columns by value. The grouping does not retain the input.
#' Results with one row per group are in code order: row
#' `l` is `g$levels[l, ]`. The rows of `design_statistic(x, "sum", by = g)`
#' are named by the levels for a key of one variable (unnamed for several),
#' and its columns by the columns of the design (or of a matrix, or the
#' names of a list of columns). Both backends give the same values, up to
#' rounding of the sums.
#'
#' Keep the remote source unchanged and its connection open. By default,
#' construction records the key. The first request for levels, codes or
#' the group count reads and caches them. DuckDB can check for missing
#' keys in the grouped query itself. Other backends may read levels first.
#'
#' @param x For `design_groups()`, a local matrix, data frame or design, or a
#'   remote design. Row scaling is ignored. For `format()` and
#'   `print()`, a grouping.
#' @param key The key: one or more variables whose combinations of values
#'   are the groups. A character vector is a vector of variable *names*: of
#'   the remote data for a remote design (columns of any type); in memory,
#'   of the columns of a matrix or data frame, or the variables of a
#'   design's model frame (the response and formula variables). In
#'   memory, a key can also be given by its values: a vector (numeric,
#'   logical, factor) with one value per row of `x`, or a data frame (such as
#'   `d["firm"]`) or a list of such vectors (strings as values must be in a
#'   data frame or a list, since a character vector is a vector of names).
#'   For a remote design, also a `DBI::SQL()` expression over the columns of
#'   the remote data, or a remote column of `x` (each of its columns a key
#'   variable). A list combines several of these.
#' @param lazy With `TRUE`, keep grouped sums and means of remote columns or
#'   designs in the database until needed. For example, with
#'   `g <- design_groups(D, "firm", lazy = TRUE)`, both
#'   `g %*% design_statistic(Z, "mean", by = g)` and
#'   `crossprod(crossprod(g, Z))` use a grouped subquery. For a lazy
#'   matrix `S <- crossprod(g, Z)`, `colSums(S)` returns just the totals.
#'   `crossprod(S, columns = 2:3, normalize = 1)` takes the self-product of
#'   columns 2 and 3 after dividing by the square root of column 1.
#'   Invalid divisors cause the calculation to finish in R. The default
#'   (`NULL`) defers level discovery and returns ordinary statistics.
#'   Use `FALSE` to read and validate levels immediately.
#'   Printing, indexing and arithmetic read the matrix. Use `as.matrix()`
#'   for other matrix functions. In memory the result stays a matrix.
#' @param levels `NULL`, or the levels of a grouping made before (its
#'   `levels`, a data frame with one column per key variable): the rows of
#'   `x` are then coded against those levels, as new data against the levels
#'   of a fit, instead of the levels that occur in `x`. A missing value or a
#'   repeated row in `levels` is an error. Rows whose key is
#'   missing or not among `levels` get the code `NA`. With missing codes,
#'   only lookups such as `g %*% values` are available. In memory, when
#'   all rows match, reductions keep the supplied order and give zero
#'   sums for empty groups.
#' @param ... Not used.
#' @return `design_groups()`: a grouping (see *The grouping object*).
#' @examples
#' set.seed(1)
#' d <- data.frame(y = rnorm(200), x = rnorm(200),
#'                 firm = sample(c("a", "b", "c", "d"), 200, TRUE))
#' d$region <- ifelse(d$firm %in% c("a", "b"), "north", "south")
#' D <- design_matrix(y ~ x, d)
#' firms <- design_groups(d, "firm")
#' M <- as.matrix(d[c("x", "y")])
#' firms %*% design_statistic(M, "mean", by = firms)
#'
#' # the same code for both backends: the within (one-way fixed effect)
#' # slope of y on x
#' within_slope <- function(D, g) {
#'     demean <- function(v) v - g %*% design_statistic(v, "mean", by = g)
#'     yt <- demean(with(D, y))
#'     xt <- demean(with(D, x))
#'     sum(xt * yt) / sum(xt * xt)
#' }
#'
#' g <- design_groups(D, d["firm"])
#' g
#' within_slope(D, g)
#' coef(lm(y ~ x + firm, d))[["x"]]
#'
#' # all the columns of a design, by firm; weighted; or by a plain vector
#' design_statistic(D, "sum", by = g)
#' design_statistic(D, "mean", by = g, weights = runif(200))
#' design_statistic(D, "sum", by = d$firm)
#' crossprod(g, design_groups(D, d["region"]))
#'
#' if (requireNamespace("DBI", quietly = TRUE) && requireNamespace("duckdb", quietly = TRUE)) {
#'     con <- DBI::dbConnect(duckdb::duckdb(config = list(threads = "1")))
#'     DBI::dbWriteTable(con, "d", d)
#'     R <- design_matrix(y ~ x, con, table = "d")
#'     gr <- design_groups(R, "firm")
#'     gr$levels
#'     design_statistic("y", "sum", by = gr)
#'     within_slope(R, gr)
#'     crossprod(gr, design_groups(R, c("region", "firm")))
#'     DBI::dbDisconnect(con)
#' }
#' @name design_groups
#' @export
design_groups <- function(x, key, levels = NULL, lazy = NULL) {
    if (!is.null(lazy)) checkmate::assert_flag(lazy)
    x <- xtx_unsub(x)
    remote <- inherits(x, "xtx_remote")
    if (!remote && !inherits(x, "xtx_matrix") && !is.matrix(x) && !is.data.frame(x)) {
        stop("`x` must be a design, matrix or data frame.", call. = FALSE)
    }
    if (remote) {
        x <- xtx_remote_unscaled(x)
    }
    parts <- xtx_groups_parts(key)
    if (!length(parts)) {
        stop("`key` must name at least one variable.", call. = FALSE)
    }
    nms <- xtx_groups_names(parts)
    if (!is.null(levels)) {
        return(xtx_groups_matched(x, parts, nms, levels, remote))
    }
    if (remote) {
        kc <- xtx_groups_key_remote(x, parts)
        cache <- new.env(parent = emptyenv())
        cache$key <- kc
        cache$names <- nms
        g <- structure(
            list(codes = NULL, G = NULL, levels = NULL, n = xtx_nrows(x), design = x),
            group_cache = cache,
            class = c("xtx_deferred_groups", "xtx_groups")
        )
        if (isTRUE(lazy)) g$lazy <- TRUE
        if (identical(lazy, FALSE)) xtx_group_info(g)
        return(g)
    }
    kd <- xtx_groups_key_memory(x, parts, nms)
    cd <- xtx_key_groups(kd)
    if (!is.list(cd)) stop(xtx_groups_na_msg(nms[cd]), call. = FALSE)
    ## The coder orders a factor by its declared levels. With all levels
    ## present the one-based codes are already the design's membership.
    ## Never infer shared storage from a key supplied separately by value.
    codes <- cd$codes
    if (inherits(x, "xtx_matrix") && length(parts) == 1L && parts[[1L]]$is_name &&
        identical(class(kd[[1L]]), "factor") && cd$G == nlevels(kd[[1L]])) {
        frame <- xtx_frame_owner(if (xtx_is_comb(x)) x$design else x)
        if (.Call(C_xtx_same_storage, frame, frame)) codes <- kd[[1L]]
    }
    xtx_local_groups(x, codes, cd$levels, counts = cd$n)
}

## Plain matrices and frames provide the key and the row count only.
## A model design also supports subsequent column lookups by name.
xtx_local_groups <- function(x, codes, levels, matched = FALSE, counts = NULL) {
    ## Generated codes and their counts share one lifetime. Matched keys
    ## are often used only for lookups, so defer their checks and counts.
    memo <- new.env(parent = emptyenv())
    memo$G <- nrow(levels)
    memo$counts <- counts
    if (!matched) memo$complete <- TRUE
    owner <- .Call(C_xtx_seal_vars, list(codes = codes, memo = memo), NULL, NULL)
    g <- list(codes = owner, G = nrow(levels), levels = levels, n = nrow(x),
              design = if (inherits(x, "xtx_matrix")) x)
    if (matched) g$matched <- TRUE
    structure(g, class = "xtx_groups")
}

## Only the protected frame holds membership. Replacing a public codes
## field gives an ordinary borrowed vector. A restored frame has values
## but no trusted validation or counts.
xtx_partition <- function(owner) {
    data <- .Call(C_xtx_frame_vars, owner)
    if (!is.environment(data$memo)) stop("Invalid grouping storage.")
    data
}

xtx_membership <- function(g, native = FALSE) {
    if (inherits(g, "xtx_deferred_groups")) return(g$codes)
    value <- .subset2(g, "codes")
    if (typeof(value) != "externalptr") return(value)
    codes <- xtx_partition(value)$codes
    if (native) codes else xtx_plain_codes(codes)
}

## Native readers use the underlying integers of a factor. Strip its
## class before an R operation such as match() can use the labels.
xtx_plain_codes <- function(codes) {
    if (is.object(codes)) .Call(C_xtx_snapshot, codes) else codes
}

xtx_membership_counts <- function(g) {
    owner <- .subset2(g, "codes")
    if (typeof(owner) == "externalptr" && .Call(C_xtx_same_storage, owner, owner)) {
        data <- xtx_partition(owner)
        memo <- data$memo
        if (identical(memo$G, g$G)) {
            if (is.null(memo$counts)) memo$counts <- tabulate(xtx_plain_codes(data$codes), memo$G)
            return(memo$counts)
        }
    }
    tabulate(xtx_membership(g), g$G)
}

xtx_public_membership <- function(value) {
    if (typeof(value) == "externalptr") .Call(C_xtx_snapshot, xtx_partition(value)$codes) else value
}

#' @export
`$.xtx_groups` <- function(x, name) xtx_public_membership(.subset2(x, name, exact = FALSE))

#' @export
`[[.xtx_groups` <- function(x, i, ..., exact = TRUE) {
    if (length(i) > 1L) return(x[[i[[1L]], exact = exact]][[i[-1L], exact = exact]])
    xtx_public_membership(.subset2(x, i, ..., exact = exact))
}

#' @export
`[.xtx_groups` <- function(x, ...) lapply(unclass(x)[...], xtx_public_membership)

## The sums within the groups of g (see design_statistic()): a G x k matrix,
## or a list of them for a list of groupings. A weighted mean reuses the
## same partition for both totals.
xtx_group_sums <- function(x, g, mean = FALSE, weights = NULL, checked = !is.null(weights)) {
    ## A list of groupings gives one result per membership.
    if (is.list(g) && is.null(oldClass(g))) {
        if (!length(g)) {
            stop("`by` is an empty list of groupings.", call. = FALSE)
        }
        if (!all(vapply(g, inherits, NA, "xtx_groups"))) {
            stop("A list `by` must hold groupings made by design_groups().", call. = FALSE)
        }
        ## (each distinct grouping once: a grouping set twice in one query
        ## would leave no row to either)
        ## Local groups can contain millions of codes. Only coalesce the
        ## same object, without comparing independent vectors for equality.
        first <- vapply(g, function(gi) {
            same <- if (inherits(gi$design, "xtx_remote")) {
                function(gj) identical(gj, gi)
            } else {
                function(gj) .Call(C_xtx_same_storage, list(gj), list(gi))
            }
            Position(same, g)
        }, 0L)
        if (anyDuplicated(first)) {
            u <- unique(first)
            return(stats::setNames(xtx_group_sums(x, g[u], mean, weights)[match(first, u)], names(g)))
        }
        if (!is.null(weights) || inherits(x, "xtx_remote")) {
            return(lapply(g, function(gi) xtx_group_sums(x, gi, mean, weights)))
        }
        if (xtx_is_design(x)) {
            for (gi in g) xtx_groups_design(x, gi)
            S <- xtx_p_colsums_groups(x, lapply(g, xtx_group_codes))
            return(Map(function(Si, gi) xtx_groups_dimnames(Si, gi, colnames(x)), S, g))
        }
        cn <- xtx_groups_colnames(x)
        x <- xtx_groups_col(x, g[[1L]], "x")
        S <- xtx_c_groupsums(x, lapply(g, xtx_group_codes))
        return(Map(function(Si, gi) xtx_groups_dimnames(Si, gi, cn), S, g))
    }
    if (inherits(g, "xtx_groups")) {
        remote <- inherits(g$design, "xtx_remote")
        if (remote && !xtx_is_design(x)) {
            return(as.matrix(xtx_group_stat(g, "sum", xtx_groups_key(g), xtx_groups_col(x, g, "x"), NULL, xtx_groups_colnames(x))))
        }
        if (!remote) xtx_groups_check(g, "by")
        if (xtx_is_any_design(x)) {
            xtx_groups_design(xtx_unsub(x), g)
            if (remote) return(xtx_remote_colsums(x, g, FALSE))
            cn <- colnames(x)
        } else {
            cn <- xtx_groups_colnames(x)
            x <- xtx_groups_col(x, g, "x")
        }
        group <- xtx_groups_codes(g)
    } else {
        ## Bare keys produce the sorted observed values, as in rowsum().
        if (inherits(x, "xtx_remote")) {
            stop("For a remote design, `by` must be a grouping, a column name or a DBI::SQL() expression.", call. = FALSE)
        }
        if (is.character(x) || inherits(x, "SQL")) {
            stop("Columns given by name need a grouping made by design_groups(), not a vector `by`.", call. = FALSE)
        }
        if (is.data.frame(x)) x <- as.matrix(x)
        if (!xtx_is_design(x) && (!(is.numeric(x) || is.logical(x)) || !(is.null(dim(x)) || length(dim(x)) == 2L))) {
            stop("`x` must be a design, a numeric vector or matrix, or a grouping's column.", call. = FALSE)
        }
        cn <- colnames(x)
        gc <- xtx_vector_groups(x, g)
        group <- xtx_c_codes(gc$codes, length(gc$levels))
    }
    S <- if (checked) {
        xtx_p_checked_sums(x, group, weights)
    } else if (xtx_is_design(x)) {
        xtx_p_colsums_groups(x, list(group))[[1L]]
    } else {
        xtx_p_groupsum(x, group)
    }
    if (mean) {
        n <- if (!is.null(weights)) {
            xtx_p_checked_sums(weights, group)[, 1L]
        } else if (inherits(g, "xtx_groups")) {
            xtx_membership_counts(g)
        } else {
            gc$counts
        }
        S <- S / as.double(n)
    }
    if (inherits(g, "xtx_groups")) return(xtx_groups_dimnames(S, g, cn))
    dimnames(S) <- list(as.character(gc$levels), cn)
    S
}

## Bare keys are positional, but the design itself can contain conflicting
## selections of the same rows. Check before extracting a dense matrix.
xtx_vector_groups <- function(x, by) {
    if (!is.atomic(by) || !is.null(dim(by))) {
        stop("`by` must be a grouping made by design_groups(), a list of them, or a vector of groups.", call. = FALSE)
    }
    n <- NROW(x)
    if (length(by) != n) {
        stop(sprintf("`by` must have one value per row of `x`: %d, not %d.", n, length(by)), call. = FALSE)
    }
    if (xtx_is_any_design(x)) xtx_groups_design(xtx_unsub(x), NULL)
    xtx_vector_codes(by)
}

## the number of rows in each group of g (as the rows of xtx_group_sums(x, g))
xtx_groups_counts <- function(g) {
    if (!inherits(g$design, "xtx_remote")) return(xtx_membership_counts(g))
    xtx_group_sums(1, g)[, 1L]
}

xtx_is_design <- function(x) inherits(x, "xtx_matrix") || inherits(x, "xtx_remote")

## A linear combination can reference two designs with different sources.
xtx_group_views <- function(x) {
    if (!is.null(x)) list(xtx_row_alignment(x), xtx_row_alignment(x$design2))
}

## Independent local inputs align by position. Distinct selections of
## one source cannot be assumed to preserve row identity or order.
xtx_groups_aligned <- function(g, n, alignments) {
    if (!is.null(g) && n != g$n) stop(sprintf("`by` groups %d rows, and `x` has %d.", g$n, n), call. = FALSE)
    views <- xtx_row_views(c(xtx_group_views(g$design), alignments))
    if (anyDuplicated(views$source))
        stop("Different row selections of the same design. Use the same selection for all operands.",
             call. = FALSE)
}

## Remote groupings have no positional fallback.
xtx_groups_design <- function(x, g, y = NULL) {
    if (inherits(x, "xtx_remote") != inherits(g$design, "xtx_remote")) {
        stop("`x` and `by` must be on the same backend (both in memory, or both remote).", call. = FALSE)
    }
    if (inherits(x, "xtx_remote")) {
        if (!identical(xtx_remote_unscaled(x)$id, g$design$id)) {
            stop("`by` is a grouping of another remote design than `x`.", call. = FALSE)
        }
    } else if (!is.null(x)) {
        ## A standalone grouping has no parent. Group-to-group operations
        ## check row counts directly in xtx_groups_same().
        xtx_groups_aligned(g, nrow(x), c(xtx_group_views(x), xtx_group_views(y)))
    }
    invisible(TRUE)
}

## the column names of `x` given as a column (NULL when it has none): the
## names, the columns of a matrix or data frame, the names of a list
xtx_groups_colnames <- function(x) {
    if (is.character(x)) {
        return(x)
    }
    if (is.matrix(x) || is.data.frame(x) || xtx_is_column(x)) {
        return(colnames(x))
    }
    if (is.list(x) && is.null(oldClass(x))) {
        return(names(x))
    }
    NULL
}

## The rows of the sums of a grouping are its levels in code order: named
## by the level for a key of one variable, unnamed for several (their
## levels are in g$levels).
xtx_groups_dimnames <- function(S, g, cn = NULL) {
    rn <- if (inherits(g, "xtx_groups") && ncol(g$levels) == 1L) as.character(g$levels[[1L]])
    if (!is.null(cn) && length(cn) != ncol(S)) {
        cn <- NULL
    }
    dimnames(S) <- if (is.null(rn) && is.null(cn)) NULL else list(rn, cn)
    S
}

#' @noRd
group_crosstab <- function(g1, g2, w = NULL) {
    xtx_groups_check(g1, "g1")
    xtx_groups_check(g2, "g2")
    xtx_groups_same(g1, g2)
    if (!is.null(w)) {
        w <- xtx_groups_col(w, g1, "w")
        if (xtx_ncols(w) != 1L) {
            stop("`w` must be one column.", call. = FALSE)
        }
        if (is.matrix(w)) w <- w[, 1L]
    }
    xtx_p_crosstab(xtx_groups_codes(g1), xtx_groups_codes(g2), w)
}

#' @noRd
group_lookup <- function(values, g) {
    if (inherits(values, "xtx_group_stat")) {
        if (identical(g, values$group)) {
            return(xtx_group_join(values))
        }
        values <- as.matrix(values)
    }
    cache <- attr(g, "group_cache")
    if (is.null(cache)) xtx_groups_check(g, "g", na_ok = TRUE)
    if (is.data.frame(values)) {
        values <- as.matrix(values)
    }
    if (!(is.numeric(values) || is.logical(values)) || !(is.null(dim(values)) || length(dim(values)) == 2L)) {
        stop("`values` must be a numeric vector or matrix.", call. = FALSE)
    }
    if (NROW(values) != g$G) {
        stop(sprintf("`values` must have one value (row) per group: %d, not %d.", g$G, NROW(values)), call. = FALSE)
    }
    nm <- colnames(values)
    if (is.matrix(values)) {
        dimnames(values) <- NULL
        storage.mode(values) <- "double"
    } else {
        values <- as.double(values)
    }
    ## (a remote grouping: the values join on its key)
    out <- if (is.null(cache)) xtx_c_lookup(values, xtx_groups_codes(g)) else xtx_c_lookup(values, cache$key, g$levels)
    if (is.null(nm)) return(out)
    if (xtx_is_column(out)) return(xtx_column_name(out, nm))
    colnames(out) <- nm
    out
}

#' @noRd
group_nested <- function(g1, g2) {
    xtx_groups_check(g1, "g1")
    xtx_groups_check(g2, "g2")
    xtx_groups_same(g1, g2)
    ## (xtx_p_nested(a, b): is each level of b within one level of a?)
    xtx_p_nested(xtx_groups_codes(g2), xtx_groups_codes(g1))
}

#' @rdname design_groups
#' @export
format.xtx_groups <- function(x, ...) {
    remote <- inherits(x$design, "xtx_remote")
    where <- if (remote) {
        con <- xtx_con(unclass(x$codes)$frame)
        open <- tryCatch(xtx_db_valid(con), error = function(e) FALSE)
        sprintf(
            "%s rows, on <%s>%s",
            if (is.null(x$n)) "?" else xtx_fmt_count(x$n),
            class(con)[1L],
            if (open) "" else " (closed)"
        )
    } else {
        sprintf("%s rows, in memory", xtx_fmt_count(x$n))
    }
    top <- sprintf(
        "<design_groups: %s group%s of %s; %s>",
        xtx_fmt_count(x$G),
        if (identical(x$G, 1L)) "" else "s",
        paste(names(x$levels), collapse = ", "),
        where
    )
    shown <- utils::head(x$levels, 6L)
    body <- if (nrow(shown)) paste0("  ", utils::capture.output(print(shown, row.names = TRUE)))
    if (x$G > 6L) {
        body <- c(body, sprintf("  ... (%s more)", xtx_fmt_count(x$G - 6L)))
    }
    c(top, body)
}

#' @rdname design_groups
#' @export
print.xtx_groups <- function(x, ...) {
    cat(format(x), sep = "\n")
    invisible(x)
}

## ---- internals ----

## The parts of a key: a list of list(v = value, name = its name or NULL,
## is_name = v is the name of a variable). Character vectors at the top
## level are names; the columns of a data frame are values; in a list, a
## single string is a name and other vectors are values.
xtx_groups_parts <- function(key) {
    one <- function(v, nm = NULL, in_df = FALSE) {
        if (xtx_is_column(v)) {
            lab <- unclass(v)$label
            return(lapply(seq_len(xtx_ncols(v)), function(j) {
                list(
                    v = v[, j],
                    name = if (!is.null(nm) && nzchar(nm)) {
                        if (xtx_ncols(v) == 1L) nm else paste0(nm, j)
                    } else {
                        lab[j]
                    },
                    is_name = FALSE
                )
            }))
        }
        if (inherits(v, "SQL")) {
            return(lapply(seq_along(v), function(j) {
                list(
                    v = DBI::SQL(as.character(v)[j]),
                    name = if (!is.null(nm) && nzchar(nm)) nm else as.character(v)[j],
                    is_name = FALSE
                )
            }))
        }
        if (!in_df && is.character(v) && is.null(dim(v)) && length(v) == 1L && !is.na(v)) {
            return(list(list(v = v, name = if (!is.null(nm) && nzchar(nm)) nm else v, is_name = TRUE)))
        }
        list(list(v = v, name = if (!is.null(nm) && nzchar(nm)) nm, is_name = FALSE))
    }
    if (xtx_is_column(key) || inherits(key, "SQL")) {
        return(one(key))
    }
    if (is.character(key) && is.null(dim(key))) {
        if (anyNA(key) || !all(nzchar(key))) {
            stop("`key`: variable names must not be missing or empty.", call. = FALSE)
        }
        return(unlist(lapply(key, one), recursive = FALSE))
    }
    if (is.data.frame(key)) {
        nm <- names(key)
        return(unlist(lapply(seq_along(key), function(j) one(key[[j]], nm[j], in_df = TRUE)), recursive = FALSE))
    }
    if (is.list(key) && is.null(oldClass(key))) {
        nm <- names(key) %||% rep("", length(key))
        return(unlist(lapply(seq_along(key), function(j) one(key[[j]], nm[j])), recursive = FALSE))
    }
    one(key)
}

## The names of the key variables (the columns of the levels): given, else
## "key" (one part) or "key1", "key2", ...; unique.
xtx_groups_names <- function(parts) {
    nms <- vapply(parts, function(p) if (is.null(p$name) || is.na(p$name)) "" else as.character(p$name), "")
    blank <- !nzchar(nms)
    nms[blank] <- if (length(parts) == 1L) "key" else paste0("key", seq_along(parts))[blank]
    make.unique(nms)
}

xtx_groups_na_msg <- function(nm) {
    sprintf(
        paste(
            "The grouping variable `%s` has missing values: every row of the design needs a group.",
            "Select the rows with a group first, with `D[!is.na(%s), ]` in memory or",
            "`D[DBI::SQL(\"%s IS NOT NULL\"), ]` for a remote design."
        ),
        paste(nm, collapse = "`, `"),
        nm[1L],
        nm[1L]
    )
}

## The key of a remote design as one column (one SQL expression per part).
xtx_groups_key_remote <- function(D, parts) {
    sqls <- character()
    for (p in parts) {
        v <- p$v
        kc <- if (xtx_is_column(v)) {
            if (!identical(unclass(v)$frame$id, D$id)) {
                stop("`key`: a column of another remote design.", call. = FALSE)
            }
            xtx_remote_cols(D, v, "key")
        } else if (inherits(v, "SQL")) {
            xtx_remote_cols(D, v, "key")
        } else if (p$is_name) {
            xtx_remote_cols(D, v, "key", numeric = FALSE)
        } else {
            stop(
                paste(
                    "`key`: for a remote design, give names of columns of the remote data,",
                    "DBI::SQL() expressions or columns of the design, such as `with(D, id)` (remote rows",
                    "have no order, so values in R cannot be matched with them)."
                ),
                call. = FALSE
            )
        }
        ## (a key column may move the design to a later frame, which keeps
        ## the columns read by the earlier parts)
        D <- kc$D
        sqls <- c(sqls, kc$sql)
    }
    xtx_column(D, sqls)
}

## The key of a design in memory as a data frame (one column per part): the
## one place that reads it. `matched`: to look up in the levels of another
## grouping, where a missing key has no level and any vector will do.
xtx_groups_key_memory <- function(x, parts, nms, matched = FALSE) {
    n <- nrow(x)
    if (inherits(x, "xtx_matrix") && xtx_is_comb(x)) x <- x$design
    cols <- lapply(seq_along(parts), function(j) {
        p <- parts[[j]]
        v <- p$v
        if (xtx_is_column(v)) {
            stop("`key`: a remote column, and the design is in memory.", call. = FALSE)
        }
        if (inherits(v, "SQL")) {
            stop(
                "`key`: a DBI::SQL() expression is a key only of a remote design; in memory, pass the values.",
                call. = FALSE
            )
        }
        if (p$is_name) v <- xtx_groups_variable(x, v)
        if (inherits(v, "integer64")) v <- xtx_key_integer64(v)
        if (!matched && (!is.atomic(v) || !is.null(dim(v)) ||
            !(is.numeric(v) || is.logical(v) || is.character(v) || is.factor(v)))) {
            stop(
                sprintf("`key`: variable `%s` must be a vector (numeric, logical, character or factor).", nms[j]),
                call. = FALSE
            )
        }
        if (length(v) != n) {
            stop(
                sprintf(
                    "`key`: variable `%s` has %d values, not one per row of the design (%d).",
                    nms[j],
                    length(v),
                    n
                ),
                call. = FALSE
            )
        }
        if (matched) return(v)
        if (!is.factor(v) && !is.null(attributes(v))) {
            attributes(v) <- NULL
        }
        v
    })
    names(cols) <- nms
    structure(cols, class = "data.frame", row.names = c(NA_integer_, -n))
}

## Variable `name` of the model frame of design x. A character variable of
## the data may be kept as a factor whose levels are sorted in the locale:
## as a key it is text again, sorted as the same values given as a vector or
## read from a database. A logical variable that is a factor in the design
## is one of 0 and 1 again. A design on new data has the classes of the first.
xtx_groups_variable <- function(x, name) {
    if (!inherits(x, "xtx_matrix")) {
        j <- match(name, colnames(x))
        if (is.na(j)) stop(sprintf("Unknown grouping column `%s`.", name), call. = FALSE)
        return(if (is.data.frame(x)) x[[j]] else x[, j])
    }
    vars <- xtx_vars(x)
    if (is.null(vars) || !name %in% names(vars)) {
        stop(
            sprintf(
                paste(
                    "`%s` is not a variable of the design: in memory, a design keeps only the",
                    "variables of its model frame; pass the values instead (for instance",
                    "`d[\"%s\"]`, one value per row of the design)."
                ),
                name,
                name
            ),
            call. = FALSE
        )
    }
    classes <- c(x$plan$data_classes, attr(x$training_terms, "dataClasses"), attr(attr(vars, "terms"), "dataClasses"))
    v <- vars[[name]]
    ## User-defined coercion methods must not receive a private column.
    if (is.object(v) && !identical(class(v), "factor")) v <- xtx_copy_column(v)
    if (!is.factor(v)) return(v)
    switch(unname(classes[name]) %||% "", character = as.character(v), logical = as.logical(as.character(v)), v)
}

## Stop unless g is a grouping whose codes can be used (in memory: integer
## codes within 1..G, one per row: the kernels index by them).
xtx_groups_check <- function(g, what, na_ok = FALSE) {
    if (!inherits(g, "xtx_groups")) {
        stop(sprintf("`%s` must be a grouping made by design_groups().", what), call. = FALSE)
    }
    G <- g$G
    if (!is.integer(G) || length(G) != 1L || is.na(G) || G < 0L || !is.data.frame(g$levels) || nrow(g$levels) != G) {
        stop(sprintf("`%s` is not a valid grouping (G and levels).", what), call. = FALSE)
    }
    cd <- xtx_membership(g, native = TRUE)
    if (xtx_is_column(cd)) {
        if (!inherits(g$design, "xtx_remote") || xtx_ncols(cd) != 1L) {
            stop(sprintf("`%s` is not a valid grouping (remote codes).", what), call. = FALSE)
        }
        xtx_column_valid(cd)
        return(invisible(g))
    }
    owner <- .subset2(g, "codes")
    private <- typeof(owner) == "externalptr"
    if (!(is.integer(cd) || (private && is.factor(cd))) || !is.null(dim(cd)) || length(cd) != g$n) {
        stop(sprintf("`%s$codes` must be integer codes, one per row of the design.", what), call. = FALSE)
    }
    ## (one pass in C; matched groupings may have NA codes, for lookups only)
    matched <- isTRUE(g$matched)
    if (private && .Call(C_xtx_same_storage, owner, owner)) {
        memo <- xtx_partition(owner)$memo
        if (identical(memo$G, G)) {
            if (matched && na_ok) return(invisible(owner))
            if (is.null(memo$complete)) memo$complete <- !anyNA(cd)
            if (memo$complete) return(invisible(owner))
        }
    }
    if (!.Call(C_xtx_codes_valid, cd, G, matched && na_ok)) {
        if (matched && !na_ok && anyNA(cd) && .Call(C_xtx_codes_valid, cd, G, TRUE)) {
            stop(
                sprintf("`%s` has rows with no level (codes NA, from `levels`): use it with `g %%*%% values`.", what),
                call. = FALSE
            )
        }
        stop(sprintf("`%s$codes` must be within 1..G (%d), without missing values.", what, G), call. = FALSE)
    }
    invisible(NULL)
}

## Stop unless two groupings are of the same design.
xtx_groups_same <- function(g1, g2) {
    r1 <- inherits(g1$design, "xtx_remote")
    r2 <- inherits(g2$design, "xtx_remote")
    if (r1 != r2) {
        stop("One grouping is in memory and the other remote.", call. = FALSE)
    }
    same <- if (r1) {
        identical(g1$design$id, g2$design$id)
    } else if (!isTRUE(g1$n == g2$n)) {
        FALSE
    } else {
        ## Check conflicting selections before comparing the contributing
        ## views. Reordering columns or adding operands in reverse is harmless.
        left <- xtx_group_views(g1$design)
        right <- xtx_group_views(g2$design)
        xtx_groups_aligned(g1, g2$n, right)
        is.null(left) || is.null(right) || setequal(xtx_row_views(left)$view, xtx_row_views(right)$view)
    }
    if (!same) {
        stop("The groupings are of different designs.", call. = FALSE)
    }
    invisible(TRUE)
}

## The codes of a grouping as xtx_c_codes(). Remotely the lookup of the
## codes that design_groups() made: a node, which each read joins to its
## source with its other operands.
xtx_groups_codes <- function(g) xtx_c_codes(xtx_membership(g, native = TRUE), g$G)

## A column for grouping g (see the documentation of `col`): in memory a
## double vector or matrix with one row per row of the design; remotely a
## design_column of the design of g.
xtx_groups_col <- function(col, g, what) {
    remote <- inherits(g$design, "xtx_remote")
    ## (a number: a constant column)
    if (is.numeric(col) && length(col) == 1L && is.null(dim(col))) {
        if (!is.finite(col)) {
            stop(sprintf("`%s`: a constant column must be finite.", what), call. = FALSE)
        }
        return(if (remote) xtx_c_const(g$design, col) else rep(as.double(col), g$n))
    }
    if (is.character(col) || inherits(col, "SQL")) {
        if (!length(col)) {
            stop(sprintf("`%s` must name at least one column.", what), call. = FALSE)
        }
        if (is.null(g$design)) {
            stop("Pass column values directly for a grouping of a matrix or data frame.", call. = FALSE)
        }
        cols <- if (inherits(col, "SQL")) lapply(as.character(col), DBI::SQL) else as.list(col)
        col <- lapply(cols, function(cn) design_column(g$design, cn))
        if (length(col) == 1L) col <- col[[1L]]
    }
    if (is.list(col) && !is.data.frame(col) && !xtx_is_column(col)) {
        if (!length(col)) {
            stop(sprintf("`%s` has no columns.", what), call. = FALSE)
        }
        col <- if (any(vapply(col, xtx_is_column, NA))) {
            do.call(xtx_c_cbind, unname(col))
        } else {
            do.call(cbind, unname(col))
        }
    }
    if (remote) {
        if (!xtx_is_column(col)) {
            stop(
                sprintf(
                    paste(
                        "`%s`: for a remote grouping, a column of its design (such as `with(D, y)`, a",
                        "column name or DBI::SQL()); remote rows have no order, so values in R cannot",
                        "be matched with them."
                    ),
                    what
                ),
                call. = FALSE
            )
        }
        if (!identical(unclass(col)$frame$id, g$design$id)) {
            stop(sprintf("`%s` is a column of another remote design than the grouping.", what), call. = FALSE)
        }
        xtx_column_valid(col)
        return(col)
    }
    if (xtx_is_column(col)) {
        stop(sprintf("`%s` is a remote column, and the grouping is in memory.", what), call. = FALSE)
    }
    if (is.data.frame(col)) {
        col <- as.matrix(col)
    }
    if (!(is.numeric(col) || is.logical(col)) || !(is.null(dim(col)) || length(dim(col)) == 2L)) {
        stop(sprintf("`%s` must be a numeric vector or matrix.", what), call. = FALSE)
    }
    if (NROW(col) != g$n) {
        stop(
            sprintf("`%s` must have one value (row) per row of the design: %d, not %d.", what, g$n, NROW(col)),
            call. = FALSE
        )
    }
    if (is.matrix(col)) {
        ## Kernels ignore the input names. Stripping them would copy a
        ## double matrix even when its storage can be used directly.
        if (!is.double(col)) storage.mode(col) <- "double"
    } else if (!is.double(col) || !is.null(attributes(col))) {
        col <- as.double(col)
    }
    col
}

## design_groups(x, key, levels): the rows of x coded against `levels` (a
## data frame of the levels of an earlier grouping, one column per key
## part), NA for keys that are missing or not among them; as
## xtx_c_lookup() matches keys to levels (xtx_key_match() in memory,
## a join on the key columns remotely).
xtx_groups_matched <- function(x, parts, nms, levels, remote) {
    if (!is.data.frame(levels) || ncol(levels) != length(parts)) {
        stop("`levels` must be a data frame with one column per key variable.", call. = FALSE)
    }
    lv <- levels
    rownames(lv) <- NULL
    G <- nrow(lv)
    kd <- if (!remote) xtx_groups_key_memory(x, parts, nms, matched = TRUE)
    cd <- xtx_key_match(kd %||% lv[0L, , drop = FALSE], lv)
    if (cd$problem) stop("`levels` must have no missing values and no repeated rows.", call. = FALSE)
    if (remote) {
        kc <- xtx_groups_key_remote(x, parts)
        codes <- xtx_c_lookup(seq_len(G), kc, lv)
        return(structure(
            list(codes = codes, G = as.integer(G), levels = lv, n = xtx_nrows(x), design = x, matched = TRUE),
            class = "xtx_groups"
        ))
    }
    xtx_local_groups(x, cd$codes, lv, matched = TRUE)
}

## ---- groupings as indicator matrices ----

#' @section Algebra with groupings:
#' A grouping of `n` rows into `G` groups (see [design_groups()]) is the
#' `n x G` indicator matrix of its groups, and the base R operators give the
#' operations on groups, from the codes, without forming that matrix:
#'
#' * `g %*% values`: the value of its group in each row, `values[codes]` (a
#'   column: a vector in memory, a remote column for a remote design).
#'   `values` holds one value per group (a vector of length `G`), or one row
#'   per group for several columns (a matrix or data frame with `G` rows),
#'   in code order. The within (demeaning) transformation of a column `y` is
#'   `y - g %*% design_statistic(y, "mean", by = g)`.
#' * `crossprod(g, x)`: the sums of the columns of `x` within each group, a
#'   `G x k` matrix (`x` a design or columns). In memory the product checks
#'   for cancellation and can recover small residuals lost by the ordered
#'   sums in `design_statistic(x, "sum", by = g)`.
#' * `crossprod(g1, g2)`: the number of rows in each pair of groups, a sparse
#'   `G1 x G2` [Matrix::dgCMatrix-class] (pairs with no row are not
#'   stored). `g1` is nested in `g2` (each group of `g1` lies within one
#'   group of `g2`) when it has `G1` non-zero entries:
#'   `length(crossprod(g1, g2)@x) == g1$G`.
#' * `w * g` (or `g * w`): the grouping with weights `w`, one value per row
#'   (a numeric vector in memory, a remote column remotely), for
#'   `crossprod()`: `crossprod(w * g, x)` is the weighted sums
#'   `design_statistic(x, "sum", by = g, weights = w)` and `crossprod(g1, w * g2)`
#'   the sums of the weights in each pair of groups.
#'
#' @section Sparse row scaling:
#' Use `d <- as.numeric(as.matrix(crossprod(g, w)))` for group totals.
#' For finite nonzero totals, `Matrix::Diagonal(x = 1 / d) %*% N`
#' divides the rows of `N <- crossprod(g, w * h)` by their totals.
#'
#' @param y For the algebra with groupings: a grouping, design, column or
#'   values, as in the section on it.
#' @param e1,e2 For `*`, a grouping and its weights.
#' @examples
#' set.seed(1)
#' d <- data.frame(y = rnorm(20), x = rnorm(20), firm = rep(c("a", "b"), 10),
#'                 w = runif(20))
#' D <- design_matrix(y ~ x, d)
#' g <- design_groups(D, d["firm"])
#' y <- with(D, y)
#' yt <- y - g %*% design_statistic(y, "mean", by = g)
#' crossprod(g, D)
#' crossprod(d$w * g, D)
#' crossprod(g, design_groups(D, data.frame(pos = d$x > 0)))
#' @rdname design_groups
#' @export
`%*%.xtx_groups` <- function(x, y) {
    if (!inherits(x, "xtx_groups") || inherits(y, "xtx_groups")) {
        stop("Only `grouping %*% values` is supported, with the grouping first.", call. = FALSE)
    }
    if (!is.null(x$weights)) {
        stop("`g %*% values` takes a grouping without weights.", call. = FALSE)
    }
    group_lookup(y, x)
}

#' @rdname design_groups
#' @method crossprod xtx_groups
#' @export
crossprod.xtx_groups <- xtx_crossprod_method(function(x, y) {
    if (!inherits(x, "xtx_groups")) {
        stop("Only `crossprod(grouping, x)` is supported, with the grouping first.", call. = FALSE)
    }
    if (is.null(y)) {
        y <- x
    }
    w <- x$weights
    if (inherits(y, "xtx_groups")) {
        if (!is.null(w) && !is.null(y$weights)) {
            stop("Only one of the two groupings can carry weights.", call. = FALSE)
        }
        w <- w %||% y$weights
        x$weights <- NULL
        y$weights <- NULL
        return(group_crosstab(x, y, w))
    }
    x$weights <- NULL
    ## An indicator product uses the checked transpose. Leave unweighted
    ## grouped statistics and rowsum() on their ordered summation path.
    if (is.null(w) && !inherits(x$design, "xtx_remote")) {
        return(xtx_group_sums(y, x, checked = TRUE))
    }
    design_statistic(y, "sum", by = x, weights = w)
})

#' @rdname design_groups
#' @export
Ops.xtx_groups <- function(e1, e2) {
    if (.Generic != "*" || nargs() != 2L) {
        stop("A grouping takes only weights: `w * g`.", call. = FALSE)
    }
    g1 <- inherits(e1, "xtx_groups")
    g <- if (g1) e1 else e2
    w <- if (g1) e2 else e1
    if (inherits(w, "xtx_groups")) {
        stop("A grouping takes only weights: `w * g`.", call. = FALSE)
    }
    if (!is.null(g$weights)) {
        stop("This grouping already carries weights.", call. = FALSE)
    }
    g$weights <- w
    g
}

## (with a remote column as the weights, Ops.xtx_groups is chosen over
## Ops.xtx_column)
#' @export
chooseOpsMethod.xtx_groups <- function(x, y, mx, my, cl, reverse) TRUE


## The key of a remote grouping, on which its statements group the rows.
xtx_groups_key <- function(g) {
    key <- attr(g, "group_cache")$key
    if (is.null(key)) stop("Matched remote groupings support lookups only.", call. = FALSE)
    key
}

## The levels of a remote grouping and the rows of each, which its copies
## share.
xtx_group_info <- function(g) {
    cache <- attr(g, "group_cache")
    if (is.null(cache$levels)) {
        keys <- unclass(cache$key)$sql
        fr <- xtx_frame_ready(unclass(cache$key)$frame, keys)
        r <- xtx_group_rows(fr, keys, cache, function(text) xtx_sql_reduce(fr, "sum", keys, NULL, text = text))
        xtx_group_learn(cache, nrow(r$levels), r$levels, r$rows$n)
    }
    cache
}

## The one place that keeps what a result tells of a remote grouping (G, the
## levels and their counts), as xtx_remote_set_n() is for the rows. Other
## groups than before are an error: the names of the groups, read once,
## would be given to the values of others.
xtx_group_learn <- function(cache, G, levels = NULL, counts = NULL) {
    if (is.null(cache)) return(invisible())
    if ((!is.null(cache$G) && cache$G != G) ||
        (!is.null(levels) && !is.null(cache$levels) && !identical(cache$levels, levels))) {
        stop(
            "The remote data gave other groups than before: it changed, or its source gives other rows each time ",
            "it is read. Build the design again, on a table.",
            call. = FALSE
        )
    }
    cache$G <- as.integer(G)
    if (is.null(cache$levels) && !is.null(levels)) {
        cache$levels <- levels
        cache$counts <- as.numeric(counts)
    }
    invisible()
}

#' @export
`$.xtx_deferred_groups` <- function(x, name) {
    if (!name %in% c("codes", "G", "levels")) return(unclass(x)[[name]])
    cache <- attr(x, "group_cache")
    if (is.null(cache[[name]])) {
        if (name == "G" && isTRUE(x$lazy)) return(xtx_group_count(x))
        xtx_group_info(x)
        ## (a lookup of the codes, for the few statements that need them)
        if (name == "codes") cache$codes <- xtx_c_lookup(seq_len(cache$G), cache$key, cache$levels)
    }
    cache[[name]]
}

#' @export
`[[.xtx_deferred_groups` <- function(x, i, ...) {
    if (length(i) == 1L && (if (is.character(i)) i %in% c("codes", "G", "levels") else i %in% 1:3)) {
        return(`$.xtx_deferred_groups`(x, if (is.character(i)) i else names(x)[i]))
    }
    NextMethod()
}

#' @export
`[.xtx_deferred_groups` <- function(x, ...) {
    out <- unclass(x)
    out[1:3] <- list(x$codes, x$G, x$levels)
    out[...]
}
