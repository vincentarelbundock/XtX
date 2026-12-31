## Column arithmetic for package developers (Kata design.matrix#tapx, tier
## T1 of the pg3k decision): base generics on the public column type
## (Summary group, mean, the Math cases round/signif/trunc/gamma/lgamma
## that primitives.R does not cover) and col_ifelse(), the ifelse() of
## with(). The aggregates of several columns in one query
## (xtx_column_aggregates()) serve design_statistic() too (statistic.R).
##
## In memory a column is a plain numeric vector, so base R applies and the
## helpers call base R (or the xtx_c_ function, which in memory computes as
## base R does). Remotely every result has R's semantics, with one rule for
## missing values (p701, 2tr6): SQL NULL is NA, IEEE NaN is NaN.
##   - sum, prod, mean: NA if a value is NA, else NaN if one is NaN (where
##     R's result for a mix of NA and NaN depends on the platform and the
##     order, the remote one is NA).
##   - min, max, range: NA if a value is NA, else NaN if one is NaN (R:
##     "any NA trumps all NaNs"); no value left gives Inf / -Inf with R's
##     warning.
##   - any, all: three-valued, a NaN counts as NA.
##   - na.rm = TRUE drops NA and NaN, as base R does.
## Remote results are doubles (logical for any/all): a logical column sums
## to a double, where base R gives an integer.
##
## Every summary is one query, whatever the number of arguments: the
## columns are bound together (xtx_c_cbind(), whose frame takes the nodes,
## products and lookups, of all of them) and the aggregates of each SQL
## expression are read in one SELECT.

## ---- aggregates of columns: one query ----

## The aggregates `what` (names of xtx_sql_aggregates() in core/xtx_core.h) of
## every SQL expression of the remote columns `x`, from one query: a data
## frame with one row per expression, and a column `n`, the number of rows.
xtx_column_aggregates <- function(x, what) {
    sql <- unclass(x)$sql
    fr <- xtx_frame_ready(unclass(x)$frame, sql)
    k <- length(sql)
    ask <- expand.grid(j = seq_len(k), what = what, stringsAsFactors = FALSE)
    ## (the expressions of a fit are long: no test of those known never NULL)
    known <- ask$what == "null" & rep_len(unclass(x)$notnull %||% FALSE, k)[ask$j]
    row <- xtx_query(
        fr,
        xtx_sql_text(fr, "aggregates", fr$src$select, fr$filter, ask$what[!known], sql, ask$j[!known])
    )
    if (is.null(xtx_nrows(fr))) xtx_remote_set_n(fr, row$n)
    out <- matrix(0, k, length(what), dimnames = list(NULL, what))
    out[!known] <- vapply(row[seq_len(sum(!known))], as.double, 0)
    out <- as.data.frame(out)
    ## (NULL: SQLite has no NaN; a sum of no rows is 0 in SQL)
    if ("sum" %in% what) out$sum[is.na(out$sum)] <- NaN
    out$n <- as.double(row$n)
    out
}

## The same aggregates of a value in memory (a number or vector passed
## with remote columns, as in sum(col, 1)): one row.
xtx_value_aggregates <- function(x, what) {
    if (!is.numeric(x) && !is.logical(x)) {
        stop("Remote columns combine only with numbers, logical values and other remote columns.", call. = FALSE)
    }
    x <- as.double(x)
    ok <- x[!is.na(x)]
    fin <- x[is.finite(x)]
    out <- list(
        sum = sum(x),
        sum_present = sum(ok),
        prod_present = prod(ok),
        null = sum(is.na(x) & !is.nan(x)),
        missing = sum(is.na(x)),
        true = sum(ok != 0),
        false = sum(ok == 0),
        min = if (length(ok)) min(ok) else NA_real_,
        max = if (length(ok)) max(ok) else NA_real_,
        min_finite = if (length(fin)) min(fin) else NA_real_,
        max_finite = if (length(fin)) max(fin) else NA_real_
    )
    as.data.frame(lapply(c(out[what], n = length(x)), as.double))
}

## The aggregates of the arguments of a summary: remote columns in one
## query, other values in R; one row per expression or value.
xtx_summary_aggregates <- function(args, what) {
    remote <- vapply(args, xtx_is_column, NA)
    parts <- list()
    if (any(remote)) {
        parts[[1L]] <- xtx_column_aggregates(do.call(xtx_c_cbind, args[remote]), what)
    }
    for (a in args[!remote]) {
        parts[[length(parts) + 1L]] <- xtx_value_aggregates(a, what)
    }
    do.call(rbind, parts)
}

## ---- Summary group: sum, prod, min, max, range, any, all ----

#' Summaries and arithmetic of columns
#'
#' Base R functions work on the columns of a design (see `design_column`):
#' in memory a column is a numeric vector, and remotely a `design_column`
#' has methods for the same functions, which compute in the database and
#' return the same values as base R on the vector. Together with
#' `col_ifelse()`, which covers what base R cannot dispatch on, and
#' [design_statistic()] for the sums or means of several columns in one
#' query, the same code runs on a data frame and on a database table.
#'
#' @section Base generics on remote columns:
#' * Arithmetic and comparisons (`+`, `-`, `*`, `/`, `^`, `==`, `<`, ...,
#'   `&`, `|`, `!`), [is.na()], [is.nan()], [is.finite()], [is.infinite()]
#'   and the `Math` functions `exp()`, `log()` (`log(x, base)`: `base` a
#'   number or a column of the design, R's `log(x, 1)` and negative bases
#'   included), `sqrt()`,
#'   `abs()`, `log1p()`, `expm1()`, `log2()`, `log10()`, `cos()`, `sin()`,
#'   `tan()`, `floor()`, `ceiling()`, `sign()`, `trunc()`, `round(x,
#'   digits)` (R's algorithm: `round(2.5)` is 2, `round(0.15, 1)` is 0.1),
#'   `signif(x, digits)`, `gamma()` and `lgamma()` build a new column,
#'   lazily (no query).
#' * `sum()`, `prod()`, `min()`, `max()`, `range()` (with `finite`),
#'   `any()`, `all()` (the `Summary` group) and `mean()` return numbers (or
#'   `TRUE`/`FALSE`/`NA`), over all the values of all their arguments, as
#'   base R (a column with several columns counts all its values; numbers
#'   among the arguments count too). Each call is one query, whatever the
#'   number of arguments. `na.rm = TRUE` drops `NA` and `NaN`.
#'
#' @section Missing values:
#' SQL `NULL` is `NA` and IEEE `NaN` is `NaN`, with R's rules: arithmetic
#' propagates both, comparisons with either give `NA`, `is.na()` is `TRUE`
#' for both and `is.nan()` for `NaN` only. `sum()`, `prod()` and `mean()`
#' give `NA` when a value is `NA`, else `NaN` when one is `NaN` (where R's
#' result for a mix of `NA` and `NaN` depends on the platform, the remote
#' one is `NA`). `min()`, `max()` and `range()` give `NA` when a value is
#' `NA`, else `NaN` (as base R: an `NA` trumps a `NaN`), and with no value
#' left, `Inf` or `-Inf` with base R's warning. `any()` and `all()` are
#' three-valued, a `NaN` counting as `NA`. `col_ifelse()` gives `NA` where
#' the test is `NA`.
#'
#' Remote values are doubles: a logical remote column (a comparison) sums
#' to a double, where base R gives an integer, and `as.matrix()` returns it
#' as 0 and 1. Sums over many rows can differ from R's in the last bits
#' (the database adds in another order, and R in extended precision);
#' `gamma()` and `lgamma()` follow R at their edges (zero, the negative
#' integers, infinite and very large or small arguments) and use the C
#' library elsewhere, R its own code (equal to rounding).
#'
#' @section Helpers:
#' * `col_ifelse(test, yes, no)`: `yes` where `test` is `TRUE`, `no` where
#'   it is `FALSE`, `NA` where it is `NA`; `yes` and `no` are columns or
#'   numbers. In memory as [ifelse()], but always a double vector, without
#'   the attributes of `test`.
#' * The sums of several columns in one query are
#'   `design_statistic(list(n = !is.na(z), total = col_ifelse(is.na(z), 0,
#'   z)), "sum")` (see [design_statistic()]): one value per column, named
#'   after the list. Missing values are replaced first with `col_ifelse()`.
#' * `cbind(...)`: columns side by side, one column with several columns
#'   (numbers recycle), as `cbind()` of vectors in memory; `x[, j]` selects
#'   them again.
#' * `rowSums(x)`: the sums across the columns of a column with several
#'   columns, a column.
#' * `col_compute(x, name = NULL)` (see `design_column`): the column stored
#'   once in a table, a temporary one or, with a `name`, a permanent table
#'   of the connection, and a column that reads it, for a column that later
#'   queries read several times. In memory it returns `x`.
#'
#' Arguments can mix remote columns and numbers. Remote columns must come
#' from the same design (columns of two designs are an error); in memory
#' the vectors recycle as in base R. The `Summary` functions dispatch on
#' their first argument: put a column first (`sum(r, 1)`, not `sum(1, r)`).
#'
#' @param test A logical column (in memory a logical vector).
#' @param yes,no Columns (vectors in memory, `design_column`s remotely)
#'   or numbers.
#' @param ... For `cbind()`, columns or numbers. For the methods, as in base
#'   R.
#' @param deparse.level Not used.
#' @param na.rm For the `Summary` methods and `mean()`, drop `NA` and `NaN`
#'   values (as base R). For `rowSums()`, only the default.
#' @param dims For `rowSums()`, only the default.
#' @param x A remote column.
#' @param trim Only `0` is supported for a remote column.
#' @return `col_ifelse()`: a column (a double vector in memory, a
#'   `design_column` remotely). The `Summary` methods and `mean()`: a number,
#'   two for `range()`, a logical value for `any()` and `all()`.
#' @examples
#' d <- data.frame(y = c(1, 4, 6, 2, 8, 3), x = c(0, 1, 1, 2, 3, 3))
#' D <- design_matrix(y ~ x, d)
#' y <- design_column(D, "y")
#' z <- col_ifelse(y > 5, NA, y)
#' sum(z)
#' sum(z, na.rm = TRUE)
#' range(z, na.rm = TRUE)
#' mean(round(y / 4, 1))
#' design_statistic(list(n = !is.na(z), total = col_ifelse(is.na(z), 0, z)), "sum")
#'
#' if (requireNamespace("DBI", quietly = TRUE) && requireNamespace("duckdb", quietly = TRUE)) {
#'     con <- DBI::dbConnect(duckdb::duckdb())
#'     DBI::dbWriteTable(con, "d", d)
#'     Dr <- design_matrix(y ~ x, con, table = "d")
#'     yr <- design_column(Dr, "y")
#'     zr <- col_ifelse(yr > 5, NA, yr)
#'     sum(zr)
#'     sum(zr, na.rm = TRUE)
#'     range(zr, na.rm = TRUE)
#'     mean(round(yr / 4, 1))
#'     design_statistic(list(n = !is.na(zr), total = col_ifelse(is.na(zr), 0, zr)), "sum")
#'     DBI::dbDisconnect(con)
#' }
#' @name column_arithmetic
#' @noRd
NULL

#' @rdname design_methods
#' @export
Summary.xtx_column <- function(..., na.rm = FALSE) {
    if (!is.null(xtx_graph_context$current)) {
        return(xtx_defer(.Generic, list(..., na.rm = na.rm), TRUE))
    }
    gen <- .Generic
    args <- list(...)
    finite <- FALSE
    if (gen == "range" && "finite" %in% names(args)) {
        finite <- isTRUE(args$finite)
        args$finite <- NULL
    }
    if (!is.null(names(args)) && any(names(args) != "")) {
        stop(
            sprintf("%s() of remote columns: unknown argument `%s`.", gen, names(args)[names(args) != ""][1L]),
            call. = FALSE
        )
    }
    na.rm <- isTRUE(na.rm) || finite
    what <- switch(
        gen,
        sum = if (na.rm) "sum_present" else "sum",
        prod = "prod_present",
        min = "min",
        max = "max",
        range = if (finite) c("min_finite", "max_finite") else c("min", "max"),
        any = "true",
        all = "false"
    )
    ## (a sum is NaN itself where a value is)
    s <- xtx_summary_aggregates(args, c(what, if (!na.rm) c("null", if (gen != "sum") "missing")))
    miss <- !na.rm && sum(s$null, s$missing) > 0
    ## (R: NA if a value is NA, else NaN if one is NaN)
    missing_value <- if (miss && sum(s$null) > 0) NA_real_ else NaN
    extreme <- function(v, f, empty) {
        if (miss) {
            return(missing_value)
        }
        v <- v[!is.na(v)]
        if (!length(v)) {
            warning(
                sprintf("no non-missing arguments to %s; returning %s", f, if (empty > 0) "Inf" else "-Inf"),
                call. = FALSE
            )
            return(empty)
        }
        if (f == "min") min(v) else max(v)
    }
    switch(
        gen,
        ## (not na.rm: a sum of Inf and -Inf is a NaN to keep, as in R)
        sum = if (miss) missing_value else sum(s[[what]]),
        prod = if (miss) missing_value else prod(s$prod_present),
        min = extreme(s$min, "min", Inf),
        max = extreme(s$max, "max", -Inf),
        range = if (finite) {
            c(extreme(s$min_finite, "min", Inf), extreme(s$max_finite, "max", -Inf))
        } else {
            c(extreme(s$min, "min", Inf), extreme(s$max, "max", -Inf))
        },
        any = if (sum(s$true) > 0) {
            TRUE
        } else if (miss) {
            NA
        } else {
            FALSE
        },
        all = if (sum(s$false) > 0) {
            FALSE
        } else if (miss) {
            NA
        } else {
            TRUE
        }
    )
}

#' @rdname design_methods
#' @export
mean.xtx_column <- function(x, trim = 0, na.rm = FALSE, ...) {
    if (!is.null(xtx_graph_context$current)) {
        return(xtx_defer("mean", list(x, trim = trim, na.rm = na.rm, ...), TRUE))
    }
    if (!identical(trim, 0) && !identical(trim, 0L)) {
        stop("mean() of a remote column: only `trim = 0` is supported.", call. = FALSE)
    }
    ## (an empty mean is NaN, as in R: 0 / 0; Inf and -Inf give NaN)
    if (isTRUE(na.rm)) {
        s <- xtx_column_aggregates(x, c("sum_present", "present"))
        return(sum(s$sum_present) / sum(s$present))
    }
    s <- xtx_column_aggregates(x, c("sum", "null"))
    if (sum(s$null) > 0) NA_real_ else sum(s$sum) / sum(s$n)
}

## Functions that would take a design or a remote column for the list that it
## is. (sd() calls as.double(); var() calls no method: it has R's own error.)
#' @export
mean.xtx_matrix <- function(x, ...) {
    stop("mean() of a design has no value: colMeans() gives the mean of each column.", call. = FALSE)
}

#' @export
mean.xtx_remote <- mean.xtx_matrix

#' @export
mean.xtx_sub <- mean.xtx_matrix

#' @export
as.double.xtx_column <- function(x, ...) {
    stop(
        "The values of a remote column stay in the database: `design_statistic(x, \"sd\")` gives its standard deviation, ",
        "and `as.vector(as.matrix(x))` reads the values.",
        call. = FALSE
    )
}

#' @exportS3Method stats::median
median.xtx_column <- function(x, ...) {
    stop("median() of a remote column: write `with(D, median(y))`, for which R reads the column.", call. = FALSE)
}

## ---- Math cases beyond primitives.R: round, signif, trunc, gamma, lgamma ----

## round(x, digits) and signif(x, digits) of a column's SQL `x` (constant
## digits), as R's fround() and fprec().
xtx_sql_digits <- function(fr, fn, x, digits) {
    sql <- xtx_sql_once(function(v) xtx_sql_text(fr, fn, v, digits), x)
    if (any(grepl("xtx_round_digits(", sql, fixed = TRUE) | grepl("xtx_signif(", sql, fixed = TRUE))) {
        xtx_sql_macros(fr, "round")
    }
    sql
}

## The SQL of the Math functions that Math.xtx_column (primitives.R)
## leaves to this file, or an error. `...`: the digits of round()/signif().
xtx_math_sql <- function(x, generic, ...) {
    d <- xtx_sql_fn("double", xtx_column_arith(x))
    fr <- unclass(x)$frame
    digits <- function(default) {
        args <- list(...)
        d <- if (length(args)) args[[1L]] else default
        if (xtx_is_column(d) || !is.numeric(d) || length(d) != 1L || is.na(d)) {
            stop(sprintf("%s() of a remote column: `digits` must be one number.", generic), call. = FALSE)
        }
        as.double(d)
    }
    switch(
        generic,
        round = xtx_sql_digits(fr, "round", d, digits(0)),
        signif = xtx_sql_digits(fr, "signif", d, digits(6)),
        gamma = ,
        lgamma = xtx_sql_fn(generic, d),
        cumsum = ,
        cumprod = ,
        cummax = ,
        cummin = stop(
            sprintf("%s() is not supported for remote columns: remote rows have no order.", generic),
            call. = FALSE
        ),
        stop(sprintf("%s() is not supported for remote columns.", generic), call. = FALSE)
    )
}

## ---- ifelse() of columns ----

#' @noRd
col_ifelse <- function(test, yes, no) {
    if (is.null(xtx_column_frame(test, yes, no))) {
        if (!is.logical(test)) {
            if (!is.numeric(test)) {
                stop("`test` must be logical.", call. = FALSE)
            }
            test <- as.logical(test)
        }
        if (!(is.numeric(yes) || is.logical(yes)) || !(is.numeric(no) || is.logical(no))) {
            stop("`yes` and `no` must be numeric.", call. = FALSE)
        }
        ## (a vector without attributes: xtx_c_ifelse() in memory)
        dim(test) <- NULL
        return(xtx_c_ifelse(test, as.double(yes), as.double(no)))
    }
    xtx_col_check(test, "test")
    xtx_col_check(yes, "yes")
    xtx_col_check(no, "no")
    xtx_c_ifelse(test, yes, no)
}

## An argument of the helpers: a remote column, or a numeric or logical
## vector (in memory), or a number (with remote columns).
xtx_col_check <- function(x, what) {
    if (xtx_is_column(x)) {
        return(invisible())
    }
    if (inherits(x, c("xtx_matrix", "xtx_remote"))) {
        stop(
            sprintf(
                "`%s` is a design, not a column: use one of its columns, such as `with(D, y)`, or a product with it.",
                what
            ),
            call. = FALSE
        )
    }
    if (!is.numeric(x) && !is.logical(x)) {
        stop(sprintf("`%s` must be a column or a number.", what), call. = FALSE)
    }
    invisible()
}
