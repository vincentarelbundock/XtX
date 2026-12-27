#' Reduce additive statistics over batches of a design
#'
#' The callback sees an in-memory design as its first argument and the
#' corresponding rows of each additional input. Capture fixed parameters in
#' its enclosing environment. Each invocation must return a numeric vector,
#' a matrix, or a named list of these with consistent dimensions and names.
#' Results are added element by element. Compute means by dividing totals
#' after the reduction. An empty source is an error.
#'
#' In memory the callback runs once. On a remote design, DuckDB projects
#' inputs together with the model variables and the filter in one query.
#' The optional arrow package reads batches of at most the design's
#' `chunk_size` rows. The callback should not issue queries on the same
#' connection. Remote row order is unspecified. Use row-local formula
#' transformations and a stable source for repeated passes.
#'
#' [design_matrix()] with a reader describes a replayable source of data frames. The
#' prototype fixes the terms, factor levels and contrasts across batches.
#' The reader is called with indices from 1 through `n_chunks` on every pass.
#' It must return the same data each time. Empty batches are skipped.
#' @param x An in-memory design, numeric matrix, remote design or stream.
#' @param FUN Function taking a design followed by the columns in `...`.
#' @param ... Aligned vectors or matrices in memory. For streams use column
#'   names. For remote data use column names or columns of the same design.
#'   A NULL argument is passed through.
#' @param compress FALSE for ordinary reduction. TRUE also groups identical
#'   design inputs across batches, summing each named numeric or logical
#'   input in `...`. Alternatively supply a named list with any of
#'   * `by` names of extra inputs to group by instead of summing, e.g. offsets.
#'   * `statistics` a function of `...` returning named finite vectors to sum.
#'   * `moments` names of a value and nonnegative weight in these statistics.
#'     Returns weighted group means and sums of squared deviations in
#'     `moments$mean` and `moments$ss`, both zero for zero-weight groups.
#'   * `max_bytes` limit for retained native table arrays (default 256 MiB).
#'     Batches, temporary buffers and representative rows need additional memory.
#' @details Compression checks exact input matches in order of first appearance.
#' Distinct inputs producing identical design rows may remain separate.
#' Choose sufficient statistics for subsequent operations. For example, use
#' weighted successes and trial weights for binomial regression. The callback
#' continues on all batches if storage or `xtx.remote_compress_max` (default
#' one million groups) is exceeded. The reader never restarts.
#' @return The summed callback results. With compression requested, a list with
#'   `compressed`, `reason`, `rows` and `result` (the usual sum, or NULL when
#'   `FUN` is omitted). Successful grouping adds the representative design
#'   `x`, `counts`, `keys`, `sums` and any requested `moments`.
#' @examples
#' design_reduce(matrix(c(1, 2, 1), 3), y = 1:3, compress = TRUE)
#' d <- data.frame(x = 1:6, y = 6:1)
#' s <- design_matrix(~ x, function(i) d[(2*i-1):(2*i), ], n_chunks = 3, prototype = d)
#' moments <- function(X, y) list(xx = crossprod(X), xy = crossprod(X, y))
#' design_reduce(s, moments, y = "y")
#' design_reduce(design_matrix(~ x, d), moments, y = d$y)
#' @export
design_reduce <- function(x, FUN = NULL, ..., compress = FALSE) {
    if (!is.null(FUN)) FUN <- match.fun(FUN)
    if (isFALSE(compress)) {
        if (is.null(FUN)) stop("Supply FUN or request compression.")
        return(xtx_reduce(x, FUN, list(...)))
    }
    if (isTRUE(compress)) compress <- list()
    keys <- names(compress)
    if (!is.list(compress) || length(keys) != length(compress) || anyDuplicated(keys) ||
        !all(keys %in% c("by", "statistics", "moments", "max_bytes")))
        stop("Supply a flag or named compression options.")
    xtx_compress_reduce(x, FUN, list(...), compress)
}

xtx_reduce <- function(x, FUN, args) {
    total <- NULL
    consume <- function(D, columns) {
        if (!identical(colnames(D), colnames(x))) stop("Design columns changed between batches.")
        part <- do.call(FUN, c(list(D), columns))
        if (is.list(part)) {
            if (!length(part) || is.null(names(part)) || anyNA(names(part)) ||
                any(!nzchar(names(part))) || anyDuplicated(names(part)) || is.data.frame(part))
                stop("Return a nonempty list with unique names.")
            if (!is.null(total) && (!is.list(total) || !identical(names(part), names(total))))
                stop("Inconsistent reduction results.")
            total <<- if (is.null(total)) lapply(part, xtx_reduce_add) else Map(xtx_reduce_add, part, total)
        } else {
            total <<- xtx_reduce_add(part, total)
        }
    }
    if (inherits(x, "xtx_stream")) {
        for (k in seq_len(x$n_chunks)) {
            batch <- x$read(k)
            checkmate::assert_data_frame(batch)
            if (!nrow(batch)) next
            cols <- lapply(args, function(key) {
                if (is.null(key)) return(NULL)
                checkmate::assert_string(key)
                if (!key %in% names(batch)) stop("Unknown stream column: ", key)
                batch[[key]]
            })
            consume(design_matrix(x$plan, batch, na.action = stats::na.pass), cols)
        }
    } else if (inherits(x, "xtx_remote")) {
        xtx_reduce_remote(x, args, consume)
    } else {
        if (!(inherits(x, "xtx_matrix") || xtx_is_sub(x) || (is.matrix(x) && is.numeric(x))))
            stop("Supply a design, stream or numeric matrix.")
        for (v in args) {
            if (!is.null(v) && (!is.atomic(v) || length(dim(v)) > 2L || NROW(v) != nrow(x)))
                stop("Supply one value or matrix row per design row.")
        }
        if (nrow(x)) consume(x, args)
    }
    if (is.null(total)) stop("Cannot reduce an empty source.")
    total
}

xtx_reduce_add <- function(a, b = NULL) {
    if (!is.numeric(a) || length(dim(a)) > 2L || is.object(a))
        stop("Return numeric vectors or matrices.")
    if (is.integer(a)) storage.mode(a) <- "double"
    if (is.null(b)) return(a)
    if (is.list(b) || length(a) != length(b) || !identical(dim(a), dim(b)) ||
        !identical(names(a), names(b)) || !identical(dimnames(a), dimnames(b)))
        stop("Inconsistent reduction results.")
    a + b
}

xtx_stream <- function(formula, read, n_chunks, prototype, contrasts.arg = NULL) {
    checkmate::assert_function(read)
    checkmate::assert_int(n_chunks, lower = 1)
    checkmate::assert_data_frame(prototype)
    if (!inherits(formula, "formula") || length(formula) != 2L)
        stop("Supply a one-sided formula.")
    plan <- design_matrix(formula, prototype, contrasts.arg = contrasts.arg, output = "plan")
    D <- design_matrix(plan, prototype)
    structure(list(plan = plan, read = read, n_chunks = n_chunks,
                   columns = colnames(D)), class = "xtx_stream")
}

#' @export
dim.xtx_stream <- function(x) c(NA_integer_, length(x$columns))

#' @export
dimnames.xtx_stream <- function(x) list(NULL, x$columns)

xtx_reduce_remote <- function(x, args, consume) {
    if (!requireNamespace("arrow", quietly = TRUE))
        stop("Reducing remote designs requires the arrow package.")
    if (!is.null(x$evaluated))
        stop("Use a design_matrix() reader for variables evaluated in R before remote fitting.")
    ## Fetch every input in the same SELECT. Separate queries cannot
    ## guarantee the same row order, even on an unchanged table.
    inputs <- xtx_remote_inputs(x)
    expr <- if (length(inputs)) paste0("s.", xtx_qi(x, inputs)) else character()
    index <- vector("list", length(args))
    names(index) <- names(args)
    for (i in seq_along(args)) {
        if (is.null(args[[i]])) next
        a <- xtx_remote_cols(x, args[[i]], "input", several = TRUE, numeric = FALSE)
        x <- a$D
        index[[i]] <- length(expr) + seq_along(a$sql)
        expr <- c(expr, a$sql)
    }
    scale <- x$scale
    expr <- c(expr, scale)
    if (!length(expr)) expr <- "1"
    select <- paste(sprintf("(%s) AS v%d", expr, seq_along(expr)), collapse = ", ")
    sql <- sprintf("SELECT %s FROM (%s) AS s WHERE %s", select, x$src$select, x$filter)
    xtx_log_sql(sql)
    result <- DBI::dbSendQuery(xtx_con(x), sql, arrow = TRUE)
    on.exit(DBI::dbClearResult(result))
    reader <- duckdb::duckdb_fetch_record_batch(result, chunk_size = x$chunk_size)
    repeat {
        batch <- reader$read_next_batch()
        if (is.null(batch)) break
        d <- as.data.frame(batch)
        if (!nrow(d)) next
        raw <- d[seq_along(inputs)]
        names(raw) <- inputs
        cd <- xtx_chunk_design(x, raw)
        if (length(cd$keep) != nrow(d)) stop("Remote and local missing-value filters disagree.")
        D <- cd$design
        if (!is.null(scale)) D <- d[[ncol(d)]] * D
        cols <- lapply(index, function(j) {
            if (is.null(j)) return(NULL)
            if (length(j) == 1L) d[[j]] else as.matrix(d[j])
        })
        consume(D, cols)
    }
}
