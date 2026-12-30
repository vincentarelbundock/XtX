#' Reduce statistics over batches of a design
#'
#' The callback sees an in-memory design as its first argument and the
#' corresponding rows of each additional input. Capture fixed parameters in
#' its enclosing environment. By default each invocation must return a
#' numeric vector, matrix, or named list of these with consistent dimensions
#' and names.
#' Results are added element by element. Compute means by dividing totals
#' after the reduction. An empty source is an error.
#'
#' In memory the callback runs once. An Arrow Table, RecordBatch or Dataset
#' supplied to [design_matrix()] with a prototype is scanned afresh on every
#' pass. Arrow projects the required columns and yields at most `chunk_size`
#' rows per batch. Use column names in `...`. Reader and Arrow streams
#' retain missing values for the callback.
#'
#' For DuckDB and Parquet, DuckDB projects and filters all required columns
#' together in one query per pass. With DuckDB 1.5.6 or newer and nanoarrow
#' installed, XtX consumes its Arrow stream in batches of at most
#' `chunk_size` rows. Otherwise the arrow package is required and DuckDB
#' can buffer results before delivering batches. Avoid queries
#' on the same connection inside the callback. Remote row order is
#' unspecified. Use row-local transformations and a stable source.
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
#' @param merge Optional function of two states. With `merge = NULL`,
#'   results are added as described above. Otherwise `FUN` may return any
#'   R object, including NULL. The first nonempty batch supplies the initial
#'   state. Each later batch updates it with `merge(state, batch_result)`
#'   in delivery order. A single batch returns its result unchanged.
#'   Use an associative operation for independence from batch boundaries
#'   and a commutative one if the source can reorder rows. Finalize the
#'   state after reduction. Requires `FUN`.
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
#' @return The reduced callback result. With compression requested, a list with
#'   `compressed`, `reason`, `rows` and `result` (the reduced state, or NULL when
#'   `FUN` is omitted). Successful grouping adds the representative design
#'   `x`, `counts`, `keys`, `sums` and any requested `moments`.
#' @examples
#' design_reduce(matrix(c(1, 2, 1), 3), y = 1:3, compress = TRUE)
#' d <- data.frame(x = 1:6, y = 6:1)
#' s <- design_matrix(~ x, function(i) d[(2*i-1):(2*i), ], n_chunks = 3, prototype = d)
#' moments <- function(X, y) list(xx = crossprod(X), xy = crossprod(X, y))
#' design_reduce(s, moments, y = "y")
#' design_reduce(design_matrix(~ x, d), moments, y = d$y)
#' design_reduce(s, function(X, y) range(y), y = "y", merge = range)
#' @export
design_reduce <- function(x, FUN = NULL, ..., compress = FALSE, merge = NULL) {
    if (!is.null(FUN)) FUN <- match.fun(FUN)
    if (!is.null(merge)) {
        if (is.null(FUN)) stop("Supply FUN when using merge.")
        merge <- match.fun(merge)
    }
    if (isFALSE(compress)) {
        if (is.null(FUN)) stop("Supply FUN or request compression.")
        return(xtx_reduce(x, FUN, list(...), merge))
    }
    if (isTRUE(compress)) compress <- list()
    keys <- names(compress)
    if (!is.list(compress) || length(keys) != length(compress) || anyDuplicated(keys) ||
        !all(keys %in% c("by", "statistics", "moments", "max_bytes")))
        stop("Supply a flag or named compression options.")
    xtx_compress_reduce(x, FUN, list(...), compress, merge)
}

xtx_reduce <- function(x, FUN, args, merge) {
    started <- FALSE
    total <- NULL
    consume <- function(D, columns) {
        if (!identical(colnames(D), colnames(x))) stop("Design columns changed between batches.")
        part <- do.call(FUN, c(list(D), columns))
        if (!is.null(merge)) {
            ## Force both arguments before replacing the state, even if merge returns a closure.
            total <<- if (started) forceAndCall(2L, merge, total, part) else part
        } else if (is.list(part)) {
            if (!length(part) || is.null(names(part)) || anyNA(names(part)) ||
                any(!nzchar(names(part))) || anyDuplicated(names(part)) || is.data.frame(part))
                stop("Return a nonempty list with unique names.")
            if (!is.null(total) && (!is.list(total) || !identical(names(part), names(total))))
                stop("Inconsistent reduction results.")
            total <<- if (is.null(total)) lapply(part, xtx_reduce_add) else Map(xtx_reduce_add, part, total)
        } else {
            total <<- xtx_reduce_add(part, total)
        }
        started <<- TRUE
    }
    if (inherits(x, "xtx_stream") && !is.null(x$dataset)) {
        xtx_scan_arrow(x, args, consume)
    } else if (inherits(x, "xtx_stream")) {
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
    if (!started) stop("Cannot reduce an empty source.")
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

xtx_stream <- function(formula, read, n_chunks, prototype, contrasts.arg = NULL, chunk_size = NULL) {
    if (inherits(read, c("Dataset", "ArrowTabular"))) {
        if (!is.null(n_chunks)) stop("An Arrow source determines the number of batches.")
        if (!requireNamespace("arrow", quietly = TRUE) || !arrow::arrow_with_dataset())
            stop("Arrow streams require the arrow package with dataset support.")
    } else {
        checkmate::assert_function(read)
        checkmate::assert_int(n_chunks, lower = 1)
    }
    checkmate::assert_data_frame(prototype)
    if (!inherits(formula, "formula") || length(formula) != 2L)
        stop("Supply a one-sided formula.")
    plan <- design_matrix(formula, prototype, contrasts.arg = contrasts.arg, output = "plan")
    D <- design_matrix(plan, prototype)
    if (!is.function(read)) {
        size <- chunk_size %||% getOption("xtx.chunk_size", 250000L)
        checkmate::assert_int(size, lower = 1, upper = .Machine$integer.max)
        return(structure(list(plan = plan, dataset = read, columns = colnames(D),
                              chunk_size = as.integer(size)), class = "xtx_stream"))
    }
    if (!is.null(chunk_size)) stop("A reader determines its own batch size.")
    structure(list(plan = plan, read = read, n_chunks = n_chunks,
                   columns = colnames(D)), class = "xtx_stream")
}

#' @export
dim.xtx_stream <- function(x) c(NA_integer_, length(x$columns))

#' @export
dimnames.xtx_stream <- function(x) list(NULL, x$columns)

xtx_has_nanoarrow <- function() {
    utils::packageVersion("duckdb") >= "1.5.6" && requireNamespace("nanoarrow", quietly = TRUE)
}

xtx_reduce_remote <- function(x, args, consume) {
    db <- xtx_is_db(xtx_con(x))
    nano <- !db && xtx_has_nanoarrow()
    if (!db && !nano && !requireNamespace("arrow", quietly = TRUE))
        stop("Remote reduction requires nanoarrow with DuckDB >= 1.5.6 or the arrow package.")
    if (!is.null(x$evaluated))
        stop("Use a design_matrix() reader for variables evaluated in R before remote fitting.")
    xtx_check_rows(x)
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
    if (db) {
        con <- xtx_con(x)
        result <- DBI::dbSendQuery(con$con, xtx_db_sql(con, sql))
        on.exit(DBI::dbClearResult(result))
        read <- function() {
            d <- xtx_db_columns(DBI::dbFetch(result, n = x$chunk_size))
            if (nrow(d)) d
        }
    } else if (nano) {
        result <- DBI::dbSendQueryArrow(xtx_con(x), sql)
        on.exit(DBI::dbClearResult(result))
        stream <- DBI::dbFetchArrow(result, chunk_size = x$chunk_size)
        on.exit(stream$release(), add = TRUE, after = FALSE)
        schema <- stream$get_schema()
        read <- function() stream$get_next(schema)
    } else {
        result <- DBI::dbSendQuery(xtx_con(x), sql, arrow = TRUE)
        on.exit(DBI::dbClearResult(result))
        reader <- duckdb::duckdb_fetch_record_batch(result, chunk_size = x$chunk_size)
        read <- function() reader$read_next_batch()
    }
    repeat {
        batch <- read()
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
