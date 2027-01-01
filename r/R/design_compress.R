xtx_compress_reduce <- function(x, FUN, args, compress, merge) {
    statistics <- compress$statistics
    by <- compress$by %||% character()
    moments <- compress$moments
    max_bytes <- compress$max_bytes
    max_groups <- getOption("xtx.remote_compress_max", the$compress_max)
    checkmate::assert_int(max_groups, lower = 1, upper = .Machine$integer.max)
    if (!is.null(max_bytes)) checkmate::assert_number(max_bytes, lower = 1, finite = TRUE)
    if (!is.null(statistics)) statistics <- match.fun(statistics)
    xtx_pattern_names(args)
    if (!is.character(by) || anyNA(by) || anyDuplicated(by) || !all(by %in% names(args)))
        stop("Supply unique column names from ... in by.")
    if (!is.null(moments) && (!is.character(moments) || length(moments) != 2L || anyNA(moments)))
        stop("Supply the value and weight names in moments.")
    known <- nrow(x)
    if (length(known) && is.finite(known))
        max_groups <- min(max_groups, max(0, known - 1))
    ptr <- .Call(C_xtx_c_patterns_new)
    on.exit(.Call(C_xtx_c_patterns_free, ptr))
    parts <- new.env(parent = emptyenv())
    n <- groups <- 0
    blocks <- 0L
    schema <- NULL
    reason <- NULL
    consume <- function(D, ...) {
        n <<- n + nrow(D)
        value <- if (is.null(FUN)) 0 else FUN(D, ...)
        if (!is.null(reason)) return(value)
        if (xtx_is_sub(D) || (inherits(D, "xtx_matrix") && xtx_is_comb(D))) {
            reason <<- "unsupported layout"
            return(value)
        }
        cols <- list(...)
        keys <- cols[by]
        sums <- if (is.null(statistics)) cols[!names(cols) %in% by] else statistics(...)
        xtx_pattern_names(sums)
        column <- function(v) {
            if (!(is.numeric(v) || is.logical(v)) || !is.null(dim(v)) ||
                length(v) != nrow(D) || any(!is.finite(v)))
                stop("Pattern keys and statistics must be finite vectors, one entry per row.")
            as.double(v)
        }
        keys <- lapply(keys, column)
        sums <- lapply(sums, column)
        indices <- NULL
        if (!is.null(moments)) {
            indices <- match(moments, names(sums)) - 1L
            if (anyNA(indices) || any(sums[[moments[2L]]] < 0))
                stop("Moments require a value and nonnegative weights in the statistics.")
        }
        dense <- is.matrix(D) || is.null(xtx_layout(D))
        if (dense) {
            setup <- NULL
            vars <- if (is.matrix(D)) D else D$dense
            storage.mode(vars) <- "double"
        } else {
            setup <- xtx_layout(D)
            vars <- xtx_vars(D)
        }
        shape <- list(dense = dense, sums = names(sums), levels = if (!dense) lapply(vars, levels),
                      contrasts = setup[c("contr1", "contr2", "schema", "columns")])
        if (is.null(schema)) schema <<- shape
        else if (!identical(schema, shape)) stop("Pattern columns changed between batches.")
        first <- .Call(C_xtx_c_patterns_add, ptr, if (dense) vars else D, keys, sums, max_groups, max_bytes, indices)
        if (is.null(first)) {
            reason <<- "limit exceeded"
            parts <<- NULL
        } else if (length(first)) {
            groups <<- groups + length(first)
            blocks <<- blocks + 1L
            part <- if (dense) vars[first, , drop = FALSE] else xtx_rows(D, first, FALSE)
            parts[[as.character(blocks)]] <- list(x = part, keys = lapply(keys, `[`, first))
        }
        value
    }
    answer <- xtx_reduce(x, consume, args, merge)
    out <- list(compressed = FALSE, reason = reason, rows = n,
                result = if (!is.null(FUN)) answer)
    if (!is.null(reason)) return(out)
    if (groups >= n) {
        out$reason <- "insufficient repetition"
        return(out)
    }
    total <- .Call(C_xtx_c_patterns_totals, ptr, length(schema$sums) + if (is.null(moments)) 0L else 2L)
    .Call(C_xtx_c_patterns_free, ptr)
    if (any(!is.finite(total))) {
        out$reason <- "non-finite sum"
        return(out)
    }
    pieces <- lapply(seq_len(blocks), function(i) parts[[as.character(i)]])
    out$compressed <- TRUE
    out$x <- xtx_pattern_design(lapply(pieces, `[[`, "x"))
    if (schema$dense && !is.matrix(x)) out$x <- design_matrix(out$x)
    if (!is.null(moments)) out$moments <- list(mean = total[, ncol(total)-1L], ss = total[, ncol(total)])
    out$counts <- total[, 1L]
    out$sums <- stats::setNames(lapply(seq_along(schema$sums), function(i) total[, i + 1L]), schema$sums)
    out$keys <- stats::setNames(lapply(by, function(k) {
        unlist(lapply(pieces, function(z) z$keys[[k]]), use.names = FALSE)
    }), by)
    out
}

xtx_pattern_names <- function(x) {
    if (!is.list(x) || is.data.frame(x) || (length(x) && (is.null(names(x)) ||
        anyNA(names(x)) || any(!nzchar(names(x))) || anyDuplicated(names(x)))))
        stop("Supply a list of uniquely named pattern columns.")
}

## Combine only the representative rows. Keep each prepared variable's
## type, contrasts and matrix attributes without expanding factor dummies.
xtx_pattern_design <- function(pieces) {
    x <- pieces[[1L]]
    if (length(pieces) == 1L) return(x)
    if (is.matrix(x)) return(do.call(rbind, pieces))
    x$n <- sum(vapply(pieces, nrow, 0L))
    x$alignment <- NULL # representatives from several input batches
    frames <- lapply(pieces, xtx_vars)
    vars <- lapply(seq_along(frames[[1L]]), function(j) {
        a <- attributes(frames[[1L]][[j]])
        v <- lapply(frames, function(frame) unclass(frame[[j]]))
        if (is.matrix(v[[1L]])) {
            z <- do.call(rbind, v)
            a$dim <- dim(z)
            if (!is.null(a$dimnames)) a$dimnames[1L] <- list(NULL)
        } else {
            z <- unlist(v, use.names = FALSE)
            a$names <- NULL
        }
        attributes(z) <- a
        z
    })
    att <- attributes(frames[[1L]])
    att$row.names <- seq_len(x$n)
    att$xtx_repeated <- NULL
    attributes(vars) <- att
    xtx_store_vars(x, vars)
}
