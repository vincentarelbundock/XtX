#' @rdname design_methods
#' @export
`[.xtx_matrix` <- function(x, i, j, ..., drop = FALSE) {
    n_index <- nargs() - as.integer(!missing(drop))
    if (n_index < 3L) {
        stop("Select rows with `x[i, ]` and columns with `x[, j]`.", call. = FALSE)
    }
    if (!missing(i)) {
        idx <- xtx_row_index(i, nrow(x))
        out <- xtx_rows(x, idx$rows, idx$dup)
        xtx_carry_groups(x, out, idx$rows)
        x <- out
    }
    if (missing(j)) {
        return(x)
    }
    xtx_sub(x, xtx_col_index(j, colnames(x), ncol(x)))
}

## Positive column indices from a matrix-style column subscript (numbers,
## logicals or names), as for a matrix.
xtx_col_index <- function(j, cn, p = length(cn)) {
    if (is.character(j)) {
        k <- match(j, cn)
        if (anyNA(k)) {
            stop(sprintf("No column %s in the design.", paste0("`", j[is.na(k)], "`", collapse = ", ")), call. = FALSE)
        }
        return(k)
    }
    if (is.logical(j)) {
        if (anyNA(j)) {
            stop("Column indices cannot be missing.", call. = FALSE)
        }
        if (length(j) > p) {
            stop("Column index out of bounds.", call. = FALSE)
        }
        return(which(rep_len(j, p)))
    }
    if (!is.numeric(j) || anyNA(j)) {
        stop("Columns are selected by numbers, logicals or names.", call. = FALSE)
    }
    j <- trunc(j)
    if (any(j < 0)) {
        if (any(j > 0)) {
            stop("Cannot mix positive and negative column indices.", call. = FALSE)
        }
        if (any(-j > p)) {
            stop("Column index out of bounds.", call. = FALSE)
        }
        return(setdiff(seq_len(p), -j))
    }
    j <- j[j != 0]
    if (any(j > p)) {
        stop("Column index out of bounds.", call. = FALSE)
    }
    as.integer(j)
}

## Cached groups of identical rows carry over to the selected rows: rows in
## one group still have the same bits in every input. Renumbered in order of
## first appearance, as xtx_dedup_groups() numbers them.
xtx_carry_groups <- function(x, out, rows) {
    g <- xtx_data_cache(x)$groups
    if (is.null(g)) {
        return(invisible(NULL))
    }
    out$cache$groups <- xtx_regroup(g$map[rows], length(g$first))
    invisible(NULL)
}

## Positive row indices from a matrix-style subscript, and whether a row
## repeats (so the selected row names need make.unique()).
xtx_row_index <- function(i, n) {
    if (is.logical(i)) {
        if (anyNA(i)) {
            stop("Row indices cannot be missing.", call. = FALSE)
        }
        if (length(i) != n) {
            stop(sprintf("A logical row index must have %d values (one per row).", n), call. = FALSE)
        }
        return(list(rows = which(i), dup = FALSE))
    }
    if (!is.numeric(i) || is.object(i)) {
        stop("Rows must be selected with integer or logical indices.", call. = FALSE)
    }
    if (anyNA(i)) {
        stop("Row indices cannot be missing.", call. = FALSE)
    }
    if (is.double(i) && (min(i, 0) <= -2^31 || max(i, 0) >= 2^31)) {
        stop("Row indices must be finite and within the integer range.", call. = FALSE)
    }
    i <- as.integer(i)
    if (!length(i)) {
        return(list(rows = i, dup = FALSE))
    }
    lo <- min(i)
    if (lo < 0L) {
        if (any(i > 0L)) {
            stop("Cannot mix positive and negative row indices.", call. = FALSE)
        }
        return(list(rows = seq_len(n)[i], dup = FALSE))
    }
    if (lo == 0L) {
        i <- i[i != 0L]
    }
    if (length(i) && max(i) > n) {
        stop("Row index out of bounds.", call. = FALSE)
    }
    unique <- if (length(i) <= n) .Call(C_xtx_int_unique, i) else FALSE
    list(rows = i, dup = if (is.na(unique)) anyDuplicated(i) > 0L else !unique)
}

## Rows `rows` (positive, within range) of a design or combination; `dup`:
## whether `rows` repeats an index.
xtx_rows <- function(x, rows, dup) {
    if (xtx_is_comb(x)) {
        pick <- function(s) {
            if (is.list(s)) lapply(s, pick) else if (length(s) > 1L) s[rows] else s
        }
        ## each design carries its own cached groups
        d1 <- xtx_rows(x$design, rows, dup)
        xtx_carry_groups(x$design, d1, rows)
        d2 <- NULL
        if (!is.null(x$design2) && .Call(C_xtx_same_storage, list(x$design), list(x$design2))) {
            d2 <- d1
        } else if (!is.null(x$design2)) {
            d2 <- xtx_rows(x$design2, rows, dup)
            ## Operands can overlap in only some of their source views.
            ## One gather gives each shared view the same order on both sides.
            shared <- match(xtx_row_alignment(x$design2)$view,
                            xtx_row_alignment(x$design)$view, nomatch = 0L)
            if (any(shared > 0L)) d2$alignment$view[shared > 0L] <- d1$alignment$view[shared]
            xtx_carry_groups(x$design2, d2, rows)
        }
        return(xtx_combine(d1, pick(x$scale), d2, pick(x$scale2), pick(x$outer)))
    }
    out <- x
    out$alignment <- xtx_row_selection(x)
    out$n <- length(rows)
    if (identical(x$path, "dense")) {
        X <- x$dense
        att <- attributes(X)
        att[["contrasts"]] <- x$contrasts
        Y <- X[rows, , drop = FALSE]
        for (nm in setdiff(names(att), c("dim", "dimnames"))) {
            attr(Y, nm) <- att[[nm]]
        }
        out["dense"] <- list(Y)
        out$cache <- new.env(parent = emptyenv())
        return(out)
    }
    vars <- xtx_vars(x)
    att <- attributes(vars)
    ## Different encodings can name the same private membership vector.
    ## Gather by buffer identity, retaining each slot and its own encoding.
    columns <- unclass(vars)
    restore <- NULL
    if (length(columns) > 1L && !is.null(xtx_frame_owner(x))) {
        ids <- .Call(C_xtx_slot_ids, columns)
        if (anyDuplicated(ids)) {
            keep <- unique(ids)
            restore <- match(ids, keep)
            columns <- columns[keep]
        }
    }
    new <- lapply(columns, xtx_var_rows, rows = rows)
    if (!is.null(restore)) new <- new[restore]
    rn <- xtx_row_names(vars)
    att[["row.names"]] <- if (is.integer(rn) && length(rn) == 2L && is.na(rn[1L])) unname(rows) else rn[rows]
    att[["xtx_repeated"]] <- if (dup) TRUE
    attributes(new) <- att
    xtx_store_vars(out, new)
}

## Rows of one prepared variable, keeping its attributes (factor levels,
## class and contrasts; the parameters of poly() and the like).
xtx_var_rows <- function(v, rows) {
    att <- attributes(v)
    if (length(att[["dim"]]) == 2L) {
        ## .subset() bypasses class methods and requires both indices.
        y <- .subset(v, rows, seq_len(att[["dim"]][[2L]]), drop = FALSE)
        dn <- att[["dimnames"]]
        if (!is.null(dn[[1L]])) {
            dn[[1L]] <- dn[[1L]][rows]
        }
        att$dim <- dim(y)
        att$dimnames <- dn
    } else {
        y <- .subset(v, rows)
        if (!is.null(att$names)) att$names <- att$names[rows]
    }
    attributes(y) <- att
    y
}

## The row names of the variables `vars` of a design, as `[.data.frame` gives
## them after a selection. Those of repeated rows (a bootstrap sample, marked
## `xtx_repeated`) are made unique here, when they are read: no product reads
## them, and make.unique() takes far longer than a product.
xtx_row_names <- function(vars) {
    rn <- .row_names_info(vars, 0L)
    if (isTRUE(attr(vars, "xtx_repeated"))) make.unique(as.character(rn)) else rn
}
