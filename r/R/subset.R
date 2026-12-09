#' Select rows and columns of a design matrix
#'
#' `x[i, ]` keeps the rows `i` of a design matrix, without forming the dense
#' matrix: the factor codes and numeric variables of the selected rows are
#' copied, and every product and summary works on the result as on any
#' other design. For a design built by applying a plan to `newdata`,
#' `design_matrix(plan, newdata)[i, ]` is identical to
#' `design_matrix(plan, newdata[i, ])`, row names included, in the strict
#' sense described in [design_matrix()]. Scaled rows and combinations of two
#' designs keep their scales for the selected rows.
#'
#' `x[, j]` gives the columns `j` of the model matrix, as `as.matrix(x)[, j]`
#' would, without forming the other columns: in memory a numeric matrix (the
#' selected columns are filled directly), for a remote design (see
#' [design_remote]) a column with one SQL expression per selected column, the
#' expression of that column's own term (see [with.xtx_matrix()] for
#' columns). `x[i, j]` selects the rows, then the columns.
#'
#' `i` can be positive integers (repeats allowed), negative integers or a
#' logical vector, as for a matrix; missing values are not allowed. Rows of
#' a remote design have no order: they are selected by a logical remote
#' column or a `DBI::SQL()` predicate. `j` can be positive or negative
#' integers, a logical vector or column names.
#'
#' @param x A design: a `design_matrix` or a remote design.
#' @param i Rows to keep.
#' @param j Columns to extract.
#' @param ... Not used.
#' @param drop Ignored: `x[i, ]` is always a design, `x[, j]` always a
#'   matrix (in memory) or a column (remotely), even for one column.
#' @return `x[i, ]`: a design with the selected rows (a remote design for a
#'   remote design). `x[, j]` and `x[i, j]`: a numeric matrix in memory, a
#'   column remotely.
#' @examples
#' d <- data.frame(x = rnorm(6), f = gl(3, 2))
#' D <- design_matrix(~ x * f, d)
#' as.matrix(D[c(2, 5), ])
#' D[, c("x", "f2")]
#' D[1:2, 2]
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
    if (missing(j)) return(x)
    design_columns(x, xtx_col_index(j, colnames(x)))
}

## Positive column indices from a matrix-style column subscript (numbers,
## logicals or names), as for a matrix.
xtx_col_index <- function(j, cn) {
    p <- length(cn)
    if (is.character(j)) {
        k <- match(j, cn)
        if (anyNA(k)) stop(sprintf("No column %s in the design.", paste0("`", j[is.na(k)], "`", collapse = ", ")),
                           call. = FALSE)
        return(k)
    }
    if (is.logical(j)) {
        if (anyNA(j)) stop("Column indices cannot be missing.", call. = FALSE)
        if (length(j) > p) stop("Column index out of bounds.", call. = FALSE)
        return(which(rep_len(j, p)))
    }
    if (!is.numeric(j) || anyNA(j)) stop("Columns are selected by numbers, logicals or names.", call. = FALSE)
    j <- trunc(j)
    if (any(j < 0)) {
        if (any(j > 0)) stop("Cannot mix positive and negative column indices.", call. = FALSE)
        if (any(-j > p)) stop("Column index out of bounds.", call. = FALSE)
        return(setdiff(seq_len(p), -j))
    }
    j <- j[j != 0]
    if (any(j > p)) stop("Column index out of bounds.", call. = FALSE)
    as.integer(j)
}

## Cached groups of identical rows carry over to the selected rows: rows in
## one group still have the same bits in every input. Renumbered in order of
## first appearance, as xtx_dedup_groups() numbers them. A failed search
## (FALSE) is not carried over, since the subset may have fewer distinct rows.
xtx_carry_groups <- function(x, out, rows) {
    g <- if (is.environment(x$cache)) x$cache$groups else NULL
    if (!is.list(g)) return(invisible(NULL))
    m <- g$map[rows]
    map <- match(m, unique(m))
    first <- match(seq_len(max(0L, map)), map)
    out$cache$groups <- list(map = map, first = first)
    invisible(NULL)
}

## Positive row indices from a matrix-style subscript, and whether a row
## repeats (so the selected row names need make.unique()).
xtx_row_index <- function(i, n) {
    if (is.logical(i)) {
        if (anyNA(i)) stop("Row indices cannot be missing.", call. = FALSE)
        if (length(i) != n) {
            stop(sprintf("A logical row index must have %d values (one per row).", n), call. = FALSE)
        }
        return(list(rows = which(i), dup = FALSE))
    }
    if (!is.numeric(i) || is.object(i)) {
        stop("Rows must be selected with integer or logical indices.", call. = FALSE)
    }
    if (anyNA(i)) stop("Row indices cannot be missing.", call. = FALSE)
    i <- as.integer(i)
    if (!length(i)) return(list(rows = i, dup = FALSE))
    lo <- min(i)
    if (lo < 0L) {
        if (any(i > 0L)) stop("Cannot mix positive and negative row indices.", call. = FALSE)
        return(list(rows = seq_len(n)[i], dup = FALSE))
    }
    if (lo == 0L) i <- i[i != 0L]
    if (length(i) && max(i) > n) stop("Row index out of bounds.", call. = FALSE)
    list(rows = i, dup = length(i) > n || anyDuplicated(i) > 0L)
}

## Rows `rows` (positive, within range) of a design or combination; `dup`:
## whether `rows` repeats an index.
xtx_rows <- function(x, rows, dup) {
    if (xtx_is_comb(x)) {
        pick <- function(s) if (length(s) > 1L) s[rows] else s
        ## each design carries its own cached groups
        d1 <- xtx_rows(x$design, rows, dup)
        xtx_carry_groups(x$design, d1, rows)
        d2 <- NULL
        if (!is.null(x$design2)) {
            d2 <- xtx_rows(x$design2, rows, dup)
            xtx_carry_groups(x$design2, d2, rows)
        }
        return(xtx_combine(d1, pick(x$scale), d2, pick(x$scale2)))
    }
    out <- x
    out$cache <- new.env(parent = emptyenv())
    out$n <- length(rows)
    if (identical(x$path, "dense")) {
        X <- x$dense
        att <- attributes(X)
        Y <- X[rows, , drop = FALSE]
        for (nm in setdiff(names(att), c("dim", "dimnames"))) attr(Y, nm) <- att[[nm]]
        out["dense"] <- list(Y)
        return(out)
    }
    vars <- x$vars
    att <- attributes(vars)
    new <- lapply(vars, xtx_var_rows, rows = rows)
    att[["row.names"]] <- xtx_row_names(.row_names_info(vars, 0L), rows, dup)
    attributes(new) <- att
    out$vars <- new
    out
}

## Rows of one prepared variable, keeping its attributes (factor levels,
## class and contrasts; the parameters of poly() and the like).
xtx_var_rows <- function(v, rows) {
    att <- attributes(v)
    if (is.matrix(v)) {
        y <- unclass(v)[rows, , drop = FALSE]
        dn <- dimnames(v)
        if (!is.null(dn[[1L]])) dn[[1L]] <- dn[[1L]][rows]
        att$dim <- dim(y)
        att$dimnames <- dn
    } else {
        y <- .subset(v, rows)
        if (!is.null(att$names)) att$names <- att$names[rows]
    }
    attributes(y) <- att
    y
}

## Row names of the selected rows, as `[.data.frame` gives them.
xtx_row_names <- function(rn, rows, dup) {
    new <- if (is.integer(rn) && length(rn) == 2L && is.na(rn[1L])) unname(rows) else rn[rows]
    if (dup) new <- make.unique(as.character(new))
    new
}
