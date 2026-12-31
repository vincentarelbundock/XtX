## Keep maps of indicator levels intact. Numeric variables and general
## contrast matrices carry the values of a term, multiplied row by row.
xtx_transform_entries <- function(x, f) {
    if (xtx_is_remote(x)) return(f(xtx_design_columns(x)))
    if (xtx_is_sub(x)) return(xtx_transform_entries(xtx_sub_of(x), f)[, xtx_sub_cols(x), drop = FALSE])
    if (xtx_is_comb(x)) {
        if (!is.null(x$design2)) return(f(xtx_design_columns(x)))
        return(xtx_transform_entries(x$design, f) * f(x$scale))
    }
    if (is.null(x$setup)) return(f(xtx_design_columns(x)))
    setup <- x$setup
    vars <- x$vars
    for (i in seq_along(vars)) {
        if (is.numeric(vars[[i]]) && !is.factor(vars[[i]])) vars[[i]] <- f(vars[[i]])
    }
    contrast <- function(m) if (is.null(m) || inherits(m, "xtx_cmap")) m else f(m)
    setup$contr1 <- lapply(setup$contr1, contrast)
    setup$contr2 <- lapply(setup$contr2, contrast)
    attr(setup, "xtx_shared") <- new.env(parent = emptyenv())
    xtx_new_design(NULL, vars, x$contrasts, setup)
}

xtx_entrywise <- function(op, x, y) {
    a <- xtx_is_any_design(x)
    b <- xtx_is_any_design(y)
    if (a && op == "^" && is.numeric(y) && length(y) == 1L && is.finite(y) && y > 0 && y == floor(y)) {
        return(xtx_transform_entries(x, function(z) z^y))
    }
    if (op %in% c("*", "/") && a && b) {
        if (xtx_is_remote(x) != xtx_is_remote(y)) stop("Cannot mix remote and in-memory rows.")
        if (ncol(x) != ncol(y)) stop("Entrywise products between two designs require equal widths.")
    }
    if (op == "*" && a && b && identical(x, y)) return(xtx_transform_entries(x, function(z) z * z))
    other <- if (a) y else x
    D <- if (a) x else y
    if (op %in% c("+", "-", "*", "/") && xtx_is_remote(D) && is.matrix(other) && is.numeric(other) &&
        ncol(other) == ncol(D) && nrow(other) > 0L && nrow(other) == nrow(D) &&
        all(vapply(seq_len(ncol(other)), function(j) identical(other[, j], rep(other[1L, j], nrow(other))), NA))) {
        if (a || op %in% c("+", "*")) return(design_sweep(D, other[1L, ], op))
    }
    if (op %in% c("+", "-") && !(is.numeric(other) && length(other) == 1L)) return(NULL)
    if (op %in% c("*", "/") && !(a && b)) {
        if (xtx_is_column(other)) {
            if (xtx_ncols(other) == 1L) return(NULL)
            if (xtx_ncols(other) != ncol(D)) stop("A row scale needs one column or a matrix matching the design.")
        } else if (!is.matrix(other) || ncol(other) == 1L || !identical(dim(other), dim(D))) return(NULL)
    }
    if (!op %in% c("+", "-", "*", "/", "^", ">", ">=", "<", "<=", "==", "!=")) return(NULL)
    fun <- get(op, baseenv())
    fun(if (a) xtx_design_columns(x) else x, if (b) xtx_design_columns(y) else y)
}

#' @export
Math.xtx_matrix <- function(x, ...) {
    if (.Generic == "abs") return(xtx_transform_entries(x, abs))
    get(.Generic, baseenv())(xtx_design_columns(x), ...)
}

#' @export
Math.xtx_remote <- Math.xtx_matrix
#' @export
Math.xtx_sub <- Math.xtx_matrix
