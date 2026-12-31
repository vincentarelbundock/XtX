## A power of a product can be finite even if powering the components
## first gives Inf * 0. Bound every partial product by the largest
## component magnitude or reciprocal, ignoring exact zeros. Use the core's
## scale bounds and fall back to powering the actual entries if in doubt.
xtx_power_safe <- function(a, exponent) {
    if (is.null(a) || inherits(a, "xtx_cmap")) return(TRUE)
    v <- abs(a)
    bounds <- range(1, v[v != 0])
    xtx_safe_scale(max(bounds[2L], 1 / bounds[1L])^exponent)
}

## Keep maps of indicator levels intact. Numeric variables and general
## contrast matrices carry the values of a term, multiplied row by row.
xtx_transform_entries <- function(x, f, power = 1) {
    if (xtx_is_remote(x)) return(f(xtx_design_columns(x)))
    D <- xtx_unsub(x)
    scale <- NULL
    if (xtx_is_comb(D)) {
        if (!is.null(D$design2)) return(f(xtx_design_columns(x)))
        scale <- D$scale
        D <- D$design
    }
    setup <- D$setup
    if (is.null(setup)) return(f(xtx_design_columns(x)))
    vars <- D$vars
    ## Transform only variables used by terms. Keep the response available
    ## unchanged to with(), and use double arithmetic even on integer data.
    active <- if (setup$nterms) setup$factors != 0L else matrix(FALSE, setup$nVar, 0L)
    numeric_vars <- which(rowSums(active) > 0L & setup$nlevs == 0L)
    for (i in numeric_vars) {
        a <- vars[[i]]
        storage.mode(a) <- "double"
        vars[[i]] <- a
    }
    depth <- max(0, colSums(active)) + !is.null(scale)
    if (power > 1 && depth > 1) {
        inputs <- c(as.list(vars)[numeric_vars], setup$contr1, setup$contr2, list(scale))
        if (!all(vapply(inputs, xtx_power_safe, NA, exponent = power * depth))) {
            return(f(xtx_design_columns(x)))
        }
    }
    for (i in numeric_vars) vars[[i]] <- f(vars[[i]])
    contrast <- function(m) if (is.null(m) || inherits(m, "xtx_cmap")) m else f(m)
    setup$contr1 <- lapply(setup$contr1, contrast)
    setup$contr2 <- lapply(setup$contr2, contrast)
    attr(setup, "xtx_shared") <- new.env(parent = emptyenv())
    out <- xtx_new_design(NULL, vars, D$contrasts, setup)
    if (!is.null(scale)) out <- out * f(scale)
    if (xtx_is_sub(x)) xtx_sub(out, xtx_sub_cols(x)) else out
}

## In a term of indicators and scalar numerics, each row has at most
## one active column. Its multiplier becomes a numeric slope on the same
## indicators. A non-finite matrix must use ordinary arithmetic, since
## even an inactive column can then produce NaN.
xtx_indicator_product <- function(D, M, matrix_first) {
    if (xtx_is_sub(D) || is.object(M) || !(is.numeric(M) || is.logical(M))) return(NULL)
    scale <- NULL
    if (xtx_is_comb(D)) {
        if (!is.null(D$design2) || !xtx_safe_scale(D$scale)) return(NULL)
        scale <- D$scale
        D <- D$design
    }
    s <- D$setup
    if (is.null(s) || !any(s$nlevs > 0L) || !s$nterms || any(!s$count) ||
        !xtx_struct_ok(D, sums = TRUE) || !xtx_all_finite(M)) return(NULL)
    vars <- D$vars
    f <- s$factors
    if (s$intercept) {
        f <- cbind(0L, f)
        s$count <- c(1L, s$count)
        s$assign <- s$assign + 1L
        s$nterms <- s$nterms + 1L
        s$intercept <- 0L
    }
    n <- nrow(D)
    slopes <- vector("list", s$nterms)
    off <- 0L
    for (j in seq_len(s$nterms)) {
        active <- 0L
        value <- 1
        stride <- 1L
        for (i in which(f[, j] != 0L)) {
            v <- vars[[i]]
            if (!s$nlevs[i]) {
                if (s$columns[i] != 1L) return(NULL)
                value <- value * as.double(v)
                f[i, j] <- 0L
            } else {
                map <- (if (f[i, j] == 1L) s$contr1 else s$contr2)[[i]]
                if (!inherits(map, "xtx_cmap")) return(NULL)
                ## The first factor varies fastest. The omitted level can
                ## read any finite slope since its whole row is zero.
                code <- as.integer(v) + as.integer(is.logical(v))
                active <- active + stride * pmax.int(0L, unclass(map)[code])
                stride <- stride * xtx_contr_ncol(map)
            }
        }
        if (!is.null(scale)) value <- value * scale
        slopes[[j]] <- value * M[seq_len(n) + as.double(n) * (off + active)]
        if (!xtx_all_finite(slopes[[j]])) return(NULL)
        off <- off + s$count[j]
    }
    ## The intercept has become a plain numeric term. Each other term
    ## keeps its factor codes and has one numeric component of its own.
    k <- s$nterms
    vars[s$nVar + seq_len(k)] <- slopes
    if (matrix_first && !is.null(dimnames(M))) {
        if (is.null(colnames(M))) return(NULL)
        s$xnames <- colnames(M)
        vars <- as.list(vars)
        attr(vars, "row.names") <- rownames(M)
    }
    s$factors <- rbind(f, diag(1L, k))
    storage.mode(s$factors) <- "integer"
    s$nVar <- s$nVar + k
    s$columns <- c(s$columns, rep.int(1L, k))
    s$nlevs <- c(s$nlevs, integer(k))
    s$contr1 <- c(s$contr1, vector("list", k))
    s$contr2 <- c(s$contr2, vector("list", k))
    attr(s, "xtx_shared") <- new.env(parent = emptyenv())
    out <- xtx_new_design(NULL, vars, D$contrasts, s)
    if (kernel_ok(out)) out
}

xtx_entrywise <- function(op, x, y) {
    a <- xtx_is_any_design(x)
    b <- xtx_is_any_design(y)
    if (a && op == "^" && is.numeric(y) && length(y) == 1L && is.finite(y) && y > 0 && y == floor(y)) {
        return(xtx_transform_entries(x, function(z) z^y, y))
    }
    if (op %in% c("*", "/") && a && b) {
        if (xtx_is_remote(x) != xtx_is_remote(y)) stop("Cannot mix remote and in-memory rows.")
        if (ncol(x) != ncol(y)) stop("Entrywise products between two designs require equal widths.")
    }
    if (op == "*" && a && b && identical(x, y)) return(xtx_transform_entries(x, function(z) z * z, 2))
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
    if (op == "*" && !(a && b) && is.matrix(other) && !xtx_is_remote(D)) {
        product <- xtx_indicator_product(D, other, matrix_first = !a)
        if (!is.null(product)) return(product)
        ## Keep only a block of the expanded design beside the output.
        if (!is.object(other) && (is.numeric(other) || is.logical(other)) && nrow(D) &&
            !xtx_is_sub(D) && !identical(D$path, "dense")) {
            step <- .Call(C_xtx_repair_rows, ncol(D))
            if (step < nrow(D)) {
                out <- matrix(0, nrow(D), ncol(D), dimnames = dimnames(x) %||% dimnames(y))
                for (first in seq.int(1L, nrow(D), by = step)) {
                    i <- first:min(nrow(D), first + step - 1L)
                    out[i, ] <- as.matrix(D[i, ]) * other[i, , drop = FALSE]
                }
                return(out)
            }
        }
    }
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
