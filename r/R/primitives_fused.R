## Fused primitives: each computes, from columns, several sums in one call.
## In memory, on plain double vectors (no attributes), one pass in C
## (src/fused.c, whose arithmetic is that of the R code below, to the last
## bit); otherwise (other vectors in memory, remote columns) the operations
## of primitives.R, which build SQL remotely. The fused primitives of the
## fits themselves (residual sums, the working weights of IRLS, deviances)
## are in xtx.fit (its R/kernels.R).

## a plain double vector: the kernels read it directly, without coercion
xtx_plain <- function(x) is.double(x) && is.null(attributes(x))

#' Moments of a design and a response
#'
#' `design_moments()` computes the weighted moments of a least squares
#' problem, `X'WX`, `X'Wz` and `z'Wz`, and the total sum of squares of `z`
#' around its weighted mean (computed in a separate pass around that mean,
#' which keeps its accuracy when the mean is large next to the variation).
#' In memory these are one cross-product of `[X z]` (`X'WX` and `X'Wz` in
#' one pass over the rows, when the structured kernels apply; otherwise two
#' products with the design) and one pass over `z`; for
#' a remote design, one scan for the moments and one for the total sum of
#' squares.
#'
#' @param x A design: a `design_matrix` or a remote design, unscaled.
#' @param z The response: in memory a numeric vector with one value per row
#'   of `x`; for a remote design a column of `x`, such as `with(x, y)` (see
#'   [design_methods]).
#' @param w Weights, in the same form as `z`, or `NULL`.
#' @param n The number of rows (default: those of `x`).
#' @param centered Compute the total sum of squares around the mean
#'   (`FALSE`: the moments only, for a remote design).
#' @return A list with `xtx` (`X'WX`), `xty` (`X'Wz`, one column), `yty`
#'   (`z'Wz`) and `tss`.
#' @examples
#' d <- data.frame(y = rnorm(50), x = rnorm(50), f = gl(5, 10))
#' D <- design_matrix(y ~ x + f, d)
#' m <- design_moments(D, with(D, y))
#' all.equal(unname(solve(m$xtx, m$xty)[, 1]), unname(coef(lm(y ~ x + f, d))))
#' @export
design_moments <- function(x, z, w = NULL, n = NULL, centered = TRUE) {
    if (xtx_is_sub(x)) {
        cols <- xtx_sub_cols(x)
        mo <- design_moments(xtx_sub_of(x), z, w, n, centered)
        mo$xtx <- mo$xtx[cols, cols, drop = FALSE]
        mo$xty <- if (is.matrix(mo$xty)) mo$xty[cols, , drop = FALSE] else mo$xty[cols]
        return(mo)
    }
    if (is.null(n)) n <- xtx_nrows(x)
    if (inherits(x, "xtx_remote") && is.null(x$scale) && xtx_is_column(z) &&
        (is.null(w) || xtx_is_column(w))) {
        x <- xtx_design_with(x, list(z, w))
        y <- xtx_remote_cols(x, z, "response")
        weight <- if (!is.null(w)) xtx_remote_cols(y$D, w, "weights")$sql
        mo <- xtx_sql_moments(y$D, y$sql, weight, sum_y = centered)
        if (!centered) return(mo)
        zbar <- mo$sumy / mo$sumw
        ## (a missing mean, as a zero total weight makes it, is the sum of
        ## squares: xtx_colsum() would read a NaN sum as 0)
        if (is.na(zbar)) mo$tss <- zbar
        else mo$tss <- xtx_colsum(if (is.null(w)) (z - zbar)^2 else xtx_weighted_sq(w, z - zbar))
        return(mo)
    }
    ## integer (logical) z and w as doubles: their products could overflow,
    ## and plain doubles take the fused kernel (classed vectors dispatch)
    if ((is.integer(z) || is.logical(z)) && !is.object(z)) storage.mode(z) <- "double"
    if ((is.integer(w) || is.logical(w)) && !is.object(w)) storage.mode(w) <- "double"
    sm <- xtx_c_moments(z, w, n)
    g <- xtx_gram_xty(x, z, w)
    list(xtx = g$xtx, xty = g$xty, yty = sm[1L], tss = sm[4L])
}

## w d^2 per row, as the second pass of the core's moments computes it
## (xtx_core_moments()): 0 for a finite deviation of zero weight (d^2 may
## overflow, and 0 * Inf is NaN), (w d) d where d^2 overflows or
## underflows, w d^2 otherwise; remotely, the same in SQL.
xtx_weighted_sq <- function(w, d) {
    if (xtx_is_column(w) || xtx_is_column(d)) {
        a <- sprintf("CAST(%s AS DOUBLE)", xtx_column_operand(d))
        b <- sprintf("CAST(%s AS DOUBLE)", xtx_column_operand(w))
        return(xtx_column(xtx_column_frame(w, d), sprintf(paste(
            "CASE WHEN %2$s = 0 AND isfinite(%1$s) THEN CAST(0 AS DOUBLE)",
            "WHEN isfinite(%1$s) AND %1$s <> 0 AND (isinf(%1$s * %1$s) OR %1$s * %1$s < %3$s)",
            "THEN (%2$s * %1$s) * %1$s ELSE %2$s * (%1$s * %1$s) END"), a, b, xtx_sql_double(.Machine$double.xmin))))
    }
    w <- rep_len(w, length(d))
    d2 <- d * d
    out <- w * d2
    fin <- is.finite(d) & d != 0
    redo <- which(fin & (is.infinite(d2) | d2 < .Machine$double.xmin))
    out[redo] <- (w[redo] * d[redo]) * d[redo]
    out[which(w == 0 & is.finite(d))] <- 0
    out
}

## The moments of the response z of a fit with fixed effects, weights w
## (NULL for none), n rows: c(sum(w z z), sum(w), sum(w z), sum(w (z -
## zbar)^2)), zbar = sum(w z) / sum(w), without weights w = 1 (and then
## sum(w) is given as 0, zbar = sum(z) / n).
xtx_c_moments <- function(z, w, n) {
    if (xtx_plain(z) && (is.null(w) || xtx_plain(w))) {
        ## (the kernel checks the lengths: one weight per row)
        return(.Call(C_xtx_fe_moments, z, w))
    }
    wz <- if (is.null(w)) z else w * z
    sm <- xtx_c_sums(wz * z, if (is.null(w)) 0 else w, wz)
    zbar <- sm[3L] / (if (is.null(w)) n else sm[2L])
    ## (remotely, as in design_moments())
    if (is.na(zbar) && xtx_is_column(z)) return(unname(c(sm, zbar)))
    unname(c(sm, xtx_colsum(if (is.null(w)) (z - zbar)^2 else xtx_weighted_sq(w, z - zbar))))
}
