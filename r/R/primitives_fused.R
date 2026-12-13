## Fused primitives: each computes, from columns, several sums in one call.
## In memory, on plain double vectors (no attributes), one pass in C
## (src/fused.c, whose arithmetic is that of the R code below, to the last
## bit); otherwise (other vectors in memory, remote columns) the operations
## of primitives.R, which build SQL remotely. The fused primitives of the
## fits themselves (residual sums, the working weights of IRLS, deviances)
## are in xtx.fit (its R/kernels.R).

## a plain double vector: the kernels read it directly, without coercion
xtx_plain <- function(x) is.double(x) && is.null(attributes(x))

#' Gram of the augmented design `[X z]`
#'
#' `augmented_gram()` computes the blocks of the Gram of the augmented
#' design `[X z]`, the weighted moments of a least squares problem:
#' `X'WX`, `X'Wz` and `z'Wz`, and the total sum of squares of `z` around
#' its weighted mean (computed in a separate pass around that mean,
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
#'   [design_methods]), the name of a column of the remote data, or a
#'   `DBI::SQL()` expression over them.
#' @param weights Weights, in the same form as `z`, or `NULL`.
#' @param centered Compute the total sum of squares around the mean
#'   (`FALSE`: the moments only, for a remote design).
#' @return A list with `xtx` (`X'WX`), `xty` (`X'Wz`, one column), `yty`
#'   (`z'Wz`) and `tss`.
#' @examples
#' d <- data.frame(y = rnorm(50), x = rnorm(50), f = gl(5, 10))
#' D <- design_matrix(y ~ x + f, d)
#' m <- augmented_gram(D, with(D, y))
#' all.equal(unname(solve(m$xtx, m$xty)[, 1]), unname(coef(lm(y ~ x + f, d))))
#' @export
augmented_gram <- function(x, z, weights = NULL, centered = TRUE) {
    if (xtx_is_sub(x)) {
        cols <- xtx_sub_cols(x)
        mo <- augmented_gram(xtx_sub_of(x), z, weights, centered)
        mo$xtx <- mo$xtx[cols, cols, drop = FALSE]
        mo$xty <- if (is.matrix(mo$xty)) mo$xty[cols, , drop = FALSE] else mo$xty[cols]
        return(mo)
    }
    n <- xtx_nrows(x)
    if (inherits(x, "xtx_remote")) {
        ## names of columns, or DBI::SQL() expressions, as crossprod() takes them (xtx#1ct6)
        if (is.character(z)) {
            checkmate::assert_string(z, .var.name = "z")
        }
        if (is.character(weights)) {
            checkmate::assert_string(weights, .var.name = "weights")
        }
        if (is.character(z) || inherits(z, "SQL")) {
            z <- design_column(x, z)
        }
        if (is.character(weights) || inherits(weights, "SQL")) weights <- design_column(x, weights)
    } else if (is.character(z) || is.character(weights)) {
        stop("In memory, `z` and `weights` are numeric vectors (column names are for remote designs).", call. = FALSE)
    }
    if (
        inherits(x, "xtx_remote") &&
            is.null(x$scale) &&
            xtx_is_column(z) &&
            (is.null(weights) || xtx_is_column(weights))
    ) {
        x <- xtx_design_with(x, list(z, weights))
        y <- xtx_remote_cols(x, z, "response")
        weight <- if (!is.null(weights)) xtx_remote_cols(y$D, weights, "weights")$sql
        mo <- xtx_sql_moments(y$D, y$sql, weight, sum_y = centered)
        if (!centered) {
            return(mo)
        }
        zbar <- mo$sumy / mo$sumw
        ## (a missing mean, as a zero total weight or a missing response
        ## makes it, is the sum of squares; an infinite one, as an infinite
        ## response or an overflowed sum makes it, goes through the
        ## deviations, Inf or NaN as in memory)
        if (is.na(zbar)) {
            mo$tss <- zbar
        } else {
            mo$tss <- xtx_colsum(if (is.null(weights)) (z - zbar)^2 else xtx_weighted_sq(weights, z, zbar))
        }
        return(mo)
    }
    ## integer (logical) z and weights as doubles: their products could overflow,
    ## and plain doubles take the fused kernel (classed vectors dispatch)
    if ((is.integer(z) || is.logical(z)) && !is.object(z)) {
        storage.mode(z) <- "double"
    }
    if ((is.integer(weights) || is.logical(weights)) && !is.object(weights)) {
        storage.mode(weights) <- "double"
    }
    sm <- xtx_c_moments(z, weights, n)
    g <- xtx_gram_xty(x, z, weights)
    list(xtx = g$xtx, xty = g$xty, yty = sm[1L], tss = sm[4L])
}

## w (z - zbar)^2 per row, as the second pass of the core's moments
## computes it (xtx_core_moments()): 0 for a finite z (and zbar) of zero
## weight (d = z - zbar or d^2 may overflow, and 0 * Inf is NaN), 4 (w h) h
## with h = z/2 - zbar/2 where d overflows, (w d) d where d^2 overflows or
## underflows, w d^2 otherwise; remotely, the same in SQL.
xtx_weighted_sq <- function(w, z, zbar) {
    if (xtx_is_column(w) || xtx_is_column(z)) {
        a <- sprintf("CAST(%s AS DOUBLE)", xtx_column_operand(z))
        b <- sprintf("CAST(%s AS DOUBLE)", xtx_column_operand(w))
        m <- xtx_sql_double(zbar)
        d <- sprintf("(%s - %s)", a, m)
        return(xtx_column(
            xtx_column_frame(w, z),
            sprintf(
                paste(
                    "CASE WHEN %2$s = 0 AND isfinite(%1$s) AND isfinite(%3$s) THEN CAST(0 AS DOUBLE)",
                    "WHEN isfinite(%1$s) AND isfinite(%3$s) AND isinf(%4$s)",
                    "THEN ((%2$s * (%1$s * 0.5e0 - %3$s * 0.5e0)) * (%1$s * 0.5e0 - %3$s * 0.5e0)) * 4e0",
                    "WHEN isfinite(%4$s) AND %4$s <> 0 AND (isinf(%4$s * %4$s) OR %4$s * %4$s < %5$s)",
                    "THEN (%2$s * %4$s) * %4$s ELSE %2$s * (%4$s * %4$s) END"
                ),
                a,
                b,
                m,
                d,
                xtx_sql_double(.Machine$double.xmin)
            )
        ))
    }
    w <- rep_len(w, length(z))
    d <- z - zbar
    d2 <- d * d
    out <- w * d2
    fin <- is.finite(z) & is.finite(zbar)
    over <- which(fin & is.infinite(d))
    h <- z[over] * 0.5 - zbar * 0.5
    out[over] <- ((w[over] * h) * h) * 4
    redo <- which(is.finite(d) & d != 0 & (is.infinite(d2) | d2 < .Machine$double.xmin))
    out[redo] <- (w[redo] * d[redo]) * d[redo]
    out[which(w == 0 & fin)] <- 0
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
    sm <- xtx_c_sums(wz * z, w %||% 0, wz)
    zbar <- sm[3L] / (if (is.null(w)) n else sm[2L])
    ## (remotely, as in augmented_gram())
    if (is.na(zbar) && xtx_is_column(z)) {
        return(unname(c(sm, zbar)))
    }
    unname(c(sm, xtx_colsum(if (is.null(w)) (z - zbar)^2 else xtx_weighted_sq(w, z, zbar))))
}
