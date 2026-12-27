#' Evaluate an additive objective or collect design products
#'
#' Each call to `FUN(eta, rows, order)` receives the linear predictors
#' for a tile, their one-based row numbers and the requested derivative
#' order. Return a named list with the scalar sum `value`, and, when
#' requested, vectors `gradient` and `hessian` of derivatives with respect
#' to each predictor. Compute row-local quantities only. Tile boundaries
#' may vary. R callbacks run serially. Native clients can supply a
#' thread-safe callback through the installed header `xtx_tiles.h`.
#'
#' Numeric designs and supported index-coded factors use native tiles.
#' Other layouts call the function once and use ordinary design products.
#' To process streamed inputs, call this function inside [design_reduce()]
#' with the batch's own response and weights.
#' @param x An in-memory design, numeric matrix or [design_prepare()].
#' @param beta A finite numeric coefficient vector. Omit both `beta` and
#'   `FUN` for direct products from supplied row data.
#' @param FUN A [row_kernel()] or a function of the predictor,
#'   row indices and derivative order. Native kernels bypass per-tile R
#'   calls and can use multiple workers for value, gradient and full Gram.
#'   Set `options(xtx.threads = n)` to control native parallelism.
#' @param rhs Without `beta` and `FUN`, a finite vector or matrix with one
#'   row per observation. Request `"transpose"` for the matrix of unweighted
#'   transpose products. Grouped scores use its first column.
#' @param weights Without an objective, finite weights for `"info"` (Gram)
#'   and `"diagonal"`. Defaults to unit weights. Signed weights are allowed.
#' @param offset Optional finite vector added to the linear predictor.
#' @param outputs Optional unique names from `value`, `gradient`, `info`,
#'   `eta`, `diagonal`, `curvature` (row second derivatives),
#'   `scores` and `quadratic`.
#'   The callback receives the highest
#'   derivative order needed and may omit unused fields. Scores require
#'   gradient, and diagonal, info or curvature require hessian.
#' @param by For scores, one nonmissing group per row. Scores are sums
#'   of design rows scaled by row derivatives, in first appearance order.
#' @param quadratic Optional finite numeric matrix V with one row and
#'   column per coefficient. If supplied, a custom function receives a
#'   fourth positional argument with the tile's values of
#'   \eqn{x_i^T V x_i}, excluding the offset. Request `"quadratic"` in
#'   `outputs` to retain them. A [row_kernel()] does not use these values
#'   and requires that output when V is supplied. Unsupported layouts
#'   use [quadratic_diagonal()] before the callback.
#' @return A list in the requested order. Without an objective, the default
#'   includes `transpose` for supplied right hand sides, `info` for supplied
#'   weights and `scores` for supplied groups. With an objective it includes
#'   `value`, `gradient` (the design
#'   transpose times the row derivatives), `info` (the Gram weighted
#'   by the second derivatives), with `eta` available on request.
#' @examples
#' x <- design_matrix(~ wt, mtcars)
#' design_eval(x, rhs = mtcars$mpg, outputs = c("transpose", "diagonal"))
#' design_eval(x, c(1, 2), function(eta, rows, order) {
#'     r <- eta - mtcars$mpg[rows]
#'     list(value = sum(r^2)/2, gradient = r, hessian = rep(1, length(r)))
#' })
#' # Adjust a score using the diagonal of the hat matrix.
#' V <- solve(crossprod(as.matrix(x)))
#' design_eval(x, c(1, 2), function(eta, rows, order, q) {
#'     list(gradient = (eta - mtcars$mpg[rows]) / (1 - q))
#' }, outputs = "gradient", quadratic = V)
#' @export
design_eval <- function(x, beta = NULL, FUN = NULL, outputs = NULL, offset = NULL,
                        by = NULL, quadratic = NULL, rhs = NULL, weights = NULL) {
    plan <- design_prepare(x)
    x <- plan$x
    products <- is.null(FUN)
    if (products) {
        if (!is.null(beta) || !is.null(offset) || !is.null(quadratic))
            stop("Supply FUN with beta, offset or quadratic.")
        choices <- c("transpose", "info", "diagonal", "scores")
        if (is.null(outputs)) outputs <- c(if (!is.null(rhs)) "transpose",
            if (!is.null(weights)) "info", if (!is.null(by)) "scores")
    } else {
        if (!is.null(rhs) || !is.null(weights)) stop("Use rhs and weights without an objective.")
        if (is.null(outputs)) outputs <- c("value", "gradient", "info")
        choices <- c("value", "gradient", "info", "eta", "diagonal", "curvature", "scores", "quadratic")
    }
    if (!is.character(outputs) || !length(outputs) || anyDuplicated(outputs) || !all(outputs %in% choices))
        stop("Invalid outputs. Choose unique names from ", paste(choices, collapse = ", "), ".")
    if (("scores" %in% outputs) != !is.null(by)) stop("Supply by exactly when requesting scores.")
    groups <- xtx_score_groups(by, nrow(x))
    if (products) return(xtx_products(plan, rhs, weights, outputs, groups))
    predictors <- "eta" %in% outputs
    full <- "info" %in% outputs
    diag_only <- "diagonal" %in% outputs && !full
    need_g <- any(c("gradient", "scores") %in% outputs)
    need_h <- full || diag_only || "curvature" %in% outputs
    order <- if (need_h) 2L else as.integer(need_g)
    FUN <- match.fun(FUN)
    beta <- xtx_vector_arg(beta, ncol(x))
    if (!is.null(offset)) offset <- xtx_vector_arg(offset, nrow(x))
    native <- inherits(FUN, "xtx_row_kernel")
    keep_q <- "quadratic" %in% outputs
    if (is.null(quadratic)) {
        if (keep_q) stop("Supply a matrix for quadratic.")
    } else {
        if (native && !keep_q) stop("Request the quadratic output with a native row kernel.")
        checkmate::assert_matrix(quadratic, mode = "numeric", nrows = ncol(x), ncols = ncol(x))
        if (!all(is.finite(quadratic))) stop("Supply a finite quadratic matrix.")
        if (!is.double(quadratic)) storage.mode(quadratic) <- "double"
    }
    tile <- function(eta, first, q) {
        n <- length(eta)
        rows <- seq.int(from = first, length.out = n)
        z <- if (is.null(q)) FUN(eta, rows, order) else FUN(eta, rows, order, q)
        if (!is.list(z)) stop("Return a named list of tile statistics.")
        list(if ("value" %in% outputs) xtx_vector_arg(z[["value"]], 1L) else 0,
             if (need_g) xtx_vector_arg(z[["gradient"]], n) else if (full) numeric(n),
             if (need_h) xtx_vector_arg(z[["hessian"]], n))
    }
    tile_order <- if (full) 2L else as.integer(need_g)
    if (native) {
        spec <- environment(FUN)$spec
        if (length(spec[[2L]]) != nrow(x)) stop("Expected one response per design row.")
        invalid <- function() stop(errorCondition("Nonfinite row loss", class = "xtx_invalid_trial"))
        ans <- .Call(C_xtx_row_tiles, plan, beta, offset, tile_order, predictors, spec,
                     diag_only, "curvature" %in% outputs, groups$code, groups$n, design_threads(), quadratic)
        if (!is.null(ans) && !is.finite(ans$value)) invalid()
    } else {
        ans <- .Call(C_xtx_eval_r, x, beta, offset, tile_order, predictors, tile,
                     diag_only, "curvature" %in% outputs, groups$code, groups$n, quadratic, keep_q)
    }
    if (is.null(ans)) {
        eta <- as.vector(x %*% beta)
        if (!is.null(offset)) eta <- eta + offset
        q <- if (!is.null(quadratic)) quadratic_diagonal(x, quadratic)
        if (native) {
            if (any(!is.finite(eta))) invalid()
            z <- FUN(eta)
            if (!is.finite(z$value)) invalid()
        } else z <- tile(eta, 1L, q)
        ans <- list(value = z[[1L]])
        if ("gradient" %in% outputs) ans$gradient <- as.vector(crossprod(x, z[[2L]]))
        if (full) ans$info <- if (is.matrix(x)) crossprod(x, z[[3L]] * x) else
            crossprod(x, weights = z[[3L]])
        if (diag_only) ans$diagonal <- gram_diagonal(x, z[[3L]])
        if ("curvature" %in% outputs) ans$curvature <- z[[3L]]
        if (!is.null(by)) ans$scores <- xtx_score_sum(x, z[[2L]], groups)
        if (predictors) ans$eta <- eta
        if (keep_q) ans$quadratic <- q
    }
    if (full && "diagonal" %in% outputs) ans$diagonal <- diag(ans$info)
    xtx_label_products(ans[outputs], x, groups)
}
