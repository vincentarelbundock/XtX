#' Bind a native row loss to a response and weights
#'
#' Use the same kernel for standalone row derivatives and fused
#' [design_products()] reductions. The response and weights are validated
#' once and retained in the returned function. Bind one kernel per
#' batch if evaluating streamed data.
#'
#' Gaussian uses half squared error. Logit and Poisson use the negative
#' log likelihood up to terms independent of the predictor. Huber uses
#' half squared error within the cutoff and linear tails, with zero
#' curvature at and beyond the cutoff. Zero weights skip the row before
#' evaluating the loss. For extreme predictors the standalone value can
#' overflow. A nonfinite native loss in [design_products()] signals an error
#' of class `xtx_invalid_trial` so optimizers can shorten the step.
#' @param kind One of `"gaussian"`, `"logit"`, `"poisson"`, `"huber"`, or
#'   the corresponding [stats::gaussian()] (identity), [stats::binomial()]
#'   (logit) or [stats::poisson()] (log) family object or constructor.
#' @param y Finite response vector. Use values in `[0, 1]` for logit
#'   (including logical outcomes), and nonnegative values for Poisson.
#'   For grouped binomials supply proportions and include the trial
#'   counts in the weights.
#' @param weights Optional finite, nonnegative prior weights, one per row.
#' @param ... Reserved for additional kernel parameters. Must be empty.
#' @param delta Positive finite Huber cutoff.
#' @return A function `K(eta)` accepting one finite linear predictor per
#'   response and returning `value` (the weighted sum), `gradient` and
#'   `hessian` (weighted vectors of first and second derivatives with
#'   respect to the predictors). Passed to [design_products()], the kernel
#'   computes coefficient-space derivatives directly in native tiles.
#' @examples
#' X <- design_matrix(~ wt, mtcars)
#' K <- row_kernel(binomial(), mtcars$am)
#' K(numeric(nrow(X)))$value
#' design_products(design_prepare(X), c(0, 0), K,
#'                 outputs = c("value", "gradient", "diag_hessian"))
#' @export
row_kernel <- function(kind, y, weights = NULL, ..., delta = 1) {
    if (...length()) stop("Unexpected row kernel parameters.")
    if (is.function(kind)) kind <- kind()
    if (inherits(kind, "family")) {
        kind <- switch(paste(kind$family, kind$link),
                       "gaussian identity" = "gaussian",
                       "binomial logit" = "logit",
                       "poisson log" = "poisson",
                       stop("Unsupported family or link for a row kernel."))
    }
    kinds <- c("gaussian", "logit", "poisson", "huber")
    checkmate::assert_choice(kind, kinds)
    if (!missing(delta) && kind != "huber") stop("delta is only available for Huber loss.")
    checkmate::assert_number(delta, finite = TRUE)
    if (delta <= 0) stop("delta must be positive.")
    if (is.logical(y) && is.null(dim(y))) y <- as.double(y)
    n <- length(y)
    y <- xtx_vector_arg(y, n)
    if (kind == "logit" && any(y < 0 | y > 1)) stop("Logit responses must be in [0, 1].")
    if (kind == "poisson" && any(y < 0)) stop("Poisson responses must be nonnegative.")
    w <- if (!is.null(weights)) xtx_vector_arg(weights, n)
    if (any(w < 0)) stop("Supply nonnegative weights.")
    xtx_bound_kernel(list(match(kind, kinds), y, w, delta))
}

## Keep only the bound values in the closure, including after serialization.
xtx_bound_kernel <- function(spec) {
    force(spec)
    K <- function(eta) .Call(C_xtx_row_eval, spec, xtx_vector_arg(eta, length(spec[[2L]])))
    class(K) <- c("xtx_row_kernel", "function")
    K
}
