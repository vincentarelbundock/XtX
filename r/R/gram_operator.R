#' Multiply a weighted Gram matrix or prepare it for repeated use
#'
#' The operator represents X'WX plus a diagonal penalty. No dense Gram
#' is constructed. For a single product use `gram_operator(X, w)$mult(v)`.
#' With a raw design and no `rhs`, products use the row kernel directly.
#' Requesting the diagonal, preconditioner or layout
#' information builds the full state once. Later products reuse that state.
#' Supplying `rhs` builds the state immediately. Reusing the design
#' across calls reuses its layout, even when weights change.
#' The operator captures its design, weights and penalty at construction.
#' It copies the numerical inputs and can reuse the design's layout.
#'
#' For treatment-coded factors with an intercept and main
#' effects, the plan groups observations by their factor levels. Each
#' numeric term needs a main effect. Numeric predictors, products and
#' matrix-valued terms such as polynomial or spline bases can vary by
#' group or be shared. Rebuild the operator when weights change. The
#' prepared plan reuses the row map and basis across weight updates.
#' For a pairwise Gram the plan also caches the sparse pattern and the
#' group map for each pair, using the smaller of one integer per possible
#' pair of levels and one per row. Only weighted sums are recomputed.
#' Earlier operators retain their own numerical values.
#'
#' With q basis columns including the intercept and m observed groups,
#' the operator stores m weighted q by q moment matrices. Subsequent
#' products use these matrices and the term map without reading rows.
#' The planner bounds the number of cells by comparing coefficient and
#' moment visits per product with the work of reading the original rows.
#' For additive designs it also considers a sparse triangle of pairwise
#' crossproducts. When both representations fit, pairs must save at least
#' one row pass in estimated work and fit within the cell storage budget.
#' Otherwise products use the original rows. Set `cells = FALSE` to disable cross-factor summaries.
#'
#' For a full factorial with the same varying basis for every group,
#' local Cholesky solves and a Schur complement for shared coefficients
#' give an exact preconditioner when the blocks are well conditioned.
#' Additive cell plans use separate marginal corrections. Empty groups,
#' rank loss, partial interactions or penalties that couple transformed
#' coefficients can require simpler preconditioning. The Gram product
#' always includes all terms and the original diagonal penalty.
#' @param x An in-memory design or numeric matrix.
#' @param cells Allow caching of cross-factor summaries for repeated products.
#' @param weights Optional finite weights, one per row. Signed weights
#'   are supported for products and diagonals. With negative weights
#'   `precondition()` raises an error.
#' @param ridge Nonnegative scalar or vector of diagonal additions.
#' @param rhs Optional finite vector or matrix with one row per observation.
#'   Returns `transpose`, the unweighted design transpose times `rhs`.
#'   Supply `weights * Y` explicitly for weighted response products.
#' @param blocks Use indicator blocks to improve the diagonal
#'   preconditioner by eliminating the base column of each indicator block.
#'   Degenerate blocks revert to diagonal scaling. Zero diagonal entries
#'   use unit scaling for preconditioning only.
#' @return An environment with `diagonal`, functions `mult(v)` and `precondition(v)`
#'   for finite vectors or matrices with one row per design column.
#'   Matrix inputs retain their shape and column names, including a
#'   single column. `compact` indicates whether
#'   products use only stored moments or pair tables. `cells` gives the number of observed
#'   combinations in the moment table or NULL otherwise.
#'   Preconditioning approximates an
#'   inverse and is not a general linear solve.
#' @examples
#' D <- design_matrix(~ wt * factor(cyl), mtcars)
#' v <- rep(1, ncol(D))
#' gram_operator(D)$mult(cbind(left = v, right = -v))
#' A <- gram_operator(D, ridge = 1)
#' A$mult(rep(1, ncol(D)))
#' P <- design_matrix(~ factor(cyl) + factor(gear), mtcars)
#' B <- gram_operator(P, ridge = 1)
#' B$cells
#' X <- design_matrix(~ factor(cyl) * (wt + hp) + disp, mtcars)
#' gram_operator(X)$mult(rep(1, ncol(X)))
#' Y <- cbind(mpg = mtcars$mpg, wt = mtcars$wt)
#' op <- gram_operator(D, rhs = Y)
#' B <- op$precondition(op$transpose)
#' op$mult(B) - op$transpose
#' @export
gram_operator <- function(x, weights = NULL, ridge = 0, blocks = TRUE, rhs = NULL, cells = TRUE) {
    if (!missing(cells)) checkmate::assert_flag(cells)
    if (xtx_is_remote(x) || !(inherits(x, "xtx_matrix") || xtx_is_sub(x) || is.matrix(x) && is.numeric(x)))
        stop("Supply an in-memory design or numeric matrix.")
    p <- ncol(x)
    if (!p || !nrow(x)) stop("Supply a nonempty design.")
    cn <- colnames(x)
    if (!missing(blocks)) checkmate::assert_flag(blocks)
    if (!is.null(weights)) weights <- xtx_gram_arg(weights, nrow(x))
    if (!missing(ridge)) {
        if (length(ridge) == 1L && is.null(dim(ridge))) ridge <- rep(ridge, p)
        ridge <- xtx_vector_arg(ridge, p)
        if (any(ridge < 0)) stop("Supply nonnegative ridge.")
    }
    if (!is.null(rhs)) rhs <- xtx_rhs_arg(rhs, nrow(x))
    ## Reuse only the layout. The retained operator has its own values.
    layouts <- if (inherits(x, "xtx_matrix") && !xtx_is_comb(x)) xtx_data_cache(x)
    x <- xtx_freeze(x)
    if (!is.null(weights)) weights <- .Call(C_xtx_snapshot, weights)
    if (!missing(ridge)) ridge <- .Call(C_xtx_snapshot, ridge)
    ## A raw design needs only the row kernel until a summary is requested.
    ## Store the completed state once, also for previously extracted methods.
    state <- NULL
    build <- function() {
        if (is.null(state)) {
            state <<- xtx_gram_build(x, weights, ridge, blocks, rhs, if (cells) 2L else 1L, layouts)
            layouts <<- rhs <<- NULL
            if (state$compact) x <<- weights <<- ridge <<- NULL
        }
        state
    }
    if (!is.null(rhs)) build()
    multiply <- function(v) {
        v <- xtx_gram_arg(v, p, matrix_ok = TRUE)
        ans <- if (isTRUE(state$compact)) .Call(C_xtx_gop_apply, state$plan, state$numbers, v, FALSE) else
            xtx_gram_rows(x, v, weights) + if (identical(ridge, 0)) 0 else ridge * v
        xtx_rhs_result(ans, v, cn)
    }
    solve <- function(v) {
        v <- xtx_gram_arg(v, p, matrix_ok = TRUE)
        ans <- .Call(C_xtx_gop_apply, build()$plan, state$numbers, v, TRUE)
        if (is.null(ans)) stop("Preconditioning requires nonnegative weights.")
        xtx_rhs_result(ans, v, cn)
    }
    ## Formal arguments are lazy bindings. Returning their environment
    ## gives $ and [[ the same memoized fields without active bindings.
    fields <- function(diagonal = build()$diagonal, transpose = state$transpose, mult = multiply,
                       precondition = solve, compact = build()$compact, cells = build()$cells) environment()
    fields()
}

## A single native scan also catches missing values without a second
## traversal. Keep the standard checks for classes, coercion and errors.
xtx_gram_arg <- function(v, n, matrix_ok = FALSE) {
    if (is.double(v) && !is.object(v) && is.null(dim(v)) && length(v) == n &&
        .Call(C_xtx_all_finite, v)) return(v)
    if (matrix_ok) xtx_rhs_arg(v, n) else xtx_vector_arg(v, n)
}

xtx_vector_arg <- function(v, n) {
    checkmate::assert_numeric(v, len = n, finite = TRUE, any.missing = FALSE)
    if (!is.null(dim(v))) stop("Expected a vector.")
    as.double(v)
}

xtx_rhs_arg <- function(v, n) {
    if (is.null(dim(v))) return(xtx_vector_arg(v, n))
    checkmate::assert_matrix(v, nrows = n, min.cols = 1L)
    checkmate::assert_numeric(v, finite = TRUE, any.missing = FALSE)
    if (!is.double(v)) storage.mode(v) <- "double"
    v
}

xtx_rhs_result <- function(z, v, cn) {
    if (is.matrix(v)) {
        if (!is.matrix(z)) dim(z) <- c(length(z) %/% ncol(v), ncol(v))
        dimnames(z) <- if (!is.null(cn) || !is.null(colnames(v))) list(cn, colnames(v))
    } else {
        if (!is.null(dim(z))) z <- as.vector(z)
        names(z) <- cn
    }
    z
}

## The plan of the core (src/core/cells.c), which depends on the design
## alone and is cached with it. moments: 0 to read the rows, 1 to use sums by
## level of a single factor, 2 also by combination or pair of levels.
xtx_gram_plan <- function(x, moments, layouts) {
    terms <- inherits(x, "xtx_matrix") && !xtx_is_comb(x) && !is.null(x$setup) && kernel_ok(x)
    if (!terms) return(.Call(C_xtx_gop_plan, NULL, ncol(x), 0L))
    if (moments && !xtx_struct_ok(x, sums = TRUE)) moments <- 0L
    key <- paste0("gram_plan", moments)
    xtx_memo(layouts, key, .Call(C_xtx_gop_plan, x, ncol(x), moments))
}

xtx_gram_build <- function(x, weights, ridge, blocks, rhs, moments, layouts) {
    if (!design_finite(x)) stop("Supply a nonempty finite design.")
    plan <- xtx_gram_plan(x, moments, layouts)
    rows <- plan[1L] == 0L
    d <- NULL
    if (rows) {
        d <- as.double(gram_diagonal(x, weights))
        if (!all(is.finite(d))) stop("Non-finite Gram diagonal.")
    }
    ridge <- rep_len(as.double(ridge), ncol(x))
    solver <- if (!is.null(weights) && min(weights) < 0) 0L else if (blocks) 2L else 1L
    s <- .Call(C_xtx_gop_build, plan, if (!rows) x, solver, weights, ridge, rhs, d)
    if (is.null(s)) return(xtx_gram_build(x, weights, ridge, blocks, rhs, 0L, layouts))
    if (!is.null(rhs)) {
        product <- s[[3L]] %||% crossprod(x, rhs)
        product <- xtx_rhs_result(product, rhs, colnames(x))
    }
    list(plan = plan, numbers = s[[1L]], diagonal = stats::setNames(s[[2L]] + ridge, colnames(x)),
         transpose = if (!is.null(rhs)) product, compact = !rows, cells = if (plan[1L] == 1L) plan[2L])
}

## The product from the rows.
xtx_gram_rows <- function(x, v, weights) {
    if (inherits(x, "xtx_matrix") && jac_kernel_ok(J <- as_jac(x))) {
        return(.Call(C_xtx_jac_gram_mult, J, weights, v, design_threads()))
    }
    if (is.matrix(x) && is.double(x)) {
        out <- .Call(C_xtx_eval_mult, x, v, weights, design_threads())
        if (!is.null(out) && xtx_all_finite(out)) return(out)
    }
    z <- x %*% v
    crossprod(x, if (is.null(weights)) z else weights * z)
}
