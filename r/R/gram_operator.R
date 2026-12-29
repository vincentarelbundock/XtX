#' Multiply a weighted Gram matrix or prepare it for repeated use
#'
#' The operator represents X'WX plus a diagonal penalty. No dense Gram
#' is constructed. For a single product use `gram_operator(X, w)$mult(v)`.
#' With a raw design and no `rhs`, products use the row kernel directly.
#' Requesting the diagonal, preconditioner or layout
#' information builds the full state once. Later products reuse that state.
#' Supplying `rhs` builds the state immediately. Reusing the design
#' across calls reuses its layout, even when weights change.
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
#' The planner compares the number of terms touched by rows and
#' grouped products. If joint grouping does not save work, additive
#' designs can use a sparse triangle of pairwise crossproducts when
#' the number of possible pairs is small enough to reduce term visits.
#' Otherwise products use the original rows. Set `cells = FALSE` to disable cross-factor summaries.
#'
#' For a full factorial with the same varying basis for every group,
#' local Cholesky solves and a Schur complement for shared coefficients
#' give an exact preconditioner when the blocks are well conditioned.
#' Additive factors use separate marginal corrections. Empty groups,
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
    prepared <- inherits(x, "xtx_execution")
    X <- if (prepared) x$x else x
    if (!prepared && (xtx_is_remote(X) ||
        !(inherits(X, "xtx_matrix") || xtx_is_sub(X) || is.matrix(X) && is.numeric(X))))
        stop("Supply an in-memory design or numeric matrix.")
    p <- ncol(X)
    if (!p || !nrow(X)) stop("Supply a nonempty design.")
    if (!missing(blocks)) checkmate::assert_flag(blocks)
    if (!is.null(weights)) weights <- xtx_gram_arg(weights, nrow(X))
    if (!missing(ridge)) {
        if (length(ridge) == 1L && is.null(dim(ridge))) ridge <- rep(ridge, p)
        ridge <- xtx_vector_arg(ridge, p)
        if (any(ridge < 0)) stop("Supply nonnegative ridge.")
    }
    if (!is.null(rhs)) rhs <- xtx_rhs_arg(rhs, nrow(X))
    if (prepared || !is.null(rhs))
        return(list2env(xtx_gram_build(xtx_execution_plan(x, cells), weights, ridge, blocks, rhs),
                        parent = emptyenv()))

    ## A raw design needs only the row kernel until a summary is requested.
    ## Store the completed state once, also for previously extracted methods.
    state <- NULL
    build <- function() {
        if (is.null(state))
            state <<- xtx_gram_build(xtx_execution_plan(X, cells), weights, ridge, blocks, NULL)
        state
    }
    multiply <- function(v) {
        if (!is.null(state)) return(state$mult(v))
        v <- xtx_gram_arg(v, p, matrix_ok = TRUE)
        ans <- xtx_gram_rows(X, v, weights)
        if (!identical(ridge, 0)) ans <- ans + ridge * v
        xtx_rhs_result(ans, v, colnames(X))
    }
    ## Formal arguments are lazy bindings. Returning their environment
    ## gives $ and [[ the same memoized fields without active bindings.
    fields <- function(diagonal = build()$diagonal, transpose = NULL,
                       mult = multiply, precondition = build()$precondition,
                       compact = build()$compact,
                       cells = build()$cells) environment()
    fields()
}

## A single native scan also catches missing values without a second
## traversal. Keep the standard checks for classes, coercion and errors.
xtx_gram_arg <- function(v, n, matrix_ok = FALSE) {
    if (is.double(v) && !is.object(v) && is.null(dim(v)) && length(v) == n &&
        .Call(C_xtx_all_finite, v)) return(v)
    if (matrix_ok) xtx_rhs_arg(v, n) else xtx_vector_arg(v, n)
}

xtx_gram_build <- function(plan, weights, ridge, blocks, rhs) {
    x <- plan$x
    p <- ncol(x)
    if (length(ridge) == 1L) ridge <- rep(ridge, p)
    signed <- !is.null(weights) && min(weights) < 0
    product <- NULL
    cells <- xtx_cells(plan)
    H <- NULL
    if (!is.null(cells$pairs)) {
        H <- xtx_pair_gram(cells, weights, p)
        cells <- NULL
    }
    z <- if (!is.null(cells)) {
        stats <- .Call(C_xtx_cell_moments, cells$index, cells$map, cells$basis, weights, rhs, p)
        list(value = 0, diagonal = stats[[2L]], transpose = stats[[3L]])
    } else if (!is.null(H)) {
        list(value = 0, diagonal = Matrix::diag(H),
             transpose = if (!is.null(rhs)) crossprod(x, rhs))
    } else if (is.matrix(x) || !is.null(rhs)) {
        .Call(C_xtx_products, x, rhs,
              if (is.null(weights)) rep(1, nrow(x)) else weights, FALSE, TRUE, NULL, 0L)
    }
    if (!is.null(z) && !is.finite(z$value)) stop("Invalid design rows.")
    if (!is.null(rhs)) {
        product <- if (is.null(z)) crossprod(x, rhs) else z$transpose
        product <- xtx_rhs_result(product, rhs, colnames(x))
    }
    d <- if (is.null(z)) gram_diagonal(x, weights) else z$diagonal
    names(d) <- colnames(x)
    diagonal <- d + ridge
    if (any(!is.finite(diagonal))) stop("Non-finite Gram diagonal.")
    if (!is.null(H) && any(ridge != 0)) H <- H + Matrix::Diagonal(x=ridge)
    pc <- if (signed) {
        function(r) stop("Preconditioning requires nonnegative weights.")
    } else if (blocks && !is.null(cells))
        xtx_cell_precondition(cells, stats[[1L]], ridge)
    if (is.null(pc)) pc <- xtx_precondition(d, ridge, if (blocks) plan$blocks else list())
    cn <- colnames(x)
    mult <- function(v) {
        v <- xtx_gram_arg(v, p, matrix_ok = TRUE)
        if (!is.null(H)) {
            ans <- as.matrix(H %*% v)
        } else if (!is.null(cells)) {
            ans <- .Call(C_xtx_cell_mult, cells$index, stats[[1L]], ridge, v)
        } else {
            ans <- xtx_gram_rows(x, v, weights, plan$args) + ridge*v
        }
        xtx_rhs_result(ans, v, cn)
    }
    list(diagonal = diagonal, transpose = product, mult = mult,
         precondition = function(v) {
             v <- xtx_gram_arg(v, p, matrix_ok = TRUE)
             xtx_rhs_result(pc(if (is.matrix(v)) v else matrix(v, p)), v, cn)
         },
         compact = !is.null(cells) || !is.null(H),
         cells = if (!is.null(cells)) ncol(cells$index))
}

## Eliminate the common column (intercept or slope) from each group
## of mutually exclusive indicators. The within-group Schur complement
## is diagonal minus a rank-one matrix. Ignore between-group residual
## correlations. The inverse below costs linear time and storage.
xtx_precondition <- function(diagonal, ridge, blocks) {
    D <- diagonal + ridge
    D[D <= 0] <- 1
    corrections <- list()
    for (block in blocks) {
        j <- block$columns
        k <- block$base
        c <- diagonal[j]
        ratio <- c / D[j]
        denom <- D[k] - sum(c * ratio)
        if (denom <= sqrt(.Machine$double.eps) * D[k]) next
        corrections[[length(corrections) + 1L]] <- list(j = j, k = k, c = c,
                                                        ratio = ratio, denom = denom)
    }
    if (!length(corrections)) return(function(r) r / D)
    function(r) {
        z <- r / D
        for (a in corrections) {
            j <- a$j
            k <- a$k
            t <- z[j, , drop = FALSE] - outer(a$ratio, r[k, ] / D[k])
            t <- t + outer(a$ratio, colSums(a$c * t) / a$denom)
            z[j, ] <- t
            z[k, ] <- z[k, ] - colSums(a$c * t) / D[k]
        }
        z
    }
}
