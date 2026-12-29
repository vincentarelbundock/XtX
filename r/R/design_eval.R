#' Compute selected design products and loss derivatives
#'
#' Use one call to request several products of the same design. XtX can
#' share work across products, including predictions and their variances,
#' the two sides of a weighted least squares system, or the loss and its
#' derivatives at a trial coefficient vector. To reuse the same rows over
#' several calls, pass a [design_prepare()] plan.
#'
#' @param x An in-memory design, numeric matrix, execution plan from
#'   [design_prepare()], or remote design from [design_matrix()]. It must
#'   have rows and finite entries, except as described in *Value*.
#' @param b Finite numeric vector of coefficients in design column order.
#'   Required for `xb`, `eta` and all loss outputs.
#' @param loss A [row_kernel()] or a function of the linear predictor,
#'   row numbers and derivative order. See *Row losses*.
#' @param ... Must be empty. Name all arguments after `loss`.
#' @param y Finite numeric response vector or matrix with one row per
#'   observation for `xty`, `yty`, `xtwy` or `ytwy`. Logical values become
#'   zeros and ones. See *Remote and streamed data* for remote inputs.
#' @param w Finite numeric vector of row weights for `xtwx`, `xtwy`,
#'   `ytwy` or `diag_xtwx`. Signed weights are allowed. These weights
#'   affect only those four products. Supply loss weights separately
#'   in [row_kernel()] or in the callback.
#' @param V Finite numeric matrix with one row and column per coefficient
#'   for `diag_xvxt` or the optional fourth callback argument.
#' @param offset Optional finite numeric vector with one entry per row.
#'   Added to `eta` for prediction and loss evaluation. Leaves `xb` unchanged.
#' @param by For `scores`, a vector with one nonmissing group label per row.
#' @param outputs Required character vector of unique output names from
#'   the list below. Supply exactly the inputs the request uses. Missing
#'   or unused inputs are errors.
#' @return A named list in the requested order, even for a single output.
#'   Write `X` for the design, `Y` for `y` as a matrix and `W = diag(w)`.
#'   * `xb` is the vector `X b`. `eta` adds the offset, if supplied.
#'   * `xtx`, `xty`, `yty` are the matrices `X'X`, `X'Y`, `Y'Y`.
#'   * `xtwx`, `xtwy`, `ytwy` are the matrices `X'WX`, `X'WY`, `Y'WY`.
#'     A vector response gives one column in `xty` and `xtwy` and a
#'     one-by-one matrix in `yty` and `ytwy`.
#'   * `diag_xtx`, `diag_xtwx` and `diag_xvxt` are the diagonals of
#'     `X'X`, `X'WX` and `X V X'`. The last has one entry per observation.
#'   * `value` is the sum of the row losses. `gradient` is the vector
#'     `X'd1` and `hessian` is the matrix `X' diag(d2) X`.
#'   * `curvature` gives `d2` per observation. `diag_hessian` gives the
#'     Hessian diagonal per coefficient.
#'   * `scores` is a matrix with one row per group in order of first
#'     appearance. Each row sums the design rows times their `d1` in
#'     that group. The column sums give `gradient`.
#'
#'   A request for `xb`, `eta`, `diag_xtx`, `diag_xtwx` and `diag_xvxt`
#'   alone also accepts a design without rows or with entries that are not
#'   finite. The results then have the `NA`, `NaN` and `Inf` of the dense
#'   computation, so a bad row does not change the predictions and
#'   variances of the other rows.
#'
#'   The rows of `D1 - D0` or `s1 * D1 - s0 * D0` are combined before the
#'   products. For a difference or a ratio of two predictions, `diag_xvxt`
#'   of the combination gives the variance with its covariance term.
#' @section Row losses:
#' A custom `loss(eta, rows, order)` receives a block of predictors,
#' their one-based row numbers and the highest derivative order needed.
#' The order is 0 for the value alone, 1 for the gradient or scores and
#' 2 for the Hessian, its diagonal or the row curvatures. Return a named
#' list of finite values with the fields needed for the request.
#' * `value` is a scalar sum over the block.
#' * `d1` is the vector of first derivatives with respect to `eta`.
#' * `d2` is the vector of second derivatives with respect to `eta`.
#'
#' When `V` is supplied and the callback declares a fourth argument,
#' that argument receives the block's diagonal of `X V X'`. Request
#' `diag_xvxt` to keep it in the result. A [row_kernel()] binds its
#' own response and weights. The separate inputs `y` and `w` let one
#' call combine direct products with a loss.
#'
#' Numeric matrices and supported factor designs use native tiles.
#' Other layouts can use separate products and call the loss once on all
#' rows. Compute row-local quantities only. Block sizes may vary.
#' R callbacks run serially. Native kernels can use multiple threads.
#' The installed header `xtx_tiles.h` provides a native callback interface.
#' @section Remote and streamed data:
#' On a remote design, use column names, columns of the design or
#' `DBI::SQL()` expressions for `y`, `w` and `offset`. Row-wise outputs
#' stay lazy. Weighted and unweighted products share a scan. To share it
#' with other operations too, see [design_fuse()].
#' Losses require local rows. For remote or streamed data, evaluate
#' the loss in [design_reduce()] using each batch's response and weights.
#' @examples
#' m <- design_matrices(mpg ~ wt, mtcars, weights = 1 + am)
#' z <- design_products(m$x, y = m$y, w = m$weights, outputs = c("xtwx", "xtwy"))
#' b <- drop(solve(z$xtwx, z$xtwy))
#' design_products(m$x, b, V = solve(z$xtwx), outputs = c("xb", "diag_xvxt"))
#'
#' # variances of the differences between two predictions of each row
#' D1 <- design_matrix(m$x, transform(mtcars, wt = wt + 1))
#' design_products(D1 - m$x, V = solve(z$xtwx), outputs = "diag_xvxt")
#'
#' plan <- design_prepare(m$x)
#' K <- row_kernel("gaussian", m$y, weights = m$weights)
#' design_products(plan, b, K, outputs = c("value", "gradient", "hessian"))
#'
#' squared_error <- function(eta, rows, order) {
#'     r <- eta - m$y[rows]
#'     list(value = sum(r^2) / 2, d1 = r, d2 = rep(1, length(r)))
#' }
#' design_products(plan, b, squared_error, by = mtcars$cyl,
#'                 outputs = c("value", "scores", "diag_hessian"))
#' @export
design_products <- function(x, b = NULL, loss = NULL, ..., y = NULL, w = NULL,
                            V = NULL, offset = NULL, by = NULL, outputs) {
    if (!is.null(xtx_graph_context$current) && !missing(outputs)) {
        result <- xtx_defer("design_products", list(x, b, loss, ..., y = y, w = w, V = V, offset = offset,
                                                    by = by, outputs = outputs), TRUE)
        ## Preserve list access in callers (including $ and [[).
        if (!is.character(outputs) || !length(outputs)) stop("Specify outputs.")
        return(stats::setNames(lapply(outputs, function(key) xtx_defer("[[", list(result, key))), outputs))
    }
    if (...length()) stop("Use named arguments after loss. Unexpected argument in ...")
    if (missing(outputs)) stop("Specify outputs.")
    algebra <- c("xb", "xtx", "xty", "yty", "xtwx", "xtwy", "ytwy", "diag_xtx", "diag_xtwx")
    derivatives <- c("value", "gradient", "hessian", "scores", "curvature", "diag_hessian")
    choices <- c(algebra, "eta", "diag_xvxt", derivatives)
    if (!is.character(outputs) || !is.null(dim(outputs)) || !length(outputs) ||
        anyDuplicated(outputs) || !all(outputs %in% choices))
        stop("Choose unique outputs from ", paste(choices, collapse = ", "), ".")
    outputs <- unname(outputs)
    objective <- any(outputs %in% derivatives)
    eta <- objective || "eta" %in% outputs
    keep_q <- "diag_xvxt" %in% outputs
    require_input <- function(arg, needed) {
        if (needed && is.null(arg)) stop("Missing input ", deparse(substitute(arg)), ".")
        if (!needed && !is.null(arg)) stop("Unused input ", deparse(substitute(arg)), ".")
    }
    require_input(loss, objective)
    require_input(b, eta || "xb" %in% outputs)
    require_input(by, "scores" %in% outputs)
    require_input(y, any(outputs %in% c("xty", "yty", "xtwy", "ytwy")))
    require_input(w, any(outputs %in% c("xtwx", "xtwy", "ytwy", "diag_xtwx")))
    if (!eta && !is.null(offset)) stop("Unused input offset.")
    if (objective && !is.function(loss)) stop("Supply a loss function or a row_kernel().")
    native <- inherits(loss, "xtx_row_kernel")
    pass_q <- !is.null(V) && objective && !native && length(formals(loss)) >= 4L &&
        names(formals(loss))[4L] != "..."
    require_input(V, keep_q || pass_q)

    remote <- xtx_is_remote(x)
    if (remote && objective) stop("Loss callbacks require local rows. Use design_reduce() to process batches.")
    paired <- !remote && !is.null(b) && keep_q && all(outputs %in% c("xb", "eta", "diag_xvxt"))
    # Predictions and diagonals have IEEE values on any rows, also none.
    open <- !remote && all(outputs %in% c("xb", "eta", "diag_xtx", "diag_xtwx", "diag_xvxt"))
    # Structured prediction and a single diagonal validate their inputs while
    # selecting the kernel. Avoid scanning the rows and preparing unrelated
    # solver blocks twice.
    direct <- (paired || (open && length(outputs) == 1L)) && (inherits(x, "xtx_matrix") || xtx_is_sub(x))
    plan <- if (!remote && !direct) if (open) xtx_execution_plan(x) else design_prepare(x)
    if (!is.null(plan)) x <- plan$x
    p <- ncol(x)
    if (!is.null(b)) b <- xtx_vector_arg(b, p)
    if (!is.null(V)) {
        checkmate::assert_matrix(V, mode = "numeric", nrows = p, ncols = p)
        if (!all(is.finite(V))) stop("Supply a finite V.")
        if (!is.double(V)) storage.mode(V) <- "double"
    }
    if (paired) {
        if (!is.null(offset)) offset <- xtx_vector_arg(offset, nrow(x))
        ans <- xtx_joint_prediction(x, plan, b, V)
        if ("eta" %in% outputs) ans$eta <- if (is.null(offset)) ans$xb else ans$xb + offset
        return(ans[outputs])
    }
    # The diagonal of a requested full Gram is available without another reduction.
    need <- outputs
    for (name in c("xtx", "xtwx", "hessian"))
        if (name %in% outputs) need <- setdiff(need, paste0("diag_", name))

    groups <- list(n = 0L)
    if (remote) {
        ans <- xtx_remote_products(x, b, y, w, V, offset, need)
        yn <- if (is.character(y) && !inherits(y, "SQL")) y
    } else {
        n <- nrow(x)
        yn <- colnames(y)
        if (!is.null(y) && is.logical(y)) storage.mode(y) <- "double"
        keys <- if (is.null(w)) c("xtx", "xty", "yty") else c("xtwx", "xtwy", "ytwy")
        # The structured Gram first checks the range of y and w. Let
        # that check establish finiteness and keep vector inputs in place.
        joint <- inherits(x, "xtx_matrix") && all(keys[1:2] %in% need) && all(need %in% keys)
        if (!is.null(w)) w <- xtx_vector_arg(w, n, finite = !joint)
        if (!is.null(y)) y <- xtx_rhs_arg(y, n, finite = !joint)
        if (joint) {
            ans <- xtx_gram_xty(x, y, w, response_gram = keys[3L] %in% need, require_finite = TRUE)
            names(ans) <- keys[seq_along(ans)]
        } else {
            groups <- xtx_score_groups(by, n)
            if (!is.null(offset)) offset <- xtx_vector_arg(offset, n)
            if (!is.null(y) && !is.matrix(y)) y <- matrix(y, n)
            ans <- if (is.null(plan)) xtx_separate_products(x, b, y, w, V, offset, need)
                   else xtx_local_products(plan, b, loss, native, y, w, V, offset, groups, need,
                                           intersect(need, algebra), pass_q)
        }
    }
    cn <- colnames(x)
    for (name in intersect(need, c("xtx", "xtwx", "hessian"))) {
        dimnames(ans[[name]]) <- list(cn, cn)
        key <- paste0("diag_", name)
        if (key %in% outputs) ans[[key]] <- diag(ans[[name]])
    }
    for (name in intersect(need, c("gradient", "diag_xtx", "diag_xtwx", "diag_hessian")))
        names(ans[[name]]) <- cn
    if ("scores" %in% need) dimnames(ans$scores) <- list(groups$labels, cn)
    for (name in intersect(need, c("xty", "xtwy"))) dimnames(ans[[name]]) <- list(cn, yn)
    for (name in intersect(need, c("yty", "ytwy"))) dimnames(ans[[name]]) <- list(yn, yn)
    ans[outputs]
}

xtx_local_products <- function(plan, b, loss, native, y, w, V, offset, groups, need, raw, pass_q) {
    x <- plan$x
    if (is.null(loss) && (all(need %in% c("xb", "eta")) || all(need %in% c("yty", "ytwy")) ||
        (length(need) == 1L && !need %in% c("xtwx", "diag_xtwx"))))
        return(xtx_separate_products(x, b, y, w, V, offset, need))

    # Direct transpose and weighted Gram can use the existing compact group
    # and indexed kernels, with no materialized unit or weighted response.
    if (all(need %in% c("xty", "xtwx", "diag_xtwx"))) {
        z <- .Call(C_xtx_products, plan, y, w, "xtwx" %in% need, "diag_xtwx" %in% need, NULL, 0L)
        if (!is.null(z)) {
            if (!is.finite(z$value)) stop("Invalid design rows.")
            return(list(xty = z$transpose, xtwx = z$info, diag_xtwx = z$diagonal))
        }
        return(xtx_separate_products(x, b, y, w, V, offset, need))
    }

    full <- "hessian" %in% need
    diagonal <- "diag_hessian" %in% need
    curvature <- "curvature" %in% need
    keep_q <- "diag_xvxt" %in% need
    need_g <- any(c("gradient", "scores") %in% need)
    need_h <- full || diagonal || curvature
    order <- if (need_h) 2L else as.integer(need_g)
    tile <- function(eta, first, q) {
        n <- length(eta)
        rows <- seq.int(from = first, length.out = n)
        z <- if (pass_q) loss(eta, rows, order, q) else loss(eta, rows, order)
        if (!is.list(z) || anyDuplicated(names(z))) stop("Return a named list of tile statistics.")
        list(if ("value" %in% need) xtx_vector_arg(z[["value"]], 1L) else 0,
             if (need_g) xtx_vector_arg(z[["d1"]], n) else if (full) numeric(n),
             if (need_h) xtx_vector_arg(z[["d2"]], n))
    }
    if (native) {
        spec <- environment(loss)$spec
        if (length(spec[[2L]]) != nrow(x)) stop("Expected one response per design row.")
    }
    invalid <- function() stop(errorCondition("Nonfinite row loss", class = "xtx_invalid_trial"))
    # A native loss of a structured design: one pass over blocks of rows for
    # the value, the gradient, the Hessian and the derivatives by row, from
    # which the kernels of design_statistic(), gram_diagonal() and crossprod()
    # then make the other outputs (in the pass, they would keep it on one
    # thread, and go row by row; so would x_i' V x_i with factors). Scores
    # without a gradient or Hessian leave nothing to share: no pass, below.
    # design_products() of Python has the same rule (_loss_products()).
    split <- native && inherits(x, "xtx_matrix") && xtx_struct_ok(x)
    split_q <- split && keep_q && any(x$setup$nlevs > 0L)
    request <- if (length(raw) && !split) list(outputs = raw, y = y, w = w)
    pass <- !split || full || "gradient" %in% need || !groups$n
    ans <- if (pass)
        .Call(C_xtx_eval_r, if (native || is.null(loss)) plan else x, b, offset,
              if (full) 2L else as.integer(need_g), "eta" %in% need || (split && "xb" %in% need),
              if (native) spec else if (!is.null(loss)) tile,
              diagonal && !split, split && groups$n > 0L, curvature || (split && diagonal),
              if (!split) groups$code, if (split) 0L else groups$n, if (!split_q) V, keep_q && !split_q,
              request, design_threads())
    if (!is.null(ans)) {
        if (!is.finite(ans$value)) invalid()
        if (split) {
            if (length(raw)) ans <- c(ans, xtx_separate_products(x, NULL, y, w, NULL, NULL, raw))
            if ("xb" %in% need) ans$xb <- if (is.null(offset)) ans$eta else as.vector(x %*% b)
            if (groups$n) ans$scores <- xtx_score_sum(x, ans$slope, groups)
            if (diagonal) ans$diagonal <- gram_diagonal(x, ans$curvature)
            if (split_q) ans$quadratic <- quadratic_diagonal(x, V)
        }
        ans$hessian <- ans$info
        ans$diag_hessian <- ans$diagonal
        ans$diag_xvxt <- ans$quadratic
        return(c(ans, ans$products))
    }

    # What the pass does not have (combinations and column subsets, or a
    # function on general contrasts) uses the existing algebra. Run a custom
    # callback exactly once on the full predictor.
    ans <- xtx_separate_products(x, b, y, w, V, offset, need)
    if (is.null(loss)) return(ans)
    if (native) {
        if (!xtx_all_finite(ans$eta)) invalid()
        z <- loss(ans$eta)
        if (!is.finite(z$value)) invalid()
    } else z <- tile(ans$eta, 1L, ans$diag_xvxt)
    ans$value <- z[[1L]]
    if ("gradient" %in% need) ans$gradient <- as.vector(crossprod(x, z[[2L]]))
    if (full) ans$hessian <- xtx_weighted_gram(x, z[[3L]])
    if (diagonal) ans$diag_hessian <- gram_diagonal(x, z[[3L]])
    if (curvature) ans$curvature <- z[[3L]]
    if (groups$n) ans$scores <- xtx_score_sum(x, z[[2L]], groups)
    ans
}

xtx_weighted_gram <- function(x, w) {
    if (is.matrix(x)) crossprod(x, w * x) else crossprod(x, weights = w)
}

xtx_separate_products <- function(x, b, y, w, V, offset, need) {
    ans <- list()
    if (!is.null(b)) {
        ans$xb <- x %*% b
        dim(ans$xb) <- NULL
        ans$eta <- if (is.null(offset)) ans$xb else ans$xb + offset
    }
    if (!is.null(V)) ans$diag_xvxt <- quadratic_diagonal(x, V)
    if ("xtx" %in% need) ans$xtx <- crossprod(x)
    if ("xtwx" %in% need) ans$xtwx <- xtx_weighted_gram(x, w)
    if ("xty" %in% need) ans$xty <- crossprod(x, y)
    if ("yty" %in% need) ans$yty <- crossprod(y)
    if (any(c("xtwy", "ytwy") %in% need)) {
        wy <- w * y
        if ("xtwy" %in% need) ans$xtwy <- crossprod(x, wy)
        if ("ytwy" %in% need) ans$ytwy <- crossprod(y, wy)
    }
    if ("diag_xtx" %in% need) ans$diag_xtx <- gram_diagonal(x)
    if ("diag_xtwx" %in% need) ans$diag_xtwx <- gram_diagonal(x, w)
    ans
}

# Keep row-wise values as lazy SQL columns. Each weight regime has its
# own SQL aggregation. Row scaling affects X twice in a Gram, once in
# X'Y, and never in Y'Y.
xtx_remote_products <- function(x, b, y, w, V, offset, need) {
    ans <- list()
    D <- xtx_unsub(x)
    if (!is.null(b)) {
        ans$xb <- x %*% b
        if (!is.null(offset) && !xtx_is_column(offset)) offset <- design_column(D, offset)
        if (!is.null(offset) && xtx_ncols(offset) != 1L) stop("Supply one offset column.")
        ans$eta <- if (is.null(offset)) ans$xb else ans$xb + offset
    }
    if (!is.null(V)) ans$diag_xvxt <- quadratic_diagonal(x, V)
    if (!is.null(w) && xtx_is_column(w) && xtx_ncols(w) != 1L) stop("Supply one weight column.")
    if ("diag_xtx" %in% need) ans$diag_xtx <- gram_diagonal(x)
    if ("diag_xtwx" %in% need) ans$diag_xtwx <- gram_diagonal(x, w)
    D <- xtx_design_with(D, list(y, w))
    cols <- if (xtx_is_sub(x)) xtx_sub_cols(x) else seq_len(ncol(D))
    ys <- if (!is.null(y)) xtx_remote_cols(D, y, "y", several = TRUE)$sql
    weight <- if (!is.null(w)) xtx_remote_cols(D, w, "w")$sql
    sc <- D$scale
    D <- xtx_remote_unscaled(D)
    direct <- function(keys) {
        out <- list()
        take <- keys %in% need
        if (!any(take)) return(out)
        ww <- if (keys[1L] == "xtwx") weight
        if (take[1L] || take[2L]) {
            z <- xtx_sql_moments(D, if (take[2L] || (take[3L] && is.null(sc))) ys else character(),
                                 xtx_sql_times(sc, sc, ww), gram = take[1L],
                                 wy = if (!is.null(sc)) xtx_sql_times(sc, ww),
                                 transpose = take[2L], response_gram = take[3L] && is.null(sc))
            if (take[1L]) out[[keys[1L]]] <- z$xtx[cols, cols, drop = FALSE]
            if (take[2L]) out[[keys[2L]]] <- z$xty[cols, , drop = FALSE]
        }
        if (take[3L]) {
            if (!is.null(sc) || !any(take[1:2])) z <- xtx_sql_moments(D, ys, ww, gram = FALSE, transpose = FALSE)
            out[[keys[3L]]] <- z$yty
        }
        out
    }
    # (one scan for both)
    both <- xtx_fuse(list(function() direct(c("xtx", "xty", "yty")), function() direct(c("xtwx", "xtwy", "ytwy"))))
    c(ans, both[[1L]], both[[2L]])
}

# Share packed panels for numeric matrices, term blocks and contrast
# lookups for structured designs, or active columns for general row designs.
xtx_joint_prediction <- function(x, plan, b, V) {
    if (is.matrix(x) && !is.null(plan)) {
        z <- .Call(C_xtx_eval_r, plan, b, NULL, 0L, TRUE, NULL, FALSE, FALSE, FALSE,
                   NULL, 0L, V, TRUE, NULL, design_threads())
        return(list(xb = z$eta, diag_xvxt = z$quadratic))
    }
    if (inherits(x, "xtx_matrix") && nrow(x) && ncol(x)) {
        st <- xtx_struct_single(as_jac(x), b)
        if (!is.null(st) && xtx_safe_product(V) &&
            !(xtx_quad_sparse_rows(st$design) && .Call(C_xtx_symmetric, V))) {
            ans <- .Call(C_xtx_contract_predict, st$design$setup, st$design$vars, b, V,
                         the$table_cap, design_threads())
            if (!is.null(ans)) {
                if (!is.null(st$scale)) {
                    ans$xb <- st$scale * ans$xb
                    ans$diag_xvxt <- st$scale^2 * ans$diag_xvxt
                }
                if (xtx_all_finite(ans$diag_xvxt) && xtx_all_finite(ans$xb)) return(ans)
            }
        }
    }
    args <- cols <- NULL
    if (xtx_is_sub(x) && nrow(x) && ncol(x)) {
        J <- as_jac(xtx_sub_of(x))
        # A repeated or permuted subset uses the parent's projection order.
        # Keep its existing cancellation behavior.
        if (!is.unsorted(xtx_sub_cols(x), strictly = TRUE) && !is.null(xtx_struct_single(J, b))) {
            cols <- xtx_sub_cols(x)
            args <- jac_args(J)
        }
    }
    if (is.null(cols)) {
        if (is.null(plan)) plan <- xtx_execution_plan(x)
        args <- plan$args
    }
    if (!is.null(args))
        return(do.call(.Call, c(list(C_xtx_jac_predict), args, list(cols, b, V, design_threads()))))
    list(xb = as.vector(x %*% b), diag_xvxt = quadratic_diagonal(x, V))
}
