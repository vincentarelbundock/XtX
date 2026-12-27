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
design_products <- function(x, b = NULL, loss = NULL, ..., y = NULL, w = NULL,
                            V = NULL, offset = NULL, by = NULL, outputs) {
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
    # Structured prediction validates its inputs while selecting the kernel.
    # Avoid scanning the rows and preparing unrelated solver blocks twice.
    plan <- if (!remote && !(paired && (inherits(x, "xtx_matrix") || xtx_is_sub(x)))) design_prepare(x)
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
            ans <- xtx_local_products(plan, b, loss, native, y, w, V, offset, groups, need,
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
    request <- if (length(raw)) list(outputs = raw, y = y, w = w)
    ans <- .Call(C_xtx_eval_r, if (native || is.null(loss)) plan else x, b, offset,
                 if (full) 2L else as.integer(need_g), "eta" %in% need,
                 if (native) spec else if (!is.null(loss)) tile,
                 diagonal, curvature, groups$code, groups$n, V, keep_q, request, design_threads())
    if (!is.null(ans)) {
        if (!is.finite(ans$value)) invalid()
        ans$hessian <- ans$info
        ans$diag_hessian <- ans$diagonal
        ans$diag_xvxt <- ans$quadratic
        return(c(ans, ans$products))
    }

    # General contrasts, combinations and column subsets use the existing
    # algebra. Run a custom callback exactly once on the full predictor.
    ans <- xtx_separate_products(x, b, y, w, V, offset, need)
    if (is.null(loss)) return(ans)
    if (native) {
        if (any(!is.finite(ans$eta))) invalid()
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
        ans$xb <- as.vector(x %*% b)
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
    for (keys in list(c("xtx", "xty", "yty"), c("xtwx", "xtwy", "ytwy"))) {
        take <- keys %in% need
        if (!any(take)) next
        ww <- if (keys[1L] == "xtwx") weight
        if (take[1L] || take[2L]) {
            z <- xtx_sql_moments(D, if (take[2L] || (take[3L] && is.null(sc))) ys else character(),
                                 xtx_sql_times(sc, sc, ww), gram = take[1L],
                                 wy = if (!is.null(sc)) xtx_sql_times(sc, ww),
                                 transpose = take[2L], response_gram = take[3L] && is.null(sc))
            if (take[1L]) ans[[keys[1L]]] <- z$xtx[cols, cols, drop = FALSE]
            if (take[2L]) ans[[keys[2L]]] <- z$xty[cols, , drop = FALSE]
        }
        if (take[3L]) {
            if (!is.null(sc) || !any(take[1:2])) z <- xtx_sql_moments(D, ys, ww, gram = FALSE, transpose = FALSE)
            ans[[keys[3L]]] <- z$yty
        }
    }
    ans
}

# Share packed panels for numeric matrices, term blocks and contrast
# lookups for structured designs, or active columns for general row designs.
xtx_joint_prediction <- function(x, plan, b, V) {
    if (is.matrix(x)) {
        z <- .Call(C_xtx_eval_r, plan, b, NULL, 0L, TRUE, NULL, FALSE, FALSE,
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
    cols <- NULL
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
        if (is.null(plan)) plan <- design_prepare(x)
        args <- plan$args
    }
    if (!is.null(args))
        return(do.call(.Call, c(list(C_xtx_jac_predict), args, list(cols, b, V, design_threads()))))
    list(xb = as.vector(x %*% b), diag_xvxt = quadratic_diagonal(x, V))
}
