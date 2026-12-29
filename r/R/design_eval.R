## Reuse a full local Gram when its diagonal or the same product is
## requested separately. Diagonal-only requests keep their linear storage.
xtx_graph_projections <- function(batch, paired) {
    source <- integer(length(batch))
    if (length(batch) < 2L || all(paired)) return(source)
    grams <- which(vapply(batch, function(a) a$op == "crossprod", NA))
    if (!length(grams)) return(source)
    terms <- lapply(batch, xtx_graph_moment)
    grams <- grams[vapply(terms[grams], function(t) !is.null(t) && is.null(t$y), NA)]
    if (!length(grams)) return(source)
    for (i in which(!paired)) {
        node <- batch[[i]]
        if (node$op == "gram_diagonal") {
            x <- xtx_graph_value(node$args[[1L]])
            w <- xtx_graph_value(node$args[[2L]])
            if (!inherits(x, "xtx_matrix") || !xtx_struct_ok(x)) next
            if (!is.null(w)) {
                if (is.object(w) || !is.numeric(w) || length(w) != nrow(x) ||
                    length(dim(w)) > 2L || !xtx_safe_scale(w)) next
                w <- as.double(w)
            }
        } else if (i %in% grams) {
            x <- terms[[i]]$x
            w <- terms[[i]]$w
        } else next
        for (j in grams) {
            if (source[j] || (node$op == "crossprod" && j >= i)) next
            if (xtx_same_design(x, terms[[j]]$x) && identical(w, terms[[j]]$w)) {
                source[i] <- j
                break
            }
        }
    }
    source
}

## Pair independent predictions and quadratic forms in one local stage.
## Keep dependent inputs on the ordinary evaluation path until resolved.
xtx_graph_predictions <- function(batch, shared) {
    q <- which(vapply(batch, function(z) z$op == "quadratic_diagonal", NA))
    if (!length(q)) return(shared)
    pred <- which(vapply(batch, function(z) z$op == "%*%", NA))
    for (i in q) {
        a <- batch[[i]]
        x <- a$args[[1L]]
        if (!(inherits(x, "xtx_matrix") || xtx_is_sub(x)) || xtx_is_remote(x) ||
            !nrow(x) || !ncol(x)) next
        V <- xtx_graph_value(a$args[[2L]])
        if (!is.matrix(V) || !is.numeric(V) || is.object(V) ||
            !identical(dim(V), rep(ncol(x), 2L)) || !all(is.finite(V))) next
        for (j in pred[!shared[pred]]) {
            d <- batch[[j]]
            if (!identical(d$args[[1L]], x)) next
            b <- xtx_graph_value(d$args[[2L]])
            if (!is.numeric(b) || is.object(b) || length(b) != ncol(x) ||
                (!is.null(dim(b)) && (!is.matrix(b) || ncol(b) != 1L)) || !all(is.finite(b))) next
            storage.mode(V) <- "double"
            z <- xtx_joint_prediction(x, as.double(b), V)
            if (is.null(z)) next
            d$value <- matrix(z$xb, ncol = 1L)
            a$value <- z$diag_xvxt
            shared[c(i, j)] <- TRUE
            break
        }
    }
    shared
}

# Share packed panels for numeric matrices, term blocks and contrast
# lookups for structured designs, or active columns for general row designs.
xtx_joint_prediction <- function(x, b, V) {
    if (inherits(x, "xtx_matrix") && identical(x$path, "dense") && is.double(x$dense)) {
        if (!design_finite(x)) return(NULL)
        z <- .Call(C_xtx_dense_predict, x, b, V, design_threads())
        if (is.null(z)) return(NULL)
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
        if (!inherits(x, "xtx_matrix") || !jac_kernel_ok(J <- as_jac(x))) return(NULL)
        args <- jac_args(J)
    }
    if (!is.null(args))
        return(do.call(.Call, c(list(C_xtx_jac_predict), args, list(cols, b, V, design_threads()))))
    NULL
}

## Execute a compiled local row graph. NULL tells the scheduler to keep
## ordinary R evaluation, including its warnings and missing-value rules.
xtx_graph_tile_eval <- function(X, beta, ops, inputs, roots) {
    x <- if (inherits(X, "xtx_execution")) X$x else X
    if (xtx_is_remote(x) || xtx_is_sub(x) ||
        !(inherits(x, "xtx_matrix") || is.matrix(x) && is.double(x))) return(NULL)
    z <- .Call(C_xtx_graph_tiles, X, beta, ops, inputs, roots, nrow(x), design_threads())
    if (is.null(z)) return(NULL)
    list(gram = z$info, rhs = matrix(z$gradient, ncol = 1L),
         value = if (roots[[3L]]) z$value)
}
