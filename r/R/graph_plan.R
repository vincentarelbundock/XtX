## The operations of a block as numbers, for the planner of the core
## (xtx_plan() in core/plan.c), which decides what to run, in what order and
## in which pass over the rows.

## The numbers are those of xtx_core.h, read by name when the package loads
## (the$plan).

xtx_plan_unary <- c(
    "-" = "negative", exp = "exp", log = "log", log1p = "log1p", expm1 = "expm1", sqrt = "sqrt", abs = "absolute",
    plogis = "expit", sign = "sign"
)
xtx_plan_binary <- c("+" = "add", "-" = "subtract", "*" = "multiply", "/" = "divide", "^" = "power", "<" = "less")

## The kind of an operation and the operands that decide its plan, or NULL
## for one that only R knows.
xtx_plan_kind <- function(op, args) {
    n <- length(args)
    nms <- names(args)
    if (is.null(nms)) {
        k <- if (n == 1L) xtx_plan_unary[op] else if (n == 2L) xtx_plan_binary[op] else NA
        if (!is.na(k)) return(list(k, args))
    }
    x <- if (n) args[[1L]]
    switch(op,
        "%*%" = {
            if (inherits(x, "xtx_t")) return(list("cross", list(x$design, args[[2L]])))
            if (inherits(args[[2L]], "xtx_t") && inherits(args[[2L]]$design, "xtx_matrix")) {
                return(list("right_transpose", list(x, args[[2L]]$design)))
            }
            if (inherits(x, "xtx_groups") && is.null(x$weights)) {
                return(list("lookup", args))
            }
            list("product", args)
        },
        crossprod = {
            if (is.null(nms)) names(args) <- c("x", "y", "")[seq_len(n)]
            if (!all(names(args) %in% c("x", "y", "weights"))) return(NULL)
            w <- args$weights
            if (n == 3L && !identical(args$x, args$y)) return(NULL)
            if (is.null(w) && !is.null(args$y)) list("cross", args[c("x", "y")]) else list("gram", c(args["x"], if (!is.null(w)) list(w)))
        },
        colSums = if (inherits(x, "xtx_matrix") && n == 3L && identical(args[[2L]], FALSE) &&
            (identical(args[[3L]], 1L) || identical(args[[3L]], 1))) list("colsum", args[1L]),
        `[` = if (xtx_graph_node(x) && !isTRUE(x$graph$compress) &&
            (n == 3L && is.null(nms) || n == 4L && identical(nms, c("", "", "", "drop")) &&
             (identical(args[[4L]], FALSE) || identical(args[[4L]], TRUE))) &&
            xtx_selection_index(args[[2L]]) && xtx_selection_index(args[[3L]]) &&
            !(identical(args[[2L]], quote(expr = )) && identical(args[[3L]], quote(expr = ))))
            list("selection", args[1L]),
        diag = if (n == 1L) list("diagonal", args),
        gram_diagonal = list("gram_diagonal", c(args[1L], if (!is.null(args[[2L]])) args[2L])),
        quadratic_diagonal = if (n == 2L && is.null(nms)) list("quadratic", args),
        sum = if (identical(nms, c("", "na.rm")) && identical(args[[2L]], FALSE)) list("sum", args[1L]),
        mean = if (n == 1L) list("mean", args),
        t = if (n == 1L) list("transpose", args),
        solve = if (is.null(nms)) {
            if (n == 1L) list("inverse", args) else if (n == 2L && xtx_graph_node(x)) list("solve", args)
        },
        design_sweep = list("sweep", args),
        design_statistic = {
            g <- args[[3L]]
            if (identical(args[[2L]], "varying") && inherits(g, "xtx_deferred_groups") && is.null(g$weights) &&
                is.null(args[[4L]])) list("varying", list(x, g))
        },
        group_count = list("group_count", NULL),
        remote_dim = list("row_count", NULL)
    )
}

## A value from outside of the block is numbered -1, -2, ... The same value
## has the same number.
xtx_plan_number <- function(graph, x) {
    if (xtx_graph_node(x)) return(x$id - 1L)
    ## (0 and -0 are two values: 1 / x differs)
    for (i in seq_along(graph$outside)) if (identical(graph$outside[[i]], x, num.eq = FALSE)) return(-i)
    about <- xtx_plan_value(x, graph) # (numbers the parts of a scaled design)
    i <- length(graph$outside) + 1L
    graph$outside[i] <- list(x)
    graph$about[[i]] <- about
    -i
}

## What the planner knows of a value: its type, dimensions, rows and columns,
## and the numbers of the design and the weights of a scaled design.
xtx_plan_value <- function(x, graph = NULL) {
    other <- numeric(6L)
    if (inherits(x, "xtx_matrix")) {
        d <- dim(x)
        if (!d[1L] || !d[2L] || d[1L] > .Machine$integer.max) return(other)
        if (!xtx_is_comb(x)) {
            type <- if (identical(x$path, "dense")) "dense" else if (any(x$setup$nlevs > 0L)) "design" else "numeric"
            return(c(the$plan$type[[type]], 2, d, 0, 0))
        }
        if (is.null(graph) || !is.null(x$design2)) {
            return(c(the$plan$type[["combined"]], 2, d, 0, 0))
        }
        return(c(the$plan$type[["scaled"]], 2, d, xtx_plan_number(graph, x$design), xtx_plan_number(graph, x$scale)))
    }
    if (xtx_is_sub(x) && !xtx_is_remote(x)) return(c(the$plan$type[["combined"]], 2, dim(x), 0, 0))
    type <- the$plan$type[typeof(x)]
    if (is.na(type) || is.object(x)) return(other)
    d <- dim(x)
    if (is.null(d)) c(type, length(x) != 1L, length(x), 1, 0, 0) else if (length(d) == 2L) c(type, 2, d, 0, 0) else other
}

## The record of an operation: its kind, whether it sums over rows, and its
## inputs.
xtx_plan_record <- function(graph, op, args, scan) {
    deps <- unique(xtx_graph_refs(args, graph))
    deps <- if (is.null(deps)) integer() else deps - 1L
    kind <- xtx_plan_kind(op, args)
    if (is.null(kind)) return(c(0L, scan, length(deps), deps))
    operands <- kind[[2L]]
    inputs <- integer(length(operands))
    for (i in seq_along(operands)) inputs[i] <- xtx_plan_number(graph, operands[[i]])
    inputs <- c(inputs, deps[match(deps, inputs, 0L) == 0L])
    c(the$plan$kind[[kind[[1L]]]], scan, length(inputs), inputs)
}

## An operation of a known kind on results and numbers, or the lookup of a
## result by group: a second one is the first.
xtx_plan_shared <- function(graph, record) {
    inputs <- record[-(1:3)]
    outside <- -inputs[inputs < 0L]
    if (!record[1L] || length(outside) == length(inputs)) return(FALSE)
    if (record[1L] %in% the$plan$kind[c("solve", "selection")]) return(FALSE)
    if (record[1L] == the$plan$kind[["lookup"]]) return(TRUE)
    number <- the$plan$type[c("double", "integer", "logical")]
    for (about in graph$about[outside]) if (about[2L] || !about[1L] %in% number) return(FALSE)
    TRUE
}

## The stages and the steps of the block. `state` has one number for each
## operation: requested 1, done 2, fresh 4, declined 8, dropped 16.
xtx_plan_steps <- function(graph, state) {
    nodes <- graph$nodes
    value <- matrix(0, 6L, length(nodes))
    for (i in which(bitwAnd(state, 2L) > 0L)) value[, i] <- xtx_plan_value(nodes[[i]]$value)
    plan <- .Call(C_xtx_graph_plan, unlist(graph$records), as.integer(state), as.double(unlist(graph$about)), value)
    names(plan) <- c("stages", "steps")
    names(plan$steps) <- names(the$plan$step)[match(vapply(plan$steps, `[[`, 1L, 1L), the$plan$step)]
    plan$steps <- lapply(plan$steps, `[`, -1L)
    for (node in nodes[plan$steps[["constant"]] + 1L]) node$fun <- xtx_constant_varying
    plan
}

## The plan of a request, before anything runs.
xtx_plan_request <- function(graph, result) {
    roots <- unique(xtx_graph_refs(result, graph))
    state <- 2L * vapply(graph$nodes, function(x) x$done, NA)
    state[roots] <- state[roots] + 1L
    c(xtx_plan_steps(graph, state), list(state = state))
}

xtx_constant_varying <- function(x, stat, by, weights) {
    xtx_stat_extra(x, stat, by, weights, constant = TRUE)
}

## ---------------------------------------------------------------------------
## The steps that compute several operations. Each returns the values of its
## operations by number, or NULL when a kernel refuses the data. `get` gives
## the value of a number.
## ---------------------------------------------------------------------------

## The name of a response is that of the first operand that has one.
xtx_response_label <- function(x) {
    if (!xtx_graph_node(x)) return(colnames(x))
    if (!is.null(x$value)) return(colnames(x$value))
    for (a in if (x$op == "%*%") x$args[2L] else x$args) if (!is.null(l <- xtx_response_label(a))) return(l)
}

xtx_run_program <- function(ids, get, X, beta, off, k, roots) {
    b <- if (!is.na(beta)) as.double(get(beta))
    inputs <- lapply(ids[off + seq_len(k)], get)
    code <- matrix(ids[-seq_len(off + k)], ncol = 3L, byrow = TRUE)
    code[, -1L] <- code[, -1L] + 1L
    xtx_graph_tile_eval(X, b, code, inputs, roots)
}

## The plan gives parallel arrays of destinations, operations, roots and ranks.
xtx_step_panel <- function(ids, get, nodes) {
    if (!isTRUE(getOption("xtx.graph_tiles", TRUE))) return(NULL)
    X <- get(ids[1L])
    k <- ids[3L]
    m <- ids[4L]
    at <- 4L + seq_len(m)
    out <- ids[at]
    ops <- ids[at + m]
    roots <- ids[at + 2L * m]
    z <- xtx_run_program(ids, get, X, ids[2L], 4L + 4L * m, k, cbind(ops, roots))
    if (is.null(z)) return(NULL)
    cn <- colnames(X)
    kind <- the$plan$kind
    for (i in seq_len(m)) {
        op <- ops[i]
        if (op == kind[["cross"]] || op == kind[["product"]]) {
            yn <- xtx_response_label(nodes[[out[i] + 1L]]$args[[2L]])
            dim(z[[i]]) <- c(length(z[[i]]), 1L)
            if (op == kind[["cross"]]) dimnames(z[[i]]) <- list(cn, yn)
            else if (!is.null(yn)) dimnames(z[[i]]) <- list(NULL, yn)
        } else if (op != kind[["sum"]]) names(z[[i]]) <- cn
    }
    list(out, z)
}

## X'diag(h)X, X'g and a sum of expressions of the rows, in one pass.
xtx_step_rows <- function(ids, get, nodes) {
    if (!isTRUE(getOption("xtx.graph_tiles", TRUE))) return(NULL)
    X <- get(ids[4L])
    m <- ids[12L]
    at <- 12L + seq_len(m)
    off <- 12L + 3L * m
    ## A stored row result must preserve its host attributes. Defer custom
    ## attributes and labels from the response to ordinary arithmetic.
    if (m) for (id in ids[off + seq_len(ids[11L])]) {
        if (length(setdiff(names(attributes(get(id))), "dim"))) return(NULL)
    }
    z <- xtx_run_program(ids, get, X, ids[5L], off, ids[11L], ids[c(7L, 6L, 8L, at + m)] + 1L)
    if (is.null(z)) return(NULL)
    cn <- colnames(X)
    dimnames(z$rhs) <- list(cn, xtx_response_label(nodes[[ids[2L] + 1L]]$args[[2L]]))
    if (!is.null(z$gram)) dimnames(z$gram) <- list(cn, cn)
    if (ids[10L]) z$value <- as.integer(z$value)
    for (i in seq_len(m)) if (ids[at[i] + 2L*m] == 2L) {
        dim(z[[3L+i]]) <- c(nrow(X), 1L)
        label <- xtx_response_label(nodes[[ids[at[i]] + 1L]])
        if (!is.null(label)) dimnames(z[[3L+i]]) <- list(NULL, label)
    }
    xtx_step_values(ids[c(1:3, at)], z)
}

xtx_step_values <- function(ids, values) {
    keep <- ids >= 0L
    list(ids[keep], values[keep])
}

## Share X'WX and X'WY. Only form the augmented Gram when Y'WY is requested.
xtx_step_gram <- function(ids, get) {
    X <- get(ids[2L])
    w <- if (!is.na(ids[3L])) as.double(get(ids[3L]))
    parts <- matrix(ids[-(1:3)], 3L)
    of <- unique(parts[2L, ])
    ys <- lapply(of, get)
    Y <- if (length(ys) == 1L) ys[[1L]] else do.call(cbind, ys)
    if (!is.double(Y)) storage.mode(Y) <- "double"
    z <- xtx_gram_xty(X, Y, w, response_gram = any(parts[3L, ] != 0L))
    if (is.null(z)) return(NULL)
    last <- cumsum(vapply(ys, NCOL, 1L))
    values <- lapply(seq_len(ncol(parts)), function(k) {
        own <- parts[3L, k] != 0L
        if (length(ys) == 1L) return(if (own) z$yty else z$xty)
        i <- match(parts[2L, k], of)
        j <- seq.int(to = last[i], length.out = NCOL(ys[[i]]))
        yn <- colnames(ys[[i]])
        out <- if (own) z$yty[j, j, drop = FALSE] else z$xty[, j, drop = FALSE]
        dimnames(out) <- if (!own) list(colnames(X), yn) else if (!is.null(yn)) list(yn, yn)
        out
    })
    list(c(ids[1L], parts[1L, ]), c(list(z$xtx), values))
}

## Share the default solver only for ordinary dense doubles. A failed
## batch is retried in order to retain the original diagnostic and node.
xtx_step_solves <- function(nodes) {
    a <- nodes[[1L]]$args[[1L]]$value
    if (is.object(a) || !is.double(a) || !is.matrix(a) || !nrow(a) || ncol(a) != nrow(a)) return(NULL)
    rhs <- lapply(nodes, function(node) {
        b <- node$args[[2L]]
        if (xtx_graph_node(b)) b$value else b
    })
    valid <- function(b) !is.object(b) && is.double(b) && length(b) &&
        (is.null(dim(b)) || is.matrix(b)) && NROW(b) == nrow(a) && all(is.finite(b))
    if (!all(vapply(rhs, valid, NA)) || !all(is.finite(a))) return(NULL)
    tryCatch({
        z <- base::solve(a, do.call(cbind, lapply(rhs, unname)))
        if (!all(is.finite(z))) return(NULL)
        at <- 0L
        lapply(rhs, function(b) {
            cols <- at + seq_len(NCOL(b))
            at <<- at + NCOL(b)
            x <- z[, cols, drop = FALSE]
            if (is.matrix(b)) {
                if (!is.null(colnames(b))) colnames(x) <- colnames(b)
            } else {
                x <- stats::setNames(as.vector(x), colnames(a))
            }
            x
        })
    }, warning = function(w) NULL, error = function(e) NULL)
}

## diag(M %*% t(D)). Preserve the written left product, including any
## solves. Only the final multiplication contracts matching rows. Its
## second axis has no names because xtx_mult() removes design row names.
xtx_step_contraction <- function(ids, get) {
    M <- get(ids[2L])
    D <- get(ids[3L])
    if (!is.matrix(M) || is.object(M) || !is.numeric(M) || ncol(M) != ncol(D)) return(NULL)
    if (!is.double(M)) storage.mode(M) <- "double"
    if (!xtx_safe_product(M)) return(NULL)
    dense <- identical(D$path, "dense")
    bounded <- !dense && xtx_struct_ok(D)
    n <- min(nrow(M), nrow(D))
    out <- numeric(n)
    ones <- rep.int(1, ncol(D))
    step <- .Call(C_xtx_repair_rows, ncol(D))
    for (k in seq(1L, length.out = ceiling(n / step), by = step)) {
        rows <- k:min(n, k + step - 1)
        X <- if (dense) D$dense[rows, , drop = FALSE] else as.matrix(xtx_rows(D, rows, FALSE))
        if (!bounded && !xtx_safe_product(X)) return(NULL)
        ## Use the matrix product accumulator. The extended precision of
        ## rowSums can change the result of a cancelling dot product.
        out[rows] <- (M[rows, , drop = FALSE] * X) %*% ones
    }
    list(ids[1L], list(out))
}

## X b and diag(X V X').
xtx_step_predict <- function(ids, nodes) {
    fit <- nodes[[ids[1L] + 1L]]$args
    x <- xtx_graph_value(fit[[1L]])
    b <- xtx_graph_value(fit[[2L]])
    V <- xtx_graph_value(nodes[[ids[2L] + 1L]]$args[[2L]])
    p <- ncol(x)
    if (is.object(b) || !is.numeric(b) || length(b) != p || NCOL(b) != 1L || !all(is.finite(b)) ||
        is.object(V) || !is.matrix(V) || !is.numeric(V) || any(dim(V) != p) || !all(is.finite(V))) return(NULL)
    storage.mode(V) <- "double"
    z <- xtx_joint_prediction(x, as.double(b), V)
    if (is.null(z)) return(NULL)
    xb <- matrix(z$xb, ncol = 1L)
    if (!is.null(colnames(b))) colnames(xb) <- colnames(b)
    list(ids, list(xb, z$diag_xvxt))
}

## The same Gram matrix as another operation, or its diagonal.
xtx_step_copy <- function(ids, get, nodes) {
    G <- get(ids[2L])
    node <- nodes[[ids[1L] + 1L]]
    if (node$op == "[") {
        G <- do.call(`[`, c(list(G), node$args[-1L]))
    } else if (is.matrix(G) && node$op %in% c("gram_diagonal", "diag")) {
        G <- diag(G)
        if (!all(is.finite(G))) return(NULL)
    }
    list(ids[1L], list(G))
}

## Rectangular Gram readers. Keep indexing conventions in R. The planner
## combines the live readers of a single producer before any work runs.
xtx_selection_index <- function(a) {
    if (identical(a, quote(expr = ))) return(TRUE)
    typeof(a) %in% c("integer", "double") && is.null(attributes(a)) && length(a) &&
        all(is.finite(a) & a > 0 & a <= .Machine$integer.max & a == trunc(a))
}

xtx_step_selection <- function(ids, get, nodes) {
    x <- get(ids[1L])
    readers <- ids[-1L]
    keys <- lapply(nodes[readers + 1L], function(node) {
        args <- node$args
        list(i = if (!identical(args[[2L]], quote(expr = ))) as.integer(args[[2L]]),
             j = if (!identical(args[[3L]], quote(expr = ))) as.integer(args[[3L]]),
             drop = if (length(args) == 4L) args[[4L]] else TRUE)
    })
    p <- ncol(x)
    if (any(vapply(keys, function(k) any(c(k$i, k$j) > p), NA))) return(NULL)
    dn <- colnames(x)
    ## One rectangular kernel per shared axis. Never enlarge unrelated
    ## single cells into a Cartesian product.
    block <- function(i, j) {
        z <- xtx_gram_sel(x, cx = i, cy = j)
        dimnames(z) <- list(if (is.null(i)) dn else dn[i], if (is.null(j)) dn else dn[j])
        z
    }
    ## Symmetry lets row and column readers share the same axis.
    ## Use the native response kernel when the right side fits in one
    ## existing scratch block. Otherwise stream selected row entries.
    axes <- unique(unlist(lapply(keys, function(k) {
        if (is.null(k$i)) k$j else if (is.null(k$j)) k$i
    })))
    if (length(axes)) {
        fits <- length(axes) <= .Call(C_xtx_repair_rows, nrow(x))
        C <- if (fits && identical(x$path, "dense")) {
            crossprod(x$dense, x$dense[, axes, drop = FALSE])
        } else if (fits && xtx_struct_ok(x)) {
            crossprod(x, xtx_p_columns(x, axes))
        } else block(NULL, axes)
        dimnames(C) <- list(dn, dn[axes])
    }
    answers <- lapply(keys, function(k) {
        i <- k$i
        j <- k$j
        if (is.null(i)) return(C[, match(j, axes), drop = k$drop])
        if (is.null(j)) return(t(C[, match(i, axes), drop = FALSE])[, , drop = k$drop])
        if (all(j %in% axes)) return(C[i, match(j, axes), drop = k$drop])
        if (all(i %in% axes)) return(t(C[j, match(i, axes), drop = FALSE])[, , drop = k$drop])
        block(i, j)[, , drop = k$drop]
    })
    list(readers, answers)
}
