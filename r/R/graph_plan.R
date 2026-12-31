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
xtx_plan_kind <- function(op, args, graph) {
    n <- length(args)
    nms <- names(args)
    if (is.null(nms)) {
        if (op == "drop" && n == 1L) return(list("vector", args))
        ## Attach the dense role to the planner edge only. Base multiplication
        ## still sees the original matrix on refusal or when this result escapes.
        if (op == "*" && n == 2L && !is.null(graph$plain)) {
            j <- if (xtx_graph_node(args[[1L]])) 2L else 1L
            if (xtx_plain_matrix(args[[j]])) {
                d <- utils::gethash(graph$plain, args[[j]])
                if (!is.null(d)) return(list("row_scale", list(d, args[[3L-j]])))
            }
        }
        k <- if (n == 1L) xtx_plan_unary[op] else if (n == 2L) xtx_plan_binary[op] else NA
        if (!is.na(k)) return(list(k, args))
    }
    x <- if (n) args[[1L]]
    switch(op,
        "%*%" = {
            if (inherits(x, "xtx_t")) return(list("cross", list(x$design, args[[2L]])))
            if (inherits(args[[2L]], "xtx_t") && inherits(args[[2L]]$design, c("xtx_matrix", "xtx_sub"))) {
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
            ## Project a plain two-argument self product. Keep its reader
            ## distinct from crossprod(x), whose BLAS rounding can differ.
            if (n == 2L && is.null(args$weights) && !is.null(graph$plain) &&
                inherits(args$x, "xtx_matrix") && isTRUE(args$x$plain) && xtx_plain_matrix(args$y) &&
                identical(utils::gethash(graph$plain, args$y), args$x)) {
                cache <- args$x$cache
                if (is.null(cache$self)) {
                    d <- xtx_dense_design(args$y)
                    d$plain <- TRUE
                    cache$self <- d
                }
                return(list("gram", list(cache$self)))
            }
            w <- args$weights
            if (n == 3L && xtx_plan_number(graph, args$x) != xtx_plan_number(graph, args$y)) return(NULL)
            if (is.null(w) && !is.null(args$y)) list("cross", args[c("x", "y")]) else list("gram", c(args["x"], if (!is.null(w)) list(w)))
        },
        colSums = if (inherits(x, "xtx_matrix") && n == 3L && identical(args[[2L]], FALSE) &&
            (identical(args[[3L]], 1L) || identical(args[[3L]], 1))) list("colsum", args[1L]),
        `[` = if (xtx_graph_node(x) && !isTRUE(x$graph$compress) && xtx_selection_supported(args))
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

## The graph owns the keys and values until block exit. Key by reference
## so recognizing a repeated matrix never requires reading its contents.
xtx_plan_number <- function(graph, x) {
    if (xtx_graph_node(x)) return(x$id - 1L)
    ## Repeated literals need not have the same address. Intern bare
    ## scalar constants by value, preserving type and the sign of zero.
    key <- x
    if ((is.double(x) || is.integer(x) || is.logical(x)) && !is.object(x) &&
        length(x) == 1L && is.null(attributes(x))) {
        if (is.null(graph$constants)) graph$constants <- utils::hashtab("identical")
        ids <- graph$constants
        if (identical(x, -0, num.eq = FALSE)) key <- "-0"
    } else {
        if (is.null(graph$ids)) graph$ids <- utils::hashtab("address")
        ids <- graph$ids
    }
    id <- utils::gethash(ids, key)
    if (!is.null(id)) return(id)
    about <- xtx_plan_value(x, graph) # (numbers the parts of a scaled design)
    i <- length(graph$outside) + 1L
    graph$outside[i] <- list(x)
    graph$about[[i]] <- about
    utils::sethash(ids, key, -i)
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
    kind <- xtx_plan_kind(op, args, graph)
    if (is.null(kind)) return(c(0L, scan, length(deps), deps))
    operands <- kind[[2L]]
    inputs <- integer(length(operands))
    for (i in seq_along(operands)) inputs[i] <- xtx_plan_number(graph, operands[[i]])
    inputs <- c(inputs, deps[match(deps, inputs, 0L) == 0L])
    c(the$plan$kind[[kind[[1L]]]], scan, length(inputs), inputs)
}

## All record readers go through here. Only an independent first host
## operation may be pending. Number its operands before any later ones.
xtx_plan_records <- function(graph) {
    if (!is.null(graph$pending_scan)) {
        node <- graph$nodes[[1L]]
        graph$records[[1L]] <- xtx_plan_record(graph, node$op, node$args, graph$pending_scan)
        graph$pending_scan <- NULL
    }
    graph$records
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
## operation: requested 1, done 2, fresh 4, declined 8, dropped 16,
## keep a streamed product 32.
xtx_plan_steps <- function(graph, state) {
    nodes <- graph$nodes
    ## Records are append-only. Reuse the flat request across retries and
    ## invalidate it when capture continues after an intermediate result.
    flat <- graph$flat
    if (is.null(flat) || flat$n != length(nodes)) {
        flat <- list(n = length(nodes), records = unlist(xtx_plan_records(graph), use.names = FALSE),
                     outside = as.double(unlist(graph$about, use.names = FALSE)))
        graph$flat <- flat
    }
    done <- which(bitwAnd(state, 2L) > 0L)
    value <- NULL
    if (length(done)) {
        value <- matrix(0, 6L, length(nodes))
        for (i in done) value[, i] <- xtx_plan_value(nodes[[i]]$value)
    }
    plan <- .Call(C_xtx_graph_plan, flat$records, as.integer(state), flat$outside, value)
    names(plan) <- c("stages", "steps")
    for (node in nodes[plan$steps[["constant"]] + 1L]) node$fun <- xtx_constant_varying
    plan
}

## The plan of a request, before anything runs.
xtx_plan_request <- function(graph, result, roots = unique(xtx_graph_refs(result, graph))) {
    force(roots) # Evaluating result can add nodes before state is sized.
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
## Follow a shared expression once per lookup. A later step may have
## materialized a value, so the visited set belongs to this lookup only.
xtx_response_label <- function(x, seen = new.env(parent = emptyenv())) {
    if (!xtx_graph_node(x)) return(colnames(x))
    if (!is.null(x$value)) return(colnames(x$value))
    key <- as.character(x$id)
    if (!is.null(seen[[key]])) return(NULL)
    seen[[key]] <- TRUE
    for (a in if (x$op == "%*%") x$args[2L] else x$args) if (!is.null(l <- xtx_response_label(a, seen))) return(l)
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
    plain <- inherits(X, "xtx_matrix") && isTRUE(X$plain)
    off <- 4L + 4L * m
    ## A deferred response has no materialized dimnames. Decline a
    ## labelled input if its column label might flow through arithmetic.
    if (plain && any(vapply(nodes[out + 1L], function(node)
        length(node$args) > 1L && xtx_graph_node(node$args[[2L]]), NA))) {
        for (id in ids[off + seq_len(k)]) if (!is.null(dimnames(get(id)))) return(NULL)
        if (!is.na(ids[2L]) && !is.null(dimnames(get(ids[2L])))) return(NULL)
    }
    z <- xtx_run_program(ids, get, X, ids[2L], off, k, cbind(ops, roots))
    if (is.null(z)) return(NULL)
    cn <- colnames(X)
    kind <- the$plan$kind
    for (i in seq_len(m)) {
        op <- ops[i]
        if (op == kind[["cross"]] || op == kind[["product"]]) {
            ## A requested drop(X %*% b) shares the prediction register.
            ## Restore its labels as a matrix before applying base drop.
            vector <- op == kind[["product"]] && ids[at[i] + 3L * m] == 1L
            node <- nodes[[out[i] + 1L]]
            if (vector) node <- node$args[[1L]]
            y <- node$args[[2L]]
            dim(z[[i]]) <- c(length(z[[i]]), 1L)
            if (plain) {
                axis <- if (op == kind[["cross"]]) 2L else 1L
                rhs <- if (!xtx_graph_node(y)) dimnames(y)
                dn <- c((dimnames(X$dense) %||% list(NULL, NULL))[axis],
                        (rhs %||% list(NULL, NULL))[2L])
                if (!is.null(dn[[1L]]) || !is.null(dn[[2L]])) dimnames(z[[i]]) <- dn
            } else {
                yn <- xtx_response_label(y)
                if (op == kind[["cross"]]) dimnames(z[[i]]) <- list(cn, yn)
                else if (!is.null(yn)) dimnames(z[[i]]) <- list(NULL, yn)
            }
            if (vector) z[[i]] <- drop(z[[i]])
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
    plain <- isTRUE(X$plain)
    ## A named response or live row with labels may inherit dimensions
    ## from either arithmetic operand. Preserve the host's precedence.
    if (plain && m && !is.null(rownames(X))) return(NULL)
    if (plain && !is.na(ids[5L]) && !is.null(dimnames(get(ids[5L])))) return(NULL)
    if (m || plain) for (id in ids[off + seq_len(ids[11L])]) {
        if (length(setdiff(names(attributes(get(id))), "dim"))) return(NULL)
    }
    z <- xtx_run_program(ids, get, X, ids[5L], off, ids[11L], ids[c(7L, 6L, 8L, at + m)] + 1L)
    if (is.null(z)) return(NULL)
    cn <- colnames(X)
    if (plain) {
        if (!is.null(cn)) {
            dimnames(z$rhs) <- c(dimnames(X$dense)[2L], list(NULL))
            if (!is.null(z$gram)) dimnames(z$gram) <- dimnames(X$dense)[c(2L, 2L)]
        }
    } else {
        dimnames(z$rhs) <- list(cn, xtx_response_label(nodes[[ids[2L] + 1L]]$args[[2L]]))
        if (!is.null(z$gram)) dimnames(z$gram) <- list(cn, cn)
    }
    if (ids[10L]) z$value <- as.integer(z$value)
    for (i in seq_len(m)) if (ids[at[i] + 2L*m] == 2L) {
        dim(z[[3L+i]]) <- c(nrow(X), 1L)
        label <- xtx_response_label(nodes[[ids[at[i]] + 1L]])
        if (!is.null(label)) dimnames(z[[3L+i]]) <- list(NULL, label)
    }
    out <- ids[c(1:3, at)]
    keep <- out >= 0L
    list(out[keep], z[keep])
}

## Pack each response once. Only requested response squares have destinations,
## in the same order as the corresponding columns of Y.
xtx_step_gram <- function(ids, get) {
    X <- get(ids[2L])
    w <- if (!is.na(ids[3L])) as.double(get(ids[3L]))
    parts <- matrix(ids[-(1:3)], 3L)
    of <- unique(parts[2L, ])
    ys <- lapply(of, get)
    Y <- if (length(ys) == 1L) ys[[1L]] else do.call(cbind, ys)
    if (!is.double(Y)) storage.mode(Y) <- "double"
    own <- parts[3L, ] != 0L
    width <- vapply(ys, NCOL, 1L)
    first <- cumsum(width) - width
    if (any(own)) {
        want <- which(of %in% parts[2L, own])
        squares <- rbind(first[want], width[want])
    } else squares <- NULL
    z <- xtx_gram_xty(X, Y, w, squares)
    if (is.null(z)) return(NULL)
    index <- match(parts[2L, ], of)
    if (any(own)) {
        slot <- match(index, want)
        for (i in seq_along(want)) {
            yn <- colnames(ys[[want[i]]])
            if (!is.null(yn)) dimnames(z$squares[[i]]) <- list(yn, yn)
        }
    }
    values <- lapply(seq_len(ncol(parts)), function(k) {
        if (own[k]) return(z$squares[[slot[k]]])
        if (length(ys) == 1L) return(z$xty)
        i <- index[k]
        out <- z$xty[, first[i] + seq_len(width[i]), drop = FALSE]
        dimnames(out) <- list(colnames(X), colnames(ys[[i]]))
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

## diag(M %*% t(D)). A private M = D %*% V can be produced a block
## at a time. Keep the written multiplication order even for asymmetric V.
xtx_project_rows <- function(x, b, V) {
    ## Compute only the projected columns active in this row. Preserve
    ## both product orders, including with a symmetric but cancelling V.
    cols <- NULL
    if (xtx_is_sub(x)) {
        cols <- xtx_sub_cols(x)
        ## The parent product combines repeated columns in parent order.
        if (is.unsorted(cols, strictly = TRUE)) return(NULL)
        x <- xtx_sub_of(x)
    }
    if (is.null(cols) && !xtx_is_comb(x) && !xtx_quad_sparse_rows(x, ordered = TRUE)) {
        return(NULL)
    }
    J <- as_jac(x)
    if (!jac_kernel_ok(J) || !xtx_safe_product(V) || !xtx_design_bounded(x)) return(NULL)
    if (is.null(cols) && !xtx_is_comb(x)) {
        z <- .Call(C_xtx_contract_predict, x, b, V, the$table_cap, design_threads(), TRUE)
        if (!is.null(z)) return(z)
    }
    .Call(C_xtx_jac_predict, J, cols, b, V, NULL, design_threads())
}

xtx_step_contraction <- function(ids, get, stream = FALSE) {
    D <- get(if (stream) ids[2L] else ids[3L])
    if (!inherits(D, c("xtx_matrix", "xtx_sub")) || xtx_is_remote(D)) return(NULL)
    M <- get(if (stream) ids[3L] else ids[2L])
    p <- ncol(D)
    if (is.object(M) || !is.matrix(M) || !is.numeric(M) || ncol(M) != p ||
        (stream && nrow(M) != p)) return(NULL)
    if (!is.double(M)) storage.mode(M) <- "double"
    sub <- xtx_is_sub(D)
    combined <- sub || xtx_is_comb(D)
    dense <- !combined && identical(D$path, "dense")
    bounded <- !combined && !dense && xtx_struct_ok(D, sums = TRUE)
    if (stream && (!dense || (is.double(D$dense) && identical(getOption("matprod"), "default")))) {
        ## The tile kernels form each block of D V in ordinary product
        ## order and consume it immediately, including for mixed designs.
        if (dense) {
            if (!xtx_safe_product(D$dense)) return(NULL)
            z <- .Call(C_xtx_dense_quad, D$dense, M, design_threads())
        } else {
            if (!bounded && !combined) return(NULL)
            z <- xtx_project_rows(D, NULL, M)$diag_xvxt
            if (is.null(z) && !combined) z <- .Call(C_xtx_stream, D, M, design_threads())
        }
        if (is.null(z)) return(NULL)
        if (isTRUE(D$plain)) names(z) <- rownames(D$dense)
        return(list(ids[1L], list(z)))
    }
    if (!xtx_safe_product(M)) return(NULL)
    n <- if (stream) nrow(D) else min(nrow(M), nrow(D))
    out <- numeric(n)
    ones <- rep.int(1, p)
    step <- .Call(C_xtx_repair_rows, p)
    for (k in seq(1L, length.out = ceiling(n / step), by = step)) {
        rows <- k:min(n, k + step - 1)
        X <- if (dense) D$dense[rows, , drop = FALSE] else if (sub) as.matrix(D[rows, ]) else
            as.matrix(xtx_rows(D, rows, FALSE))
        if (!bounded && !xtx_safe_product(X)) return(NULL)
        left <- if (stream) X %*% M else M[rows, , drop = FALSE]
        if (stream && !xtx_safe_product(left)) return(NULL)
        ## Use the matrix product accumulator. The extended precision of
        ## rowSums can change the result of a cancelling dot product.
        out[rows] <- (left * X) %*% ones
    }
    if (isTRUE(D$plain)) names(out) <- rownames(D$dense)
    list(ids[1L], list(out))
}

## X b and diag(X V X').
xtx_step_predict <- function(ids, nodes, get) {
    fit <- nodes[[ids[1L] + 1L]]$args
    x <- xtx_graph_value(fit[[1L]])
    b <- xtx_graph_value(fit[[2L]])
    projected <- length(ids) == 3L
    V <- if (projected) get(ids[3L]) else xtx_graph_value(nodes[[ids[2L] + 1L]]$args[[2L]])
    p <- ncol(x)
    if (is.object(b) || !is.numeric(b) || length(b) != p || NCOL(b) != 1L || !all(is.finite(b)) ||
        is.object(V) || !is.matrix(V) || !is.numeric(V) || any(dim(V) != p) || !all(is.finite(V))) return(NULL)
    storage.mode(V) <- "double"
    z <- if (projected) {
        if (!xtx_safe_product(b)) return(NULL)
        xtx_project_rows(x, as.double(b), V)
    } else xtx_joint_prediction(x, as.double(b), V)
    if (is.null(z)) return(NULL)
    xb <- matrix(z$xb, ncol = 1L)
    if (!is.null(colnames(b))) colnames(xb) <- colnames(b)
    list(ids[1:2], list(xb, z$diag_xvxt))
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

## Only unambiguous indices enter the planner. Let ordinary subsetting
## handle negative, logical, missing and out-of-range indices and classes.
xtx_selection_index <- function(a, single = FALSE) {
    if (identical(a, quote(expr = ))) return(!single)
    if (is.object(a) || !length(a)) return(FALSE)
    if (!is.null(dim(a)) && !(single && is.matrix(a) && ncol(a) == 2L)) return(FALSE)
    if (is.character(a)) return((!single || is.matrix(a)) && !anyNA(a) && all(nzchar(a)))
    typeof(a) %in% c("integer", "double") &&
        all(is.finite(a) & a > 0 & a <= .Machine$integer.max & a == trunc(a))
}

xtx_selection_supported <- function(args) {
    n <- length(args)
    nm <- names(args)
    if (!is.null(nm)) {
        if (!identical(nm, c(rep.int("", n - 1L), "drop")) ||
            !(identical(args[[n]], FALSE) || identical(args[[n]], TRUE))) return(FALSE)
        n <- n - 1L
    }
    if (n == 2L) return(xtx_selection_index(args[[2L]], TRUE))
    if (n != 3L) return(FALSE)
    xtx_selection_index(args[[2L]]) && xtx_selection_index(args[[3L]]) &&
        !(identical(args[[2L]], quote(expr = )) && identical(args[[3L]], quote(expr = )))
}

## Collapse symmetric duplicate coordinates without flattening the indices
## into a potentially inexact double or building a Cartesian product.
xtx_selection_pairs <- function(x, i, j, diagonal = FALSE) {
    structured <- xtx_struct_ok(x)
    if (identical(x$path, "dense")) {
        x <- x$dense
        if (!is.double(x)) storage.mode(x) <- "double"
    }
    .Call(C_xtx_gram_pairs, x, i, j, structured, design_threads(), diagonal)
}

xtx_step_selection <- function(ids, get, nodes) {
    x <- get(ids[1L])
    readers <- ids[-1L]
    p <- ncol(x)
    dn <- colnames(x)
    ## A trailing diagonal reader can share the moment pass for scattered
    ## entries. Whole axes and rectangles keep their specialized routes.
    last <- length(readers)
    diagonal <- nodes[[readers[last] + 1L]]$op %in% c("diag", "gram_diagonal")
    if (diagonal) readers <- readers[-last]
    finish <- function(d = NULL) {
        if (isTRUE(x$plain)) {
            labels <- names(dimnames(x$dense))[c(2L, 2L)]
            for (i in seq_along(answers)) if (is.matrix(answers[[i]])) {
                if (is.null(dn)) dimnames(answers[[i]]) <- NULL
                else if (!is.null(labels)) names(dimnames(answers[[i]])) <- labels
            }
        }
        if (!diagonal) return(list(readers, answers))
        if (is.null(d)) d <- gram_diagonal(x) else names(d) <- dn
        list(ids[-1L], c(answers, list(d)))
    }
    index <- function(a) {
        if (identical(a, quote(expr = ))) return(NULL)
        if (is.character(a)) match(a, dn) else as.integer(a)
    }
    keys <- lapply(nodes[readers + 1L], function(node) {
        args <- node$args
        if (length(args) == 2L || length(args) == 3L && !is.null(names(args))) {
            a <- args[[2L]]
            if (is.matrix(a)) return(list(i = index(a[, 1L]), j = index(a[, 2L]), pair = TRUE))
            a <- as.integer(a) - 1L
            return(list(i = a %% p + 1L, j = a %/% p + 1L, pair = TRUE))
        }
        list(i = index(args[[2L]]), j = index(args[[3L]]),
             drop = if (length(args) == 4L) args[[4L]] else TRUE)
    })
    if (any(vapply(keys, function(k) {
        v <- c(k$i, k$j)
        anyNA(v) || any(v > p)
    }, NA))) return(NULL)
    ## Resolve selectors here, then let the shared core compare each
    ## distinct rectangle with a full Gram before expanding coordinates.
    dense <- identical(x$path, "dense")
    strategy <- function(nr, nc, axes = FALSE) {
        .Call(C_xtx_selection_strategy, nrow(x), p, nr, nc, axes, dense, !dense && xtx_struct_ok(x))
    }
    project <- function(route, u, v) {
        if (route == "product") {
            if (!dense) return(crossprod(x, xtx_p_columns(x, v)))
            left <- if (is.null(u)) x$dense else x$dense[, u, drop = FALSE]
            return(crossprod(left, x$dense[, v, drop = FALSE]))
        }
        if (route == "pairs") {
            if (is.null(u)) u <- seq_len(p)
            z <- xtx_selection_pairs(x, rep.int(u, length(v)), rep(v, each = length(u)))
            return(matrix(z, length(u)))
        }
        xtx_gram_sel(x, cx = u, cy = v)
    }
    for (s in seq_along(keys)) {
        k <- keys[[s]]
        if (isTRUE(k$pair) || is.null(k$i) || is.null(k$j)) next
        u <- unique(k$i)
        v <- unique(k$j)
        route <- strategy(length(u), length(v))
        if (route == "full") return(NULL)
        keys[[s]] <- c(k, list(u = u, v = v, route = route))
    }
    ## A row and the corresponding column use one response.
    axes <- unique(unlist(lapply(keys, function(k) {
        if (is.null(k$i)) k$j else if (is.null(k$j)) k$i
    })))
    if (length(axes)) {
        route <- strategy(p, length(axes), TRUE)
        if (route == "full") return(NULL)
        C <- project(route, NULL, axes)
        dimnames(C) <- list(dn, dn[axes])
    }
    ## Whole columns can supply rows and rectangles in either orientation.
    ## A lone rectangle can keep its specialized kernel. Combine all other
    ## requests into one vector of coordinates, including partial overlaps.
    answers <- vector("list", length(keys))
    pending <- logical(length(keys))
    for (s in seq_along(keys)) {
        k <- keys[[s]]
        i <- k$i
        j <- k$j
        if (is.null(i)) {
            answers[[s]] <- C[, match(j, axes), drop = k$drop]
        } else if (is.null(j)) {
            answers[[s]] <- t(C[, match(i, axes), drop = FALSE])[, , drop = k$drop]
        } else if (!isTRUE(k$pair) && all(j %in% axes)) {
            answers[[s]] <- C[i, match(j, axes), drop = k$drop]
        } else if (!isTRUE(k$pair) && all(i %in% axes)) {
            answers[[s]] <- t(C[j, match(i, axes), drop = FALSE])[, , drop = k$drop]
        } else {
            pending[s] <- TRUE
        }
    }
    pending <- which(pending)
    if (!length(pending)) return(finish())
    coords <- keys[pending]
    if (length(coords) == 1L && !isTRUE(coords[[1L]]$pair)) {
        k <- coords[[1L]]
        u <- k$u
        v <- k$v
        if ((!diagonal || k$route != "pairs") && !any(u %in% axes) && !any(v %in% axes)) {
            z <- project(k$route, u, v)
            dimnames(z) <- list(dn[u], dn[v])
            answers[[pending]] <- z[match(k$i, u), match(k$j, v), drop = k$drop]
            return(finish())
        }
    }
    ## Expand only explicit Cartesian requests. Paired and linear readers
    ## already have one i and j per requested cell.
    coords <- lapply(coords, function(k) {
        if (isTRUE(k$pair)) return(k)
        list(i = rep.int(k$i, length(k$j)), j = rep(k$j, each = length(k$i)))
    })
    i <- unlist(lapply(coords, `[[`, "i"), use.names = FALSE)
    j <- unlist(lapply(coords, `[[`, "j"), use.names = FALSE)
    out <- numeric(length(i))
    if (length(axes)) {
        a <- match(i, axes)
        b <- match(j, axes)
        ia <- !is.na(a)
        ib <- !is.na(b)
        out[ia] <- C[cbind(j[ia], a[ia])]
        out[ib] <- C[cbind(i[ib], b[ib])]
        need <- which(!ia & !ib)
    } else need <- seq_along(i)
    d <- NULL
    if (length(need)) {
        if (length(need) > .Machine$integer.max || !identical(x$path, "dense") && !kernel_ok(x)) return(NULL)
        z <- xtx_selection_pairs(x, i[need], j[need], diagonal)
        if (is.list(z)) {
            d <- z[[2L]]
            z <- z[[1L]]
        }
        out[need] <- z
    }
    pos <- 0L
    for (a in seq_along(pending)) {
        s <- pending[a]
        k <- keys[[s]]
        n <- length(coords[[a]]$i)
        z <- out[pos + seq_len(n)]
        pos <- pos + n
        if (!isTRUE(k$pair)) {
            dim(z) <- c(length(k$i), length(k$j))
            dimnames(z) <- list(dn[k$i], dn[k$j])
            z <- z[, , drop = k$drop]
        }
        answers[[s]] <- z
    }
    finish(d)
}
