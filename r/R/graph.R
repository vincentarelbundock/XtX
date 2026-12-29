## Capture follows the dynamic extent of the block, including calls through
## ordinary functions in other namespaces. Suspend it when running kernels.
xtx_graph_context <- new.env(parent = emptyenv())
xtx_graph_context$current <- NULL

xtx_graph_block <- function(block, parent) {
    if (!is.null(xtx_graph_context$current)) stop("Cannot nest design_fuse() blocks.", call. = FALSE)
    graph <- new.env(parent = emptyenv())
    graph$nodes <- list()
    xtx_graph_context$current <- graph
    on.exit({
        xtx_graph_context$current <- NULL
        for (node in graph$nodes) {
            node$args <- node$value <- node$users <- node$inverse <- NULL
        }
        graph$nodes <- NULL
    })
    result <- eval(block, new.env(parent = parent))
    xtx_graph_run(graph, result)
}

#' @rdname design_fuse
#' @param x A result or list of results in a `design_fuse()` block.
#' @export
design_compute <- function(x) {
    force(x)
    graph <- xtx_graph_context$current
    if (is.null(graph)) {
        if (xtx_graph_node(x)) stop("Use the returned value of design_fuse().", call. = FALSE)
        return(x)
    }
    xtx_graph_run(graph, x)
}

#' @rdname design_fuse
#' @param details Include a preview of SQL for supported remote expressions.
#'   No queries are sent by the preview. Operations requiring unresolved
#'   inputs or unsupported by the preview are listed in `pending`.
#' @param analyze Execute and cache the requested results and report statements
#'   and the rows and approximate bytes of the data frames received by R.
#'   Implies `details = TRUE`. Source references and CTEs are counts in the SQL,
#'   not physical scans or guarantees about database materialization.
#' @export
design_explain <- function(x, details = FALSE, analyze = FALSE) {
    force(x)
    graph <- xtx_graph_context$current
    if (is.null(graph)) stop("Call design_explain() inside design_fuse().", call. = FALSE)
    checkmate::assert_flag(details)
    checkmate::assert_flag(analyze)
    ops <- xtx_graph_run(graph, x, explain = TRUE)
    if (details || analyze) xtx_inspect(graph, x, ops, analyze) else ops
}

xtx_defer <- function(op, args, scan = FALSE) {
    force(args)
    graph <- xtx_graph_context$current
    if (is.null(graph)) stop("Use a block's returned values outside design_fuse().", call. = FALSE)
    if (op == "%*%" && inherits(args[[1L]], "xtx_t")) scan <- TRUE
    xtx_graph_add(graph, op, get(op, mode = "function"), args, scan)
}

xtx_defer_cross <- function(call, args, env) {
    parsed <- xtx_crossprod_args(call, args, env)
    if (!is.null(parsed)) args <- Filter(Negate(is.null), parsed)
    xtx_defer("crossprod", args, TRUE)
}

#' @method crossprod xtx_graph_node
#' @export
crossprod.xtx_graph_node <- function(x, y = NULL, ...) {
    xtx_defer_cross(sys.call(), c(list(x), if (!missing(y)) list(y), list(...)), parent.frame())
}

#' @export
`%*%.xtx_graph_node` <- function(x, y) xtx_defer("%*%", list(x, y))

#' @export
chooseOpsMethod.xtx_graph_node <- function(x, y, mx, my, cl, reverse) TRUE

#' @export
Ops.xtx_graph_node <- function(e1, e2) {
    xtx_defer(.Generic, if (missing(e2)) list(e1) else list(e1, e2))
}

#' @export
Math.xtx_graph_node <- function(x, ...) xtx_defer(.Generic, list(x, ...))

#' @export
Summary.xtx_graph_node <- function(..., na.rm = FALSE) xtx_defer(.Generic, list(..., na.rm = na.rm), TRUE)

#' @export
mean.xtx_graph_node <- function(x, ...) xtx_defer("mean", list(x, ...), TRUE)

#' @export
solve.xtx_graph_node <- function(a, b, ...) {
    xtx_defer("solve", c(list(a), if (!missing(b)) list(b), list(...)))
}

#' @export
chol.xtx_graph_node <- function(x, ...) xtx_defer("chol", list(x, ...))

#' @export
t.xtx_graph_node <- function(x) xtx_defer("t", list(x))

## Base diag() asks for shape and dimnames before subsetting. Carry the
## axes of common matrix products so those questions need no database I/O.
xtx_graph_axes <- function(x) {
    if (xtx_graph_node(x)) return(x$axes)
    if (inherits(x, c("xtx_deferred_groups", "xtx_pending_remote"))) return(NULL)
    if (inherits(x, "xtx_groups")) return(list(n = c(x$n, x$G), dn = list(NULL, NULL)))
    if (inherits(x, "xtx_remote")) {
        return(list(n = c(xtx_nrows(x) %||% NA_real_, x$p), dn = list(NULL, x$colnames)))
    }
    if (xtx_is_column(x) && is.null(xtx_nrows(x))) return(NULL)
    if (!(xtx_is_any_design(x) || is.matrix(x))) return(NULL)
    list(n = dim(x), dn = dimnames(x) %||% list(NULL, NULL))
}

xtx_graph_shape <- function(op, args) {
    if (op %in% c("design_sweep", "group_standardize")) return(xtx_graph_axes(args[[1L]]))
    if (!op %in% c("crossprod", "solve", "%*%", "t", "*", "within_gram")) return(NULL)
    if (!length(args)) return(NULL)
    if (op == "*") {
        for (x in args) if (xtx_is_any_design(x)) return(xtx_graph_axes(x))
        return(NULL)
    }
    left <- xtx_graph_axes(args[[1L]])
    if (is.null(left)) return(NULL)
    swap <- function(m) list(n = rev(m$n), dn = rev(m$dn))
    if (op == "t") return(swap(left))
    if (op == "solve" && length(args) == 1L) return(swap(left))
    if (op == "within_gram" || (op == "crossprod" && (length(args) == 1L ||
        identical(names(args), c("x", "weights"))))) {
        return(list(n = rep(left$n[2L], 2L), dn = left$dn[c(2L, 2L)]))
    }
    if (length(args) != 2L || !is.null(names(args))) return(NULL)
    right <- xtx_graph_axes(args[[2L]])
    if (is.null(right)) return(NULL)
    if (op == "crossprod" || op == "solve") left <- swap(left)
    list(n = c(left$n[1L], right$n[2L]), dn = c(left$dn[1L], right$dn[2L]))
}

#' @export
dim.xtx_graph_node <- function(x) {
    n <- x$axes$n
    if (is.null(n) || anyNA(n)) dim(design_compute(x)) else n
}

#' @export
dimnames.xtx_graph_node <- function(x) x$axes$dn %||% dimnames(design_compute(x))

#' @export
is.matrix.xtx_graph_node <- function(x) !is.null(x$axes) || is.matrix(design_compute(x))

#' @export
`names<-.xtx_graph_node` <- function(x, value) {
    xtx_defer("names<-", list(x, value))
}

xtx_graph_node <- function(x) inherits(x, "xtx_graph_node")

## Only ordinary lists are containers. A design or a grouping may itself
## be a list with thousands of elements.
xtx_graph_refs <- function(x, graph) {
    if (xtx_graph_node(x)) {
        if (!identical(x$graph, graph)) stop("An operand belongs to another design_fuse() block.", call. = FALSE)
        return(x$id)
    }
    if (is.list(x) && !is.object(x)) return(unlist(lapply(x, xtx_graph_refs, graph = graph), use.names = FALSE))
    NULL
}

xtx_graph_value <- function(x) {
    if (is.list(x) && !is.object(x)) return(lapply(x, xtx_graph_value))
    if (xtx_graph_node(x)) x <- x$value
    x
}

xtx_graph_add <- function(graph, op, fun, args, scan = FALSE) {
    if (op == "/" && length(args) == 2L) {
        pair <- xtx_standardize_args(args[[1L]], args[[2L]])
        if (!is.null(pair)) {
            op <- "group_standardize"
            fun <- xtx_group_standardize
            args <- pair
        }
    }
    ## Fuse a lookup, subtraction and Gram without evaluating either
    ## row-sized intermediate. Other consumers still use the original nodes.
    if (op == "crossprod" && length(args) == 1L && xtx_graph_node(args[[1L]])) {
        z <- args[[1L]]
        if (z$op == "-" && length(z$args) == 2L) {
            x <- z$args[[1L]]
            rhs <- z$args[[2L]]
            if (xtx_graph_node(rhs) && rhs$op == "%*%" && inherits(rhs$args[[1L]], "xtx_deferred_groups")) {
                g <- rhs$args[[1L]]
                m <- rhs$args[[2L]]
                if (!is.null(attr(g, "group_cache")$G) && xtx_graph_node(m) &&
                    m$op == "design_statistic" && identical(m$args, list(x, "mean", g, NULL)) &&
                    (inherits(x, "xtx_remote") || xtx_is_column(x))) {
                    args <- list(x, g, m)
                    op <- "within_gram"
                    fun <- xtx_remote_within
                }
            }
            if (xtx_graph_node(rhs) && rhs$op == "%*%" && inherits(rhs$args[[1L]], "xtx_groups") &&
                !inherits(rhs$args[[1L]]$design, "xtx_remote") &&
                (inherits(x, "xtx_matrix") || (!is.object(x) && is.matrix(x) && is.numeric(x)))) {
                args <- c(list(x), rhs$args)
                op <- "within_gram"
                fun <- xtx_graph_within
            }
        }
    }
    ## Repeated lookups of the same result can use one join. Use the
    ## grouping cache's identity, without comparing the nodes' row data.
    lookup <- op == "%*%" && length(args) == 2L && inherits(args[[1L]], "xtx_deferred_groups") &&
        is.null(args[[1L]]$weights) && xtx_graph_node(args[[2L]])
    if (lookup) {
        cache <- attr(args[[1L]], "group_cache")
        for (old in args[[2L]]$users) {
            if (old$op == op && identical(attr(old$args[[1L]], "group_cache"), cache)) return(old)
        }
    }
    ## Reuse a pure expression with the same node arguments (e.g. e^2).
    ## Never compare the row data or the text of an unevaluated expression.
    if (op %in% c("^", "*", "+", "-", "/", "sum", "mean", "crossprod") && length(args) &&
        xtx_graph_node(args[[1L]]) && all(vapply(args, function(a) xtx_graph_node(a) ||
            (is.numeric(a) && !is.object(a) && length(a) == 1L), NA))) {
        for (old in args[[1L]]$users) {
            if (old$op == op && identical(old$args, args)) return(old)
        }
    }
    ## Repeated inverses of the same node are common in sandwich estimators.
    if (op == "solve" && length(args) == 1L && xtx_graph_node(args[[1L]])) {
        inv <- args[[1L]]$inverse
        if (!is.null(inv)) return(inv)
    }
    id <- length(graph$nodes) + 1L
    node <- list2env(list(id = id, op = op, fun = fun, args = args, graph = graph,
                          deps = unique(xtx_graph_refs(args, graph)), scan = scan, done = FALSE), parent = emptyenv())
    class(node) <- "xtx_graph_node"
    node$constant_group <- xtx_constant_group(op, args)
    if (op == "design_statistic" && identical(args[[2L]], "varying") &&
        xtx_graph_node(args[[1L]]) && !is.null(args[[1L]]$constant_group) &&
        inherits(args[[3L]], "xtx_deferred_groups") && is.null(args[[3L]]$weights) &&
        is.null(args[[4L]]) &&
        identical(args[[1L]]$constant_group, attr(args[[3L]], "group_cache"))) {
        node$fun <- xtx_constant_varying
    }
    node$axes <- xtx_graph_shape(op, args)
    graph$nodes[[id]] <- node
    if (lookup || (length(args) && xtx_graph_node(args[[1L]]))) {
        from <- if (lookup) args[[2L]] else args[[1L]]
        from$users <- c(from$users, list(node))
    }
    if (op == "solve" && length(args) == 1L && xtx_graph_node(args[[1L]])) args[[1L]]$inverse <- node
    node
}

xtx_graph_call <- function(node) {
    args <- xtx_graph_value(node$args)
    ## Division by a grouped matrix is column-wise. A single column
    ## remains a row scale, preserving the structured design.
    if (node$op == "/" && xtx_is_any_design(args[[1L]]) && xtx_graph_node(node$args[[2L]]) &&
        node$args[[2L]]$op == "%*%" && inherits(node$args[[2L]]$args[[1L]], "xtx_groups")) {
        if (xtx_ncols(args[[2L]]) > 1L) {
            args[[1L]] <- xtx_design_columns(args[[1L]])
        } else if (is.matrix(args[[2L]]) && !xtx_is_column(args[[2L]])) {
            args[[2L]] <- drop(args[[2L]])
        }
    }
    ## Use the grouped SQL Gram for crossprod(S, S) as for crossprod(S).
    if (node$op == "crossprod" && length(args) == 2L && inherits(args[[1L]], "xtx_group_stat") &&
        xtx_graph_node(node$args[[1L]]) && identical(node$args[[1L]], node$args[[2L]])) {
        args <- args[1L]
    }
    if (node$op == "*" && length(args) == 2L) {
        for (i in 1:2) {
            x <- args[[i]]
            if (is.matrix(x) && ncol(x) == 1L && inherits(args[[3L - i]], "xtx_matrix")) {
                args[[i]] <- drop(x)
            }
        }
    }
    ## Use the original key in grouped SQL even for a grouping made before
    ## entering the block. Matched groupings only support lookup.
    for (i in seq_along(args)) {
        if (identical(args[[i]], quote(expr = ))) next
        g <- args[[i]]
        if (inherits(g, "xtx_groups") && !is.null(attr(g, "xtx_key"))) {
            g$lazy_key <- attr(g, "xtx_key")
            args[[i]] <- g
        }
    }
    tryCatch({
        ## Keep lazy objects out of literal calls. Rlang inspects their
        ## dimensions when building a traceback, which can issue a query
        ## while the driver is still reporting an error on the same connection.
        call_args <- args
        for (i in seq_along(args)) {
            if (!identical(args[[i]], quote(expr = ))) call_args[[i]] <- substitute(args[[k]], list(k = i))
        }
        value <- do.call(node$fun, call_args)
        ## Refer to demeaned columns by name in subsequent sweeps.
        if (node$op == "-" && length(args) == 2L && xtx_is_column(value) &&
            xtx_graph_node(node$args[[2L]]) && node$args[[2L]]$op == "%*%" &&
            inherits(node$args[[2L]]$args[[1L]], "xtx_groups")) {
            value <- xtx_c_freeze(value)
        }
        value
    }, error = function(e) {
        stop(sprintf("design_fuse() operation %d (%s): %s", node$id, node$op, conditionMessage(e)), call. = FALSE)
    })
}

xtx_graph_run <- function(graph, result, explain = FALSE) {
    previous <- xtx_graph_context$current
    xtx_graph_context$current <- NULL
    on.exit(xtx_graph_context$current <- previous, add = TRUE)
    nodes <- graph$nodes
    roots <- unique(xtx_graph_refs(result, graph))
    if (!length(roots) && !explain) return(result)
    if (!length(nodes)) return(data.frame(id = integer(), operation = character(), stage = integer(), output = logical()))
    records <- lapply(nodes, function(x) {
        deps <- if (!x$done) x$deps
        c(as.integer(x$scan && !x$done) + 2L * (x$id %in% roots), length(deps), deps - 1L)
    })
    stages <- .Call(C_xtx_graph_stages, length(nodes), as.integer(unlist(records)))
    if (explain) {
        return(data.frame(id = seq_along(nodes), operation = vapply(nodes, function(x) x$op, ""),
                          stage = stages, output = seq_along(nodes) %in% roots))
    }
    live <- which(stages >= 0L & !vapply(nodes, function(x) x$done, NA))
    deps <- unlist(lapply(nodes[live], function(x) x$deps))
    uses <- tabulate(c(roots, deps), length(nodes))
    ## A requested group count can travel with a grouped reduction. Resolve
    ## terminal counts last, after the SQL results have populated the cache.
    counts <- live[vapply(nodes[live], function(x) x$op == "group_count" && !x$id %in% deps, NA)]
    if (length(counts)) {
        previous_counts <- xtx_graph_context$counts
        on.exit(xtx_graph_context$counts <- previous_counts, add = TRUE)
        xtx_graph_context$counts <- lapply(nodes[counts], function(x) attr(x$args[[1L]], "group_cache"))
        live <- setdiff(live, counts)
    }
    release <- function(x) {
        for (j in x$deps) {
            uses[j] <<- uses[j] - 1L
            if (!uses[j] && !nodes[[j]]$done) {
                dep <- nodes[[j]]
                dep$value <- NULL
            }
        }
    }
    ## A requested score matrix must cross the wire anyway. Keep that copy
    ## for its Gram, but leave the SQL expression available for lookups.
    scores <- vector("list", length(nodes))
    for (stage in sort(unique(stages[live]))) {
        batch <- nodes[live[stages[live] == stage]]
        if (stage %% 2L) {
            ## A local Gram and response can use the existing augmented
            ## structured Gram kernel, including its range checks.
            paired <- xtx_graph_pairs(batch)
            for (i in which(!paired)) {
                x <- batch[[i]]
                if (x$op != "crossprod" || !length(x$args)) next
                s <- x$args[[1L]]
                if (!xtx_graph_node(s) || !inherits(s$value, "xtx_group_stat")) next
                if (length(x$args) != 1L && !(length(x$args) == 2L && identical(s, x$args[[2L]]))) next
                if (!s$id %in% roots) next
                if (is.null(scores[[s$id]])) scores[[s$id]] <- as.matrix(s$value)
                x$value <- crossprod(scores[[s$id]])
                paired[i] <- TRUE
            }
            ## A Gram or a column sum in this stage supplies the row count.
            ## Read dimensions afterwards, before any dependent computation.
            dimensions <- vapply(batch, function(x) x$op == "remote_dim", NA)
            other <- which(!paired & !dimensions)
            values <- xtx_fuse(lapply(batch[other], function(x) {
                force(x)
                function() xtx_graph_call(x)
            }))
            for (i in seq_along(other)) {
                x <- batch[[other[i]]]
                x$value <- values[[i]]
            }
            for (x in batch[dimensions]) x$value <- xtx_graph_call(x)
            for (x in batch) release(x)
            values <- NULL
        } else {
            shared <- xtx_graph_solves(batch, stages)
            for (i in seq_along(batch)) {
                x <- batch[[i]]
                if (!shared[i]) x$value <- xtx_graph_call(x)
                release(x)
            }
        }
    }
    for (x in nodes[setdiff(roots, counts)]) {
        if (inherits(x$value, "xtx_group_stat")) {
            x$value <- if (is.null(scores[[x$id]])) as.matrix(x$value) else scores[[x$id]]
        }
        x$done <- TRUE
    }
    for (x in nodes[counts]) {
        x$value <- xtx_graph_call(x)
        x$done <- TRUE
    }
    xtx_graph_value(result)
}

## Independent solves of the same small matrix can use a single LAPACK
## factorization. Only combine plain positional calls whose inputs are
## available at stage entry. Keep specialized methods and options intact.
xtx_graph_solves <- function(batch, stages) {
    keys <- vapply(batch, function(x) {
        if (x$op != "solve" || !length(x$args) || length(x$args) > 2L ||
            !is.null(names(x$args)) || !xtx_graph_node(x$args[[1L]]) ||
            any(stages[x$deps] >= stages[x$id])) return(NA_integer_)
        x$args[[1L]]$id
    }, 0L)
    shared <- rep(FALSE, length(batch))
    for (idx in split(seq_along(batch), keys)) {
        if (length(idx) < 2L) next
        A <- batch[[idx[1L]]]$args[[1L]]$value
        if (is.object(A) || !is.matrix(A) || !is.double(A) || !nrow(A) || nrow(A) != ncol(A)) next
        rhs <- lapply(batch[idx], function(x) {
            if (length(x$args) == 2L) return(xtx_graph_value(x$args[[2L]]))
            eye <- diag(1, nrow(A))
            colnames(eye) <- rownames(A)
            eye
        })
        if (!all(vapply(rhs, function(b) !is.object(b) && is.double(b) && NCOL(b) > 0L &&
            (is.matrix(b) || is.null(dim(b))) && NROW(b) == nrow(A), NA))) next
        both <- solve(A, do.call(cbind, rhs))
        offset <- 0L
        for (j in seq_along(idx)) {
            b <- rhs[[j]]
            z <- both[, offset + seq_len(NCOL(b)), drop = FALSE]
            colnames(z) <- colnames(b)
            node <- batch[[idx[j]]]
            node$value <- if (is.null(dim(b))) z[, 1L] else z
            offset <- offset + NCOL(b)
        }
        shared[idx] <- TRUE
    }
    shared
}

xtx_graph_pairs <- function(batch) {
    paired <- rep(FALSE, length(batch))
    eligible <- vapply(batch, function(x) x$op == "crossprod" && is.null(names(x$args)) &&
        length(x$args) %in% 1:2 && inherits(x$args[[1L]], "xtx_matrix"), NA)
    counts <- vapply(batch, function(x) length(x$args), 0L)
    for (i in which(eligible & counts == 1L)) {
        a <- batch[[i]]
        D <- a$args[[1L]]
        for (j in which(eligible & counts == 2L & !paired)) {
            b <- batch[[j]]
            y <- xtx_graph_value(b$args[[2L]])
            if (!identical(b$args[[1L]], D) || is.object(y) || !is.double(y) ||
                NROW(y) != nrow(D) || length(dim(y)) > 2L || NCOL(y) != 1L) next
            pair <- xtx_gram_xty(D, y)
            a$value <- pair$xtx
            b$value <- pair$xty
            paired[c(i, j)] <- TRUE
            break
        }
    }
    paired
}

## Subtract before multiplying, including when the offsets are very large.
xtx_graph_within <- function(x, g, m) {
    n <- nrow(x)
    p <- ncol(x)
    if (!n || !p || n != g$n || !is.matrix(m) || !is.numeric(m) || !identical(dim(m), c(g$G, p)) ||
        !is.null(g$weights)) return(crossprod(x - g %*% m))
    xtx_groups_check(g, "g", na_ok = TRUE)
    out <- matrix(0, p, p, dimnames = if (!is.null(colnames(x))) list(colnames(x), colnames(x)))
    step <- .Call(C_xtx_repair_rows, p)
    for (start in seq.int(1L, n, by = step)) {
        rows <- seq.int(start, min(n, start + step - 1))
        z <- as.matrix(x[rows, , drop = FALSE]) - m[g$codes[rows], , drop = FALSE]
        out <- out + crossprod(z)
    }
    out
}

#' @export
as.matrix.xtx_graph_node <- function(x, ...) as.matrix(design_compute(x), ...)

#' @export
print.xtx_graph_node <- function(x, ...) {
    print(design_compute(x), ...)
    invisible(x)
}

#' @export
`[.xtx_graph_node` <- function(x, ...) {
    ## Keep missing indices (x[, 1]) as missing in the deferred call.
    call <- as.list(substitute(list(...)))[-1L]
    env <- parent.frame()
    args <- lapply(call, function(a) if (identical(a, quote(expr = ))) a else eval(a, env))
    ## Base ncol() uses dim(x)[2L]. The schema already gives that value.
    if (x$op == "remote_dim" && identical(args, list(2L))) return(as.double(x$args[[1L]]$p))
    xtx_defer("[", c(list(x), args))
}

#' @export
as.double.xtx_graph_node <- function(x, ...) as.double(design_compute(x), ...)

#' @export
as.vector.xtx_graph_node <- function(x, mode = "any") as.vector(design_compute(x), mode)

#' @export
length.xtx_graph_node <- function(x) {
    if (!is.null(x$axes)) prod(x$axes$n) else length(design_compute(x))
}

#' @export
cbind.xtx_graph_node <- xtx_cbind
