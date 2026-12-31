## The block that records (`current`), if any. It is suspended while the
## kernels run, and while a block calls a function that needs ordinary
## values (`paused`, see fuse_block.R).
xtx_graph_context <- new.env(parent = emptyenv())
xtx_graph_context$current <- NULL
xtx_graph_context$paused <- NULL

xtx_graph_block <- function(block, parent, compress = FALSE) {
    entry <- xtx_block_code(block, parent)
    graph <- new.env(hash = FALSE, parent = emptyenv())
    graph$nodes <- graph$records <- graph$outside <- graph$about <- list()
    graph$shared <- new.env(parent = emptyenv())
    graph$compress <- compress
    old <- list(xtx_graph_context$current, xtx_graph_context$paused)
    xtx_graph_context$current <- graph
    xtx_graph_context$paused <- NULL
    on.exit({
        xtx_graph_context$current <- old[[1L]]
        xtx_graph_context$paused <- old[[2L]]
        for (node in graph$nodes) {
            node$args <- node$value <- NULL
        }
        graph$nodes <- graph$outside <- graph$shared <- NULL
        graph$ids <- graph$constants <- graph$plain <- NULL
    })
    scope <- new.env(hash = FALSE, parent = xtx_block_scope(entry, parent))
    result <- eval(entry$made, scope)
    if (entry$functions && length(graph$nodes)) {
        ## (`parent`, the frame around the block, has no deferred value)
        seen <- utils::hashtab("identical")
        xtx_block_first("", parent, seen)
        xtx_block_release(result, seen)
    }
    xtx_graph_run(graph, result, final = TRUE)
}

## stats::plogis() that takes nodes of a block and remote columns.
xtx_plogis <- function(q, location = 0, scale = 1, lower.tail = TRUE, log.p = FALSE) {
    args <- list(q, location, scale, lower.tail, log.p)
    graph <- xtx_graph_context$current
    if (!is.null(graph) && any(vapply(args, xtx_graph_node, NA))) {
        if (identical(args[-1L], list(0, 1, TRUE, FALSE))) args <- args[1L]
        return(xtx_graph_add(graph, "plogis", xtx_plogis, args))
    }
    if (!any(vapply(args, xtx_is_column, NA))) {
        return(stats::plogis(q, location, scale, lower.tail, log.p))
    }
    one <- function(v) is.numeric(v) && length(v) == 1L && is.finite(v)
    if (!isFALSE(log.p) || !one(location) || !one(scale) || scale <= 0) {
        stop(
            "plogis() of a remote column: `location` and `scale` must be numbers, `scale` positive, and `log.p` FALSE.",
            call. = FALSE
        )
    }
    if (location != 0 || scale != 1) q <- (q - location) / scale
    if (!isTRUE(lower.tail)) q <- -q
    fr <- unclass(q)$frame
    xtx_column_name(xtx_column(fr, xtx_sql_fn("plogis", xtx_column_arith(q))), unclass(q)$cn)
}

#' @rdname design_fuse
#' @param x A result or list of results in a `design_fuse()` block.
#' @export
design_compute <- function(x) {
    force(x)
    graph <- xtx_graph_context$current
    if (is.null(graph)) {
        if (!xtx_graph_node(x)) return(x)
        graph <- xtx_graph_context$paused
        if (is.null(graph)) stop("Use the returned value of design_fuse().", call. = FALSE)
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
    if (is.null(graph)) {
        ## A function of the block that another function calls: at once.
        graph <- xtx_graph_context$paused
        if (is.null(graph)) stop("Use a block's returned values outside design_fuse().", call. = FALSE)
        xtx_graph_context$current <- graph
        on.exit(xtx_graph_context$current <- NULL)
        node <- xtx_defer(op, args, scan)
        return(xtx_graph_run(graph, node))
    }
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
    if (xtx_graph_node(x)) {
        ## Most results are consumed directly. Only infer axes if a reader
        ## needs them, and remember even an unknown shape.
        if (!exists("axes", x, inherits = FALSE)) x$axes <- xtx_graph_shape(x$op, x$args)
        return(x$axes)
    }
    if (inherits(x, c("xtx_deferred_groups", "xtx_pending_remote"))) return(NULL)
    if (inherits(x, "xtx_groups")) return(list(n = c(x$n, x$G), dn = list(NULL, NULL)))
    if (inherits(x, "xtx_remote")) {
        return(list(n = c(xtx_nrows(x) %||% NA_real_, x$p), dn = list(NULL, x$colnames)))
    }
    if (xtx_is_column(x) && is.null(xtx_nrows(x))) return(NULL)
    if (!(xtx_is_any_design(x) || is.matrix(x))) return(NULL)
    plain <- !is.object(x) || (inherits(x, "xtx_matrix") && isTRUE(x$plain))
    list(n = dim(x), dn = dimnames(x) %||% list(NULL, NULL), plain = plain)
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
    swap <- function(m) list(n = rev(m$n), dn = rev(m$dn), plain = m$plain)
    if (op == "t") return(swap(left))
    if (op == "solve" && isTRUE(left$plain)) left$dn <- unname(left$dn)
    if (op == "solve" && length(args) == 1L) return(swap(left))
    if (op == "within_gram" || (op == "crossprod" && (length(args) == 1L ||
        identical(names(args), c("x", "weights"))))) {
        return(list(n = rep(left$n[2L], 2L), dn = left$dn[c(2L, 2L)], plain = left$plain))
    }
    if (length(args) != 2L || !is.null(names(args))) return(NULL)
    right <- xtx_graph_axes(args[[2L]])
    if (is.null(right)) return(NULL)
    if (op == "crossprod" || op == "solve") left <- swap(left)
    plain <- isTRUE(left$plain) && isTRUE(right$plain)
    dn <- c(left$dn[1L], right$dn[2L])
    if (plain && op == "solve") dn <- unname(dn)
    list(n = c(left$n[1L], right$n[2L]), dn = dn, plain = plain)
}

#' @export
dim.xtx_graph_node <- function(x) {
    n <- xtx_graph_axes(x)$n
    if (is.null(n) || anyNA(n)) dim(design_compute(x)) else n
}

#' @export
dimnames.xtx_graph_node <- function(x) {
    axes <- xtx_graph_axes(x)
    dn <- axes$dn
    if (is.null(dn)) return(dimnames(design_compute(x)))
    ## Base products omit dimnames when neither axis has labels.
    if (isTRUE(axes$plain) && is.null(dn[[1L]]) && is.null(dn[[2L]])) return(NULL)
    dn
}

#' @export
is.matrix.xtx_graph_node <- function(x) !is.null(xtx_graph_axes(x)) || is.matrix(design_compute(x))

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

xtx_graph_add <- function(graph, op, fun, args, scan = FALSE, host_leaf = FALSE) {
    if (op %in% c("sum", "crossprod") && length(args) && xtx_graph_node(args[[1L]])) {
        cell <- xtx_cell_reduction(op, args)
        if (!is.null(cell)) {
            op <- if (op == "sum") "cell_sum" else "cell_gram"
            fun <- xtx_cell_reduce
            args <- cell
        }
    }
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
            if (xtx_graph_node(rhs) && rhs$op == "%*%" && inherits(rhs$args[[1L]], "xtx_groups") &&
                !inherits(rhs$args[[1L]]$design, "xtx_remote") &&
                (inherits(x, "xtx_matrix") || (!is.object(x) && is.matrix(x) && is.numeric(x)))) {
                args <- c(list(x), rhs$args)
                op <- "within_gram"
                fun <- xtx_graph_within
            }
        }
    }
    key <- record <- NULL
    ## A host leaf has no graph operands to share. Keep the node for
    ## aliases and later consumers, but encode it only if a plan is needed.
    if (!host_leaf || length(graph$nodes)) {
        if (!is.null(graph$pending_scan)) xtx_plan_records(graph)
        record <- xtx_plan_record(graph, op, args, scan)
        if (xtx_plan_shared(graph, record)) {
            key <- paste(c(op, record), collapse = " ")
            old <- graph$shared[[key]]
            if (!is.null(old)) return(old)
        }
    }
    id <- length(graph$nodes) + 1L
    node <- list2env(list(id = id, op = op, fun = fun, args = args, graph = graph, done = FALSE,
                          host_leaf = host_leaf), parent = emptyenv())
    class(node) <- "xtx_graph_node"
    graph$nodes[[id]] <- node
    if (is.null(record)) graph$pending_scan <- scan else graph$records[[id]] <- record
    if (!is.null(key)) graph$shared[[key]] <- node
    node
}

xtx_graph_grouped <- c("crossprod", "[", "/", "within_gram", "cell_gram", "cell_sum", "group_standardize",
                       "sparse_product")

xtx_graph_call <- function(node) {
    if (node$host_leaf) return(do.call(node$fun, node$args))
    args <- xtx_graph_value(node$args)
    if (node$op == "/" && length(args) == 2L && xtx_graph_node(node$args[[2L]]) &&
        node$args[[2L]]$op == "crossprod" && inherits(node$args[[2L]]$args[[1L]], "xtx_groups") &&
        (inherits(args[[1L]], "dgCMatrix") || inherits(args[[1L]], "xtx_group_stat") ||
         (is.matrix(args[[1L]]) && ncol(args[[1L]]) > 1L))) {
        return(xtx_sparse_divide(args[[1L]], args[[2L]]))
    }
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
    ## Statistics by group stay in the database for the operations that read
    ## them there. The others need the numbers.
    if (!node$op %in% xtx_graph_grouped && !(length(args) && inherits(args[[1L]], "xtx_groups"))) {
        for (i in seq_along(args)) {
            if (inherits(args[[i]], "xtx_group_stat")) args[[i]] <- as.matrix(args[[i]])
        }
    }
    ## Use the grouped SQL Gram for crossprod(S, S) as for crossprod(S).
    if (node$op == "crossprod" && length(args) == 2L && inherits(args[[1L]], "xtx_group_stat") &&
        xtx_graph_node(node$args[[1L]]) && identical(node$args[[1L]], node$args[[2L]])) {
        args <- args[1L]
    }
    ## Use the original key in grouped SQL even for a grouping made before
    ## entering the block. Matched groupings only support lookup.
    for (i in seq_along(args)) {
        if (identical(args[[i]], quote(expr = ))) next
        g <- args[[i]]
        if (inherits(g, "xtx_deferred_groups")) {
            g$lazy <- TRUE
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
        if (!is.null(node$graph$plain)) stop(e)
        stop(sprintf("design_fuse() operation %d (%s): %s", node$id, node$op, conditionMessage(e)), call. = FALSE)
    })
}

xtx_graph_run <- function(graph, result, explain = FALSE, final = FALSE) {
    context <- xtx_graph_context
    previous <- context$current
    context$current <- NULL
    on.exit(context$current <- previous, add = TRUE)
    nodes <- graph$nodes
    roots <- unique(xtx_graph_refs(result, graph))
    if (!length(roots) && !explain) return(result)
    if (!length(nodes)) return(data.frame(id = integer(), operation = character(), stage = integer(), output = logical()))
    requested <- seq_along(nodes) %in% roots
    if (explain) {
        plan <- xtx_plan_request(graph, result, roots)
        graph$tiled <- any(c("rows", "panel") %in% names(plan$steps))
        return(data.frame(id = seq_along(nodes), operation = vapply(nodes, function(x) x$op, ""),
                          stage = plan$stages, output = requested))
    }
    if (isTRUE(graph$compress)) {
        plan <- xtx_plan_request(graph, result, roots)
        live <- which(plan$stages >= 0L & plan$state < 2L)
        return(xtx_compressed_graph(nodes, live, roots, result))
    }
    counts <- context$counts
    on.exit(context$counts <- counts, add = TRUE)
    ## No consumer or sibling needs a schedule. Preserve the normal
    ## operation error context and cache a result only after success.
    if (!is.null(graph$pending_scan) && is.null(xtx_fusing$todo)) {
        node <- nodes[[1L]]
        if (!node$done) {
            node$value <- xtx_graph_call(node)
            node$done <- TRUE
        }
        return(xtx_graph_value(result))
    }
    kept <- done <- vapply(nodes, function(x) x$done, NA)
    ## At an intermediate force a later statement can still read a value
    ## computed on the way to the requested result. Preserve it until the
    ## block ends so its computation and warnings are not replayed.
    retain <- !final && (!is.null(graph$plain) || any(vapply(graph$outside, inherits, NA, "xtx_matrix")))
    declined <- integer(length(nodes))
    dropped <- logical(length(nodes))
    ## A requested score matrix must cross the wire anyway. Keep that copy
    ## for its Gram, but leave the SQL expression available for lookups.
    scores <- vector("list", length(nodes))
    collect <- function(i) {
        x <- nodes[[i]]$value
        if (!inherits(x, "xtx_group_stat")) return(x)
        if (is.null(scores[[i]])) scores[[i]] <<- as.matrix(x)
        scores[[i]]
    }
    get <- function(i) if (i < 0L) graph$outside[[-i]] else nodes[[i + 1L]]$value
    set <- function(i, value) {
        x <- nodes[[i]]
        x$value <- value
        if (retain) x$done <- TRUE
        done[i] <<- TRUE
    }
    repeat {
        ask <- FALSE
        ready <- integer()
        state <- (requested | kept) + 2L * done + 4L * (done & !kept) + declined + 16L * dropped
        plan <- xtx_plan_steps(graph, state)$steps
        for (s in seq_along(plan)) {
            step <- names(plan)[s]
            ids <- plan[[s]]
            at <- ids + 1L # (the places in `nodes`)
            if (!step %in% c("rows", "panel", "gram", "predict", "copy", "selection", "contraction", "stream")) {
                switch(step,
                    again = ask <- TRUE,
                    counts = context$counts <- lapply(
                        Filter(function(x) x$op == "group_count", nodes[at]),
                        function(x) attr(x$args[[1L]], "group_cache")
                    ),
                    solve = {
                        ans <- xtx_step_solves(nodes[at])
                        for (k in seq_along(at)) {
                            set(at[k], if (is.null(ans)) xtx_graph_call(nodes[[at[k]]]) else ans[[k]])
                        }
                        ans <- NULL
                    },
                    call = set(at, xtx_graph_call(nodes[[at]])),
                    diagonal = set(at[1L], gram_diagonal(get(ids[2L]), if (!is.na(ids[3L])) get(ids[3L]))),
                    scores = for (k in seq(1L, length(at), 2L)) {
                        if (!inherits(nodes[[at[k + 1L]]]$value, "xtx_group_stat")) next
                        set(at[k], crossprod(collect(at[k + 1L])))
                        ready <- c(ready, at[k])
                    },
                    together = {
                        at <- setdiff(at, ready)
                        ## Ordinary host calls cannot submit queries. Execute
                        ## them directly without setting up a query queue.
                        if (is.null(xtx_fusing$todo) && !is.null(graph$plain) &&
                            all(vapply(nodes[at], function(x) x$host_leaf, NA))) {
                            for (i in at) set(i, xtx_graph_call(nodes[[i]]))
                            next
                        }
                        values <- xtx_fuse(lapply(nodes[at], function(x) {
                            force(x)
                            function() xtx_graph_call(x)
                        }))
                        for (k in seq_along(at)) set(at[k], values[[k]])
                        values <- NULL
                    },
                    drop = if (!retain) {
                        for (x in nodes[at]) x$value <- NULL
                        done[at] <- FALSE
                        dropped[at] <- TRUE
                    },
                    collect = for (i in at) {
                        x <- nodes[[i]]
                        x$value <- collect(i)
                        x$done <- TRUE
                    }
                )
                next
            }
            several <- switch(step,
                stream = xtx_step_contraction(ids, get, stream = TRUE),
                contraction = xtx_step_contraction(ids, get),
                selection = xtx_step_selection(ids, get, nodes),
                panel = xtx_step_panel(ids, get, nodes),
                rows = xtx_step_rows(ids, get, nodes),
                gram = xtx_step_gram(ids, get),
                predict = xtx_step_predict(ids, nodes, get),
                copy = xtx_step_copy(ids, get, nodes)
            )
            if (is.null(several)) {
                ## The rest of the plan needs these: run them apart.
                own <- switch(step,
                    ## Invalid indices need ordinary subsetting. A trailing
                    ## diagonal reader can still use its own kernel.
                    selection = which(vapply(nodes[at[-1L]], function(node) node$op == "[", NA)) + 1L,
                    panel = 4L + seq_len(ids[4L]),
                    rows = c(1:3, 12L + seq_len(ids[12L])),
                    predict = if (length(ids) == 3L) 1L else 1:2, 1L
                )
                target <- at[own[ids[own] >= 0L]]
                ## A failed stream can still contract a materialized left product.
                declined[target] <- bitwOr(declined[target], if (step == "stream") 32L else 8L)
                ask <- TRUE
                break
            }
            for (k in seq_along(several[[1L]])) set(several[[1L]][k] + 1L, several[[2L]][[k]])
            trace <- context$inspect
            if (step %in% c("rows", "panel") && !is.null(trace)) trace$tiled <- TRUE
        }
        if (!ask) break
    }
    xtx_graph_value(result)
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
    ## Keep missing indices (x[, 1]) as missing in the deferred call. The
    ## others may come through the `...` of another function: ask for the
    ## values of the arguments, not for those of their names here.
    args <- as.list(substitute(list(...)))[-1L]
    env <- parent.frame()
    for (i in seq_along(args)) {
        if (identical(args[[i]], quote(expr = ))) next
        a <- args[[i]]
        v <- if (is.name(a)) tryCatch(...elt(i), error = function(e) {
            ## (an argument of a function, itself missing)
            if (isTRUE(tryCatch(eval(call("missing", a), env), error = function(e) FALSE))) quote(expr = ) else stop(e)
        }) else ...elt(i)
        args[i] <- list(v)
    }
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
    if (!is.null(xtx_graph_axes(x))) prod(dim(x)) else length(design_compute(x))
}

#' @export
cbind.xtx_graph_node <- xtx_cbind
