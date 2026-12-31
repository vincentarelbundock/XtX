## The operations of a block as numbers, for the planner of the core
## (xtx_plan() in core/plan.c), which decides what to run, in what order and
## in which pass over the rows.

## The numbers are those of xtx_core.h, read by name when the package loads
## (the$plan).

xtx_new_graph <- function() {
    graph <- new.env(hash = FALSE, parent = emptyenv())
    graph$nodes <- graph$records <- graph$outside <- graph$about <- list()
    graph$shared <- new.env(parent = emptyenv())
    graph
}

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
        gram_diagonal = list("gram_diagonal", c(args[1L], if (!is.null(args[[2L]])) args[2L])),
        quadratic_diagonal = list("quadratic", args),
        sum = if (identical(nms, c("", "na.rm")) && identical(args[[2L]], FALSE)) list("sum", args[1L]),
        mean = if (n == 1L) list("mean", args),
        t = if (n == 1L) list("transpose", args),
        solve = if (n == 1L && is.null(nms)) list("inverse", args),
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
    xtx_plan_input(graph, xtx_plan_value(x, graph), x)
}

## A prepared input has a descriptor but no value until execution.
xtx_plan_input <- function(graph, about, x = NULL) {
    force(about) # number the parts of a scaled design before the design itself
    i <- length(graph$outside) + 1L
    graph$outside[i] <- list(x)
    graph$about[[i]] <- about
    -i
}

## What the planner knows of a value: its type, dimensions, rows and columns,
## and the numbers of the design and the weights of a scaled design.
xtx_plan_value <- function(x, graph = NULL) {
    other <- numeric(6L)
    if (isTRUE(getOption("xtx.sql_rows", FALSE))) {
        ## Zero is the common symbolic row count. Never ask DuckDB for n.
        if (xtx_sql_row_design(x)) return(c(the$plan$type[["design"]], 2, 0, x$p, 0, 0))
        if (xtx_is_column(x) && !is.null(xtx_sql_row_column(x))) return(c(the$plan$type[["double"]], 1, 0, 1, 0, 0))
    }
    if (inherits(x, "xtx_matrix")) {
        d <- dim(x)
        if (!d[1L] || !d[2L] || d[1L] > .Machine$integer.max) return(other)
        if (!xtx_is_comb(x)) return(c(the$plan$type[[if (identical(x$path, "dense")) "dense" else "design"]], 2, d, 0, 0))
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

## A block also keeps the R call in case a kernel declines the operation.
xtx_plan_record <- function(graph, op, args, scan, fun) {
    refs <- unique(xtx_graph_refs(args, graph))
    deps <- refs - 1L
    kind <- xtx_plan_kind(op, args)
    operands <- kind[[2L]]
    inputs <- integer(length(operands))
    for (i in seq_along(operands)) inputs[i] <- xtx_plan_number(graph, operands[[i]])
    inputs <- c(inputs, deps[match(deps, inputs, 0L) == 0L])
    id <- xtx_plan_emit(graph, kind[[1L]], inputs, scan, op) + 1L
    if (id <= length(graph$nodes)) return(graph$nodes[[id]])
    node <- list2env(list(id = id, op = op, fun = fun, args = args, refs = refs, graph = graph, done = FALSE), parent = emptyenv())
    class(node) <- "xtx_graph_node"
    graph$nodes[[id]] <- node
    node
}

## A closed function has pure, numbered operands. A block also supplies
## the original host operation, which can depend on mutable outside data.
xtx_plan_emit <- function(graph, kind, inputs, scan = FALSE, op = NULL) {
    record <- c(if (is.null(kind)) 0L else the$plan$kind[[kind]], scan, length(inputs), inputs)
    id <- length(graph$records)
    if (is.null(op) || xtx_plan_shared(graph, record)) {
        key <- paste(c(op, record), collapse = " ")
        old <- graph$shared[[key]]
        if (!is.null(old)) return(old)
        graph$shared[[key]] <- id
    }
    graph$records[[id + 1L]] <- record
    id
}

## An operation of a known kind on results and numbers, or the lookup of a
## result by group: a second one is the first.
xtx_plan_shared <- function(graph, record) {
    inputs <- record[-(1:3)]
    outside <- -inputs[inputs < 0L]
    if (!record[1L] || length(outside) == length(inputs)) return(FALSE)
    if (record[1L] == the$plan$kind[["lookup"]]) return(TRUE)
    number <- the$plan$type[c("double", "integer", "logical")]
    for (about in graph$about[outside]) if (about[2L] || !about[1L] %in% number) return(FALSE)
    TRUE
}

## The stages and the steps of the block. `state` has one number for each
## operation: requested 1, done 2.
xtx_plan_steps <- function(graph, state = NULL) {
    nodes <- graph$nodes
    value <- numeric()
    if (!is.null(state)) {
        state <- as.integer(state)
        value <- matrix(0, 6L, length(nodes))
        for (i in which(bitwAnd(state, 2L) > 0L)) value[, i] <- xtx_plan_value(nodes[[i]]$value)
    }
    plan <- .Call(C_xtx_graph_plan, unlist(graph$records), state, as.double(unlist(graph$about)), value)
    names(plan) <- c("stages", "steps")
    names(plan$steps) <- names(the$plan$step)[match(vapply(plan$steps, `[[`, 1L, 1L), the$plan$step)]
    plan$steps <- lapply(plan$steps, `[`, -1L)
    for (node in nodes[plan$steps[["constant"]] + 1L]) node$fun <- xtx_constant_varying
    plan
}

## The plan of a request, before anything runs.
xtx_plan_request <- function(graph, result, roots = unique(xtx_graph_refs(result, graph))) {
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

## A rows step names its input designs and columns, then the reductions
## in output order. Each six-integer record is one column of results.
xtx_row_code <- function(ids) {
    nd <- ids[1L]
    nc <- ids[2L]
    nr <- ids[3L]
    start <- 3L + nd + nc
    list(designs = ids[3L + seq_len(nd)], columns = ids[3L + nd + seq_len(nc)],
         results = matrix(ids[start + seq_len(6L * nr)], 6L),
         ops = ids[-seq_len(start + 6L * nr)])
}

xtx_primitive <- function(X, op, value, Y = NULL) {
    designs <- if (is.null(Y)) list(X) else list(X, Y)
    code <- the$plan$primitive[[op]]
    xtx_run_rows(code, designs, if (length(code$columns)) list(value) else list(), allow_overflow = op == "weighted")[[1L]]
}

## Selection happens once. An outer product names the grouped results
## it needs, in the same compact order for the local and SQL executors.
xtx_run_rows <- function(code, designs, columns, selected = NULL, by = NULL, then = NULL, block = FALSE, allow_overflow = FALSE) {
    if (!is.null(then)) {
        results <- then$results[, selected, drop = FALSE]
        operands <- then$inputs[results[2:3, ] + 1L]
        selected <- unique(operands)
        results[2:3, ] <- match(operands, selected) - 1L
        then$results <- results
    }
    if (!is.null(selected)) code$results <- code$results[, selected, drop = FALSE]
    if (inherits(designs[[1L]], "xtx_remote")) {
        if (block && !isTRUE(getOption("xtx.sql_rows", FALSE))) return(NULL)
        return(xtx_run_sql_rows(code, designs, columns, by, then, block))
    }
    if (block) for (X in designs) {
        if (xtx_is_sub(X) || !(inherits(X, "xtx_matrix") || is.matrix(X) && is.double(X))) return(NULL)
    }
    groups <- if (is.null(by)) 1L else length(by$keys)
    z <- .Call(C_xtx_graph_tiles, designs, columns, code$ops, as.integer(code$results),
               design_threads(), by$codes, groups, allow_overflow)
    if (is.null(z) || is.null(by)) return(z)
    if (!is.null(then)) return(xtx_run_rows(then, z, list()))
    xtx_row_results(z, code$results, by$widths, by$keys)
}

## Grouped native outputs are matrices with one flattened result per row.
## DuckDB supplies the same columns together in a single data frame.
xtx_row_results <- function(z, results, widths, keys = NULL) {
    dims <- lapply(seq_len(ncol(results)), function(i) {
        axes <- results[2:3, i]
        unname(widths[axes[axes >= 0L] + 1L])
    })
    groups <- if (!is.null(keys)) length(keys)
    if (is.data.frame(z)) {
        ends <- cumsum(vapply(dims, prod, 0))
        if (nrow(z) != (groups %||% 1L) || ncol(z) != ends[length(ends)]) {
            stop("Unexpected DuckDB reduction dimensions.")
        }
        values <- as.double(unlist(z, use.names = FALSE))
        if (any(!is.finite(values))) stop("Non-finite result in DuckDB reduction.")
        dim(values) <- dim(z)
        z <- lapply(seq_along(ends), function(i) {
            j <- seq.int(to = ends[i], length.out = prod(dims[[i]]))
            values[, j, drop = FALSE]
        })
    }
    for (i in seq_along(z)) {
        shape <- c(groups, dims[[i]])
        dim(z[[i]]) <- if (length(shape) > 1L) shape
    }
    if (is.null(keys)) z else c(list(keys), z)
}

xtx_step_rows <- function(code, get, nodes) {
    if (!isTRUE(getOption("xtx.graph_tiles", TRUE))) return(NULL)
    designs <- lapply(code$designs, get)
    z <- xtx_run_rows(code, designs, lapply(code$columns, get), block = TRUE)
    if (is.null(z)) return(NULL)
    ## The name of a response is that of the first operand that has one.
    label <- function(x) {
        if (!xtx_graph_node(x)) return(colnames(x))
        if (!is.null(x$value)) return(colnames(x$value))
        for (a in if (x$op == "%*%") x$args[2L] else x$args) if (!is.null(l <- label(a))) return(l)
    }
    for (i in seq_along(z)) {
        result <- code$results[, i]
        left <- result[2L] + 1L
        right <- result[3L] + 1L
        if (!left) {
            if (result[6L]) z[[i]] <- as.integer(z[[i]])
        } else if (!right) {
            yn <- label(nodes[[result[1L] + 1L]]$args[[2L]])
            z[[i]] <- matrix(z[[i]], ncol = 1L, dimnames = list(colnames(designs[[left]]), yn))
        } else {
            dimnames(z[[i]]) <- list(colnames(designs[[left]]), colnames(designs[[right]]))
        }
    }
    z
}
