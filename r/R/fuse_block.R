## One statement grammar for compiled functions and braced blocks. The
## caller decides how to bind each local and interpret the final expression.
xtx_statements <- function(code, head_of, bind) {
    if (head_of(code) != "{") return(code)
    if (length(code) < 2L) stop("Expected a final expression.")
    for (i in seq_len(length(code) - 2L)) {
        stmt <- code[[i + 1L]]
        if (!head_of(stmt) %in% c("<-", "=") || length(stmt) != 3L || !is.symbol(stmt[[2L]])) {
            stop("Only simple local assignments may precede the result.")
        }
        bind(as.character(stmt[[2L]]), stmt[[3L]])
    }
    code[[length(code)]]
}

xtx_block_summaries <- c("sum", "min", "max", "range", "prod", "any", "all")
xtx_block_adapters <- c(
    xtx_block_summaries,
    "tcrossprod", "colSums", "colMeans", "diag", "drop", "unname", "c", "as.vector",
    "as.numeric", "as.double", "solve", "rowsum", "[["
)
xtx_block_calls <- c(
    xtx_block_adapters, "(", "list", "[", "$", ":", "plogis", "design_groups", "design_columns",
    "+", "-", "*", "/", "^", "%%", "%/%", "==", "!=", "<", ">", "<=", ">=", "&", "|", "!",
    "%*%", "crossprod", "cbind", "dim", "nrow", "ncol", "NROW", "NCOL", "dimnames", "rownames", "colnames",
    "is.matrix", "length", "design_statistic", "gram_diagonal", "quadratic_diagonal", "design_sweep",
    "design_compute", "design_explain", "identity", "force", "invisible",
    "abs", "sign", "sqrt", "floor", "ceiling", "trunc", "round", "signif", "exp", "log", "expm1", "log1p", "log2",
    "log10", "cos", "sin", "tan", "cospi", "sinpi", "tanpi", "acos", "asin", "atan", "cosh", "sinh", "tanh",
    "acosh", "asinh", "atanh", "lgamma", "gamma", "digamma", "trigamma", "cumsum", "cumprod", "cummax", "cummin",
    "mean", "chol", "t"
)

## Most operations dispatch directly. These calls can instead inspect a
## node as an R environment, or only dispatch on their first argument.
xtx_block_adapter <- function(op, f) {
    force(op)
    force(f)
    function(...) {
        args <- list(...)
        if (!any(vapply(args, xtx_graph_node, TRUE))) return(f(...))
        if (op %in% xtx_block_summaries) {
            if (xtx_graph_node(args[[1L]])) return(f(...))
            return(xtx_defer(op, args, TRUE))
        }
        xtx_defer(op, args, op %in% c("colSums", "colMeans", "rowsum"))
    }
}

## A materialized object cannot be indexed by a graph node. Preserve
## missing indices (X[keep, ]) and evaluate each supplied index only once.
xtx_block_subset <- function(x, ...) {
    if (xtx_graph_node(x)) return(x[...])
    args <- as.list(substitute(list(...)))[-1L]
    for (i in seq_along(args)) {
        if (identical(args[[i]], quote(expr = ))) next
        value <- ...elt(i)
        if (xtx_graph_node(value)) value <- design_compute(value)
        args[i] <- list(value)
    }
    xtx_call_values(`[`, c(list(x), args))
}

## Keep lazy values out of literal calls. Inspecting a driver's traceback
## can otherwise trigger a second query while the first one is failing.
xtx_call_values <- function(fun, args) {
    refs <- args
    for (i in seq_along(args)) {
        if (!identical(args[[i]], quote(expr = ))) refs[[i]] <- substitute(args[[k]], list(k = i))
    }
    do.call(fun, refs)
}

## Never expose the environment used to represent a pending operation.
xtx_block_dollar <- function(x, name) {
    if (xtx_graph_node(x)) x <- design_compute(x)
    do.call("$", list(quote(x), as.character(substitute(name))))
}

## Inspect binding locations before reading values. Attached Matrix
## supplies standard S4 generics for several otherwise base operations.
xtx_trusted_binding <- function(name, e) {
    if (identical(e, emptyenv()) || bindingIsActive(name, e)) return(FALSE)
    if (identical(e, baseenv()) || identical(e, asNamespace("base"))) return(TRUE)
    for (package in if (name == "plogis") "stats" else c("Matrix", "XtX")) {
        attached <- paste0("package:", package)
        if (identical(e, asNamespace(package)) ||
            (attached %in% search() && identical(e, as.environment(attached)))) return(TRUE)
    }
    FALSE
}

## Check the entire block before capture. No source transformation, helper
## rebinding, or inspection of the caller's suspended arguments.
xtx_block_scope <- function(block, parent) {
    scope <- new.env(parent = parent)
    head_of <- function(x) {
        if (!is.call(x) || !is.symbol(x[[1L]])) stop("Expected a direct function call.")
        as.character(x[[1L]])
    }
    check <- function(x) {
        if (!is.call(x)) {
            if (identical(x, quote(...))) stop("Supply block inputs by name.")
            return()
        }
        op <- head_of(x)
        if (!op %in% xtx_block_calls) {
            stop("Move `", op, "` outside design_fuse(). Blocks accept straight-line algebra.")
        }
        if (!exists(op, scope, inherits = FALSE)) {
            e <- parent
            while (!identical(e, emptyenv()) && !exists(op, e, inherits = FALSE)) e <- parent.env(e)
            if (!xtx_trusted_binding(op, e)) stop("Masked function in design_fuse(): ", op)
            f <- get(op, e, mode = "function", inherits = FALSE)
            scope[[op]] <- switch(op,
                plogis = xtx_plogis,
                `[` = xtx_block_subset,
                `$` = xtx_block_dollar,
                if (op %in% xtx_block_adapters) xtx_block_adapter(op, f) else f
            )
        }
        for (i in seq_along(x)[-1L]) if (!identical(x[[i]], quote(expr = ))) check(x[[i]])
    }
    last <- xtx_statements(block, head_of, function(name, rhs) check(rhs))
    check(last)
    ## A local numeric named c still finds the adapter in function position.
    new.env(parent = scope)
}
