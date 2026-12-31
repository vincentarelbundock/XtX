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

xtx_block_adapters <- c(
    "tcrossprod", "colSums", "colMeans", "diag", "drop", "unname", "c", "as.vector",
    "as.numeric", "as.double", "solve", "rowsum"
)
xtx_block_calls <- c(
    xtx_block_adapters, "(", "list", "[", "[[", "$", ":", "plogis", "design_groups", "design_columns",
    "+", "-", "*", "/", "^", "%%", "%/%", "==", "!=", "<", ">", "<=", ">=", "&", "|", "!",
    "%*%", "crossprod", "cbind", "dim", "nrow", "ncol", "NROW", "NCOL", "dimnames", "rownames", "colnames",
    "is.matrix", "length", "design_statistic", "gram_diagonal", "quadratic_diagonal", "design_sweep",
    "design_compute", "design_explain", "identity", "force", "invisible",
    "abs", "sign", "sqrt", "floor", "ceiling", "trunc", "round", "signif", "exp", "log", "expm1", "log1p", "log2",
    "log10", "cos", "sin", "tan", "cospi", "sinpi", "tanpi", "acos", "asin", "atan", "cosh", "sinh", "tanh",
    "acosh", "asinh", "atanh", "lgamma", "gamma", "digamma", "trigamma", "cumsum", "cumprod", "cummax", "cummin",
    "sum", "min", "max", "range", "prod", "any", "all", "mean", "chol", "t"
)

## Most operations dispatch directly. These calls can instead inspect a
## node as an R environment, or only dispatch on their first argument.
xtx_block_adapter <- function(op, f) {
    force(op)
    force(f)
    function(...) {
        args <- list(...)
        if (!any(vapply(args, xtx_graph_node, TRUE))) return(f(...))
        xtx_defer(op, args, op %in% c("colSums", "colMeans", "rowsum"))
    }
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
            f <- get(op, parent, mode = "function")
            expected <- if (op == "plogis") stats::plogis else get(op, mode = "function", envir = environment(xtx_block_scope))
            if (!identical(f, expected)) stop("Masked function in design_fuse(): ", op)
            if (op == "plogis") scope[[op]] <- xtx_plogis
            if (op %in% xtx_block_adapters) scope[[op]] <- xtx_block_adapter(op, f)
        }
        for (i in seq_along(x)[-1L]) if (!identical(x[[i]], quote(expr = ))) check(x[[i]])
    }
    last <- xtx_statements(block, head_of, function(name, rhs) check(rhs))
    check(last)
    scope
}
