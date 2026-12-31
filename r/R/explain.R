## A preview asks the usual kernels for SQL and stops at the database
## boundary. Never invent an input for later stages (e.g. a fitted beta).
xtx_preview_queries <- function(D, sql) {
    trace <- xtx_graph_context$inspect
    if (is.null(trace) || trace$analyze) return(invisible(NULL))
    for (q in sql) xtx_trace_statement(trace, xtx_db_sql(xtx_con(D), q))
    stop("SQL captured", call. = FALSE)
}

xtx_trace_statement <- function(trace, sql, result = NULL) {
    count <- function(pattern) {
        hits <- gregexpr(pattern, sql, perl = TRUE, ignore.case = TRUE)[[1L]]
        if (hits[1L] == -1L) 0L else length(hits)
    }
    trace$rows[[length(trace$rows) + 1L]] <- data.frame(
        sql = as.character(sql),
        source_references = count("\\b(?:FROM|JOIN)\\s+[[:alnum:]_`\\\"]"),
        ctes = count("\\bAS\\s+(?:MATERIALIZED\\s+)?\\(\\s*(?:SELECT|WITH)\\b"),
        host_rows = if (is.null(result)) NA_integer_ else nrow(result),
        host_bytes = if (is.null(result)) NA_real_ else as.double(utils::object.size(result))
    )
}

xtx_preview_call <- function(node, graph, trace) {
    allowed <- c("cell_gram", "cell_sum", "group_standardize", "crossprod", "cbind", "sum", "mean", "colMeans", "colSums", "design_sweep",
                 "design_statistic", "gram_diagonal", "quadratic_diagonal", "+", "-", "*", "^", "/")
    refs <- graph$nodes[xtx_graph_refs(node$args, graph)]
    if (!node$op %in% allowed || any(vapply(refs, function(x) !x$done && is.null(x$value), NA))) {
        trace$pending <- c(trace$pending, node$id)
        return(NULL)
    }
    args <- lapply(xtx_graph_value(node$args), xtx_unsub)
    before <- length(trace$rows)
    if (node$op %in% c("design_statistic", "group_standardize") ||
        (node$op == "crossprod" && length(args) == 2L && inherits(args[[1L]], "xtx_groups") &&
         !inherits(args[[2L]], "xtx_groups"))) {
        args <- lapply(args, function(a) if (inherits(a, "xtx_groups")) a$design else a)
    }
    if (node$op %in% c("cell_gram", "cell_sum") && inherits(args[[1L]], "xtx_group_stat")) {
        args[[1L]] <- args[[1L]]$group$design
    }
    remote <- vapply(args, function(a) inherits(a, c("xtx_remote", "xtx_column")), NA)
    safe <- vapply(args, function(a) {
        if (!is.null(xtx_pending_schema(a))) return(FALSE)
        if (inherits(a, c("xtx_column", "xtx_remote"))) return(TRUE)
        is.null(a) || (is.atomic(a) && !is.object(a))
    }, NA)
    if (any(remote) && all(safe)) {
        value <- tryCatch(xtx_graph_call(node), error = function(e) NULL)
        if (!is.null(value) || before != length(trace$rows)) return(value)
    }
    trace$pending <- c(trace$pending, node$id)
    NULL
}

xtx_inspect <- function(graph, result, roots, plan, ops, analyze) {
    trace <- new.env(parent = emptyenv())
    trace$analyze <- analyze
    trace$rows <- list()
    old <- xtx_graph_context$inspect
    xtx_graph_context$inspect <- trace
    on.exit(xtx_graph_context$inspect <- old)
    if (analyze) {
        xtx_graph_execute(graph, result, roots, plan)
        pending <- integer()
    } else if (isTRUE(graph$compress)) {
        pending <- ops$id[ops$stage >= 0L]
    } else {
        trace$tiled <- "rows" %in% names(plan$steps)
        trace$pending <- integer()
        xtx_graph_execute(graph, result, roots, plan, preview = TRUE)
        pending <- trace$pending
    }
    statements <- if (length(trace$rows)) do.call(rbind, trace$rows) else
        data.frame(sql = character(), source_references = integer(), ctes = integer(),
                   host_rows = integer(), host_bytes = numeric())
    optimizations <- c(character(),
        if (isTRUE(graph$compress)) "block compression",
        if (isTRUE(trace$tiled)) "tiled row expressions",
        if (any(vapply(graph$nodes[ops$stage >= 0], function(n) identical(n$fun, xtx_constant_varying), NA)))
            "within-group constancy",
        if (any(ops$operation == "cell_gram" & ops$stage >= 0)) "compressed Gram",
        if (any(ops$operation == "group_standardize" & ops$stage >= 0)) "grouped standardization",
        if (any(statements$ctes > 0L)) "common table expressions",
        if (any(grepl("COVAR_POP|VAR_POP", statements$sql))) "grouped covariance",
        if (any(grepl("WINDOW grp", statements$sql))) "partitioned group means",
        if (any(grepl(" EXCLUDE ", statements$sql))) "column pruning",
        if (any(ops$operation == "within_gram" & ops$stage >= 0)) "within-group Gram"
    )
    list(operations = ops, statements = statements, optimizations = optimizations, pending = pending)
}
