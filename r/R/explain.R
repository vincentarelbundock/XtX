## A preview asks the usual kernels for SQL and stops at the database
## boundary. Never invent an input for later stages (e.g. a fitted beta).
xtx_preview_queries <- function(D, sql) {
    trace <- xtx_graph_context$inspect
    if (is.null(trace) || trace$analyze) return(invisible(NULL))
    for (q in sql) trace$cells[[length(trace$cells) + 1L]] <- list(D = D, sql = q)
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

## Apply the same per-connection fusion planner and depth bound as execution.
xtx_preview_flush <- function(trace) {
    while (length(trace$cells)) {
        cells <- utils::head(trace$cells, XTX_FUSE_DEPTH)
        trace$cells <- utils::tail(trace$cells, -length(cells))
        while (length(cells)) {
            con <- xtx_con(cells[[1L]]$D)
            same <- vapply(cells, function(cell) identical(xtx_con(cell$D), con), NA)
            group <- cells[same]
            cells <- cells[!same]
            sql <- enc2utf8(vapply(group, `[[`, "", "sql"))
            if (length(group) > 1L) {
                lev <- lapply(group, function(c) vapply(c$D$vars, function(v) length(v$levels), 0L))
                plan <- .Call(C_xtx_c_sql_fuse, sql, lev, if (xtx_is_db(con)) con$dialect)
                sql <- c(plan[[1L]][!is.na(plan[[1L]])], sql[vapply(plan[[2L]], is.null, NA)])
                if (length(sql) < length(group)) trace$fused <- TRUE
            }
            for (q in sql) xtx_trace_statement(trace, xtx_db_sql(con, q))
        }
    }
}

xtx_preview <- function(graph, ops, trace) {
    nodes <- graph$nodes
    old <- xtx_graph_context$current
    xtx_graph_context$current <- NULL
    saved <- lapply(nodes, function(node) node$value)
    on.exit({
        xtx_graph_context$current <- old
        for (i in seq_along(nodes)) {
            node <- nodes[[i]]
            node$value <- saved[[i]]
        }
    })
    ready <- vapply(nodes, function(node) node$done, NA)
    pending <- integer()
    allowed <- c("cell_gram", "cell_sum", "group_standardize", "crossprod", "cbind", "sum", "mean", "colMeans", "colSums", "design_sweep",
                 "design_statistic", "gram_diagonal", "quadratic_diagonal", "+", "-", "*", "^", "/")
    for (stage in sort(unique(ops$stage[ops$stage >= 0]))) {
        for (i in which(ops$stage == stage & !ready)) {
            node <- nodes[[i]]
            if (!node$op %in% allowed || !all(ready[node$deps])) {
                pending <- c(pending, i)
                next
            }
            args <- lapply(xtx_graph_value(node$args), xtx_unsub)
            before <- length(trace$cells)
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
                if (inherits(a, "xtx_pending_remote")) return(FALSE)
                if (inherits(a, c("xtx_column", "xtx_remote"))) return(TRUE)
                is.null(a) || (is.atomic(a) && !is.object(a))
            }, NA)
            if (any(remote) && all(safe)) {
                node$value <- tryCatch(xtx_graph_call(node), error = function(e) NULL)
                ready[i] <- !is.null(node$value)
            }
            if (!ready[i] && before == length(trace$cells)) pending <- c(pending, i)
        }
        xtx_preview_flush(trace)
    }
    pending
}

xtx_inspect <- function(graph, result, ops, analyze) {
    trace <- new.env(parent = emptyenv())
    trace$analyze <- analyze
    trace$cells <- trace$rows <- list()
    old <- xtx_graph_context$inspect
    xtx_graph_context$inspect <- trace
    on.exit(xtx_graph_context$inspect <- old)
    if (analyze) {
        xtx_graph_run(graph, result)
        pending <- integer()
    } else if (isTRUE(graph$compress)) {
        pending <- ops$id[ops$stage >= 0L]
    } else {
        trace$tiled <- length(xtx_graph_tile_plans(graph$nodes, ops$stage, ops$id[ops$output])) > 0L
        pending <- xtx_preview(graph, ops, trace)
    }
    statements <- if (length(trace$rows)) do.call(rbind, trace$rows) else
        data.frame(sql = character(), source_references = integer(), ctes = integer(),
                   host_rows = integer(), host_bytes = numeric())
    optimizations <- c(character(),
        if (isTRUE(graph$compress)) "block compression",
        if (isTRUE(trace$tiled)) "tiled row expressions",
        if (any(vapply(graph$nodes[ops$stage >= 0], function(n) identical(n$fun, xtx_constant_varying), NA)))
            "within-group constancy",
        if (any(ops$operation == "sparse_product" & ops$stage >= 0)) "sparse grouped product",
        if (any(ops$operation == "cell_gram" & ops$stage >= 0)) "compressed Gram",
        if (any(ops$operation == "group_standardize" & ops$stage >= 0)) "grouped standardization",
        if (isTRUE(trace$fused)) "query fusion",
        if (any(statements$ctes > 0L)) "common table expressions",
        if (any(grepl("COVAR_POP|VAR_POP", statements$sql))) "grouped covariance",
        if (any(grepl("WINDOW grp", statements$sql))) "partitioned group means",
        if (any(grepl(" EXCLUDE ", statements$sql))) "column pruning",
        if (any(ops$operation == "within_gram" & ops$stage >= 0)) "within-group Gram"
    )
    list(operations = ops, statements = statements, optimizations = optimizations, pending = pending)
}
