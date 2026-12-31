    ## Test build only. Keep stock recording, planning and final collection.
    alternative <- getOption("xtx.query.study")
    if (is.function(alternative) && !any(vapply(nodes,function(x)x$done,NA))) {
        candidate <- alternative(graph, roots, xtx_plan_request(graph,result))
        if (!is.null(candidate)) {
            for (i in seq_along(roots)) {
                z <- nodes[[roots[i]]]
                z$value <- candidate[[i]]
                z$done <- TRUE
            }
            return(xtx_graph_value(result))
        }
    }
