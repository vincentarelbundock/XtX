# An alternative to terminal syntax handling. Run from probe.R in a fresh process.
# Hold off encoding the first host product until a plan is actually needed.
record_patch <- function() {
    flush <- function(graph) {
        node <- graph$nodes[[1L]]
        graph$records[[1L]] <- xtx_plan_record(graph,node$op,node$args,node$scan)
    }
    environment(flush) <- ns
    alter <- function(name, before, after) {
        f <- get(name,ns)
        code <- paste(deparse(body(f),width.cutoff=500L),collapse="\n")
        stopifnot(grepl(before,code,fixed=TRUE))
        expr <- parse(text=sub(before,after,code,fixed=TRUE))[[1L]]
        body(f) <- do.call(substitute,list(expr,list(flush_record=flush)))
        assignInNamespace(name,compiler::cmpfun(f),"XtX")
    }
    alter("xtx_block_record","kind <- graph$records[[source$id]][1L]", "if (!length(graph$records)) flush_record(graph)\nkind <- graph$records[[source$id]][1L]")
    alter("xtx_graph_add","record <- xtx_plan_record(graph, op, args, scan)",
        'if (!length(graph$nodes) && (identical(fun,xtx_plain_gram) || identical(fun,xtx_plain_left))) {
            node <- list2env(list(id=1L,op=op,fun=fun,args=args,graph=graph,done=FALSE,scan=scan),parent=emptyenv())
            class(node) <- "xtx_graph_node"
            graph$nodes[[1L]] <- node
            return(node)
        }
        if (length(graph$nodes) && !length(graph$records)) flush_record(graph)
        record <- xtx_plan_record(graph, op, args, scan)')
    alter("xtx_plan_steps","nodes <- graph$nodes",
        'nodes <- graph$nodes
        if (length(nodes) && !length(graph$records)) flush_record(graph)')
    alter("xtx_graph_run","kept <- done <- vapply(nodes, function(x) x$done, NA)",
        'if (!length(graph$records) && is.null(xtx_fusing$todo)) {
            node <- nodes[[1L]]
            if (!node$done) {
                node$value <- xtx_graph_call(node)
                node$done <- TRUE
            }
            return(xtx_graph_value(result))
        }
        kept <- done <- vapply(nodes, function(x) x$done, NA)')
}
