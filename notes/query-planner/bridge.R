# Disposable graph adapter, deliberately restricted to the study's inputs.
# The stock planner has already identified live operations and barriers.
bridge <- function(split=FALSE,layout=1L) {
    force(split)
    function(graph,roots,plan) {
        live <- which(plan$stages>=0L)
        if (any(plan$stages>1L)) return(NULL)
        inputs <- new.env(parent=emptyenv())
        terms <- vector("list",length(graph$nodes))
        heavy <- logical(length(terms))
        operand <- function(a) {
            if (inherits(a,"xtx_graph_node")) return(terms[[a$id]])
            key <- paste0("v", -XtX:::xtx_plan_number(graph,a))
            inputs[[key]] <- a
            as.name(key)
        }
        for (i in live) {
            node <- graph$nodes[[i]]
            a <- node$args
            op <- node$op
            if (op %in% c("-","*")) {
                terms[[i]] <- call(op,operand(a[[1]]),operand(a[[2]]))
            } else if (op=="sum" && identical(a[[2]],FALSE)) {
                terms[[i]] <- call(op,operand(a[[1]]))
            } else {
                if (!inherits(a[[1]],"xtx_matrix") || XtX:::xtx_is_comb(a[[1]])) return(NULL)
                if (is.null(inputs$D)) inputs$D <- a[[1]]
                if (!identical(inputs$D,a[[1]])) return(NULL)
                if (op=="colSums" && identical(a[[2]],FALSE) && a[[3]]==1) {
                    terms[[i]] <- quote(colSums(D))
                } else if (op=="design_statistic" && identical(a[[2]],"sum") && is.null(a[[4]])) {
                    if(!is.integer(a[[3]]) || !is.null(inputs$g)) return(NULL)
                    inputs$g <- a[[3]]
                    inputs$ng <- max(inputs$g)
                    terms[[i]] <- quote(design_statistic(D,"sum",by=g))
                } else if (op %in% c("%*%","quadratic_diagonal")) {
                    terms[[i]] <- call(op,quote(D),operand(a[[2]]))
                    heavy[i] <- op=="quadratic_diagonal"
                } else if(op=="crossprod" && length(a)==2L && is.null(a$weights)) {
                    terms[[i]] <- call(op,quote(D),operand(a[[2]]))
                } else if(op %in% c("gram_diagonal","crossprod")) {
                    terms[[i]] <- if(length(a)<2 || is.null(a[[2]])) call(op,quote(D)) else
                        call(op,quote(D),weights=operand(a[[2]]))
                    heavy[i] <- op=="crossprod"
                } else return(NULL)
            }
        }
        if(is.null(inputs$D)) return(NULL)
        if(is.null(inputs$g)) {
            # No codes needed. Reuse a compact integer sequence for the ABI.
            inputs$g <- seq_len(nrow(inputs$D))
            inputs$ng <- 1L
        }
        other <- split & heavy[roots]
        if(all(other)) return(NULL)
        pick <- roots[!other]
        program <- compile_stage(terms[pick])
        v <- run_stage(program,inputs,XtX:::design_threads(),layout)
        cn <- colnames(inputs$D)
        named <- function(j) {
            x <- v[[j]]
            e <- terms[[pick[j]]]
            switch(as.character(e[[1]]),
                "crossprod" = if(length(e)==2 || !is.null(e$weights))
                    matrix(x,length(cn),dimnames=list(cn,cn)) else matrix(x,ncol=1,dimnames=list(cn,NULL)),
                "gram_diagonal" = , "colSums" = setNames(x,cn),
                "design_statistic" = t(matrix(x,length(cn),dimnames=list(cn,as.character(seq_len(inputs$ng))))),
                "%*%" = matrix(x,ncol=1),
                x)
        }
        ans <- vector("list",length(roots))
        ans[!other] <- lapply(seq_along(pick),named)
        if (any(other)) ans[other] <- lapply(graph$nodes[roots[other]],XtX:::xtx_graph_call)
        record(paste(names(plan$steps),collapse="+"),length(live),ncol(program$ops),attr(v,"workers"))
        ans
    }
}
