## Controlled host graph timing. Run through r-steps.py.
library(XtX)
clock <- microbenchmark::get_nanotime
options(xtx.threads=1)
add <- XtX:::xtx_graph_add
plan <- XtX:::xtx_plan_steps
setup <- function(kind,n,k) {
    set.seed(856)
    D <- design_matrix(matrix(rnorm(n*8), n))
    y <- rnorm(n)
    rhs <- switch(kind, alias=rep(list(y),k),
                   equal=lapply(seq_len(k),function(i)y+0),
                   distinct=lapply(seq_len(k),function(i)y+i))
    groups <- lapply(rhs,function(z) list(D,z))
    record <- function() {
        graph <- new.env(hash=FALSE, parent=emptyenv())
        graph$nodes <- graph$records <- graph$outside <- graph$about <- list()
        graph$shared <- new.env(parent=emptyenv())
        graph$compress <- FALSE
        for (a in groups) add(graph,"crossprod",crossprod,a,TRUE)
        graph
    }
    graph <- record()
    state <- rep.int(1L,k)
    plan(graph,state)
    retry <- function() plan(graph,state)
    flat <- function() {
        unlist(graph$records,use.names=FALSE)
        as.double(unlist(graph$about,use.names=FALSE))
    }
    timed <- function(f,reps) {
        start <- clock()
        for(i in seq_len(reps)) f()
        (clock()-start)/reps/1000
    }
    function() c(timed(record,if (k < 20L) 10L else 1L),
                 timed(flat,20L), timed(retry,20L))
}
input <- file("stdin","r")
repeat {
    msg <- readLines(input,n=1L)
    if(!length(msg)) break
    if(msg!="sample") {
        fields <- strsplit(msg," ",fixed=TRUE)[[1]]
        f <- setup(fields[1],as.integer(fields[2]),as.integer(fields[3]))
        f()
        cat("ok\n")
    } else cat(f(),"\n")
    flush(stdout())
}
