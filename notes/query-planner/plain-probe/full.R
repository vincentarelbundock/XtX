library(XtX)
dyn.load(commandArgs(TRUE)[1])
options(xtx.threads=1)
cat("n,p,mode,us\n")
run <- function(n,p) {
    set.seed(38)
    a <- matrix(rnorm(n*p),n,p)
    d <- design_matrix(a)
    capture <- function() design_fuse({g <- crossprod(d); NULL})
    plan <- function(z) {
        graph <- XtX:::xtx_graph_context$current
        s <- XtX:::xtx_plan_request(graph,z)$state
        median(replicate(9,{
            t <- Sys.time()
            for(j in 1:30) XtX:::xtx_plan_steps(graph,s)
            as.numeric(difftime(Sys.time(),t,units="secs"))*1e6/30
        }))
    }
    report <- function(key,value) cat(n,p,key,round(value,3),sep=",",fill=FALSE)
    metric <- design_fuse({ g <- crossprod(d); plan(g) })
    report("plan",metric); cat("\n")
    stopifnot(isTRUE(all.equal(crossprod(a),.Call("measure_gram",a,1L),tolerance=1e-8)))
    funcs <- list(capture=capture,validate=function() XtX:::xtx_safe_product(a),
        alloc=function() { z<-numeric(p*p);dim(z)<-c(p,p);z },
        eager=function() crossprod(a),plain=function() design_fuse({crossprod(a)}),
        wrapped=function() crossprod(d),wrapped_block=function() design_fuse({crossprod(d)}))
    for (fn in funcs) fn()
    samples <- replicate(9,{
        result <- numeric(length(funcs)+1)
        for(j in sample(seq_along(result))){
            if(j>length(funcs)) {result[j] <- .Call("measure_gram",a,if(n==16) 50L else 2L); next}
            fn <- funcs[[j]]
            k <- if(j==1 || n==16) 20 else 1
            start <- Sys.time()
            for(i in seq_len(k)) fn()
            result[j] <- as.numeric(difftime(Sys.time(),start,units="secs"))*1e6/k
        }
        result
    })
    for(j in seq_len(nrow(samples))) {report(c(names(funcs),"kernel")[j],median(samples[j,]));cat("\n")}
}
for (case in list(c(16,4),c(32768,32),c(128,768),c(384,384))) run(case[1],case[2])
