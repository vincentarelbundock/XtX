## Isolated lowering, intentionally only valid for these unnamed non-singleton examples.
library(XtX)
ns <- asNamespace("XtX")
saved <- lapply(c("xtx_block_product","xtx_block_cross","xtx_plan_kind","xtx_step_rows","xtx_plan_steps","xtx_graph_tile_eval"), function(k)get(k,ns))
install <- function(k,f) assignInNamespace(k,f,"XtX")
trial <- FALSE
install("xtx_block_product",function(f,x,y,transpose=NULL) {
    if (trial && !is.object(x) && is.matrix(x) && is.null(dim(y))) {
        g <- XtX:::xtx_graph_context$current
        return(XtX:::xtx_graph_add(g,"%*%",XtX:::xtx_plain_left,list(XtX:::xtx_plain_design(g,x), y)))
    }
    saved[[1]](f,x,y,transpose)
})
install("xtx_block_cross",function(f,x,y=NULL) {
    if (trial && !is.object(x) && is.matrix(x) && XtX:::xtx_graph_node(y)) {
        g <- XtX:::xtx_graph_context$current
        return(XtX:::xtx_graph_add(g,"crossprod",XtX:::xtx_plain_gram,list(XtX:::xtx_plain_design(g,x), y),TRUE))
    }
    saved[[2]](f,x,y)
})
install("xtx_plan_kind",function(op,args,graph) {
    if (trial && op=="drop") return(list("same",args))
    if (trial && op=="*" && !is.object(args[[2]]) && is.matrix(args[[2]]))
        return(list("multiply",list(args[[1]],XtX:::xtx_plain_design(graph,args[[2]]))))
    saved[[3]](op,args,graph)
})
## Only for the benchmark, compensate for the R rank patch-up in plan.c.
install("xtx_step_rows",function(ids,get,nodes) {
    z <- saved[[4]](ids,get,nodes)
    if (trial && !is.null(z)) {
        dimnames(z[[2]][[1]]) <- dimnames(z[[2]][[2]]) <- NULL
        z[[2]][[3]] <- drop(z[[2]][[3]])
    }
    z
})
install("xtx_plan_steps",function(...) {
    z <- saved[[5]](...)
    if (inspect) calls <<- c(calls,paste(names(z$steps),collapse="+"))
    z
})
install("xtx_graph_tile_eval",function(...) {
    z <- saved[[6]](...)
    if(inspect) calls <<- c(calls,if(is.null(z)) "decline" else "accept")
    z
})
eager <- function() {
    m <- plogis(drop(X%*%b)); w <- m*(1-m)
    list(m,crossprod(X,y-m),crossprod(X,w*X))
}
fuse_drop <- function(A) design_fuse({
    m <- plogis(drop(A%*%b))
    w <- m*(1-m)
    list(m,crossprod(A,y-m),crossprod(A,w*A))
})
fuse_design <- function(A) design_fuse({
    m <- plogis(A%*%b)
    w <- m*(1-m)
    list(m,crossprod(A,y-m),crossprod(A,w*A))
})
explicit <- function(A) design_fuse({
    m <- plogis(A%*%b)
    w <- m*(1-m)
    list(m,crossprod(A,y-m),crossprod(A,weights=w))
})
compute <- function(mode) {
    trial <<- mode=="trial"
    switch(mode,eager=eager(),plain=fuse_drop(X),trial=fuse_drop(X),design=fuse_design(D),dropped=fuse_drop(D),explicit=explicit(D))
}
clock <- microbenchmark::get_nanotime
set.seed(18)
modes <- c("eager","plain","trial","design","dropped","explicit")
cat("n,p,threads,mode,ms,largest_R_KiB,observed\n")
for (dim in list(c(1000,8),c(100000,8),c(20000,32),c(20000,128),c(4000,512))) {
    n <- dim[1]; p <- dim[2]
    X <- matrix(rnorm(n*p),n); b <- rnorm(p)/sqrt(p); y <- as.double(rbinom(n,1,.5)); D <- design_matrix(X)
    ref <- eager()
    for (t in c(1,4)) {
        options(xtx.threads=t)
        details <- list()
        for(mode in modes) {
            calls <- character()
            inspect <- TRUE
            z <- compute(mode)
            inspect <- FALSE
            if(mode=="trial") stopifnot(identical(lapply(z,dim),lapply(ref,dim)))
            stopifnot(isTRUE(all.equal(unlist(z),unlist(ref),tolerance=1e-8)))
            path <- tempfile()
            Rprofmem(path)
            z <- compute(mode)
            Rprofmem(NULL)
            sizes <- grep("^[0-9]",readLines(path),value=TRUE)
            unlink(path)
            details[[mode]] <- list(round(max(as.numeric(sub(" .*","",sizes)))/1024,1),paste(calls,collapse="|"))
        }
        times <- replicate(9,{
            a <- setNames(numeric(length(modes)),modes)
            for(mode in sample(modes)) {
                start <- clock()
                compute(mode)
                a[mode] <- (clock()-start)/1e6
            }
            a
        })
        for(mode in modes) {
            cat(n,p,t,mode,round(median(times[mode,]),4),details[[mode]][[1]],details[[mode]][[2]],sep=",")
            cat("\n")
        }
    }
}
