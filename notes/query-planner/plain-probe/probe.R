library(XtX)
trial <- function(){
 tab <- XtX:::xtx_block_table
 tab[c("crossprod","%*%","t")] <- "none"
 assignInNamespace("xtx_block_table", tab, "XtX")
 old <- XtX:::xtx_block_record
 trial_rec <- function(f, op) {
   orig <- old(f, op)
   if(!op %in% c("crossprod","%*%","t")) return(orig)
   function(x,...){
      if (!is.object(x) && is.matrix(x) && is.double(x)) {
          graph <- XtX:::xtx_graph_context$current
          if (is.null(graph$probe) || !identical(graph$probe$dense,x,num.eq=FALSE))
              graph$probe <- XtX:::xtx_dense_design(x)
          x <- graph$probe
      }
      f(x,...)
   }
 }
 assignInNamespace("xtx_block_record",trial_rec,"XtX")
}
# Process-local capture experiment for the issue expressions only.
args <- commandArgs(TRUE)
mode <- args[1]
dyn.load(args[2])
if (mode == "trial") trial()
test <- function(n,p,workers) {
    set.seed(38)
    options(xtx.threads=workers)
    a <- matrix(rnorm(n*p),n,p)
    y <- rnorm(n)
    v <- matrix(rnorm(p*p),p,p)
    x <- if (mode == "wrapped") design_matrix(a) else a
    run <- function() design_fuse({
        g <- crossprod(x)
        list(diag(g),crossprod(x,y),diag(x %*% v %*% t(x)))
    })
    eager <- function() list(diag(crossprod(a)),crossprod(a,y),diag(a %*% v %*% t(a)))
    if(mode == "eager") run <- eager
    bench <- function(z) {
        graph <- XtX:::xtx_graph_context$current
        if(!length(graph$nodes)) return(list(0,"eager"))
        t <- Sys.time()
        for (i in seq_len(30)) q <- XtX:::xtx_plan_request(graph,z)
        list(as.numeric(difftime(Sys.time(),t,units="secs"))*1e6/30,
             paste(names(q$steps),collapse="+"))
    }
    plan <- function() design_fuse({
        g <- crossprod(x)
        bench(list(diag(g),crossprod(x,y),diag(x %*% v %*% t(x))))
    })
    actual <- run()
    expected <- eager()
    for(j in 1:3) stopifnot(identical(dim(actual[[j]]),dim(expected[[j]])),
        isTRUE(all.equal(actual[[j]], expected[[j]], tolerance=1e-8,check.attributes=FALSE)))
    gc()
    invisible(.C("begin_rss"))
    z <- run()
    m <- .C("end_rss",double(2))[[1L]]
    timing <- median(replicate(7, {
        t <- Sys.time()
        run()
        as.numeric(difftime(Sys.time(),t,units="secs"))*1000
    }))
    q <- if (mode %in% c("eager","plain")) list(0,"eager") else plan()
    cat(n,p,workers,mode,round(timing,4),round(q[[1L]],2),round(m[2],3),q[[2]],sep=",")
    cat("\n")
}
for (workers in c(1,4))
    for (case in list(c(16,4),c(3000,32),c(32,1536),c(384,384)))
        test(case[1],case[2],workers)
