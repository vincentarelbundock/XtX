# Feasibility test with the solve boundary explicitly supplied by the driver.
source("cases.R")
source("bridge.R")
set.seed(7904)
record <- function(...) info <<- list(...)
stage <- bridge(layout=2L)
run <- function(D,y,w,T,kind) {
    options(xtx.threads=T,xtx.query.study=NULL)
    single <- function() design_fuse({
        beta <- solve(crossprod(D),crossprod(D,y))
        pred <- D %*% beta
        err <- y - pred
        list(pred,crossprod(D,w*err),sum(err*err),gram_diagonal(D,weights=w))
    })
    staged <- function(first,second) {
        options(xtx.query.study=first)
        info <<- NULL
        normal <- design_fuse({list(crossprod(D),crossprod(D,y))})
        if (!is.null(first)) stopifnot(!is.null(info))
        beta <- solve(normal[[1]],normal[[2]])
        options(xtx.query.study=second)
        info <<- NULL
        ans <- design_fuse({
            pred <- D %*% beta
            err <- y - pred
            list(pred,crossprod(D,w*err),sum(err*err),gram_diagonal(D,weights=w))
        })
        if (!is.null(second)) stopifnot(!is.null(info))
        ans
    }
    modes <- list(single,function()staged(NULL,NULL),function()staged(NULL,stage),function()staged(stage,stage))
    ref <- single()
    for (f in modes) {
        options(xtx.query.study=NULL)
        eq <- all.equal(ref,f(),tolerance=1e-8)
        if(!isTRUE(eq)) stop(paste(eq,collapse=", "))
    }
    times <- matrix(0,7,4)
    for (i in 1:7) for(j in sample.int(4)) {
        options(xtx.query.study=NULL)
        start <- clock()
        val <- modes[[j]]()
        times[i,j] <- (clock()-start)*1e-6
    }
    cat(paste(c(kind,nrow(D),ncol(D),T,apply(times,2,median)),collapse=","),"\n",sep="")
    options(xtx.query.study=NULL)
}
cat("kind,n,p,workers,stock,staged_stock,hybrid,both\n")
for (kind in c("numeric","integer","mixed","interaction","indicator")) for(k in c(8L,32L)) {
    e <- make_env(kind,120001L,k)
    for(T in c(1L,4L)) run(e$D,e$y,e$w,T,kind)
}
