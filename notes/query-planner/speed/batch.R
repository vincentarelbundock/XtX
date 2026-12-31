library(XtX)
dyn.load(commandArgs(TRUE)[1])
set.seed(38)
test <- function(n,p,k) {
    x <- matrix(rnorm(n*p),n)
    y <- rnorm(n)
    d <- design_matrix(x)
    bs <- replicate(k,rnorm(p),simplify=FALSE)
    graph <- function() design_fuse({
        lapply(bs, function(b) crossprod(d,y-d%*%b))
    })
    calls <- list(eager=function() lapply(bs,function(b) crossprod(x,y-x%*%b)),
                  graph=graph,
                  separate=function() lapply(bs,function(b) .Call("scores",x,y,list(b),TRUE)[[1]]),
                  batch=function() .Call("scores",x,y,bs,FALSE),
                  reuse=function() .Call("scores",x,y,bs,TRUE))
    ref <- unlist(calls$eager())
    for (fn in calls) stopifnot(isTRUE(all.equal(unlist(fn()),ref,tolerance=1e-9)))
    stopifnot(identical(calls$batch(),calls$reuse()),identical(calls$separate(),calls$reuse()))
    time <- microbenchmark::get_nanotime
    samples <- replicate(11,{
        z <- numeric(length(calls))
        for (i in sample(seq_along(calls))) {
            count <- if (n < 1000 && i!=2) 20 else 1
            t <- time()
            for(j in seq_len(count)) calls[[i]]()
            z[i] <- (time()-t)/1e3/count
        }
        z
    })
    data.frame(n,p,k,mode=names(calls),us=apply(samples,1,median))
}
options(xtx.threads=1)
write.csv(do.call(rbind,lapply(list(c(32,4),c(4096,16),c(32768,32)),function(a)
    do.call(rbind,lapply(c(1,8,32),function(k) test(a[1],a[2],k))))),row.names=FALSE)
