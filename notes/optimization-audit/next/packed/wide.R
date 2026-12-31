library(XtX)
options(xtx.threads=as.integer(Sys.getenv("OMP_NUM_THREADS")))
clock <- microbenchmark::get_nanotime
set.seed(88)
cat("n,p,workers,k,direct_ms,full_ms,error\n")
for(p in c(64L,256L,512L,1024L)) {
    n <- 2097152L %/% p
    x <- design_matrix(~., as.data.frame(matrix(rnorm(n*(p-1)),n)))
    for(k in c(p%/%4,p%/%2,p-1L,p)) {
        a <- rev(seq_len(k))
        direct <- function() XtX:::xtx_gram_sel(x,cx=a,cy=a)
        full <- function() XtX:::xtx_gram(x)[a,a,drop=FALSE]
        f <- full()
        err <- max(abs(f-direct())/pmax(1,abs(f)))
        stopifnot(err<1e-9)
        elapsed <- function(fun){s <- clock(); fun(); (clock()-s)/1e6}
        z <- replicate(5L,c(elapsed(direct),elapsed(full)))
        cat(paste(c(n,p,XtX:::design_threads(),k,apply(z,1,median),err),collapse=','),'\n',sep='')
    }
}
