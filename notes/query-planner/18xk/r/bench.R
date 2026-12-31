library(XtX)
Sys.setenv(OMP_NUM_THREADS="4")
stopifnot(XtX:::xtx_max_threads() >= 4L)
set.seed(18)
clock <- microbenchmark::get_nanotime
eager <- function(X) {
    m <- plogis(drop(X%*%b)); w<-m*(1-m)
    list(m,crossprod(X,y-m),crossprod(X,w*X))
}
block <- function(X) design_fuse({
    m <- plogis(drop(X%*%b)); w<-m*(1-m)
    list(m,crossprod(X,y-m),crossprod(X,w*X))
})
project <- function(X) design_fuse({X%*%b})
fit <- function(X) {
    b <- numeric(ncol(X))
    for(it in 1:4) {
        z <- design_fuse({
            m <- plogis(drop(X%*%b)); w <- m*(1-m)
            list(crossprod(X,y-m),crossprod(X,w*X))
        })
        b <- b+drop(solve(z[[2]],z[[1]]))
    }
    b
}
cat("n,p,workers,operation,ms,largest_KiB\n")
for (size in list(c(1000,8),c(100000,8),c(20000,32),c(20000,128),c(4000,512))) {
    n <- size[1];p <- size[2]
    X <- matrix(rnorm(n*p),n); b <- rnorm(p)/sqrt(p); y <- rbinom(n,1,.5)
    D <- design_matrix(X)
    methods <- list(eager=function()eager(X),plain=function()block(X),design=function()block(D),project=function()project(X),fit=function()fit(X))
    for (t in c(1,4)) {
        options(xtx.threads=t)
        ref <- eager(X)
        for (k in c("plain","design")) stopifnot(isTRUE(all.equal(methods[[k]](),ref,tolerance=1e-8,check.attributes=k=="plain")))
        largest <- vapply(methods,function(f){
            invisible(f())
            path <- tempfile();Rprofmem(path);invisible(f());Rprofmem(NULL)
            sizes <- grep("^[0-9]",readLines(path),value=TRUE)
            unlink(path)
            round(max(as.numeric(sub(" .*","",sizes)))/1024,1)
        },numeric(1))
        times <- replicate(7,{
            a <- setNames(numeric(length(methods)),names(methods))
            for(k in sample(names(methods))){
                start <- clock();invisible(methods[[k]]());a[k] <- (clock()-start)/1e6
            }
            a
        })
        for (k in names(methods)) {
            cat(n,p,t,k,round(median(times[k,]),4),largest[k],sep=",");cat("\n")
        }
    }
}
