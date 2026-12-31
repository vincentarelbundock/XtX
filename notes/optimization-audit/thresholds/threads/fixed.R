# Run one worker policy for the entire process on an uninstrumented build.
library(XtX)
a <- commandArgs(TRUE)
set.seed(as.integer(a[1]))
if (a[2] == "all") options(xtx.threads=0L)
if (a[2] == "one") options(xtx.threads=1L)
options(xtx.dedup=FALSE)
clock <- microbenchmark::get_nanotime
run <- function(op, fun) {
    ref <- fun()
    for (block in 1:3) {
        cpu <- proc.time()
        start <- clock()
        for (i in 1:4) val <- fun()
        ms <- (clock()-start)/4e6
        used <- sum((proc.time()-cpu)[1:2])*250
        stopifnot(identical(val,ref))
        cat(a[1],XtX:::xtx_max_threads(),a[2],XtX:::design_threads(),op,block,ms,used,sep=",")
        cat("\n")
    }
}
n <- 262144L
d <- data.frame(x=rnorm(n),i=sample.int(100,n,TRUE),b=sample(c(TRUE,FALSE),n,TRUE),
                f=factor(sample.int(64,n,TRUE)))
D <- design_matrix(~ x*f+i+b,d)
w <- runif(n)
Y <- matrix(rnorm(n*4),n)
run("mixed_gram",function() crossprod(D,weights=w))
run("mixed_rhs",function() crossprod(D,Y))
run("diagonal",function() gram_diagonal(D,w))
run("fused",function() design_fuse({
    list(xty=crossprod(D,Y),H=crossprod(D,w*D),diag=gram_diagonal(D,w))
}))
X <- design_matrix(~ .,as.data.frame(matrix(rnorm(n*95),n)))
run("numeric_gram",function() crossprod(X))
