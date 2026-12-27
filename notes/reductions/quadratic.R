library(XtX)
library(microbenchmark)
options(xtx.threads=1L)
set.seed(47)
case <- function(x,kind) {
    n <- nrow(x)
    p <- ncol(x)
    y <- rnorm(n)
    b <- rnorm(p)/sqrt(p)
    V <- crossprod(matrix(rnorm(p*p),p))/p
    K <- row_kernel("gaussian",y)
    P <- design_prepare(x)
    separate <- function() {
        a <- design_eval(P,b,K)
        a$quadratic <- quadratic_diagonal(x,V)
        a
    }
    fused <- function() design_eval(P,b,K,outputs=c("value","gradient","info","quadratic"),quadratic=V)
    stopifnot(isTRUE(all.equal(fused(),separate(),tolerance=1e-9)))
    gc()
    tm <- microbenchmark(separate=separate(),fused=fused(),times=9L)
    ms <- tapply(tm$time/1e6,tm$expr,median)
    data.frame(kind,n,p,separate=ms[[1]],fused=ms[[2]])
}
n <- 100000L
d <- as.data.frame(matrix(rnorm(n*29),n))
X <- design_matrix(reformulate(names(d)),d)
d$f <- gl(100,10,n)
z <- rbind(case(as.matrix(X),"matrix"),case(X,"numeric"),case(design_matrix(~f*V1,d),"slopes"))
print(z)
write.csv(z,"quadratic.csv",row.names=FALSE)
