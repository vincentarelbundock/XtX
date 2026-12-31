## Differential workload for the benchmark-only counters. No timers.
library(XtX)
a <- commandArgs(TRUE)
options(xtx.threads = as.integer(a[1]))
set.seed(412)
n <- 32771L
v <- matrix(rnorm(n*16), n)
w <- runif(n)
u <- rnorm(n)
data <- data.frame(x=v[,1], f=factor(sample(15,n,TRUE)), g=factor(sample(5,n,TRUE)))
ops <- function(X, u, w) {
    list(score=crossprod(X,u), weighted=crossprod(X, X*w),
         same=crossprod(X, X*w), plain=crossprod(X),
         total=sum(w), shifted=crossprod(X, X*(w+1)))
}
report <- function(id, value) {
    message("XTX_DIAG case name=", id)
    ans <- force(value)
    cat(id, length(ans), sum(unlist(ans)), "\n")
    ans
}
check <- function(ans, ref) {
    stopifnot(all(names(ans) %in% names(ref)))
    for (k in names(ans)) {
        z <- ans[[k]]
        y <- ref[[k]]
        stopifnot(length(z) == length(y), max(abs(as.vector(z) - as.vector(y))/(1+abs(y))) < 2e-9)
    }
}
outputs <- list(plain="plain", weighted="weighted", together=c("score","weighted","same"),
                projection_free=c("plain","weighted","shifted","same"), all=NULL)
saved <- list()
for (kind in c("dense","mapped","general")) {
    X <- switch(kind, dense=design_matrix(v), mapped=design_matrix(~x+f, data),
                general=design_matrix(~x+f*g, data))
    M <- as.matrix(X)
    step <- design_prepare(ops, X, rows=c("u","w"), coefficients=NULL)
    ref <- ops(M,u,w)
    for (key in names(outputs)) {
        id <- paste(kind,key,sep="_")
        saved[[id]] <- report(id, step(u=u, w=w, outputs=outputs[[key]]))
        check(saved[[id]],ref)
    }
    if (kind=="mapped") {
        w0 <- w
        w0[1] <- 1e-30
        saved$retry <- report("retry", step(u=u,w=w0))
        check(saved$retry,ops(M,u,w0))
    }
}
saveRDS(saved,a[2])
