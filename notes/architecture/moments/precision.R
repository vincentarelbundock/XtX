options(xtx.threads=1L)
library(XtX)
sums <- function(X, b, u, w) {
    z <- as.vector(X %*% b)
    list(g = crossprod(X, u + z), H = crossprod(X, X * (w + z)))
}
d <- data.frame(f=gl(2,3), x=c(1-2^-27, rep(1,5)))
X <- design_matrix(~0+f+x, d)
step <- XtX:::xtx_prepare_rows(sums, X, rows=c("u","w"))
b <- numeric(3)
top <- .Machine$double.xmax
samples <- list(unit = c(1e16,1,-1e16), extreme = c(top,top,-top), tiny = c(2^-1074,0,0), product = c(1+2^-27,-1,0))
for(key in names(samples)) {
    u <- c(samples[[key]], 0,0,0)
    i <- if(key=="product") 3 else 1
    vals <- tryCatch({
        r <- step(b=b,u=u,w=u)
        g <- step(b=b,u=u,w=rep(1,6),outputs="g")$g
        h <- step(b=b,u=u,w=u,outputs="H")$H
        c(r$g[i],r$H[1,i],g[i],h[1,i])
    }, error=function(e) rep("error",4))
    cat(paste(c("R",key,vals),collapse="\t"),"\n",sep="")
}
