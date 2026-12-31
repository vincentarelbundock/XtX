library(XtX)
dyn.load(commandArgs(TRUE)[1])
workers <- function() .C("omp_count",integer(1))[[1L]]
start <- workers()
stopifnot(start > 1L)
set.seed(42)
X <- matrix(rnorm(20000*128),20000)
b <- rep(.01,ncol(X))
y <- rnorm(nrow(X))
m <- plogis(drop(X%*%b))
ref <- crossprod(X,(m*(1-m))*X)
for (t in c(1L,4L)) {
    options(xtx.threads=t)
    z <- design_fuse({
        mu <- plogis(drop(X%*%b))
        list(crossprod(X,y-mu),crossprod(X,(mu*(1-mu))*X))
    })
    stopifnot(identical(workers(),start),isTRUE(all.equal(z[[2L]],ref)))
    cat("XtX",t,"OpenMP",start,"after",workers(),"\n")
}
