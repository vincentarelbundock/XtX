library(XtX)
options(xtx.threads=1L)
set.seed(121)
clock <- microbenchmark::get_nanotime
gc.time(TRUE)
for (n in c(100003L,30003L)) {
    p <- if(n==100003L) 16L else 64L
    D <- design_matrix(matrix(rnorm(n*p),n))
    full <- function() design_fuse({ A <- crossprod(D); list(A,diag(A)) })
    plain <- function() design_fuse({ crossprod(D) })
    direct <- function() crossprod(D)
    for (f in list(full,plain,direct)) {
        f()
        gc()
        s <- gc.time()
        times <- replicate(31,{ t <- clock();f(); (clock()-t)/1e6 })
        cat(n,round(quantile(times,c(.1,.5,.9)),3),sum((gc.time()-s)[1:2]),"\n")
    }
}
