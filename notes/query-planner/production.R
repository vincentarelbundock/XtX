# From this directory run with each installed package using R_LIBS, OPENBLAS_NUM_THREADS=1.
source("cases.R")
options(xtx.dedup=NULL)
set.seed(375)
measure <- function(f) {
    f()
    gc()
    median(replicate(7, {
        start <- clock()
        f()
        as.numeric(clock()-start)/1e6
    }))
}
run <- function(D,threads) {
    options(xtx.threads=threads)
    n <- nrow(D)
    b <- rnorm(ncol(D))/sqrt(ncol(D))
    y <- rnorm(n)
    z <- rnorm(n)
    w <- runif(n,-1,1)
    score <- function() design_fuse({
        f <- D %*% b
        e <- y-f
        list(f,crossprod(D,w*e),sum(e*e),gram_diagonal(D,weights=w))
    })
    responses <- function() design_fuse({list(crossprod(D,y),crossprod(D,z))})
    moments <- function() design_fuse({list(colSums(D),gram_diagonal(D))})
    mixed <- function() design_fuse({list(colSums(D),crossprod(D,y),crossprod(D,z),gram_diagonal(D,weights=w))})
    vapply(list(score=score,responses=responses,moments=moments,mixed=mixed),measure,0)
}
tab <- list()
for (n in c(1003,100003)) for (k in c(4,32)) for (type in c("numeric","integer","dense")) {
    D <- if (type=="dense") design_matrix(matrix(rnorm(n*(k+1)),n)) else make_env(type,n,k)$D
    for (threads in if (Sys.getenv("OMP_NUM_THREADS") == "1") 1 else c(1,4))
        tab[[length(tab)+1]] <- data.frame(n,k,threads,type,t(run(D,threads)))
}
write.csv(do.call(rbind,tab),commandArgs(TRUE)[1],row.names=FALSE)
