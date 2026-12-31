library(XtX)
options(xtx.threads=as.integer(Sys.getenv("OMP_NUM_THREADS")))
cat(find.package("XtX"),getOption("xtx.threads"),sessionInfo()$BLAS,"\n")
set.seed(33)
for (tag in c("f","fg","128","512","10")) {
    n <- switch(tag,"128"=20000L,"512"=4000L,200000L)
    if (tag %in% c("f","fg")) {
        d <- data.frame(x=rnorm(n),f=factor(sample(100,n,TRUE)),g=factor(sample(30,n,TRUE)))
        X <- design_matrix(if(tag=="f") ~ x+f else ~ x+f+g,d)
    } else X <- design_matrix(matrix(rnorm(n*as.integer(tag)), n))
    b <- rnorm(ncol(X))/30
    y <- rbinom(n,1,.5)
    eta <- X %*% b
    m <- plogis(eta)
    w <- m*(1-m)
    u <- y-m
    direct <- function() list(X %*% b, crossprod(X, X * w), crossprod(X, u))
    block <- function() design_fuse({list(X %*% b, crossprod(X, X * w), crossprod(X, u))})
    full <- function() {
        m <- plogis(X %*% b)
        list(crossprod(X, X * (m*(1-m))), crossprod(X,y-m))
    }
    fused <- function() design_fuse({
        m <- plogis(X %*% b)
        list(crossprod(X, X * (m*(1-m))), crossprod(X,y-m))
    })
    host <- function() {
        m <- plogis(eta)
        list(m*(1-m), y-m)
    }
    funcs <- list(full, fused, direct, block, host, function() crossprod(X, X * w),
                  function() X %*% b, function() crossprod(X,u))
    build <- Sys.getenv("G1_BUILD","current")
    current <- build == "current"
    dense <- !startsWith(tag,"f")
    if (current && dense)
        funcs[[9]] <- function() .Call(XtX:::C_xtx_dense_weighted, X$dense, w, getOption("xtx.threads"))
    if (!current) funcs <- list(fused,block)
    z <- lapply(funcs, function(f) f())
    file <- function(b) sprintf(".dispatch/g1-%s-%s-%s.rds",b,getOption("xtx.threads"),tag)
    same <- function(a,b) stopifnot(isTRUE(all.equal(a,b,tolerance=1e-10)))
    if (current) {
        for (j in c(1L,3L)) same(z[[j]],z[[j+1L]])
        for (bld in c("main","pr")) same(z[[3]],readRDS(file(bld)))
        if (dense) same(unname(z[[6]]),z[[9]])
        stopifnot(identical(z[[6]],t(z[[6]])))
    } else saveRDS(z[[2]],file(build),compress=FALSE)
    reps <- if (dense) 17L else 61L
    ms <- matrix(0,reps,length(funcs))
    for(i in seq_len(reps)) for(j in if(i%%2) seq_along(funcs) else rev(seq_along(funcs))) {
        f <- funcs[[j]]
        t <- Sys.time()
        f()
        ms[i,j] <- as.numeric(difftime(Sys.time(),t,units="secs"))*1000
    }
    cat(tag,apply(ms,2,median),if(current && !dense) "nan",if(current) max(abs(z[[6]]-t(z[[6]]))),"\n")
}
