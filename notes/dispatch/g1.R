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
    z <- lapply(funcs, function(f) f())
    for (j in c(1L,3L)) stopifnot(isTRUE(all.equal(z[[j]],z[[j+1L]],tolerance=1e-10)))
    ms <- matrix(0,9,length(funcs))
    for(i in 1:9) for(j in if(i%%2) seq_along(funcs) else rev(seq_along(funcs))) {
        f <- funcs[[j]]
        t <- Sys.time()
        f()
        ms[i,j] <- as.numeric(difftime(Sys.time(),t,units="secs"))*1000
    }
    cat(tag,apply(ms,2,median),max(abs(z[[6]]-t(z[[6]]))),"\n")
}
