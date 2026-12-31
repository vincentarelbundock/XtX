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
    direct <- function() {
        m <- plogis(X %*% b)
        list(crossprod(X,weights=m*(1-m)), crossprod(X,y-m))
    }
    block <- function() design_fuse({
        m <- plogis(X %*% b)
        list(crossprod(X,weights=m*(1-m)), crossprod(X,y-m))
    })
    stopifnot(isTRUE(all.equal(direct(),block(),tolerance=1e-10)))
    ms <- matrix(0,9,2)
    for(i in 1:9) for(j in if(i%%2) 1:2 else 2:1) {
        f <- list(direct,block)[[j]]
        t <- Sys.time()
        f()
        ms[i,j] <- as.numeric(difftime(Sys.time(),t,units="secs"))*1000
    }
    cat(tag,apply(ms,2,median),"\n")
}
