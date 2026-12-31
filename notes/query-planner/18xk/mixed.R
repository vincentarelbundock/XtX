library(XtX)
set.seed(18)
clock <- microbenchmark::get_nanotime
cat("n,p,kind,threads,method,ms\n")
for(n in c(503, 40000)) {
    dat <- data.frame(x=rnorm(n),i=sample.int(6,n,TRUE),flag=seq_len(n)%%2==0,f=factor(seq_len(n)%%19))
    y <- as.double(dat$flag)
    for(kind in c("numeric","interaction")) {
        D <- if(kind=="numeric") design_matrix(~x+i+flag, dat) else design_matrix(~x*f+i+flag,dat)
        X <- as.matrix(D)
        b <- rnorm(ncol(X)) / sqrt(ncol(X))
        m <- plogis(drop(X%*%b))
        ref <- list(m,crossprod(X,y-m),crossprod(X,(m*(1-m))*X))
        run <- function(A) design_fuse({
            mu <- plogis(drop(A%*%b))
            list(mu,crossprod(A,y-mu),crossprod(A,(mu*(1-mu))*A))
        })
        modes <- list(ordinary=function() run(X),structured=function() run(D),
                      explicit=function() design_fuse({
                          mu <- plogis(drop(D%*%b))
                          list(mu,crossprod(D,y-mu),crossprod(D,weights=mu*(1-mu)))
                      }))
        for(t in c(1,4)) {
            options(xtx.threads=t)
            for(k in names(modes)) stopifnot(isTRUE(all.equal(modes[[k]](),ref,check.attributes=FALSE,tolerance=1e-8)))
            samples <- replicate(7,{
                tm <- setNames(numeric(length(modes)),names(modes))
                for(k in sample(names(modes))) {
                    start <- clock()
                    z <- modes[[k]]()
                    tm[k] <- (clock()-start)/1e6
                }
                tm
            })
            for(k in names(modes)) {cat(n,ncol(X),kind,t,k,median(samples[k,]),sep=",");cat("\n")}
        }
    }
}
