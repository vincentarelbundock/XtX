## Compare matched Newton iterations, stopping rules and arithmetic.
library(XtX)
options(xtx.threads=1)
Sys.setenv(OMP_NUM_THREADS="4")
clock <- microbenchmark::get_nanotime
set.seed(18)
fit <- function(mode, poisson) {
    a <- if (mode == "design") D else X
    b <- numeric(p)
    for (it in seq_len(20)) {
        z <- if (mode == "eager") {
            eta <- drop(a %*% b)
            m <- if (poisson) exp(eta) else plogis(eta)
            w <- if (poisson) m else m*(1-m)
            list(m,crossprod(a,y-m),crossprod(a,w*a))
        } else if (poisson) design_fuse({
            m <- exp(drop(a %*% b))
            list(m,crossprod(a,y-m),crossprod(a,m*a))
        }) else design_fuse({
            m <- plogis(drop(a %*% b))
            w <- m*(1-m)
            list(m,crossprod(a,y-m),crossprod(a,w*a))
        })
        inc <- drop(solve(z[[3]],z[[2]]))
        b <- b+inc
        if (max(abs(inc)) < 1e-8)
            return(list(it=it,b=b,mean=if(poisson) exp(drop(X%*%b)) else plogis(drop(X%*%b))))
    }
    stop("no convergence")
}
cat("family,n,p,threads,iterations,eager_ms,plain_ms,design_ms\n")
modes <- c("eager","plain","design")
for (s in list(c(1000,8),c(100000,8),c(20000,32),c(20000,128))) {
    n <- s[1]; p <- s[2]
    X <- matrix(rnorm(n*p),n)
    D <- design_matrix(X)
    for (poisson in c(FALSE,TRUE)) {
        y <- as.double(if (poisson) rpois(n,1) else rbinom(n,1,.5))
        for (t in c(1L,4L)) {
            options(xtx.threads=t)
            ref <- fit("eager",poisson)
            a <- replicate(6,{
                times <- setNames(numeric(3),modes)
                for(mode in sample(modes)) {
                    start <- clock()
                    z <- fit(mode,poisson)
                    times[mode] <- (clock()-start)/1e6
                    stopifnot(ref$it==z$it,isTRUE(all.equal(ref,z,check.attributes=FALSE,tolerance=1e-8)))
                }
                times
            })
            cat(if(poisson)"poisson" else "logit",n,p,t,ref$it,round(apply(a[,-1],1,median),4),sep=",")
            cat("\n")
        }
    }
}
