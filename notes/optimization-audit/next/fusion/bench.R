library(XtX)
clock <- microbenchmark::get_nanotime
hits <- 0L
options(xtx.dedup=FALSE, fusion.test=function(p,r) hits <<- hits+1L)
cat("kind,n,p,r,weighted,workers,base_fused,extra_bytes,off_ms,on_ms,direct_ms,trim_ms,relative_error\n")
set.seed(1425)
cases <- list(c(4096,63,4),c(4096,64,4),c(4096,65,4),c(4096,256,1),
              c(16384,16,15),c(16384,16,16),c(16384,16,17),c(16384,16,64),
              c(65536,16,1),c(65536,64,8),c(65536,128,1),
              c(1024,512,1),c(32768,8,128))
for(kind in c('numeric','indicator','mixed')) for(v in cases) {
    n <- v[1]; p <- v[2]; r <- v[3]
    X <- switch(kind,numeric=design_matrix(~.,as.data.frame(matrix(rnorm(n*(p-1)),n))),
        indicator=design_matrix(~g,data.frame(g=factor(sample(rep_len(1:p,n))))),
        mixed=design_matrix(~g+x+i+b,data.frame(g=factor(sample(rep_len(1:(p-3),n))),x=rnorm(n),
            i=sample(0:10,n,TRUE),b=sample(c(TRUE,FALSE),n,TRUE))))
    Y <- matrix(rnorm(n*r),n)
    w <- runif(n,.1,2)
    stopifnot(ncol(X)==p)
    for(weighted in c(FALSE,TRUE)) for(T in 1:2) {
        options(xtx.threads=T)
        f <- if(weighted) function() design_fuse({list(crossprod(X,weights=w),crossprod(w*X,Y))}) else
            function() design_fuse({list(crossprod(X),crossprod(X,Y))})
        Sys.setenv(FUSION='off')
        hits <- 0
        ref <- f()
        stopifnot(hits==0)
        Sys.setenv(FUSION='base')
        base <- f()
        observed <- hits
        stopifnot(observed==as.integer(p*p<=n && r<=p))
        err <- 0
        modes <- c('off','on','direct','trim')
        times <- matrix(NA_real_,3,4,dimnames=list(NULL,modes))
        for(j in 1:3) for(mode in sample(modes)) {
            Sys.setenv(FUSION=mode)
            hits <- 0
            t <- clock()
            val <- f()
            times[j,mode] <- (clock()-t)*1e-6
            stopifnot(hits==as.integer(mode!='off'))
            if(j==1) {
                stopifnot(isTRUE(all.equal(val,ref,tolerance=1e-9)))
                for(a in 1:2)
                    err <- max(err,max(abs(ref[[a]]-val[[a]]))/max(1,max(abs(ref[[a]]))))
            }
        }
        cat(paste(c(kind,n,p,r,as.integer(weighted),T,observed,8*(p+r)^2,apply(times,2,median),err),collapse=','),'\n',sep='')
    }
}
