library(XtX)
clock <- microbenchmark::get_nanotime
paired <- "--paired" %in% commandArgs(TRUE)
if (paired) input <- file("stdin","r")
step <- function() if (paired) {
    flush(stdout())
    stopifnot(readLines(input,1) == "go")
}
options(xtx.dedup=FALSE)
cat("kind,n,p,r,weighted,workers,ms,error\n")
set.seed(1425)
cases <- list(c(4096,63,4),c(4096,64,4),c(4096,65,4),c(4096,256,1),
              c(16384,16,15),c(16384,16,16),c(16384,16,17),c(16384,16,64),
              c(65536,16,1),c(65536,64,8),c(65536,128,1),
              c(1024,512,1),c(32768,8,128))
for(kind in c('numeric','indicator','mixed')) for(v in cases) {
    step()
    n <- v[1]; p <- v[2]; r <- v[3]
    X <- switch(kind,numeric=design_matrix(~.,as.data.frame(matrix(rnorm(n*(p-1)),n))),
        indicator=design_matrix(~g,data.frame(g=factor(sample(rep_len(1:p,n))))),
        mixed=design_matrix(~g+x+i+b,data.frame(g=factor(sample(rep_len(1:(p-3),n))),x=rnorm(n),
            i=sample(0:10,n,TRUE),b=sample(c(TRUE,FALSE),n,TRUE))))
    Y <- matrix(rnorm(n*r),n)
    w <- runif(n,.1,2)
    stopifnot(ncol(X)==p)
    for(weighted in c(FALSE,TRUE)) for(T in c(1,4)) {
        step()
        options(xtx.threads=T)
        f <- if(weighted) function() design_fuse({list(crossprod(X,weights=w),crossprod(w*X,Y))}) else
            function() design_fuse({list(crossprod(X),crossprod(X,Y))})
        ref <- if(weighted) list(crossprod(X,weights=w),crossprod(w*X,Y)) else
            list(crossprod(X),crossprod(X,Y))
        val <- f()
        stopifnot(isTRUE(all.equal(val,ref,tolerance=1e-9)))
        err <- max(vapply(1:2,function(a)
            max(abs(ref[[a]]-val[[a]]))/max(1,max(abs(ref[[a]]))),0.0))
        if (paired) { cat("ready\n"); step() }
        times <- replicate(5, {
            start <- clock()
            val <- f()
            (clock()-start)*1e-6
        })
        cat(paste(c(kind,n,p,r,as.integer(weighted),T,median(times),err),collapse=','),'\n',sep='')
    }
}
