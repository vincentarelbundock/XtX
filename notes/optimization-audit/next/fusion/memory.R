library(XtX)
set.seed(8230)
options(xtx.dedup=FALSE,xtx.threads=1L,fusion.test=function(p,r) NULL)
cat("n,p,r,mode,total_bytes,largest_bytes\n")
stopifnot(capabilities("profmem"))
f <- function() design_fuse({list(crossprod(X),crossprod(X,Y))})
for(v in list(c(1024,1024,1),c(4096,64,4),c(4096,8,512),c(32768,8,128))) {
    n <- v[1]; p <- v[2]; r <- v[3]
    X <- design_matrix(~g,data.frame(g=factor(sample(rep_len(1:p,n)))))
    Y <- matrix(rnorm(n*r),n)
    for(mode in c('off','on','direct','trim')) {
        Sys.setenv(FUSION=mode)
        invisible(f()); invisible(f())
        file <- tempfile()
        Rprofmem(file,threshold=0)
        invisible(f())
        Rprofmem(NULL)
        x <- readLines(file)
        unlink(file)
        bytes <- as.numeric(sub(' .*','',grep('^[0-9]',x,value=TRUE)))
        cat(paste(c(n,p,r,mode,sum(bytes),max(bytes)),collapse=','),'\n',sep='')
    }
}
