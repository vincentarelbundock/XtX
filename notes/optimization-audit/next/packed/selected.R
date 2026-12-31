library(XtX)
clock <- microbenchmark::get_nanotime
options(xtx.dedup=FALSE)
cat("kind,n,p,a,b,layout,weighted,threads,ms,error\n")
for (shape in list(c(2048L,32L),c(65536L,128L),c(16384L,256L),c(262144L,64L))) {
    n <- shape[1]; p <- shape[2]
    set.seed(n+p)
    kind <- if (p==256L) "integer" else "continuous"
    m <- if(kind=="integer") matrix(sample(-50:50,n*(p-1),TRUE),n) else matrix(rnorm(n*(p-1)),n)
    D <- design_matrix(~.,as.data.frame(m))
    M <- cbind(1,m)
    weight <- runif(n,-1,1)
    for(layout in c("square","strip","reverse","repeat","vector")) {
        a <- switch(layout, square=seq_len(p/4), strip=seq_len(p/16),reverse=seq_len(p),
                    'repeat'=rep(seq_len(p/8),2),vector=1L)
        b <- switch(layout, square=a, strip=seq_len(p),reverse=seq_len(p/16),
                    'repeat'=p+1L-seq_len(p/4),vector=seq_len(p))
        for(weighted in c(FALSE,TRUE)) {
            w <- if(weighted) weight else NULL
            X <- M[,a,drop=FALSE]
            ref <- crossprod(if(weighted) w*X else X,M[,b,drop=FALSE])
            for(t in c(1L,4L)) {
                options(xtx.threads=t)
                f <- function() XtX:::xtx_gram_sel(D,cx=a,cy=b,weights=w)
                error <- max(abs(f()-ref)/pmax(1,abs(ref)))
                stopifnot(error<1e-9)
                ms <- median(replicate(5L,{start <- clock(); f(); (clock()-start)/1e6}))
                cat(paste(c(kind,n,p,length(a),length(b),layout,weighted,t,ms,error),collapse=','),'\n',sep='')
            }
        }
    }
}
