# Verify dispatch and answers in the uninstrumented revised build.
library(XtX)
set.seed(483)
options(xtx.dedup=FALSE)
fac <- function(n,L) factor(sample(rep_len(seq_len(L),n)))
for(T in 1:2) {
    options(xtx.threads=T)
    for(i in 1:30) {
        n <- 1024L+sample.int(4096L,1L)
        L <- sample(10:192,1L)
        K <- sample(10:192,1L)
        a <- sample(c(0,1,4,12),1L)
        b <- sample(c(0,1,4,12),1L)
        make <- function(l,k) {
            d <- data.frame(f=fac(n,l))
            if(k) d <- cbind(d,as.data.frame(matrix(rnorm(n*k),n)))
            design_matrix(~.,d)
        }
        X <- make(L,a)
        Y <- make(K,b)
        w <- if(i%%2) runif(n,.1,1)
        cap <- (L+a+1)*(K+b+1)
        get <- function(limit) .Call(XtX:::C_xtx_cross,X,Y,w,limit,T)
        stock <- get(cap)
        should <- cap <= n*(a+2)*(b+2)
        stopifnot(should==!is.null(stock),is.null(get(cap-1)))
        m <- as.matrix(X)
        v <- as.matrix(Y)
        ref <- crossprod(m,if(is.null(w)) v else w*v)
        actual <- XtX:::xtx_gram(X,Y,w)
        stopifnot(max(abs(actual-ref))/max(1,max(abs(ref))) < 1e-10)
        # Full custom contrasts still use the original table capacity.
        q <- design_matrix(~f,data.frame(f=fac(n,L)),contrasts.arg=list(f="contr.sum"))
        stopifnot(!is.null(.Call(XtX:::C_xtx_cross,q,Y,w,1e7,T)))
    }
}
cat("60 rectangular checks passed\n")
