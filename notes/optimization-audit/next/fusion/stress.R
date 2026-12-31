library(XtX)
set.seed(33)
options(xtx.dedup=FALSE,xtx.threads=2L,fusion.test=function(p,r) hit <<- hit+1)
n <- 4097L
w <- runif(n,-1,1)
g <- factor(sample(1:64,n,TRUE))
x <- rnorm(n)
b <- as.data.frame(matrix(rnorm(n*513),n))
for(kind in c('wide','mixed','factor','dense')) {
    X <- switch(kind,wide=design_matrix(~.,b), mixed=design_matrix(~x*g,data.frame(x,g)),
                factor=design_matrix(~0+g,data.frame(g)),dense=design_matrix(~g,data.frame(g), contrasts.arg=list(g="contr.sum")))
    Y <- matrix(rnorm(n*if(kind=='wide') 3 else 17),n)
    for(weighted in c(FALSE,TRUE)) {
        hit <- 0
        ref <- if(weighted) list(crossprod(X,weights=w),crossprod(w*X,Y)) else list(crossprod(X),crossprod(X,Y))
        for(mode in c('on','direct','trim')) {
            Sys.setenv(FUSION=mode)
            ans <- if(weighted) design_fuse({list(crossprod(X,weights=w),crossprod(w*X,Y))}) else
                design_fuse({list(crossprod(X),crossprod(X,Y))})
            stopifnot(isTRUE(all.equal(ans,ref,tolerance=1e-9)))
        }
        message(kind, ' ', weighted,' ',hit)
        stopifnot(hit==3)
    }
}
