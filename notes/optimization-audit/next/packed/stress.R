# Compare output classes and finite entries between builds.
library(XtX)
set.seed(105)
n <- 4099L
X <- matrix(rnorm(n*24L),n)
X[3000,1:4] <- c(NaN, NA_real_, Inf, -Inf)
X[3210,5:6] <- c(1e185,1e-185)
J <- XtX:::as_jac(design_matrix(~0+.,as.data.frame(X),na.action=na.pass))
draw <- function(i) {
    w <- if(i%%3) runif(n,-1,1)
    if(i%%3==1) w[3000] <- sample(c(Inf,NaN,NA_real_,1e185,1e-185),1)
    a <- sample(24,sample(1:34,1),replace=TRUE)
    b <- if(i%%4) sample(24,sample(1:34,1),replace=TRUE)
    .Call(XtX:::C_xtx_jac_gram_sel,J,NULL,a,b,w,NULL,NULL,1L,if(i%%2) 1L else 4L)
}
y <- lapply(1:120,draw)
path <- commandArgs(TRUE)[1]
if(!file.exists(path)) saveRDS(y,path) else {
    ref <- readRDS(path)
    for(i in seq_along(y)) {
        a <- y[[i]]
        b <- ref[[i]]
        keep <- is.finite(a)
        stopifnot(identical(keep,is.finite(b)), identical(is.nan(a),is.nan(b)),
                  identical(a[!keep],b[!keep]),
                  all(abs(a[keep]-b[keep])<=1e-9*pmax(1,abs(b[keep]))))
    }
}
