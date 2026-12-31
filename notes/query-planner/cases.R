library(XtX)
source("planner.R")
clock <- microbenchmark::get_nanotime
options(xtx.dedup=FALSE)
queries <- list(
    normal=alist(crossprod(D),crossprod(D,y)),
    summary=alist(colSums(D),crossprod(D,y),crossprod(D,z),gram_diagonal(D,weights=w),design_statistic(D,"sum",by=g)),
    residual=alist(D %*% b,crossprod(D,w*(y-D %*% b)),sum((y-D %*% b)*(y-D %*% b)),gram_diagonal(D,weights=w)),
    diagnostics=alist(D %*% b,quadratic_diagonal(D,V),crossprod(D,y),colSums(D),gram_diagonal(D,weights=w)),
    mixed=alist(crossprod(D,weights=w),crossprod(D,w*y),crossprod(D,z),D %*% b,gram_diagonal(D),design_statistic(D,"sum",by=g)),
    multi=alist(crossprod(D,weights=w),crossprod(D,weights=h),crossprod(D,w*y),crossprod(D,h*z),colSums(D))
)
make_env <- function(kind,n,k) {
    g <- rep_len(1:17,n)
    d <- data.frame(f=factor(sample(rep_len(seq_len(k),n))),x=rnorm(n),
                    i=sample(0:9,n,TRUE), flag=sample(c(TRUE,FALSE),n,TRUE))
    D <- switch(kind,indicator=design_matrix(~f,d),interaction=design_matrix(~f*x+i+flag,d),
                mixed=design_matrix(~f+x+i+flag,d),
                numeric=design_matrix(~.,as.data.frame(matrix(rnorm(n*k),n))),
                integer=design_matrix(~.,as.data.frame(matrix(sample(0:9,n*k,TRUE),n))))
    p <- ncol(D)
    b <- rnorm(p)/sqrt(p)
    V <- crossprod(matrix(rnorm(p*p),p))/p
    w <- runif(n,-1,1)
    h <- runif(n)
    y <- rnorm(n)
    z <- rnorm(n)
    ng <- max(g)
    environment()
}
make_call <- function(roots,env,fuse) {
    expr <- as.call(c(list(quote(list)),roots))
    if(fuse) expr <- call("design_fuse",as.call(list(quote(`{`),expr)))
    eval(call("function",as.pairlist(alist()),expr),env)
}
