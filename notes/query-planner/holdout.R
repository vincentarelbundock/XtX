source("trial.R")
options(xtx.dedup=NULL)
set.seed(712)
queries <- list(
    moments=alist(gram_diagonal(D),gram_diagonal(D,weights=w),colSums(D)),
    scores=alist(crossprod(D,y),crossprod(D,z),crossprod(D,w),crossprod(D,h)),
    fit=alist(D %*% b,crossprod(D,y-D %*% b),sum((y-D %*% b)*(y-D %*% b))),
    grouped=alist(design_statistic(D,"sum",by=g),gram_diagonal(D,weights=h),crossprod(D,z)),
    sandwich=alist(crossprod(D,weights=h),gram_diagonal(D,weights=w),crossprod(D,y),crossprod(D,z)))
cat("kind,n,p,query,requested,stock_steps,live,panel_nodes,workers,split_nodes,stock,panel,split,native\n")
# Keep both arrays of results small relative to inputs even at high width.
for(kind in c("numeric","integer")) for(v in list(c(8191,3),c(32771,95),c(131073,16))) {
    env <- make_env(kind,v[1],v[2])
    env$g <- rep_len(1:701,env$n)
    for(T in c(1L,8L)) for(what in names(queries)) trial(env,what,T,5)
}
