source("trial.R")
options(xtx.dedup=NULL)
set.seed(712)
queries <- list(
    moments=alist(gram_diagonal(D),gram_diagonal(D,weights=w),colSums(D)),
    scores=alist(crossprod(D,y),crossprod(D,z),crossprod(D,w),crossprod(D,h)),
    fit=alist(D %*% b,crossprod(D,y-D %*% b),sum((y-D %*% b)*(y-D %*% b))),
    grouped=alist(design_statistic(D,"sum",by=g),gram_diagonal(D,weights=h),crossprod(D,z)),
    sandwich=alist(crossprod(D,weights=h),gram_diagonal(D,weights=w),crossprod(D,y),crossprod(D,z)))
invisible(gc.time(TRUE))
cat("kind,workers,mode,rep,ms,cpu_ms,gc_ms\n")
for (kind in c("numeric","integer")) {
    env <- make_env(kind,131073,16)
    f <- make_call(queries$sandwich,env,TRUE)
    for (T in c(1L,8L,1L)) {
        options(xtx.threads=T)
        for(i in c(1,4,3,2)) {
            options(xtx.query.study=modes[[i]])
            invisible(f())
        }
        for(j in seq_len(11)) for(i in sample(c(1,4,3))) {
            options(xtx.query.study=modes[[i]])
            g <- gc.time()
            a <- proc.time()
            z <- f()
            tm <- proc.time()-a
            cat(paste(c(kind,T,names(modes)[i],j,1000*tm[3],1000*sum(tm[1:2]),1000*(gc.time()-g)[3]),collapse=","),"\n",sep="")
        }
    }
}
