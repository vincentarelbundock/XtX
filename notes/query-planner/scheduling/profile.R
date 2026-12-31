library(XtX)
dyn.load(file.path(Sys.getenv("SCRATCH"),"rss.so"))
Sys.setenv(OMP_NUM_THREADS=4)
options(xtx.threads=1L)
clock <- microbenchmark::get_nanotime
probe <- XtX:::xtx_min_chunk_rows
jac <- XtX:::as_jac
diagJ <- function(J,t) .Call(XtX:::C_xtx_jac_gram_diag,J,NULL,NULL,t)
rhs <- function(J,t,y,grp=NULL) .Call(XtX:::C_xtx_jac_crossprod,J,y,grp,if(is.null(grp)) 1L else 8L,NULL,t)
sel <- function(J,t,B=NULL,rows=NULL,grp=NULL) .Call(XtX:::C_xtx_jac_gram_sel,J,B,c(1L,2L,1L),NULL,NULL,rows,grp,8L,t)
cat("op,n,mode,workers,chosen,batch,wall_us,cpu_us,peak_MiB,delta_MiB,absdiff,polls,max_poll_ms\n")
run <- function(op,f,long=FALSE,truth=NULL) {
    probe(-10)
    ref <- f(1L)
    if (!is.null(truth)) ref <- truth
    modes <- if(long)c(0,4,8,14) else 0:3
    jobs <- expand.grid(mode=modes,t=c(1L,4L))
    if (!long) jobs <- subset(jobs,t!=1L|mode==0)
    stats <- list()
    for (r in 1:5) for (k in sample(seq_len(nrow(jobs)))) {
        t <- jobs$t[k]; m <- jobs$mode[k]
        probe(-10-m)
        start <- clock(); z<-f(t); warm <- clock()-start
        gap<-probe(-3); ticks<-probe(-4); choice<-probe(-2)
        stopifnot(identical(z,f(t)))
        if (is.null(truth)) stopifnot(isTRUE(all.equal(z,ref,tolerance=1e-8)))
        if (r==1) {
            .C("begin_rss"); invisible(f(t)); mem <- .C("end_rss",double(2))[[1]]
            stats[[k]] <- list(choice=choice,mem=mem,diff=max(abs(z-ref)),ticks=ticks)
        }
        count <- if (long) 1L else min(300L,ceiling(2e6/max(warm,1)))
        cpu <- proc.time(); start<-clock()
        for(i in seq_len(count)) f(t)
        wall <- (clock()-start)/1e3/count
        cpu <- sum((proc.time()-cpu)[1:2])*1e6/count
        s <- stats[[k]]
        s$rows <- rbind(s$rows,c(count,wall,cpu,gap))
        stats[[k]]<-s
    }
    for(k in seq_len(nrow(jobs))) {
        s<-stats[[k]]; z<-s$rows
        cat(op,n,jobs$mode[k],jobs$t[k],s$choice,sum(z[,1]),round(median(z[,2]),3),
            round(weighted.mean(z[,3],z[,1]),3),round(s$mem,3),s$diff,s$ticks,round(max(z[,4]),3),sep=",")
        cat("\n")
    }
}
for(n in c(128L,512L,2048L,8192L,16384L,65536L,262144L)) {
    set.seed(n)
    d <- data.frame(x=rnorm(n),i=sample(1:8,n,TRUE),b=sample(c(TRUE,FALSE),n,TRUE),
                    g=factor(sample(1:16,n,TRUE)))
    a <- design_matrix(~0+x,d); j <- jac(a)
    b <- design_matrix(~x*g+i+b,d); k <- jac(b)
    dense <- jac(design_matrix(~x+i+b+x:i,d))
    h <- as.integer(d$g) %% 8L+1L
    Y <- matrix(rnorm(n*3L),n); idx <- sample.int(n,n%/%2L,TRUE)
    mixed <- XtX:::xtx_combine(b,runif(n),b,runif(n))
    run("group",function(t).Call(XtX:::C_xtx_fe_gsum,h,8L,d$x,t))
    run("narrow",function(t)diagJ(j,t))
    run("dense",function(t)diagJ(dense,t))
    run("factor",function(t)diagJ(k,t))
    run("two",function(t)diagJ(mixed,t))
    run("group_rhs",function(t)rhs(k,t,Y,h))
    run("repeated",function(t)sel(dense,t))
    run("rows",function(t)sel(k,t,rows=idx))
    run("group_gram",function(t)sel(k,t,grp=h))
    run("cross",function(t)sel(k,t,B=dense))
}
n<-1048576L
x<-rep(1,n); d<-data.frame(x=x)
j<-jac(design_matrix(~0+x,d))
w <- matrix(c(1e16,rep(1,n-2L),-1e16),n)
run("cancel",function(t)rhs(j,t,w),TRUE,truth=n-2)
run("long",function(t)diagJ(j,t),TRUE)
grp<-rep(1L,n)
run("wide_cancel",function(t).Call(XtX:::C_xtx_jac_crossprod,j,w,grp,65536L,NULL,t),TRUE,
    truth=c(n-2,rep(0,65535L)))
