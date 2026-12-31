library(XtX)
dyn.load(commandArgs(TRUE)[1])
set.seed(512)
time <- microbenchmark::get_nanotime
cat("operation,n,p,order,threads,trial,ms,cpu_ms,rise_MiB,max_error\n")
run <- function(name, x, t, f) {
    options(xtx.threads=t)
    n <- nrow(x); p <- ncol(x)
    select <- function(i) if(i) Sys.setenv(PANEL_TRIAL=1) else Sys.unsetenv("PANEL_TRIAL")
    select(0)
    ref <- f()
    mem <- err <- numeric(2)
    wall <- cpu <- matrix(0,6,2)
    for(i in 0:1) {
        select(i)
        gc()
        cat("case",name,n,p,"F",t,i,sep=",",file=stderr());cat("\n",file=stderr())
        Sys.setenv(PANEL_LOG=1)
        z <- f()
        Sys.unsetenv("PANEL_LOG")
        stopifnot(isTRUE(all.equal(z,ref,tolerance=1e-9)))
        err[i+1] <- max(abs(unlist(z)-unlist(ref)))
        if(name=="gram") stopifnot(isSymmetric(z))
        invisible(.C("begin_rss"))
        z <- f()
        mem[i+1] <- .C("end_rss",double(2))[[1]][2]
    }
    for(j in 1:6) for(i in if(j%%2) 0:1 else 1:0) {
        select(i)
        before <- proc.time()
        start <- time()
        z <- f()
        wall[j,i+1] <- (time()-start)/1e6
        cpu[j,i+1] <- sum((proc.time()-before)[1:2])*1000
    }
    for(i in 0:1) {
        cat(name,n,p,"F",t,i,median(wall[,i+1]),median(cpu[,i+1]),mem[i+1],err[i+1],sep=",")
        cat("\n")
    }
}
for(shape in list(c(65536,8),c(20000,128),c(4097,513),c(512,2049))) {
    n <- shape[1]; p <- shape[2]; x <- matrix(rnorm(n*p),n)
    y <- rnorm(n)
    if(p < 1024) v <- matrix(rnorm(p*p),p)
    for(t in c(1L,4L)) {
        run("panel",x,t,function() design_fuse({list(diag(crossprod(x)),crossprod(x,y))}))
        if(p<1024) run("quad",x,t,function() design_fuse({diag(x%*%v%*%base::t(x))}))
    }
}
for(p in c(511,512,513,769)) {
    n <- 2048
    x <- matrix(rnorm(n*p),n)
    a <- data.frame(x=I(x),b=seq_len(n)%%2==1L,i=sample.int(5,n,TRUE),f=factor(seq_len(n)%%23))
    d <- design_matrix(~0+x,a)
    mixed <- design_matrix(~0+x+b+i+f,a)
    y <- matrix(rnorm(n*600),n)
    for(t in c(1L,4L)) {
        run("gram",x,t,function() crossprod(d))
        run("mixed",x,t,function() crossprod(mixed))
        run("response",x,t,function() crossprod(d,y))
    }
}
