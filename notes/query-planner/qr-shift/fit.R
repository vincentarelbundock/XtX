library(XtX)
args <- commandArgs(TRUE)
mode <- args[1]
dir <- args[2]
options(digits=17)
set.seed(733)
run <- function(kind, p, n, workers, permuted) {
    options(xtx.threads=workers)
    extra <- if (kind %in% c("alias","near")) 2L else 0L
    L <- (p-extra)%/%2L
    labels <- sprintf("L%03d",seq_len(L))
    f <- rep(labels,length.out=n)
    if (kind %in% c("rare","missing")) {
        f[f==labels[L]] <- labels[1]
        if (kind=="rare") f[n] <- labels[L]
    }
    set.seed(41+p)
    offset <- if (kind=="extreme") 1e6 else if (kind=="sum") 1000 else 1e4
    x <- offset + rnorm(n)
    b <- runif(n)>.5
    u <- sample(-5:5,n,replace=TRUE)
    z <- as.double(u) + if (kind=="near") rnorm(n)*1e-5 else 0
    y <- x-offset + .25*b + rnorm(n)
    d <- data.frame(f=factor(f,levels=labels),x,b,u,z,y)
    if (permuted) d <- d[sample(n),]
    fo <- if (extra && p%%2) ~ f+b+u+z+f:x else if (extra) ~ f+u+z+f:x else if (p%%2) ~ f+b+f:x else ~ f+f:x
    contrasts <- if (kind=="sum") list(f="contr.sum") else NULL
    X <- model.matrix(fo,d,contrasts.arg=contrasts)
    stopifnot(ncol(X)==p)
    q0 <- qr(X)
    i <- q0$pivot[seq_len(q0$rank)]
    b0 <- qr.coef(q0,d$y)
    e0 <- qr.resid(q0,d$y)
    name <- paste(kind,p,n,as.integer(permuted),sep="-")
    if (mode=="old" && workers==1 && kind!="sum") {
        write.csv(d,file.path(dir,paste0(name,".csv")),row.names=FALSE)
        writeLines(c(paste(i-1L,collapse=","),paste(b0[i],collapse=","),paste(e0,collapse=",")),
                   file.path(dir,paste0(name,".txt")))
    }
    warned <- 0L
    withCallingHandlers({
        trial <- replicate(5,{
            D <- design_matrix(fo,d,contrasts.arg=contrasts)
            t0 <- proc.time()[3]
            q <- qr(D)
            b1 <- qr.coef(q,d$y)
            list(elapsed=proc.time()[3]-t0,q=q,b=b1)
        },simplify=FALSE)
        q <- trial[[1]]$q
        b1 <- trial[[1]]$b
        err <- max(abs(b1[i]-b0[i])/(1+abs(b0[i])))
        re <- max(abs(qr.resid(q,d$y)-e0))
    },warning=function(w) warned <<- warned+1L)
    data.frame(mode,workers,name,rank=q$rank,pivot_ok=identical(q$pivot,q0$pivot),
        centered=sum(vapply(trial,function(t)!is.null(t$q$centered),FALSE)),
        time_ms=1000*median(vapply(trial,`[[`,0,"elapsed")),coef_err=err,resid_err=re,warnings=warned,
        peak_KiB=as.integer(gsub("[^0-9]","",grep("VmHWM",readLines("/proc/self/status"),value=TRUE))))
}
out <- list()
for (workers in c(1,4)) for (permuted in c(FALSE,TRUE)) {
    for (p in c(49,50,51)) for (kind in c("balanced","rare","missing","near","alias","extreme","sum"))
        out[[length(out)+1]] <- run(kind,p,1200L,workers,permuted)
    out[[length(out)+1]] <- run("balanced",128L,32768L,workers,permuted)
}
write.csv(do.call(rbind,out),stdout(),row.names=FALSE,quote=FALSE)
