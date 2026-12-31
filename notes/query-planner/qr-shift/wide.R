library(XtX)
args <- commandArgs(TRUE)
mode <- args[1]; p <- as.integer(args[2]); n <- as.integer(args[3]); t <- as.integer(args[4])
options(xtx.threads=t)
L <- p %/% 2L
set.seed(30)
d <- data.frame(x=1e5+rnorm(n),f=factor((seq_len(n)-1L)%%L,levels=0:(L-1L)),b=runif(n)>.5)
D <- design_matrix(if (p%%2) ~ f+b+f:x else ~ f+f:x,d)
stopifnot(ncol(D)==p)
rss <- function() as.integer(gsub("[^0-9]","",grep("VmHWM",readLines("/proc/self/status"),value=TRUE)))
nw <- 0L
start <- rss()
t0 <- proc.time()[3]
a <- withCallingHandlers(XtX:::xtx_p_center(D),warning=function(w) nw <<- nw+1L)
elapsed <- proc.time()[3]-t0
peak <- rss()
err <- ""
if (!is.null(a)) {
    j <- as.integer(seq(1,n,length.out=min(10,n)))
    err <- max(abs(as.matrix(D[j,,drop=FALSE]) %*% a$T - as.matrix(a$x[j,,drop=FALSE])))
}
cat("r",mode,p,n,t,as.integer(!is.null(a)),elapsed,start,peak,err,nw,sep=",")
cat("\n")
