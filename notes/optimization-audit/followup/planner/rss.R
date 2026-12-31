# Single-process high water mark per route. Use a fresh R process per call.
library(XtX)
a <- commandArgs(TRUE)
set.seed(198)
n <- 300000L
d <- data.frame(f=factor(sample.int(127,n,TRUE)))
D <- if(a[1]=="treatment") design_matrix(~f,d) else design_matrix(~f,d,contrasts.arg=list(f=diag(127)[,1:61]))
J <- XtX:::as_jac(D)
G <- rep(262144L,as.integer(a[2]))
codes <- lapply(G,function(g) sample(rep(seq_len(g),length.out=n)))
w <- matrix(runif(n,.5,1.5),n)
stopifnot(.Call(XtX:::C_xtx_gsum_fits,D,G))
rss <- function(key) as.double(strsplit(grep(paste0("^",key,":"),readLines("/proc/self/status"),value=TRUE),"[[:space:]]+")[[1]][2])/1024
invisible(gc())
baseline <- rss("VmRSS")
if(a[3]=='structured') {
    M <- .Call(XtX:::C_xtx_fe_struct_gsum,D,w,codes,G,1L)
    products <- lapply(M,function(m) .Call(XtX:::C_xtx_contract_gsum,D,m))
} else products <- lapply(seq_along(G),function(k)
        t(.Call(XtX:::C_xtx_jac_crossprod,J,w,codes[[k]],G[k],NULL,1L)))
peak <- rss("VmHWM")
cat(a[1],length(G),a[3],baseline,peak,peak-baseline,sum(vapply(products,sum,0.)),sep=",")
cat("\n")
