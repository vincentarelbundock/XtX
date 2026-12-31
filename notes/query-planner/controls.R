source("cases.R")
source("bridge.R")
record <- function(...) info <<- list(...)
set.seed(140)
cat("kind,n,p,threads,query,stock,convert_once,preconverted,shared,shared_preconverted,combined_rhs\n")
control <- function(kind,n,k,T,what) {
    options(xtx.threads=T)
    d <- as.data.frame(matrix(sample.int(10L,n*k,TRUE),n))
    x <- as.data.frame(lapply(d,as.double))
    e <- make_env("numeric",n,k)
    e$D <- design_matrix(~.,d)
    f <- list2env(as.list(e),parent=parent.env(e))
    f$D <- design_matrix(~.,x)
    roots <- if(what=="many_scores") alist(crossprod(D,y),crossprod(D,z),crossprod(D,w),crossprod(D,h)) else queries[[what]]
    original <- make_call(roots,e,TRUE)
    cached <- make_call(roots,f,TRUE)
    prepared <- f$D
    convert <- function() {
        # Include creation of a fresh double design from original integer data.
        f$D <- design_matrix(~.,as.data.frame(lapply(d,as.double)))
        on.exit(f$D <- prepared)
        cached()
    }
    many <- function() {
        M <- crossprod(e$D,cbind(e$y,e$z,e$w,e$h))
        lapply(1:4,function(i) M[,i,drop=FALSE])
    }
    modes <- list(NULL,NULL,NULL,bridge(layout=2L),bridge(layout=2L),NULL)
    fun <- list(original,convert,cached,original,cached,many)
    ids <- if(what=="many_scores") 1:6 else 1:5
    options(xtx.query.study=NULL)
    ref <- original()
    for (j in ids) {
        options(xtx.query.study=modes[[j]])
        info <<- NULL
        v <- fun[[j]]()
        if(j %in% 4:5) stopifnot(!is.null(info))
        stopifnot(isTRUE(all.equal(ref,v,check.attributes=FALSE,tolerance=1e-9)))
    }
    time <- matrix(NA_real_,7,6)
    for (r in 1:7) for (j in sample(ids)) {
        options(xtx.query.study=modes[[j]])
        t <- clock()
        ans <- fun[[j]]()
        time[r,j] <- (clock()-t)*1e-6
    }
    options(xtx.query.study=NULL)
    cat(paste(c(kind,n,k+1,T,what,apply(time,2,median)),collapse=","),"\n",sep="")
}
for(T in c(1L,4L)) for(k in c(8,32)) for(what in c("summary","residual","many_scores","mixed","normal"))
    control("integer",120001L,k,T,what)
