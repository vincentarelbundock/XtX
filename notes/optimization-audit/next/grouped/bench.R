library(XtX)
clock <- microbenchmark::get_nanotime
a <- commandArgs(TRUE)
T <- as.integer(a[1])
mode <- a[2]
r <- as.integer(a[3])
options(xtx.threads=T,xtx.dedup=FALSE)
stopifnot(XtX:::design_threads()==T)
force_route <- function(x) Sys.setenv(GROUPED_ROUTE=x)
cat("mode,kind,n,p,q,groups,skew,weighted,workers,grid,stock,relative_error,rows_ms,struct_ms\n")
test <- function(f,kind,n,p,q,G,skew,w,grid,stock) {
    force_route('rows')
    y <- f()
    force_route('structured')
    x <- f()
    er <- max(abs(x-y))/max(1,max(abs(y)))
    stopifnot(er<1e-9, identical(dim(x),dim(y)))
    force_route('')
    z <- f()
    stopifnot(identical(z,if(stock) x else y))
    rm(x,y,z)
    methods <- c('rows','structured')
    times <- matrix(NA_real_,r,2L)
    ids <- sample(1:2)
    for(i in seq_len(r)) {
        ids <- rev(ids)
        for(j in ids) {
            force_route(methods[j])
            t <- clock()
            f()
            times[i,j] <- (clock()-t)/1e6
        }
    }
    cat(paste(c(mode,kind,n,p,q,G,skew,!is.null(w),T,grid,if(stock)'struct' else 'rows',er,
        apply(times,2,median)),collapse=','),'\n',sep='')
    flush(stdout())
}
nums <- function(n,p) as.data.frame(matrix(rnorm(n*p),n))
fac <- function(n,L) factor(sample(rep_len(seq_len(L),n)))
bygroup <- function(kind,m,G,skew,weight) {
    n <- G*m
    set.seed(142+n+G)
    g <- sample(rep_len(seq_len(G),n))
    if(skew) g[sample.int(n,round(.95*n))] <- 1L
    data <- switch(kind, numeric=nums(n,31L), wide=nums(n,95L), narrow=nums(n,3L),
        integer=as.data.frame(matrix(sample(-50:50,n*31,TRUE),n)),
        logical=as.data.frame(matrix(sample(c(TRUE,FALSE),n*15,TRUE),n)),
        factor=data.frame(f=fac(n,128)), slope=data.frame(x=rnorm(n),f=fac(n,64)),
        mixed=cbind(nums(n,15L),f=fac(n,49)))
    X <- design_matrix(if(kind=='slope') ~ x*f else ~ .,data)
    p <- ncol(X)
    w <- if(weight) runif(n,.1,2)
    stopifnot(XtX:::xtx_struct_ok(X))
    partition <- function() XtX:::xtx_gram_groups_loop(X,NULL,NULL,NULL,g,G,w)
    force_route('structured')
    stopifnot(!is.null(partition()))
    f <- function() {
        z <- partition()
        if(is.null(z)) XtX:::xtx_gram_sel(X,codes=g,G=G,weights=w) else z
    }
    test(f,kind,n,p,p,G,skew,w,NA,m>=2048L)
}
rect <- function(kind,n,L,K,weight) {
    set.seed(343+n+L)
    make <- function(a) {
        data <- switch(kind,factor=data.frame(f=a),slope=data.frame(f=a,x=rnorm(n)),
            mixed=cbind(nums(n,16L),f=a),wide=cbind(nums(n,48L),f=a),
            integer=data.frame(f=a,i=sample.int(1000L,n,TRUE)),
            logical=data.frame(f=a,i=sample(c(TRUE,FALSE),n,TRUE)))
        design_matrix(if(kind=='slope') ~ f*x else ~ .,data)
    }
    X <- make(fac(n,L))
    Y <- make(fac(n,K))
    w <- if(weight) runif(n,.1,2)
    stopifnot(XtX:::xtx_struct_ok(X),XtX:::xtx_struct_ok(Y))
    check <- function() !is.null(.Call(XtX:::C_xtx_cross,X,Y,w,XtX:::the$table_cap,T))
    force_route('structured')
    stopifnot(check())
    force_route('')
    stock <- check()
    stopifnot(stock==(L*K<=n))
    test(function() XtX:::xtx_gram(X,Y,w),kind,n,ncol(X),ncol(Y),0L,FALSE,w,L*K,stock)
}
if(mode=='groups') {
    for(kind in c('narrow','numeric','wide','integer','logical','mixed','factor','slope')) {
        for(m in c(128L,1024L,2047L,2048L,2049L,8192L))
            bygroup(kind,m,8L,FALSE,FALSE)
        for(m in c(1024L,2048L,8192L))
            bygroup(kind,m,8L,TRUE,TRUE)
        for(G in c(2L,64L)) bygroup(kind,2048L,G,FALSE,TRUE)
    }
} else if(mode=='rect') {
    for(kind in c('factor','integer','logical','slope','mixed','wide')) {
        for(L in c(64L,256L)) {
            n <- L*L
            for(K in c(L/4L,L-1L,L,L+1L,2L*L,4L*L)) rect(kind,n,L,as.integer(K),FALSE)
            for(K in c(L,2L*L)) rect(kind,n,L,K,TRUE)
        }
        if(kind!='slope') for(K in c(512L,513L,1024L)) rect(kind,262144L,512L,K,FALSE)
    }
} else if(mode=='tails') {
    for(kind in c('narrow','numeric','mixed','factor','slope')) {
        bygroup(kind,32L,if(kind %in% c('factor','slope')) 256L else 1024L,FALSE,FALSE)
        bygroup(kind,127L,if(kind %in% c('factor','slope')) 128L else 512L,TRUE,TRUE)
    }
    for(kind in c('factor','mixed','wide')) {
       for(n in c(4096L,65536L)) for(L in c(512L,1024L,2048L)) rect(kind,n,L,L,FALSE)
    }
} else stop('unknown mode')
