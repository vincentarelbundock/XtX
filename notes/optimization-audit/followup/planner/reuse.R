library(XtX)
clock <- microbenchmark::get_nanotime
options(xtx.dedup=FALSE,xtx.threads=1L)
set.seed(613)
n <- 120000L
w <- lapply(1:10,function(i)runif(n,.5,1.5))
make <- function(levels,nf,correlated=FALSE) {
    a <- sample.int(levels,n,TRUE)
    cols <- lapply(seq_len(nf),function(j) {
        b <- sample.int(levels,n,TRUE)
        if(correlated) b[seq_len(n*.99)] <- a[seq_len(n*.99)]
        factor(b)
    })
    names(cols) <- letters[1:nf]
    as.data.frame(cols)
}
cat('design,n,m,p,policy,route,builds,mults_per_build,elapsed_ms,retained_bytes,relerr\n')
for(id in c('add','num','cross','threeSmall','threeLarge','fourCorr','four','slopes')) {
    if(id %in% c('add','num','cross')) {
        m <- switch(id,add=68571L,num=50526L,cross=80001L)
        a <- sample(rep(seq_len(m)-1L,length.out=n))
        L <- ceiling(sqrt(m))
        d <- data.frame(a=factor(a%%L),b=factor(a%/%L))
    } else d <- switch(id,threeSmall=make(6,3),threeLarge=make(50,3),fourCorr=make(100,4,TRUE),
                         four=make(12,4),slopes=make(12,3))
    m <- nrow(unique(d))
    if(id %in% c('num','slopes')) d$x <- rnorm(n)
    if(id=='num') d$z <- rnorm(n)
    D <- design_matrix(switch(id,cross=~a*b,slopes=~(a+b+c)*x,~.),d)
    J <- XtX:::as_jac(D)
    p <- ncol(D)
    v <- rnorm(p)
    expected <- lapply(w,function(u) .Call(XtX:::C_xtx_jac_gram_mult,J,u,v,1L))
    stopifnot(XtX:::xtx_struct_ok(D,sums=TRUE))
    for(policy in sample(c('auto','Cells','Pairs','Rows'))) {
        Sys.setenv(STUDY_ROUTE=policy)
        moments <- if(policy=='Rows') 0L else 2L
        key <- paste0('gram_plan',moments)
        p0 <- .Call(XtX:::C_xtx_gop_plan,D,p,moments)
        route <- c('Rows','Cells','Pairs')[p0[1]+1]
        if(policy=='Pairs' && route!='Pairs') next
        bench <- function(builds,times,check=FALSE) {
            D$cache[[key]] <- NULL
            err <- 0
            start <- clock()
            for(i in seq_len(builds)) {
                u <- w[[i]]
                A <- XtX:::xtx_gram_build(D,u,0,TRUE,NULL,moments)
                if(A$compact) {
                    for(j in seq_len(times)) y <- .Call(XtX:::C_xtx_gop_apply,A$plan,A$numbers,v,FALSE)
                } else for(j in seq_len(times)) y <- .Call(XtX:::C_xtx_jac_gram_mult,J,u,v,1L)
                if(check) err <- max(err,max(abs(y-expected[[i]]))/max(1,max(abs(expected[[i]]))))
            }
            ms <- (clock()-start)/1e6
            stopifnot(err<1e-9,identical(p0,A$plan),identical(p0,D$cache[[key]]))
            c(ms,4*length(p0)+8*length(A$numbers),err)
        }
        test <- bench(10L,1L,TRUE)
        for(i in list(c(1,1),c(1,10),c(1,100),c(10,1))) {
            times <- replicate(3,bench(i[1],i[2])[1])
            cat(id,n,m,p,policy,route,i[1],i[2],median(times),test[2],test[3],sep=',')
            cat('\n')
        }
    }
}
