library(XtX)
clock <- microbenchmark::get_nanotime
set.seed(178)
options(xtx.dedup=FALSE)
cat('shape,n,p,Q,G,nk,threads,policy,structured_ms,relerr\n')
n <- 300000L
d <- data.frame(f=factor(sample.int(127,n,TRUE)), a=factor(sample.int(7,n,TRUE)),
                x=rnorm(n), y=sample.int(120L,n,TRUE), b=sample(c(TRUE,FALSE),n,TRUE))
w <- matrix(runif(n,.5,1.5),n)
for (shape in c('dense','sparse','treatment','mixed','numeric','factorial')) {
    D <- switch(shape,
        dense=design_matrix(~f,d,contrasts.arg=list(f=matrix(rnorm(127*61),127))),
        sparse=design_matrix(~f,d,contrasts.arg=list(f=diag(127)[,1:61])),
        treatment=design_matrix(~f,d),
        mixed=design_matrix(~x*y*b*a,d),
        numeric=design_matrix(~x*y,d),
        factorial=design_matrix(~a*f,d))
    J <- XtX:::as_jac(D)
    Q <- nrow(.Call(XtX:::C_xtx_fe_struct_gsum,D,w,list(rep(1L,n)),1L,1L)[[1]])
    for (G in if(shape=='factorial') list(64L,4096L) else list(64L,2400L,c(19200L,19200L),76800L)) {
        codes <- lapply(G,function(g) sample(rep(seq_len(g),length.out=n)))
        fit <- .Call(XtX:::C_xtx_gsum_fits,D,G)
        for(T in 1:2) {
            run <- function() {
                M <- .Call(XtX:::C_xtx_fe_struct_gsum,D,w,codes,G,T)
                lapply(M,function(m) .Call(XtX:::C_xtx_contract_gsum,D,m))
            }
            y <- run()
            err <- max(vapply(seq_along(G),function(k) {
                z <- t(.Call(XtX:::C_xtx_jac_crossprod,J,w,codes[[k]],G[k],NULL,T))
                max(abs(y[[k]]-z))/max(1,max(abs(z)))
            },0.))
            stopifnot(err<1e-9)
            rm(y)
            times <- replicate(3,{
                if(G[1]>2400) gc(FALSE)
                t0 <- clock()
                run()
                (clock()-t0)/1e6
            })
            cat(shape,n,ncol(D),Q,G[1],length(G),T,if(fit)'structured' else 'rows',median(times),err,sep=',')
            cat('\n')
        }
    }
}
