library(XtX)
clock <- microbenchmark::get_nanotime
set.seed(178)
options(xtx.dedup=FALSE)
cat('shape,n,p,Q,G,nk,threads,policy,table_MiB,output_MiB,structured_ms,rows_ms,relerr\n')
for (n in c(300000L,2400000L)) {
    d <- data.frame(f=factor(sample.int(127,n,TRUE)))
    w <- matrix(runif(n,.5,1.5),n)
    for (shape in c('treatment','sparse61','sparse62','dense61','dense62')) {
        if(n>300000L && !shape %in% c('treatment','sparse61')) next
        ca <- switch(shape,
            treatment=NULL, sparse61=diag(127)[,1:61], sparse62=diag(127)[,1:62],
            dense61=matrix(rnorm(127*61),127), dense62=matrix(rnorm(127*62),127))
        D <- if(is.null(ca)) design_matrix(~f,d) else design_matrix(~f,d,contrasts.arg=list(f=ca))
        J <- XtX:::as_jac(D)
        p <- ncol(D)
        stopifnot(XtX:::xtx_struct_ok(D),XtX:::jac_kernel_ok(J))
        Q <- nrow(.Call(XtX:::C_xtx_fe_struct_gsum,D,w,list(rep(1L,n)),1L,1L)[[1]])
        stopifnot(Q==128)
        for (G in list(64L,262144L,262145L,c(131073L,131073L))) {
            if(n>300000L && G[1]!=262145L) next
            codes <- lapply(G,function(g) sample(rep(seq_len(g),length.out=n)))
            fit <- .Call(XtX:::C_xtx_gsum_fits,D,G)
            for (T in if(G[1]==64L || n>300000L) 1:2 else 1L) {
                candidates <- list(
                    structured=function() {
                        M <- .Call(XtX:::C_xtx_fe_struct_gsum,D,w,codes,G,T)
                        lapply(M,function(m) .Call(XtX:::C_xtx_contract_gsum,D,m))
                    },
                    rows=function() lapply(seq_along(G),function(k)
                        t(.Call(XtX:::C_xtx_jac_crossprod,J,w,codes[[k]],G[k],NULL,T))))
                y <- candidates$structured()
                z <- candidates$rows()
                err <- max(vapply(seq_along(G),function(k)
                    max(abs(y[[k]]-z[[k]]))/max(1,max(abs(y[[k]]))),0.))
                stopifnot(err<1e-9)
                rm(y,z)
                times <- matrix(NA_real_,3,2)
                order <- sample(1:2)
                for(i in 1:3) {
                    order <- rev(order)
                    for(j in order) {
                        if(G[1]>64L) gc()
                        t0 <- clock()
                        candidates[[j]]()
                        times[i,j] <- (clock()-t0)/1e6
                    }
                }
                cat(shape,n,p,Q,G[1],length(G),T,if(fit)'structured' else 'rows',8*Q*sum(G)/2^20,
                    8*p*sum(G)/2^20,median(times[,1]),median(times[,2]),err,sep=',')
                cat('\n')
            }
        }
    }
}
