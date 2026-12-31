library(XtX)
clock <- microbenchmark::get_nanotime
set <- XtX:::xtx_min_chunk_rows
args <- commandArgs(TRUE)
threads <- as.integer(args[1])
trials <- as.integer(args[2])
cat("op,n,request,base,no_floor,products,no_fixed,both,all,trial,workers,calls,us,max_error\n")
run <- function(name,f) {
    set(-2)
    ref <- f(1L)
    modes <- c(0,1,2,4,6,7)
    choices <- vapply(modes,function(v) {
        set(-2-v)
        ans <- f(threads)
        k <- set(-1)
        stopifnot(k>=1,isTRUE(all.equal(ans,ref,tolerance=1e-9)))
        k
    },integer(1))
    use <- unique(c(1L,choices))
    for (trial in seq_len(trials)) for (idx in sample.int(length(use))) {
        k <- use[idx]
        set(if(k==1L) -2 else -2-modes[match(k,choices)])
        t <- if(k==1L) 1L else threads
        ts <- clock()
        ans <- f(t)
        us <- (clock()-ts)/1e3
        stopifnot(set(-1)==k)
        reps <- max(1L,min(1000L,ceiling(1800/us)))
        start <- clock()
        for(i in seq_len(reps)) f(t)
        us <- (clock()-start)/reps/1e3
        cat(paste(c(name,n,threads,choices,trial,k,reps,us,max(abs(ans-ref))),collapse=","),"\n",sep="")
    }
}
for(n in c(32L,128L,512L,1024L,2048L,8192L,32768L,131072L)) {
    set.seed(868+n)
    x <- as.data.frame(matrix(rnorm(n*63L),n))
    D <- XtX:::as_jac(design_matrix(~.,x))
    w <- runif(n)
    g <- sample.int(16L,n,TRUE)
    v <- rnorm(n)
    for (dim in list(c(1,1),c(1,64),c(8,64),c(64,8),c(32,32),c(32,0),c(4,4),c(64,63))) {
        a <- seq_len(dim[1]); b <- if(dim[2]) seq_len(dim[2]) else NULL
        if(n*length(a)*max(dim)>7e7) next
        for(group in c(FALSE,TRUE)) {
            if(group && prod(dim) > 1024) next
            codes <- if(group) g else NULL
            wt <- if(group) w else NULL
            run(paste(c("gram",dim,as.integer(group)),collapse="_"),
              function(t) .Call(XtX:::C_xtx_jac_gram_sel,D,NULL,a,b,wt,NULL,codes,16L,t))
        }
    }
    M <- XtX:::as_jac(design_matrix(~ x * f + b + i,data.frame(x=v,f=factor(g),b=w>.5,i=g)))
    Y <- matrix(rnorm(n*4),n)
    run("mixed4",function(t) .Call(XtX:::C_xtx_jac_crossprod,M,Y,NULL,1L,NULL,t))
    run("mixedG",function(t) .Call(XtX:::C_xtx_jac_crossprod,M,Y,g,16L,NULL,t))
    run("mixed1",function(t) .Call(XtX:::C_xtx_jac_crossprod,M,v,NULL,1L,NULL,t))
    run("vector",function(t) .Call(XtX:::C_xtx_fe_gsum,g,16L,v,t))
}
# Hold out larger outputs where replication and merging can dominate.
for(n in c(4096L,32768L,131072L)) {
    set.seed(428+n)
    Z <- as.data.frame(matrix(rnorm(n*31L),n))
    D <- XtX:::as_jac(design_matrix(~ .,Z))
    a <- seq_len(16L)
    b <- seq_len(32L)
    w <- runif(n)
    for(G in c(64L,512L,2048L)) {
        codes <- sample.int(G,n,TRUE)
        run(paste0("held",G), function(t) .Call(XtX:::C_xtx_jac_gram_sel,D,NULL,a,b,w,NULL,codes,G,t))
    }
}
