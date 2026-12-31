library(XtX)
clock <- microbenchmark::get_nanotime
set <- XtX:::xtx_min_chunk_rows
cat("op,n,request,trial,variant,workers,calls,ms,cpu_ms\n")
run <- function(label,f) {
    set(-2)
    ref <- f(1L)
    for(trial in 1:5) for(v in sample(0:1)) {
        set(-2-v)
        y <- f(t)
        k <- set(-1)
        stopifnot(isTRUE(all.equal(y,ref,tolerance=1e-9)))
        cpu <- proc.time()
        start <- clock()
        for(i in 1:10000) f(t)
        ms <- (clock()-start)/1e6
        cpu <- sum((proc.time()-cpu)[1:2])*1000
        cat(paste(c(label,n,t,trial,v,k,10000,ms,cpu),collapse=","),"\n",sep="")
    }
}
for(t in c(2L,8L)) for(n in c(128L,2048L,8192L)) {
    set.seed(8249+n)
    g <- sample.int(16L,n,TRUE)
    v <- rnorm(n)
    run("vector", function(T) .Call(XtX:::C_xtx_fe_gsum,g,16L,v,T))
    if(n==128L) {
        A <- XtX:::as_jac(design_matrix(~x+i+b,data.frame(x=v,i=g,b=g>8)))
        run("crossprod",function(T) .Call(XtX:::C_xtx_jac_crossprod,A,v,NULL,1L,NULL,T))
    }
}
