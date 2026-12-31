library(XtX)
dyn.load(Sys.getenv("GRAM_R_SO"))
set.seed(184)
cat("threads,n,p,bits,formula_ms,dense_ms,repack_ms\n")
for (shape in list(c(100003L,16L), c(32003L,128L), c(4099L,256L))) {
    n <- shape[1]
    p <- shape[2]
    for (bits in c(1L,2L,4L)) {
        M <- matrix(sample.int(2^bits, n*(p-1L), replace=TRUE)-1L, n)
        D <- design_matrix(~ ., as.data.frame(if (bits == 1L) M == 1L else M))
        X <- cbind(1., M)
        stopifnot(all(X == as.matrix(D)))
        for (t in c(1L,4L)) {
            options(xtx.threads=t)
            funcs <- list(function() crossprod(D), function() crossprod(X),
                          function() .Call("bit_gram", X, bits, t))
            ref <- funcs[[2]]()
            for (f in funcs) stopifnot(all(f() == ref))
            times <- matrix(NA_real_, 7L, 3L)
            for (i in 1:7) for (j in sample.int(3)) {
                t0 <- as.numeric(Sys.time())
                funcs[[j]]()
                times[i,j] <- 1000*(as.numeric(Sys.time())-t0)
            }
            cat(paste(c(t,n,p,bits,round(apply(times,2,median),4)),collapse=","),"\n",sep="")
        }
    }
}
