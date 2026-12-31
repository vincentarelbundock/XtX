library(XtX)
set.seed(107)
cat("n,shape,p,patterns,workers,weighted,direct_ms,partition_ms,max_abs_diff\n")
for (n in c(4096L,100003L)) {
    d <- data.frame(a=gl(8L,1L,n),b=gl(8L,8L,n),c=gl(8L,64L,n),
                    g=gl(61L,1L,n),h=gl(61L,61L,n),x=rnorm(n),flag=seq_len(n)%%2L==0L)
    forms <- list(single=~a,two=~a+b,three=~a+b+c,interaction=~a*b*c,wide=~g+h,
                  many=~g+h+a,continuous=~x*a,logical=~flag*a)
    for (shape in names(forms)) {
        D <- design_matrix(forms[[shape]], d)
        stopifnot(XtX:::xtx_struct_ok(D))
        patterns <- length(.Call(XtX:::C_xtx_row_groups,XtX:::as_jac(D))[[2L]])
        for (t in c(1L,4L)) for (w in list(NULL, rnorm(n))) {
            options(xtx.threads=t)
            run <- function() crossprod(D, weights=w)
            Sys.setenv(XTX_FACTOR_GROUP_TRIAL="0")
            baseline <- run()
            Sys.setenv(XTX_FACTOR_GROUP_TRIAL="1")
            grouped <- run()
            stopifnot(isTRUE(all.equal(baseline, grouped, tolerance=1e-10)))
            times <- matrix(NA_real_,9L,2L)
            reps <- if (n < 1e4) 10L else 3L
            for (i in 1:9) for (j in sample(1:2)) {
                Sys.setenv(XTX_FACTOR_GROUP_TRIAL=as.character(j-1L))
                start <- as.numeric(Sys.time())
                for (k in seq_len(reps)) run()
                times[i,j] <- 1000*(as.numeric(Sys.time())-start)/reps
            }
            cat(paste(c(n,shape,ncol(D),patterns,t,as.integer(!is.null(w)),
                        round(apply(times,2,median),4),max(abs(baseline-grouped))),collapse=","),"\n",sep="")
        }
    }
}
## Grouping can lose a contribution or change cancellation even for finite inputs.
D <- design_matrix(~ f, data.frame(f=factor(c(1,2,1,2))))
for (w in list(c(1e16,-1e16,1,0),c(1e16,1,-1e16,0)))
for (mode in 0:1) {
    Sys.setenv(XTX_FACTOR_GROUP_TRIAL=mode)
    message("Mode ",mode,", intercept: ",crossprod(D,weights=w)[1L,1L])
}
