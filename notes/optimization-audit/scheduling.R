library(XtX)
set.seed(12)
for (n in c(2000, 25000, 100000, 450000, 1000000)) {
 for (G in c(10L,as.integer(n/2))) {
   v <- sample.int(G,n,replace=TRUE)
   W <- matrix(rnorm(n), n)
   f <- function() .Call(XtX:::C_xtx_fe_gsum,v,G,W,4L)
   r <- f()
   stopifnot(isTRUE(all.equal(r,.Call(XtX:::C_xtx_fe_gsum,v,G,W,1L),tolerance=1e-10)))
   m <- max(3L,as.integer(2e6/n))
   cat(n,G,median(replicate(5,{t<-proc.time()[3]; for(i in 1:m) f(); 1000*(proc.time()[3]-t)/m})),"\n")
 }
}
