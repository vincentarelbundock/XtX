# Run once per installed variant with one BLAS and OpenMP thread. See README.md.
library(XtX)
options(xtx.threads=1)
set.seed(41)
n <- 16384L
A <- matrix(rnorm(n*36),n)
B <- as.data.frame(replicate(8, factor(sample(0:1,n,TRUE)),simplify=FALSE))
for (p in c(4L,16L,28L,29L,33L)) for (m in c(0L,4L,8L)) {
  df <- cbind(as.data.frame(A[,seq_len(p-1)]), B[seq_len(m)])
  names(df) <- paste0("v",seq_along(df))
  D <- design_matrix(~., df)
  ref <- crossprod(as.matrix(D))
  stopifnot(isTRUE(all.equal(crossprod(D),ref,check.attributes=FALSE,tolerance=1e-11)))
  reps <- if(p < 20) 25 else 10
  times <- replicate(5,{s <- proc.time()[3]; for(i in seq_len(reps)) crossprod(D); (proc.time()[3]-s)*1e3/reps})
  cat(p,m,median(times),"\n")
}
