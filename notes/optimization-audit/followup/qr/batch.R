library(XtX)
args <- commandArgs(TRUE)
clock <- microbenchmark::get_nanotime
bench <- function(n,m,kind) {
  set.seed(1234+n+m)
  k <- 16L
  p <- k+m
  Z <- matrix(rnorm(n*k), n, k)
  noise <- matrix(rnorm(n*m), n, m)
  scales <- switch(kind, alias=0, near=1e-5, mixed=rep(c(0,1e-9,1e-5),length.out=m), under=0)
  V <- Z[,rep_len(1:k,m)] + sweep(noise,2,rep_len(scales,m),"*")
  if (kind=="under") V <- matrix(0,n,m)
  X <- cbind(Z,V)
  ref <- qr(X,tol=1e-7)
  G <- crossprod(X)
  run <- function() {
    b <- integer()
    ask <- function(what, W) {
      if (!is.null(W)) b <<- c(b, ncol(W))
      switch(what, gram = G, products = crossprod(X,X %*% W),
        norms = .Call(XtX:::C_xtx_col_norms, X %*% W), rows=n,
        smallest=0, shift=NULL, stop(what))
    }
    y <- .Call(XtX:::C_xtx_qr_factor, ask, p, 1e-7, FALSE)
    list(rank=y[[1]],pivot=y[[2]],R=y[[3]],calls=length(b),peak=max(0,b))
  }
  r <- run()
  stopifnot(r$rank==ref$rank, identical(r$pivot[seq_len(r$rank)],ref$pivot[seq_len(r$rank)]))
  ix <- seq_len(r$rank)
  trial <- abs(diag(r$R)[ix])
  truth <- abs(diag(ref$qr)[ix])
  err <- max(abs(trial/truth - 1))
  rm(ref,noise,Z,V)
  ms <- replicate(3, {a<-clock(); run(); (clock()-a)/1e6})
  cat(args[1],args[2],n,m,kind,r$rank,r$calls,r$peak,r$peak*n*8,err,median(ms),sep=",")
  cat("\n")
}
for (m in c(31L,32L,33L,96L,192L))
  for (kind in c("alias","near","mixed","under")) bench(4096L,m,kind)
for (kind in c("alias","near")) bench(32768L,96L,kind)
