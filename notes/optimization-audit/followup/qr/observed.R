library(XtX)
check <- function(kind,p,trials=32L) {
  f <- if (kind=="add") ~g+x else ~g*x
  L <- if (kind=="add") p-1L else p%/%2L
  data <- data.frame(g=factor(rep(seq_len(L),each=4L)),x=4096+rep(c(-2,-1,1,2),L))
  D <- design_matrix(f,data)
  X <- as.matrix(D)
  stopifnot(ncol(X)==p)
  Xs <- as.matrix(design_matrix(f,transform(data,x=x-4096)))
  T <- diag(p)
  j <- if(kind=="add") 1L else seq_len(L)
  T[cbind(j,L+j)] <- -4096
  stopifnot(max(abs(X %*% T - Xs))==0)
  full <- 0L
  for (i in seq_len(trials)) {
    set.seed(1382+i)
    ctr <- XtX:::xtx_center_memory(D$training_terms,D$vars,D$contrasts,cache=NULL)
    if (!is.null(ctr)){
      full <- full + 1L
      stopifnot(max(abs(ctr$T-T)) < 1e-8)
    }
  }
  data.frame(kind,p,full,trials)
}
d <- list()
for(p in c(32L,64L,128L,256L)) for (kind in c("add","cross")) d[[length(d)+1L]] <- check(kind,p)
write.csv(do.call(rbind,d),"observed.csv",quote=FALSE,row.names=FALSE)
