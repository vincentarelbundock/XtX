library(XtX)
set.seed(123)
mproto <- function(p) .Call(XtX:::C_xtx_center_rows,p)
# Factor + continuous and factor * continuous prototypes with uniform draws.
# For the interaction, two independent x values are needed per level.
d <- list()
for (p in c(32L,64L,128L,256L,512L,1024L,1999L,2000L,2001L)) {
  for (kind in c("add","cross")) {
    if (kind=="cross" && p%%2) next
    L <- if (kind=="add") p-1L else p%/%2L
    req <- if (kind=="add") 1L else 2L
    m <- mproto(p)
    for (rows in unique(c(max(200L,4L*p),8L*p))) {
      r <- replicate(1000L, sum(tabulate(sample.int(L,rows,replace=TRUE),nbins=L)<req))
      d[[length(d)+1L]] <- data.frame(p,kind,levels=L,offered=m,rows,bytes_two_arrays=16*p*rows,
                       expected_missing=L*pbinom(req-1L,rows,1/L),full_rank=sum(r==0),trials=length(r))
    }
  }
}
write.csv(do.call(rbind,d),"prototype.csv",quote=FALSE,row.names=FALSE)
# Isolate the centering decision using known sufficient statistics of a design
# with a mean-shifted orthogonal column. Orthogonal vectors can be drawn from
# columns of a Walsh matrix. Return the analytic transformation, no prototype.
oracle <- function(p,mode) {
  n <- 8192L
  mu <- 4096
  sd <- 0.99
  Gc <- diag(as.double(n),p)
  Gc[2,2] <- n*sd^2
  G <- Gc
  G[1,2] <- G[2,1] <- n*mu
  G[2,2] <- n*(mu^2 + sd^2)
  T <- diag(p)
  T[1,2] <- -mu
  rows <- mproto(p)
  allowed <- switch(mode,off=FALSE,on=TRUE,gate=rows>0L)
  queried <- FALSE
  ask <- function(what, W) switch(what,gram=G,rows=n,
    shift={queried<<-TRUE; if (allowed) T else NULL},
    `shifted gram`=Gc,stop(what))
  obj <- .Call(XtX:::C_xtx_qr_factor,ask,p,1e-7,FALSE)
  stopifnot(queried,obj[[1]]==p,identical(obj[[2]],seq_len(p)), !is.null(obj[[5]])==allowed)
  data.frame(p,mode,rows,centered=allowed,rank=obj[[1]],rel_r22_error=abs(obj[[3]][2,2]/(sqrt(n)*sd)-1))
}
d <- list()
for (p in 1999L:2001L) for (mode in c("gate",if(p>2000) "on" else "off")) {
  d[[length(d)+1L]] <- oracle(p,mode)
  invisible(gc())
}
write.csv(do.call(rbind,d),"boundary.csv",quote=FALSE,row.names=FALSE)
