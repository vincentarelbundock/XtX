library(XtX)
con <- DBI::dbConnect(duckdb::duckdb())
DBI::dbExecute(con,"SET threads=8")
print(packageVersion("duckdb"))
DBI::dbExecute(con,"CREATE TABLE d AS SELECT (i%100000)::int AS worker, sin(i) AS x, cos(i/3) AS z, sin(i)+cos(i/3)+cos(i/2) AS y FROM range(2000000) t(i)")
D <- design_matrix(~0+x+z,con,table="d")
y <- with(D,y)
run <- function(mode) {
  g <- design_groups(D, "worker")
  out <- design_fuse({
    Z <- cbind(D,y)
    S <- crossprod(g,Z)
    if(mode=="once") list(S=S,G=g$G) else if(mode=="both") list(S=S,Q=crossprod(S),G=g$G) else list(Q=crossprod(S),G=g$G)
  })
  if(mode=="once") out$Q <- crossprod(out$S)
  out
}
modes <- c("both","once","gram")
for (mode in modes) {
 log <- new.env()
 options(xtx.sql_log=log)
 val <- run(mode)
 cat(mode,"statements",length(log$sql),"\n")
 if(mode=="both")ref <- val
 if(mode!="gram") stopifnot(isTRUE(all.equal(ref$S,val$S,tolerance=1e-9)))
 stopifnot(ref$G==val$G,isTRUE(all.equal(ref$Q,val$Q,tolerance=1e-9)))
}
options(xtx.sql_log=NULL)
set.seed(224)
tm <- matrix(0,5,3,dimnames=list(NULL,modes))
for (i in 1:5) for (mode in sample(modes)){
 gc()
 t <- proc.time()[3]; val <- run(mode);tm[i,mode] <- 1000*(proc.time()[3]-t)
}
print(tm)
print(apply(tm,2,median))
DBI::dbDisconnect(con)
